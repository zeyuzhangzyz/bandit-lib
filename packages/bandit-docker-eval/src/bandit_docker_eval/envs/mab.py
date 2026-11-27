"""Basic stochastic multi-armed bandit environment.

The environment can expose one shared arm-mean vector or a user-by-arm mean
table. Context remains intentionally uninformative, making this a clean
reward-only setting for classical and multi-user MAB analysis.
"""

from numbers import Integral
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..core.env import BaseEnvironment
from ..core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from ._task_set import TaskSetBatchToken, public_context, validate_token, validated_actions
from .arrival import BaseArrival, create_arrival


class StochasticMABEnv(BaseEnvironment):
    """Reward-only stochastic multi-armed bandit.

    ``arm_mean_scope="global"`` shares one ``(n_arms,)`` mean vector across
    users. ``arm_mean_scope="per_user"`` uses an ``(n_users, n_arms)`` table.
    Both forms support scalar, native task-set, and multi-arrival round
    interaction without changing the historical single-user default.
    """

    def __init__(
        self,
        n_arms: int = 10,
        dim: int = 1,
        reward_distribution: str = "bernoulli",
        arm_means: Optional[Sequence[float]] = None,
        mean_distribution: str = "beta",
        mean_distribution_params: Optional[Dict[str, Any]] = None,
        noise_std: float = 0.1,
        seed: Optional[int] = None,
        n_users: int = 1,
        arm_mean_scope: str = "global",
        arrival: Any = "uniform",
        arrival_params: Optional[Dict[str, Any]] = None,
        arrival_seed: Optional[int] = None,
    ):
        for name, value in (("n_arms", n_arms), ("dim", dim), ("n_users", n_users)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError(f"noise_std must be finite and non-negative, got {noise_std}")

        scope = str(arm_mean_scope).lower()
        if scope not in {"global", "per_user"}:
            raise ValueError("arm_mean_scope must be 'global' or 'per_user'")

        self._n_arms = int(n_arms)
        self._dim = int(dim)
        self._n_users = int(n_users)
        self._arm_mean_scope = scope
        self._reward_distribution = str(reward_distribution).lower()
        self._mean_distribution = str(mean_distribution).lower()
        self._mean_distribution_params = dict(mean_distribution_params or {})
        self._noise_std = float(noise_std)
        self._rng = np.random.RandomState(seed)
        self._dummy_context = np.ones((self._n_arms, self._dim), dtype=np.float64)

        self._arm_means = self._init_arm_means(arm_means)
        self._validate_arm_means()
        self._feedback_type = {
            "bernoulli": "binary",
            "gaussian": "continuous_unclipped",
            "deterministic": "deterministic_unclipped",
        }[self._reward_distribution]
        if isinstance(arrival, BaseArrival):
            if arrival.n_users != self._n_users:
                raise ValueError("arrival.n_users must match n_users")
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                str(arrival),
                n_users=self._n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

        self._current_user = -1
        self._current_context: Optional[ArmContext] = None
        self._generation = 0

    def _init_arm_means(self, arm_means: Optional[Sequence[float]]) -> np.ndarray:
        expected_shape = (
            (self._n_arms,)
            if self._arm_mean_scope == "global"
            else (self._n_users, self._n_arms)
        )
        if arm_means is not None:
            values = np.asarray(arm_means, dtype=np.float64)
            if values.shape != expected_shape:
                raise ValueError(f"arm_means must have shape {expected_shape}, got {values.shape}")
            return values.copy()

        size = expected_shape
        params = self._mean_distribution_params
        if self._mean_distribution == "uniform":
            low = float(params.get("low", 0.0))
            high = float(params.get("high", 1.0))
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise ValueError("uniform mean parameters must be finite with low < high")
            return self._rng.uniform(low, high, size=size)

        if self._mean_distribution == "beta":
            a = float(params.get("a", 2.0))
            b = float(params.get("b", 5.0))
            if not np.isfinite(a) or not np.isfinite(b) or a <= 0 or b <= 0:
                raise ValueError("beta mean parameters a and b must be finite and positive")
            return self._rng.beta(a, b, size=size)

        if self._mean_distribution == "fixed_gap":
            return self._fixed_gap_means(expected_shape)

        raise ValueError(
            "Unknown mean_distribution "
            f"'{self._mean_distribution}'. Expected one of: uniform, beta, fixed_gap."
        )

    def _fixed_gap_means(self, expected_shape: tuple) -> np.ndarray:
        params = self._mean_distribution_params
        best_mean = float(params.get("best_mean", 0.8))
        gap = float(params.get("gap", 0.1))
        if not np.isfinite(best_mean) or not np.isfinite(gap) or gap < 0:
            raise ValueError("fixed_gap requires finite best_mean and a non-negative gap")

        n_profiles = 1 if self._arm_mean_scope == "global" else self._n_users
        if "best_arm" not in params:
            if n_profiles == 1:
                best_arms = np.array([self._rng.randint(self._n_arms)], dtype=int)
            else:
                best_arms = self._rng.randint(self._n_arms, size=n_profiles)
        else:
            raw = params["best_arm"]
            if isinstance(raw, bool):
                raise ValueError("fixed_gap best_arm must be an integer or per-user sequence")
            values = np.asarray(raw)
            if values.ndim == 0:
                if not isinstance(raw, (int, np.integer)):
                    raise ValueError("fixed_gap best_arm must be an integer")
                best_arms = np.full(n_profiles, int(raw), dtype=int)
            else:
                if values.shape != (n_profiles,) or not np.issubdtype(values.dtype, np.integer):
                    raise ValueError(
                        f"fixed_gap best_arm must have shape ({n_profiles},) with integer values"
                    )
                best_arms = values.astype(int, copy=False)
        if np.any(best_arms < 0) or np.any(best_arms >= self._n_arms):
            raise ValueError(f"fixed_gap best_arm values must lie in [0, {self._n_arms})")

        means = np.full((n_profiles, self._n_arms), best_mean - gap, dtype=np.float64)
        means[np.arange(n_profiles), best_arms] = best_mean
        return means[0] if expected_shape == (self._n_arms,) else means

    def _validate_arm_means(self) -> None:
        if not np.all(np.isfinite(self._arm_means)):
            raise ValueError("arm means must all be finite")
        if self._reward_distribution == "bernoulli":
            if np.any(self._arm_means < 0.0) or np.any(self._arm_means > 1.0):
                raise ValueError("Bernoulli arm means must lie in [0, 1].")
        elif self._reward_distribution == "gaussian":
            if self._noise_std < 0:
                raise ValueError(f"noise_std must be >= 0, got {self._noise_std}")
        elif self._reward_distribution != "deterministic":
            raise ValueError(
                "Unknown reward_distribution "
                f"'{self._reward_distribution}'. Expected one of: bernoulli, gaussian, deterministic."
            )

    @property
    def n_arms(self) -> int:
        return self._n_arms

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_users(self) -> int:
        return self._n_users

    @property
    def current_user_id(self) -> int:
        return self._current_user

    @property
    def arm_means(self) -> np.ndarray:
        return self._arm_means.copy()

    def get_protocol_spec(self) -> Dict[str, Any]:
        observed_modes = {
            "bernoulli": "bernoulli_sample",
            "gaussian": "gaussian_noisy_arm_mean",
            "deterministic": "deterministic_arm_mean",
        }
        return {
            "evaluation_type": "simulation",
            "reward_spec": {
                "expected_reward_mode": "arm_mean",
                "observed_reward_mode": observed_modes[self._reward_distribution],
                "feedback_type": self._feedback_type,
                "noise_model": (
                    "bernoulli"
                    if self._reward_distribution == "bernoulli"
                    else "gaussian"
                    if self._reward_distribution == "gaussian"
                    else "none"
                ),
                "noise_scale": (
                    self._noise_std if self._reward_distribution == "gaussian" else 0.0
                ),
                "clipped": False,
                "regret_definition": "pseudo",
                "comparator": "maximum_arm_mean_for_arriving_user",
            },
            "candidate_spec": {
                "policy": "fixed_arm_set",
                "scope": "global",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_arm_index",
                "source": f"{self._arm_mean_scope}_arm_mean_table",
            },
            "cluster_spec": {
                "labels_available": False,
                "label_source": "unavailable",
                "labels_hash_scope": "none",
            },
        }

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_context = None
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("StochasticMABEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _means_for_user(self, user_id: int) -> np.ndarray:
        if self._arm_mean_scope == "global":
            return self._arm_means
        return self._arm_means[user_id]

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        return ArmContext(
            features=self._dummy_context,
            user_id=user_id,
            meta={
                "setting": "mab",
                "reward_distribution": self._reward_distribution,
                "feedback_type": self._feedback_type,
                "arm_mean_scope": self._arm_mean_scope,
            },
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(context) for context in private_contexts),
            token=token,
        )

    def _resolve_context(self, context: ArmContext, action: int) -> StepResult:
        user_id = self._validate_task_id(context.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        if not 0 <= action < self._n_arms:
            raise ValueError(f"action={action} out of [0, {self._n_arms})")

        means = self._means_for_user(user_id)
        mean_reward = float(means[action])
        if self._reward_distribution == "bernoulli":
            reward = float(self._rng.binomial(1, mean_reward))
        elif self._reward_distribution == "gaussian":
            reward = mean_reward + self._rng.randn() * self._noise_std
        else:
            reward = mean_reward

        opt_action = int(np.argmax(means))
        return StepResult(
            reward=reward,
            opt_reward=float(means[opt_action]),
            opt_action=opt_action,
            info={
                "expected_reward": mean_reward,
                "observed_reward": reward,
                "arm_mean": mean_reward,
                "mean_arm_reward": float(np.mean(means)),
                "reward_distribution": self._reward_distribution,
                "feedback_type": self._feedback_type,
                "arm_mean_scope": self._arm_mean_scope,
                "user_id": user_id,
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = validate_token(self, self._generation, batch)
        contexts = tuple(token.payloads)
        normalized = validated_actions(actions, contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(context, action)
            for context, action in zip(contexts, normalized)
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        self._current_context = self._context_for_task(self._current_user)
        return public_context(self._current_context)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        return result

    def get_ground_truth(self) -> Dict[str, Any]:
        return {
            "arm_means": self._arm_means.copy(),
            "arm_mean_scope": self._arm_mean_scope,
            "n_users": self._n_users,
            "reward_distribution": self._reward_distribution,
            "feedback_type": self._feedback_type,
            "mean_distribution": self._mean_distribution,
            "mean_distribution_params": dict(self._mean_distribution_params),
            "dummy_context_dim": self._dim,
        }
