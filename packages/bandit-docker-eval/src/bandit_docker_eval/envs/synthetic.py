"""Synthetic linear contextual bandit environment."""

from numbers import Integral
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..core.distributions import sample_feature_matrix, sample_feature_vector
from ..core.env import BaseEnvironment
from ..core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from ._task_set import TaskSetBatchToken, public_context, validate_token, validated_actions
from .arrival import BaseArrival, create_arrival


class SyntheticLinearEnv(BaseEnvironment):
    """Synthetic linear bandit with shared or user-specific arm parameters.

    Each event draws one context vector and broadcasts it to all arms. With
    ``theta_scope="global"`` every user shares an ``(n_arms, dim)`` parameter
    matrix. ``theta_scope="per_user"`` uses an
    ``(n_users, n_arms, dim)`` tensor. The historical single-user/global mode
    remains the default.
    """

    def __init__(
        self,
        n_arms: int = 10,
        dim: int = 20,
        noise_std: float = 0.1,
        theta_distribution: str = "normal",
        theta_distribution_params: Optional[Dict[str, Any]] = None,
        context_distribution: str = "normal",
        context_distribution_params: Optional[Dict[str, Any]] = None,
        drift_type: str = "none",
        drift_rate: float = 0.01,
        seed: Optional[int] = None,
        n_users: int = 1,
        theta_scope: str = "global",
        theta: Optional[np.ndarray] = None,
        arrival: Any = "uniform",
        arrival_params: Optional[Dict[str, Any]] = None,
        arrival_seed: Optional[int] = None,
    ):
        for name, value in (("n_arms", n_arms), ("dim", dim), ("n_users", n_users)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError(f"noise_std must be finite and non-negative, got {noise_std!r}")
        if not np.isfinite(drift_rate) or drift_rate < 0:
            raise ValueError(f"drift_rate must be finite and non-negative, got {drift_rate!r}")
        if drift_type == "abrupt" and drift_rate > 1:
            raise ValueError("drift_rate must lie in [0, 1] for abrupt drift")
        if drift_type not in {"none", "smooth", "abrupt"}:
            raise ValueError(
                f"Unknown drift_type '{drift_type}'. Expected one of: none, smooth, abrupt."
            )
        scope = str(theta_scope).lower()
        if scope not in {"global", "per_user"}:
            raise ValueError("theta_scope must be 'global' or 'per_user'")

        self._n_arms = int(n_arms)
        self._dim = int(dim)
        self._n_users = int(n_users)
        self._theta_scope = scope
        self.noise_std = float(noise_std)
        self._rng = np.random.RandomState(seed)
        self._theta_distribution = theta_distribution
        self._theta_distribution_params = dict(theta_distribution_params or {})
        self._context_distribution = context_distribution
        self._context_distribution_params = dict(context_distribution_params or {})
        self._drift_type = drift_type
        self._drift_rate = float(drift_rate)
        self._step_count = 0

        expected_shape = (
            (self._n_arms, self._dim)
            if scope == "global"
            else (self._n_users, self._n_arms, self._dim)
        )
        if theta is None:
            count = self._n_arms if scope == "global" else self._n_users * self._n_arms
            sampled = sample_feature_matrix(
                count,
                self._dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
            )
            self._theta = sampled if scope == "global" else sampled.reshape(expected_shape)
        else:
            supplied = np.asarray(theta, dtype=float)
            if supplied.shape != expected_shape:
                raise ValueError(f"theta must have shape {expected_shape}, got {supplied.shape}")
            if np.any(~np.isfinite(supplied)):
                raise ValueError("theta must contain only finite values")
            self._theta = supplied.copy()
        self._theta_initial = self._theta.copy()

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
    def theta(self) -> np.ndarray:
        return self._theta.copy()

    def get_protocol_spec(self) -> Dict[str, Any]:
        return {
            "evaluation_type": "simulation",
            "reward_spec": {
                "expected_reward_mode": "arm_parameter_dot_shared_context",
                "observed_reward_mode": (
                    "gaussian_noisy_linear_reward"
                    if self.noise_std > 0
                    else "deterministic_linear_reward"
                ),
                "feedback_type": "continuous_unclipped",
                "noise_model": "gaussian" if self.noise_std > 0 else "none",
                "noise_scale": self.noise_std,
                "clipped": False,
                "regret_definition": "pseudo",
                "comparator": "maximum_conditional_mean_in_event_menu",
            },
            "candidate_spec": {
                "policy": "fresh_context_over_fixed_arm_parameters",
                "scope": "interaction",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_arm_index",
                "source": f"context_distribution:{self._context_distribution}",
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
        self._theta = self._theta_initial.copy()
        self._step_count = 0
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("SyntheticLinearEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _theta_for_user(self, user_id: int) -> np.ndarray:
        if self._theta_scope == "global":
            return self._theta
        return self._theta[user_id]

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        context = sample_feature_vector(
            self._dim,
            self._rng,
            distribution=self._context_distribution,
            params=self._context_distribution_params,
        )
        return ArmContext(
            features=np.tile(context, (self._n_arms, 1)),
            user_id=user_id,
            meta={"theta_scope": self._theta_scope},
        )

    def _apply_drift(self) -> None:
        """Advance the global interaction clock after one resolved event."""
        if self._drift_type == "smooth":
            self._theta += self._rng.randn(*self._theta.shape) * self._drift_rate
        elif self._drift_type == "abrupt" and self._rng.rand() < self._drift_rate:
            count = self._n_arms if self._theta_scope == "global" else self._n_users * self._n_arms
            sampled = sample_feature_matrix(
                count,
                self._dim,
                self._rng,
                distribution=self._theta_distribution,
                params=self._theta_distribution_params,
            )
            self._theta = sampled if self._theta_scope == "global" else sampled.reshape(self._theta.shape)

    def _resolve_context(self, context: ArmContext, action: int) -> StepResult:
        user_id = self._validate_task_id(context.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        if not 0 <= action < self._n_arms:
            raise ValueError(f"action={action} out of [0, {self._n_arms})")

        shared_context = context.features[0]
        expected_rewards = self._theta_for_user(user_id) @ shared_context
        mean_reward = float(expected_rewards[action])
        reward = mean_reward + self._rng.randn() * self.noise_std
        opt_action = int(np.argmax(expected_rewards))

        self._step_count += 1
        result = StepResult(
            reward=reward,
            opt_reward=float(expected_rewards[opt_action]),
            opt_action=opt_action,
            info={
                "expected_reward": mean_reward,
                "observed_reward": reward,
                "step": self._step_count,
                "mean_arm_reward": float(np.mean(expected_rewards)),
                "theta_scope": self._theta_scope,
                "user_id": user_id,
            },
        )
        self._apply_drift()
        return result

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(context) for context in private_contexts),
            token=token,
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
            "theta": self._theta.copy(),
            "theta_initial": self._theta_initial.copy(),
            "theta_scope": self._theta_scope,
            "n_users": self._n_users,
            "theta_distribution": self._theta_distribution,
            "theta_distribution_params": dict(self._theta_distribution_params),
            "context_distribution": self._context_distribution,
            "context_distribution_params": dict(self._context_distribution_params),
            "drift_type": self._drift_type,
            "drift_rate": self._drift_rate,
        }
