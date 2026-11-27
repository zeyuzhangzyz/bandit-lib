"""
Real-data environments driven by a ``DataBundle``.

Converts offline user-item data (MovieLens, Yelp, Last.fm, …) into a
controlled online bandit simulation. Rating triplets alone are not logged-bandit replay.
"""

from numbers import Integral
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..core.env import BaseEnvironment
from ..core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from ..data.loaders import DataBundle
from ._task_set import TaskSetBatchToken, public_context, validate_token, validated_actions
from .arrival import BaseArrival, create_arrival


class RealDataEnv(BaseEnvironment):
    """Bandit environment backed by a :class:`DataBundle`.

    Each round a user arrives (via arrival model), and ``n_arms`` items
    are sampled from ``data.item_features``.

    Two reward modes (see docs/evaluation_protocol_zh.md):

    - ``"linear"`` (范式 A): reward = item_feature^T user_feature + noise.
      User features are treated as ground-truth θ*.  Requires features
      from SVD (same latent space).  Gives a true oracle for regret.

    - ``"lookup"`` (范式 B): reward = real rating from interaction log,
      falling back to dot-product when the (user, item) pair is missing.
      No true oracle — opt_reward is the empirical best among candidates.

    - ``feedback_type="matrix"``: strict direct table feedback. Rewards are
      read from ``data.meta["reward_matrix"]`` or the evaluation interaction
      table. Missing entries never fall back to a model or receive noise.

    Parameters
    ----------
    data : DataBundle
        Pre-loaded and (optionally) transformed dataset.
    n_arms : int
        Items per round.
    reward_mode : str
        ``"lookup"`` (default, 范式 B) or ``"linear"`` (范式 A).
    noise_std : float
        Extra noise added to reward.
    feedback_type : str or None
        ``"matrix"`` enables strict direct reward-table observations.
    arrival : str or BaseArrival
    seed : int or None
    """

    def __init__(
        self,
        data: DataBundle,
        n_arms: int = 25,
        reward_mode: str = "lookup",
        noise_std: float = 0.0,
        feedback_type: Optional[str] = None,
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
    ):
        if reward_mode not in ("lookup", "linear"):
            raise ValueError(f"reward_mode must be 'lookup' or 'linear', got '{reward_mode}'")
        if feedback_type is not None and feedback_type.lower() != "matrix":
            raise ValueError("RealDataEnv feedback_type currently supports only 'matrix'")
        if isinstance(n_arms, bool) or not isinstance(n_arms, (int, np.integer)) or n_arms <= 0:
            raise ValueError(f"n_arms must be a positive integer, got {n_arms!r}")
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError(f"noise_std must be finite and non-negative, got {noise_std!r}")
        if data.user_features.ndim != 2 or data.item_features.ndim != 2:
            raise ValueError("user_features and item_features must both be two-dimensional")
        if data.user_features.shape[0] <= 0 or data.item_features.shape[0] <= 0:
            raise ValueError("data must contain at least one user and one item")
        if n_arms > data.item_features.shape[0]:
            raise ValueError(
                f"n_arms ({n_arms}) must not exceed the item pool ({data.item_features.shape[0]})"
            )
        if data.user_features.shape[1] != data.item_features.shape[1]:
            raise ValueError(
                "user_features and item_features must share the same feature dimension"
            )
        interactions = np.asarray(data.interactions)
        if interactions.ndim != 2 or interactions.shape[1] < 3:
            raise ValueError("interactions must have shape (n_interactions, 3 or more)")
        if interactions.shape[0] > 0:
            if not np.all(np.isfinite(interactions[:, :3])):
                raise ValueError("interaction user ids, item ids, and rewards must be finite")
            user_ids = interactions[:, 0]
            item_ids = interactions[:, 1]
            if np.any(user_ids != np.floor(user_ids)) or np.any(item_ids != np.floor(item_ids)):
                raise ValueError("interaction user and item ids must be integers")
            if np.any(user_ids < 0) or np.any(user_ids >= data.user_features.shape[0]):
                raise ValueError("interaction user ids are outside the user feature table")
            if np.any(item_ids < 0) or np.any(item_ids >= data.item_features.shape[0]):
                raise ValueError("interaction item ids are outside the item feature table")
        self._data = data
        self._n_arms = int(n_arms)
        self._reward_mode = reward_mode
        self._feedback_type = "matrix" if feedback_type is not None else None
        self._noise_std = float(noise_std)
        self._rng = np.random.RandomState(seed)

        n_users = data.user_features.shape[0]
        self._n_users = n_users
        self._dim = data.item_features.shape[1]
        self._n_items_total = data.item_features.shape[0]
        self._interaction_split = data.interaction_split

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            kw = dict(arrival_params or {})
            # For frequency arrival, compute counts from interactions
            if arrival == "frequency" and "counts" not in kw:
                train_interactions = data.training_interactions
                if train_interactions.shape[0] > 0:
                    user_ids = train_interactions[:, 0].astype(int)
                    counts = np.bincount(user_ids, minlength=n_users)
                    kw["counts"] = counts
            self._arrival = create_arrival(
                arrival,
                n_users=n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **kw,
            )

        # Build fast lookup structures from (N, 3) interaction triplets.
        # _reward_lookup: (uid, iid) → rating
        # _user_items: uid → list of item indices that have real ratings
        self._reward_lookup: Dict = {}
        self._user_items: Dict[int, np.ndarray] = {}
        evaluation_interactions = data.evaluation_interactions
        if evaluation_interactions.shape[0] > 0:
            from collections import defaultdict

            per_user: Dict[int, list] = defaultdict(list)
            for row in evaluation_interactions:
                uid_key, iid_key, rating = int(row[0]), int(row[1]), float(row[2])
                self._reward_lookup[(uid_key, iid_key)] = rating
                per_user[uid_key].append(iid_key)
            self._user_items = {
                uid: np.array(sorted(set(iids)), dtype=np.int64) for uid, iids in per_user.items()
            }

        self._reward_matrix: Optional[np.ndarray] = None
        if self._feedback_type == "matrix":
            supplied_matrix = data.meta.get("reward_matrix")
            if supplied_matrix is None:
                matrix = np.full((self._n_users, self._n_items_total), np.nan, dtype=float)
                for (uid, iid), reward in self._reward_lookup.items():
                    matrix[uid, iid] = reward
            else:
                matrix = np.asarray(supplied_matrix, dtype=float)
                expected_shape = (self._n_users, self._n_items_total)
                if matrix.shape != expected_shape:
                    raise ValueError(
                        f"reward_matrix must have shape {expected_shape}, got {matrix.shape}"
                    )
            if np.any(np.isinf(matrix)):
                raise ValueError("reward_matrix may contain finite rewards or NaN for missing entries")
            self._reward_matrix = matrix.copy()

        self._current_user: int = -1
        self._current_items: Optional[np.ndarray] = None
        self._current_indices: Optional[np.ndarray] = None
        self._current_context: Optional[ArmContext] = None
        self._generation: int = 0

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

    def get_protocol_spec(self) -> Dict[str, Any]:
        labels_available = self._data.meta.get("user_cluster_ids") is not None
        if self._feedback_type == "matrix":
            evaluation_type = "direct_replay"
            reward_spec = {
                "expected_reward_mode": "direct_reward_matrix_value",
                "observed_reward_mode": "direct_reward_matrix_value",
                "feedback_type": "matrix",
                "noise_model": "none",
                "noise_scale": 0.0,
                "clipped": False,
                "regret_definition": "realized",
                "comparator": "maximum_observed_matrix_value_in_event_menu",
            }
            candidate_spec = {
                "policy": "sample_observed_items_without_replacement",
                "scope": "user_observed_matrix_entries",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_item_id",
                "source": "reward_matrix_or_evaluation_interaction_table",
            }
        elif self._reward_mode == "linear":
            evaluation_type = "semi_synthetic"
            reward_spec = {
                "expected_reward_mode": "user_factor_dot_item_factor",
                "observed_reward_mode": (
                    "gaussian_noisy_linear_reward"
                    if self._noise_std > 0
                    else "deterministic_linear_reward"
                ),
                "feedback_type": "continuous_unclipped",
                "noise_model": "gaussian" if self._noise_std > 0 else "none",
                "noise_scale": self._noise_std,
                "clipped": False,
                "regret_definition": "pseudo",
                "comparator": "maximum_factor_dot_product_in_event_menu",
            }
            candidate_spec = {
                "policy": "sample_without_replacement_from_fixed_pool",
                "scope": "interaction_menu_from_global_item_factor_pool",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_item_id",
                "source": "data_bundle_item_factors",
            }
        else:
            evaluation_type = "direct_replay"
            reward_spec = {
                "expected_reward_mode": "interaction_lookup_with_linear_fallback",
                "observed_reward_mode": (
                    "gaussian_noisy_lookup_or_fallback_reward"
                    if self._noise_std > 0
                    else "deterministic_lookup_or_fallback_reward"
                ),
                "feedback_type": "continuous_unclipped",
                "noise_model": "gaussian" if self._noise_std > 0 else "none",
                "noise_scale": self._noise_std,
                "clipped": False,
                "regret_definition": "pseudo",
                "comparator": "maximum_lookup_or_fallback_value_in_event_menu",
            }
            candidate_spec = {
                "policy": "observed_items_with_unrated_padding",
                "scope": "per_user_evaluation_items",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_item_id",
                "source": "evaluation_interaction_table_with_item_pool_padding",
            }
        return {
            "evaluation_type": evaluation_type,
            "reward_spec": reward_spec,
            "candidate_spec": candidate_spec,
            "cluster_spec": {
                "labels_available": labels_available,
                "label_source": (
                    "data_bundle_user_cluster_ids"
                    if labels_available
                    else "unavailable"
                ),
                "labels_hash_scope": (
                    "complete_user_task_catalog" if labels_available else "none"
                ),
            },
        }

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_items = None
        self._current_indices = None
        self._current_context = None
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("RealDataEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def get_ground_truth(self) -> Dict[str, Any]:
        """Return optional cluster labels supplied by a custom dataset.

        Real-world datasets usually have no cluster ground truth.  A
        semi-synthetic protocol can expose labels through
        ``DataBundle.meta["user_cluster_ids"]`` without requiring a custom
        environment implementation.
        """
        labels = self._data.meta.get("user_cluster_ids")
        if labels is None:
            return {}

        cluster_ids = np.asarray(labels, dtype=np.int64)
        if cluster_ids.shape != (self._n_users,):
            raise ValueError(
                "data.meta['user_cluster_ids'] must have shape "
                f"({self._n_users},), got {cluster_ids.shape}"
            )
        return {
            "user_cluster_ids": cluster_ids.copy(),
            "user_thetas": self._data.user_features.copy(),
        }

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)

        if self._feedback_type == "matrix":
            assert self._reward_matrix is not None
            pool = np.flatnonzero(np.isfinite(self._reward_matrix[user_id]))
            if len(pool) < self._n_arms:
                raise ValueError(
                    f"matrix feedback user {user_id} has {len(pool)} observed rewards, "
                    f"fewer than n_arms={self._n_arms}"
                )
            indices = self._rng.choice(pool, self._n_arms, replace=False)
        elif self._reward_mode == "lookup" and user_id in self._user_items:
            # Lookup mode: sample from items this user has rated, so every
            # arm has a real reward (no dot-product fallback).
            pool = self._user_items[user_id]
            if len(pool) >= self._n_arms:
                indices = self._rng.choice(pool, self._n_arms, replace=False)
            else:
                # User has fewer rated items than n_arms: use all rated items
                # and pad with random unrated items (these will use fallback).
                rated = pool.copy()
                unrated_pool = np.setdiff1d(np.arange(self._n_items_total), pool)
                n_pad = self._n_arms - len(rated)
                pad = self._rng.choice(unrated_pool, min(n_pad, len(unrated_pool)), replace=False)
                indices = np.concatenate([rated, pad])
                self._rng.shuffle(indices)
        else:
            # Linear mode (or user has no rated items): sample from all items.
            indices = self._rng.choice(self._n_items_total, self._n_arms, replace=False)

        return ArmContext(
            # NumPy advanced indexing already returns an independent array.
            features=self._data.item_features[indices],
            user_id=user_id,
            meta={
                "item_indices": indices.tolist(),
                "dataset": self._data.name,
                "interaction_split": self._interaction_split,
                "candidate_semantics": (
                    "matrix_observed_items"
                    if self._feedback_type == "matrix"
                    else (
                        "evaluation_observed_items"
                        if self._reward_mode == "lookup" and user_id in self._user_items
                        else "all_items"
                    )
                ),
                "feedback_type": self._feedback_type or self._reward_mode,
            },
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(ctx) for ctx in private_contexts),
            token=token,
        )

    def _resolve_context(self, ctx: ArmContext, action: int) -> StepResult:
        uid = self._validate_task_id(ctx.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        n_available = int(ctx.features.shape[0])
        if not 0 <= action < n_available:
            raise ValueError(f"action={action} out of [0, {n_available})")

        items = ctx.features
        idx = np.asarray(ctx.meta["item_indices"], dtype=int)
        user_feat = self._data.user_features[uid]

        if self._feedback_type == "matrix":
            assert self._reward_matrix is not None
            all_r = self._reward_matrix[uid, idx]
            if np.any(~np.isfinite(all_r)):
                raise RuntimeError("matrix feedback candidate set contains a missing reward")
        elif self._reward_mode == "linear":
            # 范式 A: pure linear model, user_features treated as θ*
            all_r = items @ user_feat
        elif self._reward_lookup:
            # 范式 B: real ratings from log, dot-product fallback for missing
            # Compute every fallback in one BLAS-backed operation.  Passing a
            # scalar dot product as dict.get's default evaluated it eagerly even
            # when a real rating existed.
            all_r = items @ user_feat
            for arm, item_id in enumerate(idx):
                observed = self._reward_lookup.get((uid, int(item_id)))
                if observed is not None:
                    all_r[arm] = observed
        else:
            all_r = items @ user_feat

        mean_r = float(all_r[action])
        noise = (
            self._rng.randn() * self._noise_std
            if self._feedback_type != "matrix" and self._noise_std > 0
            else 0.0
        )
        reward = mean_r + noise

        opt_action = int(np.argmax(all_r))
        opt_reward = float(all_r[opt_action])

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "user_id": uid,
                "mean_reward": mean_r,
                "expected_reward": mean_r,
                "observed_reward": reward,
                # Mean over all arm rewards this round — enables accurate
                # NormalizedRegretTracker (CLUB-style NRR).
                "mean_arm_reward": float(np.mean(all_r)),
                "feedback_type": self._feedback_type or self._reward_mode,
                "noise_scale": 0.0 if self._feedback_type == "matrix" else self._noise_std,
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = validate_token(self, self._generation, batch)
        contexts = tuple(token.payloads)
        actions = validated_actions(actions, contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(ctx, action) for ctx, action in zip(contexts, actions)
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        private_ctx = self._context_for_task(self._current_user)
        self._current_context = private_ctx
        self._current_items = private_ctx.features
        self._current_indices = np.asarray(private_ctx.meta["item_indices"], dtype=int)
        return public_context(private_ctx)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        self._current_items = None
        self._current_indices = None
        return result
