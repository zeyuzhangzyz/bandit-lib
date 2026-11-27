"""
Multi-user clustering bandit environments.

- ``ClusteringBanditEnv``: users share theta within latent clusters.
- ``HeterogeneousItemEnv``: both users and items have latent clusters.
"""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core._actions import resolve_context_action
from ..core.distributions import sample_feature_matrix, sample_feature_vector
from ..core.env import BaseEnvironment
from ..core.types import (
    ArmContext,
    EventBatch,
    EventObservationBatch,
    ObservationBatch,
    StepResult,
    TaskSet,
)
from ._task_set import (
    prepare_event_payload_batch,
    resolve_event_payload_batch,
)
from ._task_set import (
    validated_actions as _validated_actions,
)
from .arrival import BaseArrival, create_arrival

_CANDIDATE_POLICIES = frozenset({"fixed_pool", "fresh"})


def _validate_candidate_policy(value: str) -> str:
    normalized = str(value).lower()
    if normalized not in _CANDIDATE_POLICIES:
        raise ValueError(
            f"candidate_policy must be one of {sorted(_CANDIDATE_POLICIES)}, got {value!r}"
        )
    return normalized


@dataclass
class _TaskSetBatchToken:
    owner: Any
    generation: int
    task_set: TaskSet
    contexts: Tuple[ArmContext, ...]
    resolved: bool = False


_SCALAR_TYPES = frozenset(
    {int, float, str, bool, type(None), np.int64, np.int32, np.float64, np.float32, np.bool_}
)


def _copy_meta_value(value: Any) -> Any:
    # Immutable scalars are shared and flat lists or arrays copied directly,
    # which is what ``deepcopy`` produces for them at a fraction of the cost.
    # Anything else still gets a deep copy, so agents can never alter the
    # environment's own state.
    kind = type(value)
    if kind in _SCALAR_TYPES:
        return value
    if kind is list and _SCALAR_TYPES.issuperset(map(type, value)):
        return list(value)
    if kind is tuple and _SCALAR_TYPES.issuperset(map(type, value)):
        return value
    if kind is np.ndarray and value.dtype != object:
        return value.copy()
    return deepcopy(value)


def _public_context(ctx: ArmContext) -> ArmContext:
    """Copy an observation so agent-side mutation cannot alter ground truth."""
    return ArmContext(
        features=ctx.features.copy(),
        user_id=ctx.user_id,
        meta={k: _copy_meta_value(v) for k, v in ctx.meta.items()},
        task_id=ctx.task_id,
    )


def _balanced_cluster_ids(n_entities: int, n_clusters: int) -> np.ndarray:
    cluster_ids = np.zeros(n_entities, dtype=int)
    per = n_entities // n_clusters
    for cluster_id in range(n_clusters):
        start = cluster_id * per
        stop = (cluster_id + 1) * per if cluster_id < n_clusters - 1 else n_entities
        cluster_ids[start:stop] = cluster_id
    return cluster_ids


class ClusteringBanditEnv(BaseEnvironment):
    """Standard multi-user clustering bandit environment."""

    def __init__(
        self,
        n_arms: int = 25,
        dim: int = 20,
        n_users: int = 50,
        n_clusters: int = 5,
        total_arms: int = 200,
        noise_std: float = 1.0,
        theta_scale: float = 1.0,
        theta_distribution: str = "normal",
        theta_distribution_params: Optional[Dict[str, Any]] = None,
        item_distribution: str = "normal",
        item_distribution_params: Optional[Dict[str, Any]] = None,
        candidate_policy: str = "fixed_pool",
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
    ):
        self._n_arms = n_arms
        self._dim = dim
        self._n_users = n_users
        self._n_clusters = n_clusters
        self._total_arms = total_arms
        self._noise_std = noise_std
        self._rng = np.random.RandomState(seed)
        self._theta_distribution = theta_distribution
        self._theta_distribution_params = dict(theta_distribution_params or {})
        self._item_distribution = item_distribution
        self._item_distribution_params = dict(item_distribution_params or {})
        self._candidate_policy = _validate_candidate_policy(candidate_policy)

        self._arm_pool = sample_feature_matrix(
            total_arms,
            dim,
            self._rng,
            distribution=item_distribution,
            params=self._item_distribution_params,
        )
        self._cluster_centres = sample_feature_matrix(
            n_clusters,
            dim,
            self._rng,
            distribution=theta_distribution,
            params=self._theta_distribution_params,
            scale=theta_scale,
        )

        self._user_cluster_ids = _balanced_cluster_ids(n_users, n_clusters)
        self._user_thetas = self._cluster_centres[self._user_cluster_ids].copy()

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                arrival,
                n_users=n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

        self._current_user: int = -1
        self._current_items: Optional[np.ndarray] = None
        self._current_indices: Optional[np.ndarray] = None
        self._current_context: Optional[ArmContext] = None
        self._generation: int = 0
        self._fresh_menu_counter: int = 0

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
    def n_clusters(self) -> int:
        return self._n_clusters

    @property
    def current_user_id(self) -> int:
        return self._current_user

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_items = None
        self._current_indices = None
        self._current_context = None
        self._fresh_menu_counter = 0
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError(
                f"ClusteringBanditEnv task ids must be integer user ids, got {task_id!r}"
            )
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        candidate_ids = None
        if self._candidate_policy == "fresh":
            indices, index_list, suffixes = self._fresh_menu_parts()
            menu_id = self._fresh_menu_counter
            self._fresh_menu_counter += 1
            prefix = f"fresh:{self._generation}:{menu_id}:"
            candidate_ids = [prefix + suffix for suffix in suffixes]
            features = sample_feature_matrix(
                self._n_arms,
                self._dim,
                self._rng,
                distribution=self._item_distribution,
                params=self._item_distribution_params,
            )
        else:
            indices = self._rng.choice(self._total_arms, self._n_arms, replace=False)
            # Integer-array indexing already returns an independent array.
            features = self._arm_pool[indices]
        meta = {
            "item_indices": (
                list(index_list) if self._candidate_policy == "fresh" else indices.tolist()
            ),
            "candidate_policy": self._candidate_policy,
            "candidate_scope": (
                "interaction" if self._candidate_policy == "fresh" else "global_pool"
            ),
        }
        if candidate_ids is not None:
            meta["candidate_ids"] = candidate_ids
        return ArmContext(features=features, user_id=user_id, meta=meta)

    def _fresh_menu_parts(self):
        # Fixed for a given n_arms: the index array, its list form and the
        # string suffixes of the candidate ids. Built once, used every round.
        parts = getattr(self, "_fresh_parts", None)
        if parts is None or len(parts[1]) != self._n_arms:
            index_list = list(range(self._n_arms))
            parts = (
                np.arange(self._n_arms, dtype=np.int64),
                index_list,
                [str(index) for index in index_list],
            )
            self._fresh_parts = parts
        return parts

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        """Sample all contexts for ``task_set`` before resolving outcomes."""
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = _TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(_public_context(ctx) for ctx in private_contexts),
            token=token,
        )

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch:
        return prepare_event_payload_batch(
            self, self._generation, event_batch, self._context_for_task
        )

    def _resolve_context(self, ctx: ArmContext, action: int) -> StepResult:
        uid = self._validate_task_id(ctx.task_id)
        action, available = resolve_context_action(action, ctx)

        user_theta = self._user_thetas[uid]
        items = ctx.features
        mean_r = float(items[action] @ user_theta)
        reward = float(mean_r + self._rng.randn() * self._noise_std)

        expected_all = items @ user_theta
        offered = expected_all if available is None else expected_all[available]
        best = int(np.argmax(offered))
        opt_action = best if available is None else int(available[best])
        opt_reward = float(expected_all[opt_action])

        cluster = int(self._user_cluster_ids[uid])
        idx = ctx.meta.get("item_indices")
        candidate_ids = ctx.meta.get("candidate_ids")

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "mean_reward": mean_r,
                "user_id": uid,
                "true_cluster": cluster,
                "item_indices": list(idx) if idx is not None else None,
                "candidate_ids": (
                    list(candidate_ids) if candidate_ids is not None else None
                ),
                "candidate_policy": self._candidate_policy,
                "mean_arm_reward": float(np.mean(offered)),
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = batch.token
        if not isinstance(token, _TaskSetBatchToken) or token.owner is not self:
            raise ValueError("ObservationBatch was not prepared by this environment")
        if token.generation != self._generation:
            raise RuntimeError("ObservationBatch belongs to a previous environment generation")
        if token.resolved:
            raise RuntimeError("ObservationBatch has already been resolved")
        if token.task_set.task_ids != batch.task_set.task_ids:
            raise ValueError("ObservationBatch task set does not match its token")
        action_values = _validated_actions(actions, token.contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(ctx, action) for ctx, action in zip(token.contexts, action_values)
        )

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        return resolve_event_payload_batch(
            self,
            self._generation,
            batch,
            actions,
            self._resolve_context,
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        private_context = self._context_for_task(self._current_user)
        self._current_context = private_context
        self._current_items = private_context.features
        if self._candidate_policy == "fresh":
            self._current_indices = self._fresh_menu_parts()[0].copy()
        else:
            self._current_indices = np.asarray(
                private_context.meta["item_indices"], dtype=np.int64
            )
        return _public_context(private_context)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        self._current_items = None
        self._current_indices = None
        return result

    def get_ground_truth(self) -> Dict[str, Any]:
        return {
            "user_cluster_ids": self._user_cluster_ids.copy(),
            "user_thetas": self._user_thetas.copy(),
            "cluster_centres": self._cluster_centres.copy(),
            "arm_pool": (
                None if self._candidate_policy == "fresh" else self._arm_pool.copy()
            ),
            "theta_distribution": self._theta_distribution,
            "theta_distribution_params": dict(self._theta_distribution_params),
            "item_distribution": self._item_distribution,
            "item_distribution_params": dict(self._item_distribution_params),
            "candidate_policy": self._candidate_policy,
            "candidate_scope": (
                "interaction" if self._candidate_policy == "fresh" else "global_pool"
            ),
            "candidate_identity": (
                "interaction_unique"
                if self._candidate_policy == "fresh"
                else "persistent_item_id"
            ),
        }


class HeterogeneousItemEnv(BaseEnvironment):
    """Clustering bandit with latent user clusters and latent item clusters."""

    def __init__(
        self,
        n_arms: int = 25,
        dim: int = 20,
        n_users: int = 50,
        n_user_clusters: int = 5,
        n_item_clusters: int = 3,
        total_arms: int = 200,
        noise_std: float = 1.0,
        theta_scale: float = 1.0,
        partial_agreement: bool = True,
        theta_distribution: str = "normal",
        theta_distribution_params: Optional[Dict[str, Any]] = None,
        item_distribution: str = "normal",
        item_distribution_params: Optional[Dict[str, Any]] = None,
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
    ):
        self._n_arms = n_arms
        self._dim = dim
        self._n_users = n_users
        self._n_uclusters = n_user_clusters
        self._n_iclusters = n_item_clusters
        self._total_arms = total_arms
        self._noise_std = noise_std
        self._rng = np.random.RandomState(seed)
        self._theta_distribution = theta_distribution
        self._theta_distribution_params = dict(theta_distribution_params or {})
        self._item_distribution = item_distribution
        self._item_distribution_params = dict(item_distribution_params or {})

        self._arm_pool = sample_feature_matrix(
            total_arms,
            dim,
            self._rng,
            distribution=item_distribution,
            params=self._item_distribution_params,
        )
        self._item_cluster_ids = np.arange(total_arms) % n_item_clusters

        self._user_cluster_ids = _balanced_cluster_ids(n_users, n_user_clusters)

        if partial_agreement:
            base = sample_feature_vector(
                dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
                scale=theta_scale,
            )
            self._cross_theta = np.tile(base, (n_user_clusters, n_item_clusters, 1))
            for item_cluster in range(n_item_clusters):
                deviating_cluster = item_cluster % n_user_clusters
                self._cross_theta[deviating_cluster, item_cluster] = sample_feature_vector(
                    dim,
                    self._rng,
                    distribution=theta_distribution,
                    params=self._theta_distribution_params,
                    scale=theta_scale,
                )
        else:
            self._cross_theta = sample_feature_matrix(
                n_user_clusters * n_item_clusters,
                dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
                scale=theta_scale,
            ).reshape(n_user_clusters, n_item_clusters, dim)

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                arrival,
                n_users=n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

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

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_items = None
        self._current_indices = None
        self._current_context = None
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("HeterogeneousItemEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        indices = self._rng.choice(self._total_arms, self._n_arms, replace=False)
        return ArmContext(
            # Integer-array indexing already returns an independent array.
            features=self._arm_pool[indices],
            user_id=user_id,
            meta={
                "item_indices": indices.tolist(),
                "item_clusters": self._item_cluster_ids[indices].tolist(),
            },
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = _TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(_public_context(ctx) for ctx in private_contexts),
            token=token,
        )

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch:
        return prepare_event_payload_batch(
            self, self._generation, event_batch, self._context_for_task
        )

    def _resolve_context(self, ctx: ArmContext, action: int) -> StepResult:
        uid = self._validate_task_id(ctx.task_id)
        action, available = resolve_context_action(action, ctx)

        user_cluster = int(self._user_cluster_ids[uid])
        items = ctx.features
        item_clusters = np.asarray(ctx.meta["item_clusters"], dtype=np.int64)
        chosen_item_cluster = int(item_clusters[action])
        theta = self._cross_theta[user_cluster, chosen_item_cluster]

        mean_r = float(items[action] @ theta)
        reward = float(mean_r + self._rng.randn() * self._noise_std)
        theta_by_arm = self._cross_theta[user_cluster, item_clusters]
        expected_all = np.einsum("ij,ij->i", items, theta_by_arm)
        offered = expected_all if available is None else expected_all[available]
        best = int(np.argmax(offered))
        opt_action = best if available is None else int(available[best])
        opt_reward = float(expected_all[opt_action])

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "mean_reward": mean_r,
                "user_id": uid,
                "true_user_cluster": user_cluster,
                "item_cluster_chosen": chosen_item_cluster,
                "mean_arm_reward": float(np.mean(offered)),
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = batch.token
        if not isinstance(token, _TaskSetBatchToken) or token.owner is not self:
            raise ValueError("ObservationBatch was not prepared by this environment")
        if token.generation != self._generation:
            raise RuntimeError("ObservationBatch belongs to a previous environment generation")
        if token.resolved:
            raise RuntimeError("ObservationBatch has already been resolved")
        if token.task_set.task_ids != batch.task_set.task_ids:
            raise ValueError("ObservationBatch task set does not match its token")
        action_values = _validated_actions(actions, token.contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(ctx, action) for ctx, action in zip(token.contexts, action_values)
        )

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        return resolve_event_payload_batch(
            self,
            self._generation,
            batch,
            actions,
            self._resolve_context,
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        private_context = self._context_for_task(self._current_user)
        self._current_context = private_context
        self._current_items = private_context.features
        self._current_indices = np.asarray(private_context.meta["item_indices"], dtype=np.int64)
        return _public_context(private_context)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        self._current_items = None
        self._current_indices = None
        return result

    def get_ground_truth(self):
        return {
            "user_cluster_ids": self._user_cluster_ids.copy(),
            "item_cluster_ids": self._item_cluster_ids.copy(),
            "cross_theta": self._cross_theta.copy(),
            "arm_pool": self._arm_pool.copy(),
            "theta_distribution": self._theta_distribution,
            "theta_distribution_params": dict(self._theta_distribution_params),
            "item_distribution": self._item_distribution,
            "item_distribution_params": dict(self._item_distribution_params),
        }
