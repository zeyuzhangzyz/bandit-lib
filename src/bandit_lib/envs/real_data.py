"""
Real-data environments driven by a ``DataBundle``.

Converts offline user-item data (MovieLens, Yelp, Last.fm, …) into a
controlled online bandit simulation. Rating triplets alone are not logged-bandit replay.
"""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core._actions import context_available_actions, validate_context_action
from ..core.env import BaseEnvironment
from ..core.types import (
    ArmContext,
    EventBatch,
    EventObservationBatch,
    ObservationBatch,
    StepResult,
    TaskSet,
)
from ..data.loaders import DataBundle
from ._task_set import (
    prepare_event_payload_batch,
    resolve_event_payload_batch,
)
from ._task_set import (
    validated_actions as _validated_actions,
)
from .arrival import BaseArrival, create_arrival


@dataclass
class _TaskSetBatchToken:
    owner: Any
    generation: int
    task_set: TaskSet
    contexts: Tuple[ArmContext, ...]
    resolved: bool = False


def _public_context(ctx: ArmContext) -> ArmContext:
    """Copy an observation so agent-side mutation cannot alter ground truth."""
    return ArmContext(
        features=ctx.features.copy(),
        user_id=ctx.user_id,
        meta=deepcopy(ctx.meta),
        task_id=ctx.task_id,
    )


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
    arrival : str or BaseArrival
    seed : int or None
    """

    def __init__(
        self,
        data: DataBundle,
        n_arms: int = 25,
        reward_mode: str = "lookup",
        noise_std: float = 0.0,
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
    ):
        if reward_mode not in ("lookup", "linear"):
            raise ValueError(f"reward_mode must be 'lookup' or 'linear', got '{reward_mode}'")
        self._data = data
        self._n_arms = n_arms
        self._reward_mode = reward_mode
        self._noise_std = noise_std
        self._rng = np.random.RandomState(seed)

        n_users = data.user_features.shape[0]
        self._n_users = n_users
        self._dim = data.item_features.shape[1]
        self._n_items_total = data.item_features.shape[0]

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            kw = dict(arrival_params or {})
            # For frequency arrival, compute counts from interactions
            if arrival == "frequency" and "counts" not in kw:
                interactions = data.training_interactions
                if interactions is not None and interactions.shape[0] > 0:
                    user_ids = interactions[:, 0].astype(int)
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
        self._user_ratings: Dict[int, np.ndarray] = {}
        evaluation_interactions = data.evaluation_interactions
        if evaluation_interactions is not None and evaluation_interactions.shape[0] > 0:
            from collections import defaultdict

            per_user: Dict[int, list] = defaultdict(list)
            for row in evaluation_interactions:
                uid_key, iid_key, rating = int(row[0]), int(row[1]), float(row[2])
                self._reward_lookup[(uid_key, iid_key)] = rating
                per_user[uid_key].append(iid_key)
            self._user_items = {
                uid: np.array(sorted(set(iids)), dtype=np.int64) for uid, iids in per_user.items()
            }
            self._user_ratings = {
                uid: np.asarray(
                    [self._reward_lookup[(uid, int(item_id))] for item_id in item_ids],
                    dtype=np.float64,
                )
                for uid, item_ids in self._user_items.items()
            }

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
            raise TypeError(f"RealDataEnv task ids must be integer user ids, got {task_id!r}")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)

        if self._reward_mode == "lookup" and user_id in self._user_items:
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
            # Integer-array indexing already returns an independent array.
            features=self._data.item_features[indices],
            user_id=user_id,
            meta={"item_indices": indices.tolist(), "dataset": self._data.name},
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        """Sample all task contexts before resolving any action."""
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
        available = context_available_actions(ctx)
        action = validate_context_action(action, ctx)

        items = ctx.features
        idx = np.asarray(ctx.meta["item_indices"], dtype=np.int64)
        user_feat = self._data.user_features[uid]

        if self._reward_mode == "linear":
            # 范式 A: pure linear model, user_features treated as θ*
            all_r = items @ user_feat
        elif self._reward_lookup:
            # 范式 B: real ratings from log, dot-product fallback for missing
            all_r = items @ user_feat
            rated_items = self._user_items.get(uid)
            if rated_items is not None and rated_items.size:
                positions = np.searchsorted(rated_items, idx)
                candidates = np.flatnonzero(positions < rated_items.size)
                observed = candidates[
                    rated_items[positions[candidates]] == idx[candidates]
                ]
                all_r[observed] = self._user_ratings[uid][positions[observed]]
        else:
            all_r = items @ user_feat

        mean_r = float(all_r[action])
        noise = self._rng.randn() * self._noise_std if self._noise_std > 0 else 0.0
        reward = mean_r + noise

        opt_action = int(available[int(np.argmax(all_r[available]))])
        opt_reward = float(all_r[opt_action])

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "user_id": uid,
                "mean_reward": mean_r,
                # Mean over all arm rewards this round — enables accurate
                # NormalizedRegretTracker (CLUB-style NRR).
                "mean_arm_reward": float(np.mean(all_r[available])),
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
