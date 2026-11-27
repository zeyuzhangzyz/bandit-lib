"""Periodic offline-style routing-table baseline."""

from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, Hashable, Iterable, Optional, Tuple

import numpy as np

from ..core._actions import normalize_available_actions
from ..core.agent import BaseBanditAgent
from ..core.types import ArmContext
from .params import ParamSpec


class PeriodicOfflineRouteAgent(BaseBanditAgent):
    """Rebuild a frozen task/item reward table after each feedback cycle.

    The agent continuously accumulates released feedback, but decisions use only
    the last published routing table.  Once ``update_interval`` additional
    interactions have arrived, all currently available sufficient statistics are
    published atomically.  The table stores empirical means for ``(task, item)``
    pairs and falls back through item, task, and global means for unseen routes.

    This is intentionally a simple offline-style baseline: it has no confidence
    bonus and does not update its deployed policy between refits.  Environment
    feedback delivery and this policy-refit cadence remain independent.
    """

    PARAMS = (
        ParamSpec(
            "update_interval",
            100,
            int,
            "Released feedback interactions between offline routing-table refits.",
        ),
        ParamSpec(
            "prior_reward",
            0.0,
            float,
            "Cold-start score before a matching task, item, or global mean exists.",
        ),
    )

    @classmethod
    def param_specs(cls) -> Tuple[ParamSpec, ...]:
        return cls.PARAMS

    def __init__(
        self,
        n_arms: int,
        dim: int,
        *,
        update_interval: int = 100,
        prior_reward: float = 0.0,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(update_interval, bool) or not isinstance(update_interval, Integral):
            raise TypeError("update_interval must be a positive integer")
        if int(update_interval) <= 0:
            raise ValueError("update_interval must be a positive integer")
        try:
            prior_reward = float(prior_reward)
        except (TypeError, ValueError) as exc:
            raise TypeError("prior_reward must be a finite number") from exc
        if not np.isfinite(prior_reward):
            raise ValueError("prior_reward must be finite")

        self.update_interval = int(update_interval)
        self.prior_reward = prior_reward
        self._seed = seed
        super().__init__(
            n_arms=n_arms,
            dim=dim,
            update_interval=self.update_interval,
            prior_reward=self.prior_reward,
            seed=seed,
            **kwargs,
        )
        self.reset()

    @staticmethod
    def _hashable(value: Any, name: str) -> Hashable:
        if isinstance(value, np.generic):
            value = value.item()
        try:
            hash(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be hashable, got {value!r}") from exc
        return value

    def _task_key(self, ctx: ArmContext) -> Hashable:
        value = ctx.task_id if ctx.task_id is not None else ctx.user_id
        return self._hashable(value, "task id")

    def _candidate_keys(self, ctx: ArmContext) -> Tuple[Hashable, ...]:
        features = np.asarray(ctx.features)
        n_available = int(features.shape[0]) if features.ndim >= 2 else int(self.n_arms)
        if n_available <= 0:
            raise ValueError("context must expose at least one available arm")

        meta = ctx.meta or {}
        raw_items = meta.get("candidate_ids")
        if raw_items is None and meta.get("candidate_scope") == "interaction":
            raise ValueError(
                "interaction-scoped candidates must expose unique candidate_ids"
            )
        if raw_items is None:
            raw_items = meta.get("item_indices")
        if raw_items is None:
            return tuple(range(n_available))
        items = tuple(raw_items)
        if len(items) != n_available:
            raise ValueError("context meta['item_indices'] must align with available arms")
        return tuple(self._hashable(item, "item id") for item in items)

    def select_arm(self, ctx: ArmContext) -> int:
        task = self._task_key(ctx)
        items = self._candidate_keys(ctx)
        actions = normalize_available_actions(
            ctx.meta.get("available_actions"),
            n_arms=len(items),
        )
        global_score = self._published_global_mean
        task_score = self._published_task_means.get(task, global_score)
        scores = np.fromiter(
            (
                self._published_routes.get(
                    (task, item),
                    self._published_item_means.get(item, task_score),
                )
                for item in (items[int(action)] for action in actions)
            ),
            dtype=float,
            count=len(actions),
        )
        best = np.flatnonzero(scores == np.max(scores))
        return int(actions[int(self._rng.choice(best))])

    def _record(self, ctx: ArmContext, action: int, reward: float) -> None:
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        items = self._candidate_keys(ctx)
        action = int(action)
        if not 0 <= action < len(items):
            raise ValueError(f"action={action} out of [0, {len(items)})")
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")

        task = self._task_key(ctx)
        item = items[action]
        route = (task, item)
        self._route_sums[route] = self._route_sums.get(route, 0.0) + reward
        self._route_counts[route] = self._route_counts.get(route, 0) + 1
        self._item_sums[item] = self._item_sums.get(item, 0.0) + reward
        self._item_counts[item] = self._item_counts.get(item, 0) + 1
        self._task_sums[task] = self._task_sums.get(task, 0.0) + reward
        self._task_counts[task] = self._task_counts.get(task, 0) + 1
        self._reward_sum += reward
        self._feedback_seen += 1

    def _maybe_refit(self) -> None:
        if self._feedback_seen < self._next_refit:
            return
        self._published_routes = {
            key: total / self._route_counts[key] for key, total in self._route_sums.items()
        }
        self._published_item_means = {
            key: total / self._item_counts[key] for key, total in self._item_sums.items()
        }
        self._published_task_means = {
            key: total / self._task_counts[key] for key, total in self._task_sums.items()
        }
        self._published_global_mean = self._reward_sum / self._feedback_seen
        self._last_refit_at = self._feedback_seen
        self._refit_count += 1
        self._next_refit = (
            self._feedback_seen // self.update_interval + 1
        ) * self.update_interval

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        self._record(ctx, action, reward)
        self._maybe_refit()

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        observed = False
        for ctx, action, reward in samples:
            self._record(ctx, action, reward)
            observed = True
        if observed:
            self._maybe_refit()

    @property
    def routing_table(self) -> Dict[Tuple[Hashable, Hashable], float]:
        """Return a copy of the currently deployed task/item table."""
        return dict(self._published_routes)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "feedback_seen": self._feedback_seen,
            "offline_refits": self._refit_count,
            "last_refit_at": self._last_refit_at,
            "staged_feedback": self._feedback_seen - self._last_refit_at,
            "route_entries": len(self._published_routes),
            "item_entries": len(self._published_item_means),
            "task_entries": len(self._published_task_means),
            "deployed_global_mean": self._published_global_mean,
            "update_interval": self.update_interval,
        }

    def reset(self) -> None:
        self._rng = np.random.RandomState(self._seed)
        self._route_sums: Dict[Tuple[Hashable, Hashable], float] = {}
        self._route_counts: Dict[Tuple[Hashable, Hashable], int] = {}
        self._item_sums: Dict[Hashable, float] = {}
        self._item_counts: Dict[Hashable, int] = {}
        self._task_sums: Dict[Hashable, float] = {}
        self._task_counts: Dict[Hashable, int] = {}
        self._reward_sum = 0.0
        self._feedback_seen = 0
        self._refit_count = 0
        self._last_refit_at = 0
        self._next_refit = self.update_interval
        self._published_routes: Dict[Tuple[Hashable, Hashable], float] = {}
        self._published_item_means: Dict[Hashable, float] = {}
        self._published_task_means: Dict[Hashable, float] = {}
        self._published_global_mean = self.prior_reward


__all__ = ["PeriodicOfflineRouteAgent"]
