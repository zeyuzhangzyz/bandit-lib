"""Replayable historical-feedback streams for offline bandit evaluation.

The existing :class:`~bandit_docker_eval.data.loaders.DataBundle` interaction
matrix stores recommendation/rating triplets.  A triplet is *not* sufficient
for statistically valid off-policy evaluation: a logged bandit event also
needs the candidate set and, for importance weighting, the probability with
which the logging policy chose the displayed action.

This module keeps that distinction explicit.  Dataset plugins can attach any
re-iterable object implementing ``iter_events()`` and ``spec`` to
``DataBundle.logged_feedback``.  The built-in in-memory and item-candidate
sources cover common tabular logs without forcing a large event stream to be
materialized as Python objects.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Hashable, Iterable, Iterator, Mapping, Optional, Protocol, Sequence

import numpy as np

from ..core.types import ArmContext


def _as_finite_vector(values: Any, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


def _as_integral_vector(values: Any, *, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    normalized = []
    for value in raw.tolist():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must contain integer values")
        numeric = float(value)
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise TypeError(f"{name} must contain integer values")
        normalized.append(int(numeric))
    return np.asarray(normalized, dtype=np.int64)


def copy_context(context: ArmContext, *, dim: Optional[int] = None) -> ArmContext:
    """Return an agent-safe copy of a logged context.

    Event sources are replayed for several agents and seeds.  Copying prevents
    one agent from mutating the source or changing a later run.
    """

    features = np.asarray(context.features)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("logged context features must have shape (n_actions, dim)")
    if not np.all(np.isfinite(features)):
        raise ValueError("logged context features must contain only finite values")
    if dim is not None:
        if dim <= 0 or dim > features.shape[1]:
            raise ValueError(f"cannot truncate context dim {features.shape[1]} to {dim}")
        features = features[:, :dim]
    return ArmContext(
        features=features.copy(),
        user_id=context.user_id,
        task_id=context.task_id,
        meta=deepcopy(context.meta),
    )


@dataclass(frozen=True)
class LoggedBanditEvent:
    """One event from a contextual-bandit interaction log.

    ``logged_action`` is a *local index* into ``context.features``.  Only its
    reward was observed.  ``propensity`` is the probability assigned to that
    action by the behavior/logging policy.  Full ``behavior_probabilities``
    are optional, but enable a stronger overlap/support check.

    ``reward_estimates`` contains an externally supplied reward-model estimate
    for every candidate action.  It is required by direct-method and doubly
    robust estimators; the evaluator never fits a reward model on the same log
    implicitly, which avoids hidden target leakage.
    """

    context: ArmContext
    logged_action: int
    reward: float
    propensity: Optional[float] = None
    behavior_probabilities: Optional[np.ndarray] = None
    reward_estimates: Optional[np.ndarray] = None
    timestamp: Optional[float] = None
    event_id: Optional[Hashable] = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        context = copy_context(self.context)
        object.__setattr__(self, "context", context)
        n_actions = int(context.features.shape[0])

        if isinstance(self.logged_action, bool) or not isinstance(self.logged_action, Integral):
            raise TypeError("logged_action must be an integer local action index")
        action = int(self.logged_action)
        if not 0 <= action < n_actions:
            raise ValueError(f"logged_action={action} out of [0, {n_actions})")
        object.__setattr__(self, "logged_action", action)

        reward = float(self.reward)
        if not np.isfinite(reward):
            raise ValueError("logged reward must be finite")
        object.__setattr__(self, "reward", reward)

        behavior = None
        if self.behavior_probabilities is not None:
            behavior = _as_finite_vector(
                self.behavior_probabilities,
                name="behavior_probabilities",
                size=n_actions,
            )
            if np.any(behavior < 0.0) or not np.isclose(
                float(np.sum(behavior)), 1.0, rtol=1e-7, atol=1e-9
            ):
                raise ValueError("behavior_probabilities must be a probability vector")
            object.__setattr__(self, "behavior_probabilities", behavior)

        propensity = self.propensity
        if propensity is None and behavior is not None:
            propensity = float(behavior[action])
        if propensity is not None:
            propensity = float(propensity)
            if not np.isfinite(propensity) or not 0.0 < propensity <= 1.0:
                raise ValueError("propensity must be finite and in (0, 1]")
            if behavior is not None and not np.isclose(
                propensity, float(behavior[action]), rtol=1e-7, atol=1e-9
            ):
                raise ValueError(
                    "propensity must equal behavior_probabilities[logged_action]"
                )
            object.__setattr__(self, "propensity", propensity)

        if self.reward_estimates is not None:
            estimates = _as_finite_vector(
                self.reward_estimates,
                name="reward_estimates",
                size=n_actions,
            )
            object.__setattr__(self, "reward_estimates", estimates)

        if self.timestamp is not None:
            if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, Real):
                raise TypeError("timestamp must be a finite numeric value")
            timestamp = float(self.timestamp)
            if not np.isfinite(timestamp):
                raise ValueError("timestamp must be finite")
            object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "meta", deepcopy(dict(self.meta)))


@dataclass(frozen=True)
class LoggedStreamSpec:
    """Static information needed to construct an agent before replay starts."""

    dim: int
    max_n_actions: int
    n_events: Optional[int] = None
    task_ids: Sequence[Hashable] = field(default_factory=tuple)
    has_propensities: Optional[bool] = None
    has_reward_estimates: Optional[bool] = None
    has_timestamps: Optional[bool] = None
    candidate_semantics: str = "local_candidates"

    def __post_init__(self) -> None:
        for name, value in (
            ("dim", self.dim),
            ("max_n_actions", self.max_n_actions),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"logged stream {name} must be an integer")
        if self.n_events is not None and (
            isinstance(self.n_events, bool) or not isinstance(self.n_events, Integral)
        ):
            raise TypeError("logged stream n_events must be an integer")
        if int(self.dim) <= 0:
            raise ValueError("logged stream dim must be positive")
        if int(self.max_n_actions) <= 0:
            raise ValueError("logged stream max_n_actions must be positive")
        if self.n_events is not None and int(self.n_events) < 0:
            raise ValueError("logged stream n_events must be non-negative")
        object.__setattr__(self, "dim", int(self.dim))
        object.__setattr__(self, "max_n_actions", int(self.max_n_actions))
        if self.n_events is not None:
            object.__setattr__(self, "n_events", int(self.n_events))
        task_ids = tuple(self.task_ids)
        try:
            unique_tasks = set(task_ids)
        except TypeError as exc:
            raise TypeError("logged stream task_ids must be hashable") from exc
        if len(unique_tasks) != len(task_ids):
            raise ValueError("logged stream task_ids must be unique")
        object.__setattr__(self, "task_ids", task_ids)


class ReplayableLoggedBanditStream(Protocol):
    """Structural protocol for a source that can be replayed more than once."""

    @property
    def spec(self) -> LoggedStreamSpec: ...

    def iter_events(self) -> Iterable[LoggedBanditEvent]: ...

    def describe(self) -> Mapping[str, Any]: ...


class InMemoryLoggedBanditStream:
    """Small, fully materialized logged-feedback source."""

    def __init__(
        self,
        events: Iterable[LoggedBanditEvent],
        *,
        name: str = "in_memory",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._events = tuple(events)
        self._name = str(name)
        self._metadata = deepcopy(dict(metadata or {}))
        if self._events:
            dims = {int(event.context.features.shape[1]) for event in self._events}
            if len(dims) != 1:
                raise ValueError("all logged contexts must use the same feature dimension")
            task_ids = tuple(
                dict.fromkeys(
                    event.context.task_id
                    for event in self._events
                    if event.context.task_id is not None
                )
            )
            self._spec = LoggedStreamSpec(
                dim=dims.pop(),
                max_n_actions=max(event.context.features.shape[0] for event in self._events),
                n_events=len(self._events),
                task_ids=task_ids,
                has_propensities=all(event.propensity is not None for event in self._events),
                has_reward_estimates=all(
                    event.reward_estimates is not None for event in self._events
                ),
                has_timestamps=all(event.timestamp is not None for event in self._events),
            )
        else:
            raise ValueError("an in-memory logged stream must contain at least one event")

    @property
    def spec(self) -> LoggedStreamSpec:
        return self._spec

    def iter_events(self) -> Iterator[LoggedBanditEvent]:
        return iter(self._events)

    def describe(self) -> Mapping[str, Any]:
        return {
            "name": self._name,
            "source_type": "in_memory",
            "n_events": len(self._events),
            **deepcopy(self._metadata),
        }


class ItemCandidateLoggedBanditStream:
    """Columnar adapter for logs with per-event candidate item ids.

    Parameters are array-like with one entry per event.  Candidate sets may
    have different sizes.  ``logged_actions`` are local candidate positions;
    use :meth:`from_logged_item_ids` when the raw log stores global item ids.
    """

    def __init__(
        self,
        *,
        item_features: np.ndarray,
        candidate_item_ids: Sequence[Sequence[int]],
        logged_actions: Sequence[int],
        rewards: Sequence[float],
        propensities: Optional[Sequence[float]] = None,
        user_ids: Optional[Sequence[int]] = None,
        task_ids: Optional[Sequence[Hashable]] = None,
        timestamps: Optional[Sequence[float]] = None,
        behavior_probabilities: Optional[Sequence[Sequence[float]]] = None,
        reward_estimates: Optional[Sequence[Sequence[float]]] = None,
        event_ids: Optional[Sequence[Hashable]] = None,
        event_meta: Optional[Sequence[Mapping[str, Any]]] = None,
        name: str = "item_candidates",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        features = np.asarray(item_features)
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("item_features must have shape (n_items, dim)")
        if not np.all(np.isfinite(features)):
            raise ValueError("item_features must contain only finite values")
        self._item_features = features.copy()
        self._candidates = tuple(
            _as_integral_vector(values, name=f"candidate_item_ids[{idx}]")
            for idx, values in enumerate(candidate_item_ids)
        )
        self._actions = _as_integral_vector(logged_actions, name="logged_actions")
        self._rewards = np.asarray(rewards, dtype=float).copy()
        self._n = len(self._candidates)
        if self._n == 0:
            raise ValueError("candidate_item_ids must contain at least one event")
        if self._actions.shape != (self._n,) or self._rewards.shape != (self._n,):
            raise ValueError("logged_actions and rewards must be one-dimensional event columns")
        if not np.all(np.isfinite(self._rewards)):
            raise ValueError("rewards must contain only finite values")

        columns = {
            "logged_actions": self._actions,
            "rewards": self._rewards,
            "propensities": propensities,
            "user_ids": user_ids,
            "task_ids": task_ids,
            "timestamps": timestamps,
            "behavior_probabilities": behavior_probabilities,
            "reward_estimates": reward_estimates,
            "event_ids": event_ids,
            "event_meta": event_meta,
        }
        for label, values in columns.items():
            if values is not None and len(values) != self._n:
                raise ValueError(f"{label} must contain {self._n} entries")

        for idx, candidates in enumerate(self._candidates):
            if candidates.ndim != 1 or candidates.size == 0:
                raise ValueError(f"candidate_item_ids[{idx}] must be a non-empty vector")
            if len(set(candidates.tolist())) != len(candidates):
                raise ValueError(f"candidate_item_ids[{idx}] contains duplicate item ids")
            if np.any(candidates < 0) or np.any(candidates >= features.shape[0]):
                raise ValueError(f"candidate_item_ids[{idx}] contains an out-of-range item id")
            action = int(self._actions[idx])
            if not 0 <= action < len(candidates):
                raise ValueError(f"logged_actions[{idx}] is outside its candidate set")

        self._propensities = (
            None if propensities is None else np.asarray(propensities, dtype=float).copy()
        )
        if self._propensities is not None and self._propensities.shape != (self._n,):
            raise ValueError("propensities must be a one-dimensional event column")
        self._user_ids = (
            None
            if user_ids is None
            else tuple(_as_integral_vector(user_ids, name="user_ids").tolist())
        )
        self._task_ids = None if task_ids is None else tuple(task_ids)
        self._timestamps = (
            None if timestamps is None else np.asarray(timestamps, dtype=float).copy()
        )
        if self._timestamps is not None and self._timestamps.shape != (self._n,):
            raise ValueError("timestamps must be a one-dimensional event column")
        self._behavior = (
            None
            if behavior_probabilities is None
            else tuple(np.asarray(values, dtype=float).copy() for values in behavior_probabilities)
        )
        self._estimates = (
            None
            if reward_estimates is None
            else tuple(np.asarray(values, dtype=float).copy() for values in reward_estimates)
        )
        self._event_ids = None if event_ids is None else tuple(event_ids)
        self._event_meta = (
            None
            if event_meta is None
            else tuple(deepcopy(dict(values)) for values in event_meta)
        )
        self._name = str(name)
        self._metadata = deepcopy(dict(metadata or {}))

        observed_tasks = self._task_ids if self._task_ids is not None else self._user_ids
        unique_tasks = tuple(dict.fromkeys(observed_tasks or ()))
        self._spec = LoggedStreamSpec(
            dim=features.shape[1],
            max_n_actions=max(len(values) for values in self._candidates),
            n_events=self._n,
            task_ids=unique_tasks,
            has_propensities=propensities is not None,
            has_reward_estimates=reward_estimates is not None,
            has_timestamps=timestamps is not None,
        )

    @classmethod
    def from_logged_item_ids(
        cls,
        *,
        logged_item_ids: Sequence[int],
        candidate_item_ids: Sequence[Sequence[int]],
        **kwargs: Any,
    ) -> "ItemCandidateLoggedBanditStream":
        if len(logged_item_ids) != len(candidate_item_ids):
            raise ValueError("logged_item_ids must align with candidate_item_ids")
        actions = []
        normalized_logged = _as_integral_vector(logged_item_ids, name="logged_item_ids")
        for idx, (logged_item, candidates) in enumerate(
            zip(normalized_logged, candidate_item_ids)
        ):
            normalized_candidates = _as_integral_vector(
                candidates, name=f"candidate_item_ids[{idx}]"
            )
            positions = np.flatnonzero(normalized_candidates == int(logged_item))
            if len(positions) != 1:
                raise ValueError(
                    f"logged_item_ids[{idx}] must occur exactly once in its candidate set"
                )
            actions.append(int(positions[0]))
        return cls(
            candidate_item_ids=candidate_item_ids,
            logged_actions=actions,
            **kwargs,
        )

    @property
    def spec(self) -> LoggedStreamSpec:
        return self._spec

    def iter_events(self) -> Iterator[LoggedBanditEvent]:
        for idx, candidates in enumerate(self._candidates):
            user_id = None if self._user_ids is None else self._user_ids[idx]
            task_id = (
                self._task_ids[idx]
                if self._task_ids is not None
                else user_id
            )
            context_meta = deepcopy(dict(self._event_meta[idx])) if self._event_meta else {}
            context_meta.setdefault("item_indices", candidates.tolist())
            yield LoggedBanditEvent(
                context=ArmContext(
                    features=self._item_features[candidates],
                    user_id=user_id,
                    task_id=task_id,
                    meta=context_meta,
                ),
                logged_action=int(self._actions[idx]),
                reward=float(self._rewards[idx]),
                propensity=(
                    None if self._propensities is None else float(self._propensities[idx])
                ),
                behavior_probabilities=(
                    None if self._behavior is None else self._behavior[idx]
                ),
                reward_estimates=(None if self._estimates is None else self._estimates[idx]),
                timestamp=(None if self._timestamps is None else float(self._timestamps[idx])),
                event_id=(None if self._event_ids is None else self._event_ids[idx]),
            )

    def describe(self) -> Mapping[str, Any]:
        return {
            "name": self._name,
            "source_type": "item_candidates",
            "n_events": self._n,
            "candidate_sets": "logged",
            **deepcopy(self._metadata),
        }


class InteractionTripletReplayStream:
    """Explicit compatibility adapter for historical ``(user,item,reward)`` data.

    The adapter constructs negative candidates deterministically and inserts
    the logged item at a random local position.  It cannot recover the true
    exposure set or logging policy, so its metadata marks results as
    exploratory.  Importance estimators remain unavailable unless callers
    explicitly provide an assumed propensity.
    """

    def __init__(
        self,
        data: Any,
        *,
        n_arms: int,
        seed: int,
        assumed_propensity: Optional[float] = None,
    ) -> None:
        interactions = np.asarray(data.interactions)
        if interactions.ndim != 2 or interactions.shape[1] < 3 or len(interactions) == 0:
            raise ValueError("legacy triplet replay requires a non-empty (N, >=3) matrix")
        item_features = np.asarray(data.item_features)
        if not 1 <= int(n_arms) <= item_features.shape[0]:
            raise ValueError("n_arms must be in [1, n_items] for triplet replay")
        if assumed_propensity is not None:
            assumed_propensity = float(assumed_propensity)
            if not np.isfinite(assumed_propensity) or not 0.0 < assumed_propensity <= 1.0:
                raise ValueError("assumed_propensity must be in (0, 1]")

        self._interactions = interactions.copy()
        self._features = item_features.copy()
        self._n_users = int(data.user_features.shape[0])
        self._n_arms = int(n_arms)
        self._seed = int(seed)
        self._assumed_propensity = assumed_propensity
        timestamps = dict(getattr(data, "meta", {}) or {}).get("interaction_timestamps")
        if timestamps is not None and len(timestamps) != len(interactions):
            raise ValueError("interaction_timestamps must align with interactions")
        self._timestamps = None if timestamps is None else np.asarray(timestamps, dtype=float).copy()
        self._name = str(getattr(data, "name", "legacy_triplets"))
        self._spec = LoggedStreamSpec(
            dim=item_features.shape[1],
            max_n_actions=self._n_arms,
            n_events=len(interactions),
            task_ids=tuple(range(self._n_users)),
            has_propensities=assumed_propensity is not None,
            has_reward_estimates=False,
            has_timestamps=timestamps is not None,
            candidate_semantics="synthetic_negative_candidates",
        )

    @property
    def spec(self) -> LoggedStreamSpec:
        return self._spec

    def iter_events(self) -> Iterator[LoggedBanditEvent]:
        rng = np.random.RandomState(self._seed)
        n_items = self._features.shape[0]
        for idx, row in enumerate(self._interactions):
            identifiers = _as_integral_vector(row[:2], name=f"interaction[{idx}, :2]")
            user_id, logged_item = int(identifiers[0]), int(identifiers[1])
            reward = float(row[2])
            if not 0 <= user_id < self._n_users:
                raise ValueError(f"interaction {idx} contains invalid user id {user_id}")
            if not 0 <= logged_item < n_items:
                raise ValueError(f"interaction {idx} contains invalid item id {logged_item}")

            if self._n_arms == 1:
                candidates = np.array([logged_item], dtype=np.int64)
                logged_action = 0
            else:
                # Sample from [0, n_items-1) and map around the logged item;
                # this avoids allocating an O(n_items) exclusion array.
                negatives = rng.choice(n_items - 1, self._n_arms - 1, replace=False)
                negatives = negatives + (negatives >= logged_item)
                logged_action = int(rng.randint(self._n_arms))
                candidates = np.empty(self._n_arms, dtype=np.int64)
                candidates[:logged_action] = negatives[:logged_action]
                candidates[logged_action] = logged_item
                candidates[logged_action + 1 :] = negatives[logged_action:]

            behavior = None
            if self._assumed_propensity is not None and np.isclose(
                self._assumed_propensity, 1.0 / self._n_arms
            ):
                behavior = np.full(self._n_arms, 1.0 / self._n_arms)
            yield LoggedBanditEvent(
                context=ArmContext(
                    features=self._features[candidates],
                    user_id=user_id,
                    task_id=user_id,
                    meta={
                        "item_indices": candidates.tolist(),
                        "synthetic_candidate_set": True,
                    },
                ),
                logged_action=logged_action,
                reward=reward,
                propensity=self._assumed_propensity,
                behavior_probabilities=behavior,
                timestamp=(None if self._timestamps is None else self._timestamps[idx]),
                event_id=idx,
                meta={"source_row": idx},
            )

    def describe(self) -> Mapping[str, Any]:
        warnings = [
            "candidate sets were synthesized from rating triplets, not logged exposures",
            "the logging policy is unknown; replay estimates are exploratory",
        ]
        if self._assumed_propensity is not None:
            warnings.append("behavior propensity is a caller-supplied assumption")
        return {
            "name": self._name,
            "source_type": "legacy_interaction_triplets",
            "n_events": len(self._interactions),
            "candidate_seed": self._seed,
            "n_arms": self._n_arms,
            "candidate_sets": "synthetic",
            "logging_policy": "assumed" if self._assumed_propensity is not None else "unknown",
            "assumed_propensity": self._assumed_propensity,
            "validity": "exploratory_only",
            "validity_warnings": warnings,
        }


class TruncatedLoggedBanditStream:
    """Feature-dimension view over another replayable stream."""

    def __init__(self, source: ReplayableLoggedBanditStream, dim: int) -> None:
        if not 0 < int(dim) <= source.spec.dim:
            raise ValueError("logged stream truncation dim is out of range")
        self._source = source
        self._dim = int(dim)
        spec = source.spec
        self._spec = LoggedStreamSpec(
            dim=self._dim,
            max_n_actions=spec.max_n_actions,
            n_events=spec.n_events,
            task_ids=spec.task_ids,
            has_propensities=spec.has_propensities,
            has_reward_estimates=spec.has_reward_estimates,
            has_timestamps=spec.has_timestamps,
            candidate_semantics=spec.candidate_semantics,
        )

    @property
    def spec(self) -> LoggedStreamSpec:
        return self._spec

    def iter_events(self) -> Iterator[LoggedBanditEvent]:
        for event in self._source.iter_events():
            yield LoggedBanditEvent(
                context=copy_context(event.context, dim=self._dim),
                logged_action=event.logged_action,
                reward=event.reward,
                propensity=event.propensity,
                behavior_probabilities=event.behavior_probabilities,
                reward_estimates=event.reward_estimates,
                timestamp=event.timestamp,
                event_id=event.event_id,
                meta=event.meta,
            )

    def describe(self) -> Mapping[str, Any]:
        return {**dict(self._source.describe()), "truncated_dim": self._dim}


def validate_logged_stream(source: Any) -> ReplayableLoggedBanditStream:
    """Validate the minimal re-iterable source contract without consuming it."""

    if not callable(getattr(source, "iter_events", None)):
        raise TypeError("logged_feedback must provide iter_events()")
    spec = getattr(source, "spec", None)
    if not isinstance(spec, LoggedStreamSpec):
        raise TypeError("logged_feedback.spec must be a LoggedStreamSpec")
    if not callable(getattr(source, "describe", None)):
        raise TypeError("logged_feedback must provide describe()")
    return source


__all__ = [
    "InMemoryLoggedBanditStream",
    "InteractionTripletReplayStream",
    "ItemCandidateLoggedBanditStream",
    "LoggedBanditEvent",
    "LoggedStreamSpec",
    "ReplayableLoggedBanditStream",
    "TruncatedLoggedBanditStream",
    "copy_context",
    "validate_logged_stream",
]
