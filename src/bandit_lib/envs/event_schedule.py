"""Schedules for ordered arrival events with replacement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from numbers import Integral
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from ..core.types import EventBatch, TaskOccurrence


def _task_catalog(
    n_tasks: Optional[int], task_ids: Optional[Sequence[Hashable]]
) -> Tuple[Hashable, ...]:
    if task_ids is None:
        if (
            n_tasks is None
            or isinstance(n_tasks, bool)
            or not isinstance(n_tasks, Integral)
            or int(n_tasks) <= 0
        ):
            raise ValueError("provide positive n_tasks or non-empty task_ids")
        return tuple(range(int(n_tasks)))
    values = tuple(task_ids)
    if not values:
        raise ValueError("task_ids must not be empty")
    if len(set(values)) != len(values):
        raise ValueError("task_ids must be unique")
    if n_tasks is not None and int(n_tasks) != len(values):
        raise ValueError("n_tasks must match len(task_ids)")
    return values


class EventBatchSchedule(ABC):
    """Generate one possibly empty, repeated-user arrival batch per slot."""

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        task_ids: Optional[Sequence[Hashable]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.task_ids = _task_catalog(n_tasks, task_ids)
        self.n_tasks = len(self.task_ids)
        self.n_users = self.n_tasks
        self._rng = np.random.RandomState(seed)
        self._slot = 0
        self._next_event_id = 0

    @abstractmethod
    def next_event_batch(self) -> EventBatch:
        ...

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._slot = 0
        self._next_event_id = 0

    def _batch(self, task_ids: Sequence[Hashable], **meta: Any) -> EventBatch:
        self._slot += 1
        occurrences = []
        for ordinal, task_id in enumerate(task_ids):
            occurrences.append(
                TaskOccurrence(
                    event_id=self._next_event_id,
                    task_id=task_id,
                    slot_index=self._slot,
                    ordinal=ordinal,
                )
            )
            self._next_event_id += 1
        return EventBatch(self._slot, tuple(occurrences), meta)


class IIDEventSchedule(EventBatchSchedule):
    """Sample a configurable event count and i.i.d. tasks with replacement."""

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        task_ids: Optional[Sequence[Hashable]] = None,
        arrival_count: Any = 1,
        probabilities: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(n_tasks=n_tasks, task_ids=task_ids, seed=seed)
        self._count_spec = self._normalize_count(arrival_count)
        self._probabilities = self._normalize_probabilities(probabilities)

    @staticmethod
    def _normalize_count(value: Any) -> Dict[str, Any]:
        if isinstance(value, bool):
            raise ValueError("arrival_count must not be boolean")
        if isinstance(value, Integral):
            if int(value) < 0:
                raise ValueError("fixed arrival_count must be non-negative")
            return {"kind": "fixed", "value": int(value)}
        if not isinstance(value, Mapping):
            raise TypeError("arrival_count must be an integer or mapping")
        raw = dict(value)
        kind = str(raw.get("kind", "fixed")).lower()
        allowed = {
            "fixed": {"kind", "value"},
            "poisson": {"kind", "rate"},
            "uniform": {"kind", "low", "high"},
        }
        if kind not in allowed:
            raise ValueError("arrival_count.kind must be fixed, poisson, or uniform")
        unknown = set(raw) - allowed[kind]
        if unknown:
            raise ValueError(f"unknown {kind} arrival_count fields: {sorted(unknown)}")
        if kind == "fixed":
            count = raw.get("value", 1)
            if isinstance(count, bool) or not isinstance(count, Integral) or int(count) < 0:
                raise ValueError("fixed arrival_count.value must be a non-negative integer")
            return {"kind": kind, "value": int(count)}
        if kind == "poisson":
            rate = float(raw.get("rate", 1.0))
            if not np.isfinite(rate) or rate < 0:
                raise ValueError("poisson arrival_count.rate must be finite and non-negative")
            return {"kind": kind, "rate": rate}
        low, high = raw.get("low", 0), raw.get("high", 1)
        if any(isinstance(item, bool) or not isinstance(item, Integral) for item in (low, high)):
            raise ValueError("uniform arrival_count bounds must be integers")
        low, high = int(low), int(high)
        if low < 0 or high < low:
            raise ValueError("uniform arrival_count requires 0 <= low <= high")
        return {"kind": kind, "low": low, "high": high}

    def _normalize_probabilities(
        self, probabilities: Optional[Sequence[float]]
    ) -> np.ndarray:
        if probabilities is None:
            return np.full(self.n_tasks, 1.0 / self.n_tasks)
        values = np.asarray(probabilities, dtype=float)
        if values.shape != (self.n_tasks,) or np.any(~np.isfinite(values)):
            raise ValueError(f"probabilities must be finite with shape ({self.n_tasks},)")
        if np.any(values < 0.0) or float(np.sum(values)) <= 0.0:
            raise ValueError("probabilities must be non-negative with positive sum")
        return values / np.sum(values)

    def _sample_count(self) -> int:
        kind = self._count_spec["kind"]
        if kind == "fixed":
            return int(self._count_spec["value"])
        if kind == "poisson":
            return int(self._rng.poisson(self._count_spec["rate"]))
        return int(self._rng.randint(self._count_spec["low"], self._count_spec["high"] + 1))

    def next_event_batch(self) -> EventBatch:
        count = self._sample_count()
        indices = self._rng.choice(
            self.n_tasks,
            size=count,
            replace=True,
            p=self._probabilities,
        )
        tasks = tuple(self.task_ids[int(index)] for index in np.asarray(indices).reshape(-1))
        return self._batch(
            tasks,
            schedule="iid_with_replacement",
            arrival_count=dict(self._count_spec),
        )

    def get_probabilities(self) -> np.ndarray:
        return self._probabilities.copy()


class ScriptedEventBatches(EventBatchSchedule):
    """Replay explicit per-slot task occurrences, including duplicates."""

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        batches: Sequence[Sequence[Hashable]],
        task_ids: Optional[Sequence[Hashable]] = None,
        cycle: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(n_tasks=n_tasks, task_ids=task_ids, seed=seed)
        if not batches:
            raise ValueError("batches must not be empty")
        allowed = set(self.task_ids)
        self._batches = tuple(tuple(batch) for batch in batches)
        unknown = {task for batch in self._batches for task in batch if task not in allowed}
        if unknown:
            raise ValueError(f"batches contain unknown task ids: {sorted(unknown, key=str)}")
        self.cycle = bool(cycle)
        self._position = 0

    def next_event_batch(self) -> EventBatch:
        if self._position >= len(self._batches):
            if not self.cycle:
                raise StopIteration
            self._position = 0
        tasks = self._batches[self._position]
        self._position += 1
        return self._batch(tasks, schedule="scripted_events")

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        self._position = 0


EVENT_SCHEDULE_REGISTRY: Dict[str, Type[EventBatchSchedule]] = {
    "iid_events": IIDEventSchedule,
    "iid_with_replacement": IIDEventSchedule,
    "scripted_events": ScriptedEventBatches,
}


def register_event_schedule(name: str, cls: Optional[Type[EventBatchSchedule]] = None):
    if cls is not None:
        EVENT_SCHEDULE_REGISTRY[name] = cls
        return cls

    def _decorator(inner: Type[EventBatchSchedule]) -> Type[EventBatchSchedule]:
        EVENT_SCHEDULE_REGISTRY[name] = inner
        return inner

    return _decorator


def unregister_event_schedule(name: str) -> None:
    EVENT_SCHEDULE_REGISTRY.pop(name, None)


def get_event_schedule(name: str) -> Type[EventBatchSchedule]:
    try:
        return EVENT_SCHEDULE_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"Event schedule {name!r} is not registered; available: "
            f"{sorted(EVENT_SCHEDULE_REGISTRY)}"
        ) from exc


def list_event_schedules() -> List[str]:
    return sorted(EVENT_SCHEDULE_REGISTRY)


def create_event_schedule(
    name: str,
    n_tasks: Optional[int] = None,
    *,
    task_ids: Optional[Sequence[Hashable]] = None,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> EventBatchSchedule:
    cls = get_event_schedule(name)
    schedule = cls(
        n_tasks=n_tasks,
        task_ids=task_ids,
        seed=seed,
        **kwargs,
    )
    if tuple(schedule.task_ids) != _task_catalog(n_tasks, task_ids):
        raise ValueError("event schedule exposes a different task identity space")
    if not callable(getattr(schedule, "next_event_batch", None)):
        raise TypeError("event schedule must provide next_event_batch()")
    return schedule


__all__ = [
    "EVENT_SCHEDULE_REGISTRY",
    "EventBatchSchedule",
    "IIDEventSchedule",
    "ScriptedEventBatches",
    "create_event_schedule",
    "get_event_schedule",
    "list_event_schedules",
    "register_event_schedule",
    "unregister_event_schedule",
]
