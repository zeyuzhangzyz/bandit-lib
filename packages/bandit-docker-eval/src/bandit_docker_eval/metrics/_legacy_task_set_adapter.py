"""Isolated compatibility adapter for pre-task-set environments.

The canonical evaluator only speaks public task-set/event methods.  All
knowledge of the historical arrival implementation lives here so new
environments never need to expose private state.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, Optional

from ..core.types import ObservationBatch, TaskId, TaskSet
from ..envs.participation import ScriptedArrival


class LegacyTaskSetEnvironmentAdapter:
    """Expose event-at-a-time task control for a legacy environment.

    Multi-user legacy environments are supported when they expose the old
    arrival slot.  A legacy single-task environment without an arrival model
    is also supported for task id ``0``.  The adapter is deliberately not an
    atomic :class:`TaskSetEnvironment`: it cannot keep more than one legacy
    context pending, so the evaluator records this path as a downgrade.
    """

    def __init__(self, env: Any, n_tasks: int) -> None:
        if not callable(getattr(env, "get_context", None)) or not callable(
            getattr(env, "step", None)
        ):
            raise TypeError("legacy task-set compatibility requires get_context() and step()")
        self.env = env
        self.n_tasks = int(n_tasks)
        self._uses_arrival = hasattr(env, "_arrival")
        declared_tasks = getattr(env, "n_users", None)
        if not self._uses_arrival and declared_tasks not in (None, 1):
            raise TypeError(
                "environment lacks the atomic task-set protocol and cannot be "
                "adapted because it has multiple tasks but no legacy arrival model"
            )
        self._declared_tasks: Optional[int] = (
            int(declared_tasks) if declared_tasks is not None else None
        )
        self._original_arrival: Any = None
        self._scripted: Optional[ScriptedArrival] = None
        self._active = False
        self._pending: Optional[ObservationBatch] = None

    def __enter__(self) -> "LegacyTaskSetEnvironmentAdapter":
        if self._active:
            raise RuntimeError("legacy task-set adapter is already active")
        self._active = True
        try:
            if self._uses_arrival:
                self._original_arrival = getattr(self.env, "_arrival")
                self._scripted = ScriptedArrival(n_users=self.n_tasks)
                setattr(self.env, "_arrival", self._scripted)
            self.env.reset()
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if not self._active:
            return
        if self._uses_arrival:
            setattr(self.env, "_arrival", self._original_arrival)
        self._pending = None
        self._scripted = None
        self._active = False

    def _legacy_user_id(self, task_id: TaskId) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError(
                "legacy multi-user environments only support integer task ids; "
                "implement prepare_task_set/resolve_task_set for opaque ids"
            )
        user_id = int(task_id)
        limit = self._declared_tasks if self._declared_tasks is not None else self.n_tasks
        if not 0 <= user_id < limit:
            raise ValueError(f"task_id={user_id} out of [0, {limit})")
        return user_id

    def prepare_event(self, task_id: TaskId) -> ObservationBatch:
        if not self._active:
            raise RuntimeError("legacy task-set adapter must be used as a context manager")
        if self._pending is not None:
            raise RuntimeError("resolve the pending legacy event before preparing another")

        if self._uses_arrival:
            user_id = self._legacy_user_id(task_id)
            assert self._scripted is not None
            self._scripted.push(user_id)
        elif task_id != 0:
            raise ValueError("a legacy single-task environment only supports task id 0")

        context = self.env.get_context()
        observed_id = getattr(context, "task_id", None)
        if observed_id is not None and observed_id != task_id:
            raise RuntimeError(
                f"legacy environment returned task_id={observed_id!r}, expected {task_id!r}"
            )
        batch = ObservationBatch(task_set=TaskSet((task_id,)), contexts=(context,), token=self)
        self._pending = batch
        return batch

    def resolve_event(self, batch: ObservationBatch, action: int) -> Any:
        if batch.token is not self or batch is not self._pending:
            raise ValueError("batch is not the pending event from this legacy adapter")
        result = self.env.step(int(action))
        self._pending = None
        return result


__all__ = ["LegacyTaskSetEnvironmentAdapter"]
