"""Contained compatibility adapter for historical arrival-driven environments.

This is the only task-set module allowed to replace ``env._arrival``.  The
canonical evaluator sees a small prepare/resolve interface and never mutates
environment internals itself.  Because legacy environments keep only one
pending context, this adapter deliberately supports singleton event execution
only; it cannot emulate an atomic task-set decision barrier.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, Optional, Sequence

from ..core.types import ObservationBatch, TaskSet
from ..envs.participation import ScriptedArrival


class LegacyTaskSetEnvironmentAdapter:
    """Adapt a historical scalar environment one event at a time."""

    def __init__(self, env: Any, n_tasks: int) -> None:
        if not callable(getattr(env, "get_context", None)) or not callable(
            getattr(env, "step", None)
        ):
            raise TypeError("legacy task-set compatibility requires get_context() and step()")
        self.n_tasks = int(n_tasks)
        self._uses_arrival = hasattr(env, "_arrival")
        n_users = getattr(env, "n_users", None)
        if self._uses_arrival and n_users is None:
            raise TypeError("legacy task-set execution requires env.n_users")
        if not self._uses_arrival and n_users not in (None, 1):
            raise TypeError(
                "environment has multiple tasks but neither the atomic task-set "
                "protocol nor a legacy arrival model"
            )
        self.env = env
        self._declared_tasks = int(n_users) if n_users is not None else None
        self._scripted = ScriptedArrival(n_users=int(n_users)) if self._uses_arrival else None
        self._original_arrival: Any = None
        self._pending: Optional[ObservationBatch] = None
        self._active = False

    def __enter__(self) -> "LegacyTaskSetEnvironmentAdapter":
        if self._active:
            raise RuntimeError("legacy task-set adapter is already active")
        if self._uses_arrival:
            self._original_arrival = self.env._arrival
            self.env._arrival = self._scripted
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._active and self._uses_arrival:
            self.env._arrival = self._original_arrival
        self._pending = None
        self._active = False

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        if not self._active:
            raise RuntimeError("legacy task-set adapter must be used as a context manager")
        if self._pending is not None:
            raise RuntimeError("resolve the pending legacy observation before preparing another")
        if len(task_set) > 1:
            raise ValueError(
                "a legacy environment cannot provide an atomic multi-task observation; "
                "use decision_barrier='event' or implement the native task-set protocol"
            )
        if not task_set.task_ids:
            return ObservationBatch(task_set=task_set, contexts=(), token=self)

        task_id = task_set.task_ids[0]
        if self._uses_arrival:
            if isinstance(task_id, bool) or not isinstance(task_id, Integral):
                raise TypeError(
                    "legacy multi-user environments only support integer task ids; "
                    "implement prepare_task_set/resolve_task_set for opaque ids"
                )
            user_id = int(task_id)
            limit = self._declared_tasks if self._declared_tasks is not None else self.n_tasks
            if not 0 <= user_id < limit:
                raise ValueError(f"task_id={user_id} out of [0, {limit})")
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
        batch = ObservationBatch(task_set=task_set, contexts=(context,), token=self)
        self._pending = batch
        return batch

    def resolve_task_set(self, batch: ObservationBatch, actions: Sequence[int]) -> Sequence[Any]:
        if batch.token is not self or batch is not self._pending:
            raise ValueError("batch is not the pending observation from this adapter")
        action_values = tuple(actions)
        if len(action_values) != 1:
            raise ValueError("legacy singleton batches require exactly one action")
        result = self.env.step(int(action_values[0]))
        self._pending = None
        return (result,)


__all__ = ["LegacyTaskSetEnvironmentAdapter"]
