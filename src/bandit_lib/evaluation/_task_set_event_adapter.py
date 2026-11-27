"""Adapt atomic task-set environments to repeated event batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from ..core.types import EventBatch, EventObservationBatch, TaskSet


@dataclass
class _PreparedChunk:
    start: int
    stop: int
    batch: Any


@dataclass
class _EventAdapterToken:
    owner: Any
    event_batch: EventBatch
    chunks: Tuple[_PreparedChunk, ...]
    resolved: bool = False


class TaskSetEventBatchAdapter:
    """Use unique contiguous task-set chunks without inventing fake task ids.

    Repeated task ids start a new internal chunk. Context and resolution order
    remains exactly the public occurrence order. The wrapped environment must
    allow more than one prepared native batch to be outstanding; built-in atomic
    environments do.
    """

    def __init__(self, env: Any) -> None:
        self.env = env

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch:
        chunks: List[_PreparedChunk] = []
        contexts: List[Any] = []
        start = 0
        while start < len(event_batch):
            seen = set()
            stop = start
            while stop < len(event_batch):
                task_id = event_batch.occurrences[stop].task_id
                if task_id in seen:
                    break
                seen.add(task_id)
                stop += 1
            task_ids = tuple(
                occurrence.task_id for occurrence in event_batch.occurrences[start:stop]
            )
            task_set = TaskSet(
                task_ids,
                {
                    **dict(event_batch.meta),
                    "slot_index": event_batch.slot_index,
                    "event_batch_adapter": True,
                },
            )
            batch = self.env.prepare_task_set(task_set)
            self._validate_task_batch(batch, task_set)
            chunks.append(_PreparedChunk(start, stop, batch))
            contexts.extend(tuple(batch.contexts))
            start = stop

        token = _EventAdapterToken(self, event_batch, tuple(chunks))
        return EventObservationBatch(event_batch, tuple(contexts), token)

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
    ) -> Tuple[Any, ...]:
        token = batch.token
        if not isinstance(token, _EventAdapterToken) or token.owner is not self:
            raise ValueError("event observation batch was not prepared by this adapter")
        if token.resolved:
            raise RuntimeError("event observation batch has already been resolved")
        if token.event_batch != batch.event_batch:
            raise ValueError("event observation batch does not match its token")
        values = tuple(actions)
        if len(values) != len(batch.contexts):
            raise ValueError("actions must align one-to-one with event contexts")

        results: List[Any] = []
        for chunk in token.chunks:
            chunk_actions = values[chunk.start : chunk.stop]
            chunk_results = tuple(self.env.resolve_task_set(chunk.batch, chunk_actions))
            if len(chunk_results) != chunk.stop - chunk.start:
                raise ValueError("environment results must align with the adapted task-set chunk")
            results.extend(chunk_results)
        token.resolved = True
        return tuple(results)

    @staticmethod
    def _validate_task_batch(batch: Any, task_set: TaskSet) -> None:
        try:
            batch_task_ids = tuple(batch.task_set.task_ids)
            contexts = tuple(batch.contexts)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                "prepare_task_set() must return an ObservationBatch-like object"
            ) from exc
        if batch_task_ids != task_set.task_ids or len(contexts) != len(task_set):
            raise ValueError("adapted task-set observations do not align with the request")


__all__ = ["TaskSetEventBatchAdapter"]
