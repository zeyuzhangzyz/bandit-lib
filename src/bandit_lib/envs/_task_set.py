"""Small shared helpers for built-in atomic task-set environments."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Tuple

from ..core._actions import validate_context_action
from ..core.types import (
    ArmContext,
    EventBatch,
    EventObservationBatch,
    ObservationBatch,
    TaskSet,
)


@dataclass
class TaskSetBatchToken:
    owner: Any
    generation: int
    task_set: TaskSet
    payloads: Tuple[Any, ...]
    resolved: bool = False


@dataclass
class EventBatchToken:
    owner: Any
    generation: int
    event_batch: EventBatch
    payloads: Tuple[Any, ...]
    resolved: bool = False


def public_context(context: ArmContext) -> ArmContext:
    """Return an agent-facing copy isolated from a pending private outcome."""
    return ArmContext(
        features=context.features.copy(),
        user_id=context.user_id,
        meta=deepcopy(context.meta),
        task_id=context.task_id,
    )


def validate_token(owner: Any, generation: int, batch: ObservationBatch) -> TaskSetBatchToken:
    """Validate one opaque batch token before its actions are checked."""
    token = batch.token
    if not isinstance(token, TaskSetBatchToken) or token.owner is not owner:
        raise ValueError("ObservationBatch was not prepared by this environment")
    if token.generation != generation:
        raise RuntimeError("ObservationBatch belongs to a previous environment generation")
    if token.resolved:
        raise RuntimeError("ObservationBatch has already been resolved")
    if token.task_set.task_ids != batch.task_set.task_ids:
        raise ValueError("ObservationBatch task set does not match its token")
    return token


def validated_actions(
    actions: Sequence[int], contexts: Sequence[ArmContext]
) -> Tuple[int, ...]:
    values = tuple(actions)
    if len(values) != len(contexts):
        raise ValueError("actions must align one-to-one with batch contexts")
    return tuple(
        validate_context_action(action, context)
        for action, context in zip(values, contexts)
    )


def prepare_event_payload_batch(
    owner: Any,
    generation: int,
    event_batch: EventBatch,
    payload_for_task: Callable[[Any], Any],
    *,
    context_for_payload: Callable[[Any], ArmContext] = lambda payload: payload,
) -> EventObservationBatch:
    """Prepare repeated occurrences directly without unique-task chunking."""
    if not isinstance(event_batch, EventBatch):
        raise TypeError("event_batch must be an EventBatch")
    payloads = tuple(
        payload_for_task(occurrence.task_id) for occurrence in event_batch.occurrences
    )
    private_contexts = tuple(context_for_payload(payload) for payload in payloads)
    token = EventBatchToken(owner, generation, event_batch, payloads)
    return EventObservationBatch(
        event_batch=event_batch,
        contexts=tuple(public_context(context) for context in private_contexts),
        token=token,
    )


def validate_event_token(
    owner: Any, generation: int, batch: EventObservationBatch
) -> EventBatchToken:
    """Validate one opaque repeated-event token before resolving actions."""
    token = batch.token
    if not isinstance(token, EventBatchToken) or token.owner is not owner:
        raise ValueError("EventObservationBatch was not prepared by this environment")
    if token.generation != generation:
        raise RuntimeError("EventObservationBatch belongs to a previous environment generation")
    if token.resolved:
        raise RuntimeError("EventObservationBatch has already been resolved")
    requested = token.event_batch
    returned = batch.event_batch
    if (
        requested.slot_index != returned.slot_index
        or tuple(item.event_id for item in requested.occurrences)
        != tuple(item.event_id for item in returned.occurrences)
        or requested.task_ids != returned.task_ids
    ):
        raise ValueError("EventObservationBatch does not match its token")
    return token


def resolve_event_payload_batch(
    owner: Any,
    generation: int,
    batch: EventObservationBatch,
    actions: Sequence[int],
    resolve_payload: Callable[[Any, int], Any],
    *,
    context_for_payload: Callable[[Any], ArmContext] = lambda payload: payload,
) -> Tuple[Any, ...]:
    """Resolve direct event payloads in occurrence order."""
    token = validate_event_token(owner, generation, batch)
    private_contexts = tuple(context_for_payload(payload) for payload in token.payloads)
    normalized = validated_actions(actions, private_contexts)
    token.resolved = True
    return tuple(
        resolve_payload(payload, action)
        for payload, action in zip(token.payloads, normalized)
    )
