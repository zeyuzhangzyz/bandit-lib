"""Small shared helpers for built-in atomic task-set environments."""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Sequence, Tuple

from ..core.types import ArmContext, ObservationBatch, TaskSet


@dataclass
class TaskSetBatchToken:
    owner: Any
    generation: int
    task_set: TaskSet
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
    normalized = []
    for action, context in zip(values, contexts):
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        value = int(action)
        n_available = int(context.features.shape[0])
        if not 0 <= value < n_available:
            raise ValueError(f"action={value} out of [0, {n_available})")
        normalized.append(value)
    return tuple(normalized)
