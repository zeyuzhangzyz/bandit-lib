"""Shared validation for action ids and dynamic candidate menus."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .types import ArmContext


def _validated_arm_count(n_arms: int) -> int:
    if isinstance(n_arms, bool) or not isinstance(n_arms, Integral):
        raise TypeError("n_arms must be an integer")
    value = int(n_arms)
    if value < 1:
        raise ValueError("n_arms must be positive")
    return value


def _normalize_explicit_actions(
    available_actions: Sequence[int],
    *,
    n_arms: Optional[int],
) -> np.ndarray:
    try:
        values = tuple(available_actions)
    except TypeError as exc:
        raise TypeError("available_actions must be a sequence of integers") from exc
    if not values:
        raise ValueError("available_actions must not be empty")

    normalized = []
    for action in values:
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("available_actions must contain only integer action ids")
        value = int(action)
        if value < 0 or (n_arms is not None and value >= n_arms):
            if n_arms is None:
                raise ValueError("available action ids must be non-negative")
            raise ValueError(f"available action={value} out of [0, {n_arms})")
        normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise ValueError("available_actions must not contain duplicates")
    return np.asarray(normalized, dtype=np.int64)


def normalize_available_actions(
    available_actions: Optional[Sequence[int]],
    *,
    n_arms: int,
) -> np.ndarray:
    """Return a validated, ordered set of action ids."""

    arm_count = _validated_arm_count(n_arms)
    if available_actions is None:
        return np.arange(arm_count, dtype=np.int64)
    return _normalize_explicit_actions(available_actions, n_arms=arm_count)


def resolve_action_candidates(
    context: np.ndarray,
    available_actions: Optional[Sequence[int]],
    *,
    n_arms: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align candidate feature rows with their returned action ids.

    With ``available_actions``, ``context`` must contain the full configured arm
    table and action ids select rows from it. A prefiltered context must omit the
    mask, in which case its first axis defines local action ids.
    """

    features = np.asarray(context)
    actions = resolve_action_ids(features, available_actions, n_arms=n_arms)
    if features.ndim == 1:
        return actions, np.broadcast_to(features, (actions.size, features.size))
    if available_actions is None:
        return actions, features
    return actions, features[actions]


def resolve_action_ids(
    context: np.ndarray,
    available_actions: Optional[Sequence[int]],
    *,
    n_arms: int,
) -> np.ndarray:
    """Resolve returned action ids without materializing candidate feature rows."""

    arm_count = _validated_arm_count(n_arms)
    features = np.asarray(context)
    if features.ndim == 0:
        raise ValueError("context must have an arm axis or be a one-dimensional vector")
    if features.ndim == 1:
        if available_actions is None:
            return np.arange(arm_count, dtype=np.int64)
        return _normalize_explicit_actions(available_actions, n_arms=arm_count)

    n_rows = int(features.shape[0])
    if n_rows < 1:
        raise ValueError("context must contain at least one candidate row")
    if available_actions is None:
        if n_rows > arm_count:
            raise ValueError(
                f"context has {n_rows} candidate rows but agent supports n_arms={arm_count}"
            )
        return np.arange(n_rows, dtype=np.int64)
    if n_rows != arm_count:
        raise ValueError(
            "context with available_actions must contain one row per configured arm; "
            "prefiltered contexts must omit available_actions"
        )
    return _normalize_explicit_actions(available_actions, n_arms=arm_count)


def context_available_actions(context: ArmContext) -> np.ndarray:
    """Return the ordered action ids available in an ``ArmContext``."""

    features = np.asarray(context.features)
    if features.ndim < 2 or features.shape[0] < 1:
        raise ValueError("ArmContext.features must contain at least one candidate row")
    return normalize_available_actions(
        context.meta.get("available_actions"),
        n_arms=int(features.shape[0]),
    )


def resolve_context_action(action: int, context: ArmContext):
    """Validate ``action`` and return ``(action, available)``.

    ``available`` is ``None`` when every row of ``context.features`` may be
    chosen (no ``available_actions`` in the metadata), so callers can reduce
    over the whole row set without building an index array; otherwise it is the
    array returned by :func:`context_available_actions`. Errors are those of
    :func:`validate_context_action`.
    """
    features = context.features
    if (
        context.meta.get("available_actions") is None
        and isinstance(features, np.ndarray)
        and features.ndim == 2
        and features.shape[0] >= 1
    ):
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        value = int(action)
        if not 0 <= value < features.shape[0]:
            raise ValueError(f"action={value} out of [0, {features.shape[0]})")
        return value, None
    available = context_available_actions(context)
    return validate_context_action(action, context), available


def validate_context_action(action: int, context: ArmContext) -> int:
    """Validate one selected action against a context's dynamic candidate set."""

    if isinstance(action, bool) or not isinstance(action, Integral):
        raise TypeError("action must be an integer arm index")
    value = int(action)
    features = np.asarray(context.features)
    if features.ndim == 0:
        raise ValueError("ArmContext.features must expose a feature vector or arm table")
    if features.ndim == 1:
        raw_available = context.meta.get("available_actions")
        if raw_available is None:
            if value < 0:
                raise ValueError("action must be non-negative")
            return value
        available = _normalize_explicit_actions(raw_available, n_arms=None)
        if not np.any(available == value):
            raise ValueError(f"action={value} is not in available_actions")
        return value

    available = context_available_actions(context)
    if not np.any(available == value):
        if context.meta.get("available_actions") is None:
            raise ValueError(f"action={value} out of [0, {len(available)})")
        raise ValueError(f"action={value} is not in available_actions")
    return value


__all__ = [
    "context_available_actions",
    "normalize_available_actions",
    "resolve_action_candidates",
    "resolve_action_ids",
    "validate_context_action",
]
