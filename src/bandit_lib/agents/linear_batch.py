"""Public bounded-memory NumPy kernels for linear bandit agents.

These helpers optimize regular frozen ``B x K x d`` decision batches.  They do
not define feedback delivery, pending-state, or model/structure update semantics;
agents and evaluators keep those concerns explicit.
"""

from __future__ import annotations

from numbers import Integral
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

from ..core.types import ArmContext

BATCH_CHUNK_SIZE = 2048


def context_chunks(
    contexts: Sequence[ArmContext], chunk_size: int = BATCH_CHUNK_SIZE
) -> Iterator[Tuple[ArmContext, ...]]:
    """Yield bounded tuple chunks without changing context order."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral):
        raise TypeError("chunk_size must be an integer")
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be positive")
    values = tuple(contexts)
    for start in range(0, len(values), int(chunk_size)):
        yield values[start : start + int(chunk_size)]


def dense_feature_batch(
    contexts: Sequence[ArmContext],
    *,
    dim: int,
    n_arms: Optional[int] = None,
    require_all_actions: bool = False,
) -> Optional[np.ndarray]:
    """Stack a regular ``B x K x d`` block, or request scalar fallback."""

    if not contexts:
        return np.empty((0, int(n_arms or 0), dim), dtype=np.float64)
    first = np.asarray(contexts[0].features)
    if first.ndim != 2 or first.shape[1] != dim:
        return None
    expected_arms = int(first.shape[0]) if n_arms is None else int(n_arms)
    expected_shape = (expected_arms, dim)
    arrays = []
    for context in contexts:
        if require_all_actions and context.meta.get("available_actions") is not None:
            return None
        features = np.asarray(context.features)
        if features.shape != expected_shape:
            return None
        arrays.append(np.asarray(features, dtype=np.float64))
    return np.stack(arrays, axis=0)


def shared_ucb_actions(
    features: np.ndarray,
    theta: np.ndarray,
    inverse: np.ndarray,
    alpha: float,
    *,
    sqrt_width: bool = True,
) -> np.ndarray:
    """Score a regular batch against one shared linear posterior."""

    means = features @ theta
    if alpha == 0:
        return np.argmax(means, axis=1)
    widths = np.maximum(np.sum((features @ inverse) * features, axis=-1), 0.0)
    if sqrt_width:
        np.sqrt(widths, out=widths)
    return np.argmax(means + alpha * widths, axis=1)


def single_ucb_action(
    features: np.ndarray,
    actions: Sequence[int],
    theta: np.ndarray,
    inverse: np.ndarray,
    alpha: float,
    *,
    sqrt_width: bool = True,
    tie_rtol: float = 0.0,
) -> int:
    """Score a menu, optionally treating scores within tie_rtol * max(1, |best|) as tied."""

    features = np.asarray(features, dtype=np.float64)
    action_indices = np.asarray(actions, dtype=np.int64)
    if action_indices.ndim != 1 or action_indices.size == 0:
        raise ValueError("actions must be a non-empty one-dimensional sequence")
    if features.ndim == 2:
        candidates = features[action_indices]
    elif features.ndim == 1:
        candidates = np.broadcast_to(features, (action_indices.size, features.size))
    else:
        raise ValueError("features must have shape (n_arms, dim) or (dim,)")

    means = candidates @ theta
    if alpha == 0 and not tie_rtol:
        return int(action_indices[int(np.argmax(means))])
    widths = np.maximum(np.sum((candidates @ inverse) * candidates, axis=1), 0.0)
    if sqrt_width:
        np.sqrt(widths, out=widths)
    scores = means + alpha * widths
    if tie_rtol:
        best = scores.max()
        return int(action_indices[np.argmax(scores >= best - tie_rtol * max(1.0, abs(best)))])
    return int(action_indices[int(np.argmax(scores))])


def single_disjoint_ucb_action(
    features: np.ndarray,
    actions: Sequence[int],
    theta_by_action: np.ndarray,
    inverse_by_action: np.ndarray,
    alpha: float,
) -> int:
    """Score one candidate menu with one aligned posterior per action."""

    features = np.asarray(features, dtype=np.float64)
    action_indices = np.asarray(actions, dtype=np.int64)
    theta_by_action = np.asarray(theta_by_action, dtype=np.float64)
    inverse_by_action = np.asarray(inverse_by_action, dtype=np.float64)
    if action_indices.ndim != 1 or action_indices.size == 0:
        raise ValueError("actions must be a non-empty one-dimensional sequence")
    if features.ndim == 2:
        candidates = features[action_indices]
    elif features.ndim == 1:
        candidates = np.broadcast_to(features, (action_indices.size, features.size))
    else:
        raise ValueError("features must have shape (n_arms, dim) or (dim,)")
    if theta_by_action.shape != candidates.shape:
        raise ValueError("theta_by_action must align with the candidate actions")
    if inverse_by_action.shape != (
        action_indices.size,
        candidates.shape[1],
        candidates.shape[1],
    ):
        raise ValueError("inverse_by_action must align with the candidate actions")

    means = np.sum(candidates * theta_by_action, axis=1)
    if alpha == 0:
        return int(action_indices[int(np.argmax(means))])
    projected = np.einsum("ad,ade->ae", candidates, inverse_by_action)
    widths = np.maximum(np.sum(projected * candidates, axis=1), 0.0)
    np.sqrt(widths, out=widths)
    return int(action_indices[int(np.argmax(means + alpha * widths))])


def disjoint_ucb_actions(
    features: np.ndarray,
    theta: np.ndarray,
    inverses: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Score ``B x K x d`` contexts against one posterior per arm."""

    means = np.sum(features * theta[None, :, :], axis=-1)
    if alpha == 0:
        return np.argmax(means, axis=1)
    projected = np.einsum("bad,ade->bae", features, inverses, optimize=True)
    widths = np.maximum(np.sum(projected * features, axis=-1), 0.0)
    np.sqrt(widths, out=widths)
    return np.argmax(means + alpha * widths, axis=1)


def rowwise_ucb_actions(
    features: np.ndarray,
    theta: np.ndarray,
    inverses: np.ndarray,
    alpha: float,
    *,
    sqrt_width: bool = True,
) -> np.ndarray:
    """Score each context against its own linear posterior."""

    means = np.einsum("bkd,bd->bk", features, theta, optimize=True)
    if alpha == 0:
        return np.argmax(means, axis=1)
    projected = np.einsum("bkd,bde->bke", features, inverses, optimize=True)
    widths = np.maximum(np.sum(projected * features, axis=-1), 0.0)
    if sqrt_width:
        np.sqrt(widths, out=widths)
    return np.argmax(means + alpha * widths, axis=1)


def grouped_ucb_actions(
    features: np.ndarray,
    posterior_indices: np.ndarray,
    theta_by_posterior: np.ndarray,
    inverse_by_posterior: np.ndarray,
    alpha: float,
    *,
    sqrt_width: bool = True,
    rowwise_max_events_per_posterior: int = 4,
) -> np.ndarray:
    """Score contexts grouped by user, cluster, or another posterior identity.

    ``posterior_indices[b]`` selects the posterior for ``features[b]``.  Sparse
    groups use one row-wise tensor kernel; denser repeated groups reuse the shared
    posterior without materializing one ``d x d`` inverse per event.
    """

    features = np.asarray(features, dtype=np.float64)
    posterior_indices = np.asarray(posterior_indices, dtype=np.int64)
    theta_by_posterior = np.asarray(theta_by_posterior, dtype=np.float64)
    inverse_by_posterior = np.asarray(inverse_by_posterior, dtype=np.float64)
    if features.ndim != 3:
        raise ValueError("features must have shape (batch, n_arms, dim)")
    batch_size, _, dim = features.shape
    if posterior_indices.shape != (batch_size,):
        raise ValueError("posterior_indices must have one entry per context")
    if theta_by_posterior.ndim != 2 or theta_by_posterior.shape[1] != dim:
        raise ValueError("theta_by_posterior must have shape (n_posteriors, dim)")
    n_posteriors = theta_by_posterior.shape[0]
    if inverse_by_posterior.shape != (n_posteriors, dim, dim):
        raise ValueError(
            "inverse_by_posterior must have shape (n_posteriors, dim, dim)"
        )
    if (
        isinstance(rowwise_max_events_per_posterior, bool)
        or not isinstance(rowwise_max_events_per_posterior, Integral)
    ):
        raise TypeError("rowwise_max_events_per_posterior must be an integer")
    if int(rowwise_max_events_per_posterior) < 1:
        raise ValueError("rowwise_max_events_per_posterior must be positive")
    if batch_size == 0:
        return np.empty(0, dtype=np.int64)
    if n_posteriors == 0 or np.any(posterior_indices < 0) or np.any(
        posterior_indices >= n_posteriors
    ):
        raise ValueError("posterior_indices contains an unavailable posterior")

    active_posteriors = np.unique(posterior_indices)
    if batch_size <= int(rowwise_max_events_per_posterior) * len(active_posteriors):
        return rowwise_ucb_actions(
            features,
            theta_by_posterior[posterior_indices],
            inverse_by_posterior[posterior_indices],
            alpha,
            sqrt_width=sqrt_width,
        )

    actions = np.empty(batch_size, dtype=np.int64)
    for posterior_index_raw in active_posteriors:
        posterior_index = int(posterior_index_raw)
        mask = posterior_indices == posterior_index
        actions[mask] = shared_ucb_actions(
            features[mask],
            theta_by_posterior[posterior_index],
            inverse_by_posterior[posterior_index],
            alpha,
            sqrt_width=sqrt_width,
        )
    return actions


def selected_feature_batch(
    samples: Sequence[tuple[ArmContext, int, float]], dim: int
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Extract selected feature rows and rewards, or request scalar fallback."""

    if not samples:
        return np.empty((0, dim), dtype=np.float64), np.empty(0, dtype=np.float64)
    rows = []
    rewards = []
    for context, action, reward in samples:
        features = np.asarray(context.features, dtype=np.float64)
        if features.ndim == 2:
            if isinstance(action, bool) or not 0 <= int(action) < features.shape[0]:
                return None
            row = features[int(action)]
        elif features.ndim == 1:
            row = features
        else:
            return None
        if row.shape != (dim,):
            return None
        rows.append(row)
        rewards.append(float(reward))
    return np.stack(rows, axis=0), np.asarray(rewards, dtype=np.float64)


def posterior_after_batch(inverse: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Return ``(A + X.T X)^-1`` for an inverse-only posterior state."""

    if features.shape[0] <= features.shape[1]:
        projected = inverse @ features.T
        middle = np.eye(features.shape[0]) + features @ projected
        updated = inverse - projected @ np.linalg.solve(middle, projected.T)
    else:
        precision = np.linalg.inv(inverse) + features.T @ features
        updated = np.linalg.inv(precision)
    return (updated + updated.T) * 0.5


__all__ = [
    "BATCH_CHUNK_SIZE",
    "context_chunks",
    "dense_feature_batch",
    "disjoint_ucb_actions",
    "grouped_ucb_actions",
    "posterior_after_batch",
    "rowwise_ucb_actions",
    "selected_feature_batch",
    "single_disjoint_ucb_action",
    "single_ucb_action",
    "shared_ucb_actions",
]
