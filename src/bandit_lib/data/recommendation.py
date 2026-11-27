"""Utilities for turning recommendation interactions into bandit features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PreparedRecommendationData:
    """Remapped interactions, a train/evaluation split, and train-only factors."""

    user_features: np.ndarray
    item_features: np.ndarray
    interactions: np.ndarray
    train_mask: np.ndarray
    raw_user_ids: np.ndarray
    raw_item_ids: np.ndarray
    timestamps: Optional[np.ndarray]
    split: str


@dataclass(frozen=True)
class RecommendationFactorization:
    """A train-only low-rank factorization and its retained spectrum."""

    user_features: np.ndarray
    item_features: np.ndarray
    singular_values: np.ndarray
    matrix_energy: float


def _as_vector(name: str, values: Sequence, *, dtype=None) -> np.ndarray:
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return result


def _filter_k_core(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    min_user_interactions: int,
    min_item_interactions: int,
) -> np.ndarray:
    """Return the converged bipartite k-core mask using vectorized counts."""
    if min_user_interactions < 1 or min_item_interactions < 1:
        raise ValueError("minimum interaction counts must be positive")

    keep = np.ones(user_ids.shape[0], dtype=bool)
    while True:
        active = np.flatnonzero(keep)
        if active.size == 0:
            raise ValueError("interaction filtering removed every row")
        user_counts = np.bincount(user_ids[active], minlength=int(user_ids.max()) + 1)
        item_counts = np.bincount(item_ids[active], minlength=int(item_ids.max()) + 1)
        next_keep = keep.copy()
        next_keep[active] = (
            (user_counts[user_ids[active]] >= min_user_interactions)
            & (item_counts[item_ids[active]] >= min_item_interactions)
        )
        if np.array_equal(next_keep, keep):
            return keep
        keep = next_keep


def _per_user_split(
    user_ids: np.ndarray,
    timestamps: Optional[np.ndarray],
    train_ratio: float,
    split: str,
    seed: int,
) -> tuple[np.ndarray, str]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must lie strictly between 0 and 1")
    if split == "auto":
        split = "chronological" if timestamps is not None else "random"
    if split not in {"chronological", "random"}:
        raise ValueError("split must be 'auto', 'chronological', or 'random'")
    if split == "chronological" and timestamps is None:
        raise ValueError("chronological split requires timestamps")

    rng = np.random.RandomState(seed)
    train_mask = np.zeros(user_ids.shape[0], dtype=bool)
    order = np.argsort(user_ids, kind="stable")
    sorted_users = user_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_users)) + 1]
    ends = np.r_[starts[1:], order.size]

    for start, end in zip(starts, ends):
        indices = order[start:end]
        if split == "chronological":
            local_order = np.argsort(timestamps[indices], kind="stable")
            indices = indices[local_order]
        else:
            indices = rng.permutation(indices)
        count = indices.size
        n_train = count if count == 1 else min(count - 1, max(1, int(count * train_ratio)))
        train_mask[indices[:n_train]] = True
    return train_mask, split


def _coalesce_triplets(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    values: np.ndarray,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average duplicate user-item rows before matrix factorization."""
    keys = user_ids.astype(np.int64) * int(n_items) + item_ids.astype(np.int64)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    return unique_keys // n_items, unique_keys % n_items, sums / counts


def factorize_recommendation_interactions(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    values: np.ndarray,
    n_users: int,
    n_items: int,
    dim: int,
    seed: int,
) -> RecommendationFactorization:
    """Factor remapped interactions without materializing a dense user-item matrix.

    Missing pairs are represented by zeros in the implicit sparse matrix.  The
    returned singular values and matrix energy therefore describe reconstruction
    of that sparse training matrix; held-out prediction quality must be measured
    separately.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    rank = min(int(dim), n_users, n_items)
    users, items, ratings = _coalesce_triplets(user_ids, item_ids, values, n_items)
    matrix_energy = float(ratings @ ratings)
    if not np.any(ratings):
        return RecommendationFactorization(
            user_features=np.zeros((n_users, rank)),
            item_features=np.zeros((n_items, rank)),
            singular_values=np.zeros(rank),
            matrix_energy=matrix_energy,
        )

    sketch_dim = min(rank + 8, n_users, n_items)
    rng = np.random.RandomState(seed)
    omega = rng.normal(size=(n_items, sketch_dim))
    sketch = np.zeros((n_users, sketch_dim), dtype=float)
    np.add.at(sketch, users, ratings[:, None] * omega[items])
    basis, _ = np.linalg.qr(sketch, mode="reduced")

    # One power iteration improves the approximation while keeping the operation
    # linear in the number of observed interactions.
    item_sketch = np.zeros((n_items, basis.shape[1]), dtype=float)
    np.add.at(item_sketch, items, ratings[:, None] * basis[users])
    item_basis, _ = np.linalg.qr(item_sketch, mode="reduced")
    sketch = np.zeros((n_users, item_basis.shape[1]), dtype=float)
    np.add.at(sketch, users, ratings[:, None] * item_basis[items])
    basis, _ = np.linalg.qr(sketch, mode="reduced")

    projected_t = np.zeros((n_items, basis.shape[1]), dtype=float)
    np.add.at(projected_t, items, ratings[:, None] * basis[users])
    left_small, singular_values, right_t = np.linalg.svd(projected_t.T, full_matrices=False)
    used_rank = min(rank, singular_values.size)
    scale = np.sqrt(singular_values[:used_rank])
    user_features = (basis @ left_small[:, :used_rank]) * scale
    item_features = right_t[:used_rank].T * scale

    # Bound every item context by one global rescaling while preserving all
    # reconstructed dot products (the inverse scale is applied to users).
    max_norm = float(np.linalg.norm(item_features, axis=1).max(initial=0.0))
    if max_norm > 1.0:
        item_features /= max_norm
        user_features *= max_norm
    return RecommendationFactorization(
        user_features=user_features,
        item_features=item_features,
        singular_values=singular_values[:used_rank],
        matrix_energy=matrix_energy,
    )


def _randomized_svd_features(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    values: np.ndarray,
    n_users: int,
    n_items: int,
    dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper returning only the two factor matrices."""
    fitted = factorize_recommendation_interactions(
        user_ids,
        item_ids,
        values,
        n_users,
        n_items,
        dim,
        seed,
    )
    return fitted.user_features, fitted.item_features


def prepare_recommendation_data(
    user_ids: Sequence,
    item_ids: Sequence,
    rewards: Sequence[float],
    *,
    timestamps: Optional[Sequence[float]] = None,
    dim: int = 20,
    train_ratio: float = 0.8,
    split: str = "auto",
    min_user_interactions: int = 2,
    min_item_interactions: int = 2,
    seed: int = 42,
) -> PreparedRecommendationData:
    """Prepare a general explicit/implicit recommendation interaction table.

    IDs are remapped to contiguous integers, a converged bipartite k-core is
    applied, each user retains evaluation data, and latent features are fitted
    only on training interactions. ``auto`` uses chronological splitting when a
    timestamp is available and seeded per-user splitting otherwise.
    """
    raw_users = _as_vector("user_ids", user_ids)
    raw_items = _as_vector("item_ids", item_ids)
    reward_values = _as_vector("rewards", rewards, dtype=float)
    if not (raw_users.size == raw_items.size == reward_values.size):
        raise ValueError("user_ids, item_ids, and rewards must have equal lengths")
    if raw_users.size == 0:
        raise ValueError("at least one interaction is required")
    if not np.all(np.isfinite(reward_values)):
        raise ValueError("rewards must be finite")

    timestamp_values = None
    if timestamps is not None:
        timestamp_values = _as_vector("timestamps", timestamps, dtype=float)
        if timestamp_values.size != raw_users.size:
            raise ValueError("timestamps must align with interactions")
        if not np.all(np.isfinite(timestamp_values)):
            raise ValueError("timestamps must be finite")

    _, first_users = np.unique(raw_users, return_inverse=True)
    _, first_items = np.unique(raw_items, return_inverse=True)
    keep = _filter_k_core(
        first_users,
        first_items,
        int(min_user_interactions),
        int(min_item_interactions),
    )
    raw_users = raw_users[keep]
    raw_items = raw_items[keep]
    reward_values = reward_values[keep]
    if timestamp_values is not None:
        timestamp_values = timestamp_values[keep]

    unique_users, mapped_users = np.unique(raw_users, return_inverse=True)
    unique_items, mapped_items = np.unique(raw_items, return_inverse=True)
    mapped_users = mapped_users.astype(np.int64, copy=False)
    mapped_items = mapped_items.astype(np.int64, copy=False)
    train_mask, resolved_split = _per_user_split(
        mapped_users,
        timestamp_values,
        train_ratio,
        split,
        int(seed),
    )
    user_features, item_features = _randomized_svd_features(
        mapped_users[train_mask],
        mapped_items[train_mask],
        reward_values[train_mask],
        unique_users.size,
        unique_items.size,
        int(dim),
        int(seed),
    )
    interactions = np.column_stack((mapped_users, mapped_items, reward_values))
    return PreparedRecommendationData(
        user_features=user_features,
        item_features=item_features,
        interactions=interactions,
        train_mask=train_mask,
        raw_user_ids=unique_users,
        raw_item_ids=unique_items,
        timestamps=timestamp_values,
        split=resolved_split,
    )
