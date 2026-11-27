"""Block holdout diagnostics for recommendation representations.

The snapshot training matrix is partitioned as::

    core items    new items
  +------------+------------+
  |     A      |     B      | core users
  +------------+------------+
  |     C      |     D      | new users
  +------------+------------+

Models are fitted only on ``A``.  ``B`` and ``C`` are each split into support
and query entries: support folds new item/user factors into the core latent
space, while query entries measure one-sided cold-start quality.  ``D`` is never
used for fitting and measures joint new-user/new-item generalization after both
fold-ins.
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .fit_diagnostics import _prediction_metrics
from .loaders import DataBundle


@dataclass(frozen=True)
class RecommendationBlockSplit:
    """Disjoint core, fold-in support, and query masks."""

    a_fit: np.ndarray
    b_support: np.ndarray
    b_query: np.ndarray
    c_support: np.ndarray
    c_query: np.ndarray
    d_query: np.ndarray
    core_users: np.ndarray
    core_items: np.ndarray
    fold_users: np.ndarray
    fold_items: np.ndarray
    report: Dict[str, Any]


def _selected_holdouts(
    active: np.ndarray,
    ratio: float,
    maximum: Optional[int],
    rng: np.random.RandomState,
) -> np.ndarray:
    if active.size < 2:
        raise ValueError("block validation requires at least two active entities per side")
    count = min(active.size - 1, max(1, int(math.floor(active.size * ratio))))
    if maximum is not None:
        if maximum <= 0:
            raise ValueError("maximum holdout counts must be positive when provided")
        count = min(count, int(maximum))
    return np.sort(rng.choice(active, count, replace=False))


def _support_query_by_entity(
    n_rows: int,
    candidate_indices: np.ndarray,
    entity_ids: np.ndarray,
    timestamps: Optional[np.ndarray],
    *,
    support_ratio: float,
    min_support: int,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    support = np.zeros(n_rows, dtype=bool)
    query = np.zeros(n_rows, dtype=bool)
    if candidate_indices.size == 0:
        return support, query, np.empty(0, dtype=np.int64)

    order = candidate_indices[np.argsort(entity_ids[candidate_indices], kind="stable")]
    ordered_entities = entity_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_entities)) + 1]
    ends = np.r_[starts[1:], order.size]
    eligible = []
    for start, end in zip(starts, ends):
        indices = order[start:end]
        if indices.size < min_support + 1:
            continue
        if timestamps is None:
            indices = rng.permutation(indices)
        else:
            indices = indices[np.argsort(timestamps[indices], kind="stable")]
        n_support = min(
            indices.size - 1,
            max(min_support, int(math.floor(indices.size * support_ratio))),
        )
        support[indices[:n_support]] = True
        query[indices[n_support:]] = True
        eligible.append(int(entity_ids[indices[0]]))
    return support, query, np.asarray(eligible, dtype=np.int64)


def _assert_disjoint_roles(
    interactions: np.ndarray,
    n_items: int,
    roles: Sequence[np.ndarray],
) -> None:
    stacked = np.sum(np.stack(roles, axis=0), axis=0)
    if np.any(stacked > 1):
        raise RuntimeError("block split roles overlap by interaction row")
    users = interactions[:, 0].astype(np.int64)
    items = interactions[:, 1].astype(np.int64)
    keys = users * np.int64(n_items) + items
    selected_keys = np.concatenate([keys[mask] for mask in roles])
    selected_roles = np.concatenate(
        [np.full(int(mask.sum()), role_id, dtype=np.int8) for role_id, mask in enumerate(roles)]
    )
    order = np.argsort(selected_keys, kind="stable")
    ordered_keys = selected_keys[order]
    ordered_roles = selected_roles[order]
    cross_role_duplicate = (ordered_keys[1:] == ordered_keys[:-1]) & (
        ordered_roles[1:] != ordered_roles[:-1]
    )
    if np.any(cross_role_duplicate):
        raise RuntimeError(
            "the same user-item matrix entry appears in multiple block roles; "
            "coalesce duplicates before block validation"
        )


def make_block_model_selection_split(
    bundle: DataBundle,
    *,
    holdout_user_ratio: float = 0.2,
    holdout_item_ratio: float = 0.2,
    support_ratio: float = 0.5,
    min_support: int = 2,
    max_holdout_users: Optional[int] = 200,
    max_holdout_items: Optional[int] = 1000,
    seed: int = 42,
) -> RecommendationBlockSplit:
    """Create an ``A/B/C/D`` split entirely inside snapshot training rows."""
    for name, value in (
        ("holdout_user_ratio", holdout_user_ratio),
        ("holdout_item_ratio", holdout_item_ratio),
        ("support_ratio", support_ratio),
    ):
        if not 0.0 < float(value) < 1.0:
            raise ValueError(f"{name} must lie strictly between 0 and 1")
    if min_support <= 0:
        raise ValueError("min_support must be positive")
    snapshot_train = bundle._validated_train_mask()
    if snapshot_train is None:
        raise ValueError("block diagnostics require an explicit snapshot train_mask")
    interactions = np.asarray(bundle.interactions)
    users = interactions[:, 0].astype(np.int64)
    items = interactions[:, 1].astype(np.int64)
    train_indices = np.flatnonzero(snapshot_train)
    active_users = np.unique(users[train_indices])
    active_items = np.unique(items[train_indices])
    rng = np.random.RandomState(int(seed))
    selected_users = _selected_holdouts(
        active_users,
        holdout_user_ratio,
        max_holdout_users,
        rng,
    )
    selected_items = _selected_holdouts(
        active_items,
        holdout_item_ratio,
        max_holdout_items,
        rng,
    )
    is_new_user = np.zeros(bundle.n_users, dtype=bool)
    is_new_item = np.zeros(bundle.n_items, dtype=bool)
    is_new_user[selected_users] = True
    is_new_item[selected_items] = True

    a_fit = snapshot_train & ~is_new_user[users] & ~is_new_item[items]
    if not np.any(a_fit):
        raise ValueError("block split produced an empty A training block")
    a_user_known = np.bincount(users[a_fit], minlength=bundle.n_users) > 0
    a_item_known = np.bincount(items[a_fit], minlength=bundle.n_items) > 0
    b_candidates = np.flatnonzero(
        snapshot_train
        & ~is_new_user[users]
        & is_new_item[items]
        & a_user_known[users]
    )
    c_candidates = np.flatnonzero(
        snapshot_train
        & is_new_user[users]
        & ~is_new_item[items]
        & a_item_known[items]
    )
    timestamps = bundle.meta.get("interaction_timestamps")
    timestamp_values = None if timestamps is None else np.asarray(timestamps, dtype=float)
    if timestamp_values is not None and timestamp_values.shape != (interactions.shape[0],):
        raise ValueError("interaction_timestamps must align with interactions")
    b_support, b_query, fold_items = _support_query_by_entity(
        interactions.shape[0],
        b_candidates,
        items,
        timestamp_values,
        support_ratio=support_ratio,
        min_support=int(min_support),
        rng=rng,
    )
    c_support, c_query, fold_users = _support_query_by_entity(
        interactions.shape[0],
        c_candidates,
        users,
        timestamp_values,
        support_ratio=support_ratio,
        min_support=int(min_support),
        rng=rng,
    )
    if not np.any(b_query) or not np.any(c_query):
        raise ValueError("block split needs eligible B and C support/query entries")
    can_fold_user = np.zeros(bundle.n_users, dtype=bool)
    can_fold_item = np.zeros(bundle.n_items, dtype=bool)
    can_fold_user[fold_users] = True
    can_fold_item[fold_items] = True
    d_query = (
        snapshot_train
        & is_new_user[users]
        & is_new_item[items]
        & can_fold_user[users]
        & can_fold_item[items]
    )
    if timestamp_values is not None:
        user_support_end = np.full(bundle.n_users, -np.inf)
        item_support_end = np.full(bundle.n_items, -np.inf)
        np.maximum.at(
            user_support_end,
            users[c_support],
            timestamp_values[c_support],
        )
        np.maximum.at(
            item_support_end,
            items[b_support],
            timestamp_values[b_support],
        )
        d_query &= timestamp_values > user_support_end[users]
        d_query &= timestamp_values > item_support_end[items]
    roles = (a_fit, b_support, b_query, c_support, c_query, d_query)
    _assert_disjoint_roles(interactions, bundle.n_items, roles)
    if np.any(np.logical_or.reduce(roles) & ~snapshot_train):
        raise RuntimeError("block split escaped the snapshot training partition")

    core_users = np.flatnonzero(a_user_known)
    core_items = np.flatnonzero(a_item_known)
    assigned = np.logical_or.reduce(roles)
    report = {
        "split": "abcd_fold_in",
        "seed": int(seed),
        "holdout_user_ratio": float(holdout_user_ratio),
        "holdout_item_ratio": float(holdout_item_ratio),
        "support_ratio": float(support_ratio),
        "min_support": int(min_support),
        "selected_holdout_users": int(selected_users.size),
        "selected_holdout_items": int(selected_items.size),
        "eligible_fold_users": int(fold_users.size),
        "eligible_fold_items": int(fold_items.size),
        "a_fit_rows": int(a_fit.sum()),
        "b_support_rows": int(b_support.sum()),
        "b_query_rows": int(b_query.sum()),
        "c_support_rows": int(c_support.sum()),
        "c_query_rows": int(c_query.sum()),
        "d_query_rows": int(d_query.sum()),
        "d_query_after_both_supports": timestamp_values is not None,
        "unused_snapshot_train_rows": int((snapshot_train & ~assigned).sum()),
        "role_row_overlap": 0,
        "role_pair_overlap": 0,
        "final_evaluation_rows_untouched": int((~snapshot_train).sum()),
    }
    return RecommendationBlockSplit(
        a_fit=a_fit,
        b_support=b_support,
        b_query=b_query,
        c_support=c_support,
        c_query=c_query,
        d_query=d_query,
        core_users=core_users,
        core_items=core_items,
        fold_users=fold_users,
        fold_items=fold_items,
        report=report,
    )


def _ridge_fold_factors(
    interactions: np.ndarray,
    support_mask: np.ndarray,
    entity_ids: np.ndarray,
    known_ids: np.ndarray,
    known_features: np.ndarray,
    fold_entities: np.ndarray,
    dimension: int,
    l2: float,
) -> np.ndarray:
    fold_entities = np.asarray(fold_entities, dtype=np.int64)
    factors = np.zeros((fold_entities.size, dimension), dtype=float)
    support_indices = np.flatnonzero(support_mask)
    order = support_indices[np.argsort(entity_ids[support_indices], kind="stable")]
    ordered_entities = entity_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_entities)) + 1]
    ends = np.r_[starts[1:], order.size]
    identity = np.eye(dimension)
    for start, end in zip(starts, ends):
        indices = order[start:end]
        known = known_ids[indices]
        design = known_features[known, :dimension]
        target = interactions[indices, 2]
        entity = int(entity_ids[indices[0]])
        compact_index = int(np.searchsorted(fold_entities, entity))
        if compact_index >= fold_entities.size or int(fold_entities[compact_index]) != entity:
            raise RuntimeError("fold-in support contains an entity outside the eligible fold set")
        parameters = np.linalg.solve(
            design.T @ design + float(l2) * identity,
            design.T @ target,
        )
        factors[compact_index] = parameters
    return factors


def _ridge_fold_parameters(
    interactions: np.ndarray,
    support_mask: np.ndarray,
    entity_ids: np.ndarray,
    known_ids: np.ndarray,
    known_features: np.ndarray,
    known_biases: np.ndarray,
    fold_entities: np.ndarray,
    dimension: int,
    *,
    global_offset: float,
    factor_l2: float,
    bias_l2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge-initialize one unseen factor and bias from observed support rows."""
    fold_entities = np.asarray(fold_entities, dtype=np.int64)
    factors = np.zeros((fold_entities.size, dimension), dtype=float)
    biases = np.zeros(fold_entities.size, dtype=float)
    known_biases = np.asarray(known_biases, dtype=float)
    support_indices = np.flatnonzero(support_mask)
    order = support_indices[np.argsort(entity_ids[support_indices], kind="stable")]
    ordered_entities = entity_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_entities)) + 1]
    ends = np.r_[starts[1:], order.size]
    regularizer = np.diag(
        np.r_[np.full(dimension, float(factor_l2)), float(bias_l2)]
    )
    for start, end in zip(starts, ends):
        indices = order[start:end]
        known = known_ids[indices]
        design = np.column_stack(
            (known_features[known, :dimension], np.ones(indices.size, dtype=float))
        )
        target = (
            interactions[indices, 2]
            - float(global_offset)
            - known_biases[known]
        )
        entity = int(entity_ids[indices[0]])
        compact_index = int(np.searchsorted(fold_entities, entity))
        if compact_index >= fold_entities.size or int(fold_entities[compact_index]) != entity:
            raise RuntimeError("fold-in support contains an entity outside the eligible fold set")
        parameters = np.linalg.solve(
            design.T @ design + regularizer,
            design.T @ target,
        )
        factors[compact_index] = parameters[:dimension]
        biases[compact_index] = parameters[dimension]
    return factors, biases


def _block_metrics(
    interactions: np.ndarray,
    mask: np.ndarray,
    predictions: np.ndarray,
) -> Optional[Dict[str, Optional[float]]]:
    if not np.any(mask):
        return None
    return _prediction_metrics(
        interactions[mask, 2],
        predictions,
        interactions[mask, 0].astype(np.int64),
    )


def evaluate_block_masked_mf(
    bundle: DataBundle,
    split: RecommendationBlockSplit,
    dimensions: Sequence[int],
    *,
    epochs: int = 10,
    batch_size: int = 32768,
    learning_rate: float = 5e-3,
    l2_regularization: float = 1e-4,
    fold_in_l2: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Fit a regularized dot-product model using only observed A entries.

    Missing matrix positions are never materialized, sampled, or included in the
    objective. New item/user factors are estimated only from their respective
    B/C support rows by ridge regression.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("masked matrix-factorization diagnostics require the 'neural' extra") from exc

    dims = sorted({int(value) for value in dimensions})
    if not dims or dims[0] <= 0:
        raise ValueError("dimensions must contain positive integers")
    if min(epochs, batch_size) <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if l2_regularization < 0:
        raise ValueError("l2_regularization must be non-negative")
    if fold_in_l2 <= 0:
        raise ValueError("fold_in_l2 must be positive")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA was requested but torch {torch.__version__} has no available CUDA device"
        )

    interactions = np.asarray(bundle.interactions, dtype=float)
    users = interactions[:, 0].astype(np.int64)
    items = interactions[:, 1].astype(np.int64)
    a_indices = np.flatnonzero(split.a_fit)
    mean_reward = float(np.mean(interactions[a_indices, 2]))
    a_pair_keys = users[a_indices] * np.int64(bundle.n_items) + items[a_indices]
    a_observed_unique_entries = int(np.unique(a_pair_keys).size)
    a_candidate_entries = int(split.core_users.size * split.core_items.size)
    a_users = torch.as_tensor(
        users[a_indices],
        dtype=torch.long,
        device=torch_device,
    )
    a_items = torch.as_tensor(
        items[a_indices],
        dtype=torch.long,
        device=torch_device,
    )
    a_targets = torch.as_tensor(
        interactions[a_indices, 2].astype(np.float32),
        dtype=torch.float32,
        device=torch_device,
    )
    points = []
    for dimension in dims:
        torch.manual_seed(int(seed))
        if torch_device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.reset_peak_memory_stats(torch_device)

        class MaskedDotMF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.user_embedding = nn.Embedding(bundle.n_users, dimension, sparse=True)
                self.item_embedding = nn.Embedding(bundle.n_items, dimension, sparse=True)
                nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.05)
                nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.05)

            def _parts(self, user_ids, item_ids):
                user_features = self.user_embedding(user_ids)
                item_features = self.item_embedding(item_ids)
                return user_features, item_features

            def score_and_penalty(self, user_ids, item_ids):
                user_features, item_features = self._parts(
                    user_ids,
                    item_ids,
                )
                score = torch.sum(user_features * item_features, dim=1)
                penalty = torch.mean(
                    user_features.square().sum(dim=1)
                    + item_features.square().sum(dim=1)
                )
                return score, penalty

            def forward(self, user_ids, item_ids):
                user_features, item_features = self._parts(
                    user_ids,
                    item_ids,
                )
                return torch.sum(user_features * item_features, dim=1)

        point_started = time.perf_counter()
        model = MaskedDotMF().to(torch_device)
        optimizer = torch.optim.SparseAdam(
            model.parameters(),
            lr=float(learning_rate),
        )
        rng = np.random.RandomState(int(seed))
        model.train()
        for _ in range(int(epochs)):
            order = torch.as_tensor(
                rng.permutation(a_indices.size),
                dtype=torch.long,
                device=torch_device,
            )
            for start in range(0, order.numel(), int(batch_size)):
                batch = order[start : start + int(batch_size)]
                optimizer.zero_grad(set_to_none=True)
                scores, penalty = model.score_and_penalty(a_users[batch], a_items[batch])
                residual = scores - a_targets[batch]
                loss = torch.mean(residual.square()) + float(l2_regularization) * penalty
                loss.backward()
                optimizer.step()

        model.eval()
        squared_error = torch.zeros((), dtype=torch.float32, device=torch_device)
        with torch.no_grad():
            for start in range(0, a_indices.size, int(batch_size)):
                stop = min(start + int(batch_size), a_indices.size)
                residual = model(a_users[start:stop], a_items[start:stop]) - a_targets[start:stop]
                squared_error += residual.square().sum()
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        squared_error_value = float(squared_error.cpu())
        core_fit_seconds = float(time.perf_counter() - point_started)
        user_features = model.user_embedding.weight.detach().cpu().numpy().astype(float)
        item_features = model.item_embedding.weight.detach().cpu().numpy().astype(float)

        fold_started = time.perf_counter()
        folded_items = _ridge_fold_factors(
            interactions,
            split.b_support,
            items,
            users,
            user_features,
            split.fold_items,
            dimension,
            fold_in_l2,
        )
        folded_users = _ridge_fold_factors(
            interactions,
            split.c_support,
            users,
            items,
            item_features,
            split.fold_users,
            dimension,
            fold_in_l2,
        )
        b_items = np.searchsorted(split.fold_items, items[split.b_query])
        c_users = np.searchsorted(split.fold_users, users[split.c_query])
        d_users = np.searchsorted(split.fold_users, users[split.d_query])
        d_items = np.searchsorted(split.fold_items, items[split.d_query])
        b_prediction = np.einsum(
            "ij,ij->i",
            user_features[users[split.b_query]],
            folded_items[b_items],
            optimize=True,
        )
        c_prediction = np.einsum(
            "ij,ij->i",
            folded_users[c_users],
            item_features[items[split.c_query]],
            optimize=True,
        )
        d_prediction = np.einsum(
            "ij,ij->i",
            folded_users[d_users],
            folded_items[d_items],
            optimize=True,
        )
        fold_in_seconds = float(time.perf_counter() - fold_started)
        b_metrics = _block_metrics(interactions, split.b_query, b_prediction)
        c_metrics = _block_metrics(interactions, split.c_query, c_prediction)
        d_metrics = _block_metrics(interactions, split.d_query, d_prediction)
        point: Dict[str, Any] = {
            "model": "masked_dot_matrix_factorization",
            "dimension": dimension,
            "objective": "squared_error_on_observed_a_entries_only",
            "missing_entry_policy": "excluded",
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "l2_regularization": float(l2_regularization),
            "fold_in_l2": float(fold_in_l2),
            "a_mean_reward": mean_reward,
            "a_observed_rows": int(a_indices.size),
            "a_observed_rmse": float(math.sqrt(squared_error_value / a_indices.size)),
            "optimizer": "SparseAdam",
            "regularization": "per_observed_row_l2",
            "device": str(torch_device),
            "torch_version": str(torch.__version__),
            "torch_cuda_version": str(torch.version.cuda),
            "device_name": (
                torch.cuda.get_device_name(torch_device)
                if torch_device.type == "cuda"
                else (platform.processor() or platform.machine())
            ),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "peak_device_memory_bytes": (
                int(torch.cuda.max_memory_allocated(torch_device))
                if torch_device.type == "cuda"
                else None
            ),
            "float32_factor_bytes": int(
                (bundle.n_users + bundle.n_items)
                * dimension
                * np.dtype(np.float32).itemsize
            ),
            "core_fit_seconds": core_fit_seconds,
            "fold_in_seconds": fold_in_seconds,
            "fit_seconds": float(time.perf_counter() - point_started),
        }
        for name, metrics in (("b_query", b_metrics), ("c_query", c_metrics), ("d_query", d_metrics)):
            if metrics is not None:
                point.update({f"{name}_{key}": value for key, value in metrics.items()})
        points.append(point)

    baseline = {}
    for name, mask in (("b_query", split.b_query), ("c_query", split.c_query), ("d_query", split.d_query)):
        if np.any(mask):
            prediction = np.full(int(mask.sum()), mean_reward)
            metrics = _block_metrics(interactions, mask, prediction)
            assert metrics is not None
            baseline.update({f"{name}_{key}": value for key, value in metrics.items()})
    return {
        "model": "masked_dot_matrix_factorization",
        "dimensions": dims,
        "objective": "squared_error_on_observed_a_entries_only",
        "missing_entry_policy": "excluded",
        "optimizer": "SparseAdam",
        "regularization": "per_observed_row_l2",
        "a_observed_rows": int(a_indices.size),
        "a_observed_unique_entries": a_observed_unique_entries,
        "a_candidate_matrix_entries": a_candidate_entries,
        "a_unobserved_entries_excluded": a_candidate_entries - a_observed_unique_entries,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "l2_regularization": float(l2_regularization),
        "fold_in_l2": float(fold_in_l2),
        "baseline": {"model": "a_global_mean", **baseline},
        "points": points,
    }


def evaluate_block_embedding_mlp(
    bundle: DataBundle,
    split: RecommendationBlockSplit,
    dimensions: Sequence[int],
    *,
    architecture: str = "concat_mlp",
    hidden: int = 64,
    epochs: int = 5,
    pretrain_epochs: int = 0,
    fold_in_epochs: int = 5,
    batch_size: int = 8192,
    fold_in_batch_size: Optional[int] = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    fold_in_weight_decay: float = 1e-4,
    fold_in_l2: float = 0.1,
    fold_in_bias_l2: float = 1.0,
    seed: int = 42,
    device: str = "cpu",
) -> Sequence[Dict[str, Any]]:
    """Train an ID model on A, adapt unseen IDs on support, and score B/C/D."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("block MLP diagnostics require the 'neural' extra") from exc
    architecture = str(architecture).strip().lower()
    valid_architectures = {"concat_mlp", "bias_dot", "residual_neumf"}
    if architecture not in valid_architectures:
        raise ValueError(
            f"architecture must be one of {sorted(valid_architectures)}, got {architecture!r}"
        )
    dims = sorted({int(value) for value in dimensions})
    if not dims or dims[0] <= 0:
        raise ValueError("dimensions must contain positive integers")
    if min(hidden, epochs, fold_in_epochs, batch_size) <= 0 or learning_rate <= 0:
        raise ValueError("MLP sizes, epochs, batch size, and learning rate must be positive")
    if pretrain_epochs < 0:
        raise ValueError("pretrain_epochs must be non-negative")
    resolved_fold_batch_size = (
        int(batch_size) if fold_in_batch_size is None else int(fold_in_batch_size)
    )
    if resolved_fold_batch_size <= 0:
        raise ValueError("fold_in_batch_size must be positive")
    if weight_decay < 0 or fold_in_weight_decay < 0:
        raise ValueError("weight decay values must be non-negative")
    if fold_in_l2 <= 0 or fold_in_bias_l2 <= 0:
        raise ValueError("fold-in ridge penalties must be positive")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA was requested but torch {torch.__version__} has no available CUDA device"
        )
    interactions = np.asarray(bundle.interactions, dtype=float)
    interaction_users = interactions[:, 0].astype(np.int64)
    interaction_items = interactions[:, 1].astype(np.int64)
    binary = bool(np.all(np.isin(interactions[split.a_fit, 2], (0.0, 1.0))))
    criterion = nn.BCEWithLogitsLoss() if binary else nn.MSELoss()
    a_mean_reward = float(np.mean(interactions[split.a_fit, 2]))

    user_fold_map = np.full(bundle.n_users, -1, dtype=np.int64)
    item_fold_map = np.full(bundle.n_items, -1, dtype=np.int64)
    user_fold_map[split.fold_users] = np.arange(split.fold_users.size)
    item_fold_map[split.fold_items] = np.arange(split.fold_items.size)

    def tensors(mask: np.ndarray, *, map_users: bool = False, map_items: bool = False):
        indices = np.flatnonzero(mask)
        users = interactions[indices, 0].astype(np.int64)
        items = interactions[indices, 1].astype(np.int64)
        if map_users:
            users = user_fold_map[users]
        if map_items:
            items = item_fold_map[items]
        if np.any(users < 0) or np.any(items < 0):
            raise RuntimeError("block role contains an entity without a fold-in embedding")
        return (
            torch.as_tensor(users, dtype=torch.long, device=torch_device),
            torch.as_tensor(items, dtype=torch.long, device=torch_device),
            torch.as_tensor(
                interactions[indices, 2].astype(np.float32),
                dtype=torch.float32,
                device=torch_device,
            ).reshape(-1, 1),
        )

    a_users, a_items, a_targets = tensors(split.a_fit)
    bs_users, bs_items, bs_targets = tensors(split.b_support, map_items=True)
    bq_users, bq_items, bq_targets = tensors(split.b_query, map_items=True)
    cs_users, cs_items, cs_targets = tensors(split.c_support, map_users=True)
    cq_users, cq_items, cq_targets = tensors(split.c_query, map_users=True)
    dq_users, dq_items, dq_targets = tensors(split.d_query, map_users=True, map_items=True)

    def train_batches(
        count: int,
        epochs_value: int,
        rng_seed: int,
        current_batch_size: int,
        step,
    ) -> int:
        rng = np.random.RandomState(rng_seed)
        steps = 0
        for _ in range(epochs_value):
            order = torch.as_tensor(
                rng.permutation(count),
                dtype=torch.long,
                device=torch_device,
            )
            for start in range(0, count, current_batch_size):
                step(order[start : start + current_batch_size])
                steps += 1
        return steps

    results = []
    for dimension in dims:
        torch.manual_seed(int(seed))
        if torch_device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.reset_peak_memory_stats(torch_device)

        class EmbeddingMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.user_embedding = nn.Embedding(bundle.n_users, dimension)
                self.item_embedding = nn.Embedding(bundle.n_items, dimension)
                nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.05)
                nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.05)

                if architecture == "concat_mlp":
                    self.global_bias = None
                    self.user_bias = None
                    self.item_bias = None
                    self.predictor = nn.Sequential(
                        nn.Linear(2 * dimension, int(hidden)),
                        nn.ReLU(),
                        nn.Linear(int(hidden), 1),
                    )
                else:
                    initial_global = a_mean_reward
                    if binary:
                        bounded_mean = float(np.clip(a_mean_reward, 1e-4, 1.0 - 1e-4))
                        initial_global = math.log(bounded_mean / (1.0 - bounded_mean))
                    self.global_bias = nn.Parameter(
                        torch.tensor(float(initial_global), dtype=torch.float32)
                    )
                    self.user_bias = nn.Embedding(bundle.n_users, 1)
                    self.item_bias = nn.Embedding(bundle.n_items, 1)
                    nn.init.zeros_(self.user_bias.weight)
                    nn.init.zeros_(self.item_bias.weight)
                    if architecture == "residual_neumf":
                        residual_hidden = max(8, int(hidden) // 2)
                        self.predictor = nn.Sequential(
                            nn.Linear(4 * dimension, int(hidden)),
                            nn.SiLU(),
                            nn.Linear(int(hidden), residual_hidden),
                            nn.SiLU(),
                            nn.Linear(residual_hidden, 1),
                        )
                        nn.init.zeros_(self.predictor[-1].weight)
                        nn.init.zeros_(self.predictor[-1].bias)
                    else:
                        self.predictor = None

            def score_features(
                self,
                user_features,
                item_features,
                user_bias=None,
                item_bias=None,
            ):
                if architecture == "concat_mlp":
                    return self.predictor(torch.cat((user_features, item_features), dim=1))
                score = (
                    self.global_bias
                    + user_bias
                    + item_bias
                    + torch.sum(user_features * item_features, dim=1, keepdim=True)
                )
                if architecture == "residual_neumf":
                    interaction_features = torch.cat(
                        (
                            user_features,
                            item_features,
                            user_features * item_features,
                            torch.abs(user_features - item_features),
                        ),
                        dim=1,
                    )
                    score = score + self.predictor(interaction_features)
                return score

            def forward(self, user_ids, item_ids):
                user_bias = None if self.user_bias is None else self.user_bias(user_ids)
                item_bias = None if self.item_bias is None else self.item_bias(item_ids)
                return self.score_features(
                    self.user_embedding(user_ids),
                    self.item_embedding(item_ids),
                    user_bias,
                    item_bias,
                )

        started = time.perf_counter()
        model = EmbeddingMLP().to(torch_device)

        def objective_prediction(scores):
            if binary or architecture != "concat_mlp":
                return scores
            return torch.sigmoid(scores)

        def metric_prediction(scores):
            if binary or architecture == "concat_mlp":
                return torch.sigmoid(scores)
            return scores

        def train_core_phase(epochs_value: int, rng_seed: int) -> int:
            if epochs_value <= 0:
                return 0
            optimizer = torch.optim.AdamW(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                lr=float(learning_rate),
                weight_decay=float(weight_decay),
            )

            def core_step(batch) -> None:
                optimizer.zero_grad(set_to_none=True)
                scores = model(a_users[batch], a_items[batch])
                loss = criterion(objective_prediction(scores), a_targets[batch])
                loss.backward()
                optimizer.step()

            return train_batches(
                a_users.numel(),
                epochs_value,
                rng_seed,
                int(batch_size),
                core_step,
            )

        model.train()
        core_optimizer_steps = 0
        if architecture == "residual_neumf" and pretrain_epochs:
            for parameter in model.predictor.parameters():
                parameter.requires_grad_(False)
            core_optimizer_steps += train_core_phase(int(pretrain_epochs), int(seed))
            for parameter in model.predictor.parameters():
                parameter.requires_grad_(True)
            core_optimizer_steps += train_core_phase(int(epochs), int(seed) + 10)
        elif architecture == "bias_dot":
            core_optimizer_steps += train_core_phase(
                int(pretrain_epochs) + int(epochs),
                int(seed),
            )
        else:
            core_optimizer_steps += train_core_phase(int(epochs), int(seed))

        model.eval()
        a_squared_error = 0.0
        with torch.no_grad():
            for start in range(0, a_users.numel(), int(batch_size)):
                stop = min(start + int(batch_size), a_users.numel())
                prediction = metric_prediction(model(a_users[start:stop], a_items[start:stop]))
                a_squared_error += float(
                    (prediction - a_targets[start:stop]).square().sum().cpu()
                )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        folded_users = nn.Embedding(split.fold_users.size, dimension).to(torch_device)
        folded_items = nn.Embedding(split.fold_items.size, dimension).to(torch_device)
        folded_user_bias = None
        folded_item_bias = None
        if architecture == "concat_mlp":
            nn.init.normal_(folded_users.weight, mean=0.0, std=0.05)
            nn.init.normal_(folded_items.weight, mean=0.0, std=0.05)
            fold_in_initialization = "random_normal"
        else:
            folded_user_bias = nn.Embedding(split.fold_users.size, 1).to(torch_device)
            folded_item_bias = nn.Embedding(split.fold_items.size, 1).to(torch_device)
            if binary:
                nn.init.zeros_(folded_users.weight)
                nn.init.zeros_(folded_items.weight)
                nn.init.zeros_(folded_user_bias.weight)
                nn.init.zeros_(folded_item_bias.weight)
                fold_in_initialization = "zero_prior"
            else:
                core_user_features = model.user_embedding.weight.detach().cpu().numpy()
                core_item_features = model.item_embedding.weight.detach().cpu().numpy()
                core_user_bias = model.user_bias.weight.detach().cpu().numpy().reshape(-1)
                core_item_bias = model.item_bias.weight.detach().cpu().numpy().reshape(-1)
                global_offset = float(model.global_bias.detach().cpu())
                initial_items, initial_item_bias = _ridge_fold_parameters(
                    interactions,
                    split.b_support,
                    interaction_items,
                    interaction_users,
                    core_user_features,
                    core_user_bias,
                    split.fold_items,
                    dimension,
                    global_offset=global_offset,
                    factor_l2=float(fold_in_l2),
                    bias_l2=float(fold_in_bias_l2),
                )
                initial_users, initial_user_bias = _ridge_fold_parameters(
                    interactions,
                    split.c_support,
                    interaction_users,
                    interaction_items,
                    core_item_features,
                    core_item_bias,
                    split.fold_users,
                    dimension,
                    global_offset=global_offset,
                    factor_l2=float(fold_in_l2),
                    bias_l2=float(fold_in_bias_l2),
                )
                with torch.no_grad():
                    folded_items.weight.copy_(
                        torch.as_tensor(
                            initial_items,
                            dtype=torch.float32,
                            device=torch_device,
                        )
                    )
                    folded_users.weight.copy_(
                        torch.as_tensor(
                            initial_users,
                            dtype=torch.float32,
                            device=torch_device,
                        )
                    )
                    folded_item_bias.weight.copy_(
                        torch.as_tensor(
                            initial_item_bias,
                            dtype=torch.float32,
                            device=torch_device,
                        ).reshape(-1, 1)
                    )
                    folded_user_bias.weight.copy_(
                        torch.as_tensor(
                            initial_user_bias,
                            dtype=torch.float32,
                            device=torch_device,
                        ).reshape(-1, 1)
                    )
                fold_in_initialization = "ridge_factor_and_bias"

        user_parameters = list(folded_users.parameters())
        item_parameters = list(folded_items.parameters())
        if folded_user_bias is not None:
            user_parameters.extend(folded_user_bias.parameters())
            item_parameters.extend(folded_item_bias.parameters())
        user_optimizer = torch.optim.AdamW(
            user_parameters,
            lr=float(learning_rate),
            weight_decay=float(fold_in_weight_decay),
        )
        item_optimizer = torch.optim.AdamW(
            item_parameters,
            lr=float(learning_rate),
            weight_decay=float(fold_in_weight_decay),
        )

        def item_step(batch) -> None:
            item_optimizer.zero_grad(set_to_none=True)
            scores = model.score_features(
                model.user_embedding(bs_users[batch]),
                folded_items(bs_items[batch]),
                None if model.user_bias is None else model.user_bias(bs_users[batch]),
                None if folded_item_bias is None else folded_item_bias(bs_items[batch]),
            )
            loss = criterion(objective_prediction(scores), bs_targets[batch])
            loss.backward()
            item_optimizer.step()

        def user_step(batch) -> None:
            user_optimizer.zero_grad(set_to_none=True)
            scores = model.score_features(
                folded_users(cs_users[batch]),
                model.item_embedding(cs_items[batch]),
                None if folded_user_bias is None else folded_user_bias(cs_users[batch]),
                None if model.item_bias is None else model.item_bias(cs_items[batch]),
            )
            loss = criterion(objective_prediction(scores), cs_targets[batch])
            loss.backward()
            user_optimizer.step()

        item_fold_optimizer_steps = train_batches(
            bs_users.numel(),
            int(fold_in_epochs),
            int(seed) + 1,
            resolved_fold_batch_size,
            item_step,
        )
        user_fold_optimizer_steps = train_batches(
            cs_users.numel(),
            int(fold_in_epochs),
            int(seed) + 2,
            resolved_fold_batch_size,
            user_step,
        )

        def predict_role(role_users, role_items, *, folded_user: bool, folded_item: bool):
            if not role_users.numel():
                return np.empty(0)
            parts = []
            for start in range(0, role_users.numel(), int(batch_size)):
                stop = min(start + int(batch_size), role_users.numel())
                user_features = (
                    folded_users(role_users[start:stop])
                    if folded_user
                    else model.user_embedding(role_users[start:stop])
                )
                item_features = (
                    folded_items(role_items[start:stop])
                    if folded_item
                    else model.item_embedding(role_items[start:stop])
                )
                user_bias = None
                item_bias = None
                if model.user_bias is not None:
                    user_bias = (
                        folded_user_bias(role_users[start:stop])
                        if folded_user
                        else model.user_bias(role_users[start:stop])
                    )
                    item_bias = (
                        folded_item_bias(role_items[start:stop])
                        if folded_item
                        else model.item_bias(role_items[start:stop])
                    )
                scores = model.score_features(
                    user_features,
                    item_features,
                    user_bias,
                    item_bias,
                )
                parts.append(metric_prediction(scores).cpu().numpy().reshape(-1))
            return np.concatenate(parts)

        model.eval()
        with torch.no_grad():
            b_support_prediction = predict_role(
                bs_users,
                bs_items,
                folded_user=False,
                folded_item=True,
            )
            c_support_prediction = predict_role(
                cs_users,
                cs_items,
                folded_user=True,
                folded_item=False,
            )
            b_prediction = predict_role(
                bq_users,
                bq_items,
                folded_user=False,
                folded_item=True,
            )
            c_prediction = predict_role(
                cq_users,
                cq_items,
                folded_user=True,
                folded_item=False,
            )
            d_prediction = predict_role(
                dq_users,
                dq_items,
                folded_user=True,
                folded_item=True,
            )
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        model_names = {
            "concat_mlp": "learned_embedding_mlp_fold_in",
            "bias_dot": "bias_dot_embedding_fold_in",
            "residual_neumf": "residual_neumf_fold_in",
        }
        folded_parameter_count = folded_users.weight.numel() + folded_items.weight.numel()
        if folded_user_bias is not None:
            folded_parameter_count += (
                folded_user_bias.weight.numel() + folded_item_bias.weight.numel()
            )
        point: Dict[str, Any] = {
            "model": model_names[architecture],
            "architecture": architecture,
            "dimension": dimension,
            "hidden": int(hidden),
            "epochs": int(epochs),
            "pretrain_epochs": int(pretrain_epochs),
            "fold_in_epochs": int(fold_in_epochs),
            "batch_size": int(batch_size),
            "fold_in_batch_size": int(resolved_fold_batch_size),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "fold_in_weight_decay": float(fold_in_weight_decay),
            "fold_in_l2": float(fold_in_l2),
            "fold_in_bias_l2": float(fold_in_bias_l2),
            "fold_in_initialization": fold_in_initialization,
            "optimizer": "AdamW",
            "device": str(torch_device),
            "torch_version": str(torch.__version__),
            "torch_cuda_version": str(torch.version.cuda),
            "device_name": (
                torch.cuda.get_device_name(torch_device)
                if torch_device.type == "cuda"
                else (platform.processor() or platform.machine())
            ),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "a_fit_rows": int(a_users.numel()),
            "b_support_rows": int(bs_users.numel()),
            "c_support_rows": int(cs_users.numel()),
            "a_observed_rmse": float(
                math.sqrt(a_squared_error / max(1, a_users.numel()))
            ),
            "b_support_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            b_support_prediction
                            - bs_targets.detach().cpu().numpy().reshape(-1)
                        )
                        ** 2
                    )
                )
            ),
            "c_support_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            c_support_prediction
                            - cs_targets.detach().cpu().numpy().reshape(-1)
                        )
                        ** 2
                    )
                )
            ),
            "core_optimizer_steps": int(core_optimizer_steps),
            "item_fold_optimizer_steps": int(item_fold_optimizer_steps),
            "user_fold_optimizer_steps": int(user_fold_optimizer_steps),
            "parameter_count": int(
                sum(parameter.numel() for parameter in model.parameters())
                + folded_parameter_count
            ),
            "float32_parameter_bytes": int(
                (
                    sum(parameter.numel() for parameter in model.parameters())
                    + folded_parameter_count
                )
                * np.dtype(np.float32).itemsize
            ),
            "fit_seconds": float(time.perf_counter() - started),
            "peak_device_memory_bytes": (
                int(torch.cuda.max_memory_allocated(torch_device))
                if torch_device.type == "cuda"
                else None
            ),
        }
        for name, targets, predictions in (
            ("b_query", bq_targets, b_prediction),
            ("c_query", cq_targets, c_prediction),
            ("d_query", dq_targets, d_prediction),
        ):
            if targets.numel():
                rewards = targets.cpu().numpy().reshape(-1)
                role_mask = {
                    "b_query": split.b_query,
                    "c_query": split.c_query,
                    "d_query": split.d_query,
                }[name]
                role_users = interactions[role_mask, 0].astype(np.int64)
                metrics = _prediction_metrics(rewards, predictions, role_users)
                point.update({f"{name}_{key}": value for key, value in metrics.items()})
        results.append(point)
    return results


def plot_block_fit(report: Dict[str, Any], output_path: Path) -> None:
    """Plot one-sided and joint block-query errors plus fit time."""
    import matplotlib.pyplot as plt

    matrix_factorization = report["matrix_factorization"]["points"]
    neural = report.get("neural_points", [])
    dims = [point["dimension"] for point in matrix_factorization]
    all_dims = sorted(set(dims) | {point["dimension"] for point in neural})
    neural_groups: Dict[str, list[Dict[str, Any]]] = {}
    for point in neural:
        neural_groups.setdefault(str(point.get("model", "neural")), []).append(point)
    for points in neural_groups.values():
        points.sort(key=lambda point: int(point["dimension"]))
    neural_labels = {
        "learned_embedding_mlp_fold_in": "concat MLP",
        "bias_dot_embedding_fold_in": "bias + dot",
        "residual_neumf_fold_in": "bias + dot + residual MLP",
    }
    markers = ("^", "s", "D", "v")
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    for ax, role, title in (
        (axes[0, 0], "b_query", "New-item query B"),
        (axes[0, 1], "c_query", "New-user query C"),
        (axes[1, 0], "d_query", "Joint cold-start query D"),
    ):
        mf_values = [point.get(f"{role}_rmse") for point in matrix_factorization]
        if any(value is not None for value in mf_values):
            ax.plot(dims, mf_values, "o-", label="observed-only MF + ridge fold-in")
        for group_index, (model_name, points) in enumerate(neural_groups.items()):
            values = [point.get(f"{role}_rmse") for point in points]
            if not any(value is not None for value in values):
                continue
            ax.plot(
                [point["dimension"] for point in points],
                values,
                marker=markers[group_index % len(markers)],
                label=neural_labels.get(model_name, model_name),
            )
        baseline = report["matrix_factorization"]["baseline"].get(f"{role}_rmse")
        if baseline is not None:
            ax.axhline(baseline, color="0.5", linestyle="--", label="A mean")
        ax.set_title(title)
        ax.set_xlabel("latent dimension $d$")
        ax.set_ylabel("RMSE")
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.plot(
        dims,
        [point["fit_seconds"] for point in matrix_factorization],
        "o-",
        label="observed-only MF",
    )
    for group_index, (model_name, points) in enumerate(neural_groups.items()):
        ax.plot(
            [point["dimension"] for point in points],
            [point["fit_seconds"] for point in points],
            marker=markers[group_index % len(markers)],
            label=neural_labels.get(model_name, model_name),
        )
    ax.set_title("Fit and adaptation time")
    ax.set_xlabel("latent dimension $d$")
    ax.set_ylabel("seconds")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xticks(all_dims)
        ax.grid(True, alpha=0.2)
    figure.suptitle(
        f"{report['dataset']} · A/B/C/D fold-in validation · final evaluation untouched",
        fontsize=11,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
