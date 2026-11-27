"""Offline diagnostics for recommendation representations.

The model-selection validation split is carved out of the snapshot's training
rows.  The snapshot's original evaluation rows remain untouched for subsequent
bandit evaluation.
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .loaders import DataBundle
from .recommendation import (
    RecommendationFactorization,
    factorize_recommendation_interactions,
)


@dataclass(frozen=True)
class RecommendationFitSweep:
    """Dimension-sweep report plus SVD factors and model-selection masks."""

    report: Dict[str, Any]
    factorization: RecommendationFactorization
    fit_mask: np.ndarray
    validation_mask: np.ndarray


def make_model_selection_split(
    bundle: DataBundle,
    *,
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split snapshot training rows into factor-fit and model-selection rows."""
    if not 0.0 < float(validation_ratio) < 1.0:
        raise ValueError("validation_ratio must lie strictly between 0 and 1")
    snapshot_train = bundle._validated_train_mask()
    if snapshot_train is None:
        raise ValueError("fit diagnostics require an explicit snapshot train_mask")

    interactions = np.asarray(bundle.interactions)
    users = interactions[:, 0].astype(np.int64)
    timestamps = bundle.meta.get("interaction_timestamps")
    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.shape != (interactions.shape[0],):
            raise ValueError("interaction_timestamps must align with interactions")
    split_hint = str(bundle.meta.get("interaction_split", ""))
    chronological = "chronological" in split_hint
    if chronological and timestamps is None:
        raise ValueError("chronological model selection requires interaction timestamps")

    fit_mask = snapshot_train.copy()
    validation_mask = np.zeros_like(snapshot_train)
    rng = np.random.RandomState(int(seed))
    train_rows = np.flatnonzero(snapshot_train)
    order = train_rows[np.argsort(users[train_rows], kind="stable")]
    ordered_users = users[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_users)) + 1]
    ends = np.r_[starts[1:], order.size]

    for start, end in zip(starts, ends):
        indices = order[start:end]
        if indices.size < 2:
            continue
        n_validation = min(
            indices.size - 1,
            max(1, int(math.floor(indices.size * float(validation_ratio)))),
        )
        if chronological:
            local = np.argsort(timestamps[indices], kind="stable")
            selected = indices[local[-n_validation:]]
        else:
            selected = rng.permutation(indices)[:n_validation]
        validation_mask[selected] = True
        fit_mask[selected] = False

    if not np.any(validation_mask):
        raise ValueError("model-selection split produced no validation rows")
    if np.any(fit_mask & validation_mask) or np.any((fit_mask | validation_mask) & ~snapshot_train):
        raise RuntimeError("model-selection masks violate the snapshot training boundary")
    items = interactions[:, 1].astype(np.int64)
    pair_keys = users * np.int64(bundle.n_items) + items
    fit_pairs = np.unique(pair_keys[fit_mask])
    validation_pairs = np.unique(pair_keys[validation_mask])
    if np.intersect1d(fit_pairs, validation_pairs, assume_unique=True).size:
        raise RuntimeError(
            "model-selection fit and validation contain the same user-item pair; "
            "coalesce repeated matrix entries before fitting"
        )
    return fit_mask, validation_mask


def _prediction_metrics(
    rewards: np.ndarray,
    predictions: np.ndarray,
    users: np.ndarray,
) -> Dict[str, Optional[float]]:
    rewards = np.asarray(rewards, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    users = np.asarray(users, dtype=np.int64)
    if rewards.size == 0 or rewards.shape != predictions.shape or rewards.shape != users.shape:
        raise ValueError("reward, prediction, and user vectors must be non-empty and aligned")
    residual = predictions - rewards
    squared = residual * residual
    rmse = float(np.sqrt(np.mean(squared)))
    mae = float(np.mean(np.abs(residual)))
    centered = rewards - float(np.mean(rewards))
    total = float(centered @ centered)
    r2 = None if total <= np.finfo(float).eps else float(1.0 - float(squared.sum()) / total)

    squared_by_user = np.bincount(users, weights=squared)
    count_by_user = np.bincount(users)
    present = count_by_user > 0
    macro_rmse = float(
        np.mean(np.sqrt(squared_by_user[present] / count_by_user[present]))
    )
    clipped = np.clip(predictions, 0.0, 1.0)
    clipped_squared = (clipped - rewards) ** 2
    clip_fraction = float(np.mean(clipped != predictions))
    binary = bool(np.all(np.isin(rewards, (0.0, 1.0))))
    result: Dict[str, Optional[float]] = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "macro_user_rmse": macro_rmse,
        "clipped_rmse": float(np.sqrt(np.mean(clipped_squared))),
        "clip_fraction": clip_fraction,
        "prediction_min": float(predictions.min()),
        "prediction_max": float(predictions.max()),
        "brier": float(np.mean(clipped_squared)) if binary else None,
        "log_loss": None,
    }
    if binary:
        probability = np.clip(clipped, 1e-7, 1.0 - 1e-7)
        result["log_loss"] = float(
            -np.mean(rewards * np.log(probability) + (1.0 - rewards) * np.log(1.0 - probability))
        )
    return result


def _predict_pairs(
    factorization: RecommendationFactorization,
    interactions: np.ndarray,
    indices: np.ndarray,
    dimension: int,
) -> np.ndarray:
    users = interactions[indices, 0].astype(np.int64)
    items = interactions[indices, 1].astype(np.int64)
    return np.einsum(
        "ij,ij->i",
        factorization.user_features[users, :dimension],
        factorization.item_features[items, :dimension],
        optimize=True,
    )


def sweep_svd_dimensions(
    bundle: DataBundle,
    dimensions: Sequence[int],
    *,
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> RecommendationFitSweep:
    """Fit one nested randomized-SVD path and score each prefix on validation."""
    dims = sorted({int(value) for value in dimensions})
    if not dims or dims[0] <= 0:
        raise ValueError("dimensions must contain positive integers")
    max_rank = min(bundle.n_users, bundle.n_items)
    if dims[-1] > max_rank:
        raise ValueError(f"largest dimension {dims[-1]} exceeds matrix rank bound {max_rank}")

    interactions = np.asarray(bundle.interactions, dtype=float)
    if interactions.ndim != 2 or interactions.shape[1] < 3:
        raise ValueError("bundle interactions must have user, item, and reward columns")
    fit_mask, validation_mask = make_model_selection_split(
        bundle,
        validation_ratio=validation_ratio,
        seed=seed,
    )
    fit_indices = np.flatnonzero(fit_mask)
    validation_indices = np.flatnonzero(validation_mask)
    fit_rows = interactions[fit_indices]

    started = time.perf_counter()
    factorization = factorize_recommendation_interactions(
        fit_rows[:, 0].astype(np.int64),
        fit_rows[:, 1].astype(np.int64),
        fit_rows[:, 2],
        bundle.n_users,
        bundle.n_items,
        dims[-1],
        int(seed),
    )
    fit_seconds = float(time.perf_counter() - started)

    validation_rewards = interactions[validation_indices, 2]
    validation_users = interactions[validation_indices, 0].astype(np.int64)
    baseline_prediction = np.full(validation_rewards.shape, float(np.mean(fit_rows[:, 2])))
    baseline = _prediction_metrics(validation_rewards, baseline_prediction, validation_users)

    points = []
    for dimension in dims:
        prediction = _predict_pairs(
            factorization,
            interactions,
            validation_indices,
            dimension,
        )
        metrics = _prediction_metrics(validation_rewards, prediction, validation_users)
        retained_energy = float(
            np.square(factorization.singular_values[:dimension]).sum()
        )
        energy_ratio = (
            None
            if factorization.matrix_energy <= np.finfo(float).eps
            else retained_energy / factorization.matrix_energy
        )
        points.append(
            {
                "model": "svd_dot",
                "dimension": dimension,
                "train_matrix_energy_explained": energy_ratio,
                "float32_factor_bytes": int(
                    (bundle.n_users + bundle.n_items) * dimension * np.dtype(np.float32).itemsize
                ),
                **{f"validation_{key}": value for key, value in metrics.items()},
            }
        )

    report: Dict[str, Any] = {
        "schema_version": 1,
        "dataset": bundle.name,
        "variant": bundle.meta.get("variant"),
        "feedback_type": bundle.meta.get("feedback_type", "unknown"),
        "reward_transform": bundle.meta.get("reward_transform"),
        "n_users": bundle.n_users,
        "n_items": bundle.n_items,
        "n_interactions": int(interactions.shape[0]),
        "n_factor_fit": int(fit_mask.sum()),
        "n_model_selection_validation": int(validation_mask.sum()),
        "n_final_evaluation_untouched": int((~bundle._validated_train_mask()).sum()),
        "n_fit_validation_row_overlap": 0,
        "n_fit_validation_pair_overlap": 0,
        "validation_ratio_within_snapshot_train": float(validation_ratio),
        "split": (
            "per_user_chronological"
            if "chronological" in str(bundle.meta.get("interaction_split", ""))
            else "per_user_seeded_random"
        ),
        "seed": int(seed),
        "dimensions": dims,
        "max_dimension_factorization_seconds": fit_seconds,
        "baseline": {
            "model": "global_mean",
            **{f"validation_{key}": value for key, value in baseline.items()},
        },
        "points": points,
        "neural_points": [],
    }
    return RecommendationFitSweep(report, factorization, fit_mask, validation_mask)


def evaluate_small_mlp(
    bundle: DataBundle,
    sweep: RecommendationFitSweep,
    dimensions: Sequence[int],
    *,
    hidden: int = 64,
    epochs: int = 5,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    max_train_samples: Optional[int] = None,
    max_validation_samples: Optional[int] = None,
    seed: int = 42,
    device: str = "cpu",
) -> Sequence[Dict[str, Any]]:
    """Fit trainable user/item embeddings plus a small ``[u, v]`` MLP.

    The embedding tables are initialized independently for every dimension and
    optimized end to end.  They deliberately do not reuse the SVD factors: this
    comparator asks whether a separately learned nonlinear representation fits
    held-out feedback better than the SVD dot-product baseline.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("small-MLP diagnostics require the 'neural' extra") from exc

    dims = sorted({int(value) for value in dimensions})
    if not dims or dims[0] <= 0:
        raise ValueError("neural dimensions must contain positive integers")
    if hidden <= 0 or epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("hidden, epochs, batch_size, and learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")

    interactions = np.asarray(bundle.interactions, dtype=float)
    rng = np.random.RandomState(int(seed))
    train_indices = np.flatnonzero(sweep.fit_mask)
    validation_indices = np.flatnonzero(sweep.validation_mask)
    if max_train_samples is not None and train_indices.size > int(max_train_samples):
        train_indices = np.sort(
            rng.choice(train_indices, int(max_train_samples), replace=False)
        )
    if max_validation_samples is not None and validation_indices.size > int(max_validation_samples):
        validation_indices = np.sort(
            rng.choice(validation_indices, int(max_validation_samples), replace=False)
        )
    binary = bool(np.all(np.isin(interactions[train_indices, 2], (0.0, 1.0))))
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA was requested but torch {torch.__version__} has no available CUDA device"
        )
    train_users = torch.as_tensor(
        interactions[train_indices, 0].astype(np.int64),
        dtype=torch.long,
        device=torch_device,
    )
    train_items = torch.as_tensor(
        interactions[train_indices, 1].astype(np.int64),
        dtype=torch.long,
        device=torch_device,
    )
    train_targets = torch.as_tensor(
        interactions[train_indices, 2].astype(np.float32),
        dtype=torch.float32,
        device=torch_device,
    ).reshape(-1, 1)
    validation_users = torch.as_tensor(
        interactions[validation_indices, 0].astype(np.int64),
        dtype=torch.long,
        device=torch_device,
    )
    validation_items = torch.as_tensor(
        interactions[validation_indices, 1].astype(np.int64),
        dtype=torch.long,
        device=torch_device,
    )
    results = []

    for dimension in dims:
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch_device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.reset_peak_memory_stats(torch_device)
        model_rng = np.random.RandomState(int(seed))

        class EmbeddingMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.user_embedding = nn.Embedding(bundle.n_users, dimension)
                self.item_embedding = nn.Embedding(bundle.n_items, dimension)
                self.predictor = nn.Sequential(
                    nn.Linear(2 * dimension, int(hidden)),
                    nn.ReLU(),
                    nn.Linear(int(hidden), 1),
                )
                nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.05)
                nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.05)

            def forward(self, user_ids, item_ids):
                users = self.user_embedding(user_ids)
                items = self.item_embedding(item_ids)
                return self.predictor(torch.cat((users, items), dim=1))

        model = EmbeddingMLP().to(torch_device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        criterion = nn.BCEWithLogitsLoss() if binary else nn.MSELoss()

        started = time.perf_counter()
        model.train()
        for _ in range(int(epochs)):
            epoch_indices = torch.as_tensor(
                model_rng.permutation(train_indices.size),
                dtype=torch.long,
                device=torch_device,
            )
            for start in range(0, epoch_indices.numel(), int(batch_size)):
                batch = epoch_indices[start : start + int(batch_size)]
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_users[batch], train_items[batch])
                prediction = logits if binary else torch.sigmoid(logits)
                loss = criterion(prediction, train_targets[batch])
                loss.backward()
                optimizer.step()

        model.eval()
        prediction_parts = []
        with torch.no_grad():
            for start in range(0, validation_indices.size, int(batch_size)):
                stop = min(start + int(batch_size), validation_indices.size)
                logits = model(validation_users[start:stop], validation_items[start:stop])
                prediction_parts.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        predictions = np.concatenate(prediction_parts)
        elapsed = float(time.perf_counter() - started)
        metrics = _prediction_metrics(
            interactions[validation_indices, 2],
            predictions,
            interactions[validation_indices, 0].astype(np.int64),
        )
        results.append(
            {
                "model": "learned_embedding_mlp",
                "dimension": dimension,
                "hidden": int(hidden),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "learning_rate": float(learning_rate),
                "weight_decay": float(weight_decay),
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
                "peak_device_memory_bytes": (
                    int(torch.cuda.max_memory_allocated(torch_device))
                    if torch_device.type == "cuda"
                    else None
                ),
                "embedding_source": "random_initialized_trainable",
                "model_input": "concat_user_item_embeddings",
                "train_samples": int(train_indices.size),
                "validation_samples": int(validation_indices.size),
                "fit_seconds": elapsed,
                "embedding_parameter_count": int(
                    model.user_embedding.weight.numel()
                    + model.item_embedding.weight.numel()
                ),
                "predictor_parameter_count": int(
                    sum(parameter.numel() for parameter in model.predictor.parameters())
                ),
                "parameter_count": int(
                    sum(parameter.numel() for parameter in model.parameters())
                ),
                "float32_parameter_bytes": int(
                    sum(parameter.numel() for parameter in model.parameters())
                    * np.dtype(np.float32).itemsize
                ),
                **{f"validation_{key}": value for key, value in metrics.items()},
            }
        )
    return results


def plot_fit_sweep(report: Dict[str, Any], output_path: Path) -> None:
    """Render an academic four-panel dimension/model-selection summary."""
    import matplotlib.pyplot as plt

    points = report["points"]
    dims = np.asarray([point["dimension"] for point in points], dtype=int)
    energy = np.asarray(
        [
            np.nan
            if point["train_matrix_energy_explained"] is None
            else point["train_matrix_energy_explained"]
            for point in points
        ],
        dtype=float,
    )
    r2 = np.asarray(
        [np.nan if point["validation_r2"] is None else point["validation_r2"] for point in points]
    )
    rmse = np.asarray([point["validation_rmse"] for point in points])
    mae = np.asarray([point["validation_mae"] for point in points])
    macro_rmse = np.asarray([point["validation_macro_user_rmse"] for point in points])
    factor_mb = np.asarray([point["float32_factor_bytes"] for point in points]) / (1024**2)
    neural = report.get("neural_points", [])
    neural_dims = np.asarray([point["dimension"] for point in neural], dtype=int)
    all_dims = sorted(set(dims.tolist()) | set(neural_dims.tolist()))

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(dims, energy, "o-", label="train sparse-matrix energy")
    ax.plot(dims, r2, "s-", label="model-selection validation $R^2$")
    neural_r2 = [point for point in neural if point.get("validation_r2") is not None]
    if neural_r2:
        ax.scatter(
            [point["dimension"] for point in neural_r2],
            [point["validation_r2"] for point in neural_r2],
            marker="^",
            s=55,
            label="learned-embedding MLP $R^2$",
        )
    ax.set_ylabel("fraction / $R^2$")
    ax.set_title("Representation explanatory power")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(dims, rmse, "o-", label="SVD RMSE")
    ax.plot(dims, mae, "s-", label="SVD MAE")
    baseline_rmse = report["baseline"]["validation_rmse"]
    ax.axhline(baseline_rmse, color="0.5", linestyle="--", label="global-mean RMSE")
    if neural:
        ax.scatter(
            [point["dimension"] for point in neural],
            [point["validation_rmse"] for point in neural],
            marker="^",
            s=55,
            label="learned-embedding MLP RMSE",
        )
    ax.set_ylabel("error")
    ax.set_title("Held-out prediction error")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(dims, macro_rmse, "o-", label="macro user RMSE")
    ax.plot(dims, rmse, "s--", label="micro RMSE")
    ax.set_xlabel("latent dimension $d$")
    ax.set_ylabel("RMSE")
    ax.set_title("User-balanced validation")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(dims, factor_mb, "o-", label="SVD factors")
    if neural:
        ax.scatter(
            neural_dims,
            [point["float32_parameter_bytes"] / (1024**2) for point in neural],
            marker="^",
            s=55,
            label="embedding MLP",
        )
    ax.set_xlabel("latent dimension $d$")
    ax.set_ylabel("MiB (float32 parameters)")
    ax.set_title("Model size")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.set_xticks(all_dims)
        ax.grid(True, alpha=0.2)
    figure.suptitle(
        f"{report['dataset']} · {report['feedback_type']} · "
        "model-selection validation (final evaluation untouched)",
        fontsize=11,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
