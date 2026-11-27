"""
Generate payloads for the interactive HTML dashboard.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Per-story result cache keyed by (story_name, params_hash).
# Avoids recomputing unchanged env stories on every Apply call.
# Kept small: evict oldest entries when limit is exceeded.
# ---------------------------------------------------------------------------
_STORY_CACHE: Dict[str, Any] = {}
_STORY_CACHE_MAX = 64


def _params_key(d: Dict[str, Any]) -> str:
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _cache_get(tag: str, params: Dict[str, Any]):
    return _STORY_CACHE.get(f"{tag}_{_params_key(params)}")


def _cache_put(tag: str, params: Dict[str, Any], value: Any) -> None:
    if len(_STORY_CACHE) >= _STORY_CACHE_MAX:
        # Evict oldest half
        keys = list(_STORY_CACHE)
        for k in keys[: len(keys) // 2]:
            del _STORY_CACHE[k]
    _STORY_CACHE[f"{tag}_{_params_key(params)}"] = value


from ..core.distributions import DISTRIBUTION_CATALOG
from ..data.loaders import LOADER_TABLE, DataBundle, auto_detect_data_dir
from ..data.pipeline import TRANSFORM_TABLE, DataPipeline, summarize_bundle
from ..data.transforms import decompose_interactions
from ..envs.arrival import create_arrival
from ..envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from ..envs.mab import StochasticMABEnv
from ..envs.real_data import RealDataEnv
from ..envs.synthetic import SyntheticLinearEnv

DEFAULT_DASHBOARD_CONFIG: Dict[str, Any] = {
    "seed": 7,
    "selected_env": "contextual",
    "environments": {
        "mab": {
            "n_arms": 10,
            "dim": 1,
            "reward_distribution": "bernoulli",
            "mean_distribution": "beta",
            "mean_distribution_params": {"a": 2.0, "b": 5.0},
            "noise_std": 0.1,
        },
        "contextual": {
            "preset": "single_user",
            "n_arms": 12,
            "dim": 8,
            "noise_std": 0.05,
            "drift_type": "none",
            "drift_rate": 0.01,
            "n_users": 1,
            "n_clusters": 1,
            "total_arms": 0,
            "arrival": "uniform",
            "arrival_params": {},
            "theta_distribution": "gmm",
            "theta_distribution_params": {
                "n_components": 3,
                "component_std": 0.18,
                "mean_scale": 2.6,
            },
            "context_distribution": "uniform",
            "context_distribution_params": {},
            "item_distribution": "normal",
            "item_distribution_params": {},
            "candidate_policy": "fixed_pool",
        },
        "real_data": {
            "n_arms": 10,
            "noise_std": 0.0,
            "arrival": "frequency",
            "arrival_params": {},
            "data_source": "movielens_npy",
            "feature_mode": "precomputed",
            "decomposition_method": "svd",
            "target_dim": 10,
            "feedback_type": "continuous",
            "k_core": 5,
            "amazon_category": "All_Beauty",
            "kuairec_matrix": "small",
            "data_dir": "",
            "ratings_path": "",
            "movies_path": "",
            "n_users": 64,
            "n_items": 180,
            "dim": 20,
            "n_clusters": 4,
            "theta_distribution": "gmm",
            "theta_distribution_params": {
                "n_components": 4,
                "component_std": 0.2,
                "mean_scale": 2.2,
            },
            "item_distribution": "sparse",
            "item_distribution_params": {"active_dims": 4, "jitter": 0.04},
        },
    },
    "pipeline": {
        "source": "synthetic",
        "n_users": 36,
        "n_items": 120,
        "dim": 12,
        "n_clusters": 4,
        "theta_distribution": "gmm",
        "theta_distribution_params": {"n_components": 4, "component_std": 0.15, "mean_scale": 2.7},
        "item_distribution": "sparse",
        "item_distribution_params": {"active_dims": 4, "jitter": 0.03},
        "transforms": [
            {"name": "svd_reduce", "kwargs": {"target_dim": 6}},
            {"name": "normalize", "kwargs": {}},
            {"name": "subsample_users", "kwargs": {"n_users": 18}},
            {"name": "binarize", "kwargs": {"threshold": 0.0}},
        ],
    },
}


CONTEXTUAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "single_user": {
        "n_users": 1,
        "n_clusters": 1,
        "total_arms": 0,
        "n_arms": 12,
        "dim": 8,
        "noise_std": 0.05,
        "arrival": "uniform",
        "arrival_params": {},
        "theta_distribution": "gmm",
        "theta_distribution_params": {"n_components": 3, "component_std": 0.18, "mean_scale": 2.6},
        "context_distribution": "uniform",
        "context_distribution_params": {},
        "item_distribution": "normal",
        "item_distribution_params": {},
        "candidate_policy": "fixed_pool",
    },
    "clustering": {
        "n_users": 64,
        "n_clusters": 4,
        "total_arms": 180,
        "n_arms": 16,
        "dim": 8,
        "noise_std": 0.15,
        "arrival": "uniform",
        "arrival_params": {},
        "theta_distribution": "gmm",
        "theta_distribution_params": {"n_components": 4, "component_std": 0.12, "mean_scale": 2.8},
        "context_distribution": "uniform",
        "context_distribution_params": {},
        "item_distribution": "sparse",
        "item_distribution_params": {"active_dims": 3, "jitter": 0.05},
        "candidate_policy": "fixed_pool",
    },
    "heterogeneous": {
        "n_users": 60,
        "n_clusters": 3,
        "total_arms": 150,
        "n_arms": 16,
        "dim": 8,
        "noise_std": 0.1,
        "arrival": "uniform",
        "arrival_params": {},
        "theta_distribution": "correlated",
        "theta_distribution_params": {"correlation": 0.82, "noise_scale": 0.35},
        "context_distribution": "uniform",
        "context_distribution_params": {},
        "item_distribution": "gmm",
        "item_distribution_params": {"n_components": 4, "component_std": 0.2, "mean_scale": 2.4},
        "candidate_policy": "fixed_pool",
    },
}

CONTROL_SCHEMA: Dict[str, List[Dict[str, Any]]] = {
    "mab": [
        {"key": "n_arms", "label": "Arms", "type": "number", "min": 2, "max": 32, "step": 1},
        {"key": "dim", "label": "Dummy dim", "type": "number", "min": 1, "max": 16, "step": 1},
        {
            "key": "reward_distribution",
            "label": "Reward distribution",
            "type": "select",
            "options": ["bernoulli", "gaussian", "deterministic"],
        },
        {
            "key": "mean_distribution",
            "label": "Mean distribution",
            "type": "select",
            "options": ["uniform", "beta", "fixed_gap"],
        },
        {"key": "mean_distribution_params", "label": "Mean params (JSON)", "type": "json"},
        {
            "key": "noise_std",
            "label": "Noise (Gaussian)",
            "type": "number",
            "min": 0,
            "max": 1,
            "step": 0.01,
        },
    ],
    "contextual": [
        {
            "key": "preset",
            "label": "Preset",
            "type": "select",
            "options": ["single_user", "clustering", "heterogeneous", "custom"],
        },
        {
            "key": "n_arms",
            "label": "Arms per round",
            "type": "number",
            "min": 2,
            "max": 64,
            "step": 1,
        },
        {"key": "dim", "label": "Dimension", "type": "number", "min": 2, "max": 32, "step": 1},
        {"key": "noise_std", "label": "Noise", "type": "number", "min": 0, "max": 2, "step": 0.01},
        {
            "key": "drift_type",
            "label": "Non-stationarity",
            "type": "select",
            "options": ["none", "smooth", "abrupt"],
        },
        {
            "key": "drift_rate",
            "label": "Drift rate",
            "type": "number",
            "min": 0.001,
            "max": 0.5,
            "step": 0.001,
            "show_when": {"drift_type": ["smooth", "abrupt"]},
        },
        {"key": "n_users", "label": "Users", "type": "number", "min": 1, "max": 300, "step": 1},
        {
            "key": "n_clusters",
            "label": "User clusters",
            "type": "number",
            "min": 1,
            "max": 20,
            "step": 1,
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
        {
            "key": "total_arms",
            "label": "Item pool size",
            "type": "number",
            "min": 0,
            "max": 500,
            "step": 1,
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
        {
            "key": "arrival",
            "label": "User arrival",
            "type": "select",
            "options": ["uniform", "frequency", "zipf", "round_robin", "periodic", "bursty"],
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
        {
            "key": "theta_distribution",
            "label": "Theta distribution",
            "type": "select",
            "options": sorted(DISTRIBUTION_CATALOG),
        },
        {
            "key": "context_distribution",
            "label": "Context distribution",
            "type": "select",
            "options": sorted(DISTRIBUTION_CATALOG),
        },
        {
            "key": "item_distribution",
            "label": "Item distribution",
            "type": "select",
            "options": sorted(DISTRIBUTION_CATALOG),
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
        {
            "key": "candidate_policy",
            "label": "Candidate menus",
            "type": "select",
            "options": ["fixed_pool", "fresh"],
            "show_when": {"preset": ["clustering", "custom"]},
        },
        {"key": "theta_distribution_params", "label": "Theta params (JSON)", "type": "json"},
        {"key": "context_distribution_params", "label": "Context params (JSON)", "type": "json"},
        {
            "key": "item_distribution_params",
            "label": "Item params (JSON)",
            "type": "json",
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
        {
            "key": "arrival_params",
            "label": "Arrival params (JSON)",
            "type": "json",
            "show_when": {"preset": ["clustering", "heterogeneous", "custom"]},
        },
    ],
    "real_data": [
        {
            "key": "data_source",
            "label": "Data source",
            "type": "select",
            "options": [
                "movielens_npy",
                "yelp_npy",
                "lastfm",
                "amazon_reviews_2023",
                "kuairec",
                "movielens_csv",
                "synthetic",
            ],
        },
        {
            "key": "feature_mode",
            "label": "Feature mode",
            "type": "select",
            "options": ["precomputed", "decompose"],
            "show_when": {"data_source": ["movielens_npy", "yelp_npy"]},
        },
        {
            "key": "decomposition_method",
            "label": "Decomposition",
            "type": "select",
            "options": ["svd", "pca", "nmf", "random_projection"],
            "show_when": {"data_source": ["movielens_npy", "yelp_npy", "movielens_csv"]},
        },
        {
            "key": "target_dim",
            "label": "Target dimension",
            "type": "number",
            "min": 2,
            "max": 100,
            "step": 1,
            "show_when": {
                "data_source": [
                    "movielens_npy",
                    "yelp_npy",
                    "lastfm",
                    "amazon_reviews_2023",
                    "kuairec",
                    "movielens_csv",
                ]
            },
        },
        {
            "key": "n_arms",
            "label": "Arms per round",
            "type": "number",
            "min": 2,
            "max": 64,
            "step": 1,
        },
        {"key": "noise_std", "label": "Noise", "type": "number", "min": 0, "max": 2, "step": 0.01},
        {
            "key": "arrival",
            "label": "User arrival",
            "type": "select",
            "options": ["uniform", "frequency", "zipf", "round_robin", "periodic", "bursty"],
        },
        {
            "key": "data_dir",
            "label": "Data dir",
            "type": "text",
            "show_when": {
                "data_source": [
                    "movielens_npy",
                    "yelp_npy",
                    "lastfm",
                    "amazon_reviews_2023",
                    "kuairec",
                ]
            },
        },
        {
            "key": "feedback_type",
            "label": "Feedback",
            "type": "select",
            "options": ["continuous", "binary"],
            "show_when": {
                "data_source": ["lastfm", "amazon_reviews_2023", "kuairec"]
            },
        },
        {
            "key": "k_core",
            "label": "Interaction k-core",
            "type": "number",
            "min": 1,
            "max": 50,
            "step": 1,
            "show_when": {
                "data_source": ["lastfm", "amazon_reviews_2023", "kuairec"]
            },
        },
        {
            "key": "amazon_category",
            "label": "Amazon category",
            "type": "text",
            "show_when": {"data_source": ["amazon_reviews_2023"]},
        },
        {
            "key": "kuairec_matrix",
            "label": "KuaiRec matrix",
            "type": "select",
            "options": ["small", "big"],
            "show_when": {"data_source": ["kuairec"]},
        },
        {
            "key": "ratings_path",
            "label": "Ratings CSV",
            "type": "text",
            "show_when": {"data_source": ["movielens_csv"]},
        },
        {
            "key": "movies_path",
            "label": "Movies CSV",
            "type": "text",
            "show_when": {"data_source": ["movielens_csv"]},
        },
        {"key": "arrival_params", "label": "Arrival params (JSON)", "type": "json"},
        {
            "key": "n_users",
            "label": "Users",
            "type": "number",
            "min": 4,
            "max": 300,
            "step": 1,
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "n_items",
            "label": "Items",
            "type": "number",
            "min": 8,
            "max": 500,
            "step": 1,
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "dim",
            "label": "Dimension",
            "type": "number",
            "min": 2,
            "max": 64,
            "step": 1,
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "n_clusters",
            "label": "Clusters",
            "type": "number",
            "min": 1,
            "max": 20,
            "step": 1,
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "theta_distribution",
            "label": "Theta distribution",
            "type": "select",
            "options": sorted(DISTRIBUTION_CATALOG),
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "item_distribution",
            "label": "Item distribution",
            "type": "select",
            "options": sorted(DISTRIBUTION_CATALOG),
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "theta_distribution_params",
            "label": "Theta params (JSON)",
            "type": "json",
            "show_when": {"data_source": ["synthetic"]},
        },
        {
            "key": "item_distribution_params",
            "label": "Item params (JSON)",
            "type": "json",
            "show_when": {"data_source": ["synthetic"]},
        },
    ],
}


def _t(en: str, zh: str) -> Dict[str, str]:
    return {"en": en, "zh": zh}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _project_pca(
    points: np.ndarray, n_components: int, *, _vt: "np.ndarray | None" = None
) -> np.ndarray:
    """PCA projection.  Pass *_vt* (pre-computed right singular vectors from
    np.linalg.svd on the centred data) to avoid recomputing SVD when projecting
    the same point cloud to multiple dimensions."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2D array")
    if n_components < 1:
        raise ValueError("n_components must be positive")
    if points.shape[0] == 0:
        return np.zeros((0, n_components))
    if points.shape[1] < n_components:
        pad = np.zeros((points.shape[0], n_components - points.shape[1]))
        return np.hstack([points, pad])
    centered = points - np.mean(points, axis=0, keepdims=True)
    if centered.shape[0] == 1:
        pad = np.zeros((1, max(0, n_components - centered.shape[1])))
        return np.hstack([centered[:, :n_components], pad])[:, :n_components]
    if _vt is None:
        _, _, _vt = np.linalg.svd(centered, full_matrices=False)
    basis = _vt[:n_components].T
    coords = centered @ basis
    if coords.shape[1] < n_components:
        coords = np.hstack([coords, np.zeros((coords.shape[0], n_components - coords.shape[1]))])
    return coords[:, :n_components]


def _project_2d(points: np.ndarray) -> np.ndarray:
    return _project_pca(points, 2)


def _project_axis(points: np.ndarray, n_components: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2D array")
    if points.shape[0] == 0:
        return np.zeros((0, n_components))
    centered = points - np.mean(points, axis=0, keepdims=True)
    if centered.shape[1] < n_components:
        centered = np.hstack(
            [centered, np.zeros((centered.shape[0], n_components - centered.shape[1]))]
        )
    return centered[:, :n_components]


def _project_random(points: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2D array")
    if points.shape[0] == 0:
        return np.zeros((0, n_components))
    centered = points - np.mean(points, axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(centered.shape[1], n_components))
    basis /= np.maximum(np.linalg.norm(basis, axis=0, keepdims=True), 1e-8)
    coords = centered @ basis
    if coords.shape[1] < n_components:
        coords = np.hstack([coords, np.zeros((coords.shape[0], n_components - coords.shape[1]))])
    return coords[:, :n_components]


def _sample_rows(values: np.ndarray, max_points: int = 120, seed: int = 0) -> np.ndarray:
    if values.shape[0] <= max_points:
        return values
    rng = np.random.default_rng(seed)
    idx = rng.choice(values.shape[0], size=max_points, replace=False)
    return values[idx]


def _sample_geometry(
    points: np.ndarray,
    labels: Sequence[str],
    groups: Sequence[int],
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, List[str], List[int]]:
    labels = list(labels)
    groups = [int(group) for group in groups]
    if points.shape[0] <= max_points:
        return points, labels, groups
    rng = np.random.default_rng(seed)
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx], [labels[i] for i in idx], [groups[i] for i in idx]


def _coords_payload(
    coords: np.ndarray, labels: Sequence[str], groups: Sequence[int]
) -> List[Dict[str, Any]]:
    dims = coords.shape[1]
    payload: List[Dict[str, Any]] = []
    for index, (label, group) in enumerate(zip(labels, groups)):
        item = {"label": label, "group": int(group)}
        item["x"] = float(coords[index, 0]) if dims > 0 else 0.0
        item["y"] = float(coords[index, 1]) if dims > 1 else 0.0
        if dims > 2:
            item["z"] = float(coords[index, 2])
        payload.append(item)
    return payload


def _sample_options(point_count: int, default_points: int) -> List[int]:
    options = {25, 50, 100, default_points, point_count}
    return sorted(option for option in options if 0 < option <= point_count)


def _geometry_payload(
    points: np.ndarray,
    labels: Sequence[str],
    groups: Sequence[int],
    legend: Dict[int, str],
    *,
    max_points: int = 240,
    default_points: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    sampled_points, sampled_labels, sampled_groups = _sample_geometry(
        points, labels, groups, max_points=max_points, seed=seed
    )
    supports_3d = sampled_points.shape[1] >= 3

    # Compute SVD once and share it across all PCA projections (2-D and 3-D).
    _shared_vt: "np.ndarray | None" = None
    if sampled_points.shape[0] > 1 and sampled_points.shape[1] >= 2:
        try:
            _centered = sampled_points - np.mean(sampled_points, axis=0, keepdims=True)
            _, _, _shared_vt = np.linalg.svd(_centered, full_matrices=False)
        except np.linalg.LinAlgError:
            _shared_vt = None

    projection_2d = {
        "pca": _coords_payload(
            _project_pca(sampled_points, 2, _vt=_shared_vt), sampled_labels, sampled_groups
        ),
        "axis": _coords_payload(_project_axis(sampled_points, 2), sampled_labels, sampled_groups),
        "random": _coords_payload(
            _project_random(sampled_points, 2, seed + 17), sampled_labels, sampled_groups
        ),
    }
    projection_3d = (
        {
            "pca": _coords_payload(
                _project_pca(sampled_points, 3, _vt=_shared_vt), sampled_labels, sampled_groups
            ),
            "axis": _coords_payload(
                _project_axis(sampled_points, 3), sampled_labels, sampled_groups
            ),
            "random": _coords_payload(
                _project_random(sampled_points, 3, seed + 31), sampled_labels, sampled_groups
            ),
        }
        if supports_3d
        else {}
    )
    return {
        "legend": {str(key): value for key, value in legend.items()},
        "default_sample_size": min(default_points, sampled_points.shape[0]),
        "sample_options": _sample_options(sampled_points.shape[0], default_points),
        "point_count": int(sampled_points.shape[0]),
        "dimension": int(sampled_points.shape[1]),
        "supports_3d": supports_3d,
        "projection_2d": projection_2d,
        "projection_3d": projection_3d,
    }


def _scatter_payload(
    points: np.ndarray,
    labels: Sequence[str],
    groups: Sequence[int],
    legend: Dict[int, str],
    title: Any,
    *,
    max_points: int = 240,
    default_points: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    geometry = _geometry_payload(
        points,
        labels,
        groups,
        legend,
        max_points=max_points,
        default_points=default_points,
        seed=seed,
    )
    coords = geometry["projection_2d"]["pca"]
    return {
        "title": title,
        "points": coords,
        "legend": geometry["legend"],
        "geometry": geometry,
    }


def _bar_payload(values: Sequence[float], labels: Sequence[str], title: Any) -> Dict[str, Any]:
    return {
        "title": title,
        "bars": [{"label": label, "value": float(value)} for label, value in zip(labels, values)],
    }


def _heatmap_payload(
    matrix: np.ndarray, row_labels: Sequence[str], col_labels: Sequence[str], title: Any
) -> Dict[str, Any]:
    return {
        "title": title,
        "rows": list(row_labels),
        "cols": list(col_labels),
        "values": [[float(v) for v in row] for row in matrix],
    }


def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = vectors / np.maximum(norms, 1e-8)
    return safe @ safe.T


def _metric_cards(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"label": key.replace("_", " "), "value": value} for key, value in summary.items()]


def _arrival_debugger_payload(
    *,
    n_users: int,
    seed: int,
    arrival: str = "uniform",
    arrival_params: Dict[str, Any] | None = None,
    current_user: int | None = None,
    max_rounds: int = 9999,
) -> Dict[str, Any]:
    model = create_arrival(arrival, n_users=n_users, seed=seed, **(arrival_params or {}))
    visits = [[] for _ in range(n_users)]
    for round_idx in range(1, max_rounds + 1):
        visits[model.next_user()].append(round_idx)
    return {
        "mode": "user_arrival",
        "selected_user": int(current_user or 0),
        "max_rounds": max_rounds,
        "visits_by_user": visits,
    }


def _bundle_projection(bundle_summary_name: str, bundle: Any, title: str) -> Dict[str, Any]:
    points = _sample_rows(bundle.item_features, max_points=100)
    labels = [f"item {i}" for i in range(points.shape[0])]
    summary = summarize_bundle(bundle)
    payload = _scatter_payload(
        points, labels, [0] * points.shape[0], {0: bundle_summary_name}, title
    )
    payload["stats"] = {
        "sampled_items": int(points.shape[0]),
        "total_items": int(bundle.item_features.shape[0]),
        "item_dim": int(bundle.item_features.shape[1]),
        "n_users": int(bundle.user_features.shape[0]),
        "n_interactions": int(summary.get("n_interactions", 0)),
    }
    return payload


def _feature_projection(
    feature_name: str, features: np.ndarray, title: Dict[str, str], seed: int
) -> Dict[str, Any]:
    points = _sample_rows(features, max_points=100, seed=seed)
    labels = [f"{feature_name} {i}" for i in range(points.shape[0])]
    payload = _scatter_payload(points, labels, [0] * points.shape[0], {0: feature_name}, title)
    payload["stats"] = {
        "sampled_points": int(points.shape[0]),
        "total_points": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
    }
    return payload


def _real_data_bundle(params: Dict[str, Any], seed: int) -> DataBundle:
    source = str(params.get("data_source", "movielens_npy") or "movielens_npy")
    feature_mode = str(params.get("feature_mode", "precomputed"))
    decomp_method = str(params.get("decomposition_method", "svd"))
    target_dim = int(params.get("target_dim", 10))

    # Synthetic fallback
    fallback_kwargs = {
        "n_users": int(params.get("n_users", 64)),
        "n_items": int(params.get("n_items", 180)),
        "dim": int(params.get("dim", 20)),
        "n_clusters": int(params.get("n_clusters", 4)),
        "theta_distribution": str(params.get("theta_distribution", "gmm")),
        "theta_distribution_params": dict(params.get("theta_distribution_params") or {}),
        "item_distribution": str(params.get("item_distribution", "sparse")),
        "item_distribution_params": dict(params.get("item_distribution_params") or {}),
        "seed": seed,
    }

    if source == "synthetic":
        bundle = LOADER_TABLE["synthetic"](**fallback_kwargs)
        bundle.meta["data_source"] = "synthetic"
        bundle.meta["fallback"] = False
        return bundle

    # Try to load real data
    try:
        if source in {
            "movielens_npy",
            "yelp_npy",
            "lastfm",
            "amazon_reviews_2023",
            "kuairec",
        }:
            data_dir = str(params.get("data_dir", "") or "")
            if not data_dir:
                data_dir = auto_detect_data_dir() or ""
            if data_dir:
                if source in {"lastfm", "amazon_reviews_2023", "kuairec"}:
                    loader_kwargs = {
                        "data_dir": data_dir,
                        "dim": target_dim,
                        "k_core": int(params.get("k_core", 5)),
                        "feedback_type": str(params.get("feedback_type", "continuous")),
                        "seed": seed,
                    }
                    if source == "amazon_reviews_2023":
                        loader_kwargs["category"] = str(
                            params.get("amazon_category", "All_Beauty")
                        )
                    elif source == "kuairec":
                        loader_kwargs["matrix"] = str(params.get("kuairec_matrix", "small"))
                    bundle = LOADER_TABLE[source](
                        **loader_kwargs,
                    )
                else:
                    bundle = LOADER_TABLE[source](data_dir=data_dir)
                bundle.meta["data_source"] = source
                bundle.meta["fallback"] = False
                bundle.meta["data_dir"] = data_dir
                # Native interaction loaders already split and fit train-only factors.
                if source in {"lastfm", "amazon_reviews_2023", "kuairec"}:
                    bundle.meta["feature_mode"] = "train_only_sparse_randomized_svd"
                elif feature_mode == "decompose":
                    bundle = decompose_interactions(
                        bundle,
                        method=decomp_method,
                        target_dim=target_dim,
                        seed=seed,
                    )
                    bundle.meta["feature_mode"] = "decompose"
                else:
                    bundle.meta["feature_mode"] = "precomputed"
                return bundle
        elif source == "movielens_csv":
            ratings_path = str(params.get("ratings_path", "") or "")
            movies_path = str(params.get("movies_path", "") or "")
            if ratings_path:
                bundle = LOADER_TABLE[source](
                    ratings_path=ratings_path,
                    movies_path=movies_path or None,
                )
                bundle.meta["data_source"] = source
                bundle.meta["fallback"] = False
                bundle = decompose_interactions(
                    bundle,
                    method=decomp_method,
                    target_dim=target_dim,
                    seed=seed,
                )
                bundle.meta["feature_mode"] = "decompose"
                return bundle
    except Exception:
        pass  # fall through to fallback

    # Fallback to synthetic
    fallback = LOADER_TABLE["synthetic"](**fallback_kwargs)
    fallback.name = f"{source}_demo"
    fallback.meta["data_source"] = source
    fallback.meta["fallback"] = True
    return fallback


def _mab_story(params: Dict[str, Any]) -> Dict[str, Any]:
    env = StochasticMABEnv(**params)
    gt = env.get_ground_truth()
    arm_means = gt["arm_means"]
    arm_points = np.stack([arm_means, np.zeros_like(arm_means)], axis=1)
    dummy_contexts = np.ones((max(24, env.n_arms), 1))
    return {
        "title": _t("Basic MAB", "基础 MAB"),
        "tagline": _t(
            "No context: each arm has a fixed mean reward. A clean setting for classical MAB analysis.",
            "无 context：每个 arm 有固定期望 reward，是经典 MAB 分析的最干净设定。",
        ),
        "summary": _t(
            "Use this to inspect how arm mean distributions affect exploration and regret.",
            "用这个环境观察 arm 均值分布如何影响探索和 regret。",
        ),
        "params": params,
        "metrics": _metric_cards(
            {
                "arms": env.n_arms,
                "reward_distribution": gt["reward_distribution"],
                "mean_distribution": gt["mean_distribution"],
            }
        ),
        "flow": [
            _t(
                "Sample per-arm means from the configured mean distribution.",
                "从配置的均值分布采样各 arm 的期望 reward。",
            ),
            _t(
                "Every round, the context is a dummy all-ones matrix; reward does not depend on it.",
                "每轮 context 均为全 1  dummy 矩阵，reward 不依赖 context。",
            ),
            _t(
                "Each pull samples from the arm's reward distribution (Bernoulli, Gaussian, or deterministic).",
                "每次拉动从该 arm 的 reward 分布（Bernoulli、Gaussian 或 deterministic）采样。",
            ),
            _t("Regret is measured against the optimal arm.", "Regret 相对于最优 arm 计算。"),
        ],
        "notes": [
            _t(
                "Beta mean distribution often yields diverse arm gaps suitable for exploration studies.",
                "Beta 均值分布通常会产生适合探索研究的多样化 arm 间隔。",
            ),
            _t(
                "fixed_gap makes it easy to control the gap between best and suboptimal arms.",
                "fixed_gap 可以方便地控制最优与非最优 arm 之间的差距。",
            ),
        ],
        "scatters": [
            _scatter_payload(
                arm_points,
                [f"arm {i}" for i in range(arm_points.shape[0])],
                list(range(arm_points.shape[0])),
                {i: f"arm {i}" for i in range(arm_points.shape[0])},
                _t("Arm Mean Layout", "Arm Mean Layout"),
                seed=int(params["seed"]) + 1,
            ),
            _scatter_payload(
                dummy_contexts,
                [f"context {i}" for i in range(dummy_contexts.shape[0])],
                [0] * dummy_contexts.shape[0],
                {0: "dummy context"},
                _t("Dummy Context Layout", "Dummy Context Layout"),
                seed=int(params["seed"]) + 2,
            ),
        ],
        "bars": [
            _bar_payload(
                arm_means.tolist(),
                [f"arm {i}" for i in range(len(arm_means))],
                _t("Arm Expected Rewards", "各 Arm 期望 Reward"),
            )
        ],
        "heatmaps": [],
    }


def _contextual_story(params: Dict[str, Any]) -> Dict[str, Any]:
    n_users = int(params.get("n_users", 1))
    n_clusters = int(params.get("n_clusters", 1))
    total_arms = int(params.get("total_arms", 0))
    multi_user = n_users > 1

    # Decide which underlying environment to use
    if multi_user and total_arms > 0:
        clustering_params = {
            key: value
            for key, value in params.items()
            if key
            not in {
                "preset",
                "drift_type",
                "drift_rate",
                "context_distribution",
                "context_distribution_params",
            }
        }
        env = ClusteringBanditEnv(**clustering_params)
        ctx = env.get_context()
        gt = env.get_ground_truth()
        uid = int(ctx.user_id)
        user_thetas = gt["user_thetas"]
        cluster_ids = gt["user_cluster_ids"]
        arm_pool = gt["arm_pool"]
        current_items = ctx.features
        user_theta = user_thetas[uid]
        expected = ctx.features @ user_theta
        theta_for_scatter = user_thetas
        scatter_labels = [f"user {i}" for i in range(user_thetas.shape[0])]
        scatter_groups = cluster_ids.tolist()
        scatter_legend = {i: f"cluster {i}" for i in range(n_clusters)}
        scatter1_title = _t("User Theta Cloud", "用户 Theta 云图")
        if arm_pool is None:
            scatter2 = _scatter_payload(
                current_items,
                [f"round {i}" for i in range(current_items.shape[0])],
                [0] * current_items.shape[0],
                {0: "fresh menu"},
                _t("Fresh Candidate Menu", "Fresh 候选菜单"),
            )
        else:
            scatter2 = _scatter_payload(
                np.vstack([arm_pool, current_items]),
                [f"pool {i}" for i in range(arm_pool.shape[0])]
                + [f"round {i}" for i in range(current_items.shape[0])],
                [0] * arm_pool.shape[0] + [1] * current_items.shape[0],
                {0: "global pool", 1: "current round"},
                _t("Item Pool vs Current Round", "全局 Item 池与当前轮次"),
            )
        heatmap_data = _cosine_matrix(gt.get("cluster_centres", user_thetas[:n_clusters]))
        heatmap_labels = [f"c{i}" for i in range(heatmap_data.shape[0])]
        heatmap_title = _t("Cluster Center Similarity", "簇中心相似度")
        metric_dict = {
            "users": n_users,
            "clusters": n_clusters,
            "dim": env.dim,
            "round_arms": env.n_arms,
            "item_pool": total_arms if arm_pool is not None else "fresh per interaction",
            "candidate_policy": gt.get("candidate_policy", "fixed_pool"),
            "theta_dist": gt.get("theta_distribution", ""),
            "item_dist": gt.get("item_distribution", ""),
        }
    else:
        # Single-user contextual linear
        env_params = {
            k: v
            for k, v in params.items()
            if k
            not in (
                "preset",
                "n_users",
                "n_clusters",
                "total_arms",
                "arrival",
                "arrival_params",
                "item_distribution",
                "item_distribution_params",
                "candidate_policy",
            )
        }
        env = SyntheticLinearEnv(**env_params)
        ctx = env.get_context()
        gt = env.get_ground_truth()
        context = ctx.features[0]
        expected = gt["theta"] @ context
        theta_for_scatter = gt["theta"]
        scatter_labels = [f"arm {i}" for i in range(theta_for_scatter.shape[0])]
        scatter_groups = list(range(theta_for_scatter.shape[0]))
        scatter_legend = {i: f"arm {i}" for i in range(theta_for_scatter.shape[0])}
        scatter1_title = _t("Theta Layout", "Theta 布局")
        # Batch-sample all context vectors at once instead of 239 individual calls.
        from ..core.distributions import sample_feature_matrix as _sfm

        extra_ctx = _sfm(
            239,
            env.dim,
            env._rng,
            distribution=env._context_distribution,
            params=env._context_distribution_params,
        )
        contexts = np.vstack([context[None, :], extra_ctx])
        scatter2 = _scatter_payload(
            contexts,
            [f"ctx {i}" for i in range(contexts.shape[0])],
            [0] * contexts.shape[0],
            {0: "shared context"},
            _t("Context Samples", "Context 样本"),
        )
        heatmap_data = _cosine_matrix(gt["theta"])
        heatmap_labels = [f"a{i}" for i in range(gt["theta"].shape[0])]
        heatmap_title = _t("Theta Cosine Similarity", "Theta 余弦相似度")
        uid = 0
        metric_dict = {
            "arms": env.n_arms,
            "dim": env.dim,
            "theta_dist": gt["theta_distribution"],
            "context_dist": gt["context_distribution"],
        }

    preset = str(params.get("preset", "single_user"))
    preset_label = {
        "single_user": "Single User",
        "clustering": "Clustering",
        "heterogeneous": "Heterogeneous",
        "custom": "Custom",
    }.get(preset, preset)

    return {
        "title": _t("Contextual Linear Bandit", "上下文线性 Bandit"),
        "tagline": _t(
            r"Reward is \(\theta^\top \mathbf{x} + \epsilon\). "
            r"Configure single-user or multi-user (clustering) via the preset selector.",
            r"Reward 为 \(\theta^\top \mathbf{x} + \epsilon\)。"
            r"通过预设选择器切换单用户或多用户（聚类）模式。",
        ),
        "summary": _t(
            r"The general contextual linear bandit setting. "
            r"Single-user mode: each arm has its own \(\theta_a\), context is shared. "
            r"Multi-user mode: users have clustered \(\theta\), items are drawn from a pool each round. "
            r"All variants share the same reward model \(r = \theta^\top \mathbf{x} + \epsilon\).",
            r"通用上下文线性 bandit 设定。"
            r"单用户模式：每个 arm 有自己的 \(\theta_a\)，context 共享。"
            r"多用户模式：用户有聚类的 \(\theta\)，每轮从物品池抽取候选集。"
            r"所有变体共享同一奖励模型 \(r = \theta^\top \mathbf{x} + \epsilon\)。",
        ),
        "params": {**params, "_preset_label": preset_label},
        "metrics": _metric_cards(metric_dict),
        "flow": [
            _t(
                r"Each agent (arm or user) has a parameter vector \(\theta \in \mathbb{R}^d\) drawn from the configured distribution.",
                r"每个智能体（arm 或用户）有一个参数向量 \(\theta \in \mathbb{R}^d\)，从配置的分布中采样。",
            ),
            _t(
                r"At each round, a context (or item set) is presented and the learner chooses an action.",
                r"每轮呈现一个 context（或物品集），学习器选择一个动作。",
            ),
            _t(
                r"Observed reward \(r = \theta^\top \mathbf{x} + \epsilon\) provides the learning signal.",
                r"观察到的 reward \(r = \theta^\top \mathbf{x} + \epsilon\) 提供学习信号。",
            ),
            _t(
                r"Regret accumulates when the learner picks a suboptimal action relative to the oracle.",
                r"当学习器选择了相对于 oracle 次优的动作时，regret 会累积。",
            ),
        ],
        "notes": [
            _t(
                r"The theta distribution controls the difficulty: GMM creates natural clusters, "
                r"correlated makes arms hard to distinguish, sparse activates only a few dimensions.",
                r"theta 分布控制难度：GMM 产生自然聚类，correlated 使 arm 难以区分，sparse 只激活少数维度。",
            ),
            _t(
                r"In multi-user mode, the key additional challenge is discovering which users share "
                r"similar preferences and transferring knowledge between them.",
                r"在多用户模式下，额外的核心挑战是发现哪些用户有相似偏好并在他们之间传递知识。",
            ),
        ],
        "scatters": [
            _scatter_payload(
                theta_for_scatter,
                scatter_labels,
                scatter_groups,
                scatter_legend,
                scatter1_title,
            ),
            scatter2,
        ],
        "bars": [
            _bar_payload(
                expected.tolist(),
                [f"arm {i}" for i in range(len(expected))],
                _t(f"Expected Reward (user {uid})", f"期望奖励 (用户 {uid})"),
            )
        ],
        "heatmaps": [_heatmap_payload(heatmap_data, heatmap_labels, heatmap_labels, heatmap_title)],
    }


def _clustering_story(params: Dict[str, Any]) -> Dict[str, Any]:
    env = ClusteringBanditEnv(**params)
    ctx = env.get_context()
    gt = env.get_ground_truth()
    uid = int(ctx.user_id)
    user_theta = gt["user_thetas"][uid]
    expected = ctx.features @ user_theta
    cluster_ids = gt["user_cluster_ids"]
    user_thetas = gt["user_thetas"]
    sampled_clusters = cluster_ids
    arm_pool = gt["arm_pool"]
    current_items = ctx.features
    return {
        "title": _t("Clustering Bandit", "聚类 Bandit"),
        "tagline": _t(
            r"Multiple users with latent cluster structure interact with a changing pool of items.",
            r"多个用户具有潜在的簇结构，与一个动态变化的物品池交互。",
        ),
        "summary": _t(
            r"A multi-user bandit where users within the same cluster share a preference vector \(\theta\). "
            r"The key challenge is to discover which users are similar and transfer knowledge between them, "
            r"while each round only a subset of items is available.",
            r"一个多用户 bandit 问题，同一簇内的用户共享偏好向量 \(\theta\)。"
            r"核心挑战是发现哪些用户相似并在他们之间传递知识，同时每轮只有部分物品可选。",
        ),
        "params": params,
        "metrics": _metric_cards(
            {
                "users": env.n_users,
                "clusters": env.n_clusters,
                "theta_distribution": gt["theta_distribution"],
                "item_distribution": gt["item_distribution"],
            }
        ),
        "flow": [
            _t(
                r"There are \(K\) latent user clusters; users in cluster \(k\) share preference \(\theta_k\).",
                r"存在 \(K\) 个潜在用户簇；簇 \(k\) 中的用户共享偏好 \(\theta_k\)。",
            ),
            _t(
                r"Each round, a user \(u_t\) arrives and a subset of items is sampled from the global pool.",
                r"每轮一个用户 \(u_t\) 到达，并从全局物品池中采样一个子集。",
            ),
            _t(
                r"Reward for choosing item \(\mathbf{x}\) is \(\theta_{c(u_t)}^\top \mathbf{x} + \epsilon\), where \(c(u)\) is user \(u\)'s cluster.",
                r"选择物品 \(\mathbf{x}\) 的 reward 为 \(\theta_{c(u_t)}^\top \mathbf{x} + \epsilon\)，其中 \(c(u)\) 是用户 \(u\) 所在的簇。",
            ),
            _t(
                r"The learner does not know the cluster assignments — it must infer them from reward feedback.",
                r"学习器不知道簇分配——它必须从 reward 反馈中推断。",
            ),
        ],
        "notes": [
            _t(
                r"When users in the same cluster share observations, the effective sample size grows faster and regret decreases.",
                r"当同簇用户共享观察时，有效样本量增长更快，regret 下降更快。",
            ),
            _t(
                r"The difficulty depends on inter-cluster separation: if clusters are close in \(\theta\)-space, mis-grouping has low cost; if far apart, getting clusters right matters a lot.",
                r"难度取决于簇间分离度：如果簇在 \(\theta\) 空间中很近，错误分组代价低；如果很远，正确分组非常重要。",
            ),
        ],
        "scatters": [
            _scatter_payload(
                user_thetas,
                [f"user {i}" for i in range(user_thetas.shape[0])],
                sampled_clusters.tolist(),
                {i: f"cluster {i}" for i in range(env.n_clusters)},
                _t("User Theta Cloud", "用户 Theta 云图"),
            ),
            _scatter_payload(
                np.vstack([arm_pool, current_items]),
                [f"pool {i}" for i in range(arm_pool.shape[0])]
                + [f"round {i}" for i in range(current_items.shape[0])],
                [0] * arm_pool.shape[0] + [1] * current_items.shape[0],
                {0: "global pool", 1: "current round"},
                _t("Item Pool vs Current Round", "全局 Item 池与当前轮次"),
            ),
        ],
        "bars": [
            _bar_payload(
                expected.tolist(),
                [f"arm {i}" for i in range(len(expected))],
                _t(f"Expected Reward for user {uid}", f"用户 {uid} 的期望奖励"),
            )
        ],
        "debugger": _arrival_debugger_payload(
            n_users=env.n_users,
            seed=int(params["seed"]),
            arrival=str(params.get("arrival", "uniform")),
            arrival_params=dict(params.get("arrival_params") or {}),
            current_user=uid,
        ),
        "heatmaps": [
            _heatmap_payload(
                _cosine_matrix(gt["cluster_centres"]),
                [f"c{i}" for i in range(env.n_clusters)],
                [f"c{i}" for i in range(env.n_clusters)],
                _t("Cluster Center Similarity", "簇中心相似度"),
            )
        ],
    }


def _heterogeneous_story(params: Dict[str, Any]) -> Dict[str, Any]:
    env = HeterogeneousItemEnv(**params)
    ctx = env.get_context()
    gt = env.get_ground_truth()
    uid = int(ctx.user_id)
    user_cluster = int(gt["user_cluster_ids"][uid])
    item_clusters = gt["item_cluster_ids"][env._current_indices]
    expected = np.array(
        [
            float(ctx.features[i] @ gt["cross_theta"][user_cluster, int(item_clusters[i])])
            for i in range(ctx.features.shape[0])
        ]
    )
    cross_theta = gt["cross_theta"].reshape(-1, gt["cross_theta"].shape[-1])
    cross_labels = [
        f"u{uc}/i{ic}"
        for uc in range(gt["cross_theta"].shape[0])
        for ic in range(gt["cross_theta"].shape[1])
    ]
    cross_groups = [
        uc for uc in range(gt["cross_theta"].shape[0]) for _ in range(gt["cross_theta"].shape[1])
    ]
    return {
        "title": _t("Heterogeneous User-Item Bandit", "异质用户-物品 Bandit"),
        "tagline": _t(
            r"Reward depends on both the user's cluster and the item's cluster — a bi-clustering structure.",
            r"Reward 同时取决于用户所在的簇和物品所在的簇——一种双聚类结构。",
        ),
        "summary": _t(
            r"A multi-user bandit where both users and items have latent cluster structure. "
            r"The preference vector \(\theta\) is indexed by a (user-cluster, item-cluster) pair, "
            r"so the learner must discover structure on both sides simultaneously.",
            r"一个用户和物品都有潜在簇结构的多用户 bandit 问题。"
            r"偏好向量 \(\theta\) 由 (用户簇, 物品簇) 对索引，"
            r"因此学习器必须同时发现两端的结构。",
        ),
        "params": params,
        "metrics": _metric_cards(
            {
                "user_clusters": gt["cross_theta"].shape[0],
                "item_clusters": gt["cross_theta"].shape[1],
                "theta_distribution": gt["theta_distribution"],
                "item_distribution": gt["item_distribution"],
            }
        ),
        "flow": [
            _t(
                r"Users belong to one of \(K_u\) clusters; items belong to one of \(K_i\) clusters.",
                r"用户属于 \(K_u\) 个簇之一；物品属于 \(K_i\) 个簇之一。",
            ),
            _t(
                r"There is a cross-preference tensor \(\Theta[k_u, k_i] \in \mathbb{R}^d\) for each cluster pair.",
                r"每个簇对有一个交叉偏好张量 \(\Theta[k_u, k_i] \in \mathbb{R}^d\)。",
            ),
            _t(
                r"For user in cluster \(k_u\) and item in cluster \(k_i\): reward is \(\Theta[k_u, k_i]^\top \mathbf{x} + \epsilon\).",
                r"对于簇 \(k_u\) 的用户和簇 \(k_i\) 的物品：reward 为 \(\Theta[k_u, k_i]^\top \mathbf{x} + \epsilon\)。",
            ),
            _t(
                r"The learner must jointly estimate user clusters, item clusters, and the cross-preference structure.",
                r"学习器必须同时估计用户簇、物品簇和交叉偏好结构。",
            ),
        ],
        "notes": [
            _t(
                r"This setting generalizes the clustering bandit by adding item-side heterogeneity — "
                r"the same item can be valued differently by different user groups.",
                r"该设定通过添加物品端异质性来推广聚类 bandit——"
                r"同一物品可以被不同用户群体赋予不同价值。",
            ),
            _t(
                r"The total number of parameters scales as \(K_u \times K_i \times d\), "
                r"so the complexity depends on both clustering granularities.",
                r"参数总量按 \(K_u \times K_i \times d\) 增长，"
                r"因此复杂度取决于两端的聚类粒度。",
            ),
        ],
        "scatters": [
            _scatter_payload(
                cross_theta,
                cross_labels,
                cross_groups,
                {i: f"user cluster {i}" for i in range(gt["cross_theta"].shape[0])},
                _t("Cross-Theta Tensor (flattened)", "交叉 Theta 张量（展开后）"),
            ),
            _scatter_payload(
                gt["arm_pool"],
                [f"item {i}" for i in range(gt["arm_pool"].shape[0])],
                gt["item_cluster_ids"].tolist(),
                {i: f"item cluster {i}" for i in range(gt["cross_theta"].shape[1])},
                _t("Global Item Pool", "全局 Item 池"),
            ),
        ],
        "bars": [
            _bar_payload(
                expected.tolist(),
                [f"arm {i}" for i in range(len(expected))],
                _t(
                    f"Expected Reward for user cluster {user_cluster}",
                    f"用户簇 {user_cluster} 的期望奖励",
                ),
            )
        ],
        "debugger": _arrival_debugger_payload(
            n_users=env.n_users,
            seed=int(params["seed"]),
            arrival=str(params.get("arrival", "uniform")),
            arrival_params=dict(params.get("arrival_params") or {}),
            current_user=uid,
        ),
        "heatmaps": [
            _heatmap_payload(
                _cosine_matrix(cross_theta),
                cross_labels,
                cross_labels,
                _t("Cross-Theta Similarity", "交叉 Theta 相似度"),
            )
        ],
    }


def _real_data_story(params: Dict[str, Any]) -> Dict[str, Any]:
    bundle = _real_data_bundle(params, seed=int(params["seed"]))
    is_real = not bundle.meta.get("fallback", True)
    feature_mode = bundle.meta.get("feature_mode", "precomputed")
    data_source = bundle.meta.get("data_source", "synthetic")

    env = RealDataEnv(
        data=bundle,
        n_arms=int(params.get("n_arms", 10)),
        noise_std=float(params.get("noise_std", 0.0)),
        arrival=str(params.get("arrival", "uniform")),
        arrival_params=dict(params.get("arrival_params") or {}),
        seed=int(params["seed"]),
    )
    ctx = env.get_context()
    uid = int(ctx.user_id)
    item_indices = [int(index) for index in ctx.meta.get("item_indices", [])]
    evaluation_interactions = bundle.evaluation_interactions
    reward_lookup = {
        (int(row[0]), int(row[1])): float(row[2])
        for row in np.asarray(evaluation_interactions)
        if evaluation_interactions is not None and np.asarray(evaluation_interactions).size
    }
    user_feat = bundle.user_features[uid]
    expected = np.array(
        [
            reward_lookup.get((uid, item_idx), float(ctx.features[pos] @ user_feat))
            for pos, item_idx in enumerate(item_indices)
        ]
    )

    # KMeans clustering on user features to discover structure
    n_clusters = min(5, bundle.n_users // 2)
    user_cluster_ids = np.zeros(bundle.n_users, dtype=int)
    if bundle.n_users >= 4 and n_clusters >= 2:
        rng = np.random.RandomState(int(params["seed"]) + 99)
        centres = bundle.user_features[rng.choice(bundle.n_users, n_clusters, replace=False)].copy()
        for _ in range(20):
            dists = np.linalg.norm(bundle.user_features[:, None, :] - centres[None, :, :], axis=2)
            user_cluster_ids = np.argmin(dists, axis=1)
            # Vectorised centroid update: accumulate sums and counts without a Python loop
            new_centres = np.zeros_like(centres)
            counts = np.bincount(user_cluster_ids, minlength=n_clusters).astype(float)
            np.add.at(new_centres, user_cluster_ids, bundle.user_features)
            nonzero = counts > 0
            new_centres[nonzero] /= counts[nonzero, None]
            centres[nonzero] = new_centres[nonzero]  # keep old centre for empty clusters

    # Dataset label
    ds_label = {
        "movielens_npy": "MovieLens",
        "yelp_npy": "Yelp",
        "lastfm": "Last.fm",
        "amazon_reviews_2023": "Amazon Reviews 2023",
        "kuairec": "KuaiRec",
    }.get(data_source, data_source)
    mode_label = {
        "precomputed": "precomputed SVD",
        "decompose": params.get("decomposition_method", "svd"),
        "train_only_sparse_randomized_svd": "train-only sparse randomized SVD",
    }.get(feature_mode, feature_mode)

    sampled_item_features = _sample_rows(
        bundle.item_features, max_points=24, seed=int(params["seed"]) + 11
    )

    # Build metric cards
    metric_dict = {
        "dataset": ds_label,
        "users": bundle.n_users,
        "items": bundle.n_items,
        "dim": bundle.user_dim,
        "interactions": int(bundle.interactions.shape[0]) if bundle.interactions is not None else 0,
        "feature mode": mode_label,
    }
    if is_real:
        data_dir = bundle.meta.get("data_dir", "")
        if data_dir:
            metric_dict["data dir"] = data_dir

    # Build scatter with cluster coloring for users
    user_sampled, user_labels, user_groups = _sample_geometry(
        bundle.user_features,
        [f"user {i}" for i in range(bundle.n_users)],
        user_cluster_ids.tolist(),
        max_points=200,
        seed=int(params["seed"]) + 12,
    )
    user_scatter = _scatter_payload(
        user_sampled,
        user_labels,
        user_groups,
        {i: f"cluster {i}" for i in range(n_clusters)},
        _t(f"User Theta ({ds_label})", f"用户 Theta ({ds_label})"),
        seed=int(params["seed"]) + 12,
    )

    return {
        "title": _t(f"Real Data: {ds_label}", f"真实数据: {ds_label}"),
        "tagline": _t(
            f"Using {ds_label} with {mode_label} features. The report should record "
            "the split, reward transform, and feature extractor together.",
            f"使用 {ds_label}，特征模式为 {mode_label}。实验报告应同时记录"
            "数据切分、奖励变换和特征提取器。",
        ),
        "summary": _t(
            "The raw data is a sparse user-item interaction table. Collaborative-filtering methods "
            "extract user preferences (theta) and item contexts; the selected representation defines "
            "the contextual task on which algorithms are compared.",
            "原始数据是稀疏的用户—物品交互表。协同过滤方法从中提取用户偏好（theta）"
            "和物品 context；所选表示会定义算法实际比较的 contextual 任务。",
        ),
        "params": params,
        "metrics": _metric_cards(metric_dict),
        "flow": [
            _t(
                f"Load {ds_label} interaction matrix: {bundle.n_users} users x {bundle.n_items} items.",
                f"加载 {ds_label} 交互矩阵：{bundle.n_users} 用户 x {bundle.n_items} 物品。",
            ),
            _t(
                f"Apply collaborative filtering ({mode_label}) to extract latent features: "
                f"user theta ({bundle.user_dim}d) and item context ({bundle.item_dim}d).",
                f"应用协同过滤方法（{mode_label}）提取潜在特征："
                f"用户 theta ({bundle.user_dim}d) 和物品 context ({bundle.item_dim}d)。",
            ),
            _t(
                r"Online bandit reward: \(r = \theta_u^\top \mathbf{x}_a + \epsilon\). "
                "The feature extractor defines the modeled reward signal.",
                r"在线 bandit reward: \(r = \theta_u^\top \mathbf{x}_a + \epsilon\)。"
                "特征提取器定义了这里使用的模型化 reward 信号。",
            ),
            _t(
                "Compare feature extractors to see how they change theta/context geometry; "
                "do not attribute representation changes to the bandit algorithm.",
                "对比不同特征提取器如何改变 theta 和 context 的几何结构，"
                "不要把表示变化误归因于 bandit 算法。",
            ),
        ],
        "notes": [
            _t(
                "SVD/PCA/NMF are all collaborative filtering methods applied to the interaction matrix. "
                "The resulting theta and context ARE the user and item embeddings.",
                "SVD/PCA/NMF 都是应用在交互矩阵上的协同过滤方法。"
                "得到的 theta 和 context 就是用户和物品的嵌入向量。",
            ),
            _t(
                "Use only training interactions for feature fitting and report the held-out protocol; "
                "otherwise an apparent algorithm gain may be preprocessing leakage.",
                "特征拟合只能使用训练交互，并应报告留出协议；否则看似算法增益的结果"
                "可能来自预处理泄漏。",
            ),
            _t(
                "Precomputed mode uses features from the original paper's SVD pipeline. "
                "Decompose mode re-derives from the raw matrix -- compare to see the quality difference.",
                "预计算模式使用原始论文 SVD 流程的特征。"
                "重分解模式从原始矩阵重新提取——对比可以看到质量差异。",
            ),
        ],
        "scatters": [
            user_scatter,
            _feature_projection(
                "item features",
                bundle.item_features,
                _t(f"Item Features ({ds_label})", f"Item 特征 ({ds_label})"),
                seed=int(params["seed"]) + 13,
            ),
        ],
        "bars": [
            _bar_payload(
                expected.tolist(),
                [f"arm {i}" for i in range(len(expected))],
                _t(f"Expected Reward for user {uid}", f"用户 {uid} 的期望 reward"),
            )
        ],
        "debugger": _arrival_debugger_payload(
            n_users=min(bundle.n_users, 100),
            seed=int(params["seed"]),
            arrival=str(params.get("arrival", "uniform")),
            arrival_params=dict(params.get("arrival_params") or {}),
            current_user=uid,
        ),
        "heatmaps": [
            _heatmap_payload(
                _cosine_matrix(sampled_item_features),
                [f"i{i}" for i in range(sampled_item_features.shape[0])],
                [f"i{i}" for i in range(sampled_item_features.shape[0])],
                _t("Item Cosine Similarity", "Item 余弦相似度"),
            )
        ],
    }


def resolve_dashboard_config(
    config: Dict[str, Any] | None = None, seed: int | None = None
) -> Dict[str, Any]:
    resolved = copy.deepcopy(DEFAULT_DASHBOARD_CONFIG)
    if config:
        resolved = _deep_merge(resolved, config)
    if seed is not None:
        resolved["seed"] = int(seed)
    return resolved


def _pipeline_story(config: Dict[str, Any], seed: int) -> Dict[str, Any]:
    pipe = DataPipeline(
        config["source"],
        n_users=config["n_users"],
        n_items=config["n_items"],
        dim=config["dim"],
        n_clusters=config["n_clusters"],
        theta_distribution=config["theta_distribution"],
        theta_distribution_params=config["theta_distribution_params"],
        item_distribution=config["item_distribution"],
        item_distribution_params=config["item_distribution_params"],
        seed=seed + 3,
    )
    for step in config["transforms"]:
        kwargs = dict(step["kwargs"])
        if "seed" in kwargs:
            kwargs["seed"] = seed + 3
        pipe.add_transform(step["name"], **kwargs)

    bundle = LOADER_TABLE[config["source"]](
        n_users=config["n_users"],
        n_items=config["n_items"],
        dim=config["dim"],
        n_clusters=config["n_clusters"],
        theta_distribution=config["theta_distribution"],
        theta_distribution_params=config["theta_distribution_params"],
        item_distribution=config["item_distribution"],
        item_distribution_params=config["item_distribution_params"],
        seed=seed + 3,
    )
    bundles = [bundle]
    for step in config["transforms"]:
        kwargs = dict(step["kwargs"])
        if "seed" in kwargs:
            kwargs["seed"] = seed + 3
        bundle = TRANSFORM_TABLE[step["name"]](bundle, **kwargs)
        bundles.append(bundle)

    _, history = pipe.run_with_history()
    return {
        "title": _t("Data Pipeline", "数据流水线"),
        "summary": _t(
            "From raw interactions to bandit-ready features. Each transform is a collaborative filtering "
            "or preprocessing step that shapes the theta and context vectors the bandit will use.",
            "从原始交互数据到 bandit 可用的特征。每个变换都是一个协同过滤或预处理步骤，"
            "决定了 bandit 将使用的 theta 和 context 向量的质量。",
        ),
        "explanation": [
            _t(
                "The pipeline starts with a raw DataBundle (user features, item features, interaction logs) "
                "and applies transforms sequentially to produce the final feature representation.",
                "流水线从原始 DataBundle（用户特征、物品特征、交互日志）开始，"
                "依次应用变换，产生最终的特征表示。",
            ),
            _t(
                "SVD, PCA, NMF are collaborative filtering methods: they decompose the interaction matrix "
                "into latent user and item embeddings that the bandit treats as theta and context.",
                "SVD、PCA、NMF 是协同过滤方法：它们将交互矩阵分解为"
                "潜在的用户和物品嵌入，bandit 将它们作为 theta 和 context 使用。",
            ),
            _t(
                "Normalize and binarize are preprocessing steps that adjust the feature scale and reward signal.",
                "归一化和二值化是预处理步骤，用于调整特征尺度和 reward 信号。",
            ),
            _t(
                "The before/after item cloud shows how each step changes the geometry of the feature space "
                "that the bandit operates in.",
                "前后对比的 item 云图展示了每步变换如何改变 bandit 运行所在的特征空间几何结构。",
            ),
        ],
        "steps": history,
        "scatters": [
            _bundle_projection(
                "raw items", bundles[0], _t("Initial Item Feature Cloud", "初始 Item 特征云图")
            ),
            _bundle_projection(
                "processed items",
                bundles[-1],
                _t("Final Item Feature Cloud", "处理后 Item 特征云图"),
            ),
        ],
        "final_summary": summarize_bundle(bundles[-1]),
    }


def build_demo_payload(
    seed: int | None = None, config: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    """Build a JSON-friendly payload consumed by the interactive dashboard.

    Results for each story (mab, contextual, real_data, pipeline) are cached
    by their parameter hash.  Changing only one environment's settings causes
    only that story to be recomputed; the others are served from cache
    immediately.
    """
    resolved = resolve_dashboard_config(config=config, seed=seed)
    global_seed = int(resolved["seed"])
    mab_params = {**resolved["environments"]["mab"], "seed": global_seed}
    contextual_params = {**resolved["environments"]["contextual"], "seed": global_seed + 1}
    real_data_params = {**resolved["environments"]["real_data"], "seed": global_seed + 2}
    pipeline_params = {**resolved["pipeline"], "_seed": global_seed}

    def _get_mab():
        cached = _cache_get("mab", mab_params)
        if cached is None:
            cached = _mab_story(mab_params)
            _cache_put("mab", mab_params, cached)
        return cached

    def _get_contextual():
        cached = _cache_get("ctx", contextual_params)
        if cached is None:
            cached = _contextual_story(contextual_params)
            _cache_put("ctx", contextual_params, cached)
        return cached

    def _get_real_data():
        cached = _cache_get("rd", real_data_params)
        if cached is None:
            cached = _real_data_story(real_data_params)
            _cache_put("rd", real_data_params, cached)
        return cached

    def _get_pipeline():
        cached = _cache_get("pl", pipeline_params)
        if cached is None:
            cached = _pipeline_story(resolved["pipeline"], seed=global_seed)
            _cache_put("pl", pipeline_params, cached)
        return cached

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "distribution_catalog": DISTRIBUTION_CATALOG,
        "presets": {k: v for k, v in CONTEXTUAL_PRESETS.items()},
        "overview": {
            "title": _t("Bandit Lab Visual Storyboard", "Bandit 实验可视化面板"),
            "subtitle": _t(
                "Interactive HTML overview of environments, hidden theta structure, item priors, and data processing.",
                "一个可交互的 HTML 面板，用来展示环境结构、隐藏 theta、item 先验以及数据处理过程。",
            ),
        },
        "controls": {
            "schema": CONTROL_SCHEMA,
            "config": resolved,
            "selected_env": resolved["selected_env"],
        },
        "environments": {
            "mab": _get_mab(),
            "contextual": _get_contextual(),
            "real_data": _get_real_data(),
        },
        "pipeline": _get_pipeline(),
    }


def build_story_payload(env_name: str, config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Return only the story for *env_name* (mab | contextual | real_data | pipeline).

    Used by the /api/story endpoint so the browser only receives and re-renders
    the single story that changed, instead of the full payload.
    Results are served from the same module-level cache as build_demo_payload.
    """
    resolved = resolve_dashboard_config(config=config)
    global_seed = int(resolved["seed"])

    if env_name == "mab":
        params = {**resolved["environments"]["mab"], "seed": global_seed}
        cached = _cache_get("mab", params)
        if cached is None:
            cached = _mab_story(params)
            _cache_put("mab", params, cached)
        return {"env": env_name, "story": cached}

    if env_name == "contextual":
        params = {**resolved["environments"]["contextual"], "seed": global_seed + 1}
        cached = _cache_get("ctx", params)
        if cached is None:
            cached = _contextual_story(params)
            _cache_put("ctx", params, cached)
        return {"env": env_name, "story": cached}

    if env_name == "real_data":
        params = {**resolved["environments"]["real_data"], "seed": global_seed + 2}
        cached = _cache_get("rd", params)
        if cached is None:
            cached = _real_data_story(params)
            _cache_put("rd", params, cached)
        return {"env": env_name, "story": cached}

    if env_name == "pipeline":
        params = {**resolved["pipeline"], "_seed": global_seed}
        cached = _cache_get("pl", params)
        if cached is None:
            cached = _pipeline_story(resolved["pipeline"], seed=global_seed)
            _cache_put("pl", params, cached)
        return {"env": env_name, "story": cached}

    raise ValueError(
        f"Unknown env_name '{env_name}'. Must be one of: mab, contextual, real_data, pipeline"
    )


def write_demo_data_js(
    output_path: str | Path, seed: int = 7, config: Dict[str, Any] | None = None
) -> Path:
    """Write the demo payload as a browser-readable JS assignment."""
    payload = build_demo_payload(seed=seed, config=config)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "window.BANDIT_LAB_DATA = " + json.dumps(payload, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    return output
