"""
Sampling helpers shared by environments and synthetic data loaders.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

DISTRIBUTION_CATALOG: Dict[str, Dict[str, Any]] = {
    "augmented_unit_sphere": {
        "title": "Bias-Augmented Unit Sphere",
        "summary": (
            "Sample v uniformly on the unit sphere in d-1 dimensions and return "
            "(v, 1) / sqrt(2)."
        ),
        "default_params": {},
    },
    "augmented_unit_ball": {
        "title": "Bias-Augmented Unit Ball",
        "summary": (
            "Sample v uniformly by volume from the unit ball in d-1 dimensions "
            "and return (v, 1) / sqrt(2)."
        ),
        "default_params": {},
    },
    "normal": {
        "title": "Gaussian Sphere",
        "summary": "Sample from N(0, I) and project to the unit sphere.",
        "default_params": {},
    },
    "uniform": {
        "title": "Uniform Cube",
        "summary": "Sample from U(-1, 1) and project to the unit sphere.",
        "default_params": {},
    },
    "gmm": {
        "title": "Gaussian Mixture",
        "summary": "Sample from a mixture of latent Gaussian components before normalization.",
        "default_params": {
            "n_components": 3,
            "component_std": 0.35,
            "mean_scale": 2.5,
        },
    },
    "sparse": {
        "title": "Sparse Axes",
        "summary": "Activate only a subset of dimensions, then normalize.",
        "default_params": {
            "active_dims": 2,
            "jitter": 0.001,
        },
    },
    "hypercube": {
        "title": "Signed Hypercube",
        "summary": "Sample random +/- 1 corners and project to equal norm.",
        "default_params": {},
    },
    "correlated": {
        "title": "Correlated Cloud",
        "summary": "Perturb a shared latent direction to create aligned vectors.",
        "default_params": {
            "correlation": 0.85,
            "noise_scale": 0.2,
        },
    },
}


_AUGMENTED_DISTRIBUTIONS = frozenset(
    {"augmented_unit_sphere", "augmented_unit_ball"}
)


def normalize_rows(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Return row-wise normalized vectors with the requested norm."""
    values = np.asarray(values)
    if values.ndim == 2 and values.dtype == np.float64:
        # What np.linalg.norm(axis=1) computes for real input, without its
        # Python wrapper; the result is bit-identical.
        norms = np.sqrt(np.add.reduce(values * values, axis=1, keepdims=True))
    else:
        norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not norms.all():
        norms[norms == 0] = 1.0
    out = values / norms
    return out if scale == 1.0 else out * scale


def _sample_augmented_unit_vectors(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    distribution: str,
) -> np.ndarray:
    """Sample ``(v, 1) / sqrt(2)`` with ``v`` on/in the unit ball."""
    if dim < 2:
        raise ValueError("augmented distributions require dim >= 2")

    base_dim = dim - 1
    raw = rng.randn(n, base_dim)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    while np.any(norms == 0.0):
        invalid = np.flatnonzero(norms[:, 0] == 0.0)
        raw[invalid] = rng.randn(len(invalid), base_dim)
        norms[invalid] = np.linalg.norm(raw[invalid], axis=1, keepdims=True)
    base = raw / norms
    if distribution == "augmented_unit_ball":
        radii = rng.rand(n, 1) ** (1.0 / base_dim)
        base *= radii

    return np.column_stack((base, np.ones(n))) / np.sqrt(2.0)


def _sample_gmm(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    params: Dict[str, Any],
) -> np.ndarray:
    n_components = max(1, int(params.get("n_components", min(4, max(2, n)))))
    mean_scale = float(params.get("mean_scale", 2.5))
    component_std = float(params.get("component_std", 0.35))
    weights = params.get("weights")

    means = normalize_rows(rng.randn(n_components, dim), scale=mean_scale)
    if weights is None:
        probs = np.full(n_components, 1.0 / n_components)
    else:
        probs = np.asarray(weights, dtype=float)
        if probs.shape[0] != n_components:
            raise ValueError("weights length must match n_components")
        total = float(np.sum(probs))
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        probs = probs / total

    assignments = rng.choice(n_components, size=n, p=probs)
    return means[assignments] + rng.randn(n, dim) * component_std


def _sample_sparse(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    params: Dict[str, Any],
) -> np.ndarray:
    active_dims = max(1, min(dim, int(params.get("active_dims", max(1, dim // 4)))))
    jitter = float(params.get("jitter", 1e-3))
    raw = np.zeros((n, dim))
    # Vectorised: random permutation via argsort of uniform noise, pick first active_dims cols
    col_perm = rng.rand(n, dim).argsort(axis=1)[:, :active_dims]
    raw[np.arange(n)[:, None], col_perm] = rng.randn(n, active_dims)
    if jitter > 0:
        raw += rng.randn(n, dim) * jitter
    return raw


def _sample_correlated(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    params: Dict[str, Any],
) -> np.ndarray:
    correlation = float(params.get("correlation", 0.85))
    noise_scale = float(params.get("noise_scale", 0.2))
    base = normalize_rows(rng.randn(1, dim))[0]
    noise = rng.randn(n, dim) * noise_scale
    return correlation * base + (1.0 - correlation) * noise


def sample_raw_vectors(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    distribution: str = "normal",
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Sample unnormalized vectors from a named distribution."""
    params = params or {}
    if distribution in _AUGMENTED_DISTRIBUTIONS:
        return _sample_augmented_unit_vectors(n, dim, rng, distribution)
    if distribution == "normal":
        return rng.randn(n, dim)
    if distribution == "uniform":
        return rng.uniform(-1.0, 1.0, size=(n, dim))
    if distribution == "gmm":
        return _sample_gmm(n, dim, rng, params)
    if distribution == "sparse":
        return _sample_sparse(n, dim, rng, params)
    if distribution == "hypercube":
        return rng.choice([-1.0, 1.0], size=(n, dim))
    if distribution == "correlated":
        return _sample_correlated(n, dim, rng, params)
    raise KeyError(
        f"Unknown distribution '{distribution}'. Available: {sorted(DISTRIBUTION_CATALOG)}"
    )


def sample_feature_matrix(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    distribution: str = "normal",
    params: Optional[Dict[str, Any]] = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Sample feature vectors, preserving radial augmented-ball geometry."""
    raw = sample_raw_vectors(n, dim, rng, distribution=distribution, params=params)
    if distribution in _AUGMENTED_DISTRIBUTIONS:
        return raw * scale
    return normalize_rows(raw, scale=scale)


def sample_feature_vector(
    dim: int,
    rng: np.random.RandomState,
    distribution: str = "normal",
    params: Optional[Dict[str, Any]] = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Sample one feature vector from the named geometry."""
    return sample_feature_matrix(
        1,
        dim,
        rng,
        distribution=distribution,
        params=params,
        scale=scale,
    )[0]
