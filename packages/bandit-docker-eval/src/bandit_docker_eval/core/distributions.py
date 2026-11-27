"""
Sampling helpers shared by environments and synthetic data loaders.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _sample_gmm_base(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    params: Dict[str, Any],
) -> np.ndarray:
    n_components = max(1, int(params.get("n_components", min(4, max(2, n)))))
    mean_scale = float(params.get("mean_scale", 2.5))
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
    return means[assignments]


def _sample_gmm(
    n: int,
    dim: int,
    rng: np.random.RandomState,
    params: Dict[str, Any],
) -> np.ndarray:
    component_std = float(params.get("component_std", 0.35))
    return _sample_gmm_base(n, dim, rng, params) + rng.randn(n, dim) * component_std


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
        "summary": (
            "Sample N(0, I) coordinates in d-1 dims, append a final "
            "1/sqrt(2) bias coordinate."
        ),
        "default_params": {},
    },
    "uniform": {
        "title": "Uniform Cube",
        "summary": (
            "Sample U(-1, 1) coordinates in d-1 dims, append a final "
            "1/sqrt(2) bias coordinate."
        ),
        "default_params": {},
    },
    "gmm": {
        "title": "Gaussian Mixture",
        "summary": (
            "Sample a latent component, then add Gaussian noise (component_std), "
            "and finally normalize."
        ),
        "default_params": {
            "n_components": 3,
            "component_std": 0.35,
            "mean_scale": 2.5,
            "component_std_gap_ratio": 1.0,
        },
    },
}


_AUGMENTED_DISTRIBUTIONS = frozenset(
    {"augmented_unit_sphere", "augmented_unit_ball"}
)


def normalize_rows(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Return row-wise normalized vectors with the requested norm."""
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms * scale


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


def _sample_signed_unit_bias(dim: int, coords: np.ndarray) -> np.ndarray:
    """Build vectors with explicit final-dimension bias (1/sqrt(2)).

    The first dim-1 entries are L2-normalized random coordinates scaled to
    have norm 1/sqrt(2). The final coordinate is fixed at 1/sqrt(2).
    """
    if dim <= 0:
        raise ValueError("dim must be positive")

    out = np.zeros((coords.shape[0], dim))
    bias = np.sqrt(0.5)

    if dim == 1:
        out[:, 0] = bias
        return out

    norms = np.linalg.norm(coords, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out[:, : dim - 1] = coords / norms / np.sqrt(2.0)
    out[:, dim - 1] = bias
    return out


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
        return _sample_signed_unit_bias(
            dim,
            rng.randn(n, max(0, dim - 1)),
        )
    if distribution == "uniform":
        return _sample_signed_unit_bias(
            dim,
            rng.uniform(-1.0, 1.0, size=(n, max(0, dim - 1))),
        )
    if distribution == "gmm":
        return _sample_gmm(n, dim, rng, params)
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
