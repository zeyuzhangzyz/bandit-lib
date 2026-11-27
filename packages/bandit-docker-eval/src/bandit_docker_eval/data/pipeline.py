"""
Data processing pipeline: load → transform → ready for bandit env.

Usage::

    from bandit_lib.data import DataPipeline

    pipe = DataPipeline("movielens_npy", data_dir="LOCB/")
    pipe.add_transform("normalize")
    pipe.add_transform("binarize", threshold=4.0)
    pipe.add_transform("subsample_users", n_users=50)
    bundle = pipe.run()
"""

from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from . import transforms as T
from .loaders import LOADER_TABLE, DataBundle

# Name → (function, requires_kwargs)
TRANSFORM_TABLE: Dict[str, Callable] = {
    "svd_reduce": T.svd_reduce,
    "pca_reduce": T.pca_reduce,
    "nmf_reduce": T.nmf_reduce,
    "random_projection": T.random_projection,
    "normalize": T.normalize_features,
    "binarize": T.binarize_rewards,
    "subsample_users": T.subsample_users,
    "decompose_interactions": T.decompose_interactions,
    # New: train-aware decomposition (no information leakage)
    "decompose_train_test": T.decompose_train_test,
    # New: content-hybrid (SVD + original features)
    "content_hybrid": T.content_hybrid,
}


class DataPipeline:
    """Declarative data processing pipeline.

    Parameters
    ----------
    source : str
        Key in ``LOADER_TABLE`` (e.g. ``"movielens_npy"``, ``"synthetic"``).
    **loader_kwargs
        Arguments forwarded to the loader function.
    """

    def __init__(self, source: str, **loader_kwargs: Any):
        if source not in LOADER_TABLE:
            raise KeyError(
                f"Unknown data source '{source}'. Available: {list(LOADER_TABLE.keys())}"
            )
        self._source = source
        self._loader_kwargs = loader_kwargs
        self._steps: List[Tuple[str, Dict[str, Any]]] = []

    def add_transform(self, name: str, **kwargs: Any) -> "DataPipeline":
        """Append a transform step. Returns self for chaining."""
        if name not in TRANSFORM_TABLE:
            raise KeyError(f"Unknown transform '{name}'. Available: {list(TRANSFORM_TABLE.keys())}")
        self._steps.append((name, kwargs))
        return self

    def run(self) -> DataBundle:
        """Execute the pipeline: load data then apply all transforms."""
        bundle = LOADER_TABLE[self._source](**self._loader_kwargs)
        self._reject_unsafe_logged_transforms(bundle)
        for name, kwargs in self._steps:
            bundle = TRANSFORM_TABLE[name](bundle, **kwargs)
        return bundle

    def run_with_history(self) -> Tuple[DataBundle, List[Dict[str, Any]]]:
        """Execute the pipeline and capture bundle statistics after each stage."""
        history: List[Dict[str, Any]] = []
        bundle = LOADER_TABLE[self._source](**self._loader_kwargs)
        self._reject_unsafe_logged_transforms(bundle)
        history.append(
            {
                "stage": "load",
                "name": self._source,
                "kwargs": dict(self._loader_kwargs),
                "summary": summarize_bundle(bundle),
            }
        )
        for name, kwargs in self._steps:
            bundle = TRANSFORM_TABLE[name](bundle, **kwargs)
            history.append(
                {
                    "stage": "transform",
                    "name": name,
                    "kwargs": dict(kwargs),
                    "summary": summarize_bundle(bundle),
                }
            )
        return bundle, history

    def _reject_unsafe_logged_transforms(self, bundle: DataBundle) -> None:
        if self._steps and getattr(bundle, "logged_feedback", None) is not None:
            raise ValueError(
                "DataPipeline transforms do not implicitly rewrite logged candidate "
                "contexts/rewards. Apply transforms before constructing logged_feedback "
                "or provide a dataset-specific replay stream adapter."
            )

    def describe(self) -> str:
        """Return a human-readable description of the pipeline."""
        lines = [f"DataPipeline(source={self._source})"]
        for i, (name, kwargs) in enumerate(self._steps):
            kw_str = ", ".join(f"{k}={v}" for k, v in kwargs.items())
            lines.append(f"  [{i + 1}] {name}({kw_str})")
        return "\n".join(lines)


def summarize_bundle(bundle: DataBundle) -> Dict[str, Any]:
    """Compute compact, JSON-friendly dataset statistics for UI/reporting."""
    user_norms = np.linalg.norm(bundle.user_features, axis=1)
    item_norms = np.linalg.norm(bundle.item_features, axis=1)
    interactions = bundle.interactions
    reward_values = interactions[:, 2].astype(float) if interactions.size else np.array([0.0])

    return {
        "name": bundle.name,
        "n_users": int(bundle.n_users),
        "n_items": int(bundle.n_items),
        "user_dim": int(bundle.user_dim),
        "item_dim": int(bundle.item_dim),
        "n_interactions": int(interactions.shape[0]),
        "reward_mean": float(np.mean(reward_values)),
        "reward_std": float(np.std(reward_values)),
        "reward_min": float(np.min(reward_values)),
        "reward_max": float(np.max(reward_values)),
        "user_norm_mean": float(np.mean(user_norms)),
        "item_norm_mean": float(np.mean(item_norms)),
        "meta_keys": sorted(bundle.meta.keys()),
    }
