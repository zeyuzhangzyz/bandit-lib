"""
Data loaders for real-world datasets.

Each loader returns a standardised ``DataBundle``:
  - user_features: (n_users, dim)
  - item_features: (n_items, dim)
  - interactions:  (N, 3)  → [user_id, item_id, rating]
"""

import csv
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.distributions import (
    _sample_gmm_base,
    normalize_rows,
    sample_feature_matrix,
)
from .recommendation import prepare_recommendation_data


@dataclass
class DataBundle:
    """Standardized container for loaded dataset."""

    user_features: np.ndarray  # (n_users, d_user)
    item_features: np.ndarray  # (n_items, d_item)
    interactions: np.ndarray  # (N, 3): [uid, iid, rating]
    name: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    # Optional true logged-bandit stream.  Rating triplets alone do not carry
    # candidate sets or behavior propensities, so replay mode treats this as a
    # distinct, explicit input contract.
    logged_feedback: Optional[Any] = None

    @property
    def n_users(self) -> int:
        return self.user_features.shape[0]

    @property
    def n_items(self) -> int:
        return self.item_features.shape[0]

    @property
    def user_dim(self) -> int:
        return self.user_features.shape[1]

    @property
    def item_dim(self) -> int:
        return self.item_features.shape[1]

    def _validated_train_mask(self) -> Optional[np.ndarray]:
        raw_mask = self.meta.get("train_mask")
        if raw_mask is None:
            return None
        mask = np.asarray(raw_mask)
        if mask.shape != (self.interactions.shape[0],):
            raise ValueError(
                "data.meta['train_mask'] must align with interactions: "
                f"expected ({self.interactions.shape[0]},), got {mask.shape}"
            )
        if mask.dtype != np.bool_:
            if not np.all(np.isin(mask, (0, 1))):
                raise ValueError("data.meta['train_mask'] must contain only boolean values")
            mask = mask.astype(bool)
        return mask

    @property
    def training_interactions(self) -> np.ndarray:
        """Interactions available for feature fitting and traffic estimation.

        Legacy bundles without an explicit split expose all interactions here.
        """
        mask = self._validated_train_mask()
        return self.interactions if mask is None else self.interactions[mask]

    @property
    def evaluation_interactions(self) -> np.ndarray:
        """Interactions reserved as environment outcomes during evaluation.

        Legacy bundles without an explicit split retain their historical
        unsplit behavior and expose all interactions.
        """
        mask = self._validated_train_mask()
        return self.interactions if mask is None else self.interactions[~mask]

    @property
    def interaction_split(self) -> str:
        return "explicit_train_evaluation" if self.meta.get("train_mask") is not None else "legacy_unsplit"


def _validate_cluster_frequencies(
    cluster_frequencies: Optional[Sequence[float]],
    n_clusters: int,
) -> Optional[np.ndarray]:
    if cluster_frequencies is None:
        return None

    freqs = np.asarray(cluster_frequencies, dtype=float)
    if freqs.ndim != 1 or len(freqs) != n_clusters:
        raise ValueError(f"cluster_frequencies must have length {n_clusters}")
    if np.any(~np.isfinite(freqs)):
        raise ValueError("cluster_frequencies must be finite")
    if np.any(freqs < 0):
        raise ValueError("cluster_frequencies must be non-negative")
    total = float(freqs.sum())
    if total <= 0:
        raise ValueError("cluster_frequencies must sum to a positive value")
    return freqs / total


def _sample_cluster_thetas(
    cluster_ids: np.ndarray,
    cluster_centres: np.ndarray,
    cluster_component_bases: Optional[np.ndarray],
    rng: np.random.RandomState,
    distribution: str,
    params: Optional[Dict[str, Any]],
    scale: float = 1.0,
) -> np.ndarray:
    if distribution != "gmm":
        return cluster_centres[cluster_ids].copy()
    if cluster_component_bases is None:
        raise ValueError("GMM sampling requires cluster_component_bases")
    component_std = float((params or {}).get("component_std", 0.35))
    if component_std < 0.0:
        raise ValueError("component_std must be non-negative")
    return normalize_rows(
        cluster_component_bases[cluster_ids]
        + rng.randn(cluster_ids.shape[0], cluster_centres.shape[1]) * component_std,
        scale=scale,
    )


def _sample_cluster_centers(
    n_clusters: int,
    dim: int,
    rng: np.random.RandomState,
    *,
    distribution: str = "normal",
    params: Optional[Dict[str, Any]] = None,
    scale: float = 1.0,
    gap: float = 0.0,
    max_tries: int = 10000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    params = params or {}
    if n_clusters <= 0:
        return np.empty((0, dim), dtype=float), None

    if gap <= 0.0:
        if distribution == "gmm":
            component_bases = _sample_gmm_base(n_clusters, dim, rng, params)
            return (
                normalize_rows(component_bases, scale=scale),
                component_bases,
            )
        return (
            sample_feature_matrix(
                n_clusters,
                dim,
                rng,
                distribution=distribution,
                params=params,
                scale=scale,
            ),
            None,
        )

    gap = float(gap)
    if gap < 0:
        raise ValueError("cluster_theta_gap must be non-negative")
    max_tries = int(max_tries)
    if max_tries <= 0:
        raise ValueError("cluster_theta_gap_max_tries must be positive")

    if distribution == "gmm":
        component_std = float(params.get("component_std", 0.35))
        component_std_gap_ratio = float(params.get("component_std_gap_ratio", 1.0))
        if component_std < 0.0:
            raise ValueError("component_std must be non-negative")
        if component_std_gap_ratio <= 0.0:
            raise ValueError("component_std_gap_ratio must be positive")
        if component_std > gap / component_std_gap_ratio:
            raise ValueError(
                "component_std is too large relative to cluster_theta_gap and component_std_gap_ratio"
            )

        centres = []
        component_bases = []
        attempts = 0
        for _ in range(n_clusters):
            while True:
                attempts += 1
                if attempts > max_tries:
                    raise ValueError("Failed to sample centers satisfying cluster_theta_gap")
                component_base = _sample_gmm_base(1, dim, rng, params)[0]
                candidate = normalize_rows(component_base.reshape(1, -1), scale=scale)[0]
                if not centres:
                    centres.append(candidate)
                    component_bases.append(component_base)
                    break

                distances = np.linalg.norm(np.stack(centres) - candidate, axis=1)
                if np.all(distances >= gap):
                    centres.append(candidate)
                    component_bases.append(component_base)
                    break
        return np.asarray(centres, dtype=float), np.asarray(component_bases, dtype=float)

    centers = []
    attempts = 0
    for _ in range(n_clusters):
        while True:
            attempts += 1
            if attempts > int(max_tries):
                raise ValueError("Failed to sample centers satisfying cluster_theta_gap")
            candidate = sample_feature_matrix(
                1,
                dim,
                rng,
                distribution=distribution,
                params=params,
                scale=scale,
            )[0]

            if not centers:
                centers.append(candidate)
                break

            distances = np.linalg.norm(np.stack(centers) - candidate, axis=1)
            if np.all(distances >= gap):
                centers.append(candidate)
                break

    return np.asarray(centers, dtype=float), None


def _sample_cluster_ids(
    n_users: int,
    n_clusters: int,
    rng: np.random.RandomState,
    cluster_frequencies: Optional[Sequence[float]] = None,
    *,
    sample: bool = False,
) -> np.ndarray:
    frequencies = _validate_cluster_frequencies(cluster_frequencies, n_clusters)
    if frequencies is None:
        frequencies = np.full(n_clusters, 1.0 / n_clusters, dtype=float)
    if n_users < 0:
        raise ValueError("n_users must be non-negative")
    if n_users == 0:
        return np.zeros(0, dtype=int)
    if not sample:
        target_counts = np.floor(frequencies * n_users).astype(int)
        remainder = frequencies * n_users - target_counts
        remaining = int(n_users - target_counts.sum())
        if remaining < 0:
            raise ValueError("cluster frequencies rounding produced too many users")
        if remaining > 0:
            extra = np.argsort(-remainder)[:remaining]
            target_counts[extra] += 1
        cluster_ids = np.empty(n_users, dtype=int)
        cursor = 0
        for cluster_id, count in enumerate(target_counts):
            end = cursor + int(count)
            cluster_ids[cursor:end] = cluster_id
            cursor = end
        return cluster_ids
    return rng.choice(np.arange(n_clusters), size=n_users, replace=True, p=frequencies)


def load_movielens_npy(data_dir: str) -> DataBundle:
    """Load MovieLens from LOCB-style .npy files.

    Expects:
      - movie_2000users_10000items_features.npy   (user features)
      - movie_10000items_2000users_features.npy   (item features)
      - movie_2000users_10000items_entry.npy      (interactions)
    """
    p = Path(data_dir)
    users = np.load(p / "movie_2000users_10000items_features.npy")
    items = np.load(p / "movie_10000items_2000users_features.npy")
    entries = np.load(p / "movie_2000users_10000items_entry.npy")
    return DataBundle(
        user_features=users,
        item_features=items,
        interactions=entries,
        name="movielens",
        meta={"source_dir": str(p)},
    )


def load_yelp_npy(data_dir: str) -> DataBundle:
    """Load Yelp from LOCB-style .npy files."""
    p = Path(data_dir)
    users = np.load(p / "yelp_2000users_10000items_features.npy")
    items = np.load(p / "yelp_10000items_2000users_features.npy")
    entries = np.load(p / "yelp_2000users_10000items_entry.npy")
    return DataBundle(
        user_features=users,
        item_features=items,
        interactions=entries,
        name="yelp",
        meta={"source_dir": str(p)},
    )


def _resolve_lastfm_path(data_dir: str) -> Path:
    root = Path(data_dir)
    candidates = [root] if root.is_file() else [
        root / "user_artists.dat",
        root / "lastfm" / "user_artists.dat",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Last.fm HetRec user_artists.dat not found; expected {expected}")


def load_lastfm_2k(
    data_dir: str,
    *,
    dim: int = 20,
    train_ratio: float = 0.8,
    split: str = "auto",
    k_core: int = 5,
    feedback_type: str = "continuous",
    seed: int = 42,
) -> DataBundle:
    """Load the Last.fm HetRec 2011 2K user-artist interaction table.

    ``continuous`` maps ``log1p(listening_count)`` to ``[0, 1]``; ``binary``
    treats every observed user-artist pair as positive implicit feedback.
    Latent factors are fitted only on the per-user training split.
    """
    path = _resolve_lastfm_path(data_dir)
    rows = np.atleast_2d(np.loadtxt(path, delimiter="\t", skiprows=1, dtype=float))
    if rows.shape[1] < 3:
        raise ValueError("Last.fm user_artists.dat must contain userID, artistID, and weight")
    raw_weights = rows[:, 2]
    if np.any(raw_weights < 0) or not np.all(np.isfinite(raw_weights)):
        raise ValueError("Last.fm listening weights must be finite and non-negative")

    normalized_type = str(feedback_type).lower()
    if normalized_type == "continuous":
        rewards = np.log1p(raw_weights)
        span = float(rewards.max() - rewards.min())
        rewards = (rewards - rewards.min()) / span if span > 0.0 else np.ones_like(rewards)
        reward_transform = "log1p_minmax_0_1"
    elif normalized_type == "binary":
        rewards = np.ones_like(raw_weights)
        reward_transform = "observed_pair_to_one"
    else:
        raise ValueError("feedback_type must be 'continuous' or 'binary'")

    prepared = prepare_recommendation_data(
        rows[:, 0].astype(np.int64),
        rows[:, 1].astype(np.int64),
        rewards,
        dim=dim,
        train_ratio=train_ratio,
        split=split,
        min_user_interactions=k_core,
        min_item_interactions=k_core,
        seed=seed,
    )
    meta = {
        "dataset": "lastfm",
        "source": "GroupLens HetRec 2011 Last.fm 2K",
        "source_file": str(path),
        "interaction_schema": ["user_id", "item_id", "reward"],
        "feedback_type": normalized_type,
        "reward_transform": reward_transform,
        "interaction_split": f"per_user_{prepared.split}",
        "train_ratio": float(train_ratio),
        "train_mask": prepared.train_mask,
        "feature_extractor": "train_only_sparse_randomized_svd",
        "feature_dim": prepared.item_features.shape[1],
        "k_core": int(k_core),
        "raw_user_ids": prepared.raw_user_ids,
        "raw_item_ids": prepared.raw_item_ids,
        "evaluation_semantics": "simulated_user_item_rewards_not_logged_bandit_replay",
    }
    return DataBundle(
        user_features=prepared.user_features,
        item_features=prepared.item_features,
        interactions=prepared.interactions,
        name="lastfm",
        meta=meta,
    )


def _validated_interaction_limit(max_interactions: Optional[int]) -> Optional[int]:
    if max_interactions is None:
        return None
    if isinstance(max_interactions, bool) or not isinstance(max_interactions, (int, np.integer)):
        raise ValueError("max_interactions must be a positive integer or None")
    limit = int(max_interactions)
    if limit <= 0:
        raise ValueError("max_interactions must be a positive integer or None")
    return limit


def _prepare_interaction_bundle(
    *,
    name: str,
    source: str,
    source_file: Path,
    user_ids,
    item_ids,
    rewards,
    timestamps,
    dim: int,
    train_ratio: float,
    split: str,
    k_core: int,
    feedback_type: str,
    reward_transform: str,
    seed: int,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> DataBundle:
    prepared = prepare_recommendation_data(
        user_ids,
        item_ids,
        rewards,
        timestamps=timestamps,
        dim=dim,
        train_ratio=train_ratio,
        split=split,
        min_user_interactions=k_core,
        min_item_interactions=k_core,
        seed=seed,
    )
    meta = {
        "dataset": name,
        "source": source,
        "source_file": str(source_file),
        "interaction_schema": ["user_id", "item_id", "reward"],
        "feedback_type": feedback_type,
        "reward_transform": reward_transform,
        "interaction_split": f"per_user_{prepared.split}",
        "train_ratio": float(train_ratio),
        "train_mask": prepared.train_mask,
        "feature_extractor": "train_only_sparse_randomized_svd",
        "feature_dim": prepared.item_features.shape[1],
        "k_core": int(k_core),
        "raw_user_ids": prepared.raw_user_ids,
        "raw_item_ids": prepared.raw_item_ids,
        "evaluation_semantics": "simulated_user_item_rewards_not_logged_bandit_replay",
        **(extra_meta or {}),
    }
    if prepared.timestamps is not None:
        meta["interaction_timestamps"] = prepared.timestamps
    return DataBundle(
        user_features=prepared.user_features,
        item_features=prepared.item_features,
        interactions=prepared.interactions,
        name=name,
        meta=meta,
    )


def _resolve_amazon_reviews_path(data_dir: str, category: str) -> Path:
    root = Path(data_dir)
    category = str(category).strip()
    if not category:
        raise ValueError("category must be a non-empty Amazon Reviews 2023 category")
    if root.is_file():
        return root
    filenames = (
        f"{category}.jsonl",
        f"{category}.jsonl.gz",
        f"raw_review_{category}.jsonl",
        f"raw_review_{category}.jsonl.gz",
    )
    bases = (root, root / "amazon_reviews_2023", root / "Amazon-Reviews-2023", root / "reviews")
    for base in bases:
        for filename in filenames:
            candidate = base / filename
            if candidate.is_file():
                return candidate
    matches = sorted(path for filename in filenames for path in root.glob(f"**/{filename}"))
    if matches:
        return matches[0]
    expected = " or ".join(str(root / filename) for filename in filenames[:2])
    raise FileNotFoundError(f"Amazon Reviews 2023 review file not found; expected {expected}")


def load_amazon_reviews_2023(
    data_dir: str,
    *,
    category: str = "All_Beauty",
    item_field: str = "parent_asin",
    dim: int = 20,
    train_ratio: float = 0.8,
    split: str = "auto",
    k_core: int = 5,
    feedback_type: str = "continuous",
    positive_rating_threshold: float = 4.0,
    max_interactions: Optional[int] = None,
    seed: int = 42,
) -> DataBundle:
    """Load one category from the official Amazon Reviews 2023 JSONL files.

    Continuous feedback maps the 1--5 rating scale linearly to ``[0, 1]``.
    Binary feedback marks ratings at or above ``positive_rating_threshold`` as
    positive. ``parent_asin`` is the default item id, matching the dataset's
    metadata join key. Plain JSONL and gzip-compressed JSONL are supported.
    """
    if item_field not in {"parent_asin", "asin"}:
        raise ValueError("item_field must be 'parent_asin' or 'asin'")
    threshold = float(positive_rating_threshold)
    if not np.isfinite(threshold) or not 1.0 <= threshold <= 5.0:
        raise ValueError("positive_rating_threshold must be finite and in [1, 5]")
    limit = _validated_interaction_limit(max_interactions)
    path = _resolve_amazon_reviews_path(data_dir, category)
    source_name = path.name[:-3] if path.name.endswith(".gz") else path.name
    resolved_category = source_name.removesuffix(".jsonl").removeprefix("raw_review_")
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    user_ids = []
    item_ids = []
    ratings = []
    timestamps = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                user_id = record["user_id"]
                item_id = record[item_field]
                if user_id in {None, ""} or item_id in {None, ""}:
                    raise ValueError("user and item ids must be non-empty")
                rating = float(record["rating"])
                timestamp_value = record.get("timestamp")
                if timestamp_value is None:
                    timestamp_value = record["sort_timestamp"]
                timestamp = float(timestamp_value)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid Amazon Reviews 2023 record at {path}:{line_number}"
                ) from exc
            user_ids.append(user_id)
            item_ids.append(item_id)
            ratings.append(rating)
            timestamps.append(timestamp)
            if limit is not None and len(ratings) >= limit:
                break
    rating_values = np.asarray(ratings, dtype=float)
    if rating_values.size == 0:
        raise ValueError("Amazon Reviews 2023 file contains no interactions")
    if not np.all(np.isfinite(rating_values)) or np.any((rating_values < 1.0) | (rating_values > 5.0)):
        raise ValueError("Amazon Reviews 2023 ratings must be finite values in [1, 5]")

    normalized_type = str(feedback_type).lower()
    if normalized_type == "continuous":
        rewards = (rating_values - 1.0) / 4.0
        reward_transform = "rating_1_5_to_0_1"
    elif normalized_type == "binary":
        rewards = (rating_values >= threshold).astype(float)
        reward_transform = f"rating_gte_{threshold:g}"
    else:
        raise ValueError("feedback_type must be 'continuous' or 'binary'")

    return _prepare_interaction_bundle(
        name="amazon_reviews_2023",
        source="McAuley Lab Amazon Reviews 2023",
        source_file=path,
        user_ids=np.asarray(user_ids),
        item_ids=np.asarray(item_ids),
        rewards=rewards,
        timestamps=np.asarray(timestamps, dtype=float),
        dim=dim,
        train_ratio=train_ratio,
        split=split,
        k_core=k_core,
        feedback_type=normalized_type,
        reward_transform=reward_transform,
        seed=seed,
        extra_meta={
            "category": resolved_category,
            "item_id_field": item_field,
            "positive_rating_threshold": threshold,
            "max_interactions": limit,
        },
    )


def _resolve_kuairec_path(data_dir: str, matrix: str) -> Path:
    root = Path(data_dir)
    matrix = str(matrix).lower()
    if matrix not in {"small", "big"}:
        raise ValueError("matrix must be 'small' or 'big'")
    if root.is_file():
        return root
    filename = f"{matrix}_matrix.csv"
    candidates = (
        root / filename,
        root / "data" / filename,
        root / "KuaiRec" / "data" / filename,
        root / "kuairec" / "data" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = sorted(root.glob(f"**/{filename}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"KuaiRec {filename} not found under {root}")


def load_kuairec(
    data_dir: str,
    *,
    matrix: str = "small",
    dim: int = 20,
    train_ratio: float = 0.8,
    split: str = "auto",
    k_core: int = 5,
    feedback_type: str = "continuous",
    watch_ratio_cap: float = 2.0,
    binary_watch_ratio_threshold: float = 2.0,
    max_interactions: Optional[int] = None,
    seed: int = 42,
) -> DataBundle:
    """Load the KuaiRec small or big interaction matrix.

    The native label is ``watch_ratio``. Continuous feedback clips
    ``watch_ratio / watch_ratio_cap`` to ``[0, 1]``; binary feedback follows the
    dataset's documented example and uses ``watch_ratio > threshold``.
    """
    normalized_matrix = str(matrix).lower()
    path = _resolve_kuairec_path(data_dir, normalized_matrix)
    file_matrix = path.stem.removesuffix("_matrix").lower()
    if file_matrix in {"small", "big"}:
        normalized_matrix = file_matrix
    limit = _validated_interaction_limit(max_interactions)
    cap = float(watch_ratio_cap)
    threshold = float(binary_watch_ratio_threshold)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("watch_ratio_cap must be finite and positive")
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("binary_watch_ratio_threshold must be finite and non-negative")
    required_fields = {"user_id", "video_id", "timestamp", "watch_ratio"}
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        fieldnames = next(csv.reader(stream), None)
        if fieldnames is None or not required_fields.issubset(fieldnames):
            missing = sorted(required_fields - set(fieldnames or ()))
            raise ValueError(f"KuaiRec CSV is missing required fields: {missing}")
    columns = tuple(fieldnames.index(name) for name in ("user_id", "video_id", "timestamp", "watch_ratio"))
    try:
        rows = np.loadtxt(
            path,
            delimiter=",",
            skiprows=1,
            usecols=columns,
            dtype=float,
            ndmin=2,
            max_rows=limit,
            encoding="utf-8-sig",
        )
    except ValueError as exc:
        raise ValueError(f"invalid KuaiRec record in {path}") from exc
    ratio_values = rows[:, 3]
    if ratio_values.size == 0:
        raise ValueError("KuaiRec CSV contains no interactions")
    raw_ids = rows[:, :2]
    if (
        not np.all(np.isfinite(raw_ids))
        or np.any(raw_ids < 0.0)
        or np.any(raw_ids != np.floor(raw_ids))
    ):
        raise ValueError("KuaiRec user_id and video_id values must be non-negative integers")
    if not np.all(np.isfinite(ratio_values)) or np.any(ratio_values < 0.0):
        raise ValueError("KuaiRec watch_ratio values must be finite and non-negative")

    normalized_type = str(feedback_type).lower()
    if normalized_type == "continuous":
        rewards = np.clip(ratio_values / cap, 0.0, 1.0)
        reward_transform = f"clip_watch_ratio_over_{cap:g}_0_1"
    elif normalized_type == "binary":
        rewards = (ratio_values > threshold).astype(float)
        reward_transform = f"watch_ratio_gt_{threshold:g}"
    else:
        raise ValueError("feedback_type must be 'continuous' or 'binary'")

    return _prepare_interaction_bundle(
        name="kuairec",
        source="KuaiRec CIKM 2022",
        source_file=path,
        user_ids=raw_ids[:, 0].astype(np.int64),
        item_ids=raw_ids[:, 1].astype(np.int64),
        rewards=rewards,
        timestamps=rows[:, 2],
        dim=dim,
        train_ratio=train_ratio,
        split=split,
        k_core=k_core,
        feedback_type=normalized_type,
        reward_transform=reward_transform,
        seed=seed,
        extra_meta={
            "matrix": normalized_matrix,
            "native_label": "watch_ratio",
            "watch_ratio_cap": cap,
            "binary_watch_ratio_threshold": threshold,
            "max_interactions": limit,
            "matrix_semantics": "nearly_fully_observed_user_item_feedback",
        },
    )


def load_movielens_csv(ratings_path: str, movies_path: Optional[str] = None) -> DataBundle:
    """Load MovieLens from standard CSV (ratings.csv + movies.csv).

    Generates simple genre-based item features via one-hot encoding.
    """
    import csv

    # Load ratings
    ratings = []
    timestamps = []
    with open(ratings_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header row
        for row in reader:
            uid, iid, rating = int(row[0]), int(row[1]), float(row[2])
            ratings.append([uid, iid, rating])
            if len(row) > 3 and row[3] != "":
                timestamps.append(float(row[3]))
    interactions = np.array(ratings)

    # Remap IDs to 0-based
    unique_users = np.unique(interactions[:, 0].astype(int))
    unique_items = np.unique(interactions[:, 1].astype(int))
    uid_map = {uid: i for i, uid in enumerate(unique_users)}
    iid_map = {iid: i for i, iid in enumerate(unique_items)}
    for r in range(len(interactions)):
        interactions[r, 0] = uid_map[int(interactions[r, 0])]
        interactions[r, 1] = iid_map[int(interactions[r, 1])]

    n_u, n_i = len(unique_users), len(unique_items)

    # Item features from genres
    genres_set: set = set()
    item_genres: Dict[int, list] = {}
    if movies_path:
        with open(movies_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # header
            for row in reader:
                mid = int(row[0])
                if mid in iid_map:
                    gs = row[2].split("|") if len(row) > 2 else []
                    item_genres[iid_map[mid]] = gs
                    genres_set.update(gs)

    genre_list = sorted(genres_set)
    dim = max(len(genre_list), 10)
    item_feats = np.zeros((n_i, dim))
    for iid, gs in item_genres.items():
        for g in gs:
            if g in genre_list:
                item_feats[iid, genre_list.index(g)] = 1.0
    # Normalise rows
    norms = np.linalg.norm(item_feats, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    item_feats /= norms

    # User features: average of rated item features
    user_feats = np.zeros((n_u, dim))
    user_count = np.zeros(n_u)
    for uid_r, iid_r, _ in interactions:
        u, i = int(uid_r), int(iid_r)
        user_feats[u] += item_feats[i]
        user_count[u] += 1
    user_count[user_count == 0] = 1.0
    user_feats /= user_count[:, None]

    return DataBundle(
        user_features=user_feats,
        item_features=item_feats,
        interactions=interactions,
        name="movielens_csv",
        meta={
            "n_genres": len(genre_list),
            **(
                {"interaction_timestamps": np.asarray(timestamps, dtype=float)}
                if len(timestamps) == len(interactions)
                else {}
            ),
        },
    )


def load_synthetic(
    n_users: int = 50,
    n_items: int = 200,
    dim: int = 20,
    n_clusters: int = 5,
    noise_std: float = 1.0,
    theta_distribution: str = "normal",
    theta_distribution_params: Optional[Dict[str, Any]] = None,
    item_distribution: str = "normal",
    item_distribution_params: Optional[Dict[str, Any]] = None,
    cluster_frequencies: Optional[Sequence[float]] = None,
    cluster_theta_gap: float = 0.0,
    cluster_theta_gap_max_tries: int = 10000,
    cluster_frequency_sampling: bool = False,
    seed: Optional[int] = None,
) -> DataBundle:
    """Generate a synthetic clustering dataset."""
    rng = np.random.RandomState(seed)

    item_feats = sample_feature_matrix(
        n_items,
        dim,
        rng,
        distribution=item_distribution,
        params=item_distribution_params,
    )

    frequencies = _validate_cluster_frequencies(cluster_frequencies, n_clusters)
    if frequencies is None:
        frequencies = np.full(n_clusters, 1.0 / n_clusters, dtype=float)

    centres, cluster_bases = _sample_cluster_centers(
        n_clusters,
        dim,
        rng,
        distribution=theta_distribution,
        params=theta_distribution_params,
        gap=cluster_theta_gap,
        max_tries=cluster_theta_gap_max_tries,
    )

    cluster_ids = _sample_cluster_ids(
        n_users,
        n_clusters,
        rng,
        cluster_frequencies=frequencies,
        sample=cluster_frequency_sampling,
    )
    user_feats = _sample_cluster_thetas(
        cluster_ids,
        centres,
        cluster_bases,
        rng,
        theta_distribution,
        theta_distribution_params,
    )

    # Generate interactions: reward = user^T item + noise
    interactions = []
    for _ in range(n_users * 20):
        u = rng.randint(n_users)
        i = rng.randint(n_items)
        r = float(user_feats[u] @ item_feats[i] + rng.randn() * noise_std)
        interactions.append([u, i, r])

    return DataBundle(
        user_features=user_feats,
        item_features=item_feats,
        interactions=np.array(interactions),
        name="synthetic",
        meta={
            "n_clusters": n_clusters,
            "env_type": "clustering",
            "env_params": {
                "n_clusters": n_clusters,
                "total_arms": n_items,
                "noise_std": noise_std,
                "theta_distribution": theta_distribution,
                "theta_distribution_params": dict(theta_distribution_params or {}),
                "cluster_frequencies": frequencies.tolist(),
                "cluster_frequency_sampling": cluster_frequency_sampling,
                "cluster_sizes": np.bincount(cluster_ids, minlength=n_clusters).tolist(),
                "cluster_theta_gap": cluster_theta_gap,
                "cluster_theta_gap_max_tries": cluster_theta_gap_max_tries,
                "item_distribution": item_distribution,
                "item_distribution_params": dict(item_distribution_params or {}),
            },
            "cluster_ids": cluster_ids,
            "centres": centres,
            "theta_distribution": theta_distribution,
            "theta_distribution_params": dict(theta_distribution_params or {}),
            "item_distribution": item_distribution,
            "item_distribution_params": dict(item_distribution_params or {}),
        },
    )


def load_preprocessed(data_dir: str, mode: str = "lookup") -> DataBundle:
    """Load a preprocessed benchmark subset.

    Parameters
    ----------
    data_dir : str
        Path to a ``data/processed/{dataset}_{n}x{n}/`` directory
        generated by ``scripts/prepare_benchmark_data.py``.
    mode : str
        ``"lookup"`` (范式 B): loads original features + interactions.
        ``"linear"`` (范式 A): loads SVD features (θ* as user features).

    Interactions may use legacy ``interactions.npy`` or compact columnar
    ``interaction_{users,items,rewards}.npy`` files. Dedicated ``svd_*`` features
    are optional; linear mode falls back to the common feature arrays.

    A directory can additionally expose a true logged-bandit stream using
    ``logged_candidate_items.npy`` (N,K), ``logged_actions.npy`` (N,), and
    ``logged_rewards.npy`` (N,).  ``logged_propensities.npy``,
    ``logged_user_ids.npy``, ``logged_timestamps.npy``,
    ``logged_behavior_probabilities.npy``, and ``logged_reward_estimates.npy``
    are optional.  Importance estimators require the propensity file.
    """
    import json

    p = Path(data_dir)
    interactions_path = p / "interactions.npy"
    if interactions_path.exists():
        interactions = np.load(interactions_path)
    else:
        users_path = p / "interaction_users.npy"
        items_path = p / "interaction_items.npy"
        rewards_path = p / "interaction_rewards.npy"
        columnar_paths = (users_path, items_path, rewards_path)
        if any(path.is_file() for path in columnar_paths) and not all(
            path.is_file() for path in columnar_paths
        ):
            raise FileNotFoundError(
                "compact preprocessed data requires all three columnar "
                "interaction_{users,items,rewards}.npy files"
            )
        if all(path.is_file() for path in columnar_paths):
            interaction_users = np.load(users_path)
            interaction_items = np.load(items_path)
            interaction_rewards = np.load(rewards_path)
            if not (
                interaction_users.ndim
                == interaction_items.ndim
                == interaction_rewards.ndim
                == 1
                and interaction_users.size
                == interaction_items.size
                == interaction_rewards.size
            ):
                raise ValueError(
                    "columnar interaction arrays must be aligned one-dimensional vectors"
                )
            interactions = np.column_stack(
                (interaction_users, interaction_items, interaction_rewards)
            )
        else:
            interactions = np.empty((0, 3))

    if mode == "linear":
        linear_users = p / "svd_user_features.npy"
        linear_items = p / "svd_item_features.npy"
        users = np.load(linear_users if linear_users.is_file() else p / "user_features.npy")
        items = np.load(linear_items if linear_items.is_file() else p / "item_features.npy")
    else:
        users = np.load(p / "user_features.npy")
        items = np.load(p / "item_features.npy")

    meta_path = p / "meta.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)

    name = meta.get("dataset", p.name)
    meta["reward_mode"] = mode
    meta["source_dir"] = str(p)

    # 如果范式 A 且有 train_mask，记录下来
    train_mask_path = p / "train_mask.npy"
    if train_mask_path.exists():
        meta["train_mask"] = np.load(train_mask_path)
    timestamps_path = p / "interaction_timestamps.npy"
    if timestamps_path.exists():
        timestamps = np.load(timestamps_path)
        if timestamps.shape != (interactions.shape[0],):
            raise ValueError("interaction_timestamps.npy must align with interactions")
        meta["interaction_timestamps"] = timestamps
    reward_matrix_path = p / "reward_matrix.npy"
    if reward_matrix_path.exists():
        meta["reward_matrix"] = np.load(reward_matrix_path)

    logged_feedback = None
    candidate_path = p / "logged_candidate_items.npy"
    actions_path = p / "logged_actions.npy"
    logged_items_path = p / "logged_item_ids.npy"
    rewards_path = p / "logged_rewards.npy"
    logged_markers = [candidate_path, actions_path, logged_items_path, rewards_path]
    if any(path.exists() for path in logged_markers):
        if not candidate_path.exists() or not rewards_path.exists():
            raise ValueError(
                "preprocessed logged feedback requires logged_candidate_items.npy "
                "and logged_rewards.npy"
            )
        if actions_path.exists() == logged_items_path.exists():
            raise ValueError(
                "provide exactly one of logged_actions.npy or logged_item_ids.npy"
            )

        from .logged import ItemCandidateLoggedBanditStream

        def _optional_array(filename: str):
            path = p / filename
            return np.load(path) if path.exists() else None

        source_kwargs = {
            "item_features": items,
            "candidate_item_ids": np.load(candidate_path),
            "rewards": np.load(rewards_path),
            "propensities": _optional_array("logged_propensities.npy"),
            "user_ids": _optional_array("logged_user_ids.npy"),
            "timestamps": _optional_array("logged_timestamps.npy"),
            "behavior_probabilities": _optional_array(
                "logged_behavior_probabilities.npy"
            ),
            "reward_estimates": _optional_array("logged_reward_estimates.npy"),
            "event_ids": _optional_array("logged_event_ids.npy"),
            "name": name,
            "metadata": {
                "source_dir": str(p),
                "candidate_sets": "logged",
            },
        }
        if actions_path.exists():
            logged_feedback = ItemCandidateLoggedBanditStream(
                logged_actions=np.load(actions_path),
                **source_kwargs,
            )
        else:
            logged_feedback = ItemCandidateLoggedBanditStream.from_logged_item_ids(
                logged_item_ids=np.load(logged_items_path),
                **source_kwargs,
            )

    return DataBundle(
        user_features=users,
        item_features=items,
        interactions=interactions,
        name=name,
        meta=meta,
        logged_feedback=logged_feedback,
    )


def auto_detect_data_dir() -> Optional[str]:
    """Try to find a supported dataset directory relative to the project root."""
    candidates = [
        Path(__file__).resolve().parents[1] / "LOCB",  # bandit_lib/../LOCB (shouldn't exist)
        Path(__file__).resolve().parents[2] / "LOCB",  # bandit_lib/../../LOCB
        Path(__file__).resolve().parents[3] / "LOCB",  # one more level up
    ]
    for candidate in candidates:
        if candidate.is_dir():
            # Check for at least one dataset file
            if any(candidate.glob("movie_*_features.npy")) or any(
                candidate.glob("yelp_*_features.npy")
            ) or (candidate / "lastfm" / "user_artists.dat").is_file():
                return str(candidate)
    return None


# Loader registry
LOADER_TABLE = {
    "movielens_npy": load_movielens_npy,
    "yelp_npy": load_yelp_npy,
    "lastfm": load_lastfm_2k,
    "lastfm_2k": load_lastfm_2k,
    "amazon_reviews_2023": load_amazon_reviews_2023,
    "amazon_2023": load_amazon_reviews_2023,
    "kuairec": load_kuairec,
    "movielens_csv": load_movielens_csv,
    "preprocessed": load_preprocessed,
    "synthetic": load_synthetic,
}
