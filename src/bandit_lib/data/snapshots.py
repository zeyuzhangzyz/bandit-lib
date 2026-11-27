"""Versioned, downloadable recommendation-data snapshots.

Snapshots use columnar ``.npy`` interaction files so integer ids and float32
rewards do not pay the cost of a three-column float64 matrix on disk.  The
public loader assembles the historical ``(user, item, reward)`` view in memory.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .loaders import DataBundle, load_preprocessed
from .recommendation import prepare_recommendation_data

SNAPSHOT_SCHEMA_VERSION = 1
DEFAULT_USER_TIERS = (1_000, 10_000, 100_000)
_ARRAY_META_KEYS = {
    "interaction_timestamps",
    "raw_item_ids",
    "raw_user_ids",
    "train_mask",
}


def normalize_user_tiers(tiers: Sequence[int]) -> tuple[int, ...]:
    """Validate, sort, and deduplicate published user-count tiers."""
    normalized = []
    for tier in tiers:
        if isinstance(tier, bool) or not isinstance(tier, (int, np.integer)):
            raise ValueError("user tiers must be positive integers")
        value = int(tier)
        if value <= 0:
            raise ValueError("user tiers must be positive integers")
        normalized.append(value)
    if not normalized:
        raise ValueError("at least one user tier is required")
    return tuple(sorted(set(normalized)))


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for *path*."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        raise TypeError("array metadata must be stored in a separate .npy file")
    return value


def write_preprocessed_snapshot(
    bundle: DataBundle,
    output_dir: Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Write one compact snapshot directory compatible with both packages."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"snapshot output already exists and is not empty: {output_dir}")

    interactions = np.asarray(bundle.interactions)
    if interactions.ndim != 2 or interactions.shape[1] < 3:
        raise ValueError("snapshot interactions must have shape (n, >=3)")
    users = interactions[:, 0]
    items = interactions[:, 1]
    rewards = interactions[:, 2]
    if (
        not np.all(np.isfinite(users))
        or not np.all(np.isfinite(items))
        or np.any(users < 0)
        or np.any(items < 0)
        or np.any(users != np.floor(users))
        or np.any(items != np.floor(items))
    ):
        raise ValueError("snapshot user and item ids must be non-negative integers")
    if not np.all(np.isfinite(rewards)):
        raise ValueError("snapshot rewards must be finite")
    if interactions.shape[0] == 0:
        raise ValueError("snapshot must contain at least one interaction")
    if int(users.max()) >= bundle.n_users or int(items.max()) >= bundle.n_items:
        raise ValueError("snapshot interactions reference users or items outside feature arrays")

    train_mask = bundle._validated_train_mask()
    if train_mask is None:
        raise ValueError("published snapshots require an explicit train_mask")
    timestamps = bundle.meta.get("interaction_timestamps")
    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=np.float64)
        if timestamps.shape != (interactions.shape[0],) or not np.all(np.isfinite(timestamps)):
            raise ValueError("interaction_timestamps must be finite and align with interactions")

    user_features = np.asarray(bundle.user_features, dtype=np.float32)
    item_features = np.asarray(bundle.item_features, dtype=np.float32)
    if (
        user_features.ndim != 2
        or item_features.ndim != 2
        or not np.all(np.isfinite(user_features))
        or not np.all(np.isfinite(item_features))
    ):
        raise ValueError("snapshot feature arrays must be finite matrices")

    output_dir.mkdir(parents=True, exist_ok=True)
    id_dtype = np.uint32 if max(int(users.max()), int(items.max())) <= np.iinfo(np.uint32).max else np.uint64
    np.save(output_dir / "interaction_users.npy", users.astype(id_dtype, copy=False))
    np.save(output_dir / "interaction_items.npy", items.astype(id_dtype, copy=False))
    np.save(output_dir / "interaction_rewards.npy", rewards.astype(np.float32, copy=False))
    np.save(output_dir / "user_features.npy", user_features)
    np.save(output_dir / "item_features.npy", item_features)
    np.save(output_dir / "train_mask.npy", train_mask.astype(bool, copy=False))
    if timestamps is not None:
        np.save(output_dir / "interaction_timestamps.npy", timestamps)

    serializable_meta = {
        key: _json_value(value)
        for key, value in bundle.meta.items()
        if key not in _ARRAY_META_KEYS
    }
    serializable_meta.update(_json_value(dict(metadata or {})))
    serializable_meta.update(
        {
            "snapshot_schema_version": SNAPSHOT_SCHEMA_VERSION,
            "storage_layout": "columnar_npy_v1",
            "dataset": serializable_meta.get("dataset", bundle.name),
            "n_users": int(bundle.n_users),
            "n_items": int(bundle.n_items),
            "n_interactions": int(interactions.shape[0]),
            "n_train": int(train_mask.sum()),
            "feature_dim": int(bundle.item_dim),
            "interaction_id_dtype": np.dtype(id_dtype).name,
            "interaction_reward_dtype": "float32",
        }
    )
    (output_dir / "meta.json").write_text(
        json.dumps(serializable_meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return serializable_meta


def package_snapshot(snapshot_dir: Path, archive_path: Path) -> dict[str, Any]:
    """Create a deterministic, streaming ZIP archive for one snapshot."""
    snapshot_dir = Path(snapshot_dir)
    archive_path = Path(archive_path)
    files = sorted(path for path in snapshot_dir.iterdir() if path.is_file())
    if not files or not (snapshot_dir / "meta.json").is_file():
        raise ValueError(f"not a snapshot directory: {snapshot_dir}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        raise FileExistsError(f"snapshot archive already exists: {archive_path}")

    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in files:
            info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(path, "rb") as source, archive.open(info, "w", force_zip64=True) as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    return {
        "archive": archive_path.name,
        "archive_bytes": archive_path.stat().st_size,
        "sha256": sha256_file(archive_path),
    }


def write_snapshot_manifest(
    entries: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    base_url: Optional[str] = None,
) -> dict[str, Any]:
    """Write a deterministic manifest consumed by the fetch script."""
    normalized = [dict(_json_value(dict(entry))) for entry in entries]
    normalized.sort(
        key=lambda entry: (
            str(entry.get("dataset", "")),
            str(entry.get("variant", "")),
            str(entry.get("feedback_type", "")),
            int(entry.get("n_users", 0)),
        )
    )
    manifest = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "default_user_tiers": list(DEFAULT_USER_TIERS),
        "snapshots": normalized,
    }
    if base_url:
        manifest["base_url"] = str(base_url).rstrip("/") + "/"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_snapshot_manifest(source: str) -> tuple[dict[str, Any], str]:
    """Load a local or HTTP(S) snapshot manifest and return its base location."""
    parsed = urllib.parse.urlparse(str(source))
    if parsed.scheme in {"http", "https"}:
        with urllib.request.urlopen(str(source), timeout=60) as response:
            manifest = json.load(response)
        base = str(source).rsplit("/", 1)[0] + "/"
    elif parsed.scheme == "file":
        path = Path(urllib.request.url2pathname(parsed.path)).resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent.as_uri() + "/"
    else:
        path = Path(source).resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent.as_uri() + "/"
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported snapshot manifest schema: {manifest.get('schema_version')!r}"
        )
    if not isinstance(manifest.get("snapshots"), list):
        raise ValueError("snapshot manifest must contain a snapshots list")
    return manifest, base


def select_snapshot_entry(
    manifest: Mapping[str, Any],
    *,
    dataset: str,
    requested_users: int,
    feedback_type: str = "continuous",
    variant: Optional[str] = None,
) -> dict[str, Any]:
    """Select the smallest published snapshot not smaller than the request."""
    if isinstance(requested_users, bool) or int(requested_users) <= 0:
        raise ValueError("requested_users must be a positive integer")
    candidates = [
        dict(entry)
        for entry in manifest.get("snapshots", [])
        if entry.get("dataset") == dataset
        and entry.get("feedback_type", "continuous") == feedback_type
        and (variant is None or entry.get("variant") == variant)
    ]
    if not candidates:
        qualifier = f", variant={variant!r}" if variant is not None else ""
        raise ValueError(
            f"no published snapshots for dataset={dataset!r}, feedback_type={feedback_type!r}{qualifier}"
        )
    if variant is None:
        variants = {entry.get("variant") for entry in candidates}
        if len(variants) > 1:
            raise ValueError(
                f"dataset {dataset!r} has multiple variants; "
                f"choose one of {sorted(map(str, variants))}"
            )
    eligible = [entry for entry in candidates if int(entry["n_users"]) >= int(requested_users)]
    if not eligible:
        available = sorted({int(entry["n_users"]) for entry in candidates})
        raise ValueError(
            f"requested {requested_users} users but the largest matching snapshot has "
            f"{max(available)}; available sizes: {available}"
        )
    return min(eligible, key=lambda entry: (int(entry["n_users"]), str(entry.get("id", ""))))


def _archive_location(manifest: Mapping[str, Any], manifest_base: str, entry: Mapping[str, Any]) -> str:
    archive = str(entry["archive"])
    if urllib.parse.urlparse(archive).scheme:
        return archive
    base = str(manifest.get("base_url") or manifest_base)
    return urllib.parse.urljoin(base, archive)


def _copy_location(source: str, destination: Path) -> None:
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in {"http", "https"}:
        with urllib.request.urlopen(source, timeout=120) as response, open(destination, "wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        return
    if parsed.scheme == "file":
        local = Path(urllib.request.url2pathname(parsed.path))
    else:
        local = Path(source)
    shutil.copyfile(local, destination)


def _extract_snapshot(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
                raise ValueError(f"unsafe snapshot archive member: {member.filename!r}")
            if member.is_dir():
                continue
            with archive.open(member) as source, open(destination / path.name, "wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def materialize_user_sample(
    source_dir: Path,
    output_dir: Path,
    *,
    target_users: int,
    seed: int = 42,
    strategy: str = "uniform",
) -> Path:
    """Build an exact user-count snapshot from a larger published tier."""
    source = load_preprocessed(str(source_dir), mode="linear")
    target_users = int(target_users)
    if target_users <= 0 or target_users > source.n_users:
        raise ValueError(f"target_users must lie in [1, {source.n_users}]")
    if strategy not in {"uniform", "activity"}:
        raise ValueError("strategy must be 'uniform' or 'activity'")

    interaction_users = source.interactions[:, 0].astype(np.int64)
    counts = np.bincount(interaction_users, minlength=source.n_users)
    if np.any(counts == 0):
        raise ValueError("source snapshot contains users without interactions")
    if strategy == "uniform":
        selected = np.sort(
            np.random.RandomState(int(seed)).choice(source.n_users, target_users, replace=False)
        )
    else:
        selected = np.lexsort((np.arange(source.n_users), -counts))[:target_users]
        selected.sort()

    selected_mask = np.zeros(source.n_users, dtype=bool)
    selected_mask[selected] = True
    row_mask = selected_mask[interaction_users]
    rows = source.interactions[row_mask]
    timestamps = source.meta.get("interaction_timestamps")
    if timestamps is not None:
        timestamps = np.asarray(timestamps)[row_mask]
    prepared = prepare_recommendation_data(
        rows[:, 0].astype(np.int64),
        rows[:, 1].astype(np.int64),
        rows[:, 2],
        timestamps=timestamps,
        dim=source.item_dim,
        train_ratio=float(source.meta.get("train_ratio", 0.8)),
        split="auto",
        min_user_interactions=1,
        min_item_interactions=1,
        seed=int(seed),
    )
    if prepared.user_features.shape[0] != target_users:
        raise RuntimeError("derived snapshot did not preserve the requested user count")
    meta = {
        **{key: value for key, value in source.meta.items() if key not in _ARRAY_META_KEYS},
        "train_mask": prepared.train_mask,
        "interaction_timestamps": prepared.timestamps,
        "interaction_split": f"per_user_{prepared.split}",
        "feature_extractor": "derived_train_only_sparse_randomized_svd",
        "source_snapshot": str(Path(source_dir).resolve()),
        "sampling_strategy": strategy,
        "sampling_seed": int(seed),
        "requested_users": target_users,
    }
    derived = DataBundle(
        user_features=prepared.user_features,
        item_features=prepared.item_features,
        interactions=prepared.interactions,
        name=source.name,
        meta=meta,
    )
    write_preprocessed_snapshot(derived, Path(output_dir))
    return Path(output_dir)


def fetch_snapshot(
    manifest_source: str,
    *,
    dataset: str,
    requested_users: int,
    output_root: Path,
    feedback_type: str = "continuous",
    variant: Optional[str] = None,
    seed: int = 42,
    strategy: str = "uniform",
) -> tuple[Path, dict[str, Any]]:
    """Fetch the ceiling tier and materialize an exact intermediate user size."""
    manifest, manifest_base = load_snapshot_manifest(manifest_source)
    entry = select_snapshot_entry(
        manifest,
        dataset=dataset,
        requested_users=requested_users,
        feedback_type=feedback_type,
        variant=variant,
    )
    entry_id = str(entry.get("id") or f"{dataset}-u{entry['n_users']}")
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", entry_id).strip(".-") or "snapshot"
    output_root = Path(output_root)
    cache_dir = output_root / ".snapshot-cache"
    expected_sha = str(entry.get("sha256", "")).lower()
    cache_key = f"{safe_id}__{expected_sha[:12] or 'unverified'}"
    archive_path = cache_dir / f"{cache_key}.zip"
    source_dir = cache_dir / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not archive_path.is_file() or (expected_sha and sha256_file(archive_path) != expected_sha):
        location = _archive_location(manifest, manifest_base, entry)
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".download", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            _copy_location(location, temp_path)
            actual_sha = sha256_file(temp_path)
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"snapshot checksum mismatch: expected {expected_sha}, got {actual_sha}"
                )
            temp_path.replace(archive_path)
        finally:
            temp_path.unlink(missing_ok=True)

    if not source_dir.is_dir():
        with tempfile.TemporaryDirectory(dir=cache_dir, prefix=f".{entry_id}-") as temp_name:
            temp_dir = Path(temp_name)
            _extract_snapshot(archive_path, temp_dir)
            temp_dir.replace(source_dir)

    source_users = int(entry["n_users"])
    if source_users == int(requested_users):
        return source_dir, entry
    derived_dir = output_root / (
        f"{cache_key}__u{int(requested_users)}__{strategy}-s{int(seed)}"
    )
    if not derived_dir.is_dir():
        materialize_user_sample(
            source_dir,
            derived_dir,
            target_users=int(requested_users),
            seed=int(seed),
            strategy=strategy,
        )
    return derived_dir, entry
