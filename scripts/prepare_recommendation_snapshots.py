#!/usr/bin/env python3
"""Build versioned 1k/10k/100k recommendation snapshots from raw data.

The published sizes are user-count tiers.  Each snapshot keeps the sparse set of
items touched by those users; it never materializes a dense user-item matrix.
Large CSV files are read in chunks and Yelp/Amazon JSONL files are streamed in
two passes, first to choose the most active candidate users and then to collect
only their interactions.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import platform
import socket
import subprocess
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_ROOT = str(_PROJECT_ROOT / "src")
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

from bandit_lib.data.loaders import DataBundle
from bandit_lib.data.recommendation import prepare_recommendation_data
from bandit_lib.data.snapshots import (
    DEFAULT_USER_TIERS,
    normalize_user_tiers,
    package_snapshot,
    sha256_file,
    write_preprocessed_snapshot,
    write_snapshot_manifest,
)


@dataclass(frozen=True)
class RawInteractions:
    dataset: str
    variant: str
    source_path: Path
    source_member: Optional[str]
    user_ids: np.ndarray
    item_ids: np.ndarray
    native_rewards: np.ndarray
    timestamps: Optional[np.ndarray]
    native_label: str

    def filtered(self, mask: np.ndarray) -> "RawInteractions":
        timestamps = None if self.timestamps is None else self.timestamps[mask]
        return RawInteractions(
            dataset=self.dataset,
            variant=self.variant,
            source_path=self.source_path,
            source_member=self.source_member,
            user_ids=self.user_ids[mask],
            item_ids=self.item_ids[mask],
            native_rewards=self.native_rewards[mask],
            timestamps=timestamps,
            native_label=self.native_label,
        )


@dataclass(frozen=True)
class CsvSource:
    path: Path
    member: Optional[str] = None

    @contextmanager
    def open(self):
        if self.member is None:
            yield self.path
            return
        with zipfile.ZipFile(self.path) as archive, archive.open(self.member) as stream:
            yield stream


def _pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "large raw CSV preparation requires pandas; install with "
            "`uv sync --extra data`"
        ) from exc
    return pd


def _existing_file(candidates: Sequence[Path], description: str) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{description} not found; checked: {', '.join(map(str, candidates))}")


def _top_values(counter: Counter, limit: int) -> set:
    return {value for value, _ in counter.most_common(limit)}


def _encode(values: np.ndarray) -> np.ndarray:
    return np.unique(values, return_inverse=True)[1].astype(np.int64, copy=False)


def _read_csv_chunks(
    source: CsvSource,
    *,
    usecols: Sequence[str],
    chunksize: int,
) -> Iterator:
    pd = _pandas()
    with source.open() as handle:
        yield from pd.read_csv(handle, usecols=list(usecols), chunksize=chunksize)


def _parse_chunked_csv(
    *,
    dataset: str,
    variant: str,
    source: CsvSource,
    columns: tuple[str, str, str, str],
    native_label: str,
    max_users: int,
    chunksize: int,
) -> RawInteractions:
    user_column, item_column, reward_column, timestamp_column = columns
    counts: Counter = Counter()
    for chunk in _read_csv_chunks(source, usecols=(user_column,), chunksize=chunksize):
        counts.update(chunk[user_column].value_counts().to_dict())
    selected_users = _top_values(counts, max_users)
    if not selected_users:
        raise ValueError(f"{dataset} source contains no users")

    users = []
    items = []
    rewards = []
    timestamps = []
    for chunk in _read_csv_chunks(source, usecols=columns, chunksize=chunksize):
        kept = chunk[chunk[user_column].isin(selected_users)]
        if kept.empty:
            continue
        users.append(kept[user_column].to_numpy())
        items.append(kept[item_column].to_numpy())
        rewards.append(kept[reward_column].to_numpy(dtype=np.float64))
        timestamps.append(kept[timestamp_column].to_numpy(dtype=np.float64))
    if not users:
        raise ValueError(f"{dataset} source contains no retained interactions")
    return RawInteractions(
        dataset=dataset,
        variant=variant,
        source_path=source.path,
        source_member=source.member,
        user_ids=_encode(np.concatenate(users)),
        item_ids=_encode(np.concatenate(items)),
        native_rewards=np.concatenate(rewards),
        timestamps=np.concatenate(timestamps),
        native_label=native_label,
    )


def parse_movielens(raw_root: Path, *, max_users: int, chunksize: int, **_) -> RawInteractions:
    path = _existing_file(
        (raw_root / "ml-32m" / "ratings.csv", raw_root / "ratings.csv"),
        "MovieLens ratings.csv",
    )
    return _parse_chunked_csv(
        dataset="movielens",
        variant="ml-32m",
        source=CsvSource(path),
        columns=("userId", "movieId", "rating", "timestamp"),
        native_label="rating",
        max_users=max_users,
        chunksize=chunksize,
    )


def _open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(
        path, "r", encoding="utf-8"
    )


def _parse_streamed_json(
    *,
    dataset: str,
    variant: str,
    path: Path,
    user_field: str,
    item_field: str,
    reward_field: str,
    timestamp_field: str,
    native_label: str,
    max_users: int,
    timestamp_is_date: bool = False,
) -> RawInteractions:
    counts: Counter = Counter()
    with _open_jsonl(path) as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
                counts[record[user_field]] += 1
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid record at {path}:{line_number}") from exc
    selected = _top_values(counts, max_users)
    user_map = {value: index for index, value in enumerate(sorted(selected, key=str))}
    item_map = {}
    users = []
    items = []
    rewards = []
    timestamps = []
    with _open_jsonl(path) as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
                raw_user = record[user_field]
                if raw_user not in user_map:
                    continue
                raw_item = record[item_field]
                if raw_item in {None, ""}:
                    raise ValueError("empty item id")
                item = item_map.setdefault(raw_item, len(item_map))
                users.append(user_map[raw_user])
                items.append(item)
                rewards.append(float(record[reward_field]))
                timestamp = record.get(timestamp_field)
                if timestamp is None and timestamp_field == "timestamp":
                    timestamp = record.get("sort_timestamp")
                if timestamp is None:
                    raise ValueError("missing timestamp")
                timestamps.append(timestamp)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid record at {path}:{line_number}") from exc
    timestamp_values = np.asarray(timestamps)
    if timestamp_is_date:
        timestamp_values = timestamp_values.astype("datetime64[s]").astype(np.int64)
    else:
        timestamp_values = timestamp_values.astype(np.float64)
    return RawInteractions(
        dataset=dataset,
        variant=variant,
        source_path=path,
        source_member=None,
        user_ids=np.asarray(users, dtype=np.int64),
        item_ids=np.asarray(items, dtype=np.int64),
        native_rewards=np.asarray(rewards, dtype=np.float64),
        timestamps=timestamp_values.astype(np.float64),
        native_label=native_label,
    )


def parse_yelp(raw_root: Path, *, max_users: int, **_) -> RawInteractions:
    path = _existing_file(
        (
            raw_root / "yelp" / "yelp_academic_dataset_review.json",
            raw_root / "yelp_academic_dataset_review.json",
        ),
        "Yelp review JSON",
    )
    return _parse_streamed_json(
        dataset="yelp",
        variant="review",
        path=path,
        user_field="user_id",
        item_field="business_id",
        reward_field="stars",
        timestamp_field="date",
        native_label="rating",
        max_users=max_users,
        timestamp_is_date=True,
    )


def _resolve_amazon_path(raw_root: Path, category: str) -> Path:
    names = (f"{category}.jsonl", f"{category}.jsonl.gz", f"raw_review_{category}.jsonl.gz")
    candidates = [
        base / name
        for base in (raw_root, raw_root / "amazon_reviews_2023", raw_root / "Amazon-Reviews-2023")
        for name in names
    ]
    return _existing_file(candidates, f"Amazon Reviews 2023 category {category}")


def parse_amazon(
    raw_root: Path,
    *,
    max_users: int,
    amazon_category: str,
    amazon_item_field: str,
    **_,
) -> RawInteractions:
    path = _resolve_amazon_path(raw_root, amazon_category)
    return _parse_streamed_json(
        dataset="amazon_reviews_2023",
        variant=amazon_category,
        path=path,
        user_field="user_id",
        item_field=amazon_item_field,
        reward_field="rating",
        timestamp_field="timestamp",
        native_label="rating",
        max_users=max_users,
    )


def parse_lastfm(raw_root: Path, **_) -> RawInteractions:
    path = _existing_file(
        (raw_root / "lastfm" / "user_artists.dat", raw_root / "user_artists.dat"),
        "Last.fm user_artists.dat",
    )
    rows = np.loadtxt(path, delimiter="\t", skiprows=1, dtype=np.float64, ndmin=2)
    return RawInteractions(
        dataset="lastfm",
        variant="hetrec-2k",
        source_path=path,
        source_member=None,
        user_ids=_encode(rows[:, 0]),
        item_ids=_encode(rows[:, 1]),
        native_rewards=rows[:, 2],
        timestamps=None,
        native_label="listening_count",
    )


def _resolve_kuairec_source(raw_root: Path, matrix: str) -> CsvSource:
    filename = f"{matrix}_matrix.csv"
    candidates = (
        raw_root / "KuaiRec" / "data" / filename,
        raw_root / "KuaiRec 2.0" / "data" / filename,
        raw_root / "kuairec" / "data" / filename,
        raw_root / filename,
    )
    for path in candidates:
        if path.is_file():
            return CsvSource(path)
    archive_path = raw_root / "KuaiRec.zip"
    if archive_path.is_file():
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.endswith(f"/data/{filename}")]
        if members:
            return CsvSource(archive_path, sorted(members)[0])
    raise FileNotFoundError(f"KuaiRec {filename} not found under {raw_root}")


def parse_kuairec(
    raw_root: Path,
    *,
    max_users: int,
    chunksize: int,
    kuairec_matrix: str,
    **_,
) -> RawInteractions:
    source = _resolve_kuairec_source(raw_root, kuairec_matrix)
    return _parse_chunked_csv(
        dataset="kuairec",
        variant=kuairec_matrix,
        source=source,
        columns=("user_id", "video_id", "watch_ratio", "timestamp"),
        native_label="watch_ratio",
        max_users=max_users,
        chunksize=chunksize,
    )


PARSERS = {
    "movielens": parse_movielens,
    "yelp": parse_yelp,
    "lastfm": parse_lastfm,
    "amazon_reviews_2023": parse_amazon,
    "kuairec": parse_kuairec,
}


def _kcore_mask(users: np.ndarray, items: np.ndarray, k: int) -> np.ndarray:
    keep = np.ones(users.size, dtype=bool)
    while True:
        active = np.flatnonzero(keep)
        if active.size == 0:
            raise ValueError("k-core filtering removed every interaction")
        user_counts = np.bincount(users[active], minlength=int(users.max()) + 1)
        item_counts = np.bincount(items[active], minlength=int(items.max()) + 1)
        next_keep = keep.copy()
        next_keep[active] = (user_counts[users[active]] >= k) & (
            item_counts[items[active]] >= k
        )
        if np.array_equal(next_keep, keep):
            return keep
        keep = next_keep


def _feedback(raw: RawInteractions, kind: str, args) -> tuple[np.ndarray, str]:
    values = raw.native_rewards
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{raw.dataset} contains non-finite {raw.native_label} values")
    if raw.native_label == "rating":
        rating_min = 0.5 if raw.dataset == "movielens" else 1.0
        if np.any((values < rating_min) | (values > 5.0)):
            raise ValueError(
                f"{raw.dataset} ratings must lie in [{rating_min:g}, 5]"
            )
        if kind == "continuous":
            transform = (
                "rating_0p5_5_to_0_1"
                if rating_min == 0.5
                else "rating_1_5_to_0_1"
            )
            return (values - rating_min) / (5.0 - rating_min), transform
        return (values >= args.positive_rating_threshold).astype(float), (
            f"rating_gte_{args.positive_rating_threshold:g}"
        )
    if raw.native_label == "listening_count":
        if np.any(values < 0.0):
            raise ValueError("Last.fm listening counts must be non-negative")
        if kind == "binary":
            return np.ones_like(values), "observed_pair_to_one"
        transformed = np.log1p(values)
        span = float(transformed.max() - transformed.min())
        normalized = (
            (transformed - transformed.min()) / span if span > 0.0 else np.ones_like(values)
        )
        return normalized, "log1p_minmax_0_1"
    if raw.native_label == "watch_ratio":
        if np.any(values < 0.0):
            raise ValueError("KuaiRec watch ratios must be non-negative")
        if kind == "binary":
            return (values > args.binary_watch_ratio_threshold).astype(float), (
                f"watch_ratio_gt_{args.binary_watch_ratio_threshold:g}"
            )
        return np.clip(values / args.watch_ratio_cap, 0.0, 1.0), (
            f"clip_watch_ratio_over_{args.watch_ratio_cap:g}_0_1"
        )
    raise ValueError(f"unsupported native label: {raw.native_label}")


def _source_reference(raw: RawInteractions, raw_root: Optional[Path]) -> str:
    """Source path relative to ``--raw-root``, so snapshots carry no local paths."""
    path = Path(raw.source_path)
    try:
        if raw_root is None:
            raise ValueError
        path_text = path.resolve().relative_to(Path(raw_root).resolve()).as_posix()
    except ValueError:
        path_text = path.name
    return f"{path_text}::{raw.source_member}" if raw.source_member else path_text


def build_dataset(raw: RawInteractions, args, entries: list[dict]) -> None:
    keep = _kcore_mask(raw.user_ids, raw.item_ids, int(args.k_core))
    raw = raw.filtered(keep)
    user_counts = np.bincount(raw.user_ids, minlength=int(raw.user_ids.max()) + 1)
    active_users = np.flatnonzero(user_counts)
    activity_order = active_users[
        np.lexsort((active_users, -user_counts[active_users]))
    ]
    source_sha = None if args.skip_source_hash else sha256_file(raw.source_path)
    rewards = {kind: _feedback(raw, kind, args) for kind in args.feedback_types}
    built_sizes = set()

    for requested_tier in args.user_tiers:
        actual_users = min(int(requested_tier), int(activity_order.size))
        if actual_users in built_sizes:
            continue
        built_sizes.add(actual_users)
        selected = activity_order[:actual_users]
        selected_mask = np.zeros(user_counts.size, dtype=bool)
        selected_mask[selected] = True
        row_mask = selected_mask[raw.user_ids]
        timestamps = None if raw.timestamps is None else raw.timestamps[row_mask]

        for feedback_type, (reward_values, reward_transform) in rewards.items():
            prepared = prepare_recommendation_data(
                raw.user_ids[row_mask],
                raw.item_ids[row_mask],
                reward_values[row_mask],
                timestamps=timestamps,
                dim=int(args.dim),
                train_ratio=float(args.train_ratio),
                split="auto",
                min_user_interactions=1,
                min_item_interactions=1,
                seed=int(args.seed),
            )
            meta = {
                "dataset": raw.dataset,
                "variant": raw.variant,
                "feedback_type": feedback_type,
                "native_label": raw.native_label,
                "reward_transform": reward_transform,
                "source_file": _source_reference(raw, getattr(args, "raw_root", None)),
                "source_sha256": source_sha,
                "source_k_core": int(args.k_core),
                "candidate_user_multiplier": float(args.candidate_user_multiplier),
                "tier_selection": "nested_most_active_users",
                "requested_user_tier": int(requested_tier),
                "train_ratio": float(args.train_ratio),
                "interaction_split": f"per_user_{prepared.split}",
                "train_mask": prepared.train_mask,
                "interaction_timestamps": prepared.timestamps,
                "feature_extractor": "train_only_sparse_randomized_svd",
                "seed": int(args.seed),
                "build_git_commit": getattr(args, "git_commit", "unknown"),
                "build_git_dirty": bool(getattr(args, "git_dirty", True)),
                "evaluation_semantics": "simulated_user_item_rewards_not_logged_bandit_replay",
            }
            bundle = DataBundle(
                user_features=prepared.user_features,
                item_features=prepared.item_features,
                interactions=prepared.interactions,
                name=raw.dataset,
                meta=meta,
            )
            snapshot_id = (
                f"{raw.dataset}__{raw.variant}__{feedback_type}__u{bundle.n_users}"
            ).replace("/", "-").replace(" ", "-")
            snapshot_dir = args.output / "snapshots" / snapshot_id
            archive_rel = Path("archives") / f"{snapshot_id}.zip"
            snapshot_meta = write_preprocessed_snapshot(bundle, snapshot_dir)
            archive_meta = package_snapshot(snapshot_dir, args.output / archive_rel)
            entries.append(
                {
                    "id": snapshot_id,
                    "dataset": raw.dataset,
                    "variant": raw.variant,
                    "feedback_type": feedback_type,
                    "requested_user_tier": int(requested_tier),
                    "n_users": bundle.n_users,
                    "n_items": bundle.n_items,
                    "n_interactions": int(bundle.interactions.shape[0]),
                    "feature_dim": bundle.item_dim,
                    "archive": archive_rel.as_posix(),
                    "archive_bytes": archive_meta["archive_bytes"],
                    "sha256": archive_meta["sha256"],
                    "source_sha256": source_sha,
                    "reward_transform": reward_transform,
                    "snapshot_schema_version": snapshot_meta["snapshot_schema_version"],
                }
            )
            print(
                f"  {snapshot_id}: {bundle.n_users} users, {bundle.n_items} items, "
                f"{bundle.interactions.shape[0]} interactions"
            )


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=_PROJECT_ROOT, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _write_provenance(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    lines = [
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        f"machine={socket.gethostname()}",
        "task_type=cpu_only",
        "gpu=N/A",
        f"python={platform.python_version()}",
        f"git_branch={args.git_branch}",
        f"git_commit={args.git_commit}",
        f"git_dirty={str(args.git_dirty).lower()}",
        f"command={' '.join(map(str, sys.argv))}",
        f"raw_root={args.raw_root}",
        f"output={args.output}",
        f"datasets={','.join(args.datasets)}",
        f"user_tiers={','.join(map(str, args.user_tiers))}",
        f"feedback_types={','.join(args.feedback_types)}",
        f"k_core={args.k_core}",
        f"candidate_user_multiplier={args.candidate_user_multiplier}",
        f"dim={args.dim}",
        f"train_ratio={args.train_ratio}",
        f"seed={args.seed}",
    ]
    (args.output / "provenance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(PARSERS),
        default=["movielens", "yelp", "lastfm", "kuairec"],
    )
    parser.add_argument(
        "--user-tiers",
        nargs="+",
        type=int,
        default=list(DEFAULT_USER_TIERS),
        help="Published user tiers; intermediate requests use the next larger tier.",
    )
    parser.add_argument(
        "--feedback-types",
        nargs="+",
        choices=["continuous", "binary"],
        default=["continuous", "binary"],
    )
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--k-core", type=int, default=5)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument(
        "--candidate-user-multiplier",
        type=float,
        default=1.2,
        help="Read extra active users before k-core so requested tiers remain attainable.",
    )
    parser.add_argument("--positive-rating-threshold", type=float, default=4.0)
    parser.add_argument("--watch-ratio-cap", type=float, default=2.0)
    parser.add_argument("--binary-watch-ratio-threshold", type=float, default=2.0)
    parser.add_argument("--amazon-category", default="All_Beauty")
    parser.add_argument("--amazon-item-field", choices=["parent_asin", "asin"], default="parent_asin")
    parser.add_argument("--kuairec-matrix", choices=["small", "big"], default="big")
    parser.add_argument("--archive-base-url")
    parser.add_argument("--skip-source-hash", action="store_true")
    args = parser.parse_args(argv)
    args.user_tiers = normalize_user_tiers(args.user_tiers)
    if args.dim <= 0 or args.k_core <= 0 or args.chunksize <= 0:
        parser.error("dim, k-core, and chunksize must be positive")
    if not np.isfinite(args.candidate_user_multiplier) or args.candidate_user_multiplier < 1.0:
        parser.error("candidate-user-multiplier must be finite and at least one")
    if not 0.0 < args.train_ratio < 1.0:
        parser.error("train-ratio must lie strictly between zero and one")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must not exist or must be an empty directory")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.git_branch = _git_value("branch", "--show-current")
    args.git_commit = _git_value("rev-parse", "HEAD")
    args.git_dirty = bool(_git_value("status", "--porcelain"))
    _write_provenance(args)
    entries: list[dict] = []
    max_users = math.ceil(max(args.user_tiers) * args.candidate_user_multiplier)
    for dataset in args.datasets:
        print(f"\n[{dataset}] reading raw interactions")
        raw = PARSERS[dataset](
            args.raw_root,
            max_users=max_users,
            chunksize=args.chunksize,
            amazon_category=args.amazon_category,
            amazon_item_field=args.amazon_item_field,
            kuairec_matrix=args.kuairec_matrix,
        )
        print(
            f"  retained candidate pool: {int(raw.user_ids.max()) + 1} users, "
            f"{int(raw.item_ids.max()) + 1} items, {raw.user_ids.size} interactions"
        )
        build_dataset(raw, args, entries)
    write_snapshot_manifest(
        entries,
        args.output / "manifest.json",
        base_url=args.archive_base_url,
    )
    print(f"\nWrote {len(entries)} snapshot archives and {args.output / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
