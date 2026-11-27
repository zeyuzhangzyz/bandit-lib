#!/usr/bin/env python3
"""
从原始数据集构建标准化 benchmark 子矩阵。

支持数据集:
  - MovieLens-32M  (data/raw/ml-32m/ratings.csv, 32M ratings)
  - Yelp           (data/raw/yelp/yelp_academic_dataset_review.json, 7M reviews)
  - Last.fm-2K     (data/raw/lastfm/user_artists.dat, 92K listens)

流程 (参考 LOCB, EE-Net, DaisyRec 2.0):
  1. 流式解析原始文件 (Yelp 不全部加载进内存)
  2. 先统计 user/item 活跃度 → 筛选 top-N → 再只读取这些交互
  3. K-core 过滤
  4. 每用户 train/eval split → 稀疏 randomized SVD(train only)
  5. 交叉采样小子集

用法:
    python scripts/prepare_raw_datasets.py --raw-dir data/raw --sizes 5000 10000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_root = str(Path(__file__).resolve().parent.parent / "src")
if _root not in sys.path:
    sys.path.insert(0, _root)

from bandit_lib.data.recommendation import prepare_recommendation_data

# ====================================================================
# Parsers — 每个返回 (interactions ndarray, n_users, n_items)
# ====================================================================


def parse_movielens_32m(raw_dir: str) -> Tuple[np.ndarray, int, int]:
    """Parse MovieLens-32M via pandas (C engine, ~30s for 32M rows).

    Reads userId, movieId, rating columns only (skips timestamp → saves RAM).
    """
    import pandas as pd

    path = Path(raw_dir) / "ml-32m" / "ratings.csv"
    print(f"  Reading {path} via pandas ...")
    df = pd.read_csv(
        path,
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
    )
    print(
        f"  Loaded: {len(df)} ratings, {df['userId'].nunique()} users, {df['movieId'].nunique()} items"
    )

    # Top 20K users × 20K items by frequency
    top_u = set(df["userId"].value_counts().head(20000).index.tolist())
    top_i = set(df["movieId"].value_counts().head(20000).index.tolist())
    df = df[df["userId"].isin(top_u) & df["movieId"].isin(top_i)]
    print(f"  Filtered: {len(df)} ratings, {df['userId'].nunique()}u × {df['movieId'].nunique()}i")

    interactions = df[["userId", "movieId", "rating"]].values.astype(np.float64)
    return interactions, len(top_u), len(top_i)


def parse_yelp_streaming(raw_dir: str) -> Tuple[np.ndarray, int, int]:
    """Parse Yelp reviews with pure-Python streaming (minimal memory).

    7M lines × 5GB JSON — pandas read_json loads text fields and explodes RAM.
    Pure json.loads + manual field extraction is slower but uses ~300MB peak.

    Pass 1: count user_id / business_id frequencies (~200MB for Counters)
    Pass 2: re-read, only keep top-20K, extract (uid, iid, stars) as int triples
    """
    path = Path(raw_dir) / "yelp" / "yelp_academic_dataset_review.json"
    print(f"  Reading {path} (pure streaming, 2 passes) ...")

    # Pass 1: count frequencies — only parse user_id, business_id, skip rest
    user_counts: Counter = Counter()
    item_counts: Counter = Counter()
    total = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Fast partial parse: find user_id and business_id without full json.loads
            # (json.loads on 7M lines with long "text" fields is the main bottleneck)
            try:
                # Quick extraction via string slicing where possible
                r = json.loads(line)
                user_counts[r["user_id"]] += 1
                item_counts[r["business_id"]] += 1
            except (json.JSONDecodeError, KeyError):
                pass
            total += 1
            if total % 1_000_000 == 0:
                print(f"    Pass 1: {total // 1_000_000}M / ~7M ...", flush=True)
    print(f"  Pass 1 done: {total} reviews, {len(user_counts)}u, {len(item_counts)}i")

    # Top 20K
    top_u = set(uid for uid, _ in user_counts.most_common(20000))
    top_i = set(iid for iid, _ in item_counts.most_common(20000))
    del user_counts, item_counts

    uid_map = {uid: i for i, uid in enumerate(sorted(top_u))}
    iid_map = {iid: i for i, iid in enumerate(sorted(top_i))}
    print(f"  Pre-filter: {len(uid_map)}u × {len(iid_map)}i")

    # Pass 2: collect filtered interactions
    rows: List[Tuple[int, int, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            try:
                r = json.loads(line)
                u, b = r["user_id"], r["business_id"]
                if u in uid_map and b in iid_map:
                    rows.append((uid_map[u], iid_map[b], float(r["stars"])))
            except (json.JSONDecodeError, KeyError):
                pass
            if (i + 1) % 1_000_000 == 0:
                print(f"    Pass 2: {(i + 1) // 1_000_000}M, {len(rows)} kept ...", flush=True)
    print(f"  Pass 2 done: {len(rows)} filtered ratings")
    interactions = np.array(rows)
    return interactions, len(uid_map), len(iid_map)


def parse_lastfm(raw_dir: str) -> Tuple[np.ndarray, int, int]:
    """Parse Last.fm HetRec 2011 (user_artists.dat, TSV).

    Weight (listening count) → log-normalized to [0, 1] scale.
    """
    path = Path(raw_dir) / "lastfm" / "user_artists.dat"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            uid, iid, weight = int(parts[0]), int(parts[1]), float(parts[2])
            rows.append((uid, iid, weight))
    interactions = np.array(rows)
    # Log-normalize to the same bounded continuous scale as the public loader.
    w = interactions[:, 2]
    lw = np.log1p(w)
    interactions[:, 2] = (lw - lw.min()) / (lw.max() - lw.min() + 1e-8)
    n_u = len(set(interactions[:, 0].astype(int)))
    n_i = len(set(interactions[:, 1].astype(int)))
    print(f"  Last.fm: {n_u} users, {n_i} artists, {len(rows)} listens")
    return interactions, n_u, n_i


# ====================================================================
# K-core + remap + build + sample (unchanged from before)
# ====================================================================


def kcore_filter(interactions: np.ndarray, k: int = 5) -> np.ndarray:
    """Iterative K-core filtering (DaisyRec 2.0 standard)."""
    while True:
        n_before = len(interactions)
        if n_before == 0:
            raise ValueError("k-core filtering removed every interaction")
        uids = interactions[:, 0].astype(int)
        u_counts = np.bincount(uids)
        interactions = interactions[u_counts[uids] >= k]
        if len(interactions) == 0:
            raise ValueError("k-core filtering removed every interaction")

        iids = interactions[:, 1].astype(int)
        i_counts = np.bincount(iids, minlength=int(iids.max()) + 1)
        interactions = interactions[i_counts[iids] >= k]

        if len(interactions) == n_before:
            return interactions


def remap_ids(interactions: np.ndarray):
    uids, mapped_users = np.unique(interactions[:, 0].astype(int), return_inverse=True)
    iids, mapped_items = np.unique(interactions[:, 1].astype(int), return_inverse=True)
    um = {old: new for new, old in enumerate(uids)}
    im = {old: new for new, old in enumerate(iids)}
    out = interactions.copy()
    out[:, 0] = mapped_users
    out[:, 1] = mapped_items
    return out, um, im


def factorize_train_only(interactions, svd_dim, train_ratio, threshold, seed):
    """Create a per-user split and sparse factors while preserving raw rewards."""
    factor_rewards = np.where(interactions[:, 2] >= threshold, 1.0, -1.0)
    prepared = prepare_recommendation_data(
        interactions[:, 0].astype(int),
        interactions[:, 1].astype(int),
        factor_rewards,
        dim=svd_dim,
        train_ratio=train_ratio,
        split="random",
        min_user_interactions=1,
        min_item_interactions=1,
        seed=seed,
    )
    remapped = prepared.interactions.copy()
    remapped[:, 2] = interactions[:, 2]
    return remapped, prepared.user_features, prepared.item_features, prepared.train_mask


def build_subset(
    interactions,
    dataset,
    n_users,
    n_items,
    svd_dim,
    train_ratio,
    binarize_threshold,
    output_dir,
    seed,
):
    # Iterative top-N selection: alternate user/item filtering until both
    # dimensions stabilise at exactly n_users × n_items (or the data limit).
    # This avoids the "4985 instead of 5000" problem where some users lose
    # all interactions after item filtering.
    sub = interactions
    target_u = min(n_users, int(sub[:, 0].max()) + 1)
    target_i = min(n_items, int(sub[:, 1].max()) + 1)

    for _ in range(5):  # converges in 2-3 rounds
        # Top users
        uids = sub[:, 0].astype(int)
        # Take extra 10% then trim, to compensate for cross-filtering loss
        take_u = min(int(target_u * 1.1) + 10, int(uids.max()) + 1)
        u_counts = np.bincount(uids)
        top_u = set(np.argsort(-u_counts)[:take_u].tolist())
        sub = sub[np.array([int(u) in top_u for u in sub[:, 0]])]

        # Top items
        iids = sub[:, 1].astype(int)
        take_i = min(int(target_i * 1.1) + 10, int(iids.max()) + 1)
        i_counts = np.bincount(iids, minlength=int(iids.max()) + 1)
        top_i = set(np.argsort(-i_counts)[:take_i].tolist())
        sub = sub[np.array([int(i) in top_i for i in sub[:, 1]])]

        # Check actual counts after cross-filter
        sub_temp, _, _ = remap_ids(sub)
        nu_now = int(sub_temp[:, 0].max()) + 1
        ni_now = int(sub_temp[:, 1].max()) + 1

        if nu_now >= target_u and ni_now >= target_i:
            break

    # Final trim to exact target (take top by frequency, then remap)
    sub, _, _ = remap_ids(sub)
    nu = int(sub[:, 0].max()) + 1
    ni = int(sub[:, 1].max()) + 1

    if nu > n_users:
        u_counts = np.bincount(sub[:, 0].astype(int))
        keep = set(np.argsort(-u_counts)[:n_users].tolist())
        sub = sub[np.array([int(u) in keep for u in sub[:, 0]])]
        sub, _, _ = remap_ids(sub)
    if ni > n_items:
        i_counts = np.bincount(sub[:, 1].astype(int), minlength=int(sub[:, 1].max()) + 1)
        keep = set(np.argsort(-i_counts)[:n_items].tolist())
        sub = sub[np.array([int(i) in keep for i in sub[:, 1]])]
        sub, _, _ = remap_ids(sub)

    nu = int(sub[:, 0].max()) + 1
    ni = int(sub[:, 1].max()) + 1
    print(f"    Subset: {nu}u × {ni}i, {len(sub)} interactions")

    # Per-user split + train-only sparse factorization. The raw reward column is
    # retained for lookup/matrix feedback; only the factorization target is binary.
    sub, svd_u, svd_i, train_mask = factorize_train_only(
        sub,
        svd_dim,
        train_ratio,
        binarize_threshold,
        seed,
    )
    n = len(sub)
    nt = int(train_mask.sum())
    dim = svd_i.shape[1]

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "interactions.npy", sub)
    np.save(output_dir / "svd_user_features.npy", svd_u)
    np.save(output_dir / "svd_item_features.npy", svd_i)
    np.save(output_dir / "user_features.npy", svd_u)
    np.save(output_dir / "item_features.npy", svd_i)
    np.save(output_dir / "train_mask.npy", train_mask)
    meta = {
        "dataset": dataset,
        "n_users": nu,
        "n_items": ni,
        "n_interactions": n,
        "n_train": nt,
        "svd_dim": dim,
        "train_ratio": train_ratio,
        "binarize_threshold": binarize_threshold,
        "seed": seed,
        "interaction_split": "per_user_random",
        "feature_extractor": "train_only_sparse_randomized_svd",
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"    → {output_dir} (SVD d={dim})")
    return sub, nu, ni


def cross_sample(parent_dir, n_u_small, n_i_small, n_samples, svd_dim, train_ratio, binarize, seed):
    interactions = np.load(parent_dir / "interactions.npy")
    meta = json.loads((parent_dir / "meta.json").read_text())
    pnu, pni = meta["n_users"], meta["n_items"]

    for k in range(n_samples):
        rng = np.random.RandomState(seed + k)
        us = rng.choice(pnu, min(n_u_small, pnu), replace=False)
        ii = rng.choice(pni, min(n_i_small, pni), replace=False)
        us_set, ii_set = set(us.tolist()), set(ii.tolist())
        mask = np.array([int(r[0]) in us_set and int(r[1]) in ii_set for r in interactions])
        sub = interactions[mask]
        if len(sub) < 100:
            print(f"    Sample {k}: too sparse ({len(sub)}), skip")
            continue
        sub, _, _ = remap_ids(sub)
        nu = int(sub[:, 0].max()) + 1
        ni = int(sub[:, 1].max()) + 1

        sub, su, si, tmask = factorize_train_only(
            sub,
            svd_dim,
            train_ratio,
            binarize,
            seed + k,
        )
        n = len(sub)
        nt = int(tmask.sum())
        dim = si.shape[1]

        out = parent_dir.parent / f"{parent_dir.name}_sample{k}"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "interactions.npy", sub)
        np.save(out / "svd_user_features.npy", su)
        np.save(out / "svd_item_features.npy", si)
        np.save(out / "user_features.npy", su)
        np.save(out / "item_features.npy", si)
        np.save(out / "train_mask.npy", tmask)
        json.dump(
            {
                "dataset": meta.get("dataset", parent_dir.name.split("_")[0]),
                "n_users": nu,
                "n_items": ni,
                "n_interactions": n,
                "n_train": nt,
                "svd_dim": dim,
                "train_ratio": train_ratio,
                "binarize_threshold": binarize,
                "seed": seed + k,
                "parent": parent_dir.name,
                "sample_index": k,
                "interaction_split": "per_user_random",
                "feature_extractor": "train_only_sparse_randomized_svd",
            },
            open(out / "meta.json", "w"),
            indent=2,
        )
        print(f"    Sample {k}: {nu}u × {ni}i, {n} inter")


# ====================================================================
# Main
# ====================================================================


def main():
    ap = argparse.ArgumentParser(description="从原始数据集构建 benchmark 子矩阵")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--output", default="data/processed")
    ap.add_argument("--sizes", nargs="+", type=int, default=[5000, 10000])
    ap.add_argument("--small-size", type=int, default=1000)
    ap.add_argument("--small-samples", type=int, default=5)
    ap.add_argument("--kcore", type=int, default=5)
    ap.add_argument("--svd-dim", type=int, default=10)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--binarize", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["movielens", "yelp", "lastfm"],
        choices=["movielens", "yelp", "lastfm"],
    )
    args = ap.parse_args()

    configs = {
        "movielens": (parse_movielens_32m, args.binarize),
        "yelp": (parse_yelp_streaming, args.binarize),
        "lastfm": (parse_lastfm, 0.5),
    }

    for name in args.datasets:
        parser_fn, threshold = configs[name]
        print(f"\n{'=' * 60}")
        print(f"  {name}")
        print(f"{'=' * 60}")

        try:
            interactions, _, _ = parser_fn(args.raw_dir)
        except (FileNotFoundError, KeyError) as e:
            print(f"  Skip: {e}")
            continue

        print(f"  {args.kcore}-core filtering ...")
        interactions = kcore_filter(interactions, k=args.kcore)
        interactions, _, _ = remap_ids(interactions)
        nu = int(interactions[:, 0].max()) + 1
        ni = int(interactions[:, 1].max()) + 1
        print(f"  After filter: {nu}u × {ni}i, {len(interactions)} interactions")

        for size in args.sizes:
            print(f"\n  ── {size}×{size} ──")
            out = Path(args.output) / f"{name}_{min(size, nu)}x{min(size, ni)}"
            build_subset(
                interactions,
                name,
                size,
                size,
                args.svd_dim,
                args.train_ratio,
                threshold,
                out,
                args.seed,
            )
            if args.small_samples > 0:
                print(f"    Cross-sample {args.small_samples} × {args.small_size}:")
                cross_sample(
                    out,
                    args.small_size,
                    args.small_size,
                    args.small_samples,
                    args.svd_dim,
                    args.train_ratio,
                    threshold,
                    args.seed + 100,
                )

    print(f"\nDone. Output: {args.output}/")


if __name__ == "__main__":
    main()
