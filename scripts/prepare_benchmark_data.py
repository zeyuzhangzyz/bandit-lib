#!/usr/bin/env python3
"""
预处理真实数据集，生成标准化的 benchmark 子矩阵。

从 LOCB 原始 .npy 文件中筛选活跃用户和热门物品，构建标准规格的
子矩阵并保存。之后的评估直接加载这些预处理结果，不需要每次重新筛选。

生成内容:
  data/processed/{dataset}_{n}x{n}/
    ├── user_features.npy       # (n_users, dim)
    ├── item_features.npy       # (n_items, dim)
    ├── interactions.npy        # (N, 3): [uid, iid, rating]
    ├── svd_user_features.npy   # 范式 A 用: SVD θ* (train split)
    ├── svd_item_features.npy   # 范式 A 用: SVD item features
    ├── train_mask.npy          # bool array, 哪些交互用于 SVD
    └── meta.json               # 预处理参数记录

用法:
    python scripts/prepare_benchmark_data.py --data-dir /path/to/LOCB
    python scripts/prepare_benchmark_data.py --data-dir /path/to/LOCB --sizes 5000 10000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 确保能 import bandit_lib
_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.bandit_lib.data.loaders import load_movielens_npy, load_yelp_npy
from src.bandit_lib.data.transforms import _l2_normalize


def prepare_subset(
    dataset_name: str,
    raw_bundle,
    n_users: int,
    n_items: int,
    svd_dim: int,
    train_ratio: float,
    binarize_threshold: float,
    output_dir: Path,
    seed: int,
):
    """从原始 DataBundle 中筛选子集并生成所有预处理文件。"""
    rng = np.random.RandomState(seed)

    user_feats = raw_bundle.user_features
    item_feats = raw_bundle.item_features
    interactions = raw_bundle.interactions

    total_users = user_feats.shape[0]
    total_items = item_feats.shape[0]

    # ── Step 1: 筛选活跃用户 (交互数最多的 n_users 个) ──

    user_ids = interactions[:, 0].astype(int)
    item_ids = interactions[:, 1].astype(int)

    user_counts = np.bincount(user_ids, minlength=total_users)
    top_users = np.argsort(-user_counts)[:n_users]
    top_users_set = set(top_users.tolist())

    # 只保留这些用户的交互
    user_mask = np.array([int(uid) in top_users_set for uid in user_ids])
    sub_interactions = interactions[user_mask].copy()

    # ── Step 2: 筛选热门物品 (在筛选后交互中出现最多的 n_items 个) ──

    sub_item_ids = sub_interactions[:, 1].astype(int)
    item_counts = np.bincount(sub_item_ids, minlength=total_items)
    top_items = np.argsort(-item_counts)[:n_items]
    top_items_set = set(top_items.tolist())

    item_mask = np.array([int(iid) in top_items_set for iid in sub_interactions[:, 1]])
    sub_interactions = sub_interactions[item_mask].copy()

    # ── Step 3: Remap IDs 到 0-based ──

    old_uid_to_new = {old: new for new, old in enumerate(sorted(top_users_set))}
    old_iid_to_new = {old: new for new, old in enumerate(sorted(top_items_set))}

    for r in range(len(sub_interactions)):
        sub_interactions[r, 0] = old_uid_to_new[int(sub_interactions[r, 0])]
        sub_interactions[r, 1] = old_iid_to_new[int(sub_interactions[r, 1])]

    sub_user_feats = user_feats[sorted(top_users_set)]
    sub_item_feats = item_feats[sorted(top_items_set)]

    actual_n_users = sub_user_feats.shape[0]
    actual_n_items = sub_item_feats.shape[0]
    n_interactions = sub_interactions.shape[0]

    print(f"  子集: {actual_n_users} users × {actual_n_items} items, {n_interactions} interactions")

    # ── Step 4: 范式 A — Train/test 划分 + SVD ──

    n_total = sub_interactions.shape[0]
    perm = rng.permutation(n_total)
    n_train = int(n_total * train_ratio)
    train_mask = np.zeros(n_total, dtype=bool)
    train_mask[perm[:n_train]] = True

    train_inter = sub_interactions[train_mask]

    # 构建二值化交互矩阵 R_train
    R = np.zeros((actual_n_users, actual_n_items))
    for row in train_inter:
        u, i, r = int(row[0]), int(row[1]), float(row[2])
        if binarize_threshold is not None:
            r = 1.0 if r >= binarize_threshold else -1.0
        R[u, i] = r

    dim = min(svd_dim, actual_n_users - 1, actual_n_items - 1)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)

    svd_user = _l2_normalize(U[:, :dim] * S[:dim])
    svd_item = _l2_normalize(Vt[:dim, :].T * S[:dim])

    # 拼接 bias 列 (LOCB 惯例)
    bias = 1.0 / np.sqrt(2)
    svd_user = np.hstack([svd_user, np.full((actual_n_users, 1), bias)])
    svd_item = np.hstack([svd_item, np.full((actual_n_items, 1), bias)])

    # ── Step 5: 保存 ──

    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "user_features.npy", sub_user_feats)
    np.save(output_dir / "item_features.npy", sub_item_feats)
    np.save(output_dir / "interactions.npy", sub_interactions)
    np.save(output_dir / "svd_user_features.npy", svd_user)
    np.save(output_dir / "svd_item_features.npy", svd_item)
    np.save(output_dir / "train_mask.npy", train_mask)

    meta = {
        "dataset": dataset_name,
        "n_users": int(actual_n_users),
        "n_items": int(actual_n_items),
        "n_interactions": int(n_interactions),
        "n_train": int(n_train),
        "svd_dim": int(dim) + 1,  # +1 for bias
        "train_ratio": train_ratio,
        "binarize_threshold": binarize_threshold,
        "seed": seed,
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  已保存到 {output_dir}")
    print(f"  SVD dim={dim + 1} (含 bias), train={n_train}, test={n_total - n_train}")


def main():
    parser = argparse.ArgumentParser(description="预处理真实数据集为标准 benchmark 子矩阵")
    parser.add_argument("--data-dir", required=True, help="LOCB .npy 文件目录")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[5000, 10000],
        help="子矩阵规格 (users=items=size)",
    )
    parser.add_argument("--svd-dim", type=int, default=10, help="SVD 维度 (不含 bias)")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--binarize", type=float, default=4.0, help="二值化阈值")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed",
        help="输出目录",
    )
    args = parser.parse_args()

    data_dir = args.data_dir

    for dataset_name, loader in [("movielens", load_movielens_npy), ("yelp", load_yelp_npy)]:
        print(f"\n{'=' * 60}")
        print(f"  处理 {dataset_name}")
        print(f"{'=' * 60}")

        try:
            raw = loader(data_dir)
        except FileNotFoundError:
            print(f"  跳过: {dataset_name} 的 .npy 文件不存在于 {data_dir}")
            continue

        print(
            f"  原始: {raw.n_users} users × {raw.n_items} items, "
            f"{raw.interactions.shape[0]} interactions"
        )

        for size in args.sizes:
            n_users = min(size, raw.n_users)
            n_items = min(size, raw.n_items)
            out = Path(args.output) / f"{dataset_name}_{n_users}x{n_items}"

            print(f"\n  → 生成 {n_users}×{n_items} 子集...")
            prepare_subset(
                dataset_name=dataset_name,
                raw_bundle=raw,
                n_users=n_users,
                n_items=n_items,
                svd_dim=args.svd_dim,
                train_ratio=args.train_ratio,
                binarize_threshold=args.binarize,
                output_dir=out,
                seed=args.seed,
            )

    print(f"\n完成。所有数据保存在 {args.output}/")


if __name__ == "__main__":
    main()
