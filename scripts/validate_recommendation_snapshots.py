#!/usr/bin/env python3
"""Validate a processed recommendation snapshot release."""

from __future__ import annotations

import argparse
import gc
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bandit_lib.data.loaders import load_preprocessed
from bandit_lib.data.snapshots import load_snapshot_manifest, sha256_file

_REQUIRED_MEMBERS = {
    "interaction_users.npy",
    "interaction_items.npy",
    "interaction_rewards.npy",
    "user_features.npy",
    "item_features.npy",
    "train_mask.npy",
    "meta.json",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes release root: {relative}") from exc
    return path


def validate_release(
    root: Path,
    *,
    check_zip_crc: bool = True,
    check_arena: bool = False,
) -> dict:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest, _ = load_snapshot_manifest(str(manifest_path))
    entries = manifest.get("snapshots")
    _require(manifest.get("schema_version") == 1, "unsupported manifest schema")
    _require(isinstance(entries, list) and entries, "manifest contains no snapshots")
    ids = [entry["id"] for entry in entries]
    _require(len(ids) == len(set(ids)), "manifest contains duplicate snapshot ids")
    _require(ids == sorted(ids), "manifest snapshots are not deterministically sorted")

    archive_files = set((root / "archives").glob("*.zip"))
    snapshot_dirs = {path for path in (root / "snapshots").iterdir() if path.is_dir()}
    checked_archives = set()
    checked_snapshots = set()
    summaries = []
    started = time.perf_counter()
    arena_loader = None
    if check_arena:
        from bandit_docker_eval.data.loaders import load_preprocessed as arena_loader

    for entry in entries:
        snapshot_id = str(entry["id"])
        archive = _child(root, str(entry["archive"]))
        snapshot = _child(root, f"snapshots/{snapshot_id}")
        _require(archive.is_file(), f"missing archive: {archive}")
        _require(snapshot.is_dir(), f"missing snapshot directory: {snapshot}")
        _require(archive.stat().st_size == entry["archive_bytes"], f"size mismatch: {archive}")
        _require(sha256_file(archive) == entry["sha256"], f"SHA-256 mismatch: {archive}")

        with zipfile.ZipFile(archive) as packed:
            members = set(packed.namelist())
            _require(_REQUIRED_MEMBERS <= members, f"incomplete archive: {archive}")
            if check_zip_crc:
                _require(packed.testzip() is None, f"ZIP CRC failure: {archive}")

        bundle = load_preprocessed(str(snapshot), mode="linear")
        rewards = bundle.interactions[:, 2]
        _require(bundle.n_users == entry["n_users"], f"user count mismatch: {snapshot_id}")
        _require(bundle.n_items == entry["n_items"], f"item count mismatch: {snapshot_id}")
        _require(
            bundle.interactions.shape[0] == entry["n_interactions"],
            f"interaction count mismatch: {snapshot_id}",
        )
        _require(bundle.item_dim == entry["feature_dim"], f"feature dim mismatch: {snapshot_id}")
        _require(np.isfinite(bundle.user_features).all(), f"non-finite user features: {snapshot_id}")
        _require(np.isfinite(bundle.item_features).all(), f"non-finite item features: {snapshot_id}")
        _require(np.isfinite(rewards).all(), f"non-finite rewards: {snapshot_id}")
        _require(np.all((rewards >= 0.0) & (rewards <= 1.0)), f"reward outside [0,1]: {snapshot_id}")
        if entry["feedback_type"] == "binary":
            _require(np.isin(rewards, (0.0, 1.0)).all(), f"non-binary reward: {snapshot_id}")
        if arena_loader is not None:
            arena = arena_loader(str(snapshot), mode="linear")
            _require(
                np.array_equal(arena.interactions, bundle.interactions),
                f"Arena interaction mismatch: {snapshot_id}",
            )
            _require(
                np.array_equal(arena.user_features, bundle.user_features),
                f"Arena user-feature mismatch: {snapshot_id}",
            )
            _require(
                np.array_equal(arena.item_features, bundle.item_features),
                f"Arena item-feature mismatch: {snapshot_id}",
            )

        summaries.append(
            {
                "id": snapshot_id,
                "n_users": bundle.n_users,
                "n_items": bundle.n_items,
                "n_interactions": int(bundle.interactions.shape[0]),
                "reward_min": float(rewards.min()),
                "reward_max": float(rewards.max()),
                "archive_bytes": archive.stat().st_size,
            }
        )
        checked_archives.add(archive)
        checked_snapshots.add(snapshot)
        if arena_loader is not None:
            del arena
        del bundle, rewards
        gc.collect()

    _require(checked_archives == archive_files, "release contains unlisted ZIP archives")
    _require(checked_snapshots == snapshot_dirs, "release contains unlisted snapshot directories")
    return {
        "status": "passed",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_root": str(root),
        "manifest_sha256": sha256_file(manifest_path),
        "snapshot_count": len(entries),
        "archive_bytes": sum(item["archive_bytes"] for item in summaries),
        "zip_crc_checked": check_zip_crc,
        "arena_loader_checked": check_arena,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "snapshots": summaries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-zip-crc", action="store_true")
    parser.add_argument("--check-arena", action="store_true")
    args = parser.parse_args(argv)
    output = args.output or args.root / "validation.json"
    report = validate_release(
        args.root,
        check_zip_crc=not args.skip_zip_crc,
        check_arena=args.check_arena,
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Validated {report['snapshot_count']} snapshots in "
        f"{report['elapsed_seconds']:.3f}s; report: {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
