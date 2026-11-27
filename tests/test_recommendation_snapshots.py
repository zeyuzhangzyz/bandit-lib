from __future__ import annotations

import csv
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from bandit_docker_eval.data.loaders import load_preprocessed as load_arena_preprocessed
from scripts.prepare_recommendation_snapshots import (
    RawInteractions,
    build_dataset,
    parse_kuairec,
    parse_movielens,
)
from scripts.prepare_recommendation_snapshots import (
    main as prepare_snapshots,
)
from scripts.validate_recommendation_snapshots import validate_release

from bandit_lib.data.loaders import DataBundle, load_preprocessed
from bandit_lib.data.recommendation import prepare_recommendation_data
from bandit_lib.data.snapshots import (
    fetch_snapshot,
    package_snapshot,
    select_snapshot_entry,
    write_preprocessed_snapshot,
    write_snapshot_manifest,
)


def _bundle(n_users: int = 10, n_items: int = 6) -> DataBundle:
    users = np.repeat(np.arange(n_users), n_items)
    items = np.tile(np.arange(n_items), n_users)
    rewards = ((users + items) % 5) / 4.0
    timestamps = users * 100 + items
    prepared = prepare_recommendation_data(
        users,
        items,
        rewards,
        timestamps=timestamps,
        dim=4,
        train_ratio=0.8,
        min_user_interactions=1,
        min_item_interactions=1,
        seed=7,
    )
    return DataBundle(
        user_features=prepared.user_features,
        item_features=prepared.item_features,
        interactions=prepared.interactions,
        name="tiny",
        meta={
            "dataset": "tiny",
            "variant": "default",
            "feedback_type": "continuous",
            "reward_transform": "fixture",
            "train_ratio": 0.8,
            "train_mask": prepared.train_mask,
            "interaction_timestamps": prepared.timestamps,
        },
    )


def test_columnar_snapshot_round_trips_through_library_and_arena(tmp_path):
    bundle = _bundle()
    snapshot_dir = tmp_path / "snapshot"

    meta = write_preprocessed_snapshot(bundle, snapshot_dir)
    library = load_preprocessed(str(snapshot_dir), mode="linear")
    arena = load_arena_preprocessed(str(snapshot_dir), mode="linear")

    assert meta["storage_layout"] == "columnar_npy_v1"
    assert not (snapshot_dir / "interactions.npy").exists()
    assert (snapshot_dir / "interaction_users.npy").stat().st_size < bundle.interactions.nbytes
    np.testing.assert_allclose(library.interactions, bundle.interactions, atol=1e-7)
    np.testing.assert_allclose(arena.interactions, library.interactions)
    np.testing.assert_array_equal(
        arena.meta["interaction_timestamps"], bundle.meta["interaction_timestamps"]
    )
    np.testing.assert_array_equal(library.meta["train_mask"], bundle.meta["train_mask"])


def test_snapshot_release_validator_checks_archive_and_loader(tmp_path):
    root = tmp_path / "published"
    snapshot = root / "snapshots" / "tiny"
    archive = root / "archives" / "tiny.zip"
    bundle = _bundle()
    write_preprocessed_snapshot(bundle, snapshot)
    packed = package_snapshot(snapshot, archive)
    write_snapshot_manifest(
        [
            {
                "id": "tiny",
                "dataset": "tiny",
                "variant": "fixture",
                "feedback_type": "continuous",
                "requested_user_tier": bundle.n_users,
                "n_users": bundle.n_users,
                "n_items": bundle.n_items,
                "n_interactions": int(bundle.interactions.shape[0]),
                "feature_dim": bundle.item_dim,
                "archive": "archives/tiny.zip",
                "archive_bytes": packed["archive_bytes"],
                "sha256": packed["sha256"],
            }
        ],
        root / "manifest.json",
    )

    report = validate_release(root, check_arena=True)

    assert report["status"] == "passed"
    assert report["snapshot_count"] == 1
    assert report["arena_loader_checked"] is True
    assert report["snapshots"][0]["reward_min"] == pytest.approx(0.0)


def test_ceiling_tier_selection_uses_the_next_larger_snapshot():
    manifest = {
        "snapshots": [
            {
                "id": f"movie-u{users}",
                "dataset": "movielens",
                "variant": "ml-32m",
                "feedback_type": "continuous",
                "n_users": users,
                "archive": f"u{users}.zip",
            }
            for users in (1_000, 10_000, 100_000)
        ]
    }

    assert select_snapshot_entry(
        manifest,
        dataset="movielens",
        variant="ml-32m",
        requested_users=5_000,
    )["n_users"] == 10_000
    assert select_snapshot_entry(
        manifest,
        dataset="movielens",
        variant="ml-32m",
        requested_users=50_000,
    )["n_users"] == 100_000
    with pytest.raises(ValueError, match="largest matching snapshot"):
        select_snapshot_entry(
            manifest,
            dataset="movielens",
            variant="ml-32m",
            requested_users=100_001,
        )


def test_fetch_local_manifest_downloads_ceiling_and_materializes_exact_users(tmp_path):
    publish_root = tmp_path / "published"
    snapshot_dir = publish_root / "source"
    archive_path = publish_root / "archives" / "tiny-u10.zip"
    meta = write_preprocessed_snapshot(_bundle(), snapshot_dir)
    archive = package_snapshot(snapshot_dir, archive_path)
    entry = {
        "id": "tiny-u10",
        "dataset": "tiny",
        "variant": "default",
        "feedback_type": "continuous",
        "n_users": 10,
        "n_items": meta["n_items"],
        "n_interactions": meta["n_interactions"],
        "archive": "archives/tiny-u10.zip",
        "sha256": archive["sha256"],
    }
    manifest_path = publish_root / "manifest.json"
    write_snapshot_manifest([entry], manifest_path)

    output, selected = fetch_snapshot(
        str(manifest_path),
        dataset="tiny",
        variant="default",
        requested_users=5,
        output_root=tmp_path / "downloads",
        seed=13,
    )
    derived = load_preprocessed(str(output), mode="linear")

    assert selected["id"] == "tiny-u10"
    assert derived.n_users == 5
    assert derived.meta["sampling_strategy"] == "uniform"
    assert derived.meta["sampling_seed"] == 13
    assert derived.meta["requested_users"] == 5
    assert np.all(np.isfinite(derived.user_features))
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["schema_version"] == 1


def test_raw_snapshot_builder_emits_fixed_tiers_and_one_dataset_ceiling(tmp_path):
    n_users, n_items = 7, 4
    users = np.repeat(np.arange(n_users), n_items)
    items = np.tile(np.arange(n_items), n_users)
    source = tmp_path / "raw.csv"
    source.write_text("fixture\n", encoding="utf-8")
    raw = RawInteractions(
        dataset="movielens",
        variant="fixture",
        source_path=source,
        source_member=None,
        user_ids=users,
        item_ids=items,
        native_rewards=(((users + items) % 10) / 2.0 + 0.5).astype(float),
        timestamps=(users * 10 + items).astype(float),
        native_label="rating",
    )
    args = SimpleNamespace(
        output=tmp_path / "published",
        user_tiers=(3, 5, 10),
        feedback_types=("continuous",),
        k_core=1,
        candidate_user_multiplier=1.2,
        skip_source_hash=True,
        dim=3,
        train_ratio=0.75,
        seed=9,
        positive_rating_threshold=4.0,
        watch_ratio_cap=2.0,
        binary_watch_ratio_threshold=2.0,
    )
    entries = []

    build_dataset(raw, args, entries)

    assert [entry["n_users"] for entry in entries] == [3, 5, 7]
    assert [entry["requested_user_tier"] for entry in entries] == [3, 5, 10]
    assert all((args.output / entry["archive"]).is_file() for entry in entries)
    smallest = load_preprocessed(
        str(args.output / "snapshots" / "movielens__fixture__continuous__u3"),
        mode="linear",
    )
    assert smallest.interactions[:, 2].min() == pytest.approx(0.0)
    assert smallest.interactions[:, 2].max() <= 1.0
    assert smallest.meta["reward_transform"] == "rating_0p5_5_to_0_1"


def test_prepare_script_builds_manifest_and_provenance_from_raw_lastfm(tmp_path):
    raw_root = tmp_path / "raw"
    lastfm = raw_root / "lastfm"
    lastfm.mkdir(parents=True)
    lines = ["userID\tartistID\tweight"]
    for user in range(12):
        for artist in range(4):
            lines.append(f"{user}\t{artist}\t{user + artist + 1}")
    (lastfm / "user_artists.dat").write_text("\n".join(lines), encoding="utf-8")
    output = tmp_path / "published"

    assert (
        prepare_snapshots(
            [
                "--raw-root",
                str(raw_root),
                "--output",
                str(output),
                "--datasets",
                "lastfm",
                "--user-tiers",
                "3",
                "10",
                "100",
                "--feedback-types",
                "continuous",
                "binary",
                "--k-core",
                "1",
                "--dim",
                "3",
                "--skip-source-hash",
            ]
        )
        == 0
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert len(manifest["snapshots"]) == 6
    assert sorted({entry["n_users"] for entry in manifest["snapshots"]}) == [3, 10, 12]
    assert {entry["feedback_type"] for entry in manifest["snapshots"]} == {
        "continuous",
        "binary",
    }
    assert "task_type=cpu_only" in (output / "provenance.txt").read_text(encoding="utf-8")


def test_chunked_movielens_and_zipped_kuairec_raw_parsers(tmp_path):
    pytest.importorskip("pandas")
    movielens_dir = tmp_path / "ml-32m"
    movielens_dir.mkdir()
    with open(movielens_dir / "ratings.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["userId", "movieId", "rating", "timestamp"]
        )
        writer.writeheader()
        for user in range(6):
            for item in range(4):
                writer.writerow(
                    {
                        "userId": user,
                        "movieId": item,
                        "rating": (user + item) % 5 + 1,
                        "timestamp": user * 10 + item,
                    }
                )

    kuairec_archive = tmp_path / "KuaiRec.zip"
    rows = ["user_id,video_id,timestamp,watch_ratio"]
    rows.extend(
        f"{user},{item},{user * 10 + item},{(item + 1) / 2}"
        for user in range(6)
        for item in range(4)
    )
    with zipfile.ZipFile(kuairec_archive, "w") as archive:
        archive.writestr("KuaiRec 2.0/data/big_matrix.csv", "\n".join(rows))

    movielens = parse_movielens(tmp_path, max_users=4, chunksize=5)
    kuairec = parse_kuairec(
        tmp_path,
        max_users=4,
        chunksize=5,
        kuairec_matrix="big",
    )

    assert np.unique(movielens.user_ids).size == 4
    assert movielens.user_ids.size == 16
    assert movielens.timestamps is not None
    assert np.unique(kuairec.user_ids).size == 4
    assert kuairec.user_ids.size == 16
    assert kuairec.source_member == "KuaiRec 2.0/data/big_matrix.csv"
