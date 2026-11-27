from __future__ import annotations

import csv
import gzip
import json

import numpy as np
from scripts.prepare_raw_datasets import factorize_train_only

from bandit_lib.dashboard.app import _bundle_cache, _get_or_build_bundle
from bandit_lib.data import (
    load_amazon_reviews_2023,
    load_kuairec,
    load_lastfm_2k,
    prepare_recommendation_data,
)
from bandit_lib.envs.real_data import RealDataEnv


def _write_lastfm_fixture(root):
    data_dir = root / "lastfm"
    data_dir.mkdir()
    rows = ["userID\tartistID\tweight"]
    for user in (10, 20, 30, 40, 50):
        for offset, artist in enumerate((101, 202, 303, 404, 505), start=1):
            rows.append(f"{user}\t{artist}\t{user + offset}")
    (data_dir / "user_artists.dat").write_text("\n".join(rows), encoding="utf-8")


def _write_amazon_fixture(root):
    data_dir = root / "amazon_reviews_2023"
    data_dir.mkdir()
    path = data_dir / "All_Beauty.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for user in range(4):
            for item in range(4):
                stream.write(
                    json.dumps(
                        {
                            "user_id": f"user-{user}",
                            "asin": f"variant-{item}",
                            "parent_asin": f"item-{item}",
                            "rating": float((user + item) % 5 + 1),
                            "timestamp": user * 10 + item,
                        }
                    )
                    + "\n"
                )
    return path


def _write_kuairec_fixture(root):
    data_dir = root / "KuaiRec" / "data"
    data_dir.mkdir(parents=True)
    path = data_dir / "small_matrix.csv"
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["user_id", "video_id", "timestamp", "watch_ratio"],
        )
        writer.writeheader()
        ratios = [0.25, 1.0, 2.0, 2.5]
        for user in range(4):
            for item, ratio in enumerate(ratios):
                writer.writerow(
                    {
                        "user_id": user,
                        "video_id": item,
                        "timestamp": user * 10 + item,
                        "watch_ratio": ratio,
                    }
                )
    return path


def test_general_recommendation_preparation_uses_latest_event_for_evaluation():
    prepared = prepare_recommendation_data(
        user_ids=["u1", "u1", "u1", "u2", "u2", "u2"],
        item_ids=["a", "b", "c", "a", "b", "c"],
        rewards=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        timestamps=[1, 2, 3, 4, 5, 6],
        dim=2,
        train_ratio=0.8,
        min_user_interactions=2,
        min_item_interactions=2,
        seed=7,
    )

    assert prepared.split == "chronological"
    np.testing.assert_array_equal(prepared.timestamps[~prepared.train_mask], [3.0, 6.0])
    assert prepared.user_features.shape == (2, 2)
    assert prepared.item_features.shape == (3, 2)
    assert np.all(np.isfinite(prepared.user_features))
    assert np.all(np.linalg.norm(prepared.item_features, axis=1) <= 1.0 + 1e-12)


def test_lastfm_loader_supports_continuous_and_binary_feedback(tmp_path):
    _write_lastfm_fixture(tmp_path)

    continuous = load_lastfm_2k(
        str(tmp_path), dim=3, train_ratio=0.75, k_core=2, seed=11
    )
    binary = load_lastfm_2k(
        str(tmp_path / "lastfm"),
        dim=3,
        train_ratio=0.75,
        k_core=2,
        feedback_type="binary",
        seed=11,
    )

    assert continuous.name == "lastfm"
    assert continuous.n_users == 5
    assert continuous.n_items == 5
    assert continuous.interactions.shape == (25, 3)
    assert int(continuous.meta["train_mask"].sum()) == 15
    assert continuous.meta["interaction_split"] == "per_user_random"
    assert continuous.meta["feature_extractor"] == "train_only_sparse_randomized_svd"
    assert continuous.interactions[:, 2].min() == 0.0
    assert continuous.interactions[:, 2].max() == 1.0
    np.testing.assert_array_equal(binary.interactions[:, 2], np.ones(25))


def test_amazon_reviews_2023_loader_supports_gzip_continuous_and_binary(tmp_path):
    _write_amazon_fixture(tmp_path)

    continuous = load_amazon_reviews_2023(
        str(tmp_path), dim=3, train_ratio=0.75, k_core=2, seed=3
    )
    binary = load_amazon_reviews_2023(
        str(tmp_path / "amazon_reviews_2023"),
        dim=3,
        train_ratio=0.75,
        k_core=2,
        feedback_type="binary",
        positive_rating_threshold=4.0,
        seed=3,
    )

    assert continuous.name == "amazon_reviews_2023"
    assert continuous.n_users == 4
    assert continuous.n_items == 4
    assert continuous.interactions.shape == (16, 3)
    assert int(continuous.meta["train_mask"].sum()) == 12
    assert continuous.meta["interaction_split"] == "per_user_chronological"
    assert continuous.meta["item_id_field"] == "parent_asin"
    assert continuous.interactions[:, 2].min() == 0.0
    assert continuous.interactions[:, 2].max() == 1.0
    assert set(binary.interactions[:, 2]) == {0.0, 1.0}


def test_kuairec_loader_preserves_timestamps_and_bounded_reward_semantics(tmp_path):
    _write_kuairec_fixture(tmp_path)

    continuous = load_kuairec(
        str(tmp_path), dim=3, train_ratio=0.75, k_core=2, seed=5
    )
    binary = load_kuairec(
        str(tmp_path / "KuaiRec"),
        dim=3,
        train_ratio=0.75,
        k_core=2,
        feedback_type="binary",
        seed=5,
    )

    assert continuous.name == "kuairec"
    assert continuous.n_users == 4
    assert continuous.n_items == 4
    assert continuous.meta["matrix"] == "small"
    assert continuous.meta["interaction_split"] == "per_user_chronological"
    np.testing.assert_allclose(continuous.interactions[:4, 2], [0.125, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(binary.interactions[:4, 2], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(
        continuous.meta["interaction_timestamps"][~continuous.meta["train_mask"]],
        [3.0, 13.0, 23.0, 33.0],
    )


def test_web_bundle_cache_loads_amazon_and_kuairec_native_factors(tmp_path):
    _write_amazon_fixture(tmp_path)
    _write_kuairec_fixture(tmp_path)
    _bundle_cache.clear()

    amazon, amazon_cached = _get_or_build_bundle(
        "amazon_reviews_2023",
        "svd",
        3,
        17,
        str(tmp_path),
        "binary",
        2,
        "All_Beauty",
        "small",
    )
    kuairec, kuairec_cached = _get_or_build_bundle(
        "kuairec",
        "svd",
        3,
        17,
        str(tmp_path),
        "continuous",
        2,
        "All_Beauty",
        "small",
    )

    assert amazon_cached is False
    assert kuairec_cached is False
    assert amazon.meta["feedback_type"] == "binary"
    assert kuairec.meta["matrix"] == "small"


def test_lastfm_split_is_preserved_by_real_environment_and_web_loader(tmp_path):
    _write_lastfm_fixture(tmp_path)
    _bundle_cache.clear()

    bundle, cached = _get_or_build_bundle(
        "lastfm",
        "sparse_randomized_svd",
        3,
        13,
        str(tmp_path),
    )
    same_bundle, cached_again = _get_or_build_bundle(
        "lastfm",
        "sparse_randomized_svd",
        3,
        13,
        str(tmp_path),
    )
    env = RealDataEnv(bundle, n_arms=2, reward_mode="lookup", seed=13)

    assert cached is False
    assert cached_again is True
    assert same_bundle is bundle
    assert bundle.interaction_split == "explicit_train_evaluation"
    evaluation_pairs = {
        (int(row[0]), int(row[1])) for row in bundle.evaluation_interactions
    }
    assert set(env._reward_lookup) == evaluation_pairs


def test_raw_preparation_factorization_is_sparse_and_per_user():
    interactions = np.array(
        [[user, item, (user + item) / 10] for user in range(5) for item in range(5)],
        dtype=float,
    )

    remapped, users, items, train_mask = factorize_train_only(
        interactions,
        svd_dim=3,
        train_ratio=0.8,
        threshold=0.5,
        seed=17,
    )

    np.testing.assert_array_equal(remapped[:, 2], interactions[:, 2])
    assert users.shape == (5, 3)
    assert items.shape == (5, 3)
    assert int(train_mask.sum()) == 20
    for user in range(5):
        assert int(train_mask[remapped[:, 0] == user].sum()) == 4
