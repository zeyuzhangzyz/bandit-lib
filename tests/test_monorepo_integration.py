"""Integration checks across the two packages in the monorepo."""

import csv
import gzip
import json

import numpy as np
from bandit_docker_eval import list_agents
from bandit_docker_eval.data import (
    load_amazon_reviews_2023 as load_arena_amazon,
)
from bandit_docker_eval.data import (
    load_kuairec as load_arena_kuairec,
)
from bandit_docker_eval.data import (
    load_lastfm_2k as load_arena_lastfm,
)
from bandit_docker_eval.metrics import TaskSetEvaluator

from bandit_lib.agents import AGENT_TABLE
from bandit_lib.data import (
    load_amazon_reviews_2023 as load_library_amazon,
)
from bandit_lib.data import (
    load_kuairec as load_library_kuairec,
)
from bandit_lib.data import (
    load_lastfm_2k as load_library_lastfm,
)
from bandit_lib.envs.clustering import ClusteringBanditEnv
from bandit_lib.envs.participation import AllTasks


def test_eval_arena_autoloads_library_agents_and_runs_native_task_sets():
    assert "linucb" in list_agents()

    env = ClusteringBanditEnv(
        n_arms=3,
        dim=4,
        n_users=2,
        n_clusters=1,
        total_arms=6,
        noise_std=0.0,
        seed=7,
    )
    agent = AGENT_TABLE["linucb"](n_arms=3, dim=4, alpha=0.5)
    schedule = AllTasks(n_tasks=2, seed=7)

    result = TaskSetEvaluator(
        env,
        agent,
        schedule,
        require_native_batch=True,
    ).run(2)

    meta = result["task_set_meta"]
    assert meta["execution_path"] == "native_batch"
    assert meta["native_task_set_environment"] is True
    assert meta["downgrade"] is False
    assert meta["n_rounds_completed"] == 2
    assert meta["total_interactions"] == 4


def test_lastfm_preparation_has_cross_package_parity(tmp_path):
    data_dir = tmp_path / "lastfm"
    data_dir.mkdir()
    rows = ["userID\tartistID\tweight"]
    for user in (1, 2, 3):
        for artist in (10, 20, 30):
            rows.append(f"{user}\t{artist}\t{user * artist}")
    (data_dir / "user_artists.dat").write_text("\n".join(rows), encoding="utf-8")

    kwargs = {"dim": 2, "train_ratio": 0.67, "k_core": 2, "seed": 5}
    library = load_library_lastfm(str(data_dir), **kwargs)
    arena = load_arena_lastfm(str(data_dir), **kwargs)

    np.testing.assert_array_equal(library.interactions, arena.interactions)
    np.testing.assert_array_equal(library.meta["train_mask"], arena.meta["train_mask"])
    np.testing.assert_allclose(library.user_features, arena.user_features)
    np.testing.assert_allclose(library.item_features, arena.item_features)


def test_amazon_and_kuairec_loaders_have_cross_package_parity(tmp_path):
    amazon_dir = tmp_path / "amazon_reviews_2023"
    amazon_dir.mkdir()
    with gzip.open(amazon_dir / "All_Beauty.jsonl.gz", "wt", encoding="utf-8") as stream:
        for user in range(3):
            for item in range(3):
                stream.write(
                    json.dumps(
                        {
                            "user_id": f"u{user}",
                            "parent_asin": f"i{item}",
                            "asin": f"v{item}",
                            "rating": float(user + item + 1),
                            "sort_timestamp": user * 10 + item,
                        }
                    )
                    + "\n"
                )

    kuairec_dir = tmp_path / "KuaiRec" / "data"
    kuairec_dir.mkdir(parents=True)
    with open(kuairec_dir / "small_matrix.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["user_id", "video_id", "timestamp", "watch_ratio"],
        )
        writer.writeheader()
        for user in range(3):
            for item in range(3):
                writer.writerow(
                    {
                        "user_id": user,
                        "video_id": item,
                        "timestamp": user * 10 + item,
                        "watch_ratio": (item + 1) / 2,
                    }
                )

    kwargs = {"dim": 2, "train_ratio": 0.67, "k_core": 2, "seed": 7}
    pairs = (
        (load_library_amazon(str(tmp_path), **kwargs), load_arena_amazon(str(tmp_path), **kwargs)),
        (load_library_kuairec(str(tmp_path), **kwargs), load_arena_kuairec(str(tmp_path), **kwargs)),
    )
    for library, arena in pairs:
        np.testing.assert_array_equal(library.interactions, arena.interactions)
        np.testing.assert_array_equal(library.meta["train_mask"], arena.meta["train_mask"])
        np.testing.assert_allclose(library.user_features, arena.user_features)
        np.testing.assert_allclose(library.item_features, arena.item_features)
