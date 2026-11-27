import csv
import json

import numpy as np

from bandit_docker_eval import (
    BenchmarkConfig,
    register_dataset,
    unregister_dataset,
    validate_config,
)
from bandit_docker_eval.core.types import TaskSet
from bandit_docker_eval.data.loaders import DataBundle, load_lastfm_2k
from bandit_docker_eval.envs.real_data import RealDataEnv
from bandit_docker_eval.runtime import load_benchmark_dataset, run_evaluation


def _write_lastfm_fixture(root):
    data_dir = root / "lastfm"
    data_dir.mkdir()
    rows = ["userID\tartistID\tweight"]
    for user in (10, 20, 30, 40):
        for offset, artist in enumerate((101, 202, 303, 404), start=1):
            rows.append(f"{user}\t{artist}\t{user + offset}")
    (data_dir / "user_artists.dat").write_text("\n".join(rows), encoding="utf-8")


def _write_general_recsys_fixtures(root):
    amazon_dir = root / "amazon_reviews_2023"
    amazon_dir.mkdir()
    with open(amazon_dir / "All_Beauty.jsonl", "w", encoding="utf-8") as stream:
        for user in range(4):
            for item in range(4):
                stream.write(
                    json.dumps(
                        {
                            "user_id": f"u{user}",
                            "parent_asin": f"i{item}",
                            "rating": float((user + item) % 5 + 1),
                            "timestamp": user * 10 + item,
                        }
                    )
                    + "\n"
                )

    kuairec_dir = root / "KuaiRec" / "data"
    kuairec_dir.mkdir(parents=True)
    with open(kuairec_dir / "small_matrix.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["user_id", "video_id", "timestamp", "watch_ratio"],
        )
        writer.writeheader()
        for user in range(4):
            for item in range(4):
                writer.writerow(
                    {
                        "user_id": user,
                        "video_id": item,
                        "timestamp": user * 10 + item,
                        "watch_ratio": (item + 1) / 2,
                    }
                )


def _tiny_clustered_dataset(**kwargs):
    n_users = int(kwargs.get("n_users", 6))
    n_items = int(kwargs.get("n_items", 18))
    dim = int(kwargs.get("dim", 3))
    return DataBundle(
        user_features=np.ones((n_users, dim)),
        item_features=np.ones((n_items, dim)),
        interactions=np.zeros((0, 3)),
        name="tiny_clustered",
        meta={
            "env_type": "clustering",
            "n_clusters": 2,
            "env_params": {"n_clusters": 2, "total_arms": n_items, "noise_std": 0.0},
        },
    )


def test_custom_dataset_registry_passes_preflight_and_runs():
    register_dataset("tiny_clustered", _tiny_clustered_dataset)
    try:
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": {"tiny_clustered": {"params": {"n_users": 6, "n_items": 18}}},
                "agents": {"linucb_ind": {"n_users": 6}},
                "eval": {"n_steps": 5, "n_runs": 1, "n_arms": 3, "dim": 3},
                "docker": {"enabled": False},
            }
        )
        checks = validate_config(cfg, smoke_test=False)
        failed = [c for c in checks if not c.passed]
        assert not failed

        report = run_evaluation(
            dataset="tiny_clustered",
            agents=["linucb_ind"],
            n_steps=5,
            n_runs=1,
            n_arms=3,
            dim=3,
            agent_params={"linucb_ind": {"n_users": 6}},
            perspectives=["regret"],
            log_to_stderr=False,
        )
        assert report["meta"]["completed_runs"]["linucb_ind"] == 1
        assert "cumulative_regret" in report["results"]["linucb_ind"]
    finally:
        unregister_dataset("tiny_clustered")


def test_synthetic_loader_preserves_env_params():
    data = load_benchmark_dataset(
        "synthetic",
        dataset_params={"n_users": 7, "n_items": 19, "dim": 4, "n_clusters": 3, "noise_std": 0.25},
    )
    assert data.meta["env_type"] == "clustering"
    assert data.meta["env_params"]["n_clusters"] == 3
    assert data.meta["env_params"]["total_arms"] == 19
    assert data.meta["env_params"]["noise_std"] == 0.25


def test_lastfm_raw_loader_is_wired_into_benchmark_runtime(tmp_path):
    _write_lastfm_fixture(tmp_path)

    direct = load_lastfm_2k(str(tmp_path), dim=3, train_ratio=0.75, k_core=2, seed=9)
    runtime = load_benchmark_dataset(
        "lastfm",
        data_dir=str(tmp_path),
        dataset_params={"dim": 3, "train_ratio": 0.75, "k_core": 2, "seed": 9},
        log_to_stderr=False,
    )

    np.testing.assert_allclose(runtime.user_features, direct.user_features)
    np.testing.assert_allclose(runtime.item_features, direct.item_features)
    np.testing.assert_array_equal(runtime.interactions, direct.interactions)
    assert runtime.interaction_split == "explicit_train_evaluation"
    assert runtime.training_interactions.shape[0] == 12
    assert runtime.evaluation_interactions.shape[0] == 4

    env = RealDataEnv(runtime, n_arms=3, reward_mode="lookup", seed=9)
    env.reset()
    batch = env.prepare_task_set(TaskSet((0, 1, 2)))
    outcomes = env.resolve_task_set(batch, [0, 1, 2])
    assert len(outcomes) == 3
    assert all(np.isfinite(result.reward) for result in outcomes)
    assert all(result.opt_reward >= result.reward - 1e-12 for result in outcomes)


def test_amazon_and_kuairec_raw_loaders_are_wired_into_runtime(tmp_path):
    _write_general_recsys_fixtures(tmp_path)
    params = {"dim": 3, "train_ratio": 0.75, "k_core": 2, "seed": 11}

    amazon = load_benchmark_dataset(
        "amazon_reviews_2023",
        data_dir=str(tmp_path),
        dataset_params={**params, "feedback_type": "binary"},
        log_to_stderr=False,
    )
    kuairec = load_benchmark_dataset(
        "kuairec",
        data_dir=str(tmp_path),
        dataset_params=params,
        log_to_stderr=False,
    )

    assert amazon.interaction_split == "explicit_train_evaluation"
    assert amazon.meta["feedback_type"] == "binary"
    assert kuairec.meta["matrix"] == "small"
    env = RealDataEnv(kuairec, n_arms=1, feedback_type="matrix", seed=11)
    env.reset()
    outcomes = env.resolve_task_set(
        env.prepare_task_set(TaskSet((0, 1, 2, 3))),
        [0, 0, 0, 0],
    )
    assert len(outcomes) == 4
    assert all(result.info["feedback_type"] == "matrix" for result in outcomes)


def test_dataset_module_can_be_loaded_from_module_path(tmp_path):
    module_path = tmp_path / "external_dataset_module.py"
    module_path.write_text(
        """
import numpy as np

from bandit_docker_eval import register_dataset
from bandit_docker_eval.data import DataBundle


@register_dataset("external_cluster")
def load_external_cluster(**kwargs):
    n_users = int(kwargs.get("n_users", 4))
    n_items = int(kwargs.get("n_items", 12))
    dim = int(kwargs.get("dim", 3))
    return DataBundle(
        user_features=np.ones((n_users, dim)),
        item_features=np.ones((n_items, dim)),
        interactions=np.zeros((0, 3)),
        name="external_cluster",
        meta={
            "env_type": "clustering",
            "n_clusters": 2,
            "env_params": {"n_clusters": 2, "total_arms": n_items, "noise_std": 0.0},
        },
    )
""",
        encoding="utf-8",
    )

    try:
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": {"external_cluster": {"params": {"n_users": 4, "n_items": 12}}},
                "agents": {"linucb_ind": {"n_users": 4}},
                "eval": {"n_steps": 5, "n_runs": 1, "n_arms": 3, "dim": 3},
                "dataset_modules": ["external_dataset_module"],
                "module_paths": [str(tmp_path)],
                "docker": {"enabled": False},
            }
        )
        failed = [c for c in validate_config(cfg, smoke_test=False) if not c.passed]
        assert not failed
    finally:
        unregister_dataset("external_cluster")
