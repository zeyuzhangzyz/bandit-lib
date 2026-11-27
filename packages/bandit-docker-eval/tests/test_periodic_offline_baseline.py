from __future__ import annotations

import math

import pytest

from bandit_docker_eval import list_agents
from bandit_docker_eval.runtime import run_evaluation


@pytest.mark.parametrize(
    ("mode", "expected_interactions"),
    [("step", 4.0), ("round", 8.0), ("task_set", 8.0)],
)
def test_periodic_offline_runs_in_all_online_evaluation_loops(
    mode: str,
    expected_interactions: float,
) -> None:
    kwargs = {}
    if mode == "round":
        kwargs.update(
            participation_name="bernoulli_uniform",
            participation_params={"p": 1.0},
            feedback_policy={
                "delivery": {"kind": "periodic", "period": 2},
                "observation": "all",
            },
        )
    elif mode == "task_set":
        kwargs.update(
            task_schedule_name="all_tasks",
            task_set_n_rounds=4,
            require_native_batch=True,
        )

    report = run_evaluation(
        dataset="synthetic",
        agents=["periodic_offline"],
        n_steps=4,
        n_runs=1,
        n_arms=2,
        n_users=2,
        n_items=4,
        dim=2,
        dataset_params={
            "n_users": 2,
            "n_items": 4,
            "dim": 2,
            "n_clusters": 2,
            "seed": 0,
        },
        perspectives=["reward", "regret"],
        mode=mode,
        environment_name="mab",
        environment_params={
            "reward_distribution": "deterministic",
            "arm_mean_scope": "per_user",
            "arm_means": [[0.2, 0.8], [0.7, 0.1]],
        },
        agent_params={"periodic_offline": {"update_interval": 2}},
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
        **kwargs,
    )

    assert "periodic_offline" in list_agents()
    assert report["failures"] == {}
    result = report["results"]["periodic_offline"]
    assert math.isfinite(result["avg_reward"]["mean"])
    diagnostics = result["agent_diagnostics"]
    assert diagnostics["feedback_seen"]["mean"] == expected_interactions
    assert diagnostics["offline_refits"]["mean"] >= 1.0

    if mode == "round":
        assert result["round_meta"]["total_interactions"]["mean"] == expected_interactions
        assert result["round_meta"]["feedback_pending_end"]["mean"] == 0.0
        assert diagnostics["offline_refits"]["mean"] == 2.0
    elif mode == "task_set":
        assert result["task_set_meta"]["total_interactions"]["mean"] == expected_interactions
        assert result["task_set_meta"]["feedback_api"] == "update_batch"
