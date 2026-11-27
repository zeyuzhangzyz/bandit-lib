import numpy as np

from bandit_docker_eval.core.seeding import (
    SEED_DERIVATION_SCHEMA_VERSION,
    derive_component_seeds,
)
from bandit_docker_eval.envs.arrival import UniformArrival
from bandit_docker_eval.envs.synthetic import SyntheticLinearEnv
from bandit_docker_eval.runtime import run_evaluation

COMPONENTS = ("environment", "arrival", "agent", "schedule", "replay_source")


def _observed_users(env, count):
    users = []
    for _ in range(count):
        users.append(env.get_context().user_id)
        env.step(0)
    return users


def _small_run(**overrides):
    kwargs = {
        "dataset": "synthetic",
        "agents": ["linucb"],
        "n_steps": 2,
        "n_runs": 1,
        "seeds": [42],
        "n_arms": 4,
        "perspectives": ["reward"],
        "search_preprocessed": False,
        "fallback_data_dir": None,
        "log_to_stderr": False,
        "_include_run_records": True,
    }
    kwargs.update(overrides)
    return run_evaluation(**kwargs)


def test_arena_environment_keeps_historical_arrival_seed_fallback():
    legacy = SyntheticLinearEnv(n_arms=3, dim=2, n_users=7, noise_std=0.0, seed=11)
    split = SyntheticLinearEnv(
        n_arms=3,
        dim=2,
        n_users=7,
        noise_std=0.0,
        seed=11,
        arrival_seed=29,
    )
    historical_arrival = UniformArrival(n_users=7, seed=11)
    split_arrival = UniformArrival(n_users=7, seed=29)

    assert _observed_users(legacy, 32) == [
        historical_arrival.next_user() for _ in range(32)
    ]
    assert _observed_users(split, 32) == [
        split_arrival.next_user() for _ in range(32)
    ]
    np.testing.assert_array_equal(
        legacy.get_ground_truth()["theta_initial"],
        split.get_ground_truth()["theta_initial"],
    )


def test_arena_records_same_keyed_plan_for_each_agent():
    report = _small_run(agents=["linucb", "ucb1"])
    expected = {
        "schema_version": SEED_DERIVATION_SCHEMA_VERSION,
        "root_seed": 42,
        **derive_component_seeds(42, COMPONENTS),
    }

    plans = report["meta"]["component_seeds"]
    assert plans["schema_version"] == SEED_DERIVATION_SCHEMA_VERSION
    assert plans["per_agent"] == {"linucb": [expected], "ucb1": [expected]}
    assert report["meta"]["stream_digests"]["pairing_verified"] is True
    assert report["_run_records"]["linucb"][0]["component_seeds"] == expected
    assert report["_run_records"]["ucb1"][0]["component_seeds"] == expected


def test_arena_preserves_explicit_environment_agent_and_task_schedule_seeds():
    report = _small_run(
        seeds=[7],
        environment_params={"seed": 101, "arrival_seed": 102},
        agent_params={"linucb": {"seed": 103}},
        mode="task_set",
        task_schedule_name="sequential",
        task_schedule_seed=104,
        task_set_n_rounds=1,
    )

    plan = report["meta"]["component_seeds"]["per_agent"]["linucb"][0]
    assert plan["root_seed"] == 7
    assert plan["environment"] == 101
    assert plan["arrival"] == 102
    assert plan["agent"] == 103
    assert plan["schedule"] == 104


def test_arena_preserves_explicit_round_participation_seed():
    report = _small_run(
        seeds=[7],
        mode="round",
        participation_name="bernoulli_uniform",
        participation_params={"p": 1.0, "seed": 105},
    )

    plan = report["meta"]["component_seeds"]["per_agent"]["linucb"][0]
    assert plan["schedule"] == 105
