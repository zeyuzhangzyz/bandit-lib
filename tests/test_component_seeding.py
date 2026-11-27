import tempfile
from pathlib import Path

import numpy as np
import pytest
from bandit_docker_eval.core.seeding import derive_component_seeds as derive_arena_seeds

from bandit_lib import (
    AgentSpec,
    EnvSpec,
    ExperimentConfig,
    InteractionSpec,
    ScheduleSpec,
)
from bandit_lib.core.seeding import (
    SEED_DERIVATION_SCHEMA_VERSION,
    derive_component_seed,
    derive_component_seeds,
)
from bandit_lib.envs.arrival import UniformArrival
from bandit_lib.envs.synthetic import SyntheticLinearEnv
from bandit_lib.experiment.config import ExperimentResult
from bandit_lib.experiment.runner import ExperimentRunner

COMPONENTS = ("environment", "arrival", "agent", "schedule")


def _observed_users(env, count):
    users = []
    for _ in range(count):
        users.append(env.get_context().user_id)
        env.step(0)
    return users


def test_component_seed_derivation_is_stable_keyed_and_shared_with_arena():
    expected = {
        "environment": 4221188282,
        "arrival": 4133686595,
        "agent": 3660638465,
        "schedule": 816673832,
    }

    assert derive_component_seeds(42, COMPONENTS) == expected
    assert derive_component_seeds(42, reversed(COMPONENTS)) == {
        key: expected[key] for key in reversed(COMPONENTS)
    }
    assert derive_arena_seeds(42, COMPONENTS) == expected
    assert len(set(expected.values())) == len(expected)
    assert all(0 <= value < 2**32 for value in expected.values())


@pytest.mark.parametrize("root_seed", [True, 1.5, "1"])
def test_component_seed_derivation_rejects_non_integer_roots(root_seed):
    with pytest.raises(TypeError, match="root_seed"):
        derive_component_seed(root_seed, "agent")


def test_component_seed_derivation_rejects_invalid_keys():
    with pytest.raises(ValueError, match="non-empty"):
        derive_component_seed(1, "")
    with pytest.raises(ValueError, match="unique"):
        derive_component_seeds(1, ["agent", "agent"])


def test_direct_environment_keeps_historical_arrival_seed_fallback():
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


def test_runner_uses_same_component_plan_for_each_agent_and_persists_it():
    config = ExperimentConfig(
        agents=[AgentSpec("egreedy"), AgentSpec("linucb")],
        env=EnvSpec("synthetic", {"n_users": 3}, n_arms=4, dim=3),
        n_steps=3,
        seeds=[42],
        metrics=["reward"],
        plot=False,
        verbose=False,
    )

    result = ExperimentRunner(config).run()
    expected = {
        "schema_version": SEED_DERIVATION_SCHEMA_VERSION,
        "root_seed": 42,
        **derive_component_seeds(42, COMPONENTS),
    }

    assert len(result.runs) == 2
    assert all(run.success for run in result.runs)
    assert all(run.component_seeds == expected for run in result.runs)
    assert all(run["component_seeds"] == expected for run in result.to_dict()["runs"])

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        result.save(path)
        restored = ExperimentResult.load(path)
    assert [run.component_seeds for run in restored.runs] == [expected, expected]


def test_runner_preserves_explicit_component_seed_overrides():
    config = ExperimentConfig(
        agents=[AgentSpec("egreedy", {"seed": 103})],
        env=EnvSpec(
            "synthetic",
            {"n_users": 3, "seed": 101, "arrival_seed": 102},
            n_arms=4,
            dim=3,
        ),
        n_steps=1,
        seeds=[7],
        metrics=["reward"],
        plot=False,
        verbose=False,
        interaction=InteractionSpec(
            schedule=ScheduleSpec("all_tasks", seed=104),
            n_rounds=1,
        ),
    )

    run = ExperimentRunner(config).run().runs[0]

    assert run.success, run.error
    assert run.component_seeds["root_seed"] == 7
    assert run.component_seeds["environment"] == 101
    assert run.component_seeds["arrival"] == 102
    assert run.component_seeds["agent"] == 103
    assert run.component_seeds["schedule"] == 104
