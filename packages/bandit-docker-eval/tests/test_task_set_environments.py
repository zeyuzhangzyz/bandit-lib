"""Native task-set protocol tests for the built-in multi-task environments."""

import numpy as np
import pytest

from bandit_docker_eval.core.env import TaskSetEnvironment
from bandit_docker_eval.core.types import TaskSet
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_docker_eval.envs.real_data import RealDataEnv


def _make_binary_env(env_cls, seed):
    common = {
        "n_arms": 1,
        "dim": 3,
        "n_users": 1,
        "total_arms": 1,
        "noise_std": 100.0,
        "reward_model": "linear",
        "reward_link": "identity",
        "feedback_type": "binary",
        "seed": seed,
    }
    if env_cls is ClusteringBanditEnv:
        common["n_clusters"] = 1
    else:
        common["n_user_clusters"] = 1
        common["n_item_clusters"] = 1
    return env_cls(**common)


def _exercise_batch(env):
    assert isinstance(env, TaskSetEnvironment)
    task_set = TaskSet((2, 0))
    batch = env.prepare_task_set(task_set)
    assert [context.task_id for context in batch.contexts] == [2, 0]
    # Agent-side mutation must not change the environment's pending outcome.
    batch.contexts[0].features.fill(np.nan)
    batch.contexts[0].meta["item_indices"][0] = -999
    results = env.resolve_task_set(batch, (0, 1))
    assert [result.info["user_id"] for result in results] == [2, 0]
    assert all(np.isfinite(result.reward) for result in results)
    with pytest.raises(RuntimeError, match="already been resolved"):
        env.resolve_task_set(batch, (0, 1))

    # Historical event-at-a-time API remains operational on the same object.
    env.reset()
    context = env.get_context()
    context.features.fill(np.nan)
    result = env.step(0)
    assert result.info["user_id"] == context.user_id
    assert np.isfinite(result.reward)

    pending = env.prepare_task_set(TaskSet((1,)))
    env.reset()
    with pytest.raises(RuntimeError, match="previous environment generation"):
        env.resolve_task_set(pending, (0,))


def test_clustering_environment_supports_native_task_sets_and_legacy_steps():
    env = ClusteringBanditEnv(
        n_arms=3,
        dim=2,
        n_users=4,
        n_clusters=2,
        total_arms=8,
        noise_std=0.0,
        seed=3,
    )
    _exercise_batch(env)


def test_heterogeneous_environment_supports_native_task_sets_and_legacy_steps():
    env = HeterogeneousItemEnv(
        n_arms=3,
        dim=2,
        n_users=4,
        n_user_clusters=2,
        n_item_clusters=2,
        total_arms=8,
        noise_std=0.0,
        seed=3,
    )
    _exercise_batch(env)


def test_heterogeneous_vectorized_rewards_match_scalar_reference():
    env = HeterogeneousItemEnv(
        n_arms=5,
        dim=3,
        n_users=4,
        n_user_clusters=2,
        n_item_clusters=3,
        total_arms=12,
        noise_std=0.0,
        seed=9,
    )
    batch = env.prepare_task_set(TaskSet((2, 0)))
    references = []
    for context in batch.contexts:
        user_cluster = int(env._user_cluster_ids[int(context.task_id)])
        item_clusters = np.asarray(context.meta["item_clusters"], dtype=int)
        references.append(
            np.array(
                [
                    context.features[arm] @ env._cross_theta[user_cluster, int(item_clusters[arm])]
                    for arm in range(context.features.shape[0])
                ]
            )
        )

    results = env.resolve_task_set(batch, (1, 3))
    for result, expected, action in zip(results, references, (1, 3)):
        assert result.info["mean_reward"] == pytest.approx(expected[action])
        assert result.opt_reward == pytest.approx(float(np.max(expected)))
        assert result.opt_action == int(np.argmax(expected))


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_contextual_bernoulli_rewards_are_binary_seeded_and_well_calibrated(env_cls):
    first = _make_binary_env(env_cls, seed=17)
    second = _make_binary_env(env_cls, seed=17)

    first_rewards = []
    second_rewards = []
    expected = None
    for _ in range(2000):
        first.get_context()
        first_result = first.step(0)
        second.get_context()
        second_result = second.step(0)
        first_rewards.append(first_result.reward)
        second_rewards.append(second_result.reward)
        expected = first_result.info["mean_reward"]

    assert first_rewards == second_rewards
    assert set(first_rewards) == {0.0, 1.0}
    assert np.mean(first_rewards) == pytest.approx(expected, abs=0.04)
    assert all(result in {0.0, 1.0} for result in first_rewards)
    assert first_result.info["reward_distribution"] == "bernoulli"
    assert first_result.info["feedback_type"] == "binary"
    assert first_result.opt_reward == pytest.approx(expected)


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_contextual_bernoulli_rewards_work_in_native_task_set_batches(env_cls):
    env = _make_binary_env(env_cls, seed=23)
    observed = []
    for _ in range(100):
        batch = env.prepare_task_set(TaskSet((0,)))
        result = env.resolve_task_set(batch, (0,))[0]
        observed.append(result.reward)

    assert set(observed) == {0.0, 1.0}


def test_binary_alias_is_reported_as_bernoulli():
    env = ClusteringBanditEnv(
        n_arms=1,
        dim=1,
        n_users=1,
        n_clusters=1,
        total_arms=1,
        reward_distribution="binary",
        seed=5,
    )
    assert env.get_ground_truth()["reward_distribution"] == "bernoulli"
    assert env.get_ground_truth()["feedback_type"] == "binary"


def test_feedback_type_rejects_conflicting_legacy_distribution():
    with pytest.raises(ValueError, match="conflicts"):
        ClusteringBanditEnv(
            feedback_type="continuous",
            reward_distribution="bernoulli",
        )


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_deterministic_feedback_ignores_configured_noise(env_cls):
    common = {
        "n_arms": 1,
        "dim": 2,
        "n_users": 1,
        "total_arms": 1,
        "feedback_type": "deterministic",
        "noise_model": "uniform",
        "noise_scale": 100.0,
        "seed": 31,
    }
    if env_cls is ClusteringBanditEnv:
        common["n_clusters"] = 1
    else:
        common["n_user_clusters"] = 1
        common["n_item_clusters"] = 1
    env = env_cls(**common)

    rewards = []
    means = []
    for _ in range(20):
        env.get_context()
        result = env.step(0)
        rewards.append(result.reward)
        means.append(result.info["mean_reward"])
        assert result.info["noise_scale"] == 0.0
        assert result.info["configured_noise_scale"] == 100.0

    assert rewards == pytest.approx(np.clip(means, 0.0, 1.0))


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_deterministic_unclipped_feedback_returns_raw_linear_reward(env_cls):
    common = {
        "n_arms": 1,
        "dim": 1,
        "n_users": 1,
        "total_arms": 1,
        "theta_scale": 2.0,
        "feedback_type": "deterministic_unclipped",
        "noise_scale": 100.0,
        "seed": 13,
    }
    if env_cls is ClusteringBanditEnv:
        common["n_clusters"] = 1
    else:
        common["n_user_clusters"] = 1
        common["n_item_clusters"] = 1
    env = env_cls(**common)

    env.get_context()
    result = env.step(0)
    assert result.reward == pytest.approx(result.info["mean_reward"])
    assert result.reward > 1.0
    assert result.info["feedback_bounds"] is None
    assert result.info["noise_scale"] == 0.0


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_continuous_unclipped_feedback_can_leave_unit_interval(env_cls):
    common = {
        "n_arms": 1,
        "dim": 2,
        "n_users": 1,
        "total_arms": 1,
        "feedback_type": "continuous_unclipped",
        "noise_model": "uniform",
        "noise_scale": 100.0,
        "seed": 43,
    }
    if env_cls is ClusteringBanditEnv:
        common["n_clusters"] = 1
    else:
        common["n_user_clusters"] = 1
        common["n_item_clusters"] = 1
    env = env_cls(**common)

    rewards = []
    for _ in range(20):
        env.get_context()
        result = env.step(0)
        rewards.append(result.reward)
        assert result.info["feedback_bounds"] is None
        assert result.info["noise_scale"] == 100.0
    assert any(reward < 0.0 or reward > 1.0 for reward in rewards)


def test_continuous_feedback_uses_configured_noise_model():
    env = ClusteringBanditEnv(
        n_arms=1,
        dim=1,
        n_users=1,
        n_clusters=1,
        total_arms=1,
        feedback_type="continuous",
        noise_model="uniform",
        noise_scale=0.5,
        seed=37,
    )
    env.get_context()
    result = env.step(0)
    assert result.info["feedback_type"] == "continuous"
    assert result.info["noise_model"] == "uniform"
    assert result.info["noise_scale"] == pytest.approx(0.5)
    assert 0.0 <= result.reward <= 1.0


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_continuous_feedback_is_clipped_after_noise(env_cls):
    common = {
        "n_arms": 1,
        "dim": 2,
        "n_users": 1,
        "total_arms": 1,
        "feedback_type": "continuous",
        "noise_model": "uniform",
        "noise_scale": 100.0,
        "seed": 41,
    }
    if env_cls is ClusteringBanditEnv:
        common["n_clusters"] = 1
    else:
        common["n_user_clusters"] = 1
        common["n_item_clusters"] = 1
    env = env_cls(**common)

    rewards = []
    for _ in range(200):
        env.get_context()
        rewards.append(env.step(0).reward)

    assert all(0.0 <= reward <= 1.0 for reward in rewards)
    assert 0.0 in rewards
    assert 1.0 in rewards


def test_bernoulli_rewards_reject_scores_outside_probability_range():
    env = ClusteringBanditEnv(
        n_arms=1,
        dim=1,
        n_users=1,
        n_clusters=1,
        total_arms=1,
        theta_scale=2.0,
        reward_distribution="bernoulli",
        seed=5,
    )
    env.get_context()
    with pytest.raises(ValueError, match=r"probabilities must lie in \[0, 1\]"):
        env.step(0)


def test_real_data_environment_supports_native_task_sets_and_legacy_steps():
    rng = np.random.RandomState(0)
    data = DataBundle(
        user_features=rng.normal(size=(4, 2)),
        item_features=rng.normal(size=(8, 2)),
        interactions=np.empty((0, 3)),
        name="tiny",
    )
    env = RealDataEnv(
        data=data,
        n_arms=3,
        reward_mode="linear",
        noise_std=0.0,
        seed=3,
    )
    _exercise_batch(env)
