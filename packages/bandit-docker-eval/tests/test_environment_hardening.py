"""Regression tests for environment construction and latent-state integrity."""

import numpy as np
import pytest

from bandit_docker_eval.core.types import ArmContext
from bandit_docker_eval.data.loaders import DataBundle, load_synthetic
from bandit_docker_eval.envs.arrival import (
    BurstyArrival,
    FrequencyArrival,
    PeriodicArrival,
    ProbabilityArrival,
    UniformArrival,
    ZipfArrival,
)
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_docker_eval.envs.mab import StochasticMABEnv
from bandit_docker_eval.envs.real_data import RealDataEnv
from bandit_docker_eval.envs.synthetic import SyntheticLinearEnv
from bandit_docker_eval.runtime import (
    _build_arrival_params,
    _build_environment,
    _subsample_data,
)


@pytest.mark.parametrize("theta_distribution", ["normal", "gmm"])
def test_clustering_rbf_projects_latent_state_exactly_once(theta_distribution):
    env = ClusteringBanditEnv(
        n_arms=3,
        dim=4,
        n_users=6,
        n_clusters=2,
        total_arms=9,
        noise_std=0.0,
        theta_distribution=theta_distribution,
        kernel_type="rbf",
        kernel_params={"random_features": 7, "gamma": 0.5},
        seed=11,
    )

    context = env.get_context()
    result = env.step(0)
    truth = env.get_ground_truth()

    assert env.dim == 7
    assert context.features.shape == (3, 7)
    assert truth["user_thetas"].shape == (6, 7)
    assert truth["cluster_centres"].shape == (2, 7)
    assert np.isfinite(result.reward)


def test_runtime_clustering_uses_synthetic_bundle_as_single_latent_state_source():
    data = load_synthetic(n_users=8, n_items=13, dim=3, n_clusters=2, seed=19)
    env = _build_environment(
        data=data,
        n_arms=4,
        feat_dim=3,
        reward_mode="linear",
        arrival_name="uniform",
        arrival_params={},
        seed=19,
        environment_name="auto",
        environment_params=None,
    )

    truth = env.get_ground_truth()
    np.testing.assert_allclose(truth["arm_pool"], data.item_features)
    np.testing.assert_allclose(truth["user_thetas"], data.user_features)
    np.testing.assert_array_equal(truth["user_cluster_ids"], data.meta["cluster_ids"])
    assert truth["state_source"] == "data_bundle"


def test_synthetic_subsampling_preserves_true_latent_features():
    data = load_synthetic(n_users=8, n_items=13, dim=3, n_clusters=2, seed=29)
    subset = _subsample_data(data, n_users=4, n_items=7, log_to_stderr=False)

    assert subset.user_features.shape == (4, 3)
    assert subset.item_features.shape[1] == 3
    assert all(
        np.any(np.all(np.isclose(data.user_features, row), axis=1))
        for row in subset.user_features
    )
    assert all(
        np.any(np.all(np.isclose(data.item_features, row), axis=1))
        for row in subset.item_features
    )
    assert len(subset.meta["cluster_ids"]) == subset.n_users
    assert subset.meta["env_params"]["total_arms"] == subset.n_items


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_arms": 0}, "n_arms"),
        ({"dim": 0}, "dim"),
        ({"noise_std": -0.1}, "noise_std"),
        ({"drift_type": "smooth", "drift_rate": -0.1}, "drift_rate"),
        ({"drift_type": "abrupt", "drift_rate": 1.1}, "drift_rate"),
    ],
)
def test_synthetic_linear_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SyntheticLinearEnv(**kwargs)


@pytest.mark.parametrize("env_cls", [ClusteringBanditEnv, HeterogeneousItemEnv])
def test_multi_user_environments_reject_oversized_candidate_sets(env_cls):
    with pytest.raises(ValueError, match="must not exceed total_arms"):
        env_cls(n_arms=5, total_arms=4)


@pytest.mark.parametrize(
    "params",
    [
        {"best_arm": -1},
        {"best_arm": 3},
        {"gap": -0.1},
        {"best_mean": np.nan},
    ],
)
def test_fixed_gap_mab_rejects_invalid_parameters(params):
    with pytest.raises(ValueError):
        StochasticMABEnv(
            n_arms=3,
            mean_distribution="fixed_gap",
            mean_distribution_params=params,
        )


def test_fixed_gap_with_explicit_best_arm_does_not_consume_hidden_rng_draw():
    env = StochasticMABEnv(
        n_arms=3,
        reward_distribution="bernoulli",
        mean_distribution="fixed_gap",
        mean_distribution_params={"best_arm": 0, "best_mean": 0.8, "gap": 0.2},
        seed=7,
    )
    env.get_context()
    observed = env.step(0).reward
    expected = float(np.random.RandomState(7).binomial(1, 0.8))
    assert observed == expected


def test_real_data_rejects_candidate_set_larger_than_item_pool():
    data = DataBundle(
        user_features=np.ones((2, 3)),
        item_features=np.ones((4, 3)),
        interactions=np.empty((0, 3)),
        name="tiny",
    )
    with pytest.raises(ValueError, match="must not exceed the item pool"):
        RealDataEnv(data=data, n_arms=5)


def test_real_data_split_uses_only_evaluation_outcomes_for_lookup():
    interactions = np.array(
        [
            [0, 0, 1.0],
            [0, 1, 2.0],
            [0, 2, 4.0],
            [1, 3, 5.0],
        ]
    )
    data = DataBundle(
        user_features=np.ones((2, 2)),
        item_features=np.ones((4, 2)),
        interactions=interactions,
        name="split",
        meta={"train_mask": np.array([True, True, False, False])},
    )
    env = RealDataEnv(data=data, n_arms=1, reward_mode="lookup", seed=3)

    assert env._reward_lookup == {(0, 2): 4.0, (1, 3): 5.0}
    np.testing.assert_array_equal(env._user_items[0], np.array([2]))
    np.testing.assert_array_equal(env._user_items[1], np.array([3]))
    context = env._context_for_task(0)
    assert context.meta["interaction_split"] == "explicit_train_evaluation"
    assert context.meta["candidate_semantics"] == "evaluation_observed_items"


def test_real_data_lookup_overwrites_vectorized_fallback_with_observed_rewards():
    data = DataBundle(
        user_features=np.array([[1.0, 2.0]]),
        item_features=np.array([[3.0, 4.0], [5.0, 6.0]]),
        interactions=np.array([[0, 0, 10.0]]),
        name="mixed_lookup",
    )
    env = RealDataEnv(data=data, n_arms=2, reward_mode="lookup", noise_std=0.0)
    context = ArmContext(
        features=data.item_features[[0, 1]],
        user_id=0,
        meta={"item_indices": [0, 1]},
    )

    result = env._resolve_context(context, 1)

    # Item 0 uses its observed rating; item 1 uses [5, 6] @ [1, 2] = 17.
    assert result.reward == pytest.approx(17.0)
    assert result.opt_reward == pytest.approx(17.0)
    assert result.opt_action == 1
    assert result.info["mean_arm_reward"] == pytest.approx(13.5)


def test_empirical_arrival_counts_use_only_training_interactions():
    data = DataBundle(
        user_features=np.ones((2, 2)),
        item_features=np.ones((4, 2)),
        interactions=np.array(
            [
                [0, 0, 1.0],
                [0, 1, 2.0],
                [1, 2, 4.0],
                [1, 3, 5.0],
            ]
        ),
        name="split",
        meta={"train_mask": np.array([True, True, False, False])},
    )

    params = _build_arrival_params(name="frequency", n_users=2, data=data, params={})
    assert params["counts"] == [2, 0]


def test_data_bundle_rejects_misaligned_train_mask():
    data = DataBundle(
        user_features=np.ones((1, 2)),
        item_features=np.ones((2, 2)),
        interactions=np.array([[0, 0, 1.0], [0, 1, 2.0]]),
        meta={"train_mask": np.array([True])},
    )
    with pytest.raises(ValueError, match="must align with interactions"):
        _ = data.training_interactions


def test_real_data_rejects_out_of_range_interaction_ids_at_construction():
    data = DataBundle(
        user_features=np.ones((1, 2)),
        item_features=np.ones((2, 2)),
        interactions=np.array([[0, 2, 1.0]]),
    )
    with pytest.raises(ValueError, match="item ids are outside"):
        RealDataEnv(data=data, n_arms=1)


def test_matrix_feedback_reads_reward_table_without_noise_or_fallback():
    matrix = np.array([[0.1, 0.8, 0.3], [0.6, 0.2, 0.9]])
    data = DataBundle(
        user_features=np.ones((2, 2)),
        item_features=np.ones((3, 2)),
        interactions=np.empty((0, 3)),
        meta={"reward_matrix": matrix},
    )
    env = RealDataEnv(
        data=data,
        n_arms=2,
        feedback_type="matrix",
        noise_std=100.0,
        seed=7,
    )

    context = env._context_for_task(0)
    item_ids = np.asarray(context.meta["item_indices"], dtype=int)
    result = env._resolve_context(context, 0)
    assert result.reward == pytest.approx(matrix[0, item_ids[0]])
    assert result.opt_reward == pytest.approx(float(np.max(matrix[0, item_ids])))
    assert result.info["feedback_type"] == "matrix"
    assert result.info["noise_scale"] == 0.0
    assert context.meta["candidate_semantics"] == "matrix_observed_items"


def test_matrix_feedback_rejects_missing_candidate_capacity():
    data = DataBundle(
        user_features=np.ones((1, 2)),
        item_features=np.ones((3, 2)),
        interactions=np.empty((0, 3)),
        meta={"reward_matrix": np.array([[0.5, np.nan, np.nan]])},
    )
    env = RealDataEnv(data=data, n_arms=2, feedback_type="matrix")
    with pytest.raises(ValueError, match="fewer than n_arms"):
        env._context_for_task(0)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: UniformArrival(0),
        lambda: ZipfArrival(3, s=0),
        lambda: PeriodicArrival(3, n_blocks=4),
        lambda: PeriodicArrival(3, block_len=0),
        lambda: PeriodicArrival(3, leak=1.1),
        lambda: BurstyArrival(3, burst_len=0),
        lambda: FrequencyArrival(3, counts=[1, 2]),
        lambda: FrequencyArrival(3, counts=[0, 0, 0]),
        lambda: ProbabilityArrival(3, probabilities=[0.5, np.nan, 0.5]),
    ],
)
def test_arrival_models_reject_invalid_parameters(factory):
    with pytest.raises(ValueError):
        factory()


def test_per_user_arrival_probabilities_are_normalized_and_seeded():
    first = ProbabilityArrival(3, probabilities=[1, 2, 7], seed=31)
    second = ProbabilityArrival(3, probabilities=[1, 2, 7], seed=31)
    assert first._probs.tolist() == pytest.approx([0.1, 0.2, 0.7])
    assert [first.next_user() for _ in range(20)] == [second.next_user() for _ in range(20)]
