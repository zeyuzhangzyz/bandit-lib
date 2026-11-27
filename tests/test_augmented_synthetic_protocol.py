"""Geometry and fresh-menu regression tests for synthetic clustering tasks."""

import numpy as np
import pytest

from bandit_lib.core.distributions import sample_feature_matrix
from bandit_lib.envs.clustering import ClusteringBanditEnv


@pytest.mark.parametrize("distribution", ["augmented_unit_sphere", "augmented_unit_ball"])
def test_augmented_geometry_keeps_bias_and_expected_rewards_bounded(distribution):
    theta = sample_feature_matrix(
        64,
        10,
        np.random.RandomState(3),
        distribution=distribution,
    )
    arms = sample_feature_matrix(
        128,
        10,
        np.random.RandomState(5),
        distribution=distribution,
    )

    bias = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(theta[:, -1], bias)
    np.testing.assert_allclose(arms[:, -1], bias)
    assert np.max(np.linalg.norm(theta, axis=1)) <= 1.0 + 1e-12
    assert np.max(np.linalg.norm(arms, axis=1)) <= 1.0 + 1e-12
    rewards = theta @ arms.T
    assert float(np.min(rewards)) >= -1e-12
    assert float(np.max(rewards)) <= 1.0 + 1e-12


def test_augmented_sphere_and_ball_preserve_distinct_radial_geometry():
    sphere = sample_feature_matrix(
        256,
        8,
        np.random.RandomState(7),
        distribution="augmented_unit_sphere",
    )
    ball = sample_feature_matrix(
        256,
        8,
        np.random.RandomState(7),
        distribution="augmented_unit_ball",
    )

    np.testing.assert_allclose(np.linalg.norm(sphere, axis=1), 1.0)
    ball_norms = np.linalg.norm(ball, axis=1)
    assert np.all(ball_norms >= 1.0 / np.sqrt(2.0))
    assert np.all(ball_norms <= 1.0)
    assert float(np.ptp(ball_norms)) > 0.05


def test_augmented_distribution_requires_a_base_dimension():
    with pytest.raises(ValueError, match="dim >= 2"):
        sample_feature_matrix(
            2,
            1,
            np.random.RandomState(0),
            distribution="augmented_unit_ball",
        )


def test_clustering_fresh_policy_resamples_menu_per_interaction():
    env = ClusteringBanditEnv(
        n_arms=6,
        total_arms=2,
        dim=10,
        n_users=4,
        n_clusters=2,
        theta_distribution="augmented_unit_ball",
        item_distribution="augmented_unit_sphere",
        candidate_policy="fresh",
        noise_std=0.0,
        seed=11,
    )

    first = env.get_context()
    first_result = env.step(0)
    second = env.get_context()
    truth = env.get_ground_truth()

    assert first.meta["candidate_policy"] == "fresh"
    assert first.meta["candidate_scope"] == "interaction"
    assert first.meta["item_indices"] == list(range(6))
    assert first.meta["candidate_ids"] == [f"fresh:0:0:{index}" for index in range(6)]
    assert set(first.meta["candidate_ids"]).isdisjoint(second.meta["candidate_ids"])
    assert truth["arm_pool"] is None
    assert truth["candidate_policy"] == "fresh"
    assert truth["candidate_identity"] == "interaction_unique"
    assert not np.array_equal(first.features, second.features)
    np.testing.assert_allclose(np.linalg.norm(first.features, axis=1), 1.0)
    np.testing.assert_allclose(first.features[:, -1], 1.0 / np.sqrt(2.0))
    assert 0.0 <= first_result.info["mean_reward"] <= 1.0
    assert 0.0 <= first_result.opt_reward <= 1.0
    assert first_result.info["candidate_policy"] == "fresh"
    assert first_result.info["candidate_ids"] == first.meta["candidate_ids"]

    env.reset()
    after_reset = env.get_context()
    assert set(first.meta["candidate_ids"]).isdisjoint(after_reset.meta["candidate_ids"])


def test_clustering_rejects_unknown_candidate_policy():
    with pytest.raises(ValueError, match="candidate_policy"):
        ClusteringBanditEnv(candidate_policy="per_epoch")
