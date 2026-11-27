"""Geometry and fresh-menu regression tests for the evaluation arena."""

import numpy as np
import pytest

from bandit_docker_eval.core.distributions import sample_feature_matrix
from bandit_docker_eval.core.types import TaskSet
from bandit_docker_eval.data.loaders import load_synthetic
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv
from bandit_docker_eval.runtime import _build_environment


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


def test_fresh_augmented_task_set_supports_gap_and_binary_feedback():
    env = ClusteringBanditEnv(
        n_arms=6,
        total_arms=2,
        dim=10,
        n_users=9,
        n_clusters=3,
        theta_distribution="augmented_unit_ball",
        item_distribution="augmented_unit_sphere",
        candidate_policy="fresh",
        cluster_theta_gap=0.3,
        feedback_type="binary",
        noise_scale=10.0,
        seed=13,
    )

    batch = env.prepare_task_set(TaskSet((0, 1, 2)))
    truth = env.get_ground_truth()
    centers = truth["cluster_centres"]
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    distances[np.eye(len(centers), dtype=bool)] = np.inf

    assert float(np.min(distances)) >= 0.3 - 1e-12
    assert truth["arm_pool"] is None
    assert truth["candidate_policy"] == "fresh"
    assert truth["candidate_identity"] == "interaction_unique"
    assert all(context.meta["candidate_scope"] == "interaction" for context in batch.contexts)
    candidate_ids = [set(context.meta["candidate_ids"]) for context in batch.contexts]
    assert candidate_ids[0].isdisjoint(candidate_ids[1])
    assert candidate_ids[0].isdisjoint(candidate_ids[2])
    assert candidate_ids[1].isdisjoint(candidate_ids[2])
    assert not np.array_equal(batch.contexts[0].features, batch.contexts[1].features)
    for context in batch.contexts:
        np.testing.assert_allclose(np.linalg.norm(context.features, axis=1), 1.0)
        np.testing.assert_allclose(context.features[:, -1], 1.0 / np.sqrt(2.0))

    results = env.resolve_task_set(batch, (0, 1, 2))
    assert all(result.reward in {0.0, 1.0} for result in results)
    assert all(result.info["feedback_type"] == "binary" for result in results)
    assert all(result.info["noise_scale"] == 0.0 for result in results)
    assert all(result.info["candidate_policy"] == "fresh" for result in results)
    assert all(result.info["candidate_ids"] is not None for result in results)
    assert all(0.0 <= result.info["mean_reward"] <= 1.0 for result in results)

    env.reset()
    after_reset = env.get_context()
    assert candidate_ids[0].isdisjoint(after_reset.meta["candidate_ids"])


def test_fresh_policy_forwards_continuous_unclipped_feedback_configuration():
    env = ClusteringBanditEnv(
        n_arms=3,
        total_arms=1,
        dim=4,
        n_users=2,
        n_clusters=1,
        theta_distribution="augmented_unit_sphere",
        item_distribution="augmented_unit_ball",
        candidate_policy="fresh",
        feedback_type="continuous_unclipped",
        noise_model="uniform",
        noise_scale=0.25,
        seed=17,
    )

    env.get_context()
    result = env.step(0)
    assert result.info["feedback_type"] == "continuous_unclipped"
    assert result.info["feedback_bounds"] is None
    assert result.info["noise_model"] == "uniform"
    assert result.info["noise_scale"] == pytest.approx(0.25)


def test_runtime_connects_augmented_dataset_to_fresh_environment():
    data = load_synthetic(
        n_users=8,
        n_items=12,
        dim=6,
        n_clusters=2,
        theta_distribution="augmented_unit_ball",
        item_distribution="augmented_unit_sphere",
        cluster_theta_gap=0.25,
        seed=23,
    )
    env = _build_environment(
        data=data,
        n_arms=4,
        feat_dim=6,
        reward_mode="linear",
        arrival_name="uniform",
        arrival_params={},
        seed=29,
        environment_name="clustering",
        environment_params={
            "candidate_policy": "fresh",
            "feedback_type": "continuous",
            "noise_scale": 0.0,
        },
    )

    context = env.get_context()
    result = env.step(0)
    truth = env.get_ground_truth()
    assert truth["state_source"] == "data_bundle"
    assert truth["theta_distribution"] == "augmented_unit_ball"
    assert truth["item_distribution"] == "augmented_unit_sphere"
    assert truth["arm_pool"] is None
    assert context.meta["candidate_policy"] == "fresh"
    assert 0.0 <= result.info["mean_reward"] <= 1.0
    assert 0.0 <= result.reward <= 1.0


def test_clustering_rejects_unknown_candidate_policy():
    with pytest.raises(ValueError, match="candidate_policy"):
        ClusteringBanditEnv(candidate_policy="per_epoch")
