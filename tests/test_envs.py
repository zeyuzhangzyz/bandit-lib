"""
Smoke tests for bandit environments.

Three test classes:
  - Critical path: instantiate → reset → get_context → step lifecycle
  - Failure branch: step before get_context, out-of-range action
  - Input validation: context shape, StepResult types, opt_reward >= reward sanity

No network, no secrets, no live data required.
"""

import unittest

import numpy as np

from bandit_lib.core.types import ArmContext, StepResult
from bandit_lib.envs.arrival import create_arrival
from bandit_lib.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_lib.envs.mab import StochasticMABEnv
from bandit_lib.envs.synthetic import SyntheticLinearEnv

# ---------------------------------------------------------------------------
# Critical path — full lifecycle
# ---------------------------------------------------------------------------


class TestSyntheticEnvCriticalPath(unittest.TestCase):
    def setUp(self):
        self.env = SyntheticLinearEnv(n_arms=5, dim=4, noise_std=0.1, seed=0)

    def test_reset_does_not_raise(self):
        self.env.reset()

    def test_get_context_returns_arm_context(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertIsInstance(ctx, ArmContext)

    def test_context_feature_shape(self):
        self.env.reset()
        ctx = self.env.get_context()
        # Should be (n_arms, dim)
        self.assertEqual(ctx.features.shape, (5, 4))

    def test_context_user_id_is_none(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertIsNone(ctx.user_id)

    def test_step_returns_step_result(self):
        self.env.reset()
        self.env.get_context()
        result = self.env.step(0)
        self.assertIsInstance(result, StepResult)

    def test_step_result_types(self):
        self.env.reset()
        self.env.get_context()
        result = self.env.step(0)
        self.assertIsInstance(result.reward, float)
        self.assertIsInstance(result.opt_reward, float)

    def test_opt_reward_ge_chosen_arm_reward(self):
        """opt_reward >= reward for the chosen arm (noiseless: exact; noisy: expected)."""
        env = SyntheticLinearEnv(n_arms=5, dim=4, noise_std=0.0, seed=0)
        env.reset()
        for _ in range(20):
            env.get_context()
            # With noise_std=0, reward == expected reward for the chosen arm,
            # and opt_reward == max expected reward over all arms.
            result = env.step(0)
            self.assertGreaterEqual(
                result.opt_reward,
                result.reward - 1e-9,
                "opt_reward must be >= reward of any chosen arm (noiseless env)",
            )

    def test_full_episode(self):
        """Run 20 steps end-to-end without error."""
        self.env.reset()
        for _ in range(20):
            ctx = self.env.get_context()
            arm = int(np.argmax(ctx.features[:, 0]))  # deterministic choice
            result = self.env.step(arm)
            self.assertIsInstance(result.reward, float)

    def test_reset_is_idempotent(self):
        """Multiple reset calls must not crash."""
        for _ in range(3):
            self.env.reset()
        ctx = self.env.get_context()
        self.assertIsNotNone(ctx)


class TestClusteringEnvCriticalPath(unittest.TestCase):
    def setUp(self):
        self.env = ClusteringBanditEnv(
            n_arms=5,
            dim=4,
            n_users=10,
            n_clusters=2,
            total_arms=20,
            noise_std=0.5,
            seed=0,
        )

    def test_reset_does_not_raise(self):
        self.env.reset()

    def test_get_context_returns_arm_context(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertIsInstance(ctx, ArmContext)

    def test_context_feature_shape(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertEqual(ctx.features.shape, (5, 4))

    def test_context_has_user_id(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertIsNotNone(ctx.user_id)
        self.assertGreaterEqual(ctx.user_id, 0)
        self.assertLess(ctx.user_id, 10)

    def test_step_returns_step_result(self):
        self.env.reset()
        self.env.get_context()
        result = self.env.step(0)
        self.assertIsInstance(result, StepResult)

    def test_step_result_numeric(self):
        self.env.reset()
        self.env.get_context()
        result = self.env.step(0)
        self.assertIsInstance(result.reward, float)
        self.assertIsInstance(result.opt_reward, float)

    def test_full_episode(self):
        """Run 30 steps end-to-end without error."""
        self.env.reset()
        for _ in range(30):
            self.env.get_context()
            result = self.env.step(0)
            self.assertIsInstance(result.reward, float)


class TestMABEnvCriticalPath(unittest.TestCase):
    def setUp(self):
        self.env = StochasticMABEnv(
            n_arms=4,
            dim=3,
            reward_distribution="bernoulli",
            arm_means=[0.2, 0.4, 0.8, 0.1],
            seed=0,
        )

    def test_get_context_returns_dummy_context(self):
        self.env.reset()
        ctx = self.env.get_context()
        self.assertIsInstance(ctx, ArmContext)
        self.assertEqual(ctx.features.shape, (4, 3))
        np.testing.assert_allclose(ctx.features, np.ones((4, 3)))

    def test_step_returns_expected_optimal_mean(self):
        self.env.reset()
        self.env.get_context()
        result = self.env.step(1)
        self.assertIsInstance(result, StepResult)
        self.assertEqual(result.opt_action, 2)
        self.assertAlmostEqual(result.opt_reward, 0.8)

    def test_fixed_gap_sampling_is_supported(self):
        env = StochasticMABEnv(
            n_arms=5,
            reward_distribution="deterministic",
            mean_distribution="fixed_gap",
            mean_distribution_params={"best_arm": 3, "best_mean": 0.9, "gap": 0.25},
            seed=1,
        )
        gt = env.get_ground_truth()
        self.assertEqual(int(np.argmax(gt["arm_means"])), 3)
        self.assertAlmostEqual(float(np.max(gt["arm_means"])), 0.9)

    def test_dynamic_action_mask_controls_validation_and_oracle(self):
        env = StochasticMABEnv(
            n_arms=3,
            dim=1,
            reward_distribution="deterministic",
            arm_means=[0.9, 0.1, 0.2],
            seed=0,
        )
        context = ArmContext(
            np.ones((3, 1)),
            user_id=0,
            meta={"available_actions": [2, 1]},
        )

        with self.assertRaisesRegex(ValueError, "not in available_actions"):
            env._resolve_context(context, 0)
        result = env._resolve_context(context, 1)
        self.assertEqual(result.opt_action, 2)
        self.assertAlmostEqual(result.opt_reward, 0.2)
        self.assertAlmostEqual(result.info["mean_arm_reward"], 0.15)


# ---------------------------------------------------------------------------
# Failure branch — bad usage must produce explicit errors
# ---------------------------------------------------------------------------


class TestSyntheticEnvFailureBranch(unittest.TestCase):
    def setUp(self):
        self.env = SyntheticLinearEnv(n_arms=5, dim=4, seed=0)

    def test_step_before_get_context_raises(self):
        """step() without a prior get_context() must raise RuntimeError."""
        self.env.reset()
        with self.assertRaises(RuntimeError):
            self.env.step(0)

    def test_step_negative_action_raises(self):
        self.env.reset()
        self.env.get_context()
        with self.assertRaises(ValueError):
            self.env.step(-1)

    def test_step_out_of_range_action_raises(self):
        self.env.reset()
        self.env.get_context()
        with self.assertRaises(ValueError):
            self.env.step(999)

    def test_step_twice_without_new_context_raises(self):
        """Stepping twice in the same round is not allowed."""
        self.env.reset()
        self.env.get_context()
        self.env.step(0)
        with self.assertRaises(RuntimeError):
            self.env.step(0)


class TestClusteringEnvFailureBranch(unittest.TestCase):
    def setUp(self):
        self.env = ClusteringBanditEnv(n_arms=5, dim=4, n_users=10, seed=0)

    def test_step_before_get_context_raises(self):
        self.env.reset()
        with self.assertRaises((RuntimeError, ValueError, AttributeError)):
            self.env.step(0)

    def test_step_out_of_range_action_raises(self):
        self.env.reset()
        self.env.get_context()
        with self.assertRaises((ValueError, IndexError)):
            self.env.step(999)


# ---------------------------------------------------------------------------
# Input validation — shape/type contracts on the boundary
# ---------------------------------------------------------------------------


class TestEnvInputValidation(unittest.TestCase):
    def test_synthetic_n_arms_1(self):
        """Single-arm env must always return arm 0."""
        env = SyntheticLinearEnv(n_arms=1, dim=4, seed=0)
        env.reset()
        ctx = env.get_context()
        self.assertEqual(ctx.features.shape, (1, 4))
        result = env.step(0)
        self.assertIsInstance(result.reward, float)

    def test_synthetic_dim_1(self):
        env = SyntheticLinearEnv(n_arms=3, dim=1, seed=0)
        env.reset()
        ctx = env.get_context()
        self.assertEqual(ctx.features.shape, (3, 1))

    def test_clustering_n_clusters_1(self):
        """All users in one cluster is a degenerate but valid case."""
        env = ClusteringBanditEnv(n_arms=5, dim=4, n_users=4, n_clusters=1, total_arms=10, seed=0)
        env.reset()
        ctx = env.get_context()
        self.assertEqual(ctx.features.shape, (5, 4))
        result = env.step(0)
        self.assertIsInstance(result.reward, float)

    def test_synthetic_feature_rows_are_unit_norm(self):
        """Features in synthetic env should be on the unit sphere (up to tiling)."""
        env = SyntheticLinearEnv(n_arms=4, dim=6, seed=42)
        env.reset()
        ctx = env.get_context()
        # All rows should be identical (broadcast context) and unit-norm
        row_norms = np.linalg.norm(ctx.features, axis=1)
        for norm in row_norms:
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_clustering_feature_rows_unit_norm(self):
        """Item features in the clustering env come from unit sphere."""
        env = ClusteringBanditEnv(n_arms=5, dim=4, n_users=6, seed=0)
        env.reset()
        ctx = env.get_context()
        row_norms = np.linalg.norm(ctx.features, axis=1)
        for norm in row_norms:
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_reproducibility_with_same_seed(self):
        """Two envs with the same seed must produce identical contexts."""
        env1 = SyntheticLinearEnv(n_arms=5, dim=4, seed=7)
        env2 = SyntheticLinearEnv(n_arms=5, dim=4, seed=7)
        env1.reset()
        env2.reset()
        ctx1 = env1.get_context()
        ctx2 = env2.get_context()
        np.testing.assert_array_equal(ctx1.features, ctx2.features)

    def test_synthetic_supports_gmm_theta_distribution(self):
        env = SyntheticLinearEnv(
            n_arms=6,
            dim=5,
            theta_distribution="gmm",
            theta_distribution_params={"n_components": 3, "component_std": 0.15},
            context_distribution="uniform",
            seed=5,
        )
        gt = env.get_ground_truth()
        self.assertEqual(gt["theta_distribution"], "gmm")
        self.assertEqual(gt["context_distribution"], "uniform")
        theta_norms = np.linalg.norm(gt["theta"], axis=1)
        np.testing.assert_allclose(theta_norms, np.ones_like(theta_norms), atol=1e-6)

    def test_clustering_supports_sparse_item_distribution(self):
        env = ClusteringBanditEnv(
            n_arms=5,
            dim=6,
            n_users=12,
            theta_distribution="gmm",
            item_distribution="sparse",
            item_distribution_params={"active_dims": 2, "jitter": 0.02},
            seed=8,
        )
        gt = env.get_ground_truth()
        self.assertEqual(gt["item_distribution"], "sparse")
        item_norms = np.linalg.norm(gt["arm_pool"], axis=1)
        np.testing.assert_allclose(item_norms, np.ones_like(item_norms), atol=1e-6)

    def test_heterogeneous_supports_custom_distributions(self):
        env = HeterogeneousItemEnv(
            n_arms=5,
            dim=6,
            n_users=12,
            n_user_clusters=3,
            n_item_clusters=2,
            theta_distribution="correlated",
            item_distribution="gmm",
            seed=3,
        )
        env.reset()
        ctx = env.get_context()
        result = env.step(0)
        gt = env.get_ground_truth()
        self.assertEqual(gt["theta_distribution"], "correlated")
        self.assertEqual(gt["item_distribution"], "gmm")
        self.assertEqual(ctx.features.shape, (5, 6))
        self.assertIsInstance(result.reward, float)

    def test_mab_bernoulli_requires_probabilities(self):
        with self.assertRaises(ValueError):
            StochasticMABEnv(
                n_arms=3,
                reward_distribution="bernoulli",
                arm_means=[0.2, 1.3, 0.4],
            )


class TestArrivalModels(unittest.TestCase):
    def test_probability_arrival_uses_explicit_weights(self):
        arr = create_arrival(
            "probability",
            n_users=3,
            probabilities=[0.9, 0.05, 0.05],
            seed=0,
        )
        users = [arr.next_user() for _ in range(200)]
        self.assertGreater(users.count(0), users.count(1))
        self.assertGreater(users.count(0), users.count(2))


if __name__ == "__main__":
    unittest.main()
