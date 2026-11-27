"""Regression tests for CLI entry points and RealDataEnv correctness."""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np

from bandit_lib.agents import AGENT_TABLE  # noqa: E402
from bandit_lib.data.loaders import DataBundle  # noqa: E402
from bandit_lib.envs.real_data import RealDataEnv  # noqa: E402


class TestCLISmoke(unittest.TestCase):
    """Verify CLI commands run without crashing."""

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "bandit_lib"] + list(args),
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_list_agents(self):
        r = self._run_cli("list", "--agents")
        self.assertEqual(r.returncode, 0)
        self.assertIn("linucb", r.stdout)

    def test_list_agents_includes_every_registered_agent(self):
        # Regression test: `list --agents` used a hand-maintained category
        # dict that drifted out of sync with AGENT_TABLE — 14 registered
        # agents (including the whole adaptive-sharing clustering family)
        # were silently missing from the printed list despite being fully
        # functional. Assert every AGENT_TABLE name is actually printed.

        # Arrange
        expected_agents = set(AGENT_TABLE)

        # Act
        r = self._run_cli("list", "--agents")

        # Assert
        self.assertEqual(r.returncode, 0)
        missing = sorted(name for name in expected_agents if name not in r.stdout)
        self.assertEqual(missing, [], f"agents missing from `list --agents` output: {missing}")

    def test_list_envs(self):
        r = self._run_cli("list", "--envs")
        self.assertEqual(r.returncode, 0)
        self.assertIn("synthetic", r.stdout)

    def test_info_linucb(self):
        r = self._run_cli("info", "linucb")
        self.assertEqual(r.returncode, 0)
        self.assertIn("linucb", r.stdout.lower())

    def test_run_short(self):
        r = self._run_cli(
            "run", "--agents", "linucb", "--env", "synthetic", "--steps", "50", "--runs", "1"
        )
        self.assertEqual(r.returncode, 0)

    def test_compare_short(self):
        r = self._run_cli(
            "compare", "linucb", "ucb1", "--env", "synthetic", "--steps", "50", "--runs", "1"
        )
        self.assertEqual(r.returncode, 0)


class TestRealDataEnvTriplets(unittest.TestCase):
    """Verify RealDataEnv works correctly with triplet interactions."""

    def _make_bundle(self, n_users=5, n_items=10, dim=4, seed=42):
        rng = np.random.RandomState(seed)
        user_feats = rng.randn(n_users, dim)
        item_feats = rng.randn(n_items, dim)
        interactions = []
        for u in range(n_users):
            for i in range(n_items):
                interactions.append([u, i, float(rng.rand())])
        return DataBundle(
            user_features=user_feats,
            item_features=item_feats,
            interactions=np.array(interactions),
            name="test_bundle",
            meta={},
        )

    def test_step_returns_correct_reward_from_triplets(self):
        bundle = self._make_bundle()
        env = RealDataEnv(data=bundle, n_arms=5, seed=42)
        env.reset()
        ctx = env.get_context()
        uid = ctx.user_id
        item_indices = ctx.meta["item_indices"]
        result = env.step(0)
        expected = bundle.interactions[
            (bundle.interactions[:, 0] == uid) & (bundle.interactions[:, 1] == item_indices[0])
        ]
        self.assertGreater(len(expected), 0)
        self.assertAlmostEqual(result.reward, float(expected[0, 2]), places=5)

    def test_lookup_overwrites_vectorized_fallback_with_observed_reward(self):
        bundle = DataBundle(
            user_features=np.array([[1.0, 2.0]]),
            item_features=np.array([[3.0, 4.0], [5.0, 6.0]]),
            interactions=np.array([[0, 0, 10.0]]),
            name="mixed_lookup",
        )
        env = RealDataEnv(data=bundle, n_arms=2, noise_std=0.0, seed=3)
        context = env._context_for_task(0)
        fallback_arm = context.meta["item_indices"].index(1)

        result = env._resolve_context(context, fallback_arm)

        self.assertAlmostEqual(result.reward, 17.0)
        self.assertAlmostEqual(result.opt_reward, 17.0)
        self.assertAlmostEqual(result.info["mean_arm_reward"], 13.5)

    def test_lookup_preserves_an_observed_zero_reward(self):
        bundle = DataBundle(
            user_features=np.array([[1.0, 2.0]]),
            item_features=np.array([[3.0, 4.0], [5.0, 6.0]]),
            interactions=np.array([[0, 0, 0.0]]),
            name="zero_lookup",
        )
        env = RealDataEnv(data=bundle, n_arms=2, noise_std=0.0, seed=3)
        context = env._context_for_task(0)
        observed_arm = context.meta["item_indices"].index(0)

        result = env._resolve_context(context, observed_arm)

        self.assertEqual(result.reward, 0.0)

    def test_step_with_no_interactions_uses_dot_product(self):
        rng = np.random.RandomState(7)
        bundle = DataBundle(
            user_features=rng.randn(3, 4),
            item_features=rng.randn(8, 4),
            interactions=np.empty((0, 3)),
            name="empty",
            meta={},
        )
        env = RealDataEnv(data=bundle, n_arms=4, noise_std=0.0, seed=7)
        env.reset()
        ctx = env.get_context()
        result = env.step(0)
        user_feat = bundle.user_features[ctx.user_id]
        expected = float(ctx.features[0] @ user_feat)
        self.assertAlmostEqual(result.reward, expected, places=5)

    def test_opt_reward_geq_chosen(self):
        bundle = self._make_bundle()
        env = RealDataEnv(data=bundle, n_arms=5, noise_std=0.0, seed=42)
        env.reset()
        for _ in range(10):
            env.get_context()
            result = env.step(0)
            self.assertGreaterEqual(result.opt_reward, result.reward - 1e-9)

    def test_sparse_lookup_falls_back_to_dot_product(self):
        """When interaction log is sparse (not all uid,iid pairs), missing pairs use dot product."""
        rng = np.random.RandomState(99)
        n_users, n_items, dim = 3, 10, 4
        bundle = DataBundle(
            user_features=rng.randn(n_users, dim),
            item_features=rng.randn(n_items, dim),
            # Only record interactions for user 0, items 0-4
            interactions=np.array([[0, i, float(rng.rand())] for i in range(5)]),
            name="sparse",
            meta={},
        )
        env = RealDataEnv(data=bundle, n_arms=5, noise_std=0.0, seed=99)
        env.reset()
        # Run multiple rounds — some will hit user 1 or 2 with no logged interactions
        for _ in range(30):
            env.get_context()
            result = env.step(0)
            # Should never crash; missing pairs should use dot-product fallback
            self.assertIsInstance(result.reward, float)

    def test_frequency_arrival(self):
        bundle = self._make_bundle()
        env = RealDataEnv(data=bundle, n_arms=5, arrival="frequency", seed=42)
        env.reset()
        for _ in range(20):
            env.get_context()
            env.step(0)


class TestNonStationaryDrift(unittest.TestCase):
    """Verify non-stationary drift modes work."""

    def test_smooth_drift_changes_theta(self):
        from bandit_lib.envs.synthetic import SyntheticLinearEnv

        env = SyntheticLinearEnv(n_arms=3, dim=4, drift_type="smooth", drift_rate=0.1, seed=42)
        env.reset()
        theta0 = env.get_ground_truth()["theta"].copy()
        for _ in range(50):
            env.get_context()
            env.step(0)
        theta1 = env.get_ground_truth()["theta"]
        self.assertGreater(np.linalg.norm(theta1 - theta0), 0.1)

    def test_stationary_keeps_theta(self):
        from bandit_lib.envs.synthetic import SyntheticLinearEnv

        env = SyntheticLinearEnv(n_arms=3, dim=4, drift_type="none", seed=42)
        env.reset()
        theta0 = env.get_ground_truth()["theta"].copy()
        for _ in range(50):
            env.get_context()
            env.step(0)
        theta1 = env.get_ground_truth()["theta"]
        np.testing.assert_array_equal(theta0, theta1)

    def test_abrupt_drift_produces_change_points(self):
        from bandit_lib.envs.synthetic import SyntheticLinearEnv

        env = SyntheticLinearEnv(n_arms=3, dim=4, drift_type="abrupt", drift_rate=0.1, seed=42)
        env.reset()
        theta_prev = env.get_ground_truth()["theta"].copy()
        changes = 0
        for _ in range(100):
            env.get_context()
            env.step(0)
            theta_now = env._theta.copy()
            if not np.allclose(theta_prev, theta_now):
                changes += 1
            theta_prev = theta_now
        self.assertGreater(changes, 0)


if __name__ == "__main__":
    unittest.main()
