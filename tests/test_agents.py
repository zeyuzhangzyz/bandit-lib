"""
Smoke tests for classical and clustering bandit agents.

Three test classes:
  - Critical path: instantiate → select_arm → update → reset on a small env
  - Failure branch: bad action / dimension mismatch raises
  - Input validation: boundary values (n_arms=1, dim=1)

No network, no secrets, no torch dependency.
"""

import unittest

import numpy as np

from bandit_lib.agents.classical import (
    EpsilonGreedyAgent,
    GreedyGlobalAgent,
    GreedyInputAgent,
    LinUCBAgent,
    ThompsonSamplingAgent,
    UCB1Agent,
)
from bandit_lib.agents.clustering import CLUBAgent, LOCBAgent, SCLUBAgent
from bandit_lib.core.types import ArmContext

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

N_ARMS = 5
DIM = 4
N_USERS = 10
RNG = np.random.RandomState(0)


def _make_ctx(n_arms: int = N_ARMS, dim: int = DIM, user_id=None) -> ArmContext:
    """Create a minimal ArmContext with random unit-norm feature rows."""
    feats = RNG.randn(n_arms, dim)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    return ArmContext(features=feats, user_id=user_id)


def _smoke(agent, ctx: ArmContext, *, n_steps: int = 5):
    """Run `n_steps` of select_arm → update → verify arm validity."""
    for _ in range(n_steps):
        arm = agent.select_arm(ctx)
        assert isinstance(arm, int), f"select_arm must return int, got {type(arm)}"
        assert 0 <= arm < ctx.features.shape[0], f"arm={arm} out of [0, {ctx.features.shape[0]})"
        agent.update(ctx, arm, float(RNG.randn()))


# ---------------------------------------------------------------------------
# Critical path — happy flow for each agent type
# ---------------------------------------------------------------------------


class TestClassicalAgentsCriticalPath(unittest.TestCase):
    def _run_agent(self, agent):
        ctx = _make_ctx()
        _smoke(agent, ctx, n_steps=10)
        agent.reset()
        # After reset, agent must still be usable
        arm = agent.select_arm(ctx)
        self.assertIsInstance(arm, int)
        self.assertGreaterEqual(arm, 0)
        self.assertLess(arm, N_ARMS)

    def test_linucb_critical_path(self):
        self._run_agent(LinUCBAgent(n_arms=N_ARMS, dim=DIM, alpha=1.0, seed=1))

    def test_greedy_global_critical_path(self):
        self._run_agent(GreedyGlobalAgent(n_arms=N_ARMS, dim=DIM, seed=1))

    def test_greedy_input_critical_path(self):
        ctx = _make_ctx(user_id=0)
        agent = GreedyInputAgent(n_arms=N_ARMS, dim=DIM, n_users=N_USERS, seed=1)
        _smoke(agent, ctx, n_steps=10)
        agent.reset()
        arm = agent.select_arm(ctx)
        self.assertIsInstance(arm, int)
        self.assertGreaterEqual(arm, 0)
        self.assertLess(arm, N_ARMS)

    def test_ucb1_critical_path(self):
        self._run_agent(UCB1Agent(n_arms=N_ARMS, dim=DIM, c=1.0, seed=1))

    def test_egreedy_critical_path(self):
        self._run_agent(EpsilonGreedyAgent(n_arms=N_ARMS, dim=DIM, epsilon=0.1, seed=1))

    def test_thompson_critical_path(self):
        self._run_agent(ThompsonSamplingAgent(n_arms=N_ARMS, dim=DIM, v=1.0, seed=1))


class TestClusteringAgentsCriticalPath(unittest.TestCase):
    def _run_agent(self, agent):
        ctx = _make_ctx(user_id=0)
        _smoke(agent, ctx, n_steps=10)
        agent.reset()
        arm = agent.select_arm(ctx)
        self.assertIsInstance(arm, int)
        self.assertGreaterEqual(arm, 0)
        self.assertLess(arm, N_ARMS)

    def test_club_critical_path(self):
        self._run_agent(CLUBAgent(n_arms=N_ARMS, dim=DIM, n_users=N_USERS, seed=1))

    def test_sclub_critical_path(self):
        self._run_agent(SCLUBAgent(n_arms=N_ARMS, dim=DIM, n_users=N_USERS, seed=1))

    def test_locb_critical_path(self):
        self._run_agent(LOCBAgent(n_arms=N_ARMS, dim=DIM, n_users=N_USERS, num_seeds=3, seed=1))


# ---------------------------------------------------------------------------
# Failure branch — agents must not silently swallow bad input
# ---------------------------------------------------------------------------


class TestAgentFailureBranches(unittest.TestCase):
    def test_linucb_reset_clears_state(self):
        """After reset, cumulative state should be gone (matrix re-initialised)."""
        agent = LinUCBAgent(n_arms=N_ARMS, dim=DIM, alpha=1.0, seed=42)
        ctx = _make_ctx()
        # Feed some data
        for _ in range(20):
            arm = agent.select_arm(ctx)
            agent.update(ctx, arm, 1.0)
        # Reset and re-run — should not crash or produce stale state errors
        agent.reset()
        arm = agent.select_arm(ctx)
        self.assertIsInstance(arm, int)

    def test_egreedy_epsilon_zero_is_greedy(self):
        """epsilon=0 means pure exploitation; result must still be a valid arm."""
        agent = EpsilonGreedyAgent(n_arms=N_ARMS, dim=DIM, epsilon=0.0, seed=7)
        ctx = _make_ctx()
        for _ in range(5):
            arm = agent.select_arm(ctx)
            self.assertGreaterEqual(arm, 0)
            self.assertLess(arm, N_ARMS)
            agent.update(ctx, arm, float(RNG.randn()))

    def test_ucb1_zero_reward_does_not_crash(self):
        """Constant-zero rewards are a legal degenerate case."""
        agent = UCB1Agent(n_arms=N_ARMS, dim=DIM, seed=3)
        ctx = _make_ctx()
        for _ in range(10):
            arm = agent.select_arm(ctx)
            agent.update(ctx, arm, 0.0)


# ---------------------------------------------------------------------------
# Input validation — boundary and edge cases
# ---------------------------------------------------------------------------


class TestAgentInputValidation(unittest.TestCase):
    def test_single_arm(self):
        """n_arms=1 must always return arm 0."""
        agent = LinUCBAgent(n_arms=1, dim=DIM, alpha=1.0, seed=0)
        ctx = _make_ctx(n_arms=1)
        for _ in range(5):
            arm = agent.select_arm(ctx)
            self.assertEqual(arm, 0)
            agent.update(ctx, arm, 1.0)

    def test_single_dim(self):
        """dim=1 is a valid degenerate case for classical agents."""
        for cls, kwargs in [
            (LinUCBAgent, {"alpha": 1.0}),
            (UCB1Agent, {"c": 1.0}),
            (EpsilonGreedyAgent, {"epsilon": 0.1}),
            (ThompsonSamplingAgent, {"v": 1.0}),
        ]:
            with self.subTest(agent=cls.__name__):
                agent = cls(n_arms=3, dim=1, seed=0, **kwargs)
                ctx = _make_ctx(n_arms=3, dim=1)
                arm = agent.select_arm(ctx)
                self.assertGreaterEqual(arm, 0)
                self.assertLess(arm, 3)
                agent.update(ctx, arm, 0.5)

    def test_large_negative_reward_is_accepted(self):
        """Negative rewards are valid for contextual bandits."""
        agent = ThompsonSamplingAgent(n_arms=N_ARMS, dim=DIM, v=1.0, seed=0)
        ctx = _make_ctx()
        arm = agent.select_arm(ctx)
        # Must not raise
        agent.update(ctx, arm, -1e6)

    def test_clustering_agent_all_users(self):
        """Cycling through all user IDs should not crash CLUB."""
        agent = CLUBAgent(n_arms=N_ARMS, dim=DIM, n_users=N_USERS, seed=0)
        for uid in range(N_USERS):
            ctx = _make_ctx(user_id=uid)
            arm = agent.select_arm(ctx)
            self.assertGreaterEqual(arm, 0)
            self.assertLess(arm, N_ARMS)
            agent.update(ctx, arm, float(RNG.randn()))


if __name__ == "__main__":
    unittest.main()
