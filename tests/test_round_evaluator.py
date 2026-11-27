"""Tests for the round-based evaluator (per-time-slot stochastic arrivals)."""

from __future__ import annotations

import unittest
from typing import Iterable, List, Tuple

import numpy as np

from bandit_lib.core.tracker import RegretTracker, RewardTracker, TimeTracker
from bandit_lib.envs.clustering import ClusteringBanditEnv
from bandit_lib.envs.participation import BernoulliUniform
from bandit_lib.evaluation.round_evaluator import (
    UPDATE_AT_IMMEDIATE,
    UPDATE_AT_ROUND_END,
    RoundEvaluator,
)


class _RecordingAgent:
    """Minimal duck-typed agent that logs every update / update_batch call."""

    def __init__(self, n_arms: int, dim: int, **_):
        self.n_arms = n_arms
        self.dim = dim
        self.update_calls: List[Tuple[int, float]] = []
        self.batch_calls: List[int] = []
        self._rng = np.random.RandomState(0)

    def select_arm(self, ctx) -> int:
        return int(self._rng.randint(ctx.features.shape[0]))

    def update(self, ctx, action, reward):
        self.update_calls.append((int(action), float(reward)))

    def update_batch(self, samples: Iterable):
        samples = list(samples)
        self.batch_calls.append(len(samples))
        for ctx, action, reward in samples:
            self.update_calls.append((int(action), float(reward)))


class RoundEvaluatorTests(unittest.TestCase):
    def _make_env(self, n_users=8, seed=0):
        return ClusteringBanditEnv(
            n_arms=4, dim=4, n_users=n_users, n_clusters=2, total_arms=20, seed=seed
        )

    def test_round_end_calls_update_batch_per_round(self):
        env = self._make_env()
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.5, seed=0)

        ev = RoundEvaluator(
            env=env,
            agent=agent,
            participation=participation,
            trackers=[RegretTracker(), RewardTracker(), TimeTracker()],
            update_at=UPDATE_AT_ROUND_END,
        )
        out = ev.run(n_rounds=20)

        non_empty_rounds = [c for c in out["round_meta"]["participants_per_round"] if c > 0]
        self.assertEqual(len(agent.batch_calls), len(non_empty_rounds))
        for batch_size, expected in zip(agent.batch_calls, non_empty_rounds):
            self.assertEqual(batch_size, expected)

        total_steps = sum(out["round_meta"]["participants_per_round"])
        self.assertEqual(out["round_meta"]["total_steps"], total_steps)
        self.assertEqual(len(out["regret"]["per_step_regret"]), total_steps)

    def test_immediate_calls_update_per_participant(self):
        env = self._make_env()
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.5, seed=0)
        observed_update_counts = []

        class AgentStateTracker:
            name = "agent_state"

            def on_step(self, step, ctx, action, result):
                observed_update_counts.append(len(agent.update_calls))

            def summary(self):
                return {"update_counts": list(observed_update_counts)}

        ev = RoundEvaluator(
            env=env,
            agent=agent,
            participation=participation,
            trackers=[AgentStateTracker()],
            update_at=UPDATE_AT_IMMEDIATE,
        )
        out = ev.run(n_rounds=20)

        total_steps = sum(out["round_meta"]["participants_per_round"])
        self.assertEqual(len(agent.update_calls), total_steps)
        self.assertEqual(agent.batch_calls, [])
        self.assertEqual(observed_update_counts, list(range(1, total_steps + 1)))

    def test_invalid_update_at_raises(self):
        env = self._make_env()
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.5, seed=0)
        with self.assertRaises(ValueError):
            RoundEvaluator(
                env=env,
                agent=agent,
                participation=participation,
                update_at="halfway",
            )

    def test_arrival_restored_after_run(self):
        env = self._make_env()
        original = env._arrival
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.5, seed=0)

        RoundEvaluator(env=env, agent=agent, participation=participation).run(n_rounds=5)
        self.assertIs(env._arrival, original)

    def test_zero_participation_yields_empty_curves(self):
        env = self._make_env()
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.0, seed=0)
        ev = RoundEvaluator(
            env=env,
            agent=agent,
            participation=participation,
            trackers=[RegretTracker(), RewardTracker(), TimeTracker()],
        )
        out = ev.run(n_rounds=10)
        self.assertEqual(out["round_meta"]["total_steps"], 0)
        self.assertEqual(out["regret"]["per_step_regret"], [])
        self.assertEqual(agent.batch_calls, [])
        self.assertEqual(agent.update_calls, [])

    def test_only_pushed_users_appear(self):
        env = self._make_env(n_users=6)
        observed: List[int] = []

        class _Tracking(_RecordingAgent):
            def select_arm(self, ctx):
                observed.append(int(ctx.user_id))
                return super().select_arm(ctx)

        agent = _Tracking(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.7, seed=42)
        RoundEvaluator(env=env, agent=agent, participation=participation).run(n_rounds=30)
        self.assertTrue(set(observed).issubset(set(range(env.n_users))))

    def test_top_level_re_exports(self):
        # Public API of the package (the headline use case for this skill).
        import bandit_lib

        self.assertIs(bandit_lib.RoundEvaluator, RoundEvaluator)
        self.assertIs(bandit_lib.BernoulliUniform, BernoulliUniform)
        self.assertEqual(bandit_lib.UPDATE_AT_ROUND_END, "round_end")


if __name__ == "__main__":
    unittest.main()
