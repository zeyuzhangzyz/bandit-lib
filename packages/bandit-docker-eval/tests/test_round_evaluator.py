"""Tests for the round-based evaluator and round-mode runtime path."""

import unittest
from typing import Iterable, List, Tuple

import numpy as np

from bandit_docker_eval.core.tracker import RegretTracker, RewardTracker, TimeTracker
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv
from bandit_docker_eval.envs.participation import (
    BernoulliUniform,
    EmpiricalFrequency,
)
from bandit_docker_eval.metrics.round_evaluator import (
    UPDATE_AT_IMMEDIATE,
    UPDATE_AT_ROUND_END,
    RoundEvaluator,
)
from bandit_docker_eval.runtime import run_evaluation


class _RecordingAgent:
    """Minimal agent that records every (update, update_batch) call."""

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

    def reset(self):
        self.update_calls.clear()
        self.batch_calls.clear()


class _ScriptedParticipation:
    def __init__(self, rounds, n_users):
        self._rounds = [list(values) for values in rounds]
        self._position = 0
        self.n_users = n_users

    def next_round(self):
        if self._position >= len(self._rounds):
            return []
        values = self._rounds[self._position]
        self._position += 1
        return list(values)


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

        # Every non-empty round triggered exactly one batch call.
        non_empty_rounds = [c for c in out["round_meta"]["participants_per_round"] if c > 0]
        self.assertEqual(len(agent.batch_calls), len(non_empty_rounds))
        for batch_size, expected in zip(agent.batch_calls, non_empty_rounds):
            self.assertEqual(batch_size, expected)

        total_steps = sum(out["round_meta"]["participants_per_round"])
        self.assertEqual(out["round_meta"]["total_steps"], total_steps)
        self.assertEqual(out["round_meta"]["execution_path"], "round_multi_arrival")
        self.assertEqual(out["round_meta"]["selection_api"], "select_arm")
        self.assertEqual(out["round_meta"]["feedback_api"], "update_batch")
        self.assertEqual(len(out["regret"]["per_step_regret"]), total_steps)

    def test_current_evaluator_rejects_event_level_immediate(self):
        env = self._make_env()
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = BernoulliUniform(n_users=env.n_users, p=0.5, seed=0)

        with self.assertRaisesRegex(ValueError, "immediate feedback is not supported"):
            RoundEvaluator(
                env=env,
                agent=agent,
                participation=participation,
                trackers=[RegretTracker(), RewardTracker(), TimeTracker()],
                update_at=UPDATE_AT_IMMEDIATE,
            )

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
        ev = RoundEvaluator(env=env, agent=agent, participation=participation,
                            trackers=[RegretTracker(), RewardTracker(), TimeTracker()])
        out = ev.run(n_rounds=10)
        self.assertEqual(out["round_meta"]["total_steps"], 0)
        self.assertEqual(out["regret"]["per_step_regret"], [])
        self.assertEqual(agent.batch_calls, [])
        self.assertEqual(agent.update_calls, [])

    def test_only_pushed_users_appear(self):
        # Tighter check: participation drives env user_ids, env's own arrival
        # is bypassed.
        env = self._make_env(n_users=6)
        observed = []

        class _Tracking(_RecordingAgent):
            def select_arm(self, ctx):
                observed.append(int(ctx.user_id))
                return super().select_arm(ctx)

        agent = _Tracking(n_arms=env.n_arms, dim=env.dim)
        # Use logit_normal sampler that includes everyone with non-trivial prob
        participation = BernoulliUniform(n_users=env.n_users, p=0.7, seed=42)
        RoundEvaluator(env=env, agent=agent, participation=participation).run(n_rounds=30)
        self.assertTrue(set(observed).issubset(set(range(env.n_users))))

    def test_periodic_delivery_uses_global_rounds_and_releases_on_empty_round(self):
        env = self._make_env(n_users=4)
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = _ScriptedParticipation([[0, 1], [], [2], [3]], n_users=4)
        out = RoundEvaluator(
            env=env,
            agent=agent,
            participation=participation,
            feedback_policy={
                "delivery": {"kind": "periodic", "period": 2},
            },
        ).run(4)

        self.assertEqual(out["round_meta"]["participants_per_round"], [2, 0, 1, 1])
        self.assertEqual(out["round_meta"]["feedback_releases_per_round"], [0, 2, 0, 2])
        self.assertEqual(agent.batch_calls, [2, 2])
        self.assertEqual(out["round_meta"]["feedback_released"], 4)

    def test_explicit_policy_rejects_unsupported_delivery_and_horizon_fields(self):
        env = self._make_env(n_users=1)
        agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        participation = _ScriptedParticipation([[0]], n_users=1)
        for policy in (
            {"delivery": "immediate"},
            {"delivery": "stochastic"},
            {"delivery": "round_end", "horizon_end": "drain"},
        ):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                RoundEvaluator(
                    env=env,
                    agent=agent,
                    participation=participation,
                    feedback_policy=policy,
                )

    def test_periodic_and_budgeted_observation_limit_agent_feedback(self):
        env = self._make_env(n_users=1)
        periodic_agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        periodic = RoundEvaluator(
            env=env,
            agent=periodic_agent,
            participation=_ScriptedParticipation([[0], [0], [0], [0]], n_users=1),
            feedback_policy={
                "delivery": "round_end",
                "observation": {"kind": "periodic", "period": 2},
            },
        ).run(4)
        self.assertEqual(len(periodic_agent.update_calls), 2)
        self.assertEqual(periodic["round_meta"]["feedback_unobserved"], 2)

        env = self._make_env(n_users=2)
        budget_agent = _RecordingAgent(n_arms=env.n_arms, dim=env.dim)
        budgeted = RoundEvaluator(
            env=env,
            agent=budget_agent,
            participation=_ScriptedParticipation([[0, 1], [0, 1]], n_users=2),
            feedback_policy={
                "delivery": "round_end",
                "observation": {"kind": "budgeted", "budget": 2},
            },
        ).run(2)
        self.assertEqual(len(budget_agent.update_calls), 2)
        self.assertEqual(budgeted["round_meta"]["feedback_observed"], 2)
        self.assertEqual(budgeted["round_meta"]["feedback_unobserved"], 2)
        self.assertEqual(budgeted["round_meta"]["feedback_cost"], 2)
        self.assertEqual(budgeted["round_meta"]["feedback_budget_remaining"], 0)


class RoundModeRuntimeTests(unittest.TestCase):
    def test_run_evaluation_round_mode_synthetic(self):
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=15,
            n_runs=1,
            n_arms=5,
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params={"p": 0.4},
            update_at="round_end",
            perspectives=["reward", "regret"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        meta = report["meta"]
        self.assertEqual(meta["mode"], "round")
        self.assertEqual(meta["participation"]["name"], "bernoulli_uniform")
        self.assertEqual(meta["participation"]["update_at"], "round_end")
        self.assertIn("linucb", report["results"])
        result = report["results"]["linucb"]
        self.assertIn("round_meta", result)
        self.assertIn("total_interactions", result["round_meta"])
        self.assertIn("avg_participants_per_round", result["round_meta"])
        self.assertIn("per_interaction_ms", result["time"])
        self.assertIn("per_round_ms", result["time"])
        self.assertIn("round_regret_curve", result)
        self.assertEqual(len(result["round_regret_curve"]["mean"]), 15)

    def test_run_evaluation_round_requires_participation_name(self):
        with self.assertRaises(Exception):
            run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                n_steps=5,
                n_runs=1,
                n_arms=5,
                mode="round",
                participation_name=None,
                perspectives=["reward"],
                search_preprocessed=False,
                fallback_data_dir=None,
                log_to_stderr=False,
            )

    def test_run_evaluation_step_mode_unaffected(self):
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=20,
            n_runs=1,
            n_arms=5,
            perspectives=["reward"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        # Default mode is step; meta should reflect that and skip participation.
        self.assertEqual(report["meta"].get("mode"), "step")
        self.assertNotIn("participation", report["meta"])


class EmpiricalFrequencyIntegrationTests(unittest.TestCase):
    def test_empirical_frequency_with_data_counts(self):
        # Sanity: when counts come from data interactions, distribution skews
        # toward heavy-tail users.
        m = EmpiricalFrequency(
            n_users=4,
            counts=[100, 50, 10, 1],
            n_rounds=200,
            seed=0,
        )
        probs = m.get_probabilities()
        # User 0 (heavy) should have noticeably higher prob than user 3.
        self.assertGreater(probs[0], probs[3])

    def test_runtime_plumbs_counts_for_synthetic(self):
        # Synthetic data has no interactions but should still run with explicit
        # counts param.
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=10,
            n_runs=1,
            n_arms=5,
            mode="round",
            participation_name="empirical_frequency",
            participation_params={"counts": [1] * 50, "n_rounds": 10},
            perspectives=["reward"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        self.assertEqual(report["meta"]["mode"], "round")


if __name__ == "__main__":
    unittest.main()
