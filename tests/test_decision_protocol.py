"""Contract tests for decision-valued policy selection."""

import unittest
from types import SimpleNamespace

import numpy as np

from bandit_lib.agents.classical import EpsilonGreedyAgent
from bandit_lib.core.decision import detect_selection_api
from bandit_lib.core.feedback import FeedbackPolicy
from bandit_lib.core.types import ArmContext, Decision
from bandit_lib.evaluation.evaluator import Evaluator


class DecisionProtocolTests(unittest.TestCase):
    def test_probability_vector_is_validated_copied_and_read_only(self):
        source = np.array([0.25, 0.75])
        decision = Decision(action=1, probabilities=source, info={"source": "test"})
        source[:] = 0.5

        np.testing.assert_allclose(decision.probabilities, [0.25, 0.75])
        self.assertEqual(decision.propensity, 0.75)
        with self.assertRaises(ValueError):
            decision.probabilities[0] = 1.0
        with self.assertRaises(ValueError):
            Decision(action=0, probabilities=[0.2, 0.2])
        with self.assertRaises(ValueError):
            Decision(action=1, probabilities=[1.0, 0.0])

    def test_epsilon_greedy_exposes_its_exact_sampling_distribution(self):
        agent = EpsilonGreedyAgent(n_arms=4, dim=2, epsilon=0.2)
        decision = agent.select_decision(ArmContext(features=np.ones((4, 2))))

        np.testing.assert_allclose(decision.probabilities, [0.85, 0.05, 0.05, 0.05])
        self.assertGreater(decision.propensity, 0.0)

    def test_decision_output_takes_priority_over_action_only_batch_api(self):
        class Agent:
            def select_decision(self, context):
                return Decision(0, probabilities=[1.0])

            def select_arms(self, contexts):
                return (0,) * len(contexts)

        self.assertEqual(detect_selection_api(Agent()), "select_decision")

    def test_feedback_policy_normalized_form_round_trips(self):
        policy = FeedbackPolicy.from_config(
            {
                "delivery": {"kind": "periodic", "period": 3},
                "observation": {"kind": "budgeted", "budget": 7},
            }
        )
        self.assertEqual(FeedbackPolicy.from_config(policy.to_dict()), policy)
        default = FeedbackPolicy.from_config(None)
        self.assertEqual(FeedbackPolicy.from_config(default.to_dict()), default)

    def test_missing_oracle_reward_is_not_silently_treated_as_zero_regret(self):
        with self.assertRaisesRegex(ValueError, "regret identically zero"):
            Evaluator._normalize_step(SimpleNamespace(reward=0.5))


if __name__ == "__main__":
    unittest.main()
