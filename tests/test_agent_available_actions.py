"""Regression tests for direct _impl available_actions handling."""

import unittest

import numpy as np
import pytest

from bandit_lib.agents import AGENT_TABLE
from bandit_lib.core._actions import (
    normalize_available_actions,
    resolve_action_candidates,
    resolve_action_ids,
)
from bandit_lib.core.decision import select_decisions
from bandit_lib.core.types import ArmContext, Decision, PendingDecision, TaskOccurrence

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


NON_NEURAL_AGENT_NAMES = (
    "linucb",
    "linucb_global",
    "linucb_ind",
    "greedy_global",
    "greedy_input",
    "ucb1",
    "egreedy",
    "thompson",
    "periodic_offline",
    "club",
    "sclub",
    "cofiba",
    "unicorn",
    "uniscorn",
    "locb",
    "oracle",
)

NEURAL_AGENT_NAMES = (
    "neural_ucb",
    "neural_ucb_ind",
    "eenet",
    "neural_ts",
    "neural_epsilon",
    "cnn_ucb",
    "cnn_ts",
    "cnn_epsilon",
)


@pytest.mark.parametrize("agent_name", NON_NEURAL_AGENT_NAMES)
@pytest.mark.parametrize("available_actions", ([4, 2], [3]))
def test_registered_non_neural_agent_never_selects_a_masked_action(
    agent_name: str,
    available_actions: list[int],
) -> None:
    features = np.zeros((5, 3), dtype=np.float64)
    features[0] = 100.0
    features[2] = 1.0
    features[4] = 2.0
    context = ArmContext(
        features,
        user_id=0,
        meta={"available_actions": available_actions},
    )
    np.random.seed(0)
    agent = AGENT_TABLE[agent_name](n_arms=5, dim=3, seed=0)

    actions = {agent.select_arm(context) for _ in range(32)}

    assert actions <= set(available_actions)


@pytest.mark.parametrize("agent_name", NON_NEURAL_AGENT_NAMES)
def test_registered_non_neural_agent_accepts_a_prefiltered_local_menu(
    agent_name: str,
) -> None:
    context = ArmContext(
        np.asarray(((1.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        user_id=0,
    )
    np.random.seed(0)
    agent = AGENT_TABLE[agent_name](n_arms=5, dim=3, seed=0)

    actions = {agent.select_arm(context) for _ in range(16)}

    assert actions <= {0, 1}


def test_action_candidate_resolution_preserves_full_permutation_order() -> None:
    features = np.arange(15).reshape(5, 3)
    actions, candidates = resolve_action_candidates(
        features,
        [4, 3, 2, 1, 0],
        n_arms=5,
    )
    np.testing.assert_array_equal(actions, [4, 3, 2, 1, 0])
    np.testing.assert_array_equal(candidates, features[actions])


def test_prefiltered_context_resolves_local_action_ids() -> None:
    actions = resolve_action_ids(
        np.ones((2, 3)),
        None,
        n_arms=5,
    )

    np.testing.assert_array_equal(actions, [0, 1])


def test_prefiltered_context_must_not_repeat_a_global_action_mask() -> None:
    with pytest.raises(ValueError, match="prefiltered contexts must omit"):
        resolve_action_candidates(
            np.ones((2, 3)),
            [4, 2],
            n_arms=5,
        )


@pytest.mark.parametrize(
    ("actions", "error_type"),
    (
        ([], ValueError),
        ([1, 1], ValueError),
        ([True], TypeError),
        ([1.0], TypeError),
        ([-1], ValueError),
        ([5], ValueError),
    ),
)
def test_available_action_validation_rejects_ambiguous_masks(actions, error_type) -> None:
    with pytest.raises(error_type):
        normalize_available_actions(actions, n_arms=5)


def test_selection_boundary_rejects_an_unavailable_action() -> None:
    class _InvalidAgent:
        def select_arm(self, _context: ArmContext) -> int:
            return 0

    context = ArmContext(
        np.eye(3),
        meta={"available_actions": [2, 1]},
    )

    with pytest.raises(ValueError, match="not in context available_actions"):
        select_decisions(_InvalidAgent(), (context,))


def test_selection_boundary_rejects_propensity_on_an_unavailable_action() -> None:
    class _InvalidPolicy:
        def select_decision(self, _context: ArmContext) -> Decision:
            return Decision(2, probabilities=np.asarray((0.2, 0.0, 0.8)))

    context = ArmContext(
        np.eye(3),
        meta={"available_actions": [2, 1]},
    )

    with pytest.raises(ValueError, match="zero for unavailable actions"):
        select_decisions(_InvalidPolicy(), (context,))


def test_selection_boundary_uses_agent_arm_count_for_shared_vector_context() -> None:
    class _SharedContextAgent:
        n_arms = 5

        def select_arm(self, _context: ArmContext) -> int:
            return 4

    decisions = select_decisions(
        _SharedContextAgent(),
        (ArmContext(np.ones(3), meta={"available_actions": [4, 2]}),),
    )

    assert decisions[0].action == 4


def test_pending_decision_accepts_a_masked_shared_vector_action() -> None:
    occurrence = TaskOccurrence("event-0", 0, 1, 0)
    context = ArmContext(
        np.ones(3),
        user_id=0,
        meta={"available_actions": [4, 2]},
    )

    pending = PendingDecision(occurrence, context, Decision(4))

    assert pending.decision.action == 4


def test_epsilon_greedy_prefiltered_menu_has_local_propensities() -> None:
    context = ArmContext(np.ones((2, 3)))
    agent = AGENT_TABLE["egreedy"](n_arms=5, dim=3, epsilon=0.2, seed=0)

    decision = select_decisions(agent, (context,))[0]

    assert decision.action in {0, 1}
    assert decision.probabilities is not None
    assert decision.probabilities.shape == (2,)
    assert np.isclose(np.sum(decision.probabilities), 1.0)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires PyTorch")
@pytest.mark.parametrize("agent_name", NEURAL_AGENT_NAMES)
def test_registered_neural_agent_handles_masked_and_prefiltered_menus(
    agent_name: str,
) -> None:
    features = np.arange(20, dtype=np.float32).reshape(5, 4) / 20.0
    masked = ArmContext(
        features,
        user_id=0,
        meta={"available_actions": [4, 2]},
    )
    local = ArmContext(features[:2], user_id=0)
    agent = AGENT_TABLE[agent_name](
        n_arms=5,
        dim=4,
        n_users=1,
        hidden=8,
        train_every=999,
        max_train_iters=1,
        if_2d=False,
        p=0.0,
        epsilon=0.0,
        nu=0.0,
        K=1,
        trunk_hidden=8,
        pool_step_size=8,
        seed=0,
    )

    assert agent.select_arm(masked) in {2, 4}
    assert agent.select_arm(local) in {0, 1}


@unittest.skipUnless(TORCH_AVAILABLE, "requires PyTorch")
class AvailableActionsSubsetTests(unittest.TestCase):
    def _features(self):
        features = np.zeros((5, 3), dtype=np.float32)
        features[4] = np.ones(3, dtype=np.float32)
        return features

    def _make_reward_net_linear(self, net, dim: int) -> None:
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
            eye = torch.eye(dim, device=net.fc1.weight.device)
            net.fc1.weight[:dim, :dim].copy_(eye)
            net.fc2.weight[0, :dim].fill_(1.0)

    def _make_trunk_linear(self, trunk, dim: int) -> None:
        layer = trunk[0]
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
            eye = torch.eye(dim, device=layer.weight.device)
            layer.weight[:dim, :dim].copy_(eye)

    def test_neural_ucb_ind_scores_only_aligned_available_action_rows(self):
        from bandit_lib.agents._impl.neural_ucb_ind_agent import NeuralUCBIndAgent

        agent = NeuralUCBIndAgent(
            n_arms=5,
            dim=3,
            n_users=1,
            hidden=4,
            nu=0.0,
            train_every=999,
        )
        agent._ensure_user(0)
        self._make_reward_net_linear(agent._nets[0], dim=3)

        for available_actions in ([2, 4], [4, 3, 2, 1, 0]):
            action = agent.select_action(
                self._features(),
                available_actions=available_actions,
                user_id=0,
            )
            self.assertEqual(action, 4)

if __name__ == "__main__":
    unittest.main()
