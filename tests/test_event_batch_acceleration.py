"""Semantic equivalence and call-count tests for event-batch fast paths."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from bandit_lib import (
    ArmContext,
    EventBatch,
    EventBatchEvaluator,
    ScriptedEventBatches,
    TaskOccurrence,
)
from bandit_lib.agents.classical import (
    LinUCBAgent,
    LinUCBGlobalAgent,
    LinUCBIndAgent,
)
from bandit_lib.agents.clustering import CLUBAgent, SCLUBAgent
from bandit_lib.agents.linear_batch import single_disjoint_ucb_action, single_ucb_action
from bandit_lib.envs.mab import StochasticMABEnv


def _contexts(
    count: int,
    *,
    n_arms: int = 5,
    dim: int = 4,
    n_users: int = 3,
) -> tuple[ArmContext, ...]:
    rng = np.random.RandomState(17)
    return tuple(
        ArmContext(rng.randn(n_arms, dim), user_id=index % n_users)
        for index in range(count)
    )


def _train_scalar(agent, contexts: tuple[ArmContext, ...]) -> None:
    for index, context in enumerate(contexts):
        agent.update(context, index % context.features.shape[0], (index - 3) / 7.0)


def _scalar_ucb_action(features, actions, theta, inverse, alpha) -> int:
    best_action = actions[0]
    best_score = -np.inf
    for action in actions:
        x = features[action] if features.ndim == 2 else features
        score = float(x @ theta) + alpha * np.sqrt(
            max(float(x @ inverse @ x), 0.0)
        )
        if score > best_score:
            best_action = action
            best_score = score
    return int(best_action)


def _scalar_disjoint_ucb_action(
    features, actions, theta_by_action, inverse_by_action, alpha
) -> int:
    best_action = actions[0]
    best_score = -np.inf
    for index, action in enumerate(actions):
        x = features[action] if features.ndim == 2 else features
        score = float(x @ theta_by_action[index]) + alpha * np.sqrt(
            max(float(x @ inverse_by_action[index] @ x), 0.0)
        )
        if score > best_score:
            best_action = action
            best_score = score
    return int(best_action)


def test_single_ucb_action_matches_original_scalar_loop() -> None:
    rng = np.random.RandomState(41)
    features = rng.randn(9, 5)
    theta = rng.randn(5)
    factor = rng.randn(5, 5)
    inverse = np.linalg.inv(factor.T @ factor + np.eye(5))

    for actions in ([0, 1, 2, 3, 4, 5, 6, 7, 8], [7, 2, 5], [3]):
        expected = _scalar_ucb_action(features, actions, theta, inverse, 0.7)
        assert single_ucb_action(features, actions, theta, inverse, 0.7) == expected

    shared_features = rng.randn(5)
    actions = [6, 1, 4]
    expected = _scalar_ucb_action(shared_features, actions, theta, inverse, 0.7)
    assert single_ucb_action(shared_features, actions, theta, inverse, 0.7) == expected


def test_single_disjoint_ucb_action_matches_original_scalar_loop() -> None:
    rng = np.random.RandomState(43)
    features = rng.randn(9, 5)
    factor = rng.randn(9, 5, 5)
    precision = np.einsum("aji,ajk->aik", factor, factor) + np.eye(5)[None]
    inverses = np.linalg.inv(precision)
    theta = rng.randn(9, 5)

    for actions in ([0, 1, 2, 3, 4, 5, 6, 7, 8], [7, 2, 5], [3]):
        action_indices = np.asarray(actions)
        expected = _scalar_disjoint_ucb_action(
            features,
            actions,
            theta[action_indices],
            inverses[action_indices],
            0.7,
        )
        assert (
            single_disjoint_ucb_action(
                features,
                actions,
                theta[action_indices],
                inverses[action_indices],
                0.7,
            )
            == expected
        )

    shared_features = rng.randn(5)
    actions = [6, 1, 4]
    action_indices = np.asarray(actions)
    expected = _scalar_disjoint_ucb_action(
        shared_features,
        actions,
        theta[action_indices],
        inverses[action_indices],
        0.7,
    )
    assert (
        single_disjoint_ucb_action(
            shared_features,
            actions,
            theta[action_indices],
            inverses[action_indices],
            0.7,
        )
        == expected
    )


def test_disjoint_linucb_scalar_selection_matches_original_loop_with_action_mask() -> None:
    agent = LinUCBAgent(n_arms=5, dim=4, alpha=0.7)
    _train_scalar(agent, _contexts(18))
    context = _contexts(1)[0]
    context.meta["available_actions"] = [3, 1, 4]
    arms = np.asarray(context.meta["available_actions"])
    inner = agent.inner
    inverses = inner._A_inv[arms]
    theta = np.einsum("ade,ae->ad", inverses, inner._b[arms])
    expected = _scalar_disjoint_ucb_action(
        context.features,
        arms,
        theta,
        inverses,
        inner.alpha,
    )
    assert agent.select_arm(context) == expected


def test_linucb_ind_scalar_selection_matches_original_loop_with_action_mask() -> None:
    agent = LinUCBIndAgent(n_arms=5, dim=4, n_users=3, alpha=0.7)
    _train_scalar(agent, _contexts(18))
    context = _contexts(1)[0]
    context.meta["available_actions"] = [3, 1, 4]
    inner = agent.inner
    inverse = inner._A_inv[int(context.user_id)]
    theta = inverse @ inner._b[int(context.user_id)]
    expected = _scalar_ucb_action(
        context.features,
        context.meta["available_actions"],
        theta,
        inverse,
        inner.alpha,
    )
    assert agent.select_arm(context) == expected


def test_native_event_batch_coercion_preserves_identity() -> None:
    batch = EventBatch(
        1,
        (
            TaskOccurrence("e0", 0, 1, 0),
            TaskOccurrence("e1", 0, 1, 1),
        ),
    )
    assert EventBatchEvaluator._coerce_event_batch(batch) is batch


def test_builtin_event_batch_is_native_and_private_payload_is_isolated() -> None:
    env = StochasticMABEnv(
        n_arms=2,
        dim=2,
        n_users=1,
        reward_distribution="deterministic",
        arm_means=[0.25, 0.75],
        seed=0,
    )
    batch = EventBatch(
        1,
        (
            TaskOccurrence("e0", 0, 1, 0),
            TaskOccurrence("e1", 0, 1, 1),
        ),
    )
    observations = env.prepare_event_batch(batch)
    observations.contexts[0].features.fill(np.nan)
    results = env.resolve_event_batch(observations, (0, 1))
    assert [item.reward for item in results] == [0.25, 0.75]

    report = EventBatchEvaluator(
        env,
        LinUCBGlobalAgent(n_arms=2, dim=2),
        ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
        require_native_event_batch=True,
    ).run(1)
    assert report["event_batch_meta"]["execution_path"] == "native_event_batch"


def test_linucb_batch_selection_matches_frozen_scalar_selection() -> None:
    train = _contexts(18)
    evaluation = _contexts(23)
    agents = (
        LinUCBAgent(n_arms=5, dim=4, alpha=0.7),
        LinUCBGlobalAgent(n_arms=5, dim=4, alpha=0.7),
        LinUCBIndAgent(n_arms=5, dim=4, n_users=3, alpha=0.7),
    )
    for agent in agents:
        _train_scalar(agent, train)
        expected = tuple(agent.select_arm(context) for context in evaluation)
        assert agent.select_arms(evaluation) == expected


def test_linucb_batch_selection_falls_back_for_action_masks() -> None:
    contexts = list(_contexts(4))
    contexts[2].meta["available_actions"] = [1, 3]
    agent = LinUCBAgent(n_arms=5, dim=4, alpha=0.7)
    expected = tuple(agent.select_arm(context) for context in contexts)
    assert agent.select_arms(contexts) == expected


def test_clustered_batch_selection_falls_back_for_action_masks() -> None:
    features = np.zeros((5, 4), dtype=np.float64)
    features[0] = 100.0
    features[2] = 1.0
    features[4] = 2.0
    contexts = tuple(
        ArmContext(
            features.copy(),
            user_id=index,
            meta={"available_actions": [4, 2]},
        )
        for index in range(2)
    )
    for agent in (
        CLUBAgent(n_arms=5, dim=4, n_users=2, alpha=0.7),
        SCLUBAgent(n_arms=5, dim=4, n_users=2, alpha=0.7),
    ):
        expected = tuple(agent.select_arm(context) for context in contexts)
        assert agent.select_arms(contexts) == expected
        assert set(expected) <= {2, 4}


def test_linucb_disjoint_batch_update_matches_scalar_statistics() -> None:
    contexts = _contexts(24)
    samples = tuple(
        (context, index % 5, (index - 5) / 9.0)
        for index, context in enumerate(contexts)
    )
    batch_agent = LinUCBAgent(n_arms=5, dim=4, alpha=0.7)
    scalar_agent = LinUCBAgent(n_arms=5, dim=4, alpha=0.7)
    batch_agent.update_batch(samples)
    _train_from_samples(scalar_agent, samples)
    np.testing.assert_allclose(batch_agent.inner._A_inv, scalar_agent.inner._A_inv)
    np.testing.assert_allclose(batch_agent.inner._b, scalar_agent.inner._b)
    np.testing.assert_allclose(batch_agent.inner._theta, scalar_agent.inner._theta)


def test_linucb_global_batch_update_matches_scalar_statistics() -> None:
    contexts = _contexts(24)
    samples = tuple(
        (context, index % 5, (index - 5) / 9.0)
        for index, context in enumerate(contexts)
    )
    batch_agent = LinUCBGlobalAgent(n_arms=5, dim=4, alpha=0.7)
    scalar_agent = LinUCBGlobalAgent(n_arms=5, dim=4, alpha=0.7)
    batch_agent.update_batch(samples)
    _train_from_samples(scalar_agent, samples)
    np.testing.assert_allclose(batch_agent.inner._A_inv, scalar_agent.inner._A_inv)
    np.testing.assert_allclose(batch_agent.inner._b, scalar_agent.inner._b)


def test_linucb_ind_batch_update_matches_scalar_statistics() -> None:
    contexts = _contexts(24)
    samples = tuple(
        (context, index % 5, (index - 5) / 9.0)
        for index, context in enumerate(contexts)
    )
    batch_agent = LinUCBIndAgent(n_arms=5, dim=4, n_users=3, alpha=0.7)
    scalar_agent = LinUCBIndAgent(n_arms=5, dim=4, n_users=3, alpha=0.7)
    batch_agent.update_batch(samples)
    _train_from_samples(scalar_agent, samples)
    for user_id in range(3):
        np.testing.assert_allclose(
            batch_agent.inner._A_inv[user_id], scalar_agent.inner._A_inv[user_id]
        )
        np.testing.assert_allclose(
            batch_agent.inner._b[user_id], scalar_agent.inner._b[user_id]
        )


def _train_from_samples(agent, samples) -> None:
    for context, action, reward in samples:
        agent.update(context, action, reward)


def test_club_and_sclub_batch_selection_matches_scalar_selection() -> None:
    train = _contexts(20, n_users=4)
    evaluation = _contexts(31, n_users=4)
    agents = (
        CLUBAgent(n_arms=5, dim=4, n_users=4, alpha=0.7),
        SCLUBAgent(n_arms=5, dim=4, n_users=4, alpha=0.7),
    )
    for agent in agents:
        _train_scalar(agent, train)
        expected = tuple(agent.select_arm(context) for context in evaluation)
        assert agent.select_arms(evaluation) == expected


def test_club_batch_selection_factorizes_once_per_cluster() -> None:
    contexts = _contexts(64, n_users=4)
    agent = CLUBAgent(n_arms=5, dim=4, n_users=4)
    original_inverse = np.linalg.inv
    with patch("numpy.linalg.inv", wraps=original_inverse) as inverse:
        agent.select_arms(contexts)
    assert inverse.call_count == 1


def test_pending_release_does_not_rebuild_covariance() -> None:
    env = StochasticMABEnv(
        n_arms=3,
        dim=4,
        n_users=1,
        reward_distribution="deterministic",
        arm_means=[0.1, 0.2, 0.3],
        seed=0,
    )
    agent = LinUCBIndAgent(n_arms=3, dim=4, n_users=1, alpha=0.7)
    original_inverse = np.linalg.inv
    with patch("numpy.linalg.inv", wraps=original_inverse) as inverse:
        EventBatchEvaluator(
            env,
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0,) * 128,)),
            within_batch_policy="pending_aware",
            feedback_trigger={"kind": "every_events", "period": 1},
        ).run(1)
    assert inverse.call_count == 0
    assert agent._pending_planner.pending_count == 0


def test_club_vectorized_edge_pruning_matches_scalar_predicate() -> None:
    agent = CLUBAgent(n_arms=3, dim=2, n_users=5, alpha_cluster=0.2)
    inner = agent.inner
    inner._user_t[:] = np.array([20, 18, 16, 14, 12])
    inner._user_theta[:] = np.array(
        [[0.0, 0.0], [0.01, 0.0], [1.0, 0.0], [0.0, 1.0], [0.02, 0.01]]
    )
    neighbors = tuple(inner._G.neighbors(0))
    expected_deleted = {
        neighbor for neighbor in neighbors if inner._should_delete_edge(0, neighbor)
    }
    inner._update_graph_and_clusters(0)
    actual_deleted = {
        neighbor for neighbor in neighbors if not inner._G.has_edge(0, neighbor)
    }
    assert actual_deleted == expected_deleted
