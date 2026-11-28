from unittest.mock import Mock

import numpy as np

from bandit_lib.agents._impl.sclub_agent import SCLUBAgent


def test_sclub_quadratic_width_reproduces_supplementary_code() -> None:
    agent = SCLUBAgent(n_arms=2, dim=1, n_users=1, alpha=0.5, sqrt_width=False)
    agent._cluster_V[0][0, 0] = 3.0
    agent._cluster_b[0][0] = -1.0

    action = agent._recommend(0, np.array([[1.0], [2.0]]))

    assert action == 1


def test_sclub_default_width_is_square_root() -> None:
    agent = SCLUBAgent(n_arms=2, dim=1, n_users=1, alpha=0.5)
    agent._cluster_V[0][0, 0] = 3.0
    agent._cluster_b[0][0] = -1.0

    action = agent._recommend(0, np.array([[1.0], [2.0]]))

    assert action == 0


def test_sclub_incremental_posterior_matches_aggregate_solve() -> None:
    agent = SCLUBAgent(
        n_arms=1,
        dim=2,
        n_users=1,
        incremental_linear_algebra=True,
    )
    contexts = (
        np.array([[1.0, 0.0]]),
        np.array([[0.0, 1.0]]),
        np.array([[1.0, 1.0]]),
    )
    rewards = (0.5, -0.25, 0.75)
    assert len(contexts) == len(rewards)
    for context, reward in zip(contexts, rewards):
        agent.update(context, action=0, reward=reward, user_id=0)

    expected_user = np.linalg.solve(
        np.eye(2) * agent._reg + agent._V_prior + agent._user_V[0],
        agent._b_prior + agent._user_b[0],
    )
    expected_cluster = np.linalg.solve(
        np.eye(2) * agent._reg + agent._V_prior + agent._cluster_V[0],
        agent._b_prior + agent._cluster_b[0],
    )
    np.testing.assert_allclose(agent._user_theta[0], expected_user, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        agent._cluster_theta_estimate[0], expected_cluster, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        agent._user_Sinv[0],
        np.linalg.inv(np.eye(2) * agent._reg + agent._V_prior + agent._user_V[0]),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        agent._cluster_Sinv[0],
        np.linalg.inv(np.eye(2) * agent._reg + agent._V_prior + agent._cluster_V[0]),
        rtol=1e-10,
        atol=1e-10,
    )


def test_sclub_normalizes_theta_for_split_decisions() -> None:
    agent = SCLUBAgent(
        n_arms=1,
        dim=2,
        n_users=2,
        alpha_cluster=0.2,
    )
    agent._global_t = 200
    agent._user_t[:] = 100
    agent._user_theta[0] = np.array([1.0, 0.0])
    agent._cluster_t[0] = 200
    agent._cluster_b[0] = np.array([10.0, 0.0])
    agent._recompute_cluster_theta(0)

    assert not agent._should_split(0, 0)


def test_sclub_frequency_split_compares_each_user_not_the_average() -> None:
    agent = SCLUBAgent(
        n_arms=1,
        dim=2,
        n_users=3,
        alpha_cluster=100.0,
        alpha_prob=1.75,
    )
    agent._global_t = 10_000
    agent._user_t[:] = np.array([3_000, 1_000, 5_000])
    agent._user_theta[:] = np.array([1.0, 0.0])
    agent._cluster_t[0] = 9_000
    agent._cluster_b[0] = np.array([1.0, 0.0])
    agent._recompute_cluster_theta(0)

    assert agent._should_split(0, 0)


def test_new_split_cluster_is_unchecked_until_next_service() -> None:
    agent = SCLUBAgent(n_arms=1, dim=1, n_users=2)
    agent._should_split = Mock(return_value=True)

    agent._split(0)

    new_cid = int(agent._user_cluster[0])
    assert new_cid != 0
    assert agent._cluster_checks[new_cid] == {0: False}


def test_checked_cluster_index_survives_split_of_one_checked_user() -> None:
    agent = SCLUBAgent(n_arms=1, dim=1, n_users=2)
    agent._cluster_checks[0] = {0: True, 1: True}
    agent._cluster_checked_count[0] = 2
    agent._cluster_fully_checked.add(0)
    agent._should_split = Mock(return_value=True)

    agent._split(0)

    assert agent._cluster_checked_count[0] == 1
    assert 0 in agent._cluster_fully_checked


def test_merge_runs_each_round_not_only_at_phase_boundaries() -> None:
    agent = SCLUBAgent(n_arms=1, dim=1, n_users=1)
    agent._merge = Mock()

    agent.update(
        context=np.array([[1.0]]),
        action=0,
        reward=1.0,
        user_id=0,
    )

    agent._merge.assert_called_once_with()


def test_vectorized_merge_preserves_ordered_supplementary_decisions() -> None:
    agent = SCLUBAgent(
        n_arms=1,
        dim=2,
        n_users=4,
        alpha_cluster=1.0,
        alpha_prob=1.75,
    )
    directions = (
        np.array([1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )
    agent._global_t = 400
    agent._clusters = {cid: {cid} for cid in range(4)}
    agent._user_cluster = np.arange(4, dtype=np.int64)
    agent._cluster_V = {cid: np.zeros((2, 2)) for cid in range(4)}
    agent._cluster_b = {cid: direction.copy() for cid, direction in enumerate(directions)}
    agent._cluster_t = {cid: 100 for cid in range(4)}
    agent._cluster_theta_estimate = {
        cid: direction.copy() for cid, direction in enumerate(directions)
    }
    agent._cluster_checks = {cid: {cid: True} for cid in range(4)}

    agent._merge()

    assert agent._clusters == {0: {0, 1}, 2: {2, 3}}
    np.testing.assert_array_equal(agent._user_cluster, np.array([0, 0, 2, 2]))
