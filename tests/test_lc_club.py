"""Local certification, full histories, masks and phase transitions."""

import numpy as np
import pytest

from bandit_lib.agents import AGENT_TABLE
from bandit_lib.core.types import ArmContext


def test_main_experiment_thresholds():
    gap = 0.7424621202458749
    assert AGENT_TABLE["lc_club_u"](40, 10, gap=gap).inner.quota == 15685
    assert AGENT_TABLE["lc_club_l"](40, 10, gap=gap).inner.quota == 57859
    phase = AGENT_TABLE["phase_lc_club_l"](40, 10, n_tasks=1000).inner
    assert phase.quota == 6543 and phase._stage_end == 1_774_000
    with pytest.raises(ValueError, match="gap"):
        AGENT_TABLE["lc_club_l"](40, 10)
    with pytest.raises(ValueError, match="gap"):
        AGENT_TABLE["phase_lc_club_l"](40, 10, gap=gap)


@pytest.mark.parametrize("name", ["lc_club_l", "lc_club_u", "phase_lc_club_l", "lc_club_l_pw"])
def test_mask_and_reset(name):
    kw = {} if name.startswith("phase") else {"gap": 1}
    agent = AGENT_TABLE[name](4, 2, n_users=3, seed=17, **kw)
    ctx = ArmContext(np.ones((4, 2)), user_id=0, meta={"available_actions": [3, 1]})

    def replay():
        actions = []
        for _ in range(12):
            a = agent.select_arm(ctx)
            agent.update(ctx, a, 0.5)
            actions.append(a)
        return actions

    actions = replay()
    assert set(actions) == ({3, 1} if name == "lc_club_u" else {3})
    agent.reset()
    assert not agent.inner.neighbors and not agent.inner.counts.any()
    assert replay() == actions
    with pytest.raises(ValueError, match="user_id"):
        agent.select_arm(ArmContext(np.ones((4, 2)), user_id=-1))


def test_direct_edges_are_not_connected_components():
    agent = AGENT_TABLE["lc_club_l"](2, 1, n_users=3, gap=1, noise_bound=0, lambda_proxy=1)
    # At certification, the estimates are -0.4, 0 and +0.4. Only the two short edges pass.
    for u in range(3):
        ctx = ArmContext(np.array([[-1.0], [1.0]]), user_id=u)
        n = agent.inner.quota
        for _ in range(n):
            agent.update(ctx, 1, (u - 1) * 0.4 * (n + 1) / n)
    assert agent.inner.neighbors == {0: {1}, 1: {0, 2}, 2: {1}}
    # New data from 2 affect the center, never the endpoint without a direct link.
    agent.update(ctx, 1, 10)
    assert [agent.select_arm(ArmContext(ctx.features, user_id=u)) for u in range(3)] == [0, 1, 1]


def test_near_ties_follow_the_first_candidate():
    ctx = ArmContext(np.array([[1.0], [1.0 + 1e-14]]), user_id=0)
    assert AGENT_TABLE["lc_club_l"](2, 1, gap=0.5).select_arm(ctx) == 0


def test_provisional_links_never_feed_certified_pools():
    params = dict(n_users=2, gap=1, noise_bound=0, lambda_proxy=1)
    plain = AGENT_TABLE["lc_club_l"](2, 1, **params)
    pw = AGENT_TABLE["lc_club_l_pw"](2, 1, **params)
    features = np.array([[-1.0], [1.0]])
    user, other = [ArmContext(features, user_id=i) for i in range(2)]
    for agent in (plain, pw):
        agent.update(user, 1, -0.02)
        agent.update(other, 1, 0.1)
    # The two histories favor different arms. The provisional pool favors +1.
    assert plain.select_arm(user) == 0 and pw.select_arm(user) == 1
    assert pw.inner.provisional_neighbors == {0: {1}, 1: {0}}
    assert pw.inner.neighbors == {}
    for _ in range(pw.inner.quota - 1):
        pw.update(user, 1, 0.0)
    assert pw.inner.neighbors == {0: set()}
    assert pw.select_arm(user) == 0
    pw.reset()
    assert pw.inner.provisional_neighbors == {}


def test_pairwise_can_share_on_first_arrival_with_a_certified_peer():
    agent = AGENT_TABLE["lc_club_l_pw"](2, 1, n_users=2, gap=2, noise_bound=0, lambda_proxy=1)
    features = np.array([[-1.0], [1.0]])
    agent.update(ArmContext(features, user_id=0), 1, 0.1)
    assert agent.select_arm(ArmContext(features, user_id=1)) == 1
    assert agent.inner.provisional_neighbors[1] == {0}
