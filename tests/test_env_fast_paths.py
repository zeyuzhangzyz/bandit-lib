"""Per-step fast paths of the clustering environments keep their observable behaviour."""

import numpy as np
import pytest

from bandit_lib.core.distributions import normalize_rows
from bandit_lib.envs.clustering import ClusteringBanditEnv


def _env(**kw):
    env = ClusteringBanditEnv(n_arms=6, dim=4, n_users=8, n_clusters=2, seed=3, **kw)
    env.reset()
    return env


def test_fresh_candidate_ids_and_indices_format():
    env = _env(candidate_policy="fresh")
    first, second = env.get_context(), None
    env.step(0)
    second = env.get_context()
    assert first.meta["item_indices"] == list(range(6))
    assert first.meta["candidate_ids"] == [f"fresh:1:0:{i}" for i in range(6)]
    assert second.meta["candidate_ids"] == [f"fresh:1:1:{i}" for i in range(6)]


@pytest.mark.parametrize("policy", ["fresh", "fixed_pool"])
def test_agent_cannot_alter_environment_state(policy):
    env = _env(candidate_policy=policy)
    ctx = env.get_context()
    indices = list(ctx.meta["item_indices"])
    ctx.meta["item_indices"].append(99)
    ctx.meta.setdefault("candidate_ids", []).append("x")
    ctx.features[:] = 0.0
    result = env.step(1)
    assert result.info["item_indices"] == indices
    assert "x" not in (result.info["candidate_ids"] or [])
    assert result.opt_reward != 0.0


def test_out_of_range_action_message_unchanged():
    env = _env()
    env.get_context()
    with pytest.raises(ValueError, match=r"action=6 out of \[0, 6\)"):
        env.step(6)
    with pytest.raises(TypeError, match="integer arm index"):
        env.step(True)


def test_normalize_rows_matches_linalg_norm():
    rng = np.random.RandomState(0)
    x = rng.randn(500, 7)
    x[3] = 0.0
    reference = x / np.where(
        np.linalg.norm(x, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(x, axis=1, keepdims=True)
    )
    assert np.array_equal(normalize_rows(x), reference)
    assert np.array_equal(normalize_rows(x, scale=2.5), reference * 2.5)
