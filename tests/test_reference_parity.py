"""The ``*_released`` presets choose the same arm as the authors' released code.

``fixtures/reference_actions.json`` holds the arms that the released code chose
on small seeded streams (UniCLUB's supplementary code for LinUCB, CLUB, SCLUB,
UniCorn and UniSCorn; github.com/banyikun/LOCB at 7c6ab99 for LOCB). Only the
action indices are stored. Each test replays the same stream through the
bandit-lib preset and requires identical arms in every round, so any change that
moves a preset away from its reference fails here.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from bandit_lib.agents import AGENT_TABLE
from bandit_lib.core.types import ArmContext

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "reference_actions.json").read_text())


def make_stream(seed, n_users, d, K, T, noise):
    """Identical to the generator used to record the fixture."""
    rng = np.random.RandomState(seed)
    centers = rng.normal(size=(4, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    theta = np.repeat(centers, n_users // 4, axis=0)
    users = rng.randint(n_users, size=T)
    items = rng.normal(size=(T, K, d))
    items /= np.linalg.norm(items, axis=2, keepdims=True)
    eps = rng.normal(scale=noise, size=T)
    explore = rng.randint(K, size=T)
    # Arm lengths in [0.5, 1]: with unit-length arms every UCB score is equal at
    # a user's first round, and the argmax then depends on the last bit of the
    # arithmetic, which differs between platforms.
    items *= rng.uniform(0.5, 1.0, size=(T, K, 1))
    return theta, users, items, eps, explore


class _SharedDraws:
    """Uniform-exploration draws shared with the reference run, in order."""

    def __init__(self, draws, seeds=None):
        self._draws = iter(int(x) for x in draws)
        self._seeds = seeds

    def randint(self, *_args, **_kwargs):
        return next(self._draws)

    def choice(self, *_args, **_kwargs):  # LOCB seed users
        return np.asarray(self._seeds, dtype=np.int64)


def _ids(case):
    return f"{case['agent']}-stream{case['stream_seed']}"


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=_ids)
def test_released_preset_matches_reference_actions(case):
    stream = FIXTURE["stream"]
    theta, users, items, eps, explore = make_stream(
        case["stream_seed"], stream["n_users"], stream["d"], stream["K"], stream["T"],
        stream["noise"],
    )
    agent = AGENT_TABLE[case["agent"]](
        n_arms=stream["K"], dim=stream["d"], n_users=stream["n_users"], seed=0, **case["params"]
    )
    inner = agent._inner
    inner._rng = _SharedDraws(explore, case.get("locb_seeds"))
    if "locb_seeds" in case:
        inner._init_state()

    expected = case["actions"]
    for t in range(stream["T"]):
        user = int(users[t])
        context = ArmContext(features=items[t], user_id=user)
        action = agent.select_arm(context)
        assert action == expected[t], f"first difference in round {t + 1}"
        reward = float(items[t][action] @ theta[user]) + float(eps[t])
        agent.update(context, action, reward)


@pytest.mark.parametrize("name", ["linucb_ind", "club", "sclub", "unicorn", "uniscorn", "locb"])
def test_default_agents_use_the_square_root_width(name):
    agent = AGENT_TABLE[name](n_arms=4, dim=3, n_users=8)
    assert agent._inner.sqrt_width if name == "linucb_ind" else agent._inner._sqrt_width


@pytest.mark.parametrize("name", ["lc_club_u", "lc_club_l", "phase_lc_club_l", "lc_club_l_pw"])
def test_lc_club_matches_paper_kernel(name):
    """Replay the paper's Policy.step(trace=True) actions and final direct edges."""
    frozen = json.loads((Path(__file__).parent / "fixtures" / "lc_club.json").read_text())
    stream = frozen["stream"]
    theta, users, items, noise, _ = make_stream(**stream)
    params = {} if name.startswith("phase") else {"gap": frozen["gap"]}
    agent = AGENT_TABLE[name](
        stream["K"], stream["d"], n_users=stream["n_users"], noise_bound=stream["noise"],
        lambda_proxy=frozen["lambda_proxy"], seed=frozen["agent_seed"], **params,
    )
    expected = frozen[name]
    assert len(expected["actions"]) == stream["T"]
    for t, action in enumerate(expected["actions"]):
        ctx = ArmContext(features=items[t], user_id=users[t])
        assert agent.select_arm(ctx) == action, f"first difference in round {t + 1}"
        agent.update(ctx, action, float(items[t, action] @ theta[users[t]] + noise[t]))
    assert agent.inner.quota == expected["quota"]
    assert agent.inner.stage == expected["stage"]
    assert {str(k): sorted(v) for k, v in agent.inner.neighbors.items()} == expected["neighbors"]
    if "provisional" in expected:
        links = agent.inner.provisional_neighbors
        assert {str(k): sorted(v) for k, v in links.items()} == expected["provisional"]
