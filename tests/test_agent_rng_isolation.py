"""Regression tests for per-agent random-stream ownership."""

from __future__ import annotations

import numpy as np
import pytest

from bandit_lib.agents.classical import EpsilonGreedyAgent, ThompsonSamplingAgent
from bandit_lib.agents.clustering import (
    COFIBAAgent,
    LOCBAgent,
    UniCornAgent,
    UniSCornAgent,
)
from bandit_lib.core.types import ArmContext
from bandit_lib.experiment.runner import _accepts_keyword


@pytest.fixture(autouse=True)
def _restore_global_numpy_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def _actions_with_global_noise(agent, contexts: tuple[ArmContext, ...]) -> tuple[int, ...]:
    actions = []
    for index, context in enumerate(contexts):
        np.random.seed(10_000 + index)
        np.random.random(37)
        actions.append(agent.select_arm(context))
    return tuple(actions)


def _dense_contexts(*, n_steps: int = 48, n_arms: int = 5, dim: int = 3):
    rng = np.random.RandomState(91)
    return tuple(ArmContext(rng.normal(size=(n_arms, dim))) for _ in range(n_steps))


@pytest.mark.parametrize(
    "factory",
    (
        lambda: EpsilonGreedyAgent(n_arms=5, dim=3, epsilon=1.0, seed=17),
        lambda: ThompsonSamplingAgent(n_arms=5, dim=3, v=1.0, seed=17),
    ),
)
def test_classical_stochastic_agents_are_isolated_and_resettable(factory) -> None:
    contexts = _dense_contexts()
    first = factory()
    second = factory()

    expected = tuple(first.select_arm(context) for context in contexts)
    assert _actions_with_global_noise(second, contexts) == expected

    np.random.seed(123456)
    np.random.random(101)
    first.reset()
    assert tuple(first.select_arm(context) for context in contexts) == expected


@pytest.mark.parametrize("agent_cls", (UniCornAgent, UniSCornAgent))
def test_uniform_identification_agents_own_their_exploration_stream(agent_cls) -> None:
    context = ArmContext(np.ones((5, 3)), user_id=0)
    contexts = (context,) * 48
    first = agent_cls(n_arms=5, dim=3, n_users=4, seed=23)
    second = agent_cls(n_arms=5, dim=3, n_users=4, seed=23)

    expected = tuple(first.select_arm(item) for item in contexts)
    assert _actions_with_global_noise(second, contexts) == expected

    first.reset()
    assert tuple(first.select_arm(item) for item in contexts) == expected


def test_locb_seed_users_are_seeded_per_instance_and_replayed_on_reset() -> None:
    np.random.seed(1)
    first = LOCBAgent(n_arms=5, dim=3, n_users=20, num_seeds=6, seed=29)
    expected = first.inner.seeds

    np.random.seed(999)
    np.random.random(101)
    second = LOCBAgent(n_arms=5, dim=3, n_users=20, num_seeds=6, seed=29)
    np.testing.assert_array_equal(second.inner.seeds, expected)

    np.random.seed(777)
    first.reset()
    np.testing.assert_array_equal(first.inner.seeds, expected)


def test_cofiba_singular_fallback_uses_the_agent_stream() -> None:
    context = ArmContext(np.zeros((5, 3)), user_id=0)
    contexts = (context,) * 48
    first = COFIBAAgent(n_arms=5, dim=3, n_users=4, total_items=5, reg=0.0, seed=31)
    second = COFIBAAgent(n_arms=5, dim=3, n_users=4, total_items=5, reg=0.0, seed=31)

    expected = tuple(first.select_arm(item) for item in contexts)
    assert _actions_with_global_noise(second, contexts) == expected

    first.reset()
    assert tuple(first.select_arm(item) for item in contexts) == expected


def test_builtin_agent_adapter_declares_framework_seed_capability() -> None:
    assert _accepts_keyword(EpsilonGreedyAgent, "seed")
