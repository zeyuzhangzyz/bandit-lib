"""Optional-PyTorch regressions for neural-agent random-stream ownership."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bandit_lib.agents.neural import (  # noqa: E402
    CNNEpsilonAgent,
    CNNTSAgent,
    CNNUCBAgent,
    EENetAgent,
    NeuralEpsilonAgent,
    NeuralTSAgent,
    NeuralUCBAgent,
    NeuralUCBIndAgent,
)
from bandit_lib.core.types import ArmContext  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_global_random_states():
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _materialize_lazy_networks(agent) -> None:
    inner = agent.inner
    if hasattr(inner, "_nets") and not inner._nets:
        context = ArmContext(np.ones((3, agent.dim)), user_id=0)
        agent.select_arm(context)


def _network_parameters(agent) -> tuple["torch.Tensor", ...]:
    inner = agent.inner
    modules = []
    for name in ("_func", "_estimator", "_exploit_net", "_explore_net", "_decision_net"):
        module = getattr(inner, name, None)
        if module is not None:
            modules.append(module)
    modules.extend(getattr(inner, "_experts", ()))
    modules.extend(getattr(inner, "_nets", {}).values())
    return tuple(
        value.detach().cpu().clone()
        for module in modules
        for value in module.state_dict().values()
    )


def _assert_parameters_equal(left, right) -> None:
    assert len(left) == len(right)
    assert all(torch.equal(a, b) for a, b in zip(left, right))


def _assert_numpy_states_equal(left, right) -> None:
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    assert left[2:] == right[2:]


NEURAL_FACTORIES = (
    pytest.param(
        lambda: NeuralUCBAgent(n_arms=3, dim=4, hidden=4, train_every=100, seed=17),
        id="neural_ucb",
    ),
    pytest.param(
        lambda: NeuralUCBIndAgent(
            n_arms=3,
            dim=4,
            hidden=4,
            n_users=2,
            train_every=100,
            seed=17,
        ),
        id="neural_ucb_ind",
    ),
    pytest.param(
        lambda: EENetAgent(
            n_arms=3,
            dim=4,
            hidden=4,
            pool_step_size=2,
            train_every=100,
            seed=17,
        ),
        id="eenet",
    ),
    pytest.param(
        lambda: NeuralTSAgent(n_arms=3, dim=4, hidden=4, train_every=100, seed=17),
        id="neural_ts",
    ),
    pytest.param(
        lambda: NeuralEpsilonAgent(
            n_arms=3,
            dim=4,
            hidden=4,
            train_every=100,
            seed=17,
        ),
        id="neural_epsilon",
    ),
    pytest.param(
        lambda: CNNUCBAgent(
            n_arms=3,
            dim=8,
            if_2d=False,
            kernel_s=2,
            train_every=100,
            seed=17,
        ),
        id="cnn_ucb",
    ),
    pytest.param(
        lambda: CNNTSAgent(
            n_arms=3,
            dim=8,
            if_2d=False,
            kernel_s=2,
            train_every=100,
            seed=17,
        ),
        id="cnn_ts",
    ),
    pytest.param(
        lambda: CNNEpsilonAgent(
            n_arms=3,
            dim=8,
            if_2d=False,
            kernel_s=2,
            train_every=100,
            seed=17,
        ),
        id="cnn_epsilon",
    ),
)


@pytest.mark.parametrize("factory", NEURAL_FACTORIES)
def test_neural_initialization_is_seeded_global_safe_and_resettable(factory) -> None:
    torch.manual_seed(101)
    global_before = torch.random.get_rng_state().clone()
    first = factory()
    _materialize_lazy_networks(first)
    assert torch.equal(torch.random.get_rng_state(), global_before)
    expected = _network_parameters(first)

    torch.manual_seed(999)
    torch.rand(101)
    global_before = torch.random.get_rng_state().clone()
    second = factory()
    _materialize_lazy_networks(second)
    assert torch.equal(torch.random.get_rng_state(), global_before)
    _assert_parameters_equal(_network_parameters(second), expected)

    torch.manual_seed(777)
    torch.rand(51)
    global_before = torch.random.get_rng_state().clone()
    first.reset()
    _materialize_lazy_networks(first)
    assert torch.equal(torch.random.get_rng_state(), global_before)
    _assert_parameters_equal(_network_parameters(first), expected)


@pytest.mark.parametrize(
    "factory,dim",
    (
        pytest.param(
            lambda: NeuralEpsilonAgent(
                n_arms=4,
                dim=4,
                hidden=4,
                p=1.0,
                train_every=100,
                seed=23,
            ),
            4,
            id="neural_epsilon",
        ),
        pytest.param(
            lambda: CNNEpsilonAgent(
                n_arms=4,
                dim=8,
                if_2d=False,
                kernel_s=2,
                p=1.0,
                train_every=100,
                seed=23,
            ),
            8,
            id="cnn_epsilon",
        ),
    ),
)
def test_neural_epsilon_exploration_is_numpy_isolated_and_resettable(factory, dim) -> None:
    context = ArmContext(np.ones((4, dim)))
    first = factory()
    second = factory()
    expected = tuple(first.select_arm(context) for _ in range(48))

    actual = []
    for index in range(48):
        np.random.seed(10_000 + index)
        np.random.random(37)
        global_before = np.random.get_state()
        actual.append(second.select_arm(context))
        _assert_numpy_states_equal(np.random.get_state(), global_before)
    assert tuple(actual) == expected

    first.reset()
    assert tuple(first.select_arm(context) for _ in range(48)) == expected


@pytest.mark.parametrize(
    "factory,dim",
    (
        pytest.param(
            lambda: NeuralTSAgent(
                n_arms=4,
                dim=4,
                hidden=4,
                nu=5.0,
                train_every=100,
                seed=29,
            ),
            4,
            id="neural_ts",
        ),
        pytest.param(
            lambda: CNNTSAgent(
                n_arms=4,
                dim=8,
                if_2d=False,
                kernel_s=2,
                nu=5.0,
                train_every=100,
                seed=29,
            ),
            8,
            id="cnn_ts",
        ),
    ),
)
def test_neural_thompson_sampling_is_torch_isolated_and_resettable(factory, dim) -> None:
    rng = np.random.RandomState(71)
    contexts = tuple(ArmContext(rng.normal(size=(4, dim))) for _ in range(24))
    first = factory()
    second = factory()
    expected = tuple(first.select_arm(context) for context in contexts)

    actual = []
    device = second.inner._device
    for index, context in enumerate(contexts):
        torch.manual_seed(20_000 + index)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(20_000 + index)
        torch.rand(37, device=device)
        cpu_before = torch.random.get_rng_state().clone()
        device_before = (
            torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
        )
        actual.append(second.select_arm(context))
        assert torch.equal(torch.random.get_rng_state(), cpu_before)
        if device_before is not None:
            assert torch.equal(torch.cuda.get_rng_state(device), device_before)
    assert tuple(actual) == expected

    first.reset()
    assert tuple(first.select_arm(context) for context in contexts) == expected


def test_neural_training_shuffle_does_not_consume_global_numpy() -> None:
    agent = NeuralUCBIndAgent(
        n_arms=3,
        dim=4,
        hidden=4,
        n_users=1,
        train_every=3,
        train_iters_cap=3,
        seed=31,
    )
    contexts = tuple(
        ArmContext(np.roll(np.eye(3, 4), index, axis=1), user_id=0)
        for index in range(3)
    )
    agent.update(contexts[0], 0, 0.1)
    agent.update(contexts[1], 0, 0.7)

    np.random.seed(12345)
    state_before = np.random.get_state()
    agent.update(contexts[2], 0, 0.3)
    state_after = np.random.get_state()

    _assert_numpy_states_equal(state_after, state_before)
