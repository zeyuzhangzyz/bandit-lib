"""Golden-sequence parity tests for the neural agents against their reference code.

The expected action sequences in ``fixtures/neural_reference_actions.json`` were
produced by running the reference implementations (CNN-UCB repository:
``neuralUCB.py``, ``neuralTS.py``, ``neural-epsilon.py``; EE-Net-ICLR-2022:
``EENet.py``) on the stream built by ``_stream`` below, with the initial
weights of the bandit-lib agent (``seed=0``) copied into the reference
network.  The reference NeuralTS design update ``torch.matmul(g, g.T)`` adds
the scalar ``||g||**2`` to every diagonal entry; for the fixture it was
replaced by the elementwise update ``g * g`` that bandit-lib uses (see
``neural_ts_agent.py``).  No reference source is vendored here.

To reproduce the reference conditions the test
* trains on the reference schedule (after the update of 0-based round ``t``
  when ``t % 10 == 0`` for ``t`` below 2000, or 1000 for EE-Net), by calling
  the agent's training method directly with ``train_every`` disabled;
* lets the agent draw its shuffles and Thompson samples from the NumPy and
  PyTorch global streams seeded with ``rng_seed``, as the reference does.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bandit_lib.agents._impl.cnn_epsilon_agent import CNNEpsilonAgent  # noqa: E402
from bandit_lib.agents._impl.cnn_ucb_agent import CNNUCBAgent  # noqa: E402
from bandit_lib.agents._impl.eenet_agent import EENetAgent  # noqa: E402
from bandit_lib.agents._impl.neural_epsilon_agent import NeuralEpsilonAgent  # noqa: E402
from bandit_lib.agents._impl.neural_ts_agent import NeuralTSAgent  # noqa: E402
from bandit_lib.agents._impl.neural_ucb_agent import NeuralUCBAgent  # noqa: E402

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "neural_reference_actions.json").read_text()
)
NEVER = 10**9


@pytest.fixture(autouse=True)
def _restore_global_state():
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        torch.set_num_threads(threads)


def _stream(T: int, K: int, dim: int, seed: int = 0):
    rs = np.random.RandomState(seed)
    theta = rs.randn(dim)
    X = rs.randn(T, K, dim)
    X /= np.linalg.norm(X, axis=2, keepdims=True)
    R = np.zeros((T, K))
    R[np.arange(T), (X @ theta).argmax(1)] = 1.0
    return X.astype(np.float32), R


def _run(agent, X, R, train, cutoff: int, seed: int) -> list[int]:
    agent._rng = np.random.mtrand._rand
    agent._torch_generators["cpu"] = torch.default_generator
    np.random.seed(seed)
    torch.manual_seed(seed)
    actions = []
    for t in range(len(X)):
        a = agent.select_action(X[t])
        actions.append(int(a))
        agent.update(X[t], a, R[t, a])
        if t % (10 if t < cutoff else 100) == 0:
            train(agent)
    return actions


def _case(name):
    return FIXTURE["cases"][name]["ref"]


T, H, K, S = FIXTURE["T"], FIXTURE["hidden"], FIXTURE["n_arms"], FIXTURE["rng_seed"]


def test_neural_ucb_matches_reference() -> None:
    X, R = _stream(T, K, 8)
    agent = NeuralUCBAgent(K, 8, hidden=H, lam=0.1, nu=0.01, lr=0.01, train_every=NEVER, seed=0)
    assert _run(agent, X, R, lambda a: a._retrain(), 2000, S) == _case("neural_ucb")


def test_neural_ts_matches_reference() -> None:
    X, R = _stream(T, K, 8)
    agent = NeuralTSAgent(K, 8, hidden=H, nu=0.1, lr=1e-4, train_every=NEVER, seed=0)
    assert _run(agent, X, R, lambda a: a._train(), 2000, S) == _case("neural_ts")


def test_neural_epsilon_matches_reference() -> None:
    X, R = _stream(T, K, 8)
    agent = NeuralEpsilonAgent(K, 8, hidden=H, p=0.1, lr=1e-3, train_every=NEVER, seed=0)
    assert _run(agent, X, R, lambda a: a._train(), 2000, S) == _case("neural_epsilon")


def test_eenet_matches_reference() -> None:
    case = FIXTURE["cases"]["eenet"]
    d = case["dim"]
    X, R = _stream(T, K, d)
    agent = EENetAgent(
        K, d, hidden=case["hidden"], pool_step_size=10, lr_exploit=0.01, lr_explore=0.001,
        lr_decision=0.001, train_every=NEVER, seed=0,
    )
    assert _run(agent, X, R, lambda a: a._train_all(), 1000, S) == _case("eenet")


def test_cnn_epsilon_trains_on_2d_contexts() -> None:
    """Regression: (C, H, W) contexts used to reach Conv2d without a batch axis."""
    rs = np.random.RandomState(0)
    ctx = rs.randn(3, 1, 8, 8).astype(np.float32)
    agent = CNNEpsilonAgent(3, 64, hidden=64 * 2 * 2, if_2d=True, train_every=1, seed=0)
    a = agent.select_action(ctx)
    agent.update(ctx, a, 1.0)  # trains once
    assert agent._context_list[0].shape == (1, 1, 8, 8)
    assert 0 <= agent.select_action(ctx) < 3


def test_cnn_2d_wrong_hidden_names_the_correct_value() -> None:
    ctx = np.zeros((2, 1, 8, 8), dtype=np.float32)
    agent = CNNUCBAgent(2, 64, hidden=100, if_2d=True, seed=0)
    with pytest.raises(ValueError, match="hidden=256"):
        agent.select_action(ctx)
