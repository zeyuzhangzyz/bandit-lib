"""Regression tests for dataset-loader random-stream ownership."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from bandit_lib.data.bandit_datasets import (
    BANDIT_DATASET_TABLE,
    CIFAR10_3DBandit,
    CIFAR10Bandit,
    MNIST2DBandit,
    MNISTBandit,
    MovieLensBandit,
    YelpBandit,
)
from bandit_lib.envs.bandit_dataset import BanditDatasetEnv


@pytest.fixture(autouse=True)
def _restore_global_numpy_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def test_environment_seed_replays_a_seeded_loader_after_reset(monkeypatch) -> None:
    class _SeededLoader:
        n_arm = 2
        dim = 8
        seeds = []

        def __init__(self, seed=None):
            self.seeds.append(seed)
            self._rng = np.random.RandomState(seed)

        def step(self):
            return self._rng.normal(size=(self.n_arm, self.dim)), np.array([0.0, 1.0])

    monkeypatch.setitem(BANDIT_DATASET_TABLE, "_seeded_test", _SeededLoader)
    env = BanditDatasetEnv(dataset="_seeded_test", seed=41)

    env.reset()
    expected = env.get_context().features
    np.random.seed(999)
    np.random.random(101)
    env.reset()
    actual = env.get_context().features

    np.testing.assert_array_equal(actual, expected)
    assert _SeededLoader.seeds == [41, 41, 41]


def test_environment_does_not_inject_seed_into_a_strict_third_party_loader(
    monkeypatch,
) -> None:
    class _StrictLoader:
        n_arm = 2
        dim = 2

        def __init__(self):
            pass

        def step(self):
            return np.eye(2), np.array([1.0, 0.0])

    monkeypatch.setitem(BANDIT_DATASET_TABLE, "_strict_test", _StrictLoader)
    env = BanditDatasetEnv(dataset="_strict_test", seed=7)
    env.reset()

    assert env.get_context().features.shape == (2, 2)


@pytest.mark.parametrize("loader_cls", (YelpBandit, MovieLensBandit))
def test_recommendation_menu_sampling_is_isolated_from_global_numpy(
    monkeypatch,
    loader_cls,
) -> None:
    entries = np.asarray(
        [(index, index, 1.0) for index in range(12)] + [(12, 12, 0.0)],
        dtype=float,
    )
    user_features = np.arange(130, dtype=float).reshape(13, 10)
    item_features = np.arange(130, 260, dtype=float).reshape(13, 10)

    def _load(path, *args, **kwargs):
        name = Path(path).name
        if "entry" in name:
            return entries.copy()
        if name.index("users") < name.index("items"):
            return user_features.copy()
        return item_features.copy()

    monkeypatch.setattr(np, "load", _load)
    first = loader_cls(data_dir="unused", seed=43)
    second = loader_cls(data_dir="unused", seed=43)

    expected = tuple(first.step() for _ in range(16))
    actual = []
    for index in range(16):
        np.random.seed(20_000 + index)
        np.random.random(37)
        actual.append(second.step())

    for (expected_x, expected_reward), (actual_x, actual_reward) in zip(expected, actual):
        np.testing.assert_array_equal(actual_x, expected_x)
        np.testing.assert_array_equal(actual_reward, expected_reward)


def test_all_torchvision_loaders_accept_an_explicit_seed() -> None:
    for loader_cls in (MNISTBandit, MNIST2DBandit, CIFAR10Bandit, CIFAR10_3DBandit):
        assert "seed" in inspect.signature(loader_cls).parameters


def test_mnist_shuffle_uses_a_private_torch_generator(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    global_state = torch.random.get_rng_state()

    class _TinyMNIST(torch.utils.data.Dataset):
        def __len__(self):
            return 20

        def __getitem__(self, index):
            return torch.full((1, 28, 28), float(index)), index % 10

    datasets = SimpleNamespace(MNIST=lambda *args, **kwargs: _TinyMNIST())
    transforms = SimpleNamespace(
        Compose=lambda values: values,
        ToTensor=lambda: object(),
        Normalize=lambda *args: object(),
    )
    torchvision = ModuleType("torchvision")
    torchvision.datasets = datasets
    torchvision.transforms = transforms
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)

    try:
        first = MNISTBandit(data_dir="unused", seed=47)
        second = MNISTBandit(data_dir="unused", seed=47)
        expected = tuple(int(np.argmax(first.step()[1])) for _ in range(20))
        actual = []
        for index in range(20):
            torch.manual_seed(30_000 + index)
            torch.rand(31)
            actual.append(int(np.argmax(second.step()[1])))
        assert tuple(actual) == expected
    finally:
        torch.random.set_rng_state(global_state)
