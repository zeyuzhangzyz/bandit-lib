"""
Bandit dataset loaders matching official Ban Yikun implementations.

Each loader class provides:
    - ``n_arm``: number of arms
    - ``dim``:   context dimension per arm
    - ``step()``: returns ``(context, rwd)``
        context: np.ndarray of shape ``(n_arm, dim)`` or ``(n_arm, ...)`` for 2D/3D
        rwd:     np.ndarray of shape ``(n_arm,)`` with one-hot reward

Datasets:
    - MNIST 1D / 2D         (n_arm=10, dim=7840)
    - CIFAR-10 1D / 3D      (n_arm=3,  dim=9216)
    - NotMNIST 1D / 2D      (n_arm=10, dim=7840)
    - Yelp                   (n_arm=10, dim=20)
    - MovieLens              (n_arm=10, dim=20)

References:
    - CNN-UCB: Ban et al., "Multi-facet Contextual Bandits: A Neural Network
      Approach", NeurIPS 2021.
    - EE-Net: Ban & He, "EE-Net: Exploitation-Exploration Neural Network",
      ICLR 2022.
"""

import inspect
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Helper: resolve data root
# ---------------------------------------------------------------------------

_DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_data_dir(data_dir: Optional[str], subdir: str = "") -> Path:
    """Return an absolute Path for the data directory."""
    if data_dir is not None:
        return Path(data_dir)
    return _DEFAULT_DATA_ROOT / subdir


def _torch_data_generator(torch, seed: Optional[int]):
    """Return a private generator without consuming torch's global stream."""

    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(int(seed))
    return generator


# ===================================================================
# MNIST — via torchvision
# ===================================================================


class MNISTBandit:
    """MNIST 1-D disjoint bandit (official load_mnist_1d).

    Each image (784-d) is placed at its arm-specific offset position
    within a (7840,) vector — 10 arms, disjoint model.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        import torch
        from torchvision import datasets, transforms

        data_path = _resolve_data_dir(data_dir, "data")
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        dataset = datasets.MNIST(str(data_path), train=True, download=True, transform=transform)
        self._loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=0,
            generator=_torch_data_generator(torch, seed),
        )
        self._iter: Optional[Iterator] = None
        self.n_arm = 10
        self.dim = 7840  # 784 * 10

    def _ensure_iter(self):
        if self._iter is None:
            self._iter = iter(self._loader)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_iter()
        try:
            x, y = next(self._iter)
        except StopIteration:
            self._iter = iter(self._loader)
            x, y = next(self._iter)
        d = x.numpy()[0].reshape(784)
        target = y.item()
        X_n = np.zeros((self.n_arm, self.dim))
        for i in range(self.n_arm):
            X_n[i, 784 * i : 784 * (i + 1)] = d
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


class MNIST2DBandit:
    """MNIST 2-D bandit for CNN agents (official load_mnist_2d).

    Each arm context has shape (1, 280, 28) — the 28×28 image is placed
    at a vertical offset within a 280×28 canvas.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        import torch
        from torchvision import datasets, transforms

        data_path = _resolve_data_dir(data_dir, "data")
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        dataset = datasets.MNIST(str(data_path), train=True, download=True, transform=transform)
        self._loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=0,
            generator=_torch_data_generator(torch, seed),
        )
        self._iter: Optional[Iterator] = None
        self.n_arm = 10
        self.dim = 7840  # logical dim for parameter sizing

    def _ensure_iter(self):
        if self._iter is None:
            self._iter = iter(self._loader)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_iter()
        try:
            x, y = next(self._iter)
        except StopIteration:
            self._iter = iter(self._loader)
            x, y = next(self._iter)
        d = x.numpy()[0]  # (1, 28, 28)
        target = y.item()
        X_n = []
        for i in range(self.n_arm):
            front = np.zeros((1, 28 * i, 28))
            back = np.zeros((1, 28 * (9 - i), 28))
            X_n.append(np.concatenate((front, d, back), axis=1))
        X_n = np.array(X_n)  # (10, 1, 280, 28)
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


# ===================================================================
# CIFAR-10
# ===================================================================


class CIFAR10Bandit:
    """CIFAR-10 1-D disjoint bandit (official load_cifar10_1d).

    10 classes collapsed to 3 arms via ``int(label / 4)``.
    Disjoint context: 3072-d image placed at offset → total dim=9216.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        import torch
        from torchvision import datasets, transforms

        data_path = _resolve_data_dir(data_dir, "data")
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        dataset = datasets.CIFAR10(str(data_path), train=True, download=True, transform=transform)
        self._loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=0,
            generator=_torch_data_generator(torch, seed),
        )
        self._iter: Optional[Iterator] = None
        self.n_arm = 3
        self.dim = 9216  # 3072 * 3

    def _ensure_iter(self):
        if self._iter is None:
            self._iter = iter(self._loader)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_iter()
        try:
            x, y = next(self._iter)
        except StopIteration:
            self._iter = iter(self._loader)
            x, y = next(self._iter)
        d = x.numpy()[0].reshape(3072)
        target = int(y.item() / 4)  # 10 → 3 classes
        X_n = np.zeros((self.n_arm, self.dim))
        for i in range(self.n_arm):
            X_n[i, 3072 * i : 3072 * (i + 1)] = d
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


class CIFAR10_3DBandit:
    """CIFAR-10 3-D bandit for CNN agents (official load_cifar10_3d).

    Each arm context has shape (3, 96, 32) — the (3, 32, 32) image is
    placed at a vertical offset within a (3, 96, 32) canvas.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        import torch
        from torchvision import datasets, transforms

        data_path = _resolve_data_dir(data_dir, "data")
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        dataset = datasets.CIFAR10(str(data_path), train=True, download=True, transform=transform)
        self._loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=0,
            generator=_torch_data_generator(torch, seed),
        )
        self._iter: Optional[Iterator] = None
        self.n_arm = 3
        self.dim = 9216  # logical dim

    def _ensure_iter(self):
        if self._iter is None:
            self._iter = iter(self._loader)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_iter()
        try:
            x, y = next(self._iter)
        except StopIteration:
            self._iter = iter(self._loader)
            x, y = next(self._iter)
        d = x.numpy()[0]  # (3, 32, 32)
        target = int(y.item() / 4)
        X_n = []
        for i in range(self.n_arm):
            front = np.zeros((3, 32 * i, 32))
            back = np.zeros((3, 32 * (2 - i), 32))
            X_n.append(np.concatenate((front, d, back), axis=1))
        X_n = np.array(X_n)  # (3, 3, 96, 32)
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


# ===================================================================
# NotMNIST
# ===================================================================


class NotMNISTBandit:
    """NotMNIST 1-D disjoint bandit (official load_notmnist).

    Requires ``imagedat.npy`` and ``labeldata.npy`` in data_dir.
    Features are StandardScaler-normalized, labels OrdinalEncoded.
    """

    def __init__(self, data_dir: Optional[str] = None, seed: Optional[int] = None):
        from sklearn.preprocessing import OrdinalEncoder, StandardScaler

        data_path = _resolve_data_dir(data_dir, "CNN-UCB")
        X = np.load(str(data_path / "imagedat.npy"), allow_pickle=True)
        y = np.load(str(data_path / "labeldata.npy"), allow_pickle=True)
        X[np.isnan(X)] = -1

        scaler = StandardScaler()
        X = scaler.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        enc = OrdinalEncoder()
        y = enc.fit_transform(y.reshape(-1, 1)).flatten().astype(int)

        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(X))
        self._X = X[perm]
        self._y = y[perm]
        self._idx = 0
        self.n_arm = 10
        self.dim = 7840  # 784 * 10

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._idx >= len(self._X):
            self._idx = 0
        x = self._X[self._idx].reshape(784)
        target = self._y[self._idx]
        self._idx += 1
        X_n = np.zeros((self.n_arm, self.dim))
        for i in range(self.n_arm):
            X_n[i, 784 * i : 784 * (i + 1)] = x
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


class NotMNIST2DBandit:
    """NotMNIST 2-D bandit for CNN agents (official load_notmnist_2d).

    Same as NotMNISTBandit but returns (n_arm, 1, 280, 28) contexts.
    """

    def __init__(self, data_dir: Optional[str] = None, seed: Optional[int] = None):
        from sklearn.preprocessing import StandardScaler

        data_path = _resolve_data_dir(data_dir, "CNN-UCB")
        X = np.load(str(data_path / "imagedat.npy"), allow_pickle=True)
        y = np.load(str(data_path / "labeldata.npy"), allow_pickle=True)
        X[np.isnan(X)] = -1

        scaler = StandardScaler()
        X = scaler.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(X))
        self._X = X[perm]
        self._y = y[perm].astype(int) if np.issubdtype(y.dtype, np.integer) else y[perm]
        self._idx = 0
        self.n_arm = 10
        self.dim = 7840

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._idx >= len(self._X):
            self._idx = 0
        x = self._X[self._idx].reshape(1, 28, 28)
        target = int(self._y[self._idx])
        self._idx += 1
        X_n = []
        for i in range(self.n_arm):
            front = np.zeros((1, 28 * i, 28))
            back = np.zeros((1, 28 * (9 - i), 28))
            X_n.append(np.concatenate((front, x, back), axis=1))
        X_n = np.array(X_n)
        rwd = np.zeros(self.n_arm)
        rwd[target] = 1
        return X_n, rwd


# ===================================================================
# Yelp
# ===================================================================


class YelpBandit:
    """Yelp bandit (official load_yelp from EE-Net baselines).

    Each round: 9 positive + 1 negative user-item pairs are presented.
    Context = concat(user_feature, item_feature), dim=20.
    """

    def __init__(self, data_dir: Optional[str] = None, seed: Optional[int] = None):
        data_path = _resolve_data_dir(data_dir, "EE-Net-ICLR-2022/data/Yelp")
        self._m = np.load(str(data_path / "yelp_2000users_10000items_entry.npy"))
        self._U = np.load(str(data_path / "yelp_2000users_10000items_features.npy"))
        self._I = np.load(str(data_path / "yelp_10000items_2000users_features.npy"))
        self.n_arm = 10
        self.dim = 20  # user_dim(10) + item_dim(10)
        self._rng = np.random.RandomState(seed)

        self._pos_index = []
        self._neg_index = []
        for row in self._m:
            uid, iid, rating = int(row[0]), int(row[1]), row[2]
            if rating == 1:
                self._pos_index.append((uid, iid))
            else:
                self._neg_index.append((uid, iid))
        self._pos_index = np.array(self._pos_index)
        self._neg_index = np.array(self._neg_index)
        self._p_d = len(self._pos_index)
        self._n_d = len(self._neg_index)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        arm = self._rng.choice(self.n_arm)
        pos = self._pos_index[self._rng.choice(self._p_d, 9, replace=False)]
        neg = self._neg_index[self._rng.choice(self._n_d)]
        X_ind = np.concatenate((pos[:arm], [neg], pos[arm:]), axis=0)
        X = []
        for uid, iid in X_ind:
            X.append(np.concatenate((self._U[uid], self._I[iid])))
        rwd = np.zeros(self.n_arm)
        rwd[arm] = 1
        return np.array(X), rwd


# ===================================================================
# MovieLens
# ===================================================================


class MovieLensBandit:
    """MovieLens bandit (official load_movielen from EE-Net baselines).

    Same structure as YelpBandit: 9 positive + 1 negative per round.
    Context = concat(user_feature, item_feature), dim=20.
    """

    def __init__(self, data_dir: Optional[str] = None, seed: Optional[int] = None):
        data_path = _resolve_data_dir(data_dir, "EE-Net-ICLR-2022/data/MovieLens")
        self._m = np.load(str(data_path / "movie_2000users_10000items_entry.npy"))
        self._U = np.load(str(data_path / "movie_2000users_10000items_features.npy"))
        self._I = np.load(str(data_path / "movie_10000items_2000users_features.npy"))
        self.n_arm = 10
        self.dim = 20
        self._rng = np.random.RandomState(seed)

        self._pos_index = []
        self._neg_index = []
        for row in self._m:
            uid, iid, rating = int(row[0]), int(row[1]), row[2]
            if rating == 1:
                self._pos_index.append((uid, iid))
            else:
                self._neg_index.append((uid, iid))
        self._pos_index = np.array(self._pos_index)
        self._neg_index = np.array(self._neg_index)
        self._p_d = len(self._pos_index)
        self._n_d = len(self._neg_index)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        arm = self._rng.choice(self.n_arm)
        pos = self._pos_index[self._rng.choice(self._p_d, 9, replace=False)]
        neg = self._neg_index[self._rng.choice(self._n_d)]
        X_ind = np.concatenate((pos[:arm], [neg], pos[arm:]), axis=0)
        X = []
        for uid, iid in X_ind:
            X.append(np.concatenate((self._U[uid], self._I[iid])))
        rwd = np.zeros(self.n_arm)
        rwd[arm] = 1
        return np.array(X), rwd


# ===================================================================
# Registry
# ===================================================================

BANDIT_DATASET_TABLE = {
    # 1-D loaders (for linear / fully-connected neural agents)
    "mnist": MNISTBandit,
    "mnist_2d": MNIST2DBandit,
    "cifar10": CIFAR10Bandit,
    "cifar10_3d": CIFAR10_3DBandit,
    "notmnist": NotMNISTBandit,
    "notmnist_2d": NotMNIST2DBandit,
    "yelp": YelpBandit,
    "movielens": MovieLensBandit,
}


def bandit_dataset_accepts_parameter(name: str, parameter: str) -> bool:
    """Return whether a registered loader declares a framework parameter."""

    if name not in BANDIT_DATASET_TABLE:
        raise KeyError(
            f"Unknown bandit dataset '{name}'. Available: {list(BANDIT_DATASET_TABLE.keys())}"
        )
    try:
        parameters = inspect.signature(BANDIT_DATASET_TABLE[name]).parameters
    except (TypeError, ValueError):
        return False
    return parameter in parameters or any(
        value.kind is inspect.Parameter.VAR_KEYWORD for value in parameters.values()
    )

# Metadata for quick lookup
DATASET_META = {
    "mnist": {"n_arm": 10, "dim": 7840, "format": "1d"},
    "mnist_2d": {"n_arm": 10, "dim": 7840, "format": "2d", "shape": (1, 280, 28)},
    "cifar10": {"n_arm": 3, "dim": 9216, "format": "1d"},
    "cifar10_3d": {"n_arm": 3, "dim": 9216, "format": "3d", "shape": (3, 96, 32)},
    "notmnist": {"n_arm": 10, "dim": 7840, "format": "1d"},
    "notmnist_2d": {"n_arm": 10, "dim": 7840, "format": "2d", "shape": (1, 280, 28)},
    "yelp": {"n_arm": 10, "dim": 20, "format": "1d"},
    "movielens": {"n_arm": 10, "dim": 20, "format": "1d"},
}


def create_bandit_dataset(name: str, **kwargs):
    """Instantiate a bandit dataset loader by name."""
    if name not in BANDIT_DATASET_TABLE:
        raise KeyError(
            f"Unknown bandit dataset '{name}'. Available: {list(BANDIT_DATASET_TABLE.keys())}"
        )
    return BANDIT_DATASET_TABLE[name](**kwargs)
