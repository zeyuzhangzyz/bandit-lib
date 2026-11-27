"""
User arrival models for multi-user bandit environments.

Controls *which user* appears at each round. Different models simulate
different real-world traffic patterns.

Usage::

    arrival = create_arrival("zipf", n_users=50, s=1.2, seed=42)
    user_id = arrival.next_user()   # draw one user
"""

from abc import ABC, abstractmethod
from typing import Optional, Sequence, Type

import numpy as np


class BaseArrival(ABC):
    """Abstract user arrival model."""

    def __init__(self, n_users: int, seed: Optional[int] = None):
        if isinstance(n_users, bool) or not isinstance(n_users, (int, np.integer)) or n_users <= 0:
            raise ValueError(f"n_users must be a positive integer, got {n_users!r}")
        self.n_users = int(n_users)
        self._rng = np.random.RandomState(seed)

    @abstractmethod
    def next_user(self) -> int:
        """Return the user index for the next round."""
        ...

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset the arrival process."""
        if seed is not None:
            self._rng = np.random.RandomState(seed)


class UniformArrival(BaseArrival):
    """Each user equally likely each round."""

    def next_user(self) -> int:
        return int(self._rng.randint(self.n_users))


class RoundRobinArrival(BaseArrival):
    """Users cycle in order: 0, 1, 2, …, n-1, 0, 1, …"""

    def __init__(self, n_users: int, seed: Optional[int] = None):
        super().__init__(n_users, seed)
        self._idx = 0

    def next_user(self) -> int:
        u = self._idx % self.n_users
        self._idx += 1
        return u

    def reset(self, seed=None):
        super().reset(seed)
        self._idx = 0


class ZipfArrival(BaseArrival):
    """Power-law arrival: a few users appear far more often than others.

    P(user=k) ∝ 1/(k+1)^s   for s > 0.
    """

    def __init__(self, n_users: int, s: float = 1.2, seed: Optional[int] = None):
        super().__init__(n_users, seed)
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"s must be finite and positive, got {s!r}")
        self._s = float(s)
        self._probs = self._make_probs()

    def _make_probs(self):
        w = np.array([1.0 / (k + 1) ** self._s for k in range(self.n_users)])
        return w / w.sum()

    def next_user(self) -> int:
        return int(self._rng.choice(self.n_users, p=self._probs))


class PeriodicArrival(BaseArrival):
    """Users appear in a repeating block pattern with some noise.

    Divides users into ``n_blocks`` groups. At each "epoch" of length
    ``block_len``, one group is active. Within the active group, users
    are sampled uniformly (with ``leak`` probability of sampling from
    any user).
    """

    def __init__(
        self,
        n_users: int,
        n_blocks: int = 5,
        block_len: int = 200,
        leak: float = 0.1,
        seed: Optional[int] = None,
    ):
        super().__init__(n_users, seed)
        if isinstance(n_blocks, bool) or not isinstance(n_blocks, (int, np.integer)):
            raise ValueError("n_blocks must be an integer")
        if not 1 <= n_blocks <= n_users:
            raise ValueError(f"n_blocks must lie in [1, {n_users}]")
        if isinstance(block_len, bool) or not isinstance(block_len, (int, np.integer)):
            raise ValueError("block_len must be an integer")
        if block_len <= 0:
            raise ValueError("block_len must be positive")
        if not np.isfinite(leak) or not 0 <= leak <= 1:
            raise ValueError("leak must lie in [0, 1]")
        self._n_blocks = int(n_blocks)
        self._block_len = int(block_len)
        self._leak = float(leak)
        self._t = 0
        # Assign users to blocks
        self._user_blocks = np.arange(n_users) % n_blocks

    def next_user(self) -> int:
        block = (self._t // self._block_len) % self._n_blocks
        self._t += 1
        if self._rng.rand() < self._leak:
            return int(self._rng.randint(self.n_users))
        candidates = np.where(self._user_blocks == block)[0]
        return int(self._rng.choice(candidates))

    def reset(self, seed=None):
        super().reset(seed)
        self._t = 0


class BurstyArrival(BaseArrival):
    """A random user becomes "hot" for a burst, then a new one is picked.

    Models viral/trending user behaviour.
    """

    def __init__(self, n_users: int, burst_len: int = 50, seed: Optional[int] = None):
        super().__init__(n_users, seed)
        if isinstance(burst_len, bool) or not isinstance(burst_len, (int, np.integer)):
            raise ValueError("burst_len must be an integer")
        if burst_len <= 0:
            raise ValueError("burst_len must be positive")
        self._burst_len = int(burst_len)
        self._current_user = 0
        self._remaining = 0

    def next_user(self) -> int:
        if self._remaining <= 0:
            self._current_user = int(self._rng.randint(self.n_users))
            self._remaining = self._rng.geometric(1.0 / self._burst_len)
        self._remaining -= 1
        return self._current_user

    def reset(self, seed=None):
        super().reset(seed)
        self._remaining = 0


class FrequencyArrival(BaseArrival):
    """Arrival weighted by observed interaction frequency.

    Given a vector of per-user interaction counts, each user's
    probability of arriving is proportional to their count.
    This replicates the empirical user traffic pattern from a
    logged dataset (e.g. MovieLens, Yelp).
    """

    def __init__(
        self, n_users: int, counts: Optional[np.ndarray] = None, seed: Optional[int] = None
    ):
        super().__init__(n_users, seed)
        if counts is not None:
            w = np.asarray(counts, dtype=float)
            if w.shape != (n_users,):
                raise ValueError(f"counts must have shape ({n_users},), got {w.shape}")
            if np.any(~np.isfinite(w)) or np.any(w < 0):
                raise ValueError("counts must be finite and non-negative")
            total = float(w.sum())
            if total <= 0:
                raise ValueError("counts must sum to a positive value")
            self._probs = w / total
        else:
            self._probs = np.ones(n_users) / n_users

    def next_user(self) -> int:
        return int(self._rng.choice(self.n_users, p=self._probs))


class ProbabilityArrival(BaseArrival):
    """Arrival from an explicit per-user probability vector.

    Parameters
    ----------
    probabilities, probs, weights : sequence of float
        Non-negative per-user values. Values are normalized internally, so
        callers may pass either probabilities that sum to one or unnormalized
        traffic weights.
    """

    def __init__(
        self,
        n_users: int,
        probabilities: Optional[Sequence[float]] = None,
        probs: Optional[Sequence[float]] = None,
        weights: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(n_users, seed)
        raw = probabilities if probabilities is not None else probs
        raw = raw if raw is not None else weights
        if raw is None:
            raise ValueError("ProbabilityArrival requires probabilities/probs/weights")
        arr = np.asarray(raw, dtype=float)
        if arr.shape != (n_users,):
            raise ValueError(f"probability vector must have shape ({n_users},), got {arr.shape}")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError("arrival probabilities must be finite and non-negative")
        total = float(arr.sum())
        if total <= 0:
            raise ValueError("arrival probabilities must sum to a positive value")
        self._probs = arr / total

    def next_user(self) -> int:
        return int(self._rng.choice(self.n_users, p=self._probs))


# Registry
ARRIVAL_TABLE = {
    "uniform": UniformArrival,
    "round_robin": RoundRobinArrival,
    "zipf": ZipfArrival,
    "periodic": PeriodicArrival,
    "bursty": BurstyArrival,
    "frequency": FrequencyArrival,
    "probability": ProbabilityArrival,
    "weighted": ProbabilityArrival,
}


def register_arrival(name: str, cls: Optional[Type[BaseArrival]] = None):
    """Register an arrival model under ``name``.

    Usable as ``register_arrival("mine", MyArrival)`` or as a decorator.
    """
    if cls is not None:
        ARRIVAL_TABLE[name] = cls
        return cls

    def _decorator(inner: Type[BaseArrival]) -> Type[BaseArrival]:
        ARRIVAL_TABLE[name] = inner
        return inner

    return _decorator


def unregister_arrival(name: str) -> None:
    ARRIVAL_TABLE.pop(name, None)


def get_arrival(name: str) -> Type[BaseArrival]:
    if name not in ARRIVAL_TABLE:
        raise KeyError(f"Unknown arrival '{name}'. Available: {list(ARRIVAL_TABLE.keys())}")
    return ARRIVAL_TABLE[name]


def list_arrivals() -> list[str]:
    return sorted(ARRIVAL_TABLE.keys())


def create_arrival(name: str, n_users: int, seed: Optional[int] = None, **kwargs) -> BaseArrival:
    """Factory: create an arrival model by name."""
    return get_arrival(name)(n_users=n_users, seed=seed, **kwargs)
