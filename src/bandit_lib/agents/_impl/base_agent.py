"""
Old-style base agent used by the ``_impl`` layer.

New code should extend ``bandit_lib.core.agent.BaseBanditAgent`` instead,
which uses the ``ArmContext``-based interface (``select_arm`` / ``update``).
The ``AgentAdapter`` in ``bandit_lib.agents.adapter`` bridges the two.
"""

import secrets
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Optional, Sequence

import numpy as np

from ...core._actions import (
    normalize_available_actions,
    resolve_action_candidates,
    resolve_action_ids,
)

_TORCH_RNG_LOCK = threading.RLock()


class LegacyBanditAgent(ABC):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        seed: Optional[int] = None,
        **kwargs: Any,
    ):
        self.n_arms = n_arms
        self.dim = dim
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        self._initial_rng_state = self._rng.get_state()
        self._torch_seed: Optional[int] = None if seed is None else int(seed)
        self._torch_cpu_rng_state = None
        self._torch_generators: dict[str, Any] = {}
        self.config = {"n_arms": n_arms, "dim": dim, "seed": seed, **kwargs}

    def get_name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int: ...

    @abstractmethod
    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None: ...

    @abstractmethod
    def reset(self) -> None: ...

    def _resolve_actions(self, available_actions: Optional[Sequence[int]] = None) -> np.ndarray:
        return normalize_available_actions(available_actions, n_arms=self.n_arms)

    def _resolve_action_context(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return resolve_action_candidates(
            context,
            available_actions,
            n_arms=self.n_arms,
        )

    def _resolve_context_actions(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        return resolve_action_ids(
            context,
            available_actions,
            n_arms=self.n_arms,
        )

    def _reset_rng(self) -> None:
        """Replay this agent's private random stream from construction."""

        self._rng.set_state(self._initial_rng_state)

    def _resolved_torch_seed(self) -> int:
        if self._torch_seed is None:
            self._torch_seed = secrets.randbits(63)
        return self._torch_seed

    @contextmanager
    def _torch_rng_context(self):
        """Run CPU Torch initialization without changing process-global RNG state."""

        import torch

        with _TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
            if self._torch_cpu_rng_state is None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(self._resolved_torch_seed())
                self._torch_cpu_rng_state = generator.get_state()
            torch.random.set_rng_state(self._torch_cpu_rng_state)
            try:
                yield
            finally:
                self._torch_cpu_rng_state = torch.random.get_rng_state()

    def _torch_generator(self, device):
        """Return a private generator for explicit stochastic Torch operations."""

        import torch

        resolved = torch.device(device)
        key = str(resolved)
        generator = self._torch_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=resolved)
            if resolved.type == "cpu" and self._torch_cpu_rng_state is not None:
                generator.set_state(self._torch_cpu_rng_state)
            else:
                generator.manual_seed(self._resolved_torch_seed())
            self._torch_generators[key] = generator
        return generator

    def _reset_torch_rng(self) -> None:
        """Replay private Torch initialization and sampling streams."""

        self._torch_cpu_rng_state = None
        self._torch_generators.clear()

    def __repr__(self) -> str:
        return f"{self.get_name()}(n_arms={self.n_arms}, dim={self.dim})"
