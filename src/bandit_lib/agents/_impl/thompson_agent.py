"""
Thompson Sampling agent for linear contextual bandits — self-contained.

Reference:
    Agrawal & Goyal, "Thompson Sampling for Contextual Bandits with
    Linear Payoffs", ICML 2013.
"""

from typing import Any, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent


class ThompsonSamplingAgent(LegacyBanditAgent):
    def __init__(self, n_arms: int, dim: int, v: float = 1.0, reg: float = 1.0, **kwargs: Any):
        super().__init__(n_arms, dim, v=v, reg=reg, **kwargs)
        self.v = v
        self.reg = reg
        self._A_inv: np.ndarray = np.zeros((n_arms, dim, dim))
        self._b: np.ndarray = np.zeros((n_arms, dim))
        self._theta: np.ndarray = np.zeros((n_arms, dim))
        self._init_params()

    def _init_params(self) -> None:
        for a in range(self.n_arms):
            self._A_inv[a] = np.eye(self.dim) / self.reg
        self._b[:] = 0.0
        self._theta[:] = 0.0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms, candidates = self._resolve_action_context(context, available_actions)
        candidates = candidates.astype(np.float64)
        best_arm, best_val = arms[0], -np.inf
        for local_index, a in enumerate(arms):
            x = candidates[local_index]
            theta_hat = self._A_inv[a] @ self._b[a]
            cov = (self.v**2) * self._A_inv[a]
            try:
                theta_sample = self._rng.multivariate_normal(theta_hat, cov)
            except np.linalg.LinAlgError:
                std = self.v * np.sqrt(np.abs(np.diag(self._A_inv[a])))
                theta_sample = theta_hat + std * self._rng.randn(self.dim)
            val = x @ theta_sample
            if val > best_val:
                best_val = val
                best_arm = a
        return int(best_arm)

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        ctx = context.astype(np.float64)
        x = ctx[action] if ctx.ndim == 2 else ctx
        a = action
        Ainv_x = self._A_inv[a] @ x
        denom = 1.0 + x @ Ainv_x
        self._A_inv[a] -= np.outer(Ainv_x, Ainv_x) / denom
        self._b[a] += reward * x
        self._theta[a] = self._A_inv[a] @ self._b[a]

    def reset(self) -> None:
        self._reset_rng()
        self._init_params()
