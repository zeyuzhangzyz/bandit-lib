"""LinUCB-global: a single linear model shared across users and arms.

Reward model: ``r ≈ θ^T x_i`` with one global ``(A, b)`` accumulating across
all users and items.  Unlike the 25-slot ``LinUCBAgent``, this version has a
single posterior that every round contributes to.
"""

from typing import Any, Optional, Sequence

import numpy as np

from ..linear_batch import single_ucb_action
from .base_agent import LegacyBanditAgent


class LinUCBGlobalAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        alpha: float = 1.0,
        reg: float = 1.0,
        sqrt_width: bool = True,
        **kwargs: Any,
    ):
        super().__init__(n_arms, dim, alpha=alpha, reg=reg, **kwargs)
        self.alpha = alpha
        self.reg = reg
        self.sqrt_width = bool(sqrt_width)
        self._A_inv = np.eye(dim) / reg
        self._b = np.zeros(dim)

    def load_prior(self, A_init: np.ndarray, b_init: np.ndarray) -> None:
        if A_init.shape != (self.dim, self.dim):
            raise ValueError(f"A_init shape {A_init.shape} != ({self.dim},{self.dim})")
        if b_init.shape != (self.dim,):
            raise ValueError(f"b_init shape {b_init.shape} != ({self.dim},)")
        self._A_inv = np.linalg.inv(A_init.astype(np.float64))
        self._b = b_init.astype(np.float64).copy()

    def select_action(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> int:
        ctx = np.asarray(context, dtype=np.float64)
        arms = self._resolve_context_actions(ctx, available_actions)
        theta = self._A_inv @ self._b
        return single_ucb_action(
            ctx, arms, theta, self._A_inv, self.alpha, sqrt_width=self.sqrt_width
        )

    def update(
        self,
        context: np.ndarray,
        action: int,
        reward: float,
        **info: Any,
    ) -> None:
        ctx = context.astype(np.float64)
        x = ctx[action] if ctx.ndim == 2 else ctx
        Ainv_x = self._A_inv @ x
        denom = 1.0 + x @ Ainv_x
        self._A_inv -= np.outer(Ainv_x, Ainv_x) / denom
        self._b += reward * x

    def reset(self) -> None:
        self._A_inv = np.eye(self.dim) / self.reg
        self._b = np.zeros(self.dim)
