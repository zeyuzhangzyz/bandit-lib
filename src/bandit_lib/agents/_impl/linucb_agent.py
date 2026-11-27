"""LinUCB agent (disjoint model) — self-contained implementation."""

from typing import Any, Optional, Sequence

import numpy as np

from ..linear_batch import single_disjoint_ucb_action
from .base_agent import LegacyBanditAgent


class LinUCBAgent(LegacyBanditAgent):
    def __init__(self, n_arms: int, dim: int, alpha: float = 1.0, reg: float = 1.0, **kwargs: Any):
        super().__init__(n_arms, dim, alpha=alpha, reg=reg, **kwargs)
        self.alpha = alpha
        self.reg = reg
        self._A_inv = np.zeros((n_arms, dim, dim))
        self._b = np.zeros((n_arms, dim))
        self._theta = np.zeros((n_arms, dim))
        self._init_params()

    def _init_params(self):
        for a in range(self.n_arms):
            self._A_inv[a] = np.eye(self.dim) / self.reg
        self._b[:] = 0.0
        self._theta[:] = 0.0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        ctx = np.asarray(context, dtype=np.float64)
        arms = self._resolve_context_actions(ctx, available_actions)
        inverses = self._A_inv[arms]
        theta = np.einsum("ade,ae->ad", inverses, self._b[arms])
        return single_disjoint_ucb_action(
            ctx,
            arms,
            theta,
            inverses,
            self.alpha,
        )

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any):
        ctx = context.astype(np.float64)
        x = ctx[action] if ctx.ndim == 2 else ctx
        a = action
        Ainv_x = self._A_inv[a] @ x
        denom = 1.0 + x @ Ainv_x
        self._A_inv[a] -= np.outer(Ainv_x, Ainv_x) / denom
        self._b[a] += reward * x
        self._theta[a] = self._A_inv[a] @ self._b[a]

    def reset(self):
        self._init_params()
