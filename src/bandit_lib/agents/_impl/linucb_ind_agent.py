"""LinUCB-ind: one linear model per user, shared across arms.

Reward model:  r_{u,i} = theta_u^T x_i + noise,  where x_i is the item
feature of the selected arm.  Each user ``u`` keeps its own
``A_u`` / ``b_u`` running statistics; arms are ranked by
``x^T theta_u + alpha * sqrt(x^T A_u^{-1} x)``.

Users unseen before are materialised lazily with ``A_u^{-1} = I / reg``.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..linear_batch import single_ucb_action
from .base_agent import LegacyBanditAgent


class LinUCBIndAgent(LegacyBanditAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 0,
        alpha: float = 1.0,
        reg: float = 1.0,
        sqrt_width: bool = True,
        **kwargs: Any,
    ):
        super().__init__(n_arms, dim, alpha=alpha, reg=reg, n_users=n_users, **kwargs)
        self.alpha = alpha
        self.reg = reg
        self.sqrt_width = bool(sqrt_width)
        self.n_users = int(n_users)
        self._A_inv: Dict[int, np.ndarray] = {}
        self._b: Dict[int, np.ndarray] = {}
        self._A_inv_init: Optional[np.ndarray] = None
        self._b_init: Optional[np.ndarray] = None

    def load_prior(self, A_init: np.ndarray, b_init: np.ndarray) -> None:
        """Seed every (future) user's state with the same (A, b)."""
        if A_init.shape != (self.dim, self.dim):
            raise ValueError(f"A_init shape {A_init.shape} != ({self.dim},{self.dim})")
        if b_init.shape != (self.dim,):
            raise ValueError(f"b_init shape {b_init.shape} != ({self.dim},)")
        self._A_inv_init = np.linalg.inv(A_init.astype(np.float64))
        self._b_init = b_init.astype(np.float64).copy()
        self._A_inv.clear()
        self._b.clear()

    def _ensure_user(self, uid: int) -> None:
        if uid in self._A_inv:
            return
        if self._A_inv_init is not None:
            self._A_inv[uid] = self._A_inv_init.copy()
            self._b[uid] = self._b_init.copy()
        else:
            self._A_inv[uid] = np.eye(self.dim) / self.reg
            self._b[uid] = np.zeros(self.dim)

    def select_action(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        user_id: Optional[int] = None,
        **kwargs: Any,
    ) -> int:
        if user_id is None:
            raise ValueError("LinUCB-ind requires user_id in the context.")
        uid = int(user_id)
        self._ensure_user(uid)
        ctx = np.asarray(context, dtype=np.float64)
        arms = self._resolve_context_actions(ctx, available_actions)
        A_inv = self._A_inv[uid]
        theta = A_inv @ self._b[uid]
        return single_ucb_action(ctx, arms, theta, A_inv, self.alpha, sqrt_width=self.sqrt_width)

    def update(
        self,
        context: np.ndarray,
        action: int,
        reward: float,
        user_id: Optional[int] = None,
        **info: Any,
    ) -> None:
        if user_id is None:
            raise ValueError("LinUCB-ind requires user_id in the context.")
        uid = int(user_id)
        self._ensure_user(uid)
        ctx = context.astype(np.float64)
        x = ctx[action] if ctx.ndim == 2 else ctx
        A_inv = self._A_inv[uid]
        Ainv_x = A_inv @ x
        denom = 1.0 + x @ Ainv_x
        A_inv -= np.outer(Ainv_x, Ainv_x) / denom
        self._b[uid] += reward * x

    def reset(self) -> None:
        self._A_inv.clear()
        self._b.clear()
