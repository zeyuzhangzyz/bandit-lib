"""
UniCorn agent — CLUB with exploration-then-exploitation switch.

Reference: ICLR 2025 — "Demystifying …" (UniCorn algorithm).
"""

from typing import Any, Optional, Sequence

import numpy as np

from .club_agent import CLUBAgent


class UniCornAgent(CLUBAgent):
    def __init__(
        self,
        n_arms: int,
        dim: int,
        n_users: int = 50,
        alpha: float = 0.5,
        alpha_cluster: float = 1.75,
        distances: float = 5.0,
        alpha_unicorn: float = 1.4,
        reg: float = 1.0,
        check_interval: int = 1,
        **kwargs: Any,
    ):
        super().__init__(
            n_arms,
            dim,
            n_users=n_users,
            alpha=alpha,
            alpha_cluster=alpha_cluster,
            reg=reg,
            check_interval=check_interval,
            **kwargs,
        )
        self._distances = distances
        self._alpha_unicorn = alpha_unicorn
        self._switch_flag: bool = False
        self._global_t: int = 0

    def _check_switch(self) -> bool:
        threshold = self._distances / 4.0
        for uid in range(self._n_users):
            t_u = int(self._user_t[uid])
            if t_u == 0:
                return False
            cb = self._alpha_unicorn * np.sqrt((1.0 + np.log(1.0 + t_u)) / (1.0 + t_u))
            if cb > threshold:
                return False
        return True

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        if not self._switch_flag:
            actions, _ = self._resolve_action_context(context, available_actions)
            return int(actions[self._rng.randint(len(actions))])
        return super().select_action(context, available_actions, **kwargs)

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        self._global_t += 1
        super().update(context, action, reward, **info)
        if not self._switch_flag:
            self._switch_flag = self._check_switch()

    def reset(self) -> None:
        super().reset()
        self._reset_rng()
        self._switch_flag = False
        self._global_t = 0

    @property
    def has_switched(self) -> bool:
        return self._switch_flag
