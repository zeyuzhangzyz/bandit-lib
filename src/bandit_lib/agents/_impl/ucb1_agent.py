"""
UCB1 agent (non-contextual) — self-contained implementation.

Classic Upper Confidence Bound strategy::

    score_a = mean_a  +  c * sqrt( log(T) / N_a )

Reference:
    Auer, Cesa-Bianchi, Fischer, "Finite-time Analysis of the
    Multi-armed Bandit Problem", Machine Learning 2002.
"""

from typing import Any, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent


class UCB1Agent(LegacyBanditAgent):
    def __init__(self, n_arms: int, dim: int = 1, c: float = 1.0, **kwargs: Any):
        super().__init__(n_arms, dim, c=c, **kwargs)
        self.c = c
        self._counts: np.ndarray = np.zeros(n_arms, dtype=np.int64)
        self._sum_rewards: np.ndarray = np.zeros(n_arms, dtype=np.float64)
        self._total_steps: int = 0

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        arms = self._resolve_context_actions(context, available_actions)
        for a in arms:
            if self._counts[a] == 0:
                return int(a)
        T = max(self._total_steps, 1)
        means = self._sum_rewards[arms] / self._counts[arms]
        bonuses = self.c * np.sqrt(np.log(T) / self._counts[arms])
        ucb_scores = means + bonuses
        return int(arms[int(np.argmax(ucb_scores))])

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        self._counts[action] += 1
        self._sum_rewards[action] += reward
        self._total_steps += 1

    def reset(self) -> None:
        self._counts[:] = 0
        self._sum_rewards[:] = 0.0
        self._total_steps = 0
