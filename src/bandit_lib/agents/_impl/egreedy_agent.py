"""
Epsilon-Greedy agent — self-contained implementation.

With probability *epsilon* a random arm is chosen; otherwise the arm
with the highest empirical mean reward is chosen.
"""

from typing import Any, Optional, Sequence

import numpy as np

from .base_agent import LegacyBanditAgent


class EpsilonGreedyAgent(LegacyBanditAgent):
    def __init__(self, n_arms: int, dim: int = 1, epsilon: float = 0.1, **kwargs: Any):
        super().__init__(n_arms, dim, epsilon=epsilon, **kwargs)
        self.epsilon = epsilon
        self._counts: np.ndarray = np.zeros(n_arms, dtype=np.int64)
        self._sum_rewards: np.ndarray = np.zeros(n_arms, dtype=np.float64)

    def select_action(
        self, context: np.ndarray, available_actions: Optional[Sequence[int]] = None, **kwargs: Any
    ) -> int:
        action, _ = self.select_action_with_probabilities(
            context,
            available_actions=available_actions,
            **kwargs,
        )
        return action

    def action_probabilities(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the exact epsilon-greedy distribution over local arms."""

        return self._policy_state(context, available_actions)[2]

    def _policy_state(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]],
    ) -> tuple[np.ndarray, int, np.ndarray]:
        features = np.asarray(context)
        arms = self._resolve_context_actions(features, available_actions)
        counts = self._counts[arms]
        sums = self._sum_rewards[arms]
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        greedy = int(arms[int(np.argmax(means))])
        n_presented = self.n_arms if features.ndim == 1 else int(features.shape[0])
        probabilities = np.zeros(n_presented, dtype=float)
        probabilities[arms] = float(self.epsilon) / len(arms)
        probabilities[greedy] += 1.0 - float(self.epsilon)
        return arms, greedy, probabilities

    def select_action_with_probabilities(
        self,
        context: np.ndarray,
        available_actions: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> tuple[int, np.ndarray]:
        arms, greedy, probabilities = self._policy_state(context, available_actions)
        if self._rng.random_sample() < self.epsilon:
            action = int(self._rng.choice(arms))
        else:
            action = greedy
        return action, probabilities

    def update(self, context: np.ndarray, action: int, reward: float, **info: Any) -> None:
        self._counts[action] += 1
        self._sum_rewards[action] += reward

    def reset(self) -> None:
        self._reset_rng()
        self._counts[:] = 0
        self._sum_rewards[:] = 0.0
