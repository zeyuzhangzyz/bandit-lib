"""
Abstract base class for all bandit agents.

Every agent must implement ``select_arm``, ``update``, and ``reset``.
"""

from abc import ABC, abstractmethod
from typing import Any, Iterable, Sequence, Tuple

from .types import ArmContext, Decision, Interaction, TaskSet


class BaseBanditAgent(ABC):
    """
    Abstract bandit agent.

    Parameters
    ----------
    n_arms : int
        Number of arms (items) per round.
    dim : int
        Context feature dimension.
    """

    def __init__(self, n_arms: int, dim: int, **kwargs: Any):
        self.n_arms = n_arms
        self.dim = dim
        self._config = {"n_arms": n_arms, "dim": dim, **kwargs}

    @property
    def name(self) -> str:
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def select_arm(self, ctx: ArmContext) -> int:
        """Choose an arm given the current context.

        Parameters
        ----------
        ctx : ArmContext
            Contains ``features`` (n_items, dim), optional ``user_id``.

        Returns
        -------
        int   Arm index in ``[0, n_items)``.
        """
        ...

    @abstractmethod
    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        """Learn from the observed reward."""
        ...

    def select_arms(self, contexts: Sequence[ArmContext]) -> Tuple[int, ...]:
        """Select actions for one task set without exposing intermediate feedback.

        Agents may override this for a vectorized forward pass. The scalar
        fallback preserves compatibility and the task-set decision barrier.
        """
        return tuple(int(self.select_arm(ctx)) for ctx in contexts)

    def select_decision(self, ctx: ArmContext) -> Decision:
        """Choose one action with optional scores and sampling probabilities.

        The default wraps :meth:`select_arm`, so every existing agent remains
        valid. Stochastic policies should override this method and populate
        ``Decision.probabilities`` when exact propensities are available.
        """

        return Decision(action=int(self.select_arm(ctx)))

    def select_decisions(self, contexts: Sequence[ArmContext]) -> Tuple[Decision, ...]:
        """Decision-valued batch selection fallback."""

        return tuple(self.select_decision(ctx) for ctx in contexts)

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        """Apply one task set of feedback; vectorized agents may override."""
        for ctx, action, reward in samples:
            self.update(ctx, action, reward)

    def update_interactions(self, interactions: Iterable[Interaction]) -> None:
        """Learn from full task-set outcomes.

        Agents that need task ids or ``StepResult.info`` can override this
        method.  The default intentionally delegates to ``update_batch`` so
        existing vectorized overrides keep their performance benefit.
        """
        samples = tuple((item.context, item.action, item.result.reward) for item in interactions)
        self.update_batch(samples)

    def begin_task_set(self, task_set: TaskSet) -> None:
        """Optional boundary hook, called even for an empty task set.

        ``end_task_set`` is called only after this hook returns successfully;
        a failed begin does not create an active task-set boundary.
        """

    def end_task_set(self, task_set: TaskSet) -> None:
        """Optional boundary hook after the logical task set is processed."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the agent to its initial state."""
        ...

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_arms(self, ctx: ArmContext) -> int:
        """Return the number of available arms from context."""
        if ctx.features.ndim == 2:
            return ctx.features.shape[0]
        return self.n_arms
