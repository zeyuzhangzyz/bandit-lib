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
        """Select one action per task before any task-set feedback is released."""
        return tuple(int(self.select_arm(ctx)) for ctx in contexts)

    def select_decision(self, ctx: ArmContext) -> Decision:
        """Choose one action with optional scores and sampling probabilities.

        The default wraps :meth:`select_arm`, preserving every existing agent.
        Stochastic policies should override this method when exact propensities
        are available.
        """

        return Decision(action=int(self.select_arm(ctx)))

    def select_decisions(self, contexts: Sequence[ArmContext]) -> Tuple[Decision, ...]:
        """Decision-valued batch selection fallback."""

        return tuple(self.select_decision(ctx) for ctx in contexts)

    def update_batch(self, samples: Iterable[Tuple[ArmContext, int, float]]) -> None:
        """Learn from a batch of (ctx, action, reward) tuples observed in one round.

        Default implementation forwards to :meth:`update` per-sample so existing
        agents keep working unchanged. Clustering / graph-based agents can
        override this to defer expensive structure updates (e.g. CLUB graph
        cuts) until the round boundary.
        """
        for ctx, action, reward in samples:
            self.update(ctx, action, reward)

    def update_interactions(self, interactions: Iterable[Interaction]) -> None:
        """Learn from full task-set outcomes.

        The default implementation intentionally delegates to
        :meth:`update_batch`, keeping all existing batch overrides effective.
        Algorithms that need ``StepResult.info`` can override this method.
        """
        interactions = tuple(interactions)
        self.update_batch(
            tuple((item.context, item.action, item.result.reward) for item in interactions)
        )

    def begin_task_set(self, task_set: TaskSet) -> None:
        """Optional boundary hook, called even for an empty task set."""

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
