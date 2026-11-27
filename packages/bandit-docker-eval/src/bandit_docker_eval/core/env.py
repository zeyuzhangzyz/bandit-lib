"""
Abstract base class for bandit environments.

An environment provides context, accepts actions, returns rewards.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable

from .types import ArmContext, ObservationBatch, StepResult, TaskSet


@runtime_checkable
class TaskSetEnvironment(Protocol):
    """Optional atomic environment protocol for efficient :math:`S_t` runs.

    ``prepare_task_set`` must return contexts in exactly the same order as the
    requested task ids.  ``resolve_task_set`` receives the corresponding
    actions and returns one result per context in that order.  Implementations
    may use ``ObservationBatch.token`` for opaque state, but must not require
    the evaluator to know environment internals.
    """

    def reset(self) -> None: ...

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch: ...

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]: ...


class BaseEnvironment(ABC):
    """
    Abstract bandit environment.

    Lifecycle::

        env.reset()
        ctx = env.get_context()       # ArmContext
        result = env.step(action)     # StepResult
    """

    @property
    @abstractmethod
    def n_arms(self) -> int:
        """Number of items presented per round."""
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        """Feature dimension."""
        ...

    @property
    def n_users(self) -> Optional[int]:
        """Total users, or None for single-user envs."""
        return None

    @property
    def current_user_id(self) -> Optional[int]:
        """Index of the user in the current round (set after get_context)."""
        return None

    @abstractmethod
    def reset(self) -> None:
        """Reset state for a fresh experiment."""
        ...

    @abstractmethod
    def get_context(self) -> ArmContext:
        """Return an ArmContext for the current round."""
        ...

    @abstractmethod
    def step(self, action: int) -> StepResult:
        """Execute an action, return StepResult with reward + metadata."""
        ...

    def get_ground_truth(self) -> Optional[Dict[str, Any]]:
        """Return ground-truth info (cluster assignments, thetas, etc.)."""
        return None
