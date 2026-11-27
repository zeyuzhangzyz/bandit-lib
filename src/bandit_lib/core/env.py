"""
Abstract base class for bandit environments.

An environment provides context, accepts actions, returns rewards.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable

from .types import (
    ArmContext,
    EventBatch,
    EventObservationBatch,
    ObservationBatch,
    StepResult,
    TaskSet,
)


@runtime_checkable
class TaskSetEnvironment(Protocol):
    """Optional atomic environment protocol for efficient :math:`S_t` runs.

    ``prepare_task_set`` samples aligned observations without resolving an
    action. ``resolve_task_set`` returns one outcome per observation in the
    same order. Implementations may place opaque state in ``batch.token``.
    """

    def reset(self) -> None: ...

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch: ...

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]: ...


@runtime_checkable
class EventBatchEnvironment(Protocol):
    """Optional atomic protocol for repeated task occurrences in one slot."""

    def reset(self) -> None: ...

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch: ...

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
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
