"""Core type definitions and dataclasses used throughout the framework."""

from dataclasses import dataclass, field
from enum import Enum, auto
from numbers import Integral
from typing import Any, Dict, Hashable, List, Mapping, Optional, Tuple

import numpy as np

from ._actions import validate_context_action


class AgentFamily(Enum):
    """Coarse algorithm family for grouping in reports."""

    CLASSICAL = auto()  # LinUCB, UCB1, ε-Greedy, Thompson
    CLUSTERING = auto()  # CLUB, SCLUB, LOCB, UniCorn, …
    NEURAL = auto()  # NeuralUCB, EE-Net, …


@dataclass
class ArmContext:
    """Context presented to the agent at one round.

    Attributes
    ----------
    features : np.ndarray, shape ``(n_items, dim)``
        Feature vectors for the available items this round. For legacy dynamic
        menus, a full arm table may instead be paired with
        ``meta["available_actions"]``; those ordered action ids select rows from
        this table. A prefiltered feature table must omit that compatibility mask.
    user_id : int or None
        Index of the arriving user (multi-user envs).
    meta : dict
        Arbitrary extra metadata from the environment.
    task_id : hashable or None
        General task identity. ``user_id`` remains a compatibility view for
        environments whose tasks are users.
    """

    features: np.ndarray
    user_id: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    task_id: Optional[Hashable] = None

    def __post_init__(self) -> None:
        """Expose a legacy user task as generic without assuming the reverse."""
        if self.task_id is None and self.user_id is not None:
            self.task_id = self.user_id


TaskId = Hashable
EventId = Hashable


@dataclass(frozen=True)
class TaskSet:
    """Ordered representation of the mathematical task set :math:`S_t`.

    Order defines alignment between task ids, observations, actions, and
    outcomes. It is also execution order under an event decision barrier.
    """

    task_ids: Tuple[TaskId, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        task_ids = tuple(self.task_ids)
        try:
            unique = set(task_ids)
        except TypeError as exc:
            raise TypeError("task ids must be hashable") from exc
        if len(unique) != len(task_ids):
            raise ValueError("a TaskSet cannot contain duplicate task ids")
        object.__setattr__(self, "task_ids", task_ids)

    def __len__(self) -> int:
        return len(self.task_ids)


@dataclass(frozen=True)
class TaskOccurrence:
    """One arrival event for a task/user.

    ``event_id`` identifies the interaction and is independent of ``task_id``.
    Consequently one user may occur multiple times in the same slot without
    weakening :class:`TaskSet`'s uniqueness invariant.
    """

    event_id: EventId
    task_id: TaskId
    slot_index: int
    ordinal: int
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("slot_index", self.slot_index, 1),
            ("ordinal", self.ordinal, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
                raise ValueError(f"TaskOccurrence.{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        for name, value in (("event_id", self.event_id), ("task_id", self.task_id)):
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError(f"TaskOccurrence.{name} must be hashable") from exc
        object.__setattr__(self, "meta", dict(self.meta or {}))


@dataclass(frozen=True)
class EventBatch:
    """Ordered arrival events belonging to one logical time slot."""

    slot_index: int
    occurrences: Tuple[TaskOccurrence, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.slot_index, bool)
            or not isinstance(self.slot_index, Integral)
            or int(self.slot_index) <= 0
        ):
            raise ValueError("EventBatch.slot_index must be a positive integer")
        slot_index = int(self.slot_index)
        occurrences = tuple(self.occurrences)
        event_ids = tuple(item.event_id for item in occurrences)
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("EventBatch event ids must be unique")
        for ordinal, occurrence in enumerate(occurrences):
            if occurrence.slot_index != slot_index:
                raise ValueError("EventBatch occurrences must belong to its slot")
            if occurrence.ordinal != ordinal:
                raise ValueError("EventBatch occurrence ordinals must match tuple order")
        object.__setattr__(self, "slot_index", slot_index)
        object.__setattr__(self, "occurrences", occurrences)
        object.__setattr__(self, "meta", dict(self.meta or {}))

    def __len__(self) -> int:
        return len(self.occurrences)

    @property
    def task_ids(self) -> Tuple[TaskId, ...]:
        """Occurrence-aligned task ids; duplicates are intentional."""

        return tuple(item.task_id for item in self.occurrences)


@dataclass(frozen=True)
class ObservationBatch:
    """Contexts sampled atomically for one :class:`TaskSet`."""

    task_set: TaskSet
    contexts: Tuple[ArmContext, ...]
    token: Any = None

    def __post_init__(self) -> None:
        contexts = tuple(self.contexts)
        if len(contexts) != len(self.task_set):
            raise ValueError("ObservationBatch contexts must align one-to-one with task ids")
        object.__setattr__(self, "contexts", contexts)


@dataclass(frozen=True)
class EventObservationBatch:
    """Contexts sampled for one :class:`EventBatch`."""

    event_batch: EventBatch
    contexts: Tuple[ArmContext, ...]
    token: Any = None

    def __post_init__(self) -> None:
        contexts = tuple(self.contexts)
        if len(contexts) != len(self.event_batch):
            raise ValueError(
                "EventObservationBatch contexts must align one-to-one with occurrences"
            )
        for occurrence, context in zip(self.event_batch.occurrences, contexts):
            if context.task_id is not None and context.task_id != occurrence.task_id:
                raise ValueError("context.task_id must align with its task occurrence")
        object.__setattr__(self, "contexts", contexts)


@dataclass(frozen=True)
class Decision:
    """One policy decision, optionally carrying its sampling distribution.

    ``probabilities`` records the policy distribution over the presented local
    arms.  It is the propensity source used by logged interactions and replay /
    off-policy evaluation.  Deterministic or legacy policies may omit it.
    ``scores`` is optional diagnostic output and is not interpreted as a
    probability distribution.
    """

    action: int
    probabilities: Optional[np.ndarray] = None
    scores: Optional[np.ndarray] = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.action, bool) or not isinstance(self.action, Integral):
            raise TypeError("Decision.action must be an integer arm index")
        action = int(self.action)
        object.__setattr__(self, "action", action)

        probabilities = self._validated_vector(
            self.probabilities,
            name="Decision.probabilities",
        )
        if probabilities is not None:
            if np.any(probabilities < 0.0) or not np.isclose(
                float(np.sum(probabilities)), 1.0, rtol=1e-7, atol=1e-9
            ):
                raise ValueError("Decision.probabilities must be non-negative and sum to one")
            if not 0 <= action < probabilities.size:
                raise ValueError("Decision.action is outside Decision.probabilities")
            if probabilities[action] <= 0.0:
                raise ValueError("the selected action must have positive probability")

        scores = self._validated_vector(self.scores, name="Decision.scores")
        if scores is not None and not 0 <= action < scores.size:
            raise ValueError("Decision.action is outside Decision.scores")
        if probabilities is not None and scores is not None and probabilities.shape != scores.shape:
            raise ValueError("Decision.probabilities and Decision.scores must have the same shape")

        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "info", dict(self.info or {}))

    @staticmethod
    def _validated_vector(value: Any, *, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        array = np.asarray(value, dtype=float)
        if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be a non-empty finite one-dimensional array")
        array = array.copy()
        array.setflags(write=False)
        return array

    @property
    def propensity(self) -> Optional[float]:
        """Probability assigned to the selected action, when available."""

        if self.probabilities is None:
            return None
        return float(self.probabilities[self.action])


@dataclass
class StepResult:
    """Outcome returned after the environment processes an action.

    Attributes
    ----------
    reward : float
        Observed (possibly noisy) reward.
    opt_reward : float
        Reward of the best available arm (for regret computation).
    opt_action : int or None
        Index of the optimal arm, if known.
    info : dict
        Everything else (expected_reward, user_id, …).
    """

    reward: float
    opt_reward: float
    opt_action: Optional[int] = None
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Interaction:
    """Complete feedback record for one task inside a logical round.

    Unlike the historical ``(context, action, reward)`` tuple this record
    retains the task identity and full :class:`StepResult`, including custom
    environment metadata needed by general-purpose algorithms.
    """

    round_index: int
    task_id: TaskId
    context: ArmContext
    action: int
    result: StepResult
    decision: Optional[Decision] = None
    event_id: Optional[EventId] = None
    slot_index: Optional[int] = None
    event_index: Optional[int] = None

    def __post_init__(self) -> None:
        if self.decision is not None and int(self.action) != self.decision.action:
            raise ValueError("Interaction.action must match Interaction.decision.action")


@dataclass(frozen=True)
class PendingDecision:
    """An action whose outcome has not yet been delivered to the agent."""

    occurrence: TaskOccurrence
    context: ArmContext
    decision: Decision

    def __post_init__(self) -> None:
        if self.context.task_id is not None and self.context.task_id != self.occurrence.task_id:
            raise ValueError("PendingDecision context and occurrence task ids must match")
        validate_context_action(self.decision.action, self.context)


@dataclass
class SingleRunConfig:
    """Full specification of a single experiment run (legacy runner).

    Used by ``experiment.runner`` (v1).  For multi-run experiments use
    ``experiment.config.ExperimentConfig`` instead.

    Every field has a sensible default so you only override what you need.
    """

    # Algorithm
    agent: str = "linucb"
    agent_params: Dict[str, Any] = field(default_factory=dict)

    # Environment
    env: str = "clustering"
    env_params: Dict[str, Any] = field(default_factory=dict)

    # Dimensions (auto-filled from env if omitted)
    n_arms: int = 25
    dim: int = 20
    n_users: int = 50

    # Experiment control
    n_steps: int = 5000
    seed: Optional[int] = None

    # Trackers
    trackers: List[str] = field(default_factory=lambda: ["regret", "reward", "time"])

    # Data pipeline (optional, only for real-data envs)
    data_source: Optional[str] = None
    data_params: Dict[str, Any] = field(default_factory=dict)

    # Arrival model (optional, only for multi-user envs)
    arrival: str = "uniform"
    arrival_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (JSON-friendly)."""
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
            else:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SingleRunConfig":
        """Create from a dict, ignoring unknown keys."""
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})
