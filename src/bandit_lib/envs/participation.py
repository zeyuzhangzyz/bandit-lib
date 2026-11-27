"""User participation models for round-based bandit evaluation.

Where :mod:`bandit_lib.envs.arrival` answers *"which single user appears
next?"*, this module answers *"in this time slot, which subset of users
participate?"*. The two are orthogonal: arrival drives the legacy
step-mode evaluator (one user per step), while participation drives the
round-based evaluator in :mod:`bandit_lib.evaluation.round_evaluator`.

Real-world contextual bandits rarely see one user per step — instead, each
time slot has a *random* number of users that happen to interact with the
system simultaneously. Three built-in models cover the common cases:

* ``bernoulli_uniform``       — every user has the same per-slot probability
  ``p`` of participating.
* ``bernoulli_distribution``  — per-user probabilities ``p_i`` are drawn from
  a parameter distribution (Beta, Uniform, LogitNormal, TruncatedNormal) so
  the simulation is heterogeneous (a few "power users", many casuals).
* ``empirical_frequency``     — ``p_i`` is computed from observed interaction
  counts so the simulation matches the empirical traffic of a logged dataset
  (MovieLens, Yelp, …).

Custom subclasses can be plugged in via :func:`register_participation` (or a
``bandit_lib.participation`` entry point), exactly mirroring how agents are
registered. This is intentionally API-compatible with the participation
registry shipped by :mod:`bandit_docker_eval` so user code that targets the
docker harness also works with the bare library.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from ..core.types import TaskSet


class TaskSetSchedule(ABC):
    """General scheduler for the active task set :math:`S_t`.

    A schedule knows *which* tasks are active. It does not know how an
    environment represents observations or how an agent learns. Task ids may
    be any hashable values; integer ids remain the efficient default.
    """

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        task_ids: Optional[Sequence[Hashable]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if task_ids is None:
            if n_tasks is None or int(n_tasks) <= 0:
                raise ValueError("provide positive n_tasks or non-empty task_ids")
            ids: Tuple[Hashable, ...] = tuple(range(int(n_tasks)))
        else:
            ids = tuple(task_ids)
            if not ids:
                raise ValueError("task_ids must not be empty")
            if len(set(ids)) != len(ids):
                raise ValueError("task_ids must be unique")
            if n_tasks is not None and int(n_tasks) != len(ids):
                raise ValueError("n_tasks must match len(task_ids)")
        self.task_ids = ids
        self.n_tasks = len(ids)
        # Compatibility for existing multi-user environments/evaluators.
        self.n_users = self.n_tasks
        self._rng = np.random.RandomState(seed)
        self._round = 0

    @abstractmethod
    def next_task_set(self) -> TaskSet:
        """Return the active tasks for the next logical round."""
        ...

    def next_round(self) -> List[Hashable]:
        """Compatibility view used by the historical round evaluator."""
        return list(self.next_task_set().task_ids)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._round = 0

    def get_probabilities(self) -> Optional[np.ndarray]:
        return None


class ParticipationModel(TaskSetSchedule):
    """Abstract per-round (per-time-slot) participation model.

    Subclasses must implement :meth:`next_round`, which returns the list of
    user indices participating in the upcoming time slot.
    """

    def __init__(self, n_users: int, seed: Optional[int] = None):
        super().__init__(n_tasks=n_users, seed=seed)

    @abstractmethod
    def next_round(self) -> List[int]:
        """Return the list of participating user ids for the next round."""
        ...

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal state. ``seed=None`` keeps the existing RNG state."""
        super().reset(seed=seed)

    def get_probabilities(self) -> Optional[np.ndarray]:
        """Return per-user probabilities if the model exposes them.

        Used for diagnostics (e.g. logged in report metadata). Subclasses whose
        participation pattern is not a simple Bernoulli vector return ``None``.
        """
        return None

    def next_task_set(self) -> TaskSet:
        return TaskSet(tuple(self.next_round()))


class SequentialTasks(TaskSetSchedule):
    """Singleton schedule with optional blocks of repeated task interaction.

    ``rounds_per_task=1`` is sequential multi-task learning. Values greater
    than one recover the common meta-learning protocol that interacts with a
    task for a block before moving to the next task.
    """

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        task_ids: Optional[Sequence[Hashable]] = None,
        rounds_per_task: int = 1,
        cycle: bool = True,
        shuffle: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(n_tasks=n_tasks, task_ids=task_ids, seed=seed)
        if int(rounds_per_task) <= 0:
            raise ValueError("rounds_per_task must be positive")
        self.rounds_per_task = int(rounds_per_task)
        self.cycle = bool(cycle)
        self.shuffle = bool(shuffle)
        self._base_order = tuple(self.task_ids)
        self._order: List[Hashable] = []
        self._position = 0
        self._repeat = 0
        self._start_cycle()

    def _start_cycle(self) -> None:
        self._order = list(self._base_order)
        if self.shuffle:
            self._rng.shuffle(self._order)
        self._position = 0
        self._repeat = 0

    def next_task_set(self) -> TaskSet:
        if self._position >= len(self._order):
            if not self.cycle:
                raise StopIteration
            self._start_cycle()
        task_id = self._order[self._position]
        self._repeat += 1
        if self._repeat >= self.rounds_per_task:
            self._position += 1
            self._repeat = 0
        self._round += 1
        return TaskSet((task_id,), {"schedule": "sequential"})

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        self._start_cycle()


class ScriptedTaskSets(TaskSetSchedule):
    """Replay arbitrary task sets exactly as supplied by the caller."""

    def __init__(
        self,
        n_tasks: Optional[int] = None,
        *,
        task_sets: Sequence[Sequence[Hashable]],
        task_ids: Optional[Sequence[Hashable]] = None,
        cycle: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(n_tasks=n_tasks, task_ids=task_ids, seed=seed)
        if not task_sets:
            raise ValueError("task_sets must not be empty")
        allowed = set(self.task_ids)
        self._task_sets = tuple(TaskSet(tuple(values)) for values in task_sets)
        unknown = {
            task_id
            for task_set in self._task_sets
            for task_id in task_set.task_ids
            if task_id not in allowed
        }
        if unknown:
            raise ValueError(f"task_sets contain unknown task ids: {sorted(unknown, key=str)}")
        self.cycle = bool(cycle)
        self._position = 0

    def next_task_set(self) -> TaskSet:
        if self._position >= len(self._task_sets):
            if not self.cycle:
                raise StopIteration
            self._position = 0
        task_set = self._task_sets[self._position]
        self._position += 1
        self._round += 1
        return task_set

    def reset(self, seed: Optional[int] = None) -> None:
        super().reset(seed=seed)
        self._position = 0


class AllTasks(TaskSetSchedule):
    """Activate every task concurrently in every logical round."""

    def next_task_set(self) -> TaskSet:
        self._round += 1
        return TaskSet(tuple(self.task_ids), {"schedule": "all_tasks"})


class BernoulliUniform(ParticipationModel):
    """Each user participates independently with the same probability ``p``."""

    def __init__(self, n_users: int, p: float = 0.1, seed: Optional[int] = None):
        super().__init__(n_users=n_users, seed=seed)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0,1], got {p}")
        self._p = float(p)

    def next_round(self) -> List[int]:
        mask = self._rng.rand(self.n_users) < self._p
        self._round += 1
        return np.where(mask)[0].tolist()

    def get_probabilities(self) -> np.ndarray:
        return np.full(self.n_users, self._p)


class BernoulliDistribution(ParticipationModel):
    """Heterogeneous Bernoulli — per-user p_i drawn from a parametric distribution.

    Supported distributions (``distribution`` argument):

    * ``"beta"`` — params ``alpha``, ``beta``. p_i ~ Beta(alpha, beta).
    * ``"uniform"`` — params ``low``, ``high``. p_i ~ U(low, high).
    * ``"logit_normal"`` — params ``mu``, ``sigma``. p_i = sigmoid(N(mu, sigma)).
    * ``"truncated_normal"`` — params ``mu``, ``sigma``, optional ``low``/``high``
      (default 0, 1). Values outside the bounds are clipped.

    The probability vector is sampled once at construction (deterministic given
    the seed). Each round runs an independent Bernoulli trial against that
    vector.
    """

    def __init__(
        self,
        n_users: int,
        distribution: str = "beta",
        params: Optional[Mapping[str, float]] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(n_users=n_users, seed=seed)
        self._distribution = str(distribution)
        self._params: Dict[str, float] = dict(params or {})
        self._probs = self._sample_probs()

    def _sample_probs(self) -> np.ndarray:
        n = self.n_users
        rng = self._rng
        d = self._distribution
        p = self._params

        if d == "beta":
            alpha = float(p.get("alpha", 2.0))
            beta = float(p.get("beta", 5.0))
            return rng.beta(alpha, beta, size=n).astype(float)
        if d == "uniform":
            low = float(p.get("low", 0.0))
            high = float(p.get("high", 1.0))
            if not 0.0 <= low <= high <= 1.0:
                raise ValueError(f"uniform requires 0<=low<=high<=1, got {low},{high}")
            return rng.uniform(low, high, size=n).astype(float)
        if d == "logit_normal":
            mu = float(p.get("mu", 0.0))
            sigma = float(p.get("sigma", 1.0))
            x = rng.normal(mu, sigma, size=n)
            return 1.0 / (1.0 + np.exp(-x))
        if d == "truncated_normal":
            mu = float(p.get("mu", 0.5))
            sigma = float(p.get("sigma", 0.2))
            lo = float(p.get("low", 0.0))
            hi = float(p.get("high", 1.0))
            x = rng.normal(mu, sigma, size=n)
            return np.clip(x, lo, hi).astype(float)

        raise ValueError(
            f"Unknown distribution '{d}'. Supported: beta, uniform, logit_normal, truncated_normal."
        )

    def next_round(self) -> List[int]:
        mask = self._rng.rand(self.n_users) < self._probs
        self._round += 1
        return np.where(mask)[0].tolist()

    def get_probabilities(self) -> np.ndarray:
        return self._probs.copy()


class EmpiricalFrequency(ParticipationModel):
    """Per-user p_i derived from observed interaction frequencies.

    The expected number of interactions for user ``i`` over T rounds is
    ``p_i * T``, so we calibrate ``p_i`` against a target round count
    ``target_rounds`` (defaults to the sum of counts — i.e. each interaction
    in the log corresponds to one expected participation).

    Parameters
    ----------
    counts : array-like of shape (n_users,)
        Interaction counts per user.
    temperature : float
        Soft-max-style sharpening: ``count_i ** (1/temperature)``. ``1.0`` keeps
        the empirical distribution, ``>1`` flattens it, ``<1`` sharpens it.
    target_rounds : int or None
        Expected total expected-participations (= sum of p_i * T). If ``None``,
        defaults to ``sum(counts)`` — the original interaction count.
    n_rounds : int
        ``T`` for calibration. Defaults to ``sum(counts)`` so the busiest
        user has p_i ≤ 1.
    floor, cap : float
        Hard probability bounds applied after calibration. Defaults
        ``[0.0, 1.0]``. Useful to e.g. ensure every user has at least a small
        chance to appear (``floor=0.001``).
    """

    def __init__(
        self,
        n_users: int,
        counts: Optional[Sequence[float]] = None,
        temperature: float = 1.0,
        target_rounds: Optional[int] = None,
        n_rounds: Optional[int] = None,
        floor: float = 0.0,
        cap: float = 1.0,
        seed: Optional[int] = None,
    ):
        super().__init__(n_users=n_users, seed=seed)
        if counts is None:
            counts_arr = np.ones(n_users, dtype=float)
        else:
            counts_arr = np.asarray(counts, dtype=float)
            if counts_arr.shape[0] != n_users:
                raise ValueError(f"counts has length {counts_arr.shape[0]}, expected {n_users}")
        counts_arr = np.maximum(counts_arr, 0.0)

        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if temperature != 1.0:
            counts_arr = np.power(counts_arr, 1.0 / temperature)

        total = counts_arr.sum()
        if total <= 0:
            self._probs = np.full(n_users, 1.0 / n_users)
        else:
            target = float(target_rounds) if target_rounds is not None else float(total)
            denom = float(n_rounds) if n_rounds and n_rounds > 0 else float(total)
            expected_per_round = target / denom
            scale = expected_per_round / total
            self._probs = counts_arr * scale

        if not 0.0 <= floor <= cap <= 1.0:
            raise ValueError(f"need 0<=floor<=cap<=1, got floor={floor}, cap={cap}")
        self._probs = np.clip(self._probs, floor, cap).astype(float)

    def next_round(self) -> List[int]:
        mask = self._rng.rand(self.n_users) < self._probs
        self._round += 1
        return np.where(mask)[0].tolist()

    def get_probabilities(self) -> np.ndarray:
        return self._probs.copy()


# ── Registry ────────────────────────────────────────────────────────


PARTICIPATION_REGISTRY: Dict[str, Type[TaskSetSchedule]] = {
    "sequential": SequentialTasks,
    "blocked": SequentialTasks,
    "scripted": ScriptedTaskSets,
    "all_tasks": AllTasks,
    "concurrent": AllTasks,
    "bernoulli_uniform": BernoulliUniform,
    "bernoulli_distribution": BernoulliDistribution,
    "empirical_frequency": EmpiricalFrequency,
}
TASK_SCHEDULE_REGISTRY = PARTICIPATION_REGISTRY


def register_participation(name: str, cls: Optional[Type[TaskSetSchedule]] = None):
    """Register a participation model under *name*.

    Usable as a decorator or a plain call, mirroring the agent registry::

        @register_participation("my_arrivals")
        class MyArrivals(ParticipationModel): ...

        register_participation("my_arrivals", MyArrivals)
    """
    if cls is not None:
        PARTICIPATION_REGISTRY[name] = cls
        return cls

    def _decorator(inner: Type[TaskSetSchedule]) -> Type[TaskSetSchedule]:
        PARTICIPATION_REGISTRY[name] = inner
        return inner

    return _decorator


def unregister_participation(name: str) -> None:
    PARTICIPATION_REGISTRY.pop(name, None)


def get_participation(name: str) -> Type[TaskSetSchedule]:
    if name not in PARTICIPATION_REGISTRY:
        raise KeyError(
            f"Participation model '{name}' is not registered. "
            f"Registered: {sorted(PARTICIPATION_REGISTRY.keys())}. "
            f"Call register_participation(name, cls) or import the module that registers it."
        )
    return PARTICIPATION_REGISTRY[name]


def list_participation() -> List[str]:
    return sorted(PARTICIPATION_REGISTRY.keys())


def create_participation(
    name: str,
    n_users: int,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> TaskSetSchedule:
    """Factory: instantiate a participation model by registered name."""
    return create_task_schedule(name, n_tasks=n_users, seed=seed, **kwargs)


def register_task_schedule(name: str, cls: Optional[Type[TaskSetSchedule]] = None):
    """Register a general :math:`S_t` scheduler."""
    return register_participation(name, cls)


def unregister_task_schedule(name: str) -> None:
    unregister_participation(name)


def get_task_schedule(name: str) -> Type[TaskSetSchedule]:
    return get_participation(name)


def list_task_schedules() -> List[str]:
    return list_participation()


def create_task_schedule(
    name: str,
    n_tasks: Optional[int] = None,
    *,
    seed: Optional[int] = None,
    task_ids: Optional[Sequence[Hashable]] = None,
    **kwargs: Any,
) -> TaskSetSchedule:
    """Instantiate a schedule using only explicitly declared framework inputs.

    ``**kwargs`` is not treated as permission to inject structural fields. A
    plugin may declare them in its constructor, ``param_specs()``, or
    ``PARAMS``. This keeps strict constructors and forwarding wrappers safe.
    """
    cls = get_task_schedule(name)
    declared = _declared_parameter_names(cls)
    ids = tuple(task_ids) if task_ids is not None else None
    if n_tasks is None and ids is not None:
        n_tasks = len(ids)
    expected_ids = ids
    if expected_ids is None and n_tasks is not None:
        expected_ids = tuple(range(int(n_tasks)))

    is_legacy = issubclass(cls, ParticipationModel) or (
        "n_users" in declared and not {"n_tasks", "task_ids"}.intersection(declared)
    )
    constructor_kwargs = dict(kwargs)
    if is_legacy:
        if n_tasks is None:
            raise ValueError("legacy participation schedules require n_tasks")
        default_ids = tuple(range(int(n_tasks)))
        if expected_ids is not None and expected_ids != default_ids:
            raise ValueError(
                f"legacy participation schedule {name!r} only supports the default "
                "integer task ids range(n_tasks); register a native TaskSetSchedule "
                "for arbitrary or opaque ids"
            )
        if "n_users" not in declared:
            raise TypeError(
                f"legacy participation schedule {name!r} must explicitly declare n_users"
            )
        constructor_kwargs["n_users"] = int(n_tasks)
    else:
        if n_tasks is not None and "n_tasks" in declared:
            constructor_kwargs["n_tasks"] = int(n_tasks)
        if expected_ids is not None and "task_ids" in declared:
            constructor_kwargs["task_ids"] = expected_ids
        elif expected_ids is not None and expected_ids != tuple(range(len(expected_ids))):
            raise ValueError(
                f"task schedule {name!r} does not accept task_ids explicitly and cannot "
                "represent this environment's task identity space"
            )
    if "seed" in declared:
        constructor_kwargs["seed"] = seed

    schedule = cls(**constructor_kwargs)
    _validate_schedule_catalog(schedule, name, n_tasks, expected_ids)
    return schedule


def _declared_parameter_names(component: Any) -> set[str]:
    """Collect explicit constructor/schema fields without trusting ``**kwargs``."""
    names: set[str] = set()
    try:
        names.update(inspect.signature(component).parameters)
    except (TypeError, ValueError):
        pass
    param_specs = getattr(component, "param_specs", None)
    if callable(param_specs):
        try:
            specs = param_specs()
            if isinstance(specs, Mapping):
                names.update(str(key) for key in specs)
            else:
                names.update(
                    spec.name for spec in specs if isinstance(getattr(spec, "name", None), str)
                )
        except Exception:
            pass
    specs = getattr(component, "PARAMS", ()) or ()
    if isinstance(specs, Mapping):
        names.update(str(key) for key in specs)
    else:
        names.update(spec.name for spec in specs if isinstance(getattr(spec, "name", None), str))
    return names


def _validate_schedule_catalog(
    schedule: Any,
    name: str,
    n_tasks: Optional[int],
    expected_ids: Optional[Tuple[Hashable, ...]],
) -> None:
    if not callable(getattr(schedule, "next_task_set", None)):
        raise TypeError(f"task schedule {name!r} must provide next_task_set()")
    actual_count = getattr(schedule, "n_tasks", None)
    if actual_count is None:
        raise TypeError(f"task schedule {name!r} must expose n_tasks")
    if n_tasks is not None and int(actual_count) != int(n_tasks):
        raise ValueError(
            f"task schedule {name!r} exposes n_tasks={actual_count}, expected {n_tasks}"
        )
    actual_ids = getattr(schedule, "task_ids", None)
    if actual_ids is not None and expected_ids is not None and tuple(actual_ids) != expected_ids:
        raise ValueError(f"task schedule {name!r} exposes a different task identity space")
    if actual_ids is None and expected_ids is not None:
        default_ids = tuple(range(len(expected_ids)))
        if expected_ids != default_ids:
            raise ValueError(
                f"task schedule {name!r} must expose task_ids for an opaque identity space"
            )


def _try_auto_load_entry_points() -> int:
    """Discover participation models declared by third-party packages.

    ``pyproject.toml``::

        [project.entry-points."bandit_lib.participation"]
        my_part = "my_pkg.participation:MyModel"
    """
    try:
        from importlib.metadata import entry_points
    except ImportError:
        return 0

    eps = []
    for group in (
        "bandit.task_schedules",
        "bandit_lib.schedules",
        "bandit_lib.task_schedules",
        "bandit_lib.participation",
    ):
        try:
            eps.extend(entry_points(group=group))
        except TypeError:
            grouped = entry_points()
            eps.extend(grouped.get(group, []))

    before = len(PARTICIPATION_REGISTRY)
    seen = set()
    for ep in eps:
        if ep.name in seen:
            continue
        seen.add(ep.name)
        try:
            cls = ep.load()
        except Exception:
            continue
        PARTICIPATION_REGISTRY.setdefault(ep.name, cls)
    return len(PARTICIPATION_REGISTRY) - before


_try_auto_load_entry_points()


# ── Helpers used by the round evaluator ────────────────────────────


class ScriptedArrival:
    """Tiny ``BaseArrival``-shaped stub that returns a queued user id.

    The round evaluator pushes the next id into the queue right before each
    ``env.get_context()`` call, so participation control stays in the evaluator
    while the env's existing ``self._arrival.next_user()`` plumbing is reused.
    Lives here (rather than under :mod:`bandit_lib.envs.arrival`) because it is
    a private adapter for the round evaluator and not meant to be selected via
    configuration.
    """

    def __init__(self, n_users: int):
        self.n_users = int(n_users)
        self._queue: List[int] = []

    def push(self, user_id: int) -> None:
        self._queue.append(int(user_id))

    def next_user(self) -> int:
        if not self._queue:
            raise RuntimeError(
                "ScriptedArrival queue is empty — round evaluator must push a "
                "user_id before each env.get_context() call."
            )
        return self._queue.pop(0)

    def reset(self, seed: Optional[int] = None) -> None:
        self._queue.clear()


__all__ = [
    "AllTasks",
    "BernoulliDistribution",
    "BernoulliUniform",
    "EmpiricalFrequency",
    "PARTICIPATION_REGISTRY",
    "ParticipationModel",
    "ScriptedTaskSets",
    "SequentialTasks",
    "ScriptedArrival",
    "TASK_SCHEDULE_REGISTRY",
    "TaskSetSchedule",
    "create_participation",
    "create_task_schedule",
    "get_participation",
    "get_task_schedule",
    "list_participation",
    "list_task_schedules",
    "register_participation",
    "register_task_schedule",
    "unregister_participation",
    "unregister_task_schedule",
]
