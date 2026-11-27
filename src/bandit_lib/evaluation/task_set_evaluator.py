"""Algorithm- and scenario-independent evaluation over arbitrary task sets.

The schedule chooses :math:`S_t`, the environment interprets task ids, and the
agent consumes observations and feedback.  These responsibilities stay
separate so singleton, blocked/meta-learning, arbitrary multi-task, and fully
concurrent protocols all use the same loop.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.decision import (
    attach_decision_info,
    detect_selection_api,
    is_base_default,
    select_decisions,
)
from ..core.env import TaskSetEnvironment
from ..core.feedback import DELIVERY_EVENT, FeedbackPolicy
from ..core.tracker import BaseTracker, TimeTracker
from ..core.types import Decision, Interaction, ObservationBatch, StepResult, TaskSet
from ._legacy_task_set_adapter import LegacyTaskSetEnvironmentAdapter

DECISION_BARRIER_TASK_SET = "task_set"
DECISION_BARRIER_EVENT = "event"
FEEDBACK_RELEASE_TASK_SET_END = "task_set_end"
FEEDBACK_RELEASE_EVENT = "event"

_VALID_DECISION_BARRIERS = {DECISION_BARRIER_TASK_SET, DECISION_BARRIER_EVENT}
_VALID_FEEDBACK_RELEASES = {FEEDBACK_RELEASE_TASK_SET_END, FEEDBACK_RELEASE_EVENT}


@dataclass
class _PendingInteraction:
    feedback_id: int
    due_round: int
    interaction: Interaction


@dataclass
class _FeedbackState:
    pending: List[_PendingInteraction] = field(default_factory=list)
    next_id: int = 0
    observed: int = 0
    unobserved: int = 0
    released: int = 0
    batches: int = 0
    releases_per_round: List[int] = field(default_factory=list)


class TaskSetEvaluator:
    """Evaluate arbitrary active task sets without algorithm-specific branches.

    Parameters
    ----------
    env:
        Prefer an object implementing ``prepare_task_set`` and
        ``resolve_task_set``.  Historical ``_arrival`` environments are
        supported only with an event decision barrier through an isolated
        compatibility adapter.
    agent:
        Any scalar bandit agent. Optional ``select_arms`` and
        ``update_interactions`` methods provide vectorized/full-feedback paths.
    schedule:
        Produces each active :class:`TaskSet`.
    decision_barrier:
        ``"task_set"`` selects every action before resolving any outcome;
        ``"event"`` prepares and resolves tasks sequentially.
    feedback_release:
        ``"task_set_end"`` releases one complete batch to the agent;
        ``"event"`` releases outcomes one at a time.  This is independent of
        the decision barrier: task-set decisions may still receive sequential
        feedback after all decisions have already been fixed.
    require_native_batch:
        Reject environments without the native task-set protocol. This checks
        capability even when ``decision_barrier="event"`` intentionally uses
        singleton calls.
    """

    def __init__(
        self,
        env: Any,
        agent: Any,
        schedule: Any,
        trackers: Optional[Sequence[BaseTracker]] = None,
        *,
        decision_barrier: str = DECISION_BARRIER_TASK_SET,
        feedback_release: str = FEEDBACK_RELEASE_TASK_SET_END,
        feedback_policy: Optional[Mapping[str, Any]] = None,
        require_native_batch: bool = False,
        verbose: bool = False,
        log_every: int = 100,
    ) -> None:
        if decision_barrier not in _VALID_DECISION_BARRIERS:
            raise ValueError(
                "decision_barrier must be one of "
                f"{sorted(_VALID_DECISION_BARRIERS)}, got {decision_barrier!r}"
            )
        if feedback_release not in _VALID_FEEDBACK_RELEASES:
            raise ValueError(
                "feedback_release must be one of "
                f"{sorted(_VALID_FEEDBACK_RELEASES)}, got {feedback_release!r}"
            )
        if not callable(getattr(schedule, "next_task_set", None)):
            raise TypeError("schedule must provide next_task_set()")
        if not hasattr(schedule, "n_tasks"):
            raise TypeError("schedule must expose n_tasks")
        self.env = env
        self.agent = agent
        self.schedule = schedule
        self.trackers = list(trackers or [])
        self.decision_barrier = decision_barrier
        self.feedback_release = feedback_release
        self.feedback_policy = FeedbackPolicy.from_config(
            feedback_policy,
            legacy_feedback_release=feedback_release,
            allow_event=True,
        )
        self.require_native_batch = bool(require_native_batch)
        self.verbose = bool(verbose)
        self.log_every = max(1, int(log_every))
        self._native = isinstance(env, TaskSetEnvironment)
        self._selection_api_name = detect_selection_api(agent)
        self._feedback_api_name = self._feedback_api()
        if self.require_native_batch and not self._native:
            raise TypeError(
                "require_native_batch=True but the environment does not implement "
                "reset/prepare_task_set/resolve_task_set"
            )
        if not self._native and self.decision_barrier == DECISION_BARRIER_TASK_SET:
            raise ValueError(
                "decision_barrier='task_set' cannot be preserved without an atomic "
                "task-set environment; "
                "use decision_barrier='event' for the reported legacy compatibility path"
            )

    def run(self, n_rounds: int) -> Dict[str, Any]:
        """Run up to ``n_rounds`` logical task sets.

        Once ``begin_task_set`` succeeds, ``end_task_set`` runs in ``finally``
        even if selection, environment resolution, feedback, or tracking fails.
        If the begin hook itself fails, no matching end hook is emitted because
        the task-set boundary was never established.
        """
        if isinstance(n_rounds, bool) or not isinstance(n_rounds, Integral):
            raise TypeError("n_rounds must be a non-negative integer")
        if n_rounds < 0:
            raise ValueError("n_rounds must be non-negative")
        n_rounds = int(n_rounds)

        driver_context = (
            nullcontext(self.env)
            if self._native
            else LegacyTaskSetEnvironmentAdapter(self.env, n_tasks=int(self.schedule.n_tasks))
        )
        execution_path = self._execution_path(self._native)
        task_set_sizes: List[int] = []
        global_step = 0
        completed = 0
        feedback = _FeedbackState()

        with driver_context as driver:
            self.env.reset()
            t0 = time.time()
            for round_index in range(1, n_rounds + 1):
                try:
                    task_set = self._coerce_task_set(self.schedule.next_task_set())
                except StopIteration:
                    break

                completed += 1
                task_set_sizes.append(len(task_set))
                self._call_hook("begin_task_set", task_set)
                interactions: Tuple[Interaction, ...] = ()
                released_this_round = 0
                try:
                    if self.decision_barrier == DECISION_BARRIER_TASK_SET:
                        interactions = self._execute_task_set_barrier(driver, task_set, round_index)
                        if self.feedback_policy.delivery == DELIVERY_EVENT:
                            for interaction in interactions:
                                released_this_round += self._observe_and_maybe_release(
                                    interaction,
                                    round_index,
                                    feedback,
                                )
                                global_step = self._track((interaction,), global_step)
                    else:
                        interactions, global_step, released_this_round = (
                            self._execute_event_barrier(
                                driver,
                                task_set,
                                round_index,
                                global_step,
                                feedback,
                            )
                        )

                    if self.feedback_policy.delivery != DELIVERY_EVENT:
                        for interaction in interactions:
                            self._observe_and_maybe_release(
                                interaction,
                                round_index,
                                feedback,
                            )
                        released_this_round += self._release_due(
                            round_index,
                            feedback,
                            include_current=True,
                        )
                        global_step = self._track(interactions, global_step)
                finally:
                    self._call_hook("end_task_set", task_set)
                feedback.releases_per_round.append(released_this_round)

                if self.verbose and round_index % self.log_every == 0:
                    self._print_progress(round_index, n_rounds, global_step)

        elapsed = time.time() - t0
        out = self._collect_results(elapsed)
        out["task_set_meta"] = {
            "n_rounds_requested": n_rounds,
            "n_rounds_completed": completed,
            "total_interactions": global_step,
            "task_set_sizes": task_set_sizes,
            "decision_barrier": self.decision_barrier,
            "feedback_release": self.feedback_release,
            "feedback_policy": self.feedback_policy.to_dict(),
            "feedback_observed": feedback.observed,
            "feedback_cost": feedback.observed,
            "feedback_budget_remaining": (
                None
                if self.feedback_policy.budget is None
                else max(0, self.feedback_policy.budget - feedback.observed)
            ),
            "feedback_unobserved": feedback.unobserved,
            "feedback_released": feedback.released,
            "feedback_pending_end": len(feedback.pending),
            "feedback_batches": feedback.batches,
            "feedback_releases_per_round": feedback.releases_per_round,
            "execution_path": execution_path,
            "native_task_set_environment": self._native,
            "downgrade": not self._native,
            "downgrade_reason": (
                None if self._native else "legacy environment uses isolated scalar event adapter"
            ),
            "selection_api": self._selection_api_name,
            "feedback_api": self._feedback_api_name,
            "agent_batch_selection": self._selection_api_name
            in {"select_decisions", "select_arms"},
            "agent_batch_feedback": self._feedback_api_name
            in {"update_interactions", "update_batch"},
        }
        return out

    def _execute_task_set_barrier(
        self, driver: Any, task_set: TaskSet, round_index: int
    ) -> Tuple[Interaction, ...]:
        if not task_set.task_ids:
            return ()
        batch = driver.prepare_task_set(task_set)
        self._validate_batch(batch, task_set)
        decisions = select_decisions(
            self.agent,
            batch.contexts,
            api_name=self._selection_api_name,
        )
        actions = tuple(decision.action for decision in decisions)
        raw_results = tuple(driver.resolve_task_set(batch, actions))
        return self._build_interactions(
            batch,
            decisions,
            raw_results,
            round_index,
            logical_task_set_size=len(task_set),
        )

    def _execute_event_barrier(
        self,
        driver: Any,
        task_set: TaskSet,
        round_index: int,
        global_step: int,
        feedback: _FeedbackState,
    ) -> Tuple[Tuple[Interaction, ...], int, int]:
        buffered: List[Interaction] = []
        released = 0
        for task_id in task_set.task_ids:
            singleton = TaskSet((task_id,), meta=task_set.meta)
            batch = driver.prepare_task_set(singleton)
            self._validate_batch(batch, singleton)
            decision = select_decisions(
                self.agent,
                batch.contexts,
                api_name=self._selection_api_name,
            )[0]
            raw_results = tuple(driver.resolve_task_set(batch, (decision.action,)))
            interaction = self._build_interactions(
                batch,
                (decision,),
                raw_results,
                round_index,
                logical_task_set_size=len(task_set),
            )[0]
            buffered.append(interaction)
            if self.feedback_policy.delivery == DELIVERY_EVENT:
                released += self._observe_and_maybe_release(
                    interaction,
                    round_index,
                    feedback,
                )
                global_step = self._track((interaction,), global_step)
        return tuple(buffered), global_step, released

    @staticmethod
    def _validate_batch(batch: Any, task_set: TaskSet) -> None:
        try:
            batch_task_ids = tuple(batch.task_set.task_ids)
            contexts = tuple(batch.contexts)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                "prepare_task_set() must return an ObservationBatch-like object"
            ) from exc
        if batch_task_ids != task_set.task_ids:
            raise ValueError("environment returned observations for a different task set")
        if len(contexts) != len(task_set):
            raise ValueError("environment must return one context per requested task")
        for task_id, context in zip(task_set.task_ids, contexts):
            context_task = getattr(context, "task_id", None)
            if context_task is not None and context_task != task_id:
                raise ValueError("context.task_id does not align with the requested task set")

    @staticmethod
    def _build_interactions(
        batch: ObservationBatch,
        decisions: Sequence[Decision],
        raw_results: Sequence[Any],
        round_index: int,
        logical_task_set_size: Optional[int] = None,
    ) -> Tuple[Interaction, ...]:
        if len(raw_results) != len(batch.contexts):
            raise ValueError("environment results must align one-to-one with batch contexts")
        interactions: List[Interaction] = []
        for task_id, context, decision, raw_result in zip(
            batch.task_set.task_ids,
            batch.contexts,
            decisions,
            raw_results,
        ):
            reward = float(getattr(raw_result, "reward"))
            opt_reward = getattr(raw_result, "opt_reward", None)
            if opt_reward is None:
                opt_reward = getattr(raw_result, "optimal_reward", None)
            if opt_reward is None:
                raise ValueError(
                    "environment result must provide opt_reward or optimal_reward; "
                    "falling back to reward would make reported regret identically zero"
                )
            opt_action = getattr(
                raw_result,
                "opt_action",
                getattr(raw_result, "optimal_action", None),
            )
            info = attach_decision_info(getattr(raw_result, "info", {}), decision)
            info.setdefault("round", round_index)
            info.setdefault("task_set_round", round_index)
            info.setdefault("task_id", task_id)
            info.setdefault(
                "task_set_size",
                len(tuple(batch.task_set.task_ids))
                if logical_task_set_size is None
                else logical_task_set_size,
            )
            result = StepResult(
                reward=reward,
                opt_reward=float(opt_reward),
                opt_action=opt_action,
                info=info,
            )
            interactions.append(
                Interaction(
                    round_index=round_index,
                    task_id=task_id,
                    context=context,
                    action=decision.action,
                    result=result,
                    decision=decision,
                )
            )
        return tuple(interactions)

    def _release_feedback(self, interactions: Iterable[Interaction]) -> None:
        values = tuple(interactions)
        if self._feedback_api_name == "update_interactions":
            update_full = getattr(self.agent, "update_interactions")
            update_full(values)
            return
        if self._feedback_api_name == "update_batch":
            update_batch = getattr(self.agent, "update_batch")
            update_batch(tuple((item.context, item.action, item.result.reward) for item in values))
            return
        update_one = getattr(self.agent, "update", None)
        if not callable(update_one):
            raise TypeError("agent must provide update_interactions(), update_batch(), or update()")
        for item in values:
            update_one(item.context, item.action, item.result.reward)

    def _observe_and_maybe_release(
        self,
        interaction: Interaction,
        round_index: int,
        state: _FeedbackState,
    ) -> int:
        if not self.feedback_policy.should_observe(round_index, state.observed):
            state.unobserved += 1
            return 0
        state.observed += 1
        if self.feedback_policy.delivery == DELIVERY_EVENT:
            self._release_feedback((interaction,))
            state.released += 1
            state.batches += 1
            return 1
        state.pending.append(
            _PendingInteraction(
                feedback_id=state.next_id,
                due_round=self.feedback_policy.due_round(round_index),
                interaction=interaction,
            )
        )
        state.next_id += 1
        return 0

    def _release_due(
        self,
        round_index: int,
        state: _FeedbackState,
        *,
        include_current: bool,
    ) -> int:
        due = [
            event
            for event in state.pending
            if event.due_round < round_index
            or (include_current and event.due_round == round_index)
        ]
        if not due:
            return 0
        due_ids = {event.feedback_id for event in due}
        state.pending[:] = [
            event for event in state.pending if event.feedback_id not in due_ids
        ]
        due.sort(key=lambda event: (event.due_round, event.feedback_id))
        self._release_feedback(tuple(event.interaction for event in due))
        state.released += len(due)
        state.batches += 1
        return len(due)

    def _track(self, interactions: Iterable[Interaction], global_step: int) -> int:
        for item in interactions:
            global_step += 1
            for tracker in self.trackers:
                tracker.on_step(global_step, item.context, item.action, item.result)
        return global_step

    def _call_hook(self, name: str, task_set: TaskSet) -> None:
        hook = getattr(self.agent, name, None)
        if callable(hook):
            hook(task_set)

    def _feedback_api(self) -> str:
        if callable(getattr(self.agent, "update_interactions", None)) and not is_base_default(
            self.agent, "update_interactions"
        ):
            return "update_interactions"
        if callable(getattr(self.agent, "update_batch", None)) and not is_base_default(
            self.agent, "update_batch"
        ):
            return "update_batch"
        if callable(getattr(self.agent, "update", None)):
            return "update"
        return "unavailable"

    @staticmethod
    def _coerce_task_set(raw_task_set: Any) -> TaskSet:
        """Normalize a structural task set, including one from another package."""
        try:
            task_ids = tuple(raw_task_set.task_ids)
        except (AttributeError, TypeError) as exc:
            raise TypeError("schedule.next_task_set() must return a TaskSet-like object") from exc
        return TaskSet(task_ids=task_ids, meta=getattr(raw_task_set, "meta", {}))

    def _execution_path(self, native: bool) -> str:
        if not native:
            return "legacy_event_adapter"
        if self.decision_barrier == DECISION_BARRIER_TASK_SET:
            return "native_batch"
        return "native_event"

    def _print_progress(self, round_index: int, total_rounds: int, global_step: int) -> None:
        snippets: List[str] = []
        for tracker in self.trackers:
            summary = tracker.summary()
            if "cumulative_regret" in summary:
                snippets.append(f"regret={summary['cumulative_regret']:.1f}")
            elif "cumulative_reward" in summary:
                snippets.append(f"reward={summary['cumulative_reward']:.1f}")
        print(
            f"  task set {round_index:>5}/{total_rounds}  "
            f"interactions={global_step}  {' | '.join(snippets)}"
        )

    def _collect_results(self, elapsed: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for tracker in self.trackers:
            if isinstance(tracker, TimeTracker):
                tracker.set_total_time(elapsed)
            out[tracker.name] = tracker.summary()
        return out


__all__ = [
    "DECISION_BARRIER_EVENT",
    "DECISION_BARRIER_TASK_SET",
    "FEEDBACK_RELEASE_EVENT",
    "FEEDBACK_RELEASE_TASK_SET_END",
    "TaskSetEvaluator",
]
