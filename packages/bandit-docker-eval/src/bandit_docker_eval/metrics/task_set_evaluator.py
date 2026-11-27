"""General evaluator for arbitrary active task sets :math:`S_t`.

The evaluator knows neither environment names nor algorithm families.  Native
environments implement the structural ``TaskSetEnvironment`` protocol; an
isolated adapter keeps legacy event-at-a-time environments usable without
leaking their private arrival mechanism into this canonical loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..core.decision import (
    attach_decision_info,
    detect_selection_api,
    is_base_default,
    select_decisions,
)
from ..core.env import TaskSetEnvironment
from ..core.feedback import DELIVERY_EVENT, FeedbackPolicy
from ..core.tracker import BaseTracker, TimeTracker
from ..core.types import ArmContext, Decision, Interaction, StepResult, TaskSet
from ._legacy_task_set_adapter import LegacyTaskSetEnvironmentAdapter

DECISION_BARRIER_TASK_SET = "task_set"
DECISION_BARRIER_EVENT = "event"
FEEDBACK_RELEASE_TASK_SET_END = "task_set_end"
FEEDBACK_RELEASE_EVENT = "event"

_VALID_DECISION_BARRIERS = {
    DECISION_BARRIER_TASK_SET,
    DECISION_BARRIER_EVENT,
}
_VALID_FEEDBACK_RELEASES = {
    FEEDBACK_RELEASE_TASK_SET_END,
    FEEDBACK_RELEASE_EVENT,
}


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
    """Drive an agent over arbitrary scheduled task sets.

    Parameters
    ----------
    env : object
        Preferably implements ``prepare_task_set`` and ``resolve_task_set``.
        Historical ``get_context``/``step`` environments are adapted through
        an explicitly reported scalar compatibility path.
    agent : object
        Existing ``select_arm``/``update`` agents remain valid.  Optional
        efficient/full-information methods are ``select_arms``,
        ``update_batch`` and ``update_interactions``.
    schedule : TaskSetSchedule-like
        Must provide ``next_task_set()`` and ``n_tasks``.
    decision_barrier : {"task_set", "event"}
        ``task_set`` chooses every action in :math:`S_t` before feedback is
        released.  ``event`` permits sequential decision semantics.
    feedback_release : {"task_set_end", "event"}
        Controls when outcomes become visible to the agent, independently of
        the decision barrier.
    require_native_batch : bool
        Reject legacy scalar adaptation instead of accepting its explicit
        performance downgrade.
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
        self._selection_api = detect_selection_api(agent)
        self._feedback_api = self._detect_feedback_api()
        if self.require_native_batch and not self._native:
            raise TypeError(
                "require_native_batch=True but environment does not implement "
                "prepare_task_set/resolve_task_set"
            )
        if not self._native and self.decision_barrier == DECISION_BARRIER_TASK_SET:
            raise ValueError(
                "decision_barrier='task_set' cannot be preserved without an atomic task-set "
                "environment; use decision_barrier='event' for the reported "
                "legacy compatibility path"
            )

    def run(self, n_rounds: int) -> Dict[str, Any]:
        """Execute at most ``n_rounds`` logical task sets.

        A finite schedule may stop early by raising ``StopIteration``.  Metric
        trackers are still notified per interaction, preserving the existing
        tracker contract.
        """
        if isinstance(n_rounds, bool) or not isinstance(n_rounds, Integral):
            raise TypeError("n_rounds must be a non-negative integer")
        n_rounds = int(n_rounds)
        if n_rounds < 0:
            raise ValueError("n_rounds must be non-negative")

        if self._native:
            self.env.reset()
            t0 = time.perf_counter()
            metrics = self._run_loop(n_rounds, native_env=self.env, legacy_env=None)
        else:
            adapter = LegacyTaskSetEnvironmentAdapter(self.env, n_tasks=int(self.schedule.n_tasks))
            with adapter:
                t0 = time.perf_counter()
                metrics = self._run_loop(n_rounds, native_env=None, legacy_env=adapter)

        elapsed = time.perf_counter() - t0
        out = self._collect_results(elapsed)
        out["task_set_meta"] = metrics
        return out

    def _run_loop(
        self,
        n_rounds: int,
        *,
        native_env: Optional[TaskSetEnvironment],
        legacy_env: Optional[LegacyTaskSetEnvironmentAdapter],
    ) -> Dict[str, Any]:
        global_step = 0
        completed_rounds = 0
        task_set_sizes: List[int] = []
        feedback = _FeedbackState()

        for round_index in range(1, n_rounds + 1):
            try:
                task_set = self._coerce_task_set(self.schedule.next_task_set())
            except StopIteration:
                break

            self._call_hook("begin_task_set", task_set)
            interactions: List[Interaction] = []
            released_this_round = 0
            try:
                if self.decision_barrier == DECISION_BARRIER_TASK_SET:
                    assert native_env is not None
                    if task_set.task_ids:
                        interactions.extend(self._native_batch(native_env, task_set, round_index))
                    if self.feedback_policy.delivery == DELIVERY_EVENT:
                        for interaction in interactions:
                            released_this_round += self._observe_and_maybe_release(
                                interaction,
                                round_index,
                                feedback,
                            )
                            global_step = self._notify_trackers(interaction, global_step)
                else:
                    for task_id in task_set.task_ids:
                        singleton = TaskSet((task_id,), meta=task_set.meta)
                        if native_env is not None:
                            event = self._native_batch(
                                native_env,
                                singleton,
                                round_index,
                                logical_task_set_size=len(task_set),
                            )[0]
                        else:
                            assert legacy_env is not None
                            event = self._legacy_event(
                                legacy_env,
                                task_id,
                                round_index,
                                task_set_size=len(task_set),
                            )
                        interactions.append(event)
                        if self.feedback_policy.delivery == DELIVERY_EVENT:
                            released_this_round += self._observe_and_maybe_release(
                                event,
                                round_index,
                                feedback,
                            )
                            global_step = self._notify_trackers(event, global_step)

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
                    for interaction in interactions:
                        global_step = self._notify_trackers(interaction, global_step)
            finally:
                self._call_hook("end_task_set", task_set)
            completed_rounds += 1
            task_set_sizes.append(len(task_set))
            feedback.releases_per_round.append(released_this_round)

            if self.verbose and round_index % self.log_every == 0:
                self._print_progress(round_index, n_rounds, global_step)

        native = native_env is not None
        return {
            "n_rounds_requested": n_rounds,
            "n_rounds_completed": completed_rounds,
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
            "selection_api": self._selection_api,
            "feedback_api": self._feedback_api,
            "agent_batch_selection": self._selection_api in {"select_decisions", "select_arms"},
            "agent_batch_feedback": self._feedback_api in {"update_interactions", "update_batch"},
            "execution_path": self._execution_path(native),
            "native_task_set_environment": native,
            "downgrade": not native,
            "downgrade_reason": (
                None if native else "legacy environment uses isolated scalar event adapter"
            ),
        }

    def _native_batch(
        self,
        env: TaskSetEnvironment,
        task_set: TaskSet,
        round_index: int,
        logical_task_set_size: Optional[int] = None,
    ) -> List[Interaction]:
        batch = env.prepare_task_set(task_set)
        self._validate_batch(task_set, batch)
        self._notify_observations(batch.contexts)
        decisions = select_decisions(
            self.agent,
            batch.contexts,
            api_name=self._selection_api,
        )
        actions = tuple(decision.action for decision in decisions)
        raw_results = tuple(env.resolve_task_set(batch, actions))
        if len(raw_results) != len(batch.contexts):
            raise ValueError("resolve_task_set must return one result per context")
        return [
            Interaction(
                round_index=round_index,
                task_id=task_id,
                context=context,
                action=action,
                result=self._normalize_step(
                    raw_result,
                    decision=decision,
                    round_index=round_index,
                    task_id=task_id,
                    task_set_size=(
                        len(task_set) if logical_task_set_size is None else logical_task_set_size
                    ),
                ),
                decision=decision,
            )
            for task_id, context, action, decision, raw_result in zip(
                task_set.task_ids,
                batch.contexts,
                actions,
                decisions,
                raw_results,
            )
        ]

    def _legacy_event(
        self,
        env: LegacyTaskSetEnvironmentAdapter,
        task_id: Any,
        round_index: int,
        task_set_size: int,
    ) -> Interaction:
        batch = env.prepare_event(task_id)
        self._notify_observations(batch.contexts)
        decision = select_decisions(
            self.agent,
            batch.contexts,
            api_name=self._selection_api,
        )[0]
        raw_result = env.resolve_event(batch, decision.action)
        return Interaction(
            round_index=round_index,
            task_id=task_id,
            context=batch.contexts[0],
            action=decision.action,
            result=self._normalize_step(
                raw_result,
                decision=decision,
                round_index=round_index,
                task_id=task_id,
                task_set_size=task_set_size,
            ),
            decision=decision,
        )

    @staticmethod
    def _validate_batch(task_set: TaskSet, batch: Any) -> None:
        try:
            batch_task_ids = tuple(batch.task_set.task_ids)
            contexts = tuple(batch.contexts)
        except (AttributeError, TypeError) as exc:
            raise TypeError("prepare_task_set must return an ObservationBatch-like object") from exc
        if batch_task_ids != task_set.task_ids:
            raise ValueError("ObservationBatch.task_set must match the request")
        if len(contexts) != len(task_set):
            raise ValueError("environment must return one context per requested task")
        for task_id, context in zip(task_set.task_ids, contexts):
            observed_id = getattr(context, "task_id", None)
            if observed_id is not None and observed_id != task_id:
                raise ValueError(f"context task_id={observed_id!r} does not match {task_id!r}")

    def _release_feedback(self, interactions: Iterable[Interaction]) -> None:
        interactions = tuple(interactions)
        if not interactions:
            return
        if self._feedback_api == "update_interactions":
            full_fn = getattr(self.agent, "update_interactions")
            full_fn(interactions)
            return
        if self._feedback_api == "update_batch":
            batch_fn = getattr(self.agent, "update_batch")
            batch_fn(
                tuple((item.context, item.action, item.result.reward) for item in interactions)
            )
            return
        update_one = getattr(self.agent, "update", None)
        if not callable(update_one):
            raise TypeError("agent must provide update_interactions(), update_batch(), or update()")
        for item in interactions:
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

    def _call_hook(self, name: str, task_set: TaskSet) -> None:
        hook = getattr(self.agent, name, None)
        if callable(hook):
            hook(task_set)

    def _detect_feedback_api(self) -> str:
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

    def _notify_trackers(self, interaction: Interaction, global_step: int) -> int:
        global_step += 1
        for tracker in self.trackers:
            tracker.on_step(
                global_step,
                interaction.context,
                interaction.action,
                interaction.result,
            )
        return global_step

    def _notify_observations(self, contexts: Sequence[ArmContext]) -> None:
        for context in contexts:
            for tracker in self.trackers:
                on_observation = getattr(tracker, "on_observation", None)
                if callable(on_observation):
                    on_observation(0, context)

    @staticmethod
    def _normalize_step(
        raw_step: Any,
        *,
        decision: Decision,
        round_index: int,
        task_id: Any,
        task_set_size: int,
    ) -> StepResult:
        reward = float(getattr(raw_step, "reward"))
        opt_reward = getattr(raw_step, "opt_reward", None)
        if opt_reward is None:
            opt_reward = getattr(raw_step, "optimal_reward", None)
        if opt_reward is None:
            raise ValueError(
                "environment step must provide opt_reward or optimal_reward; "
                "falling back to reward would make reported regret identically zero"
            )
        opt_reward = float(opt_reward)
        opt_action = getattr(raw_step, "opt_action", getattr(raw_step, "optimal_action", None))
        info = attach_decision_info(getattr(raw_step, "info", {}), decision)
        info.setdefault("round", round_index)
        info.setdefault("task_set_round", round_index)
        info.setdefault("task_id", task_id)
        info.setdefault("task_set_size", task_set_size)
        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info=info,
        )

    def _print_progress(self, round_index: int, total_rounds: int, global_step: int) -> None:
        snippets: List[str] = []
        for tracker in self.trackers:
            summary = tracker.summary()
            if "cumulative_regret" in summary:
                snippets.append(f"regret={summary['cumulative_regret']:.1f}")
            elif "cumulative_reward" in summary:
                snippets.append(f"reward={summary['cumulative_reward']:.1f}")
        print(
            f"  task-set {round_index:>5}/{total_rounds}  "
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
