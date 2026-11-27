"""Reference evaluator for repeated task arrivals and delayed feedback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from inspect import Parameter, signature
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.decision import (
    attach_decision_info,
    detect_selection_api,
    is_base_default,
    select_decisions,
)
from ..core.env import EventBatchEnvironment, TaskSetEnvironment
from ..core.events import FeedbackTrigger
from ..core.feedback import (
    DELIVERY_EVENT,
    DELIVERY_IMMEDIATE,
    DELIVERY_PERIODIC,
    FeedbackPolicy,
)
from ..core.tracker import BaseTracker, TimeTracker
from ..core.types import (
    Decision,
    EventBatch,
    Interaction,
    PendingDecision,
    StepResult,
    TaskOccurrence,
)
from ._task_set_event_adapter import TaskSetEventBatchAdapter

DECISION_BARRIER_SLOT = "slot"
DECISION_BARRIER_EVENT = "event"
WITHIN_BATCH_FROZEN = "frozen"
WITHIN_BATCH_PENDING_AWARE = "pending_aware"

_DECISION_BARRIERS = {DECISION_BARRIER_SLOT, DECISION_BARRIER_EVENT}
_WITHIN_BATCH_POLICIES = {WITHIN_BATCH_FROZEN, WITHIN_BATCH_PENDING_AWARE}


@dataclass
class _PendingFeedback:
    event_index: int
    interaction: Interaction


@dataclass
class _FeedbackState:
    pending: List[_PendingFeedback] = field(default_factory=list)
    observed: int = 0
    unobserved: int = 0
    released: int = 0
    batches: int = 0
    observed_per_slot: List[int] = field(default_factory=list)
    unobserved_per_slot: List[int] = field(default_factory=list)
    pending_per_slot: List[int] = field(default_factory=list)
    releases_per_slot: List[int] = field(default_factory=list)


class EventBatchEvaluator:
    """Evaluate ordered, possibly repeated task occurrences per time slot.

    The environment arrival schedule, decision barrier, feedback trigger, and
    agent planning state are independent:

    * ``decision_barrier="slot"`` fixes every action in a slot before outcomes
      are processed; ``"event"`` processes occurrences sequentially.
    * ``feedback_trigger`` releases acquired outcomes every K slots or M events.
    * ``within_batch_policy="pending_aware"`` lets an agent observe committed
      actions through explicit pending hooks, never unreleased rewards.
    """

    def __init__(
        self,
        env: Any,
        agent: Any,
        schedule: Any,
        trackers: Optional[Sequence[BaseTracker]] = None,
        *,
        decision_barrier: str = DECISION_BARRIER_SLOT,
        within_batch_policy: str = WITHIN_BATCH_FROZEN,
        feedback_policy: Optional[Mapping[str, Any]] = None,
        feedback_trigger: Optional[Any] = None,
        require_native_event_batch: bool = False,
        verbose: bool = False,
        log_every: int = 100,
    ) -> None:
        if decision_barrier not in _DECISION_BARRIERS:
            raise ValueError(
                f"decision_barrier must be one of {sorted(_DECISION_BARRIERS)}"
            )
        if within_batch_policy not in _WITHIN_BATCH_POLICIES:
            raise ValueError(
                f"within_batch_policy must be one of {sorted(_WITHIN_BATCH_POLICIES)}"
            )
        if not callable(getattr(schedule, "next_event_batch", None)):
            raise TypeError("schedule must provide next_event_batch()")
        if not hasattr(schedule, "n_tasks"):
            raise TypeError("event schedule must expose n_tasks")
        if feedback_trigger is not None and feedback_policy and "delivery" in feedback_policy:
            raise ValueError(
                "configure feedback timing with feedback_trigger or feedback_policy.delivery, not both"
            )

        self.env = env
        self.agent = agent
        self.schedule = schedule
        self.trackers = list(trackers or [])
        self.decision_barrier = decision_barrier
        self.within_batch_policy = within_batch_policy
        self.feedback_policy = FeedbackPolicy.from_config(feedback_policy)
        self.feedback_trigger = (
            FeedbackTrigger.from_config(feedback_trigger)
            if feedback_trigger is not None
            else self._trigger_from_feedback_policy(self.feedback_policy)
        )
        self.require_native_event_batch = bool(require_native_event_batch)
        self.verbose = bool(verbose)
        self.log_every = max(1, int(log_every))

        self._native_event = isinstance(env, EventBatchEnvironment)
        self._native_task_set = isinstance(env, TaskSetEnvironment)
        if self.require_native_event_batch and not self._native_event:
            raise TypeError(
                "require_native_event_batch=True but the environment does not implement "
                "prepare_event_batch/resolve_event_batch"
            )
        if not self._native_event and not self._native_task_set:
            raise TypeError(
                "event-batch evaluation requires an event-batch environment or an atomic "
                "task-set environment"
            )

        self._selection_api = detect_selection_api(agent)
        self._feedback_api = self._detect_feedback_api()
        self._record_pending = getattr(agent, "record_pending_decisions", None)
        self._resolve_pending = getattr(agent, "resolve_pending_decisions", None)
        self._resolve_pending_accepts_observed = self._accepts_observed_status(
            self._resolve_pending
        )
        if self.within_batch_policy == WITHIN_BATCH_PENDING_AWARE and not (
            callable(self._record_pending) and callable(self._resolve_pending)
        ):
            raise TypeError(
                "pending_aware requires agent.record_pending_decisions() and "
                "agent.resolve_pending_decisions()"
            )

    def run(self, n_slots: int) -> Dict[str, Any]:
        if isinstance(n_slots, bool) or not isinstance(n_slots, Integral):
            raise TypeError("n_slots must be a non-negative integer")
        if int(n_slots) < 0:
            raise ValueError("n_slots must be non-negative")
        n_slots = int(n_slots)

        driver = self.env if self._native_event else TaskSetEventBatchAdapter(self.env)
        self.env.reset()
        total_events = 0
        completed_slots = 0
        arrivals_per_slot: List[int] = []
        unique_tasks_per_slot: List[int] = []
        repeated_events = 0
        seen_event_ids = set()
        feedback = _FeedbackState()
        t0 = time.perf_counter()

        for expected_slot in range(1, n_slots + 1):
            try:
                event_batch = self._coerce_event_batch(self.schedule.next_event_batch())
            except StopIteration:
                break
            if event_batch.slot_index != expected_slot:
                raise ValueError(
                    "event schedule slot indices must be contiguous and one-based"
                )
            duplicate_ids = seen_event_ids.intersection(
                occurrence.event_id for occurrence in event_batch.occurrences
            )
            if duplicate_ids:
                raise ValueError("event ids must be unique across the complete run")
            seen_event_ids.update(item.event_id for item in event_batch.occurrences)

            completed_slots += 1
            arrivals_per_slot.append(len(event_batch))
            unique_count = len(set(event_batch.task_ids))
            unique_tasks_per_slot.append(unique_count)
            repeated_events += len(event_batch) - unique_count
            released_this_slot = 0
            observed_before = feedback.observed
            unobserved_before = feedback.unobserved

            self._call_hook("begin_event_batch", event_batch)
            try:
                if self.decision_barrier == DECISION_BARRIER_SLOT:
                    interactions = self._execute_slot_barrier(
                        driver,
                        event_batch,
                        first_event_index=total_events + 1,
                    )
                    total_events += len(interactions)
                    for interaction in interactions:
                        released_this_slot += self._observe_and_maybe_release(
                            interaction,
                            feedback,
                        )
                        self._track(interaction, interaction.event_index or 0)
                else:
                    for occurrence in event_batch.occurrences:
                        total_events += 1
                        interaction = self._execute_one_event(
                            driver,
                            event_batch,
                            occurrence,
                            event_index=total_events,
                        )
                        released_this_slot += self._observe_and_maybe_release(
                            interaction,
                            feedback,
                        )
                        self._track(interaction, total_events)

                if self.feedback_trigger.due_after_slot(event_batch.slot_index):
                    released_this_slot += self._release_all(feedback)
            finally:
                self._call_hook("end_event_batch", event_batch)
            feedback.observed_per_slot.append(feedback.observed - observed_before)
            feedback.unobserved_per_slot.append(feedback.unobserved - unobserved_before)
            feedback.pending_per_slot.append(len(feedback.pending))
            feedback.releases_per_slot.append(released_this_slot)

            if self.verbose and expected_slot % self.log_every == 0:
                self._print_progress(expected_slot, n_slots, total_events)

        elapsed = time.perf_counter() - t0
        output = self._collect_results(elapsed)
        output["event_batch_meta"] = {
            "n_slots_requested": n_slots,
            "n_slots_completed": completed_slots,
            "total_events": total_events,
            "arrivals_per_slot": arrivals_per_slot,
            "unique_tasks_per_slot": unique_tasks_per_slot,
            "repeated_events": repeated_events,
            "repeat_rate": repeated_events / total_events if total_events else 0.0,
            "decision_barrier": self.decision_barrier,
            "within_batch_policy": self.within_batch_policy,
            "feedback_trigger": self.feedback_trigger.to_dict(),
            "feedback_observation": self.feedback_policy.to_dict()["observation"],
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
            "feedback_observed_per_slot": feedback.observed_per_slot,
            "feedback_unobserved_per_slot": feedback.unobserved_per_slot,
            "feedback_pending_per_slot": feedback.pending_per_slot,
            "feedback_releases_per_slot": feedback.releases_per_slot,
            "selection_api": self._selection_api,
            "feedback_api": self._feedback_api,
            "pending_api": (
                "record_pending_decisions/resolve_pending_decisions"
                if self.within_batch_policy == WITHIN_BATCH_PENDING_AWARE
                else None
            ),
            "execution_path": (
                "native_event_batch" if self._native_event else "task_set_event_adapter"
            ),
            "native_event_batch_environment": self._native_event,
            "native_task_set_environment": self._native_task_set,
            "downgrade": not self._native_event,
            "downgrade_reason": (
                None
                if self._native_event
                else "repeated occurrences are decomposed into atomic unique task-set chunks"
            ),
            "clocks": {
                "slot": completed_slots,
                "event": total_events,
                "observed_feedback": feedback.observed,
                "released_feedback": feedback.released,
                "pending_feedback": len(feedback.pending),
                "feedback_batches": feedback.batches,
            },
        }
        return output

    def _execute_slot_barrier(
        self,
        driver: Any,
        event_batch: EventBatch,
        *,
        first_event_index: int,
    ) -> Tuple[Interaction, ...]:
        if not event_batch.occurrences:
            return ()
        observations = driver.prepare_event_batch(event_batch)
        self._validate_observations(observations, event_batch)
        if self.within_batch_policy == WITHIN_BATCH_PENDING_AWARE:
            # Commit exposure/planning state after each action so a repeated task
            # can diversify later choices without observing any outcome.  The
            # environment is still resolved only after every action is fixed.
            selected = []
            recorded_event_ids = []
            try:
                for occurrence, context in zip(
                    event_batch.occurrences, observations.contexts
                ):
                    decision = select_decisions(
                        self.agent,
                        (context,),
                        api_name=self._selection_api,
                    )[0]
                    self._record_decisions((occurrence,), (context,), (decision,))
                    recorded_event_ids.append(occurrence.event_id)
                    selected.append(decision)
            except Exception:
                if recorded_event_ids:
                    self._resolve_pending_events(tuple(recorded_event_ids), observed=False)
                raise
            decisions = tuple(selected)
        else:
            decisions = select_decisions(
                self.agent,
                observations.contexts,
                api_name=self._selection_api,
            )
        actions = tuple(decision.action for decision in decisions)
        try:
            raw_results = tuple(driver.resolve_event_batch(observations, actions))
        except Exception:
            self._resolve_pending_events(
                tuple(item.event_id for item in event_batch.occurrences),
                observed=False,
            )
            raise
        return self._build_interactions(
            observations,
            decisions,
            raw_results,
            first_event_index=first_event_index,
        )

    def _execute_one_event(
        self,
        driver: Any,
        parent_batch: EventBatch,
        occurrence: TaskOccurrence,
        *,
        event_index: int,
    ) -> Interaction:
        singleton_occurrence = TaskOccurrence(
            event_id=occurrence.event_id,
            task_id=occurrence.task_id,
            slot_index=occurrence.slot_index,
            ordinal=0,
            meta=occurrence.meta,
        )
        singleton = EventBatch(
            parent_batch.slot_index,
            (singleton_occurrence,),
            parent_batch.meta,
        )
        observations = driver.prepare_event_batch(singleton)
        self._validate_observations(observations, singleton)
        decision = select_decisions(
            self.agent,
            observations.contexts,
            api_name=self._selection_api,
        )[0]
        self._record_decisions((occurrence,), observations.contexts, (decision,))
        try:
            raw_results = tuple(driver.resolve_event_batch(observations, (decision.action,)))
        except Exception:
            self._resolve_pending_events((occurrence.event_id,), observed=False)
            raise
        interaction = self._build_interactions(
            observations,
            (decision,),
            raw_results,
            first_event_index=event_index,
            public_occurrences=(occurrence,),
            public_batch_size=len(parent_batch),
        )[0]
        return interaction

    def _record_decisions(
        self,
        occurrences: Sequence[TaskOccurrence],
        contexts: Sequence[Any],
        decisions: Sequence[Decision],
    ) -> None:
        if self.within_batch_policy != WITHIN_BATCH_PENDING_AWARE:
            return
        values = tuple(
            PendingDecision(occurrence, context, decision)
            for occurrence, context, decision in zip(occurrences, contexts, decisions)
        )
        self._record_pending(values)

    def _observe_and_maybe_release(
        self,
        interaction: Interaction,
        state: _FeedbackState,
    ) -> int:
        event_index = int(interaction.event_index or 0)
        slot_index = int(interaction.slot_index or interaction.round_index)
        if not self.feedback_policy.should_observe(slot_index, state.observed):
            state.unobserved += 1
            self._resolve_pending_events((interaction.event_id,), observed=False)
            return self._release_if_event_due(event_index, state)
        state.observed += 1
        state.pending.append(_PendingFeedback(event_index, interaction))
        return self._release_if_event_due(event_index, state)

    def _release_if_event_due(self, event_index: int, state: _FeedbackState) -> int:
        if self.feedback_trigger.due_after_event(event_index):
            return self._release_all(state)
        return 0

    def _release_all(self, state: _FeedbackState) -> int:
        if not state.pending:
            return 0
        interactions = tuple(item.interaction for item in state.pending)
        self._release_feedback(interactions)
        self._resolve_pending_events(
            tuple(item.event_id for item in interactions), observed=True
        )
        count = len(interactions)
        state.pending.clear()
        state.released += count
        state.batches += 1
        return count

    def _release_feedback(self, interactions: Tuple[Interaction, ...]) -> None:
        if self._feedback_api == "update_interactions":
            self.agent.update_interactions(interactions)
            return
        if self._feedback_api == "update_batch":
            self.agent.update_batch(
                tuple((item.context, item.action, item.result.reward) for item in interactions)
            )
            return
        for item in interactions:
            self.agent.update(item.context, item.action, item.result.reward)

    def _resolve_pending_events(
        self, event_ids: Sequence[Any], *, observed: bool
    ) -> None:
        if self.within_batch_policy == WITHIN_BATCH_PENDING_AWARE:
            values = tuple(event_ids)
            if self._resolve_pending_accepts_observed:
                self._resolve_pending(values, observed=observed)
            else:
                self._resolve_pending(values)

    @staticmethod
    def _accepts_observed_status(hook: Any) -> bool:
        """Preserve compatibility with the original one-argument pending hook."""
        if not callable(hook):
            return False
        try:
            parameters = signature(hook).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            item.name == "observed" or item.kind is Parameter.VAR_KEYWORD
            for item in parameters
        )

    @staticmethod
    def _build_interactions(
        observations: Any,
        decisions: Sequence[Decision],
        raw_results: Sequence[Any],
        *,
        first_event_index: int,
        public_occurrences: Optional[Sequence[TaskOccurrence]] = None,
        public_batch_size: Optional[int] = None,
    ) -> Tuple[Interaction, ...]:
        contexts = tuple(observations.contexts)
        occurrences = tuple(public_occurrences or observations.event_batch.occurrences)
        if not (len(contexts) == len(decisions) == len(raw_results) == len(occurrences)):
            raise ValueError("event contexts, decisions, and results must align one-to-one")
        output = []
        for offset, (occurrence, context, decision, raw_result) in enumerate(
            zip(occurrences, contexts, decisions, raw_results)
        ):
            opt_reward = getattr(raw_result, "opt_reward", None)
            if opt_reward is None:
                opt_reward = getattr(raw_result, "optimal_reward", None)
            if opt_reward is None:
                raise ValueError("environment event result must provide opt_reward")
            event_index = first_event_index + offset
            info = attach_decision_info(getattr(raw_result, "info", {}), decision)
            info.setdefault("slot_index", occurrence.slot_index)
            info.setdefault("event_index", event_index)
            info.setdefault("event_id", occurrence.event_id)
            info.setdefault("task_id", occurrence.task_id)
            info.setdefault(
                "event_batch_size",
                len(observations.event_batch)
                if public_batch_size is None
                else int(public_batch_size),
            )
            result = StepResult(
                reward=float(getattr(raw_result, "reward")),
                opt_reward=float(opt_reward),
                opt_action=getattr(
                    raw_result,
                    "opt_action",
                    getattr(raw_result, "optimal_action", None),
                ),
                info=info,
            )
            output.append(
                Interaction(
                    round_index=occurrence.slot_index,
                    task_id=occurrence.task_id,
                    context=context,
                    action=decision.action,
                    result=result,
                    decision=decision,
                    event_id=occurrence.event_id,
                    slot_index=occurrence.slot_index,
                    event_index=event_index,
                )
            )
        return tuple(output)

    @staticmethod
    def _validate_observations(observations: Any, event_batch: EventBatch) -> None:
        try:
            returned = observations.event_batch
            contexts = tuple(observations.contexts)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                "prepare_event_batch() must return an EventObservationBatch-like object"
            ) from exc
        returned_ids = tuple(item.event_id for item in returned.occurrences)
        requested_ids = tuple(item.event_id for item in event_batch.occurrences)
        if returned_ids != requested_ids or len(contexts) != len(event_batch):
            raise ValueError("event observations do not align with the requested occurrences")
        for occurrence, context in zip(event_batch.occurrences, contexts):
            if context.task_id is not None and context.task_id != occurrence.task_id:
                raise ValueError("event context task id does not match its occurrence")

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
        raise TypeError("agent must provide update_interactions(), update_batch(), or update()")

    @staticmethod
    def _trigger_from_feedback_policy(policy: FeedbackPolicy) -> FeedbackTrigger:
        if policy.delivery in {DELIVERY_EVENT, DELIVERY_IMMEDIATE}:
            return FeedbackTrigger(unit="event", period=1)
        if policy.delivery == DELIVERY_PERIODIC:
            return FeedbackTrigger(unit="slot", period=policy.period)
        return FeedbackTrigger(unit="slot", period=1)

    @staticmethod
    def _coerce_event_batch(raw_batch: Any) -> EventBatch:
        if isinstance(raw_batch, EventBatch):
            return raw_batch
        try:
            slot_index = raw_batch.slot_index
            raw_occurrences = tuple(raw_batch.occurrences)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                "schedule.next_event_batch() must return an EventBatch-like object"
            ) from exc
        occurrences = tuple(
            TaskOccurrence(
                event_id=item.event_id,
                task_id=item.task_id,
                slot_index=item.slot_index,
                ordinal=item.ordinal,
                meta=getattr(item, "meta", {}),
            )
            for item in raw_occurrences
        )
        return EventBatch(slot_index, occurrences, getattr(raw_batch, "meta", {}))

    def _track(self, interaction: Interaction, event_index: int) -> None:
        for tracker in self.trackers:
            tracker.on_step(
                event_index,
                interaction.context,
                interaction.action,
                interaction.result,
            )

    def _call_hook(self, name: str, event_batch: EventBatch) -> None:
        hook = getattr(self.agent, name, None)
        if callable(hook):
            hook(event_batch)

    def _print_progress(self, slot: int, n_slots: int, total_events: int) -> None:
        print(f"  event slot {slot:>5}/{n_slots}  events={total_events}")

    def _collect_results(self, elapsed: float) -> Dict[str, Any]:
        output: Dict[str, Any] = {}
        for tracker in self.trackers:
            if isinstance(tracker, TimeTracker):
                tracker.set_total_time(elapsed)
            output[tracker.name] = tracker.summary()
        return output


__all__ = [
    "DECISION_BARRIER_EVENT",
    "DECISION_BARRIER_SLOT",
    "EventBatchEvaluator",
    "WITHIN_BATCH_FROZEN",
    "WITHIN_BATCH_PENDING_AWARE",
]
