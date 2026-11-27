"""Round-based evaluation for stochastic per-slot user arrivals.

Feedback has two independent axes: delivery controls when acquired outcomes
reach the agent, while observation controls which outcomes are acquired. The
legacy ``update_at`` values remain compatible aliases.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..core.decision import (
    attach_decision_info,
    detect_selection_api,
    is_base_default,
    select_decisions,
)
from ..core.feedback import DELIVERY_IMMEDIATE, DELIVERY_PERIODIC, FeedbackPolicy
from ..core.tracker import BaseTracker, TimeTracker
from ..core.types import Interaction, StepResult
from ..envs.participation import ParticipationModel, ScriptedArrival

UPDATE_AT_IMMEDIATE = "immediate"
UPDATE_AT_ROUND_END = "round_end"
_VALID_UPDATE_AT = {UPDATE_AT_IMMEDIATE, UPDATE_AT_ROUND_END}


@dataclass
class _PendingFeedback:
    feedback_id: int
    action_round: int
    due_round: int
    interaction: Interaction


class RoundEvaluator:
    """Drive an agent over stochastic multi-arrival logical rounds.

    ``feedback_policy`` supports round-end or every-K-round delivery combined
    with all, every-K-round, or budgeted observation. If it is omitted,
    ``update_at`` preserves the historical immediate/round-end behavior.
    """

    def __init__(
        self,
        env: Any,
        agent: Any,
        participation: ParticipationModel,
        trackers: Optional[List[BaseTracker]] = None,
        update_at: str = UPDATE_AT_ROUND_END,
        feedback_policy: Optional[Mapping[str, Any]] = None,
        _allow_legacy_immediate: bool = True,
        verbose: bool = False,
        log_every: int = 100,
    ) -> None:
        if update_at not in _VALID_UPDATE_AT:
            raise ValueError(
                f"update_at must be one of {sorted(_VALID_UPDATE_AT)}, got {update_at!r}"
            )
        self.env = env
        self.agent = agent
        self.participation = participation
        self.trackers = trackers or []
        self.update_at = update_at
        self.feedback_policy = FeedbackPolicy.from_config(
            feedback_policy,
            legacy_update_at=update_at,
            allow_legacy_immediate=_allow_legacy_immediate,
        )
        self._selection_api = detect_selection_api(agent)
        self._feedback_api = self._detect_feedback_api()
        self.verbose = bool(verbose)
        self.log_every = max(1, int(log_every))

    def run(self, n_rounds: int) -> Dict[str, Any]:
        if isinstance(n_rounds, bool) or not isinstance(n_rounds, Integral):
            raise TypeError("n_rounds must be a positive integer")
        if n_rounds <= 0:
            raise ValueError("n_rounds must be a positive integer")
        n_rounds = int(n_rounds)

        env = self.env
        agent = self.agent
        participation = self.participation
        if not hasattr(env, "_arrival"):
            raise AttributeError(
                "RoundEvaluator requires an environment that exposes `_arrival`. "
                "All multi-user built-in environments provide this arrival slot."
            )
        original_arrival = env._arrival
        scripted = ScriptedArrival(n_users=participation.n_users)
        env._arrival = scripted

        global_step = 0
        per_round_counts: List[int] = []
        releases_per_round: List[int] = []
        pending: List[_PendingFeedback] = []
        feedback_id = 0
        observed_count = 0
        unobserved_count = 0
        released_count = 0
        feedback_batches = 0

        env.reset()
        t0 = time.perf_counter()
        try:
            for round_idx in range(1, n_rounds + 1):
                released, batches = self._release_due(
                    pending,
                    round_idx,
                    include_current=self.feedback_policy.delivery != DELIVERY_PERIODIC,
                )
                released_count += released
                feedback_batches += batches
                participants = participation.next_round()
                per_round_counts.append(len(participants))

                for uid in participants:
                    scripted.push(uid)
                    context = env.get_context()
                    decision = select_decisions(
                        agent,
                        (context,),
                        api_name=self._selection_api,
                    )[0]
                    raw_step = env.step(decision.action)
                    step = self._normalize_step(raw_step, round_idx, decision)
                    interaction = Interaction(
                        round_index=round_idx,
                        task_id=(context.task_id if context.task_id is not None else uid),
                        context=context,
                        action=decision.action,
                        result=step,
                        decision=decision,
                    )

                    if self.feedback_policy.should_observe(round_idx, observed_count):
                        event = _PendingFeedback(
                            feedback_id=feedback_id,
                            action_round=round_idx,
                            due_round=self.feedback_policy.due_round(round_idx),
                            interaction=interaction,
                        )
                        feedback_id += 1
                        observed_count += 1
                        if self.feedback_policy.delivery == DELIVERY_IMMEDIATE:
                            # Preserve the historical immediate contract exactly:
                            # it calls scalar update, never a one-sample batch hook.
                            agent.update(context, decision.action, step.reward)
                            released_count += 1
                            released += 1
                        else:
                            pending.append(event)
                    else:
                        unobserved_count += 1

                    # Historical immediate mode updates before tracker callbacks;
                    # deferred policies still have no update at this point.
                    global_step += 1
                    for tracker in self.trackers:
                        tracker.on_step(global_step, context, decision.action, step)

                end_released, batches = self._release_due(
                    pending,
                    round_idx,
                    include_current=True,
                )
                released += end_released
                released_count += end_released
                feedback_batches += batches
                releases_per_round.append(released)

                if self.verbose and round_idx % self.log_every == 0:
                    self._print_progress(round_idx, n_rounds, global_step)
        finally:
            env._arrival = original_arrival

        elapsed = time.perf_counter() - t0
        out = self._collect_results(elapsed)
        out["round_meta"] = {
            "n_rounds": n_rounds,
            "total_steps": global_step,
            "execution_path": "round_multi_arrival",
            "selection_api": (
                "select_arm"
                if self._selection_api == "select_arm_fallback"
                else self._selection_api
            ),
            "feedback_api": self._feedback_api,
            "participants_per_round": per_round_counts,
            "update_at": self.update_at,
            "feedback_policy": self.feedback_policy.to_dict(),
            "feedback_observed": observed_count,
            "feedback_cost": observed_count,
            "feedback_budget_remaining": (
                None
                if self.feedback_policy.budget is None
                else max(0, self.feedback_policy.budget - observed_count)
            ),
            "feedback_unobserved": unobserved_count,
            "feedback_released": released_count,
            "feedback_pending_end": len(pending),
            "feedback_batches": feedback_batches,
            "feedback_releases_per_round": releases_per_round,
        }
        return out

    def _release_due(
        self,
        pending: List[_PendingFeedback],
        round_idx: int,
        *,
        include_current: bool,
    ) -> Tuple[int, int]:
        due = [
            event
            for event in pending
            if event.due_round < round_idx
            or (include_current and event.due_round == round_idx)
        ]
        if not due:
            return 0, 0
        due_ids = {event.feedback_id for event in due}
        pending[:] = [event for event in pending if event.feedback_id not in due_ids]
        due.sort(key=lambda event: (event.due_round, event.feedback_id))
        self._release_feedback(tuple(event.interaction for event in due))
        return len(due), 1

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
    def _normalize_step(raw_step: Any, round_idx: int, decision: Any) -> StepResult:
        reward = float(getattr(raw_step, "reward"))
        opt_reward = getattr(raw_step, "opt_reward", None)
        if opt_reward is None:
            opt_reward = getattr(raw_step, "optimal_reward", None)
        if opt_reward is None:
            raise ValueError(
                "environment step must provide opt_reward or optimal_reward; "
                "falling back to reward would make reported regret identically zero"
            )
        info = attach_decision_info(getattr(raw_step, "info", {}), decision)
        info.setdefault("round", round_idx)
        return StepResult(
            reward=reward,
            opt_reward=float(opt_reward),
            opt_action=getattr(
                raw_step,
                "opt_action",
                getattr(raw_step, "optimal_action", None),
            ),
            info=info,
        )

    def _print_progress(self, round_idx: int, total_rounds: int, global_step: int) -> None:
        snippets: List[str] = []
        for tracker in self.trackers:
            summary = tracker.summary()
            if "cumulative_regret" in summary:
                snippets.append(f"regret={summary['cumulative_regret']:.1f}")
            elif "cumulative_reward" in summary:
                snippets.append(f"reward={summary['cumulative_reward']:.1f}")
        print(
            f"  round {round_idx:>5}/{total_rounds}  "
            f"steps={global_step}  {' | '.join(snippets)}"
        )

    def _collect_results(self, elapsed: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for tracker in self.trackers:
            if isinstance(tracker, TimeTracker):
                tracker.set_total_time(elapsed)
            out[tracker.name] = tracker.summary()
        return out


__all__ = [
    "UPDATE_AT_IMMEDIATE",
    "UPDATE_AT_ROUND_END",
    "FeedbackPolicy",
    "RoundEvaluator",
]
