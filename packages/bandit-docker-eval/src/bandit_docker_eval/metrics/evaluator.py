"""
Core evaluation loop — drives agent-environment interaction.

The loop supports two environment styles:
- Legacy: reset() -> None, get_context() -> ArmContext, step() -> StepResult
- V2:     reset() -> context, step() -> BanditStep (with next context)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core.decision import attach_decision_info, detect_selection_api, select_decisions
from ..core.tracker import BaseTracker, TimeTracker


@dataclass
class _TrackerStep:
    """Normalized step payload for trackers."""

    reward: float
    opt_reward: float
    opt_action: Optional[int] = None
    info: Dict[str, Any] = field(default_factory=dict)


class Evaluator:
    """Run agent-environment interaction with protocol adaptation.

    Parameters
    ----------
    env : BaseEnvironment or BaseEnv
        Environment instance (legacy or v2 style).
    agent : BaseBanditAgent
        Agent instance.
    trackers : list[BaseTracker]
        Metric trackers to notify after each step.
    verbose : bool
        Print progress every ``log_every`` steps.
    log_every : int
        Logging interval.
    """

    def __init__(
        self,
        env: Any,
        agent: Any,
        trackers: Optional[List[BaseTracker]] = None,
        verbose: bool = False,
        log_every: int = 500,
    ):
        self.env = env
        self.agent = agent
        self.trackers = trackers or []
        self.verbose = verbose
        self.log_every = log_every

    def run(self, n_steps: int) -> Dict[str, Any]:
        """Execute *n_steps* rounds and return tracked metrics.

        Returns
        -------
        dict
            ``{tracker_name: tracker.summary(), ...}``
        """
        env = self.env
        agent = self.agent
        selection_api = detect_selection_api(agent)

        context = self._initial_context(env)
        t0 = time.perf_counter()

        for t in range(1, n_steps + 1):
            for tracker in self.trackers:
                on_observation = getattr(tracker, "on_observation", None)
                if callable(on_observation):
                    on_observation(t, context)
            decision = select_decisions(agent, (context,), api_name=selection_api)[0]
            action = decision.action
            raw_step = env.step(action)
            step = self._normalize_step(raw_step, decision)

            # Keep legacy semantics: update with pre-action context.
            agent.update(context, action, step.reward)

            for tracker in self.trackers:
                tracker.on_step(t, context, action, step)

            context = self._next_context(env, raw_step)

            if self.verbose and t % self.log_every == 0:
                self._print_progress(t, n_steps)

        elapsed = time.perf_counter() - t0
        return self._collect_results(elapsed)

    @staticmethod
    def _initial_context(env: Any) -> Any:
        reset_ret = env.reset()
        if hasattr(env, "get_context"):
            return env.get_context()
        return reset_ret

    @staticmethod
    def _next_context(env: Any, raw_step: Any) -> Any:
        if getattr(raw_step, "done", False):
            reset_ret = env.reset()
            if hasattr(env, "get_context"):
                return env.get_context()
            return reset_ret

        if hasattr(env, "get_context"):
            return env.get_context()

        if hasattr(raw_step, "context"):
            return raw_step.context

        reset_ret = env.reset()
        if hasattr(env, "get_context"):
            return env.get_context()
        return reset_ret

    @staticmethod
    def _normalize_step(raw_step: Any, decision: Any = None) -> _TrackerStep:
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
        info = (
            attach_decision_info(getattr(raw_step, "info", {}), decision)
            if decision is not None
            else dict(getattr(raw_step, "info", {}) or {})
        )
        return _TrackerStep(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info=info,
        )

    def _print_progress(self, step: int, total: int) -> None:
        snippets: List[str] = []
        for tracker in self.trackers:
            summary = tracker.summary()
            if "cumulative_regret" in summary:
                snippets.append(f"regret={summary['cumulative_regret']:.1f}")
            elif "cumulative_reward" in summary:
                snippets.append(f"reward={summary['cumulative_reward']:.1f}")
        print(f"  step {step:>6}/{total}  {' | '.join(snippets)}")

    def _collect_results(self, elapsed: float) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for tracker in self.trackers:
            if isinstance(tracker, TimeTracker):
                tracker.set_total_time(elapsed)
            out[tracker.name] = tracker.summary()
        return out


# Backward-compatible alias
EvaluatorV2 = Evaluator
