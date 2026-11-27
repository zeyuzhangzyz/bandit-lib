"""
Experiment-driven exploration profiling utilities.

This module focuses on one practical question:
"Which exploration strength works best for my setup?"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .runner import run_experiment

# Curated single-parameter tuning grids: one exploration knob per agent.
# (Single-parameter tuning is the practical default; pass custom grids to
# override or to add agents not listed here.)
DEFAULT_EXPLORATION_GRIDS: Dict[str, Tuple[str, List[float]]] = {
    # Classical
    "linucb": ("alpha", [0.05, 0.1, 0.5, 1.0, 2.0, 4.0]),
    "linucb_ind": ("alpha", [0.05, 0.1, 0.5, 1.0, 2.0, 4.0]),
    "ucb1": ("c", [0.25, 0.5, 1.0, 2.0, 4.0]),
    "egreedy": ("epsilon", [0.01, 0.05, 0.1, 0.2, 0.35]),
    "thompson": ("v", [0.25, 0.5, 1.0, 2.0, 4.0]),
    # Clustering — exploration coefficient is the dominant regret knob.
    "club": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "sclub": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "cofiba": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "unicorn": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "uniscorn": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "locb": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
    "oracle": ("alpha", [0.1, 0.25, 0.5, 1.0, 2.0]),
}


@dataclass
class ExplorationTrial:
    agent: str
    param: str
    value: float
    summary: Dict[str, Any]

    @property
    def cumulative_regret(self) -> float:
        return float(self.summary.get("regret_cumulative_regret_mean", np.inf))

    @property
    def cumulative_reward(self) -> float:
        return float(self.summary.get("reward_cumulative_reward_mean", -np.inf))


@dataclass
class ExplorationReport:
    env: str
    n_steps: int
    n_runs: int
    n_arms: int
    dim: int
    trials: List[ExplorationTrial] = field(default_factory=list)
    best_by_agent: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "env": self.env,
            "n_steps": self.n_steps,
            "n_runs": self.n_runs,
            "n_arms": self.n_arms,
            "dim": self.dim,
            "trials": [
                {
                    "agent": t.agent,
                    "param": t.param,
                    "value": t.value,
                    "summary": t.summary,
                }
                for t in self.trials
            ],
            "best_by_agent": self.best_by_agent,
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, default=str)
        return out

    def to_markdown(self) -> str:
        lines = [
            "# Exploration Benchmark Report",
            "",
            f"- env: `{self.env}`",
            f"- n_steps: `{self.n_steps}`",
            f"- n_runs: `{self.n_runs}`",
            f"- n_arms: `{self.n_arms}`",
            f"- dim: `{self.dim}`",
            "",
            "## Best Config Per Agent",
            "",
            "| agent | param | value | cum_regret | cum_reward |",
            "|---|---:|---:|---:|---:|",
        ]
        for agent, record in sorted(self.best_by_agent.items()):
            lines.append(
                f"| {agent} | {record['param']} | {record['value']} | "
                f"{record['cumulative_regret']:.4f} | {record['cumulative_reward']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## All Trials",
                "",
                "| agent | param | value | cum_regret | cum_reward |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for t in sorted(self.trials, key=lambda x: (x.agent, x.value)):
            lines.append(
                f"| {t.agent} | {t.param} | {t.value} | "
                f"{t.cumulative_regret:.4f} | {t.cumulative_reward:.4f} |"
            )
        return "\n".join(lines)


def _best_trial(trials: Sequence[ExplorationTrial]) -> Optional[ExplorationTrial]:
    if not trials:
        return None
    # Main objective: lower cumulative regret.
    # Tiebreaker: higher cumulative reward.
    return min(trials, key=lambda t: (t.cumulative_regret, -t.cumulative_reward))


def run_exploration_scan(
    agent: str,
    param_name: str,
    param_values: Sequence[float],
    env: str = "synthetic",
    n_steps: int = 5000,
    n_runs: int = 5,
    n_arms: int = 10,
    dim: int = 20,
    env_params: Optional[Dict[str, Any]] = None,
    base_agent_params: Optional[Dict[str, Any]] = None,
    metrics: Optional[List[str]] = None,
    parallel: bool = False,
    n_jobs: int = 1,
    verbose: bool = False,
) -> List[ExplorationTrial]:
    trials: List[ExplorationTrial] = []
    base = dict(base_agent_params or {})

    for value in param_values:
        params = dict(base)
        params[param_name] = value
        result = run_experiment(
            agents=[agent],
            env=env,
            n_steps=n_steps,
            n_runs=n_runs,
            n_arms=n_arms,
            dim=dim,
            env_params=env_params or {},
            agent_params={agent: params},
            metrics=metrics or ["regret", "reward", "time"],
            parallel=parallel,
            n_jobs=n_jobs,
            plot=False,
            verbose=verbose,
        )
        summary = result.get_summary(agent)
        trials.append(
            ExplorationTrial(agent=agent, param=param_name, value=float(value), summary=summary)
        )
    return trials


def run_exploration_benchmark(
    agents: Sequence[str],
    env: str = "synthetic",
    n_steps: int = 5000,
    n_runs: int = 5,
    n_arms: int = 10,
    dim: int = 20,
    env_params: Optional[Dict[str, Any]] = None,
    custom_grids: Optional[Dict[str, Tuple[str, List[float]]]] = None,
    parallel: bool = False,
    n_jobs: int = 1,
    verbose: bool = False,
) -> ExplorationReport:
    grids = dict(DEFAULT_EXPLORATION_GRIDS)
    if custom_grids:
        grids.update(custom_grids)

    report = ExplorationReport(
        env=env,
        n_steps=n_steps,
        n_runs=n_runs,
        n_arms=n_arms,
        dim=dim,
    )

    for agent in agents:
        if agent not in grids:
            raise KeyError(
                f"No exploration grid configured for '{agent}'. "
                f"Provide custom_grids or use one of: {sorted(grids.keys())}"
            )
        param, values = grids[agent]
        trials = run_exploration_scan(
            agent=agent,
            param_name=param,
            param_values=values,
            env=env,
            n_steps=n_steps,
            n_runs=n_runs,
            n_arms=n_arms,
            dim=dim,
            env_params=env_params,
            parallel=parallel,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        report.trials.extend(trials)
        best = _best_trial(trials)
        if best is not None:
            report.best_by_agent[agent] = {
                "param": best.param,
                "value": best.value,
                "cumulative_regret": best.cumulative_regret,
                "cumulative_reward": best.cumulative_reward,
            }
    return report
