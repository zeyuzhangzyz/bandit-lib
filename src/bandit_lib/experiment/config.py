"""
Experiment configuration and management.

This module provides a unified way to configure and run bandit experiments
with support for various experiment types and parameters.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np


class ExperimentType(Enum):
    """Types of experiments."""

    SINGLE = "single"  # Single agent evaluation
    COMPARISON = "comparison"  # Multiple agents comparison
    ABLATION = "ablation"  # Hyperparameter ablation
    CROSS_VALIDATION = "cv"  # Cross-validation
    SENSITIVITY = "sensitivity"  # Sensitivity analysis


class MetricType(Enum):
    """Types of metrics to track."""

    REGRET = "regret"
    REWARD = "reward"
    ACCURACY = "accuracy"
    TIME = "time"
    CUSTOM = "custom"


@dataclass
class Hyperparameter:
    """Definition of a hyperparameter.

    Attributes
    ----------
    name : str
        Name of the hyperparameter.
    value : Any
        Current value.
    default : Any
        Default value.
    range : tuple, optional
        Valid range (min, max) for numeric parameters.
    choices : list, optional
        Valid choices for categorical parameters.
    scale : str, optional
        Scale for numeric parameters: 'linear', 'log'.
    """

    name: str
    value: Any = None
    default: Any = None
    range: Optional[Tuple[float, float]] = None
    choices: Optional[List[Any]] = None
    scale: str = "linear"

    def __post_init__(self):
        if self.value is None:
            self.value = self.default


@dataclass
class AgentSpec:
    """Specification for an agent in an experiment.

    Attributes
    ----------
    name : str
        Name of the agent.
    params : Dict[str, Any]
        Agent parameters.
    """

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "params": self.params}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentSpec":
        return cls(name=d["name"], params=d.get("params", {}))


@dataclass
class EnvSpec:
    """Specification for an environment in an experiment.

    Attributes
    ----------
    name : str
        Name of the environment.
    params : Dict[str, Any]
        Environment parameters.
    n_arms : int, optional
        Number of arms.
    dim : int, optional
        Feature dimension.
    """

    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    n_arms: Optional[int] = None
    dim: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {"name": self.name, "params": self.params}
        if self.n_arms is not None:
            d["n_arms"] = self.n_arms
        if self.dim is not None:
            d["dim"] = self.dim
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnvSpec":
        return cls(
            name=d["name"],
            params=d.get("params", {}),
            n_arms=d.get("n_arms"),
            dim=d.get("dim"),
        )


@dataclass
class ScheduleSpec:
    """Specification for the active task-set schedule :math:`S_t`."""

    name: str = "sequential"
    params: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"name": self.name, "params": self.params}
        if self.seed is not None:
            data["seed"] = self.seed
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScheduleSpec":
        return cls(
            name=data.get("name", "sequential"),
            params=data.get("params", {}),
            seed=data.get("seed"),
        )


@dataclass
class InteractionSpec:
    """General task-set interaction semantics.

    ``decision_barrier`` controls whether every action in a task set is chosen
    before any feedback can affect the agent. ``feedback_release`` controls
    when the resulting transitions are delivered. Keeping these axes separate
    covers sequential, block/meta, multi-task and concurrent/federated runs
    without naming any of those scenarios in the executor.
    """

    schedule: ScheduleSpec = field(default_factory=ScheduleSpec)
    n_rounds: Optional[int] = None
    decision_barrier: str = "task_set"
    feedback_release: str = "task_set_end"
    feedback_policy: Dict[str, Any] = field(default_factory=dict)
    require_native_batch: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.schedule, dict):
            self.schedule = ScheduleSpec.from_dict(self.schedule)
        if self.n_rounds is not None and int(self.n_rounds) <= 0:
            raise ValueError("interaction.n_rounds must be positive")
        if self.decision_barrier not in {"task_set", "event"}:
            raise ValueError("interaction.decision_barrier must be 'task_set' or 'event'")
        if self.feedback_release not in {"task_set_end", "event"}:
            raise ValueError("interaction.feedback_release must be 'task_set_end' or 'event'")
        if not isinstance(self.feedback_policy, dict):
            raise TypeError("interaction.feedback_policy must be a mapping")
        if self.feedback_policy:
            from ..core.feedback import FeedbackPolicy

            FeedbackPolicy.from_config(
                self.feedback_policy,
                legacy_feedback_release=self.feedback_release,
                allow_event=True,
            )

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "schedule": self.schedule.to_dict(),
            "decision_barrier": self.decision_barrier,
            "feedback_release": self.feedback_release,
            "require_native_batch": self.require_native_batch,
        }
        if self.feedback_policy:
            data["feedback"] = copy.deepcopy(self.feedback_policy)
        if self.n_rounds is not None:
            data["n_rounds"] = self.n_rounds
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InteractionSpec":
        return cls(
            schedule=ScheduleSpec.from_dict(data.get("schedule", {})),
            n_rounds=data.get("n_rounds"),
            decision_barrier=data.get("decision_barrier", "task_set"),
            feedback_release=data.get("feedback_release", "task_set_end"),
            feedback_policy=copy.deepcopy(
                data.get("feedback", data.get("feedback_policy", {}))
            ),
            require_native_batch=bool(data.get("require_native_batch", False)),
        )


@dataclass
class EventInteractionSpec:
    """Repeated-arrival interaction over logical time slots."""

    schedule: ScheduleSpec = field(
        default_factory=lambda: ScheduleSpec(name="iid_with_replacement")
    )
    n_slots: Optional[int] = None
    decision_barrier: str = "slot"
    within_batch_policy: str = "frozen"
    feedback_policy: Dict[str, Any] = field(default_factory=dict)
    feedback_trigger: Dict[str, Any] = field(default_factory=dict)
    require_native_event_batch: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.schedule, dict):
            self.schedule = ScheduleSpec.from_dict(self.schedule)
        if self.n_slots is not None:
            if (
                isinstance(self.n_slots, bool)
                or not isinstance(self.n_slots, Integral)
                or int(self.n_slots) <= 0
            ):
                raise ValueError("event interaction n_slots must be a positive integer")
            self.n_slots = int(self.n_slots)
        if self.decision_barrier not in {"slot", "event"}:
            raise ValueError("event decision_barrier must be 'slot' or 'event'")
        if self.within_batch_policy not in {"frozen", "pending_aware"}:
            raise ValueError(
                "event within_batch_policy must be 'frozen' or 'pending_aware'"
            )
        if not isinstance(self.feedback_policy, dict):
            raise TypeError("event feedback_policy must be a mapping")
        if not isinstance(self.feedback_trigger, dict):
            raise TypeError("event feedback_trigger must be a mapping")
        if self.feedback_policy:
            from ..core.feedback import FeedbackPolicy

            FeedbackPolicy.from_config(self.feedback_policy)
        if self.feedback_trigger:
            from ..core.events import FeedbackTrigger

            FeedbackTrigger.from_config(self.feedback_trigger)
        if self.feedback_trigger and "delivery" in self.feedback_policy:
            raise ValueError(
                "event feedback timing must use feedback_trigger or feedback_policy.delivery"
            )

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "kind": "event_batch",
            "schedule": self.schedule.to_dict(),
            "decision_barrier": self.decision_barrier,
            "within_batch_policy": self.within_batch_policy,
            "require_native_event_batch": self.require_native_event_batch,
        }
        if self.n_slots is not None:
            data["n_slots"] = self.n_slots
        if self.feedback_policy:
            data["feedback"] = copy.deepcopy(self.feedback_policy)
        if self.feedback_trigger:
            data["feedback_trigger"] = copy.deepcopy(self.feedback_trigger)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EventInteractionSpec":
        return cls(
            schedule=ScheduleSpec.from_dict(
                data.get("schedule", {"name": "iid_with_replacement"})
            ),
            n_slots=data.get("n_slots", data.get("n_rounds")),
            decision_barrier=data.get("decision_barrier", "slot"),
            within_batch_policy=data.get("within_batch_policy", "frozen"),
            feedback_policy=copy.deepcopy(
                data.get("feedback", data.get("feedback_policy", {}))
            ),
            feedback_trigger=copy.deepcopy(data.get("feedback_trigger", {})),
            require_native_event_batch=bool(
                data.get("require_native_event_batch", False)
            ),
        )


@dataclass
class ExperimentConfig:
    """Complete configuration for a bandit experiment.

    This is the main configuration class that defines all aspects of an experiment.

    Attributes
    ----------
    exp_type : ExperimentType
        Type of experiment.
    agents : List[AgentSpec]
        List of agents to evaluate.
    env : EnvSpec
        Environment specification.
    n_steps : int
        Number of steps per run.
    n_runs : int
        Number of random seeds/runs.
    seeds : List[int], optional
        Random seeds. If None, uses range(n_runs).
    metrics : List[str], optional
        Metrics to track.
    save_dir : str, optional
        Directory to save results.
    verbose : bool
        Whether to print progress.
    """

    exp_type: ExperimentType = ExperimentType.COMPARISON
    agents: List[AgentSpec] = field(default_factory=list)
    env: Optional[EnvSpec] = None
    n_steps: int = 5000
    n_runs: int = 5
    seeds: Optional[List[int]] = None
    metrics: List[str] = field(default_factory=lambda: ["regret", "reward", "time"])
    save_dir: Optional[str] = None
    verbose: bool = True
    plot: bool = True

    # Additional options
    parallel: bool = False
    n_jobs: int = 1
    track_detailed: bool = False  # Store per-step data
    # Compact recording: keep regret/reward only at this many rounds instead of
    # every step (memory independent of n_steps); None keeps every step.
    record_checkpoints: Optional[int] = None
    checkpoint_spacing: str = "linear"
    early_stopping: Optional[Dict[str, Any]] = None
    interaction: Optional[Union[InteractionSpec, EventInteractionSpec]] = None

    def __post_init__(self):
        if self.n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {self.n_steps}")
        if self.n_runs <= 0:
            raise ValueError(f"n_runs must be positive, got {self.n_runs}")
        if self.n_jobs <= 0:
            raise ValueError(f"n_jobs must be positive, got {self.n_jobs}")
        if not self.agents:
            raise ValueError("agents must not be empty")

        if isinstance(self.interaction, dict):
            kind = str(self.interaction.get("kind", "task_set")).lower()
            self.interaction = (
                EventInteractionSpec.from_dict(self.interaction)
                if kind in {"event", "event_batch"}
                else InteractionSpec.from_dict(self.interaction)
            )

        if self.seeds is None:
            self.seeds = list(range(self.n_runs))
        else:
            self.seeds = list(self.seeds)
            # Keep config internally consistent when explicit seeds are provided.
            self.n_runs = len(self.seeds)

        if not self.metrics:
            raise ValueError("metrics must not be empty")
        normalized_metrics: List[str] = []
        for metric in self.metrics:
            if isinstance(metric, MetricType):
                normalized_metrics.append(metric.value)
            elif isinstance(metric, str):
                normalized_metrics.append(metric)
            else:
                raise TypeError(f"metric must be str or MetricType, got {type(metric)}")
        self.metrics = normalized_metrics

        # Set default env if not provided
        if self.env is None:
            self.env = EnvSpec(name="synthetic", params={})

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        d["exp_type"] = self.exp_type.value
        d["agents"] = [a.to_dict() for a in self.agents]
        d["env"] = self.env.to_dict() if self.env else None
        d["interaction"] = self.interaction.to_dict() if self.interaction else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """Create from dictionary."""
        d = copy.deepcopy(d)
        d["exp_type"] = ExperimentType(d.get("exp_type", "comparison"))
        d["agents"] = [AgentSpec.from_dict(a) for a in d.get("agents", [])]
        d["env"] = EnvSpec.from_dict(d["env"]) if d.get("env") else None
        has_interaction = "interaction" in d and d["interaction"] is not None
        if has_interaction:
            interaction_data = d["interaction"] or {}
            kind = str(interaction_data.get("kind", "task_set")).lower()
            d["interaction"] = (
                EventInteractionSpec.from_dict(interaction_data)
                if kind in {"event", "event_batch"}
                else InteractionSpec.from_dict(interaction_data)
            )
        else:
            d["interaction"] = None
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load configuration from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)

    # -------------------------------------------------------------------------
    # Builder methods for convenient configuration
    # -------------------------------------------------------------------------

    @classmethod
    def single_agent(
        cls, agent: str, env: str = "synthetic", n_steps: int = 5000, n_runs: int = 5, **kwargs
    ) -> "ExperimentConfig":
        """Create a single-agent experiment configuration.

        Example
        -------
        >>> config = ExperimentConfig.single_agent("linucb", "clustering", n_steps=10000)
        """
        return cls(
            exp_type=ExperimentType.SINGLE,
            agents=[AgentSpec(agent, {})],
            env=EnvSpec(env, {}),
            n_steps=n_steps,
            n_runs=n_runs,
            **kwargs,
        )

    @classmethod
    def compare_agents(
        cls,
        agents: List[str],
        env: str = "synthetic",
        n_steps: int = 5000,
        n_runs: int = 5,
        agent_params: Optional[Dict[str, Dict]] = None,
        **kwargs,
    ) -> "ExperimentConfig":
        """Create a multi-agent comparison experiment.

        Example
        -------
        >>> config = ExperimentConfig.compare_agents(
        ...     ["linucb", "ucb1", "egreedy"],
        ...     "clustering",
        ...     agent_params={"linucb": {"alpha": 2.0}}
        ... )
        """
        agent_specs = []
        for name in agents:
            params = agent_params.get(name, {}) if agent_params else {}
            agent_specs.append(AgentSpec(name, params))

        return cls(
            exp_type=ExperimentType.COMPARISON,
            agents=agent_specs,
            env=EnvSpec(env, {}),
            n_steps=n_steps,
            n_runs=n_runs,
            **kwargs,
        )

    def add_agent(self, name: str, params: Optional[Dict[str, Any]] = None) -> "ExperimentConfig":
        """Add an agent to the configuration (builder pattern).

        Example
        -------
        >>> config = ExperimentConfig.compare_agents(["linucb"]).add_agent("ucb1")
        """
        self.agents.append(AgentSpec(name, params or {}))
        return self

    def set_env(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        n_arms: Optional[int] = None,
        dim: Optional[int] = None,
    ) -> "ExperimentConfig":
        """Set the environment (builder pattern)."""
        self.env = EnvSpec(name, params or {}, n_arms, dim)
        return self


# =============================================================================
# Result management
# =============================================================================


@dataclass
class RunResult:
    """Result of a single run."""

    seed: int
    agent: str
    metrics: Dict[str, Any]
    elapsed_time: float = 0.0
    success: bool = True
    error: Optional[str] = None
    component_seeds: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Container for experiment results."""

    config: ExperimentConfig
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    runs: List[RunResult] = field(default_factory=list)

    def add_run(self, run: RunResult) -> None:
        self.runs.append(run)

    def get_agent_results(self, agent: str) -> List[RunResult]:
        """Get all runs for a specific agent."""
        return [r for r in self.runs if r.agent == agent]

    def get_summary(self, agent: str) -> Dict[str, Any]:
        """Get summary statistics for an agent."""
        runs = self.get_agent_results(agent)
        if not runs:
            return {}

        successful = [r for r in runs if r.success]
        if not successful:
            return {"success": 0, "total": len(runs)}

        # Aggregate metrics
        summary = {
            "success": len(successful),
            "total": len(runs),
            "elapsed_time": np.mean([r.elapsed_time for r in successful]),
        }

        # Aggregate numeric metrics (supports nested dict metrics)
        metric_keys: Set[str] = set()
        for run in successful:
            metric_keys.update(run.metrics.keys())

        for metric_name in metric_keys:
            scalars = []
            nested_values: Dict[str, List[float]] = {}

            for run in successful:
                metric_value = run.metrics.get(metric_name)
                if isinstance(metric_value, (int, float)) and np.isfinite(metric_value):
                    scalars.append(float(metric_value))
                elif isinstance(metric_value, dict):
                    for sub_key, sub_value in metric_value.items():
                        if isinstance(sub_value, (int, float)) and np.isfinite(sub_value):
                            nested_values.setdefault(str(sub_key), []).append(float(sub_value))

            if scalars:
                summary[f"{metric_name}_mean"] = float(np.mean(scalars))
                summary[f"{metric_name}_std"] = float(np.std(scalars))

            for sub_key, values in nested_values.items():
                if values:
                    summary[f"{metric_name}_{sub_key}_mean"] = float(np.mean(values))
                    summary[f"{metric_name}_{sub_key}_std"] = float(np.std(values))

        return summary

    def collect_samples(self, metric_name: str, key: str) -> Dict[str, List[float]]:
        """Per-agent list of per-seed scalar values for ``metric_name.key``.

        Example: ``collect_samples("regret", "cumulative_regret")`` returns
        ``{agent: [seed0_value, seed1_value, ...]}`` over successful runs.
        """
        out: Dict[str, List[float]] = {}
        for run in self.runs:
            if not run.success:
                continue
            metric_value = run.metrics.get(metric_name)
            if not isinstance(metric_value, dict):
                continue
            val = metric_value.get(key)
            if isinstance(val, (int, float)) and np.isfinite(val):
                out.setdefault(run.agent, []).append(float(val))
        return out

    def statistical_comparison(
        self,
        metric_name: str = "regret",
        key: str = "cumulative_regret",
        lower_is_better: Optional[bool] = None,
        test: str = "wilcoxon",
        correction: str = "bonferroni",
    ) -> Dict[str, Any]:
        """All-pairs significance test across agents on one scalar metric.

        Uses paired Wilcoxon signed-rank (agents share the seed sequence) with
        Bonferroni correction and Cliff's delta effect size. Returns the dict
        from :func:`bandit_lib.evaluation.statistics.pairwise_significance`.
        """
        from ..evaluation.statistics import pairwise_significance

        if lower_is_better is None:
            lower_is_better = "regret" in metric_name.lower() or "regret" in key.lower()
        samples = self.collect_samples(metric_name, key)
        if len(samples) < 2:
            return {
                "available": False,
                "note": f"Need >=2 agents with samples for {metric_name}.{key}.",
            }
        sig = pairwise_significance(
            samples, lower_is_better=lower_is_better, test=test, correction=correction
        )
        sig["metric"] = f"{metric_name}.{key}"
        return sig

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "timestamp": self.timestamp,
            "runs": [
                {
                    "seed": r.seed,
                    "agent": r.agent,
                    "metrics": r.metrics,
                    "elapsed_time": r.elapsed_time,
                    "success": r.success,
                    "error": r.error,
                    "component_seeds": r.component_seeds,
                }
                for r in self.runs
            ],
        }

    def save(self, path: Union[str, Path]) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentResult":
        """Load results from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)

        config = ExperimentConfig.from_dict(d["config"])
        runs = [RunResult(**r) for r in d["runs"]]

        result = cls(config=config, timestamp=d["timestamp"])
        result.runs = runs
        return result


# =============================================================================
# Predefined experiment configurations
# =============================================================================

PRESETS: Dict[str, ExperimentConfig] = {}


def register_preset(name: str, config: ExperimentConfig) -> None:
    """Register a preset experiment configuration."""
    PRESETS[name] = config


def get_preset(name: str) -> ExperimentConfig:
    """Get a preset configuration by name."""
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    return PRESETS[name]


# Register some common presets
register_preset(
    "quick",
    ExperimentConfig(
        agents=[AgentSpec("linucb", {})],
        env=EnvSpec("synthetic", {}),
        n_steps=1000,
        n_runs=2,
        verbose=True,
    ),
)

register_preset(
    "clustering_compare",
    ExperimentConfig(
        agents=[
            AgentSpec("linucb", {}),
            AgentSpec("club", {}),
            AgentSpec("sclub", {}),
        ],
        env=EnvSpec("clustering", {}, n_arms=25, dim=20),
        n_steps=5000,
        n_runs=5,
    ),
)

register_preset(
    "ablation_alpha",
    ExperimentConfig(
        agents=[
            AgentSpec("linucb", {"alpha": 0.1}),
            AgentSpec("linucb", {"alpha": 0.5}),
            AgentSpec("linucb", {"alpha": 1.0}),
            AgentSpec("linucb", {"alpha": 2.0}),
        ],
        env=EnvSpec("synthetic", {}),
        n_steps=5000,
        n_runs=5,
    ),
)
