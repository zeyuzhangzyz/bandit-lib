"""JSON/YAML config-driven benchmark runner.

Replaces the growing list of CLI flags with a single config file that describes
a complete evaluation session: datasets, agents, parameters, perspectives, and
output settings.

Config format (JSON or YAML)::

    {
      "datasets": { "movielens": {"n_users": 1000, "reward_mode": "linear"} },
      "agents":   { "linucb": {"alpha": 1.0}, "club": {} },
      "eval":     { "n_steps": 5000, "n_runs": 5, "n_arms": 10, "dim": 8 },
      "output":   { "dir": "results" },
      "docker":   { "enabled": true }
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .metrics.replay_evaluator import ReplayEvaluationConfig
from .runtime import ALL_PERSPECTIVES

_DEFAULT_EVAL = {
    "n_steps": 5000,
    "n_runs": 5,
    "n_arms": 10,
    "dim": 0,
    "perspectives": ["reward", "regret", "efficiency", "ranking"],
}

_DEFAULT_DOCKER = {
    "enabled": True,
    "image": "bandit-eval:latest",
    "cpus": 2,
    "memory": "4g",
    "timeout": 3600,
    "omp_num_threads": 1,
    "build": False,
    "build_args": {},
    "dockerfile": None,
}


def _select_named_entries(raw_items: Any, selected_names: Optional[List[str]]) -> Any:
    if selected_names is None:
        return raw_items
    if isinstance(raw_items, dict):
        return {name: raw_items.get(name) for name in selected_names}
    return list(selected_names)


def _extract_agent_params(raw_params: Any) -> Dict[str, Any]:
    if raw_params is None:
        return {}
    if isinstance(raw_params, dict) and isinstance(raw_params.get("params"), dict):
        return dict(raw_params["params"])
    if isinstance(raw_params, dict):
        return dict(raw_params)
    raise TypeError(f"agent config must be a mapping, got {type(raw_params)!r}")


def _extract_dataset_params(raw_opts: Any) -> Dict[str, Any]:
    if not isinstance(raw_opts, dict):
        return {}
    params = raw_opts.get("params")
    return dict(params) if isinstance(params, dict) else {}


@dataclass
class DatasetConfig:
    """Per-dataset settings (overrides global eval settings)."""

    name: str
    data_dir: Optional[str] = None
    n_users: int = 0
    n_items: int = 0
    reward_mode: str = "lookup"
    params: Dict[str, Any] = field(default_factory=dict)


# Back-compat alias matching the public __all__
DatasetSpec = DatasetConfig


@dataclass
class AgentConfig:
    """Per-agent settings."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)


AgentSpec = AgentConfig


_VALID_EVAL_MODES = {"step", "round", "task_set", "replay"}
_VALID_UPDATE_AT = {"immediate", "round_end"}
_VALID_DECISION_BARRIERS = {"task_set", "event"}
_VALID_FEEDBACK_RELEASE = {"task_set_end", "event"}


@dataclass
class BenchmarkConfig:
    """Complete benchmark specification parsed from JSON/YAML.

    The ``docker_enabled`` flag toggles between the two execution modes:
    ``True`` launches isolated resource-capped containers (fair mode), ``False``
    runs in-process (local mode). Both modes use identical metrics code.

    ``mode`` selects between the two evaluation loops:
    ``"step"`` (default) runs the legacy one-user-per-step loop; ``"round"``
    treats each of ``n_steps`` rounds as a discrete time slot, samples the
    participating user subset from a :class:`ParticipationModel`, and updates
    the agent at ``update_at`` granularity (default ``round_end``: once per
    non-empty slot).
    """

    name: str = "benchmark"
    datasets: List[DatasetConfig] = field(default_factory=list)
    agents: List[AgentConfig] = field(default_factory=list)

    # eval
    n_steps: int = 5000
    n_runs: int = 5
    seeds: List[int] = field(default_factory=list)
    n_arms: int = 10
    dim: int = 0
    perspectives: List[str] = field(
        default_factory=lambda: ["reward", "regret", "efficiency", "ranking"]
    )

    # round-mode (per-slot stochastic arrivals)
    mode: str = "step"
    arrival_name: str = "uniform"
    arrival_params: Dict[str, Any] = field(default_factory=dict)
    participation_name: Optional[str] = None
    participation_params: Dict[str, Any] = field(default_factory=dict)
    update_at: str = "round_end"
    feedback_policy: Dict[str, Any] = field(default_factory=dict)

    # General active task-set mode. The schedule defines only S_t; environment
    # and agent registration remain independent.
    task_schedule_name: Optional[str] = None
    task_schedule_params: Dict[str, Any] = field(default_factory=dict)
    task_schedule_seed: Optional[int] = None
    task_set_n_rounds: Optional[int] = None
    decision_barrier: str = "task_set"
    feedback_release: str = "task_set_end"
    require_native_batch: bool = False
    # Logged-feedback replay / off-policy evaluation.  This is additive and
    # ignored unless mode="replay".
    replay: ReplayEvaluationConfig = field(default_factory=ReplayEvaluationConfig)
    environment_name: Optional[str] = None
    environment_params: Dict[str, Any] = field(default_factory=dict)

    # output
    output_dir: str = "results"
    output_filename: str = "benchmark_report.json"
    arena_filename: str = "arena_index.json"

    # docker
    docker_enabled: bool = True
    docker_image: str = "bandit-eval:latest"
    docker_timeout: int = 3600
    docker_cpus: float = 2.0
    docker_memory: str = "4g"
    omp_num_threads: int = 1
    docker_run_isolation: str = "agent_seed"
    docker_build: bool = False
    docker_build_args: Dict[str, str] = field(default_factory=dict)
    dockerfile: Optional[str] = None

    # user-extensible agent registration: modules to import before running
    # so ``register_agent`` calls execute and populate AGENT_REGISTRY.
    agent_modules: List[str] = field(default_factory=list)

    # user-extensible step-mode arrival registration.
    arrival_modules: List[str] = field(default_factory=list)

    # user-extensible dataset registration.
    dataset_modules: List[str] = field(default_factory=list)

    # Host directories mounted into Docker and prepended to PYTHONPATH so
    # custom modules are importable inside the container. If omitted while
    # custom modules are configured, DockerBenchmark mounts the current cwd.
    module_paths: List[str] = field(default_factory=list)

    # user-extensible participation registration: modules to import so
    # ``register_participation`` calls execute before round-mode runs.
    participation_modules: List[str] = field(default_factory=list)

    # General task schedule/environment plugin modules.
    task_schedule_modules: List[str] = field(default_factory=list)
    environment_modules: List[str] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str, group: Optional[str] = None) -> "BenchmarkConfig":
        p = Path(path)
        text = p.read_text(encoding="utf-8")

        if p.suffix in (".yaml", ".yml"):
            import yaml

            raw = yaml.safe_load(text)
        else:
            raw = json.loads(text)

        return cls.from_dict(raw, group=group)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], group: Optional[str] = None) -> "BenchmarkConfig":
        cfg = cls()
        groups = raw.get("benchmark_groups") or raw.get("experiment_groups") or {}
        group_cfg = {}
        if group is not None:
            if group not in groups:
                raise KeyError(f"Unknown group '{group}'. Available: {sorted(groups.keys())}")
            group_cfg = groups.get(group) or {}
        cfg.name = raw.get("name") or group or cfg.name

        ds_raw = _select_named_entries(
            raw.get("datasets", ["synthetic"]), group_cfg.get("datasets")
        )
        if isinstance(ds_raw, list):
            cfg.datasets = [DatasetConfig(name=d) for d in ds_raw]
        elif isinstance(ds_raw, dict):
            for name, opts in ds_raw.items():
                if opts is None:
                    opts = {}
                cfg.datasets.append(
                    DatasetConfig(
                        name=name,
                        data_dir=opts.get("data_dir"),
                        n_users=opts.get("n_users", 0),
                        n_items=opts.get("n_items", 0),
                        reward_mode=opts.get("reward_mode", "lookup"),
                        params=_extract_dataset_params(opts),
                    )
                )

        ag_raw = _select_named_entries(
            raw.get("agents", ["linucb", "ucb1", "egreedy"]),
            group_cfg.get("agents"),
        )
        if isinstance(ag_raw, list):
            cfg.agents = [AgentConfig(name=a) for a in ag_raw]
        elif isinstance(ag_raw, dict):
            for name, params in ag_raw.items():
                cfg.agents.append(AgentConfig(name=name, params=_extract_agent_params(params)))

        ev = raw.get("eval") or raw.get("evaluation") or {}
        perspective_defaults = cfg.perspectives
        if isinstance(raw.get("perspectives"), dict):
            perspective_defaults = list(raw["perspectives"].keys())
        elif isinstance(raw.get("perspectives"), list):
            perspective_defaults = list(raw["perspectives"])
        cfg.n_steps = group_cfg.get("n_steps", ev.get("n_steps", cfg.n_steps))
        cfg.n_runs = group_cfg.get("n_runs", ev.get("n_runs", cfg.n_runs))
        raw_seeds = group_cfg.get("seeds", ev.get("seeds"))
        if raw_seeds is not None:
            if not isinstance(raw_seeds, (list, tuple)):
                raise TypeError("evaluation.seeds must be a list of integers")
            cfg.seeds = [int(seed) for seed in raw_seeds]
            if not cfg.seeds:
                raise ValueError("evaluation.seeds must not be empty")
            cfg.n_runs = len(cfg.seeds)
        cfg.n_arms = group_cfg.get("n_arms", ev.get("n_arms", cfg.n_arms))
        cfg.dim = group_cfg.get("dim", ev.get("dim", cfg.dim))
        cfg.perspectives = group_cfg.get(
            "perspectives",
            ev.get("perspectives", perspective_defaults),
        )

        # Round-mode block: ``evaluation.mode`` + ``evaluation.participation``.
        # Either form is accepted::
        #   evaluation:
        #     mode: round
        #     participation: { name: bernoulli_uniform, params: { p: 0.1 } }
        #     update_at: round_end
        # or, equivalently for terse cases::
        #   evaluation:
        #     mode: round
        #     participation_name: bernoulli_uniform
        #     participation_params: { p: 0.1 }
        cfg.mode = str(group_cfg.get("mode", ev.get("mode", cfg.mode))).lower()
        has_interaction = "interaction" in group_cfg or "interaction" in ev
        if has_interaction:
            if cfg.mode not in {"step", "task_set"}:
                raise ValueError("evaluation.interaction cannot be combined with non-task-set mode")
            cfg.mode = "task_set"
            if cfg.task_schedule_name is None:
                cfg.task_schedule_name = "sequential"
        has_replay = "replay" in group_cfg or "replay" in ev
        if has_replay:
            if cfg.mode not in {"step", "replay"}:
                raise ValueError("evaluation.replay cannot be combined with another mode")
            cfg.mode = "replay"
        replay_block = group_cfg.get("replay", ev.get("replay", None))
        cfg.replay = ReplayEvaluationConfig.from_dict(replay_block)
        has_explicit_perspectives = any("perspectives" in block for block in (raw, ev, group_cfg))
        if cfg.mode == "replay" and not has_explicit_perspectives:
            cfg.perspectives = ["off_policy", "efficiency"]

        arrival_block = group_cfg.get("arrival", ev.get("arrival", None))
        if isinstance(arrival_block, str):
            cfg.arrival_name = arrival_block
        elif isinstance(arrival_block, dict):
            cfg.arrival_name = arrival_block.get("name", cfg.arrival_name)
            params = arrival_block.get("params")
            if isinstance(params, dict):
                cfg.arrival_params = dict(params)
        cfg.arrival_name = str(
            group_cfg.get("arrival_name", ev.get("arrival_name", cfg.arrival_name))
        )
        flat_arrival_params = group_cfg.get("arrival_params", ev.get("arrival_params", None))
        if isinstance(flat_arrival_params, dict):
            cfg.arrival_params = dict(flat_arrival_params)

        part_block = group_cfg.get("participation", ev.get("participation", None))
        if isinstance(part_block, str):
            cfg.participation_name = part_block
        elif isinstance(part_block, dict):
            cfg.participation_name = part_block.get("name", cfg.participation_name)
            params = part_block.get("params")
            if isinstance(params, dict):
                cfg.participation_params = dict(params)
        # Allow flat alternative keys too.
        cfg.participation_name = group_cfg.get(
            "participation_name", ev.get("participation_name", cfg.participation_name)
        )
        flat_params = group_cfg.get("participation_params", ev.get("participation_params", None))
        if isinstance(flat_params, dict):
            cfg.participation_params = dict(flat_params)
        cfg.update_at = str(group_cfg.get("update_at", ev.get("update_at", cfg.update_at)))
        feedback_block = group_cfg.get("feedback", ev.get("feedback", None))
        if feedback_block is not None:
            if not isinstance(feedback_block, dict):
                raise TypeError("evaluation.feedback must be a mapping")
            cfg.feedback_policy = dict(feedback_block)

        schedule_block = group_cfg.get("schedule", ev.get("schedule", None))
        if isinstance(schedule_block, str):
            cfg.task_schedule_name = schedule_block
        elif isinstance(schedule_block, dict):
            if schedule_block.get("name") is not None:
                cfg.task_schedule_name = schedule_block["name"]
            cfg.task_schedule_seed = schedule_block.get("seed", cfg.task_schedule_seed)
            params = schedule_block.get("params")
            if isinstance(params, dict):
                cfg.task_schedule_params = dict(params)
        cfg.task_schedule_name = group_cfg.get(
            "task_schedule_name",
            ev.get("task_schedule_name", cfg.task_schedule_name),
        )
        flat_schedule_params = group_cfg.get(
            "task_schedule_params", ev.get("task_schedule_params", None)
        )
        if isinstance(flat_schedule_params, dict):
            cfg.task_schedule_params = dict(flat_schedule_params)

        interaction_block = group_cfg.get("interaction", ev.get("interaction", {}))
        if not isinstance(interaction_block, dict):
            raise TypeError("evaluation.interaction must be a mapping")
        interaction_feedback = interaction_block.get("feedback")
        if interaction_feedback is not None:
            if not isinstance(interaction_feedback, dict):
                raise TypeError("evaluation.interaction.feedback must be a mapping")
            cfg.feedback_policy = dict(interaction_feedback)
        canonical_schedule = interaction_block.get("schedule")
        if isinstance(canonical_schedule, str):
            cfg.task_schedule_name = canonical_schedule
        elif isinstance(canonical_schedule, dict):
            if canonical_schedule.get("name") is not None:
                cfg.task_schedule_name = canonical_schedule["name"]
            cfg.task_schedule_seed = canonical_schedule.get("seed", cfg.task_schedule_seed)
            params = canonical_schedule.get("params")
            if isinstance(params, dict):
                cfg.task_schedule_params = dict(params)
        cfg.task_set_n_rounds = interaction_block.get("n_rounds", cfg.task_set_n_rounds)
        if cfg.task_set_n_rounds is not None:
            cfg.task_set_n_rounds = int(cfg.task_set_n_rounds)
            if cfg.task_set_n_rounds <= 0:
                raise ValueError("evaluation.interaction.n_rounds must be positive")
        cfg.decision_barrier = str(
            interaction_block.get(
                "decision_barrier",
                group_cfg.get(
                    "decision_barrier",
                    ev.get("decision_barrier", cfg.decision_barrier),
                ),
            )
        )
        cfg.feedback_release = str(
            interaction_block.get(
                "feedback_release",
                group_cfg.get(
                    "feedback_release",
                    ev.get("feedback_release", cfg.feedback_release),
                ),
            )
        )
        cfg.require_native_batch = bool(
            interaction_block.get(
                "require_native_batch",
                group_cfg.get(
                    "require_native_batch",
                    ev.get("require_native_batch", cfg.require_native_batch),
                ),
            )
        )

        environment_block = group_cfg.get("environment", ev.get("environment", None))
        if isinstance(environment_block, str):
            cfg.environment_name = environment_block
        elif isinstance(environment_block, dict):
            cfg.environment_name = environment_block.get("name", cfg.environment_name)
            params = environment_block.get("params")
            if isinstance(params, dict):
                cfg.environment_params = dict(params)

        out = raw.get("output", {})
        cfg.output_dir = out.get("dir", cfg.output_dir)
        cfg.output_filename = out.get("filename", cfg.output_filename)
        cfg.arena_filename = out.get("arena_filename", cfg.arena_filename)

        dk = raw.get("docker", {})
        cfg.docker_enabled = dk.get("enabled", cfg.docker_enabled)
        cfg.docker_image = dk.get("image", cfg.docker_image)
        cfg.docker_timeout = dk.get("timeout", ev.get("timeout", cfg.docker_timeout))
        cfg.docker_cpus = float(dk.get("cpus", cfg.docker_cpus))
        cfg.docker_memory = str(dk.get("memory", cfg.docker_memory))
        cfg.omp_num_threads = int(dk.get("omp_num_threads", ev.get("omp_num_threads", 1)))
        cfg.docker_run_isolation = str(dk.get("run_isolation", cfg.docker_run_isolation))
        cfg.docker_build = bool(dk.get("build", cfg.docker_build))
        build_args = dk.get("build_args", cfg.docker_build_args)
        if build_args is None:
            build_args = {}
        if not isinstance(build_args, dict):
            raise TypeError("docker.build_args must be a mapping of KEY: VALUE")
        cfg.docker_build_args = {str(k): str(v) for k, v in build_args.items()}
        dockerfile = dk.get("dockerfile", cfg.dockerfile)
        cfg.dockerfile = str(dockerfile) if dockerfile else None

        modules = raw.get("agent_modules") or group_cfg.get("agent_modules") or []
        if isinstance(modules, str):
            modules = [modules]
        cfg.agent_modules = [str(m) for m in modules]

        arrival_modules = raw.get("arrival_modules") or group_cfg.get("arrival_modules") or []
        if isinstance(arrival_modules, str):
            arrival_modules = [arrival_modules]
        cfg.arrival_modules = [str(m) for m in arrival_modules]

        dataset_modules = raw.get("dataset_modules") or group_cfg.get("dataset_modules") or []
        if isinstance(dataset_modules, str):
            dataset_modules = [dataset_modules]
        cfg.dataset_modules = [str(m) for m in dataset_modules]

        module_paths = (
            raw.get("module_paths") or group_cfg.get("module_paths") or dk.get("module_paths") or []
        )
        if isinstance(module_paths, str):
            module_paths = [module_paths]
        cfg.module_paths = [str(p) for p in module_paths]

        part_modules = (
            raw.get("participation_modules") or group_cfg.get("participation_modules") or []
        )
        if isinstance(part_modules, str):
            part_modules = [part_modules]
        cfg.participation_modules = [str(m) for m in part_modules]

        schedule_modules = (
            raw.get("task_schedule_modules")
            or raw.get("schedule_modules")
            or group_cfg.get("task_schedule_modules")
            or group_cfg.get("schedule_modules")
            or []
        )
        if isinstance(schedule_modules, str):
            schedule_modules = [schedule_modules]
        cfg.task_schedule_modules = [str(m) for m in schedule_modules]

        environment_modules = (
            raw.get("environment_modules") or group_cfg.get("environment_modules") or []
        )
        if isinstance(environment_modules, str):
            environment_modules = [environment_modules]
        cfg.environment_modules = [str(m) for m in environment_modules]

        return cfg

    def to_dict(self) -> Dict[str, Any]:
        eval_block: Dict[str, Any] = {
            "n_steps": self.n_steps,
            "n_runs": self.n_runs,
            "n_arms": self.n_arms,
            "dim": self.dim,
            "perspectives": self.perspectives,
            "mode": self.mode,
            "arrival": {
                "name": self.arrival_name,
                "params": dict(self.arrival_params or {}),
            },
        }
        if self.seeds:
            eval_block["seeds"] = list(self.seeds)
        if self.mode == "round":
            eval_block["participation"] = {
                "name": self.participation_name,
                "params": dict(self.participation_params or {}),
            }
            eval_block["update_at"] = self.update_at
            if self.feedback_policy:
                eval_block["feedback"] = dict(self.feedback_policy)
        elif self.mode == "task_set":
            schedule_block = {
                "name": self.task_schedule_name,
                "params": dict(self.task_schedule_params or {}),
            }
            if self.task_schedule_seed is not None:
                schedule_block["seed"] = self.task_schedule_seed
            interaction_block = {
                "schedule": schedule_block,
                "decision_barrier": self.decision_barrier,
                "feedback_release": self.feedback_release,
                "require_native_batch": self.require_native_batch,
            }
            if self.feedback_policy:
                interaction_block["feedback"] = dict(self.feedback_policy)
            if self.task_set_n_rounds is not None:
                interaction_block["n_rounds"] = self.task_set_n_rounds
            eval_block["interaction"] = interaction_block
        elif self.mode == "replay":
            eval_block["replay"] = self.replay.to_dict()

        if self.environment_name or self.environment_params:
            eval_block["environment"] = {
                "name": self.environment_name or "auto",
                "params": dict(self.environment_params or {}),
            }

        return {
            "name": self.name,
            "datasets": {
                d.name: {
                    k: v
                    for k, v in {
                        "data_dir": d.data_dir,
                        "n_users": d.n_users,
                        "n_items": d.n_items,
                        "reward_mode": d.reward_mode,
                        "params": d.params or None,
                    }.items()
                    if v
                }
                for d in self.datasets
            },
            "agents": {a.name: a.params if a.params else {} for a in self.agents},
            "eval": eval_block,
            "output": {
                "dir": self.output_dir,
                "filename": self.output_filename,
                "arena_filename": self.arena_filename,
            },
            "docker": {
                "enabled": self.docker_enabled,
                "image": self.docker_image,
                "timeout": self.docker_timeout,
                "cpus": self.docker_cpus,
                "memory": self.docker_memory,
                "omp_num_threads": self.omp_num_threads,
                "run_isolation": self.docker_run_isolation,
                "build": self.docker_build,
                "build_args": dict(self.docker_build_args),
                "dockerfile": self.dockerfile,
            },
            "agent_modules": list(self.agent_modules),
            "arrival_modules": list(self.arrival_modules),
            "dataset_modules": list(self.dataset_modules),
            "module_paths": list(self.module_paths),
            "participation_modules": list(self.participation_modules),
            "task_schedule_modules": list(self.task_schedule_modules),
            "environment_modules": list(self.environment_modules),
        }

    def summary(self) -> str:
        ds_names = [d.name for d in self.datasets]
        ag_names = [a.name for a in self.agents]
        base = (
            f"{self.name}: {','.join(ds_names)} × [{','.join(ag_names)}] "
            f"T={self.n_steps} runs={self.n_runs} arms={self.n_arms}"
        )
        if self.seeds:
            base += f" seeds={','.join(str(seed) for seed in self.seeds)}"
        if self.mode == "round":
            base += (
                f"  mode=round  participation={self.participation_name or '?'}"
                f"  update_at={self.update_at}"
            )
            if self.feedback_policy:
                delivery = self.feedback_policy.get("delivery", "round_end")
                if isinstance(delivery, dict):
                    delivery = delivery.get("kind", "round_end")
                base += f"  feedback={delivery}"
        elif self.mode == "task_set":
            delivery = self.feedback_release
            if self.feedback_policy:
                delivery = self.feedback_policy.get("delivery", delivery)
                if isinstance(delivery, dict):
                    delivery = delivery.get("kind", self.feedback_release)
            base += (
                f"  mode=task_set  schedule={self.task_schedule_name or '?'}"
                f"  rounds={self.task_set_n_rounds or self.n_steps}"
                f"  decision={self.decision_barrier}"
                f"  feedback={delivery}"
            )
        elif self.mode == "replay":
            base += (
                f"  mode=replay  primary={self.replay.primary_estimator}"
                f"  estimators={','.join(self.replay.estimators)}"
                f"  nonstationary={self.replay.nonstationary.enabled}"
            )
        else:
            base += f"  mode=step  arrival={self.arrival_name}"
        return base


# ── Preflight validation ─────────────────────────────────────────────

VALID_PERSPECTIVES = set(ALL_PERSPECTIVES)
VALID_DATASETS = {
    "movielens",
    "yelp",
    "lastfm",
    "amazon_reviews_2023",
    "amazon_2023",
    "kuairec",
    "synthetic",
}
VALID_REWARD_MODES = {"lookup", "linear"}


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""

    def __str__(self):
        icon = "PASS" if self.passed else "FAIL"
        msg = f"  [{icon}] {self.name}"
        if self.detail:
            msg += f" — {self.detail}"
        return msg


def validate_config(config: BenchmarkConfig, smoke_test: bool = True) -> List[CheckResult]:
    """Preflight checks: structure, parameter ranges, agent/env names, data, docker, smoke."""
    results: List[CheckResult] = []

    if not config.datasets:
        results.append(CheckResult("datasets", False, "empty — need at least one dataset"))
    else:
        results.append(CheckResult("datasets", True, f"{len(config.datasets)} dataset(s)"))

    if not config.agents:
        results.append(CheckResult("agents", False, "empty — need at least one agent"))
    else:
        results.append(CheckResult("agents", True, f"{len(config.agents)} agent(s)"))

    for name, val, lo in [
        ("n_steps", config.n_steps, 1),
        ("n_runs", config.n_runs, 1),
        ("n_arms", config.n_arms, 1),
    ]:
        if val < lo:
            results.append(CheckResult(name, False, f"{val} < {lo}"))
        else:
            results.append(CheckResult(name, True, str(val)))

    if config.seeds:
        if len(config.seeds) != len(set(config.seeds)):
            results.append(CheckResult("seeds", False, "seed values must be unique"))
        elif len(config.seeds) != config.n_runs:
            results.append(
                CheckResult(
                    "seeds",
                    False,
                    f"{len(config.seeds)} values but n_runs={config.n_runs}",
                )
            )
        else:
            results.append(CheckResult("seeds", True, str(config.seeds)))

    if config.docker_run_isolation not in {"agent_seed", "dataset"}:
        results.append(
            CheckResult(
                "docker_run_isolation",
                False,
                "must be 'agent_seed' or 'dataset'",
            )
        )
    else:
        results.append(CheckResult("docker_run_isolation", True, config.docker_run_isolation))

    distinct_arena_output = bool(config.arena_filename) and (
        Path(config.arena_filename) != Path(config.output_filename)
    )
    results.append(
        CheckResult(
            "arena_output",
            distinct_arena_output,
            (
                config.arena_filename
                if distinct_arena_output
                else "arena_filename must be non-empty and differ from output filename"
            ),
        )
    )

    if config.dim < 0:
        results.append(CheckResult("dim", False, f"{config.dim} < 0"))
    else:
        results.append(CheckResult("dim", True, str(config.dim) if config.dim else "auto"))

    if config.module_paths:
        import sys

        for module_path in config.module_paths:
            p = Path(module_path)
            candidates = [p]
            if (p / "src").is_dir():
                candidates.append(p / "src")
            for candidate in candidates:
                text = str(candidate.resolve())
                if text not in sys.path:
                    sys.path.insert(0, text)

    if config.dataset_modules:
        import importlib

        for mod in config.dataset_modules:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                results.append(
                    CheckResult(f"dataset_module:{mod}", False, f"{type(exc).__name__}: {exc}")
                )

    from .registry import list_datasets

    registered_datasets = set(list_datasets())
    valid_datasets = VALID_DATASETS | registered_datasets
    for ds in config.datasets:
        if ds.name not in valid_datasets:
            results.append(
                CheckResult(
                    f"dataset:{ds.name}", False, f"unknown (valid: {sorted(valid_datasets)})"
                )
            )
        else:
            results.append(CheckResult(f"dataset:{ds.name}", True))

        if ds.reward_mode not in VALID_REWARD_MODES:
            results.append(
                CheckResult(
                    f"reward_mode:{ds.name}",
                    False,
                    f"'{ds.reward_mode}' (valid: {VALID_REWARD_MODES})",
                )
            )

    if config.agent_modules:
        import importlib

        for mod in config.agent_modules:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                results.append(
                    CheckResult(f"agent_module:{mod}", False, f"{type(exc).__name__}: {exc}")
                )

    if config.arrival_modules:
        import importlib

        for mod in config.arrival_modules:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                results.append(
                    CheckResult(f"arrival_module:{mod}", False, f"{type(exc).__name__}: {exc}")
                )

    if config.participation_modules:
        import importlib

        for mod in config.participation_modules:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                results.append(
                    CheckResult(
                        f"participation_module:{mod}",
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                )

    for module_kind, modules in (
        ("task_schedule", config.task_schedule_modules),
        ("environment", config.environment_modules),
    ):
        if not modules:
            continue
        import importlib

        for mod in modules:
            try:
                importlib.import_module(mod)
            except Exception as exc:
                results.append(
                    CheckResult(
                        f"{module_kind}_module:{mod}",
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                )

    for module_path in config.module_paths:
        p = Path(module_path)
        if p.is_dir():
            results.append(CheckResult(f"module_path:{module_path}", True))
        else:
            results.append(CheckResult(f"module_path:{module_path}", False, "not a directory"))

    if config.mode not in _VALID_EVAL_MODES:
        results.append(
            CheckResult(
                "mode",
                False,
                f"'{config.mode}' (valid: {sorted(_VALID_EVAL_MODES)})",
            )
        )
    else:
        results.append(CheckResult("mode", True, config.mode))

    if config.mode not in {"round", "task_set"} and config.feedback_policy:
        results.append(
            CheckResult(
                "feedback_policy",
                False,
                "evaluation.feedback is supported only in round/task_set modes",
            )
        )

    try:
        replay_config = ReplayEvaluationConfig.from_dict(config.replay)
        results.append(
            CheckResult(
                "replay_config",
                True,
                f"primary={replay_config.primary_estimator}",
            )
        )
    except (TypeError, ValueError) as exc:
        replay_config = ReplayEvaluationConfig()
        results.append(CheckResult("replay_config", False, str(exc)))

    from .envs.arrival import ARRIVAL_TABLE

    if config.arrival_name not in ARRIVAL_TABLE:
        results.append(
            CheckResult(
                f"arrival:{config.arrival_name}",
                False,
                f"not registered (registered: {sorted(ARRIVAL_TABLE.keys())})",
            )
        )
    else:
        results.append(CheckResult(f"arrival:{config.arrival_name}", True))

    if config.mode == "round":
        from .envs.participation import PARTICIPATION_REGISTRY

        if not config.participation_name:
            results.append(
                CheckResult(
                    "participation",
                    False,
                    "mode=round requires evaluation.participation.name",
                )
            )
        elif config.participation_name not in PARTICIPATION_REGISTRY:
            results.append(
                CheckResult(
                    f"participation:{config.participation_name}",
                    False,
                    f"not registered (registered: {sorted(PARTICIPATION_REGISTRY.keys())})",
                )
            )
        else:
            results.append(CheckResult(f"participation:{config.participation_name}", True))

        if config.update_at not in _VALID_UPDATE_AT:
            results.append(
                CheckResult(
                    "update_at",
                    False,
                    f"'{config.update_at}' (valid: {sorted(_VALID_UPDATE_AT)})",
                )
            )
        else:
            results.append(CheckResult("update_at", True, config.update_at))
        try:
            from .metrics.round_evaluator import FeedbackPolicy

            policy = FeedbackPolicy.from_config(
                config.feedback_policy or None,
                legacy_update_at=config.update_at,
                allow_legacy_immediate=config.__class__.__module__.endswith(".contracts.v1_1"),
            )
            results.append(
                CheckResult(
                    "feedback_policy",
                    True,
                    f"delivery={policy.delivery}, observation={policy.observation}",
                )
            )
        except (TypeError, ValueError) as exc:
            results.append(CheckResult("feedback_policy", False, str(exc)))
    elif config.mode == "task_set":
        from .envs.participation import TASK_SCHEDULE_REGISTRY

        if not config.task_schedule_name:
            results.append(
                CheckResult(
                    "task_schedule",
                    False,
                    "mode=task_set requires evaluation.schedule.name",
                )
            )
        elif config.task_schedule_name not in TASK_SCHEDULE_REGISTRY:
            results.append(
                CheckResult(
                    f"task_schedule:{config.task_schedule_name}",
                    False,
                    f"not registered (registered: {sorted(TASK_SCHEDULE_REGISTRY)})",
                )
            )
        else:
            results.append(CheckResult(f"task_schedule:{config.task_schedule_name}", True))

        if config.decision_barrier not in _VALID_DECISION_BARRIERS:
            results.append(
                CheckResult(
                    "decision_barrier",
                    False,
                    f"'{config.decision_barrier}' (valid: {sorted(_VALID_DECISION_BARRIERS)})",
                )
            )
        else:
            results.append(CheckResult("decision_barrier", True, config.decision_barrier))
        if config.task_set_n_rounds is not None and config.task_set_n_rounds <= 0:
            results.append(
                CheckResult("task_set_n_rounds", False, "interaction.n_rounds must be positive")
            )
        if config.feedback_release not in _VALID_FEEDBACK_RELEASE:
            results.append(
                CheckResult(
                    "feedback_release",
                    False,
                    f"'{config.feedback_release}' (valid: {sorted(_VALID_FEEDBACK_RELEASE)})",
                )
            )
        else:
            results.append(CheckResult("feedback_release", True, config.feedback_release))
        try:
            from .core.feedback import FeedbackPolicy

            policy = FeedbackPolicy.from_config(
                config.feedback_policy or None,
                legacy_feedback_release=config.feedback_release,
                allow_event=True,
            )
            results.append(
                CheckResult(
                    "feedback_policy",
                    True,
                    f"delivery={policy.delivery}, observation={policy.observation}",
                )
            )
        except (TypeError, ValueError) as exc:
            results.append(CheckResult("feedback_policy", False, str(exc)))

    from .registry import list_environments

    if config.environment_name and config.environment_name != "auto":
        if config.environment_name in list_environments():
            results.append(CheckResult(f"environment:{config.environment_name}", True))
        else:
            results.append(
                CheckResult(
                    f"environment:{config.environment_name}",
                    False,
                    f"not registered (registered: {list_environments()})",
                )
            )

    from .registry import AGENT_REGISTRY

    if not AGENT_REGISTRY:
        results.append(
            CheckResult(
                "agent_registry",
                False,
                "empty — register agents via register_agent() or install bandit-lib",
            )
        )
    else:
        for ag in config.agents:
            if ag.name in AGENT_REGISTRY:
                results.append(CheckResult(f"agent:{ag.name}", True))
            else:
                results.append(
                    CheckResult(
                        f"agent:{ag.name}",
                        False,
                        f"not registered (registered: {sorted(AGENT_REGISTRY.keys())})",
                    )
                )

    for p in config.perspectives:
        if p in VALID_PERSPECTIVES:
            results.append(CheckResult(f"perspective:{p}", True))
        else:
            results.append(
                CheckResult(f"perspective:{p}", False, f"unknown (valid: {VALID_PERSPECTIVES})")
            )
    if config.mode == "replay":
        incompatible = set(config.perspectives) - {"off_policy", "efficiency"}
        if incompatible:
            results.append(
                CheckResult(
                    "replay_perspectives",
                    False,
                    f"counterfactual metrics unavailable: {sorted(incompatible)}",
                )
            )
    elif "off_policy" in config.perspectives:
        results.append(
            CheckResult(
                "off_policy_perspective",
                False,
                "requires mode=replay",
            )
        )

    for ds in config.datasets:
        if ds.name in registered_datasets:
            results.append(CheckResult(f"data:{ds.name}", True, "registered dataset loader"))
            continue

        if ds.name == "synthetic":
            results.append(CheckResult(f"data:{ds.name}", True, "generated on the fly"))
            continue

        if ds.data_dir:
            p = Path(ds.data_dir)
            if (p / "meta.json").exists():
                results.append(CheckResult(f"data:{ds.name}", True, f"preprocessed: {ds.data_dir}"))
            elif p.is_dir():
                results.append(CheckResult(f"data:{ds.name}", True, f"directory: {ds.data_dir}"))
            else:
                results.append(CheckResult(f"data:{ds.name}", False, f"not found: {ds.data_dir}"))
        else:
            from .runtime import _default_preprocessed_bases, _find_preprocessed

            found = _find_preprocessed(ds.name, _default_preprocessed_bases())
            if found:
                results.append(CheckResult(f"data:{ds.name}", True, f"auto-discovered: {found}"))
            else:
                results.append(
                    CheckResult(
                        f"data:{ds.name}",
                        False,
                        "not found (run scripts/prepare_raw_datasets.py or set data_dir)",
                    )
                )

    if config.docker_enabled:
        from .util import docker_available

        if docker_available():
            results.append(CheckResult("docker", True, "daemon reachable"))
        else:
            results.append(CheckResult("docker", False, "not available (will fallback to local)"))

    if smoke_test:
        from .local_runner import run_evaluation

        smoke_mode = config.mode if config.mode in _VALID_EVAL_MODES else "step"
        smoke_kwargs: Dict[str, Any] = {"mode": smoke_mode}
        smoke_kwargs["arrival_name"] = config.arrival_name
        smoke_kwargs["arrival_params"] = dict(config.arrival_params or {})
        if smoke_mode == "round":
            smoke_kwargs["participation_name"] = config.participation_name
            smoke_kwargs["participation_params"] = dict(config.participation_params or {})
            smoke_kwargs["update_at"] = config.update_at
            smoke_kwargs["feedback_policy"] = dict(config.feedback_policy or {}) or None
        elif smoke_mode == "task_set":
            smoke_kwargs["task_schedule_name"] = config.task_schedule_name
            smoke_kwargs["task_schedule_params"] = dict(config.task_schedule_params or {})
            smoke_kwargs["task_schedule_seed"] = config.task_schedule_seed
            smoke_kwargs["task_set_n_rounds"] = config.task_set_n_rounds
            smoke_kwargs["decision_barrier"] = config.decision_barrier
            smoke_kwargs["feedback_release"] = config.feedback_release
            smoke_kwargs["feedback_policy"] = dict(config.feedback_policy or {}) or None
            smoke_kwargs["require_native_batch"] = config.require_native_batch
        elif smoke_mode == "replay":
            smoke_kwargs["replay_config"] = replay_config.to_dict()
        smoke_kwargs["environment_name"] = config.environment_name
        smoke_kwargs["environment_params"] = dict(config.environment_params or {})

        for ds in config.datasets:
            agent_name = config.agents[0].name
            try:
                r = run_evaluation(
                    dataset=ds.name,
                    agents=[agent_name],
                    n_steps=2,
                    n_runs=1,
                    n_arms=min(config.n_arms, 5),
                    n_users=min(ds.n_users, 100) if ds.n_users > 0 else 0,
                    n_items=min(ds.n_items, 100) if ds.n_items > 0 else 0,
                    dim=config.dim or None,
                    data_dir=ds.data_dir,
                    dataset_params=ds.params,
                    agent_params={agent_name: dict(config.agents[0].params)},
                    perspectives=(
                        ["off_policy", "efficiency"] if smoke_mode == "replay" else ["reward"]
                    ),
                    reward_mode=ds.reward_mode,
                    **smoke_kwargs,
                )
                if smoke_mode == "replay":
                    replay_value = r["results"][agent_name]["off_policy"]["primary_value"]
                    value = None if replay_value is None else replay_value["mean"]
                    detail = f"{agent_name} x 2 replay events -> value={value}"
                else:
                    rew = r["results"][agent_name]["cumulative_reward"]["mean"]
                    detail = f"{agent_name} x 2 {smoke_mode}s -> reward={rew:.3f}"
                results.append(
                    CheckResult(
                        f"smoke:{ds.name}",
                        True,
                        detail,
                    )
                )
            except Exception as e:
                results.append(CheckResult(f"smoke:{ds.name}", False, f"{type(e).__name__}: {e}"))

    return results


def print_preflight(results: List[CheckResult]) -> bool:
    n_pass = sum(1 for r in results if r.passed)
    n_fail = sum(1 for r in results if not r.passed)

    print(f"\n  Preflight: {n_pass} passed, {n_fail} failed")
    print(f"  {'─' * 50}")
    for r in results:
        print(str(r))

    if n_fail > 0:
        print(f"\n  {n_fail} check(s) FAILED — fix before running benchmark.\n")
        return False
    else:
        print(f"\n  All {n_pass} checks passed.\n")
        return True
