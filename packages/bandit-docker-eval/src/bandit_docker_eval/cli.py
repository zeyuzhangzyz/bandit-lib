"""Command-line interface for ``bandit-docker-eval``.

Usage::

    bandit-eval benchmark --config configs/docker_benchmark.yaml
    bandit-eval benchmark --config configs/docker_benchmark.yaml --local
    bandit-eval benchmark-v1 --config configs/docker_benchmark_v1.yaml
    bandit-eval benchmark-v1.1 --config configs/docker_benchmark_v1_1.yaml

Python API::

    from bandit_docker_eval import BenchmarkConfig, run_benchmark
    cfg = BenchmarkConfig.from_file("benchmark.yaml")
    run_benchmark(cfg, mode="docker")
    run_benchmark(cfg, mode="local")
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from .arena import ARENA_SCHEMA_VERSION, write_arena_index
from .config import (
    AgentConfig,
    BenchmarkConfig,
    DatasetConfig,
    print_preflight,
    validate_config,
)
from .docker_runner import DockerBenchmark
from .metrics.replay_evaluator import ReplayEvaluationConfig
from .runtime import ALL_PERSPECTIVES, numpy_json_default
from .util import docker_available

Mode = Literal["docker", "local", "auto"]

_DEFAULT_DATASETS = ["synthetic"]
_DEFAULT_AGENTS = ["linucb", "ucb1", "egreedy"]
_DEFAULT_PERSPECTIVES = ["reward", "regret", "efficiency", "ranking"]


# ── Core entrypoints ────────────────────────────────────────────────


def run_benchmark(
    config: BenchmarkConfig,
    *,
    mode: Mode = "auto",
) -> Dict[str, Any]:
    """Execute a benchmark from a ``BenchmarkConfig``.

    Parameters
    ----------
    config : BenchmarkConfig
        The parsed config.
    mode : {"docker", "local", "auto"}
        ``"docker"`` launches isolated resource-capped containers (fair).
        ``"local"`` runs in-process (fast, no container overhead).
        ``"auto"`` honors ``config.docker_enabled`` and falls back to local
        when the Docker daemon is unreachable.
    """
    _apply_mode(config, mode)

    checks = validate_config(config, smoke_test=True)
    ok = print_preflight(checks)
    if not ok:
        critical = [c for c in checks if not c.passed and "docker" not in c.name]
        if critical:
            raise RuntimeError(f"Preflight failed: {[c.name for c in critical]}")
        print("  (non-critical failures only, proceeding...)\n")

    print(f"\n{'=' * 60}")
    print(f"  {config.name}")
    print(f"  {config.summary()}")
    print(f"{'=' * 60}\n")

    agent_names = [a.name for a in config.agents]
    agent_param_map = {agent.name: dict(agent.params) for agent in config.agents}
    all_reports: Dict[str, Any] = {}

    for ds in config.datasets:
        print(f"\n--- Dataset: {ds.name} ---")

        bench = DockerBenchmark(
            datasets=[ds.name],
            agents=agent_names,
            n_steps=config.n_steps,
            n_runs=config.n_runs,
            seeds=config.seeds or None,
            n_arms=config.n_arms,
            n_users=ds.n_users,
            n_items=ds.n_items,
            dim=config.dim or None,
            dataset_params=ds.params,
            agent_params=agent_param_map,
            perspectives=config.perspectives,
            reward_mode=ds.reward_mode,
            arrival_name=config.arrival_name,
            arrival_params=config.arrival_params,
            data_dir=ds.data_dir,
            results_dir=config.output_dir,
            timeout=config.docker_timeout,
            image=config.docker_image,
            cpus=config.docker_cpus,
            memory=config.docker_memory,
            omp_num_threads=config.omp_num_threads,
            run_isolation=config.docker_run_isolation,
            build=config.docker_build,
            build_args=config.docker_build_args,
            dockerfile=config.dockerfile,
            agent_modules=config.agent_modules,
            arrival_modules=config.arrival_modules,
            dataset_modules=config.dataset_modules,
            module_paths=config.module_paths,
            mode=config.mode,
            participation_name=config.participation_name,
            participation_params=config.participation_params,
            update_at=config.update_at,
            feedback_policy=config.feedback_policy,
            participation_modules=config.participation_modules,
            task_schedule_name=config.task_schedule_name,
            task_schedule_params=config.task_schedule_params,
            task_schedule_seed=config.task_schedule_seed,
            task_set_n_rounds=config.task_set_n_rounds,
            decision_barrier=config.decision_barrier,
            feedback_release=config.feedback_release,
            require_native_batch=config.require_native_batch,
            replay_config=config.replay.to_dict(),
            task_schedule_modules=config.task_schedule_modules,
            environment_name=config.environment_name,
            environment_params=config.environment_params,
            environment_modules=config.environment_modules,
        )

        if config.docker_enabled:
            if docker_available():
                report = bench.run()
            else:
                print("  [warn] Docker unavailable, falling back to local", file=sys.stderr)
                report = bench.run_local()
        else:
            report = bench.run_local()

        ds_result = report.get("per_dataset", {}).get(ds.name)
        if ds_result:
            all_reports[ds.name] = ds_result

        bench.print_summary(report)

    output_path = Path(config.output_dir) / config.output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    final = {
        "config": config.to_dict(),
        "per_dataset": all_reports,
        "arena_index": {
            "schema_version": ARENA_SCHEMA_VERSION,
            "path": config.arena_filename,
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, default=numpy_json_default, indent=2)

    arena_path = Path(config.output_dir) / config.arena_filename
    arena = write_arena_index([str(output_path)], str(arena_path), merge_existing=True)
    print(f"\n[benchmark] Report -> {output_path}")
    print(f"[benchmark] Arena  -> {arena_path} ({arena['summary']['n_arenas']} protocol(s))")
    return final


def _apply_mode(config: BenchmarkConfig, mode: Mode) -> None:
    """Translate the user-facing ``mode`` into ``config.docker_enabled``."""
    if mode == "docker":
        config.docker_enabled = True
    elif mode == "local":
        config.docker_enabled = False
    elif mode == "auto":
        return
    else:
        raise ValueError(f"Unknown mode: {mode!r}")


# ── Config-from-CLI helpers ─────────────────────────────────────────


def _parse_key_value_items(items: Optional[list[str]], flag_name: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"{flag_name} entries must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"{flag_name} entries must have a non-empty key")
        parsed[key] = value
    return parsed


def _config_from_cli_args(args) -> BenchmarkConfig:
    """Build a BenchmarkConfig from argparse args (config file or flags)."""
    cli_part_params: Optional[Dict[str, Any]] = None
    if getattr(args, "participation_params_json", None):
        cli_part_params = json.loads(args.participation_params_json)
    cli_feedback_policy = None
    if getattr(args, "feedback_json", None):
        cli_feedback_policy = json.loads(args.feedback_json)
    cli_schedule_params = None
    if getattr(args, "task_schedule_params_json", None):
        cli_schedule_params = json.loads(args.task_schedule_params_json)
    cli_environment_params = None
    if getattr(args, "environment_params_json", None):
        cli_environment_params = json.loads(args.environment_params_json)
    cli_replay_config = None
    if getattr(args, "replay_config_json", None):
        cli_replay_config = json.loads(args.replay_config_json)
    cli_build_args = _parse_key_value_items(
        getattr(args, "docker_build_arg", None),
        "--docker-build-arg",
    )

    if args.config:
        config = BenchmarkConfig.from_file(args.config, group=args.group)
        full_config: Optional[BenchmarkConfig] = None

        def full() -> BenchmarkConfig:
            nonlocal full_config
            if full_config is None:
                full_config = BenchmarkConfig.from_file(args.config, group=None)
            return full_config

        if getattr(args, "datasets", None):
            available = {d.name: d for d in full().datasets}
            config.datasets = [
                deepcopy(available.get(name, DatasetConfig(name=name))) for name in args.datasets
            ]
        if getattr(args, "agents", None):
            available_agents = {a.name: a for a in full().agents}
            config.agents = [
                deepcopy(available_agents.get(name, AgentConfig(name=name))) for name in args.agents
            ]
        if getattr(args, "steps", None) is not None:
            config.n_steps = int(args.steps)
        if getattr(args, "runs", None) is not None:
            config.n_runs = int(args.runs)
            config.seeds = []
        if getattr(args, "n_arms", None) is not None:
            config.n_arms = int(args.n_arms)
        if getattr(args, "dim", None) is not None:
            config.dim = int(args.dim)
        if getattr(args, "perspectives", None):
            config.perspectives = list(args.perspectives)
        if getattr(args, "output", None):
            config.output_dir = args.output
        # CLI flags, when explicitly set, override the YAML for round-mode.
        if getattr(args, "mode", None):
            config.mode = args.mode
            if args.mode == "replay" and not getattr(args, "perspectives", None):
                config.perspectives = ["off_policy", "efficiency"]
        if getattr(args, "participation_name", None):
            config.participation_name = args.participation_name
        if cli_part_params is not None:
            config.participation_params = cli_part_params
        if getattr(args, "update_at", None):
            config.update_at = args.update_at
        if cli_feedback_policy is not None:
            config.feedback_policy = cli_feedback_policy
        if getattr(args, "participation_module", None):
            config.participation_modules = list(args.participation_module)
        if getattr(args, "task_schedule_name", None):
            config.task_schedule_name = args.task_schedule_name
        if cli_schedule_params is not None:
            config.task_schedule_params = cli_schedule_params
        if getattr(args, "task_schedule_seed", None) is not None:
            config.task_schedule_seed = args.task_schedule_seed
        if getattr(args, "task_set_n_rounds", None) is not None:
            config.task_set_n_rounds = args.task_set_n_rounds
        if getattr(args, "decision_barrier", None):
            config.decision_barrier = args.decision_barrier
        if getattr(args, "feedback_release", None):
            config.feedback_release = args.feedback_release
        if getattr(args, "require_native_batch", False):
            config.require_native_batch = True
        if cli_replay_config is not None:
            config.replay = ReplayEvaluationConfig.from_dict(cli_replay_config)
        if getattr(args, "task_schedule_module", None):
            config.task_schedule_modules = list(args.task_schedule_module)
        if getattr(args, "environment_name", None):
            config.environment_name = args.environment_name
        if cli_environment_params is not None:
            config.environment_params = cli_environment_params
        if getattr(args, "environment_module", None):
            config.environment_modules = list(args.environment_module)
        if getattr(args, "agent_module", None):
            config.agent_modules = list(args.agent_module)
        if getattr(args, "arrival_module", None):
            config.arrival_modules = list(args.arrival_module)
        if getattr(args, "dataset_module", None):
            config.dataset_modules = list(args.dataset_module)
        if getattr(args, "module_path", None):
            config.module_paths = list(args.module_path)
        if getattr(args, "arrival_name", None):
            config.arrival_name = args.arrival_name
        if getattr(args, "arrival_params_json", None):
            config.arrival_params = json.loads(args.arrival_params_json)
        if cli_build_args:
            config.docker_build_args.update(cli_build_args)
        if getattr(args, "dockerfile", None):
            config.dockerfile = args.dockerfile
    else:
        datasets = getattr(args, "datasets", None) or list(_DEFAULT_DATASETS)
        agents = getattr(args, "agents", None) or list(_DEFAULT_AGENTS)
        perspectives = getattr(args, "perspectives", None) or list(_DEFAULT_PERSPECTIVES)
        eval_block: Dict[str, Any] = {
            "n_steps": args.steps if args.steps is not None else 5000,
            "n_runs": args.runs if args.runs is not None else 5,
            "n_arms": args.n_arms if args.n_arms is not None else 10,
            "dim": args.dim if args.dim is not None else 0,
            "perspectives": perspectives,
        }
        mode = getattr(args, "mode", "step") or "step"
        eval_block["mode"] = mode
        if mode == "replay" and not getattr(args, "perspectives", None):
            eval_block["perspectives"] = ["off_policy", "efficiency"]
        eval_block["arrival"] = {
            "name": getattr(args, "arrival_name", None) or "uniform",
            "params": json.loads(args.arrival_params_json)
            if getattr(args, "arrival_params_json", None)
            else {},
        }
        if mode == "round":
            eval_block["participation"] = {
                "name": getattr(args, "participation_name", None),
                "params": cli_part_params or {},
            }
            eval_block["update_at"] = getattr(args, "update_at", None) or "round_end"
            if cli_feedback_policy is not None:
                eval_block["feedback"] = cli_feedback_policy
        elif mode == "task_set":
            eval_block["interaction"] = {
                "n_rounds": getattr(args, "task_set_n_rounds", None),
                "schedule": {
                    "name": getattr(args, "task_schedule_name", None) or "sequential",
                    "seed": getattr(args, "task_schedule_seed", None),
                    "params": cli_schedule_params or {},
                },
                "decision_barrier": getattr(args, "decision_barrier", None) or "task_set",
                "feedback_release": getattr(args, "feedback_release", None) or "task_set_end",
                "require_native_batch": bool(getattr(args, "require_native_batch", False)),
            }
        elif mode == "replay":
            eval_block["replay"] = cli_replay_config or {}
        if getattr(args, "environment_name", None) or cli_environment_params:
            eval_block["environment"] = {
                "name": getattr(args, "environment_name", None) or "auto",
                "params": cli_environment_params or {},
            }

        config = BenchmarkConfig.from_dict(
            {
                "datasets": datasets,
                "agents": agents,
                "eval": eval_block,
                "output": {"dir": args.output or getattr(args, "default_output", "results")},
                "docker": {
                    "enabled": not args.local,
                    "dockerfile": getattr(args, "dockerfile", None),
                },
                "agent_modules": list(getattr(args, "agent_module", None) or []),
                "arrival_modules": list(getattr(args, "arrival_module", None) or []),
                "dataset_modules": list(getattr(args, "dataset_module", None) or []),
                "module_paths": list(getattr(args, "module_path", None) or []),
                "participation_modules": list(getattr(args, "participation_module", None) or []),
                "task_schedule_modules": list(getattr(args, "task_schedule_module", None) or []),
                "environment_modules": list(getattr(args, "environment_module", None) or []),
            }
        )
        if cli_build_args:
            config.docker_build_args.update(cli_build_args)
        for ds in config.datasets:
            ds.reward_mode = args.reward_mode or "lookup"
            ds.n_users = args.n_users if args.n_users is not None else 0
            ds.n_items = args.n_items if args.n_items is not None else 0
            if args.data_dir:
                ds.data_dir = args.data_dir

    if args.local:
        config.docker_enabled = False
    if args.build:
        config.docker_build = True

    return config


# ── CLI command handlers ────────────────────────────────────────────


def _cmd_benchmark(args, contract: Optional[str] = None):
    config = _config_from_cli_args(args)

    if contract is None:
        return run_benchmark(config, mode="local" if args.local else "auto")

    if config.mode not in ({"step"} if contract == "v1" else {"step", "round"}):
        raise ValueError(
            f"frozen contract {contract} does not define mode={config.mode!r}; "
            "use the current 'benchmark' command for newer evaluation modes"
        )

    if contract == "v1":
        from .contracts.v1 import BenchmarkConfig as V1Config
        from .contracts.v1 import run_benchmark as v1_run

        v1_config = V1Config.from_dict(config.to_dict())
        if args.local:
            v1_config.docker_enabled = False
        if args.build:
            v1_config.docker_build = True
        return v1_run(v1_config)

    if contract == "v1.1":
        from .contracts.v1_1 import BenchmarkConfig as V11Config
        from .contracts.v1_1 import run_benchmark as v11_run

        v11_config = V11Config.from_dict(config.to_dict())
        if args.local:
            v11_config.docker_enabled = False
        if args.build:
            v11_config.docker_build = True
        return v11_run(v11_config)

    raise ValueError(f"Unknown contract: {contract!r}")


def _cmd_arena(args):
    index = write_arena_index(
        args.reports,
        args.output,
        merge_existing=not args.no_merge,
    )
    summary = index["summary"]
    print(
        f"Arena index -> {args.output} "
        f"({summary['n_arenas']} protocols, {summary['n_candidates']} candidates)"
    )
    return index


def _add_benchmark_arguments(parser, *, default_output: str) -> None:
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "Dataset names to run. Built-ins are movielens, yelp, lastfm, "
            "amazon_reviews_2023, kuairec, synthetic; custom names can be "
            "registered via --dataset-module."
        ),
    )
    parser.add_argument("--agents", "-a", nargs="+", default=None)
    parser.add_argument(
        "--reward-mode",
        choices=["lookup", "linear"],
        default=None,
    )
    parser.add_argument("--steps", "-n", type=int, default=None)
    parser.add_argument("--runs", "-r", type=int, default=None)
    parser.add_argument("--n-arms", type=int, default=None)
    parser.add_argument("--n-users", type=int, default=None)
    parser.add_argument("--n-items", type=int, default=None)
    parser.add_argument("--dim", "-d", type=int, default=None)
    parser.add_argument(
        "--perspectives",
        nargs="+",
        default=None,
        choices=ALL_PERSPECTIVES,
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help=f"Output directory (default: {default_output})",
    )
    parser.set_defaults(default_output=default_output)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local mode (no Docker). Fast, no resource caps — use for iteration.",
    )
    parser.add_argument("--build", action="store_true", help="Force rebuild of the Docker image")
    parser.add_argument(
        "--docker-build-arg",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Docker build argument to pass through when building the image. "
            "Can be repeated, e.g. PYTHON_BASE_IMAGE=mirror/python:3.11-slim."
        ),
    )
    parser.add_argument(
        "--dockerfile",
        type=str,
        default=None,
        help="Dockerfile path to use when building the image, relative to the package root.",
    )
    parser.add_argument("--config", type=str, default=None, help="YAML/JSON config file path")
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Named benchmark group from config file (e.g. quick, full)",
    )
    parser.add_argument(
        "--mode",
        choices=["step", "round", "task_set", "replay"],
        default=None,
        help=(
            "Evaluation loop. 'step' = one user per step (default). "
            "'round' = each round is a time slot with a stochastic user "
            "subset (per-slot Bernoulli arrivals); regret is accumulated over "
            "all participants and the agent updates at --update-at granularity. "
            "'task_set' executes a registered arbitrary S_t schedule; "
            "'replay' evaluates chronological logged bandit feedback."
        ),
    )
    parser.add_argument(
        "--replay-config-json",
        type=str,
        default=None,
        help=(
            "JSON object for replay estimators, support checks, legacy-triplet "
            "compatibility, and optional non-stationary windows."
        ),
    )
    parser.add_argument(
        "--participation-name",
        type=str,
        default=None,
        help=(
            "Participation model for round mode: bernoulli_uniform, "
            "bernoulli_distribution, empirical_frequency, or any name "
            "registered via register_participation()."
        ),
    )
    parser.add_argument(
        "--participation-params-json",
        type=str,
        default=None,
        help="JSON object of participation params (e.g. '{\"p\":0.1}').",
    )
    parser.add_argument(
        "--update-at",
        choices=["immediate", "round_end"],
        default=None,
        help=(
            "When the agent receives updates within a round. 'round_end' "
            "(default in round mode) batches per-slot interactions. 'immediate' "
            "is retained only for the frozen v1.1 command and is rejected by "
            "the current runtime."
        ),
    )
    parser.add_argument(
        "--feedback-json",
        type=str,
        default=None,
        help=(
            "Round-mode feedback policy JSON. Configure delivery (round_end or "
            "periodic) and observation (all, periodic, or budgeted)."
        ),
    )
    parser.add_argument(
        "--participation-module",
        nargs="+",
        default=None,
        help=(
            "Importable Python modules whose import triggers "
            "register_participation() for custom slot-arrival models."
        ),
    )
    parser.add_argument(
        "--task-schedule-name",
        type=str,
        default=None,
        help="Registered schedule used by --mode=task_set.",
    )
    parser.add_argument(
        "--task-schedule-params-json",
        type=str,
        default=None,
        help="JSON object forwarded to the task schedule constructor.",
    )
    parser.add_argument(
        "--task-schedule-seed",
        type=int,
        default=None,
        help="Schedule RNG seed; defaults to the current evaluation seed.",
    )
    parser.add_argument(
        "--task-set-n-rounds",
        type=int,
        default=None,
        help="Logical task-set rounds; defaults to --n-steps.",
    )
    parser.add_argument(
        "--decision-barrier",
        choices=["task_set", "event"],
        default=None,
        help="Whether all actions in S_t are chosen before any feedback.",
    )
    parser.add_argument(
        "--feedback-release",
        choices=["task_set_end", "event"],
        default=None,
        help="When task outcomes are delivered to the algorithm.",
    )
    parser.add_argument(
        "--require-native-batch",
        action="store_true",
        help="Reject scalar compatibility paths in task-set mode.",
    )
    parser.add_argument(
        "--task-schedule-module",
        nargs="+",
        default=None,
        help="Modules whose import registers custom task schedules.",
    )
    parser.add_argument(
        "--environment-name",
        type=str,
        default=None,
        help="Registered environment factory (default: automatic built-in).",
    )
    parser.add_argument(
        "--environment-params-json",
        type=str,
        default=None,
        help="JSON object forwarded to the environment factory.",
    )
    parser.add_argument(
        "--environment-module",
        nargs="+",
        default=None,
        help="Modules whose import registers custom environments.",
    )
    parser.add_argument(
        "--agent-module",
        nargs="+",
        default=None,
        help=(
            "Importable Python modules whose import triggers register_agent() "
            "for custom algorithms (also forwarded into Docker mode)."
        ),
    )
    parser.add_argument(
        "--arrival-name",
        type=str,
        default=None,
        help=(
            "Step-mode single-user arrival model: uniform, round_robin, zipf, "
            "periodic, bursty, frequency, probability/weighted, or any name "
            "registered via register_arrival()."
        ),
    )
    parser.add_argument(
        "--arrival-params-json",
        type=str,
        default=None,
        help=(
            "JSON object of step-mode arrival params, e.g. "
            "'{\"s\":1.3}' for zipf or "
            "'{\"probabilities\":[0.7,0.2,0.1]}' for probability."
        ),
    )
    parser.add_argument(
        "--arrival-module",
        nargs="+",
        default=None,
        help=(
            "Importable Python modules whose import triggers register_arrival() "
            "for custom step-mode arrival models."
        ),
    )
    parser.add_argument(
        "--dataset-module",
        nargs="+",
        default=None,
        help=(
            "Importable Python modules whose import triggers register_dataset() "
            "for custom benchmark datasets."
        ),
    )
    parser.add_argument(
        "--module-path",
        nargs="+",
        default=None,
        help=(
            "Host directories mounted read-only into Docker and prepended to "
            "PYTHONPATH so custom --agent-module/--dataset-module/"
            "--participation-module imports "
            "are available. Defaults to the current working directory when a "
            "custom module is specified."
        ),
    )


def main():
    parser = argparse.ArgumentParser(
        prog="bandit-eval",
        description="Docker-based evaluation harness for bandit algorithms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    bench = subparsers.add_parser(
        "benchmark",
        aliases=["docker-eval"],
        help="Run benchmark using the current (unfrozen) evaluation code",
    )
    _add_benchmark_arguments(bench, default_output="results")
    bench.set_defaults(func=lambda a: _cmd_benchmark(a, contract=None))

    bench_v1 = subparsers.add_parser(
        "benchmark-v1",
        aliases=["docker-eval-v1"],
        help="Run frozen Docker eval v1 (stable contract)",
    )
    _add_benchmark_arguments(bench_v1, default_output="results_v1")
    bench_v1.set_defaults(func=lambda a: _cmd_benchmark(a, contract="v1"))

    bench_v1_1 = subparsers.add_parser(
        "benchmark-v1.1",
        aliases=["docker-eval-v1.1", "benchmark-v1_1", "docker-eval-v1_1"],
        help="Run frozen Docker eval v1.1 (uv + NumPy 2 verified)",
    )
    _add_benchmark_arguments(bench_v1_1, default_output="results_v1_1")
    bench_v1_1.set_defaults(func=lambda a: _cmd_benchmark(a, contract="v1.1"))

    arena = subparsers.add_parser(
        "arena",
        help="Build or update a versioned Arena index from benchmark reports",
    )
    arena.add_argument(
        "--reports",
        nargs="+",
        required=True,
        help="Report JSON files or directories to scan recursively.",
    )
    arena.add_argument(
        "--output",
        "-o",
        default="results/arena_index.json",
        help="Arena index JSON path (default: results/arena_index.json).",
    )
    arena.add_argument(
        "--no-merge",
        action="store_true",
        help="Replace the index instead of retaining records already in it.",
    )
    arena.set_defaults(func=_cmd_arena)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if hasattr(args, "func"):
        try:
            args.func(args)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
