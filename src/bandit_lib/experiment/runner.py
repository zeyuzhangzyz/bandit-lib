"""
Experiment runner — run, compare, and benchmark bandit algorithms.

Provides:
- ``ExperimentRunner``  — config-driven runner with parallel support
- ``run_experiment``     — convenience function (named-parameter API)
- ``compare_agents``     — quick multi-agent comparison
- ``run_ablation``       — hyperparameter ablation study
- ``run_cross_validation`` — cross-validation style evaluation
- ``run_benchmark``      — legacy multi-algorithm benchmark
- ``run_neural_bandit_benchmark`` — YAML-driven neural bandit benchmark
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from ..core.seeding import SEED_DERIVATION_SCHEMA_VERSION, derive_component_seeds
from ..evaluation.visualization import (
    generate_summary_table,
    plot_regret_comparison_bar,
    plot_regret_curves,
    plot_reward_curves,
    summary_table,
)
from .config import (
    AgentSpec,
    EnvSpec,
    EventInteractionSpec,
    ExperimentConfig,
    ExperimentResult,
    ExperimentType,
    InteractionSpec,
    RunResult,
)

# =============================================================================
# Experiment runner
# =============================================================================

# Default number of seeds for significance-bearing comparisons. Change this in
# one place, or override per call via ``compare_agents(..., n_runs=N)`` /
# ``run_experiment(..., n_runs=N)`` / an explicit ``seeds=[...]`` list.
DEFAULT_N_RUNS = 20
_RUN_SEED_COMPONENTS = ("environment", "arrival", "agent", "schedule")


def _seed_everything(seed: int) -> None:
    """Seed numpy / random / torch for reproducibility (torch optional)."""
    import random

    normalized = int(seed)
    np.random.seed(normalized % (2**32))
    random.seed(normalized)
    try:
        import torch

        torch.manual_seed(normalized)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(normalized)
    except Exception:
        pass


def _seed_component_fallback(value: Any, fallback: int) -> None:
    """Seed process-global compatibility streams from an integral component seed."""

    selected = value
    if isinstance(selected, bool) or not isinstance(selected, (int, np.integer)):
        selected = fallback
    _seed_everything(int(selected))


# Built-in agent names captured at import time (before any runtime
# registration).  Parallel execution uses *processes* (each with its own RNG
# state, so per-run seeding is bit-reproducible), but a freshly-spawned worker
# only knows the built-in registry — so we only use the process pool when every
# requested agent is built-in; runtime-registered agents fall back to threads.
try:  # pragma: no cover - trivial
    from ..agents import AGENT_TABLE as _AGENT_TABLE_AT_IMPORT
    from ..envs import ENV_TABLE as _ENV_TABLE_AT_IMPORT
    from ..envs.event_schedule import EVENT_SCHEDULE_REGISTRY as _EVENT_SCHEDULES_AT_IMPORT
    from ..envs.participation import TASK_SCHEDULE_REGISTRY as _SCHEDULES_AT_IMPORT

    _BUILTIN_AGENTS = frozenset(_AGENT_TABLE_AT_IMPORT)
    _BUILTIN_ENVS = frozenset(_ENV_TABLE_AT_IMPORT)
    _BUILTIN_SCHEDULES = frozenset(_SCHEDULES_AT_IMPORT)
    _BUILTIN_EVENT_SCHEDULES = frozenset(_EVENT_SCHEDULES_AT_IMPORT)
except Exception:  # pragma: no cover
    _BUILTIN_AGENTS = frozenset()
    _BUILTIN_ENVS = frozenset()
    _BUILTIN_SCHEDULES = frozenset()
    _BUILTIN_EVENT_SCHEDULES = frozenset()


def _accepts_keyword(factory: Any, name: str) -> bool:
    """Return whether a component constructor explicitly accepts *name*.

    Runtime registrations may use strict constructors. Framework-derived
    values are therefore injected by capability (signature/parameter schema),
    never by an algorithm-name allow-list.
    """
    try:
        if name in inspect.signature(factory).parameters:
            return True
    except (TypeError, ValueError):
        pass
    param_specs = getattr(factory, "param_specs", None)
    if callable(param_specs):
        try:
            values = param_specs()
            if isinstance(values, dict) and name in values:
                return True
            if not isinstance(values, dict) and any(
                getattr(spec, "name", None) == name for spec in values
            ):
                return True
        except Exception:
            pass
    specs = getattr(factory, "PARAMS", ()) or ()
    if isinstance(specs, dict):
        return name in specs
    return any(getattr(spec, "name", None) == name for spec in specs)


def _inject_supported_defaults(
    params: Dict[str, Any], factory: Any, defaults: Dict[str, Any]
) -> None:
    for name, value in defaults.items():
        if value is not None and name not in params and _accepts_keyword(factory, name):
            params[name] = value


def _read_component_value(component: Any, *names: str) -> Any:
    for name in names:
        if not hasattr(component, name):
            continue
        value = getattr(component, name)
        if callable(value):
            try:
                value = value()
            except TypeError:
                continue
        if value is not None:
            return value
    return None


def _environment_task_ids(env: Any) -> tuple:
    """Discover the finite task space exposed by a registered environment."""
    task_ids = _read_component_value(env, "task_ids")
    if task_ids is not None:
        return tuple(task_ids)

    problem_spec = _read_component_value(env, "problem_spec")
    if problem_spec is not None:
        if isinstance(problem_spec, dict):
            task_ids = problem_spec.get("task_ids")
            count = problem_spec.get("n_tasks", problem_spec.get("task_count"))
        else:
            task_ids = _read_component_value(problem_spec, "task_ids")
            count = _read_component_value(problem_spec, "n_tasks", "task_count")
        if task_ids is not None:
            return tuple(task_ids)
        if count is not None:
            return tuple(range(int(count)))

    count = _read_component_value(env, "n_tasks", "task_count", "n_users")
    if count is None:
        raise ValueError(
            "task-set interaction requires the environment to expose task_ids, "
            "n_tasks/task_count, n_users, or problem_spec"
        )
    return tuple(range(int(count)))


def _registry_agent(name: str, **params):
    from .registry import Registry

    try:
        return Registry.get_agent(name)(**params)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _registry_env(name: str, **params):
    from .registry import Registry

    try:
        return Registry.get_env(name)(**params)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _extract_true_labels(env) -> Optional[np.ndarray]:
    """Extract ground-truth user cluster labels from an env, if available."""
    if hasattr(env, "get_ground_truth"):
        try:
            gt = env.get_ground_truth()
            labels = gt.get("user_cluster_ids") if isinstance(gt, dict) else None
            if labels is not None:
                return np.asarray(labels)
        except Exception:
            return None
    labels = getattr(env, "true_cluster_ids", None)
    return np.asarray(labels) if labels is not None else None


BUILTIN_METRICS = ("regret", "reward", "time", "cluster_quality", "cluster_accuracy")

# Arguments a registered tracker may declare in its constructor; each is passed
# only when the constructor accepts it.
_TRACKER_CONTEXT = ("checkpoints", "agent", "env", "n_steps")


def _build_registered_tracker(name, context):
    import inspect

    from .registry import Registry

    tracker_cls = Registry.get_tracker(name)
    signature = inspect.signature(tracker_cls.__init__)
    params = signature.parameters
    accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    kwargs = {k: v for k, v in context.items() if accepts_any or k in params}
    return tracker_cls(**kwargs)


def _build_eval_trackers(config, agent, env):
    """Build the tracker list for one run from ``config.metrics``."""
    from ..core.tracker import (
        ClusterAccuracyTracker,
        RegretTracker,
        RewardTracker,
        TimeTracker,
    )

    checkpoints = None
    if getattr(config, "record_checkpoints", None):
        from ..core.tracker import checkpoint_rounds

        interaction = config.interaction
        horizon = config.n_steps
        if interaction is not None:
            # Trackers count recorded interactions, which equal rounds only in
            # the scalar loop; the final count is always appended as well.
            horizon = getattr(interaction, "n_rounds", None) or getattr(
                interaction, "n_slots", None
            ) or config.n_steps
        checkpoints = checkpoint_rounds(
            horizon, config.record_checkpoints, getattr(config, "checkpoint_spacing", "linear")
        )

    trackers = []
    if "regret" in config.metrics:
        trackers.append(RegretTracker(checkpoints=checkpoints))
    if "reward" in config.metrics:
        trackers.append(RewardTracker(checkpoints=checkpoints))
    if "time" in config.metrics:
        trackers.append(TimeTracker())
    if "cluster_quality" in config.metrics or "cluster_accuracy" in config.metrics:
        true_labels = _extract_true_labels(env)
        get_cluster_labels = getattr(agent, "get_cluster_labels", None)
        predicted_labels = get_cluster_labels() if callable(get_cluster_labels) else None
        if true_labels is not None and predicted_labels is not None:
            trackers.append(ClusterAccuracyTracker(true_labels, agent=agent))
    context = {"checkpoints": checkpoints, "agent": agent, "env": env, "n_steps": config.n_steps}
    for name in config.metrics:
        if name in BUILTIN_METRICS:
            continue
        try:
            trackers.append(_build_registered_tracker(name, context))
        except KeyError:
            continue  # unknown names were always ignored here; campaigns reject them
    return trackers


def _execute_run(config, agent_spec, seed, agent_factory=None, env_factory=None) -> RunResult:
    """Pure compute for one (agent, seed) run — safe to call in a worker process.

    Seeds all RNGs, builds the agent/env (via the registry when no explicit
    factory is given), injects oracle ground truth, runs the evaluation loop,
    and returns a :class:`RunResult`.  Holds no reference to the runner, so it
    pickles cleanly for ``ProcessPoolExecutor``.
    """
    import traceback as _tb

    derived_seeds = derive_component_seeds(seed, _RUN_SEED_COMPONENTS)
    resolved_seeds: Dict[str, Any] = {
        "schema_version": SEED_DERIVATION_SCHEMA_VERSION,
        "root_seed": int(seed),
        **derived_seeds,
    }
    make_agent = agent_factory or _registry_agent
    make_env = env_factory or _registry_env

    start_time = time.time()
    success = True
    error_msg = None
    metrics: Dict[str, Any] = {}
    try:
        # Environment-first construction is essential for general task spaces:
        # the environment, not an algorithm-name table, defines dimensions and
        # the available tasks.
        env_kwargs = dict(config.env.params)
        env_defaults = {
            "n_arms": config.env.n_arms or 10,
            "dim": config.env.dim or 20,
            "seed": derived_seeds["environment"],
        }
        if env_factory is None:
            from .registry import Registry

            env_cls = Registry.get_env(config.env.name)
            env_defaults["arrival_seed"] = derived_seeds["arrival"]
            _inject_supported_defaults(env_kwargs, env_cls, env_defaults)
        else:
            env_kwargs = {**env_defaults, **env_kwargs}
            if _accepts_keyword(env_factory, "arrival_seed"):
                env_kwargs.setdefault("arrival_seed", derived_seeds["arrival"])
        if "seed" in env_kwargs:
            resolved_seeds["environment"] = env_kwargs["seed"]
        if "arrival_seed" in env_kwargs:
            resolved_seeds["arrival"] = env_kwargs["arrival_seed"]
        _seed_component_fallback(
            resolved_seeds["environment"], derived_seeds["environment"]
        )
        env = make_env(config.env.name, **env_kwargs)

        n_arms = _read_component_value(env, "n_arms") or config.env.n_arms or 10
        dim = _read_component_value(env, "dim") or config.env.dim or 20
        try:
            task_ids = _environment_task_ids(env)
        except ValueError:
            if config.interaction is not None:
                raise
            task_ids = ()

        params = dict(agent_spec.params)
        agent_defaults = {
            "n_arms": n_arms,
            "dim": dim,
            "seed": derived_seeds["agent"],
        }
        if task_ids:
            # ``n_tasks`` is canonical; ``n_users`` is the compatibility view
            # used by existing clustering agents.
            agent_defaults.update(n_tasks=len(task_ids), n_users=len(task_ids))
        if agent_factory is None:
            from .registry import Registry

            agent_cls = Registry.get_agent(agent_spec.name)
            _inject_supported_defaults(params, agent_cls, agent_defaults)
        else:
            params = {**agent_defaults, **params}
        if "seed" in params:
            resolved_seeds["agent"] = params["seed"]
        _seed_component_fallback(resolved_seeds["agent"], derived_seeds["agent"])
        agent = make_agent(agent_spec.name, **params)

        reset_agent = getattr(agent, "reset", None)
        if callable(reset_agent):
            reset_agent()
        if hasattr(agent, "set_ground_truth"):
            true_labels = _extract_true_labels(env)
            if true_labels is not None:
                agent.set_ground_truth(true_labels)

        trackers = _build_eval_trackers(config, agent, env)
        if config.interaction is None:
            from ..evaluation.evaluator import Evaluator

            metrics = Evaluator(env=env, agent=agent, trackers=trackers, verbose=False).run(
                config.n_steps
            )
        elif isinstance(config.interaction, EventInteractionSpec):
            from ..envs.event_schedule import create_event_schedule
            from ..evaluation.event_batch_evaluator import EventBatchEvaluator

            interaction = config.interaction
            schedule_params = dict(interaction.schedule.params)
            overlap = {"n_tasks", "task_ids", "seed"}.intersection(schedule_params)
            if overlap:
                raise ValueError(
                    f"schedule.params must not override framework fields: {sorted(overlap)}"
                )
            schedule_seed = (
                interaction.schedule.seed
                if interaction.schedule.seed is not None
                else derived_seeds["schedule"]
            )
            resolved_seeds["schedule"] = schedule_seed
            schedule = create_event_schedule(
                interaction.schedule.name,
                n_tasks=len(task_ids),
                seed=schedule_seed,
                task_ids=task_ids,
                **schedule_params,
            )
            metrics = EventBatchEvaluator(
                env=env,
                agent=agent,
                schedule=schedule,
                trackers=trackers,
                decision_barrier=interaction.decision_barrier,
                within_batch_policy=interaction.within_batch_policy,
                feedback_policy=interaction.feedback_policy or None,
                feedback_trigger=interaction.feedback_trigger or None,
                require_native_event_batch=interaction.require_native_event_batch,
                verbose=False,
            ).run(interaction.n_slots or config.n_steps)
        else:
            from ..envs.participation import create_task_schedule
            from ..evaluation.task_set_evaluator import TaskSetEvaluator

            interaction = config.interaction
            schedule_params = dict(interaction.schedule.params)
            overlap = {"n_tasks", "task_ids", "seed"}.intersection(schedule_params)
            if overlap:
                raise ValueError(
                    f"schedule.params must not override framework fields: {sorted(overlap)}"
                )
            schedule_seed = (
                interaction.schedule.seed
                if interaction.schedule.seed is not None
                else derived_seeds["schedule"]
            )
            resolved_seeds["schedule"] = schedule_seed
            schedule = create_task_schedule(
                interaction.schedule.name,
                n_tasks=len(task_ids),
                seed=schedule_seed,
                task_ids=task_ids,
                **schedule_params,
            )
            n_rounds = interaction.n_rounds or config.n_steps
            metrics = TaskSetEvaluator(
                env=env,
                agent=agent,
                schedule=schedule,
                trackers=trackers,
                decision_barrier=interaction.decision_barrier,
                feedback_release=interaction.feedback_release,
                feedback_policy=interaction.feedback_policy or None,
                require_native_batch=interaction.require_native_batch,
                verbose=False,
            ).run(n_rounds)
    except Exception as e:  # noqa: BLE001
        success = False
        error_msg = f"{type(e).__name__}: {e}"
        _tb.print_exc()

    return RunResult(
        seed=seed,
        agent=agent_spec.name,
        metrics=metrics,
        elapsed_time=time.time() - start_time,
        success=success,
        error=error_msg,
        component_seeds=resolved_seeds,
    )


class ExperimentRunner:
    """Config-driven experiment runner with parallel execution support.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment configuration.
    agent_factory : callable, optional
        Function to create agents. If None, uses default registry.
    env_factory : callable, optional
        Function to create environments. If None, uses default registry.
    verbose : bool
        Whether to print progress.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        agent_factory: Optional[Callable] = None,
        env_factory: Optional[Callable] = None,
        verbose: Optional[bool] = None,
    ):
        self.config = config
        self.verbose = config.verbose if verbose is None else verbose
        self.result = ExperimentResult(config=config)

        # Get agent and env factories
        self._get_agent = agent_factory or self._default_agent_factory
        self._get_env = env_factory or self._default_env_factory
        # Custom (non-registry) factories generally can't be sent to worker
        # processes, so parallel falls back to threads when they're supplied.
        self._using_default_factories = agent_factory is None and env_factory is None

        # Track progress
        self._progress = 0
        self._total_runs = 0
        self._lock = threading.Lock()

    def _default_agent_factory(self, name: str, **params):
        """Default agent factory using registry."""
        from .registry import Registry

        try:
            agent_cls = Registry.get_agent(name)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        return agent_cls(**params)

    def _default_env_factory(self, name: str, **params):
        """Default env factory using registry."""
        from .registry import Registry

        try:
            env_cls = Registry.get_env(name)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        return env_cls(**params)

    def run(self) -> ExperimentResult:
        """Run the complete experiment.

        Returns
        -------
        ExperimentResult
            Results from all runs.
        """
        if self.verbose:
            print(f"\n{'=' * 60}")
            print("  Starting Experiment")
            print(f"  Type: {self.config.exp_type.value}")
            print(f"  Agents: {[a.name for a in self.config.agents]}")
            print(f"  Env: {self.config.env.name}")
            print(f"  Steps: {self.config.n_steps}, Runs: {self.config.n_runs}")
            print(f"{'=' * 60}\n")

        # Calculate total runs
        self._total_runs = len(self.config.agents) * len(self.config.seeds)

        # Run experiments
        if self.config.parallel and self.config.n_jobs > 1:
            self._run_parallel()
        else:
            self._run_sequential()

        # Save results if requested
        if self.config.save_dir:
            self._save_results()

        # Generate plots
        if self.config.plot:
            self._generate_plots()

        return self.result

    def _run_sequential(self) -> None:
        """Run experiments sequentially."""
        for agent_spec in self.config.agents:
            for seed in self.config.seeds:
                self._run_single(agent_spec, seed)

    def _run_parallel(self) -> None:
        """Run experiments in parallel.

        Uses **process** isolation (each worker has its own global RNG, so the
        per-run seed makes results bit-reproducible) when it is safe to do so:
        default registry factories and only built-in agents.  Otherwise falls
        back to threads (sharing the global RNG → not bit-reproducible) with a
        one-time warning, since custom / runtime-registered agents cannot be
        reconstructed in a freshly-spawned worker process.
        """
        tasks = [
            (agent_spec, seed) for agent_spec in self.config.agents for seed in self.config.seeds
        ]
        n_jobs = min(self.config.n_jobs, len(tasks))
        if n_jobs <= 1:
            self._run_sequential()
            return

        all_builtin = all(a.name in _BUILTIN_AGENTS for a in self.config.agents)
        env_builtin = self.config.env.name in _BUILTIN_ENVS
        if isinstance(self.config.interaction, EventInteractionSpec):
            schedule_builtin = (
                self.config.interaction.schedule.name in _BUILTIN_EVENT_SCHEDULES
            )
        else:
            schedule_builtin = (
                self.config.interaction is None
                or self.config.interaction.schedule.name in _BUILTIN_SCHEDULES
            )
        if self._using_default_factories and all_builtin and env_builtin and schedule_builtin:
            self._run_parallel_processes(tasks, n_jobs)
        else:
            if self.verbose:
                reason = (
                    "custom agent/env factories"
                    if not self._using_default_factories
                    else "runtime-registered component"
                )
                print(
                    f"[warn] parallel with {reason} uses threads sharing the global "
                    f"numpy RNG; results are NOT bit-reproducible. Use parallel=False "
                    f"for exact reproducibility."
                )
            self._run_parallel_threads(tasks, n_jobs)

    def _run_parallel_processes(self, tasks, n_jobs: int) -> None:
        """Process-pool execution — bit-reproducible (isolated RNG per worker)."""
        from concurrent.futures import ProcessPoolExecutor

        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                futures = {
                    executor.submit(_execute_run, self.config, agent_spec, seed): (agent_spec, seed)
                    for agent_spec, seed in tasks
                }
                for future in as_completed(futures):
                    self._record_run(future.result())
        except Exception as exc:  # pragma: no cover - platform/pickle fallback
            if self.verbose:
                print(f"[warn] process pool unavailable ({exc}); falling back to threads.")
            self._run_parallel_threads(tasks, n_jobs)

    def _run_parallel_threads(self, tasks, n_jobs: int) -> None:
        """Thread-pool execution (legacy; shares global RNG)."""
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            futures = [
                executor.submit(self._run_single, agent_spec, seed) for agent_spec, seed in tasks
            ]
            for future in as_completed(futures):
                future.result()

    def _record_run(self, run_result: RunResult) -> None:
        """Thread-safe bookkeeping + progress print for a finished run."""
        with self._lock:
            self.result.add_run(run_result)
            self._progress += 1
            progress = self._progress
        if self.verbose and run_result.success:
            reg = run_result.metrics.get("regret", {}).get("cumulative_regret", 0)
            rew = run_result.metrics.get("reward", {}).get("cumulative_reward", 0)
            print(
                f"  [{progress}/{self._total_runs}] {run_result.agent} "
                f"(seed={run_result.seed}): regret={reg:.1f}, reward={rew:.1f}, "
                f"time={run_result.elapsed_time:.2f}s"
            )
        elif self.verbose and not run_result.success:
            print(f"  [ERROR] {run_result.agent} seed={run_result.seed}: {run_result.error}")

    def _run_single(self, agent_spec: AgentSpec, seed: int) -> RunResult:
        """Run a single (agent, seed) experiment in-process and record it.

        Used by sequential and thread-pool execution (honours custom
        factories).  Delegates the actual compute to the module-level
        :func:`_execute_run` so the same code path serves the process pool.
        """
        agent_factory = None if self._using_default_factories else self._get_agent
        env_factory = None if self._using_default_factories else self._get_env
        run_result = _execute_run(
            self.config,
            agent_spec,
            seed,
            agent_factory=agent_factory,
            env_factory=env_factory,
        )
        self._record_run(run_result)
        return run_result

    @staticmethod
    def _env_true_labels(env) -> Optional[np.ndarray]:
        """Extract ground-truth user cluster labels from an env, if available."""
        return _extract_true_labels(env)

    def _evaluate(self, agent, env) -> Dict[str, Any]:
        """Run the evaluation loop (kept for backward compatibility)."""
        from ..evaluation.evaluator import Evaluator

        env.reset()
        agent.reset()
        trackers = _build_eval_trackers(self.config, agent, env)

        evaluator = Evaluator(
            env=env,
            agent=agent,
            trackers=trackers,
            verbose=False,
        )

        return evaluator.run(self.config.n_steps)

    def _save_results(self) -> None:
        """Save results to disk."""
        save_dir = Path(self.config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = save_dir / f"results_{timestamp}.json"

        self.result.save(json_path)
        print(f"\n[save] Results -> {json_path}")

    def _generate_plots(self) -> None:
        """Generate visualization plots."""
        if not self.config.save_dir:
            return

        save_dir = Path(self.config.save_dir)
        aggregated = self._aggregate_results()

        if not aggregated:
            return

        plot_regret_curves(aggregated, save_path=str(save_dir / "regret_curves.png"))
        plot_reward_curves(aggregated, save_path=str(save_dir / "reward_curves.png"))
        plot_regret_comparison_bar(aggregated, save_path=str(save_dir / "regret_bar.png"))

    def _aggregate_results(self) -> Dict[str, Dict[str, Any]]:
        """Aggregate results across seeds for each agent."""
        aggregated: Dict[str, Dict[str, Any]] = {}

        for agent_spec in self.config.agents:
            agent_name = agent_spec.name
            runs = self.result.get_agent_results(agent_name)
            successful = [r for r in runs if r.success]

            if not successful:
                continue

            agg_metrics: Dict[str, Dict[str, Any]] = {}
            for metric_name in self.config.metrics:
                nested_scalars: Dict[str, List[float]] = {}
                nested_series: Dict[str, List[np.ndarray]] = {}

                for run in successful:
                    value = run.metrics.get(metric_name)
                    if not isinstance(value, dict):
                        continue
                    for key, raw_val in value.items():
                        if isinstance(raw_val, (int, float)) and np.isfinite(raw_val):
                            nested_scalars.setdefault(str(key), []).append(float(raw_val))
                        elif isinstance(raw_val, list):
                            arr = np.asarray(raw_val, dtype=float)
                            if arr.ndim == 1 and arr.size > 0 and np.all(np.isfinite(arr)):
                                nested_series.setdefault(str(key), []).append(arr)

                if not nested_scalars and not nested_series:
                    continue

                agg_metrics[metric_name] = {}
                for key, vals in nested_scalars.items():
                    agg_metrics[metric_name][key] = float(np.mean(vals))
                    if len(vals) > 1:
                        from ..evaluation.statistics import robust_summary

                        summ = robust_summary(vals)
                        agg_metrics[metric_name][f"{key}_std"] = summ["std"]
                        agg_metrics[metric_name][f"{key}_median"] = summ["median"]
                        agg_metrics[metric_name][f"{key}_ci95"] = [summ["ci_low"], summ["ci_high"]]

                for key, series_list in nested_series.items():
                    min_len = min(len(arr) for arr in series_list)
                    aligned = np.vstack([arr[:min_len] for arr in series_list])
                    agg_metrics[metric_name][key] = np.mean(aligned, axis=0).tolist()
                    if aligned.shape[0] > 1:
                        agg_metrics[metric_name][f"{key}_std"] = np.std(aligned, axis=0).tolist()

            aggregated[agent_name] = agg_metrics

        return aggregated


# =============================================================================
# Convenience functions
# =============================================================================


def run_experiment(
    agents: Union[str, List[str]],
    env: str = "synthetic",
    n_steps: int = 5000,
    n_runs: int = 5,
    seeds: Optional[List[int]] = None,
    agent_params: Optional[Dict[str, Dict]] = None,
    env_params: Optional[Dict] = None,
    n_arms: int = 10,
    dim: int = 20,
    metrics: Optional[List[str]] = None,
    parallel: bool = False,
    n_jobs: int = 1,
    save_dir: Optional[str] = None,
    plot: bool = True,
    verbose: bool = True,
    interaction: Optional[
        Union[InteractionSpec, EventInteractionSpec, Dict[str, Any]]
    ] = None,
) -> ExperimentResult:
    """Run a bandit experiment.

    Parameters
    ----------
    agents : str or list of str
        Agent name(s) to evaluate.
    env : str
        Environment name.
    n_steps : int
        Number of steps per run.
    n_runs : int
        Number of random seeds.
    seeds : list of int, optional
        Random seeds. Overrides n_runs.
    agent_params : dict, optional
        Per-agent parameters, e.g., {"linucb": {"alpha": 2.0}}.
    env_params : dict, optional
        Environment parameters.
    n_arms : int
        Number of arms.
    dim : int
        Feature dimension.
    metrics : list of str, optional
        Metrics to track, e.g., ["regret", "reward", "time"].
    parallel : bool
        Whether to enable multi-threaded run scheduling.
    n_jobs : int
        Number of workers used when parallel=True.
    save_dir : str, optional
        Directory to save results.
    plot : bool
        Whether to generate plots.
    verbose : bool
        Whether to print progress.
    interaction : InteractionSpec, EventInteractionSpec, or dict, optional
        Enables task-set or repeated event-batch execution. When omitted, the
        historical one-interaction-per-step path is preserved exactly.

    Returns
    -------
    ExperimentResult
        Results from the experiment.

    Example
    -------
    >>> results = run_experiment(
    ...     agents=["linucb", "ucb1", "egreedy"],
    ...     env="clustering",
    ...     n_steps=5000,
    ...     n_runs=5,
    ... )
    """
    if isinstance(agents, str):
        agents = [agents]

    agent_specs = []
    for name in agents:
        params = agent_params.get(name, {}) if agent_params else {}
        agent_specs.append(AgentSpec(name, params))

    env_spec = EnvSpec(env, env_params or {}, n_arms, dim)

    config = ExperimentConfig(
        exp_type=ExperimentType.COMPARISON,
        agents=agent_specs,
        env=env_spec,
        n_steps=n_steps,
        n_runs=n_runs,
        seeds=seeds,
        metrics=metrics or ["regret", "reward", "time"],
        parallel=parallel,
        n_jobs=n_jobs,
        save_dir=save_dir,
        plot=plot,
        verbose=verbose,
        interaction=interaction,
    )

    runner = ExperimentRunner(config, verbose=verbose)
    return runner.run()


def _tune_single_param(
    agent_names: Sequence[str],
    env: str,
    n_steps: int,
    tune_runs: int,
    tune_grids: Optional[Dict[str, Any]],
    kwargs: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Sweep one exploration param per agent; return the best value per agent.

    Best = lowest mean cumulative regret over ``tune_runs`` seeds. Agents
    without a configured grid are skipped (kept at their defaults).
    """
    from .exploration import DEFAULT_EXPLORATION_GRIDS, _best_trial, run_exploration_scan

    grids = dict(DEFAULT_EXPLORATION_GRIDS)
    if tune_grids:
        grids.update(tune_grids)

    chosen: Dict[str, Dict[str, Any]] = {}
    for name in agent_names:
        if name not in grids:
            continue
        param, values = grids[name]
        trials = run_exploration_scan(
            agent=name,
            param_name=param,
            param_values=values,
            env=env,
            n_steps=n_steps,
            n_runs=tune_runs,
            n_arms=kwargs.get("n_arms", 10),
            dim=kwargs.get("dim", 20),
            env_params=kwargs.get("env_params"),
            metrics=["regret", "reward"],
            verbose=False,
        )
        best = _best_trial(trials)
        if best is not None:
            chosen[name] = {param: best.value}
    return chosen


def compare_agents(
    agent_names: List[str],
    env: str = "synthetic",
    n_steps: int = 5000,
    n_runs: int = DEFAULT_N_RUNS,
    significance: bool = True,
    tune: bool = False,
    tune_runs: int = 5,
    tune_grids: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> Dict[str, Dict[str, Any]]:
    """Compare multiple agents and return aggregated results.

    This is a simplified interface for quick comparisons.  Defaults to
    ``n_runs=DEFAULT_N_RUNS`` (20) so the cross-agent significance test has
    enough seeds for a stable conclusion.  Override the seed count per call
    with ``n_runs=N`` or an explicit ``seeds=[...]`` list (passed through to
    ``run_experiment``); set ``significance=False`` to skip the test.

    Fair single-parameter tuning
    ----------------------------
    Set ``tune=True`` to first tune **one** exploration hyperparameter per
    agent (a 1-D sweep over ``DEFAULT_EXPLORATION_GRIDS``, e.g. LinUCB's
    ``alpha``) on a small ``tune_runs`` budget, pick the value with the lowest
    mean cumulative regret, then run the formal ``n_runs`` comparison with the
    tuned values.  This avoids the "unfair fixed hyperparameter" critique.
    Override or extend the per-agent grids with
    ``tune_grids={"club": ("alpha", [0.1, 0.5, 1.0])}``.  Agents with no grid
    are left at their defaults.  Off by default (keeps quick iterations fast).

    Parameters
    ----------
    agent_names : list of str
        List of agent names to compare.
    env : str
        Environment name.
    n_steps : int
        Number of steps.
    n_runs : int
        Number of runs per agent.

    Returns
    -------
    dict
        Aggregated results {agent_name: {metric: value}}.

    Example
    -------
    >>> results = compare_agents(["linucb", "ucb1", "club"], env="clustering")
    >>> results = compare_agents(["linucb", "club"], env="clustering", tune=True)
    """
    if tune:
        tuned = _tune_single_param(
            agent_names,
            env=env,
            n_steps=n_steps,
            tune_runs=tune_runs,
            tune_grids=tune_grids,
            kwargs=kwargs,
        )
        if tuned:
            agent_params = dict(kwargs.get("agent_params") or {})
            for name, chosen in tuned.items():
                agent_params[name] = {**agent_params.get(name, {}), **chosen}
            kwargs["agent_params"] = agent_params
            print(f"\n[tune] selected hyperparameters (lowest mean regret on {tune_runs} seeds):")
            for name, chosen in tuned.items():
                print(f"  {name:<14s} {chosen}")

    result = run_experiment(
        agents=agent_names,
        env=env,
        n_steps=n_steps,
        n_runs=n_runs,
        **kwargs,
    )

    summary = {}
    for name in agent_names:
        summary[name] = result.get_summary(name)

    print("\n" + generate_summary_table(summary))

    if significance:
        from ..evaluation.statistics import format_significance_table

        sig = result.statistical_comparison("regret", "cumulative_regret")
        print("\n" + format_significance_table(sig))
        if result.config.n_runs < 6:
            print(
                f"[note] n_runs={result.config.n_runs} is small; "
                f"significance has limited power (recommend >=20)."
            )
        summary["_significance"] = sig

    return summary


# =============================================================================
# Ablation study
# =============================================================================


def run_ablation(
    agent_name: str,
    param_name: str,
    param_values: List[Any],
    env: str = "synthetic",
    n_steps: int = 5000,
    n_runs: int = 5,
    **kwargs,
) -> Dict[str, Any]:
    """Run ablation study over hyperparameter values.

    Parameters
    ----------
    agent_name : str
        Name of the agent.
    param_name : str
        Name of the parameter to vary.
    param_values : list
        List of values to test.
    env : str
        Environment name.
    n_steps : int
        Number of steps.
    n_runs : int
        Number of runs per configuration.

    Returns
    -------
    dict
        Results keyed by parameter value.

    Example
    -------
    >>> results = run_ablation(
    ...     "linucb", "alpha", [0.1, 0.5, 1.0, 2.0],
    ...     env="clustering", n_steps=5000
    ... )
    """
    all_results = {}

    for value in param_values:
        agent_params = {param_name: value}

        if kwargs.get("verbose", True):
            print(f"\n--- Testing {param_name}={value} ---")

        result = run_experiment(
            agents=[agent_name],
            env=env,
            n_steps=n_steps,
            n_runs=n_runs,
            agent_params={agent_name: agent_params},
            **kwargs,
        )

        summary = result.get_summary(agent_name)
        all_results[str(value)] = summary

    return all_results


# =============================================================================
# Cross-validation
# =============================================================================


def run_cross_validation(
    agent_name: str,
    env: str = "synthetic",
    n_steps: int = 5000,
    n_folds: int = 5,
    seeds: Optional[List[int]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run cross-validation style experiment.

    Parameters
    ----------
    agent_name : str
        Agent to evaluate.
    env : str
        Environment name.
    n_steps : int
        Steps per fold.
    n_folds : int
        Number of folds (seeds).
    seeds : list of int, optional
        Seeds for each fold.

    Returns
    -------
    dict
        Results with fold-wise breakdown.
    """
    if seeds is None:
        seeds = list(range(n_folds))

    result = run_experiment(
        agents=[agent_name],
        env=env,
        n_steps=n_steps,
        seeds=seeds,
        **kwargs,
    )

    return {
        "fold_results": [r.metrics for r in result.get_agent_results(agent_name)],
        "summary": result.get_summary(agent_name),
    }


# =============================================================================
# Legacy benchmark functions
# =============================================================================


def run_benchmark(
    agents: Sequence[str],
    env: str = "clustering",
    n_steps: int = 5000,
    n_arms: int = 25,
    dim: int = 20,
    n_users: int = 50,
    seeds: Sequence[int] = (42,),
    trackers: Sequence[str] = ("regret", "reward", "time"),
    env_params: Optional[Dict] = None,
    agent_overrides: Optional[Dict[str, Dict]] = None,
    save_dir: Optional[str] = None,
    plot: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run multiple agents on the same environment and compare.

    This is the legacy benchmark interface. For new code, prefer
    ``run_experiment`` or ``compare_agents``.

    Parameters
    ----------
    agents : list[str]
        Agent names from the registry.
    seeds : list[int]
        Results are averaged over seeds.
    save_dir : str or None
        If given, save JSON results + plots here.

    Returns
    -------
    dict
        ``{agent_name: averaged_tracker_results}``
    """
    from ..core.types import SingleRunConfig

    all_results: Dict[str, List[Dict]] = {a: [] for a in agents}
    overrides = agent_overrides or {}

    for seed in seeds:
        for agent_name in agents:
            print(f"\n{'=' * 60}")
            print(f"  {agent_name}  (seed={seed})")
            print(f"{'=' * 60}")

            cfg = SingleRunConfig(
                agent=agent_name,
                agent_params=overrides.get(agent_name, {}),
                env=env,
                env_params=env_params or {},
                n_arms=n_arms,
                dim=dim,
                n_users=n_users,
                n_steps=n_steps,
                seed=seed,
                trackers=list(trackers),
            )
            try:
                result = _run_single_legacy(cfg)
                all_results[agent_name].append(result)
            except Exception as e:
                print(f"  [FAIL] {agent_name}: {e}")

    # Average over seeds
    averaged: Dict[str, Dict[str, Any]] = {}
    for agent_name, runs in all_results.items():
        if not runs:
            continue
        averaged[agent_name] = _average_runs(runs)

    print("\n" + summary_table(averaged))

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        _save_json(averaged, out / "benchmark_results.json")
        if plot:
            plot_regret_curves(averaged, save_path=str(out / "regret_curves.png"))
            plot_reward_curves(averaged, save_path=str(out / "reward_curves.png"))

    return averaged


def _run_single_legacy(cfg) -> Dict[str, Any]:
    """Run a single experiment using the legacy SingleRunConfig."""
    from ..core.tracker import BaseTracker
    from ..evaluation.evaluator import Evaluator
    from .registry import Registry

    env_cls = Registry.get_env(cfg.env)
    env_params = dict(cfg.env_params)
    _inject_supported_defaults(
        env_params,
        env_cls,
        {
            "n_arms": cfg.n_arms,
            "dim": cfg.dim,
            "n_tasks": cfg.n_users,
            "n_users": cfg.n_users,
            "seed": cfg.seed,
        },
    )
    env = env_cls(**env_params)
    env.reset()

    agent_cls = Registry.get_agent(cfg.agent)
    agent_params = dict(cfg.agent_params)
    task_count = _read_component_value(env, "n_tasks", "task_count", "n_users")
    if task_count is None:
        task_count = cfg.n_users
    _inject_supported_defaults(
        agent_params,
        agent_cls,
        {
            "n_arms": _read_component_value(env, "n_arms") or cfg.n_arms,
            "dim": _read_component_value(env, "dim") or cfg.dim,
            "n_tasks": int(task_count),
            "n_users": int(task_count),
        },
    )
    agent = agent_cls(**agent_params)

    trackers_list: List[BaseTracker] = []
    for tname in cfg.trackers:
        t_cls = Registry.get_tracker(tname)
        trackers_list.append(t_cls())

    evaluator = Evaluator(env, agent, trackers_list, verbose=True)
    return evaluator.run(cfg.n_steps)


# Keep the old name for run_bandit_benchmark.py backward compat
run_experiment_legacy = _run_single_legacy


# =============================================================================
# YAML config-driven neural bandit benchmark
# =============================================================================


def _load_yaml(config_path: str) -> Dict:
    """Load a YAML config file."""
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_agent_params(algo_cfg: Dict, agent_name: str, dataset_name: str) -> Dict[str, Any]:
    """Merge default + per-dataset hyperparameters for an algorithm."""
    algo = algo_cfg.get(agent_name, {})
    params = dict(algo.get("default", {}))
    per_ds = algo.get("per_dataset", {})
    if dataset_name in per_ds:
        params.update(per_ds[dataset_name])
    return params


def run_neural_bandit_benchmark(
    config_path: Optional[str] = None,
    group: Optional[str] = None,
    dataset: Optional[str] = None,
    agents: Optional[List[str]] = None,
    n_steps: Optional[int] = None,
    n_runs: Optional[int] = None,
    save_dir: Optional[str] = None,
    plot: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run a neural bandit benchmark from YAML config.

    Parameters
    ----------
    config_path : str or None
        Path to ``neural_bandit.yaml``. Defaults to the bundled config.
    group : str or None
        Experiment group from ``experiment_groups`` section.
    dataset : str or None
        Override dataset (ignored if group is set).
    agents : list[str] or None
        Override agent list (ignored if group is set).
    n_steps : int or None
        Override total rounds.
    n_runs : int or None
        Override number of random seeds.
    save_dir : str or None
        Output directory for results and plots.
    plot : bool
        Whether to generate plots.

    Returns
    -------
    dict
        ``{agent_name: averaged_tracker_results}``
    """
    from ..core.types import SingleRunConfig

    if config_path is None:
        config_path = str(Path(__file__).resolve().parents[3] / "configs" / "neural_bandit.yaml")
    cfg = _load_yaml(config_path)

    exp_cfg = cfg.get("experiment", {})
    ds_cfg = cfg.get("datasets", {})
    algo_cfg = cfg.get("algorithms", {})
    groups_cfg = cfg.get("experiment_groups", {})

    if group is not None:
        if group not in groups_cfg:
            raise KeyError(f"Unknown group '{group}'. Available: {list(groups_cfg.keys())}")
        grp = groups_cfg[group]
        dataset = dataset or grp["dataset"]
        agents = agents or grp["agents"]
    if dataset is None:
        dataset = "mnist"
    if agents is None:
        agents = ["neural_ucb"]

    total_steps = n_steps or exp_cfg.get("n_steps", 10000)
    total_runs = n_runs or exp_cfg.get("n_runs", 5)
    seeds = exp_cfg.get("seeds", list(range(total_runs)))[:total_runs]
    trackers_list = exp_cfg.get("trackers", ["regret", "reward", "time"])

    ds_info = ds_cfg.get(dataset, {})
    env_name = ds_info.get("env", "bandit_dataset")
    env_params = ds_info.get("env_params", {"dataset": dataset})
    n_arms = ds_info.get("n_arms", 10)
    dim_val = ds_info.get("dim", 7840)

    print(f"\n{'=' * 70}")
    print("  Neural Bandit Benchmark")
    print(f"  Dataset: {dataset}  (n_arms={n_arms}, dim={dim_val})")
    print(f"  Agents:  {agents}")
    print(f"  T={total_steps}, runs={total_runs}")
    print(f"{'=' * 70}\n")

    all_results: Dict[str, List[Dict]] = {a: [] for a in agents}

    for seed in seeds:
        for agent_name in agents:
            print(f"\n--- {agent_name} (seed={seed}) ---")

            agent_params = _resolve_agent_params(algo_cfg, agent_name, dataset)
            cfg_run = SingleRunConfig(
                agent=agent_name,
                agent_params=agent_params,
                env=env_name,
                env_params=env_params,
                n_arms=n_arms,
                dim=dim_val,
                n_steps=total_steps,
                seed=seed,
                trackers=trackers_list,
            )
            try:
                result = _run_single_legacy(cfg_run)
                all_results[agent_name].append(result)
            except Exception as e:
                print(f"  [FAIL] {agent_name}: {e}")

    averaged: Dict[str, Dict[str, Any]] = {}
    for agent_name, runs in all_results.items():
        if not runs:
            continue
        averaged[agent_name] = _average_runs(runs)

    print("\n" + summary_table(averaged))

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        _save_json(averaged, out / f"{dataset}_results.json")
        if plot:
            plot_regret_curves(averaged, save_path=str(out / f"{dataset}_regret.png"))
            plot_reward_curves(averaged, save_path=str(out / f"{dataset}_reward.png"))

    return averaged


# =============================================================================
# Helpers
# =============================================================================


def _average_runs(runs: List[Dict]) -> Dict:
    """Average metric dicts over multiple seeds."""
    if len(runs) == 1:
        return runs[0]
    merged: Dict[str, Any] = {}
    tracker_names = runs[0].keys()
    for tname in tracker_names:
        summaries = [r[tname] for r in runs if tname in r]
        merged[tname] = _avg_summaries(summaries)
    return merged


def _avg_summaries(summaries: List[Dict]) -> Dict:
    """Average numeric values across summaries, concatenate lists."""
    if not summaries:
        return {}
    out: Dict[str, Any] = {}
    for key in summaries[0]:
        vals = [s[key] for s in summaries if key in s]
        finite = [
            float(value)
            for value in vals
            if isinstance(value, (int, float)) and np.isfinite(value)
        ]
        if finite:
            out[key] = float(np.mean(finite))
        elif all(value is None or isinstance(value, (int, float)) for value in vals):
            out[key] = None
        elif isinstance(vals[0], (list, np.ndarray)):
            arrays = [
                np.asarray(value, dtype=float)
                for value in vals
                if isinstance(value, (list, np.ndarray))
                and len(value) > 0
                and np.all(np.isfinite(value))
            ]
            if not arrays:
                out[key] = []
                continue
            min_len = min(len(a) for a in arrays)
            trimmed = [a[:min_len] for a in arrays]
            out[key] = np.mean(trimmed, axis=0).tolist()
        else:
            out[key] = vals[0]
    return out


def _save_json(data: Dict, path: Path) -> None:
    """Save results dict to JSON (convert numpy types)."""

    class _Encoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, cls=_Encoder, indent=2)
    print(f"[save] Results -> {path}")
