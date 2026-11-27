"""Host-side Docker evaluation orchestrator.

Builds the Docker image, launches isolated evaluation containers for each
dataset/agent/seed configuration, collects JSON results, and produces a unified
comparison report.

The ``run`` method launches containers with CPU / memory / OMP thread caps
for fair comparison. ``run_local`` runs the same ``run_evaluation`` in-process
without the container wrapper — useful for fast iteration.
"""

from __future__ import annotations

import copy
import json
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from .arena import attach_arena_metadata
from .core.protocol import summarize_paired_streams
from .util import find_repo_root


class DockerBenchmark:
    """Orchestrate Docker-based evaluation across datasets and agents.

    Parameters
    ----------
    datasets : list of str
        Datasets to benchmark on (movielens, yelp, synthetic, ...).
    agents : list of str
        Agents to evaluate (resolved against ``bandit_docker_eval.AGENT_REGISTRY``
        inside the container).
    n_steps, n_runs, n_arms, n_users, n_items, dim
        Evaluation hyperparameters (see :mod:`bandit_docker_eval.runtime`).
    perspectives : list of str
        Metric families to compute.
    image : str
        Docker image tag. Frozen contracts pin this to ``bandit-eval:v1`` /
        ``bandit-eval:v1.1``.
    data_dir : str or None
        Host path mounted as ``/data`` inside the container.
    results_dir : str
        Host path for JSON reports.
    timeout : int
        Per-container timeout in seconds.
    cpus, memory, omp_num_threads
        Docker resource caps — the whole point of the fair mode.
    build : bool
        Force rebuild of the Docker image before running.
    build_args : dict or None
        Optional Docker build arguments, e.g. ``PYTHON_BASE_IMAGE`` for using
        a local mirror or pre-pulled base image.
    dockerfile : str or None
        Optional Dockerfile path. Relative paths are resolved from the package
        repository root.
    """

    def __init__(
        self,
        datasets: Optional[List[str]] = None,
        agents: Optional[List[str]] = None,
        n_steps: int = 5000,
        n_runs: int = 5,
        seeds: Optional[List[int]] = None,
        n_arms: int = 10,
        n_users: int = 0,
        n_items: int = 0,
        dim: Optional[int] = None,
        dataset_params: Optional[Dict[str, Any]] = None,
        agent_params: Optional[Dict[str, Dict[str, Any]]] = None,
        perspectives: Optional[List[str]] = None,
        reward_mode: str = "lookup",
        arrival_name: str = "uniform",
        arrival_params: Optional[Dict[str, Any]] = None,
        image: str = "bandit-eval:latest",
        data_dir: Optional[str] = None,
        results_dir: str = "results",
        timeout: int = 3600,
        cpus: float = 2.0,
        memory: str = "4g",
        omp_num_threads: int = 1,
        run_isolation: str = "agent_seed",
        build: bool = False,
        build_args: Optional[Dict[str, str]] = None,
        dockerfile: Optional[str] = None,
        agent_modules: Optional[List[str]] = None,
        module_paths: Optional[List[str]] = None,
        arrival_modules: Optional[List[str]] = None,
        dataset_modules: Optional[List[str]] = None,
        mode: str = "step",
        participation_name: Optional[str] = None,
        participation_params: Optional[Dict[str, Any]] = None,
        update_at: str = "round_end",
        feedback_policy: Optional[Dict[str, Any]] = None,
        participation_modules: Optional[List[str]] = None,
        task_schedule_name: Optional[str] = "sequential",
        task_schedule_params: Optional[Dict[str, Any]] = None,
        task_schedule_seed: Optional[int] = None,
        task_set_n_rounds: Optional[int] = None,
        decision_barrier: str = "task_set",
        feedback_release: str = "task_set_end",
        require_native_batch: bool = False,
        replay_config: Optional[Dict[str, Any]] = None,
        task_schedule_modules: Optional[List[str]] = None,
        environment_name: Optional[str] = None,
        environment_params: Optional[Dict[str, Any]] = None,
        environment_modules: Optional[List[str]] = None,
    ):
        self.datasets = datasets or ["synthetic"]
        self.agents = agents or ["linucb", "ucb1", "egreedy"]
        self.n_steps = n_steps
        self.seeds = list(seeds or [])
        self.n_runs = len(self.seeds) if self.seeds else n_runs
        self.n_arms = n_arms
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self.dataset_params = dict(dataset_params or {})
        self.agent_params = {
            name: dict(params or {}) for name, params in (agent_params or {}).items()
        }
        self.perspectives = perspectives or ["reward", "regret", "efficiency", "ranking"]
        self.reward_mode = reward_mode
        self.arrival_name = str(arrival_name)
        self.arrival_params = dict(arrival_params or {})
        self.image = image
        self.data_dir = data_dir
        self.results_dir = Path(results_dir)
        self.timeout = timeout
        self.cpus = cpus
        self.memory = memory
        self.omp_num_threads = omp_num_threads
        if run_isolation not in {"agent_seed", "dataset"}:
            raise ValueError("run_isolation must be 'agent_seed' or 'dataset'")
        self.run_isolation = run_isolation
        self.build = build
        self.build_args = {str(k): str(v) for k, v in (build_args or {}).items()}
        self.dockerfile = str(dockerfile) if dockerfile else None
        self.agent_modules = list(agent_modules or [])
        self.module_paths = list(module_paths or [])
        self.arrival_modules = list(arrival_modules or [])
        self.dataset_modules = list(dataset_modules or [])
        self.mode = str(mode)
        self.participation_name = participation_name
        self.participation_params = dict(participation_params or {})
        self.update_at = str(update_at)
        self.feedback_policy = dict(feedback_policy or {})
        self._allow_legacy_immediate = False
        self.participation_modules = list(participation_modules or [])
        self.task_schedule_name = task_schedule_name
        self.task_schedule_params = dict(task_schedule_params or {})
        self.task_schedule_seed = task_schedule_seed
        self.task_set_n_rounds = task_set_n_rounds
        if self.task_set_n_rounds is not None and int(self.task_set_n_rounds) <= 0:
            raise ValueError("task_set_n_rounds must be positive")
        self.decision_barrier = str(decision_barrier)
        self.feedback_release = str(feedback_release)
        self.require_native_batch = bool(require_native_batch)
        self.replay_config = dict(replay_config or {})
        self.task_schedule_modules = list(task_schedule_modules or [])
        self.environment_name = environment_name
        self.environment_params = dict(environment_params or {})
        self.environment_modules = list(environment_modules or [])
        self._resolved_image_id: Optional[str] = None

    # ── Image management ────────────────────────────────────────────

    def _image_exists(self) -> bool:
        try:
            r = subprocess.run(
                ["docker", "image", "inspect", self.image],
                capture_output=True,
                timeout=10,
            )
            return r.returncode == 0
        except Exception:
            return False

    def _dockerfile(self) -> Path:
        """Locate ``Dockerfile`` inside this package's ``docker/`` folder."""
        if self.dockerfile:
            path = Path(self.dockerfile).expanduser()
            if not path.is_absolute():
                path = self._build_context() / path
            return path.resolve()
        # __file__ = <repo>/src/bandit_docker_eval/docker_runner.py
        # parents: [0]=bandit_docker_eval, [1]=src, [2]=<repo-root>
        pkg_root = Path(__file__).resolve().parents[2]
        return pkg_root / "docker" / "Dockerfile"

    def _image_id(self) -> Optional[str]:
        try:
            result = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", self.image],
                capture_output=True,
                text=True,
                timeout=10,
            )
            value = result.stdout.strip()
            return value if result.returncode == 0 and value else None
        except Exception:
            return None

    def _build_context(self) -> Path:
        """Build context: the repo root (siblings: docker/, src/)."""
        return find_repo_root(Path(__file__))

    def _build_image(self) -> None:
        context = self._build_context()
        dockerfile = self._dockerfile()

        cmd = [
            "docker",
            "build",
            "--target",
            "runtime",
            "-t",
            self.image,
            "-f",
            str(dockerfile),
        ]
        for key, value in sorted(self.build_args.items()):
            cmd.extend(["--build-arg", f"{key}={value}"])
        cmd.append(str(context))
        print(f"[docker-eval] Building image: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    # ── Runs ───────────────────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """Run the benchmark in Docker mode — fair, resource-capped."""
        if self.build or not self._image_exists():
            print(f"[benchmark] Building Docker image '{self.image}'...")
            self._build_image()
        self._resolved_image_id = self._image_id()

        all_reports: Dict[str, Dict] = {}

        for dataset in self.datasets:
            print(f"\n[docker-eval] Starting evaluation on {dataset}...")
            report = self._run_dataset(dataset)
            if report:
                all_reports[dataset] = report

        return {
            "meta": {
                "datasets": self.datasets,
                "agents": self.agents,
                "n_steps": self.n_steps,
                "n_runs": self.n_runs,
                "n_arms": self.n_arms,
                "n_users": self.n_users,
                "n_items": self.n_items,
                "dim": self.dim,
                "horizon_unit": (
                    "logged_events"
                    if self.mode == "replay"
                    else "logical_rounds"
                    if self.mode in {"round", "task_set"}
                    else "environment_steps"
                ),
                "reward_mode": ("logged_feedback" if self.mode == "replay" else self.reward_mode),
                "arrival": {
                    "name": self.arrival_name,
                    "params": dict(self.arrival_params or {}),
                },
                "environment": (
                    {"name": "logged_feedback_stream", "params": {}}
                    if self.mode == "replay"
                    else {
                        "name": self.environment_name or "auto",
                        "params": dict(self.environment_params or {}),
                    }
                ),
                "perspectives": self.perspectives,
                "docker_image": self.image,
                "docker_build_args": dict(self.build_args),
                "dockerfile": str(self._dockerfile()),
                "docker_limits": {
                    "cpus": self.cpus,
                    "memory": self.memory,
                    "omp_num_threads": self.omp_num_threads,
                },
                "run_isolation": self.run_isolation,
                "module_paths": list(self.module_paths),
                "dataset_modules": list(self.dataset_modules),
                "mode": self.mode,
                **self._round_meta_block(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "per_dataset": all_reports,
            "cross_dataset_rankings": self._cross_dataset_rankings(all_reports),
        }

    def _round_meta_block(self) -> Dict[str, Any]:
        if self.mode == "round":
            from .metrics.round_evaluator import FeedbackPolicy

            return {
                "participation": {
                    "name": self.participation_name,
                    "params": dict(self.participation_params or {}),
                    "update_at": self.update_at,
                },
                "feedback": FeedbackPolicy.from_config(
                    self.feedback_policy or None,
                    legacy_update_at=self.update_at,
                    allow_legacy_immediate=self._allow_legacy_immediate,
                ).to_dict(),
            }
        if self.mode == "task_set":
            from .core.feedback import FeedbackPolicy

            return {
                "task_schedule": {
                    "name": self.task_schedule_name,
                    "seed": self.task_schedule_seed,
                    "params": dict(self.task_schedule_params or {}),
                    "n_rounds": self.task_set_n_rounds or self.n_steps,
                    "decision_barrier": self.decision_barrier,
                    "feedback_release": self.feedback_release,
                    "feedback": FeedbackPolicy.from_config(
                        self.feedback_policy or None,
                        legacy_feedback_release=self.feedback_release,
                        allow_event=True,
                    ).to_dict(),
                    "require_native_batch": self.require_native_batch,
                }
            }
        if self.mode == "replay":
            return {"replay": dict(self.replay_config)}
        return {}

    def run_local(self) -> Dict[str, Any]:
        """Run the same benchmark in-process — no containers, no resource caps.

        Same output schema as :meth:`run`. Use this for quick iteration while
        developing algorithms; switch back to ``run()`` for reportable numbers.
        """
        from .local_runner import run_evaluation

        self._prepare_local_module_paths()

        if self.agent_modules:
            import importlib

            for mod in self.agent_modules:
                importlib.import_module(mod)

        if self.arrival_modules:
            import importlib

            for mod in self.arrival_modules:
                importlib.import_module(mod)

        if self.dataset_modules:
            import importlib

            for mod in self.dataset_modules:
                importlib.import_module(mod)

        if self.participation_modules:
            import importlib

            for mod in self.participation_modules:
                importlib.import_module(mod)

        if self.task_schedule_modules or self.environment_modules:
            import importlib

            for mod in self.task_schedule_modules + self.environment_modules:
                importlib.import_module(mod)

        all_reports: Dict[str, Dict] = {}

        round_kwargs: Dict[str, Any] = {"mode": self.mode}
        if self.mode == "round":
            round_kwargs["participation_name"] = self.participation_name
            round_kwargs["participation_params"] = dict(self.participation_params or {})
            round_kwargs["update_at"] = self.update_at
            round_kwargs["feedback_policy"] = dict(self.feedback_policy) or None
        elif self.mode == "task_set":
            round_kwargs["task_schedule_name"] = self.task_schedule_name
            round_kwargs["task_schedule_params"] = dict(self.task_schedule_params or {})
            round_kwargs["task_schedule_seed"] = self.task_schedule_seed
            round_kwargs["task_set_n_rounds"] = self.task_set_n_rounds
            round_kwargs["decision_barrier"] = self.decision_barrier
            round_kwargs["feedback_release"] = self.feedback_release
            round_kwargs["feedback_policy"] = dict(self.feedback_policy) or None
            round_kwargs["require_native_batch"] = self.require_native_batch
        elif self.mode == "replay":
            round_kwargs["replay_config"] = dict(self.replay_config)
        round_kwargs["environment_name"] = self.environment_name
        round_kwargs["environment_params"] = dict(self.environment_params or {})

        for dataset in self.datasets:
            print(f"\n[local-eval] Starting evaluation on {dataset}...")
            report = run_evaluation(
                dataset=dataset,
                agents=self.agents,
                n_steps=self.n_steps,
                n_runs=self.n_runs,
                seeds=self.seeds or None,
                n_arms=self.n_arms,
                n_users=self.n_users,
                n_items=self.n_items,
                dim=self.dim,
                data_dir=self.data_dir,
                dataset_params=self.dataset_params,
                agent_params=self.agent_params,
                perspectives=self.perspectives,
                reward_mode=self.reward_mode,
                arrival_name=self.arrival_name,
                arrival_params=self.arrival_params,
                **round_kwargs,
            )
            all_reports[dataset] = report

        return {
            "meta": {
                "datasets": self.datasets,
                "agents": self.agents,
                "n_steps": self.n_steps,
                "n_runs": self.n_runs,
                "seeds": list(self.seeds),
                "n_arms": self.n_arms,
                "n_users": self.n_users,
                "n_items": self.n_items,
                "dim": self.dim,
                "horizon_unit": (
                    "logged_events"
                    if self.mode == "replay"
                    else "logical_rounds"
                    if self.mode in {"round", "task_set"}
                    else "environment_steps"
                ),
                "reward_mode": ("logged_feedback" if self.mode == "replay" else self.reward_mode),
                "arrival": {
                    "name": self.arrival_name,
                    "params": dict(self.arrival_params or {}),
                },
                "environment": (
                    {"name": "logged_feedback_stream", "params": {}}
                    if self.mode == "replay"
                    else {
                        "name": self.environment_name or "auto",
                        "params": dict(self.environment_params or {}),
                    }
                ),
                "perspectives": self.perspectives,
                "module_paths": list(self.module_paths),
                "dataset_modules": list(self.dataset_modules),
                "mode": self.mode,
                **self._round_meta_block(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "per_dataset": all_reports,
            "cross_dataset_rankings": self._cross_dataset_rankings(all_reports),
        }

    def _run_dataset(self, dataset: str) -> Optional[Dict]:
        """Run a dataset with the configured container-isolation granularity."""
        if self.run_isolation == "dataset":
            return self._run_dataset_container(dataset)
        return self._run_dataset_agent_seed(dataset)

    def _execution_metadata(self, isolation: str) -> Dict[str, Any]:
        return {
            "mode": "docker",
            "isolation": isolation,
            "cpus": float(self.cpus),
            "memory_limit": self.memory,
            "omp_num_threads": int(self.omp_num_threads),
            "image": self.image,
            "image_id": self._resolved_image_id,
            "hardware_id": (
                f"{platform.node()}:{platform.system()}:{platform.machine()}:"
                f"{platform.processor() or 'unknown-cpu'}"
            ),
            "efficiency_comparable": isolation == "agent_seed",
        }

    def _run_dataset_agent_seed(self, dataset: str) -> Optional[Dict]:
        """Run every candidate seed in its own resource-capped container."""
        from .runtime import aggregate_runs, compute_rankings

        seeds = list(self.seeds or range(self.n_runs))
        raw_runs: Dict[str, List[Dict[str, Any]]] = {agent: [] for agent in self.agents}
        failures: Dict[str, List[Dict[str, Any]]] = {agent: [] for agent in self.agents}
        first_report: Optional[Mapping[str, Any]] = None
        total_wall = 0.0

        self.results_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".arena-parts-",
            dir=str(self.results_dir.resolve()),
        ) as temporary:
            parts_root = Path(temporary)
            for agent_index, agent in enumerate(self.agents):
                for seed_index, seed in enumerate(seeds):
                    relative = (
                        parts_root / f"agent_{agent_index:04d}_seed_{seed_index:04d}.json"
                    ).relative_to(self.results_dir.resolve())
                    started = time.perf_counter()
                    part = self._run_dataset_container(
                        dataset,
                        agents=[agent],
                        seeds=[seed],
                        output_name=relative.as_posix(),
                        include_run_records=True,
                        execution_isolation="agent_seed",
                    )
                    total_wall += time.perf_counter() - started
                    records = (
                        (part or {}).get("_run_records", {}).get(agent, [])
                        if isinstance(part, Mapping)
                        else []
                    )
                    if records:
                        raw_runs[agent].append(records[0])
                        if first_report is None:
                            first_report = part
                    else:
                        failures[agent].append(
                            {
                                "seed": int(seed),
                                "error_type": "isolated_container_failed",
                                "message": ("container did not return a complete per-seed record"),
                            }
                        )
                    if isinstance(part, Mapping):
                        failures[agent].extend(
                            copy.deepcopy((part.get("failures") or {}).get(agent) or [])
                        )

        if first_report is None:
            return None

        aggregate_horizon = (
            self.task_set_n_rounds or self.n_steps if self.mode == "task_set" else self.n_steps
        )
        results = {
            agent: aggregate_runs(runs, self.perspectives, aggregate_horizon)
            for agent, runs in raw_runs.items()
            if runs
        }
        completed = {agent: len(runs) for agent, runs in raw_runs.items()}
        failed = {agent: max(0, len(seeds) - completed[agent]) for agent in self.agents}
        meta = copy.deepcopy(dict(first_report.get("meta") or {}))
        meta.update(
            {
                "agents": list(self.agents),
                "agent_params": copy.deepcopy(self.agent_params),
                "seeds": seeds,
                "n_runs": min(completed.values(), default=0),
                "requested_n_runs": len(seeds),
                "completed_runs": completed,
                "failed_runs": failed,
                "total_wall_time_seconds": total_wall,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "execution": self._execution_metadata("agent_seed"),
            }
        )
        evaluation_specs = [
            run.get("evaluation_spec")
            for runs in raw_runs.values()
            for run in runs
            if isinstance(run.get("evaluation_spec"), Mapping)
        ]
        if evaluation_specs:
            if any(spec != evaluation_specs[0] for spec in evaluation_specs[1:]):
                raise ValueError(
                    "isolated successful runs disagree on machine-readable evaluation semantics"
                )
            meta["evaluation_spec"] = copy.deepcopy(evaluation_specs[0])
        meta["stream_digests"] = summarize_paired_streams(
            results,
            requested_agents=self.agents,
            seeds=seeds,
        )
        report = {
            "meta": meta,
            "results": results,
            "rankings": compute_rankings(results, self.perspectives),
            "failures": {agent: entries for agent, entries in failures.items() if entries},
        }
        attach_arena_metadata(
            report,
            execution=self._execution_metadata("agent_seed"),
        )
        self.save_report(report, str(self.results_dir / f"{dataset}_report.json"))
        return report

    def _run_dataset_container(
        self,
        dataset: str,
        *,
        agents: Optional[List[str]] = None,
        seeds: Optional[List[int]] = None,
        output_name: Optional[str] = None,
        include_run_records: bool = False,
        execution_isolation: str = "dataset",
    ) -> Optional[Dict]:
        """Run one container and collect its JSON report."""
        run_agents = list(agents or self.agents)
        run_seeds = list(self.seeds if seeds is None else seeds)
        run_count = len(run_seeds) if run_seeds else self.n_runs
        output_name = output_name or f"{dataset}_report.json"
        output_relative = Path(output_name)
        if output_relative.is_absolute() or ".." in output_relative.parts:
            raise ValueError("output_name must stay within results_dir")
        cmd = [
            "docker",
            "run",
            "--rm",
            "--cpus",
            str(self.cpus),
            "--memory",
            self.memory,
            "-e",
            f"OMP_NUM_THREADS={self.omp_num_threads}",
        ]
        execution = self._execution_metadata(execution_isolation)
        for key, value in (
            ("BANDIT_EVAL_EXECUTION_MODE", execution["mode"]),
            ("BANDIT_EVAL_RUN_ISOLATION", execution["isolation"]),
            ("BANDIT_EVAL_CPUS", execution["cpus"]),
            ("BANDIT_EVAL_MEMORY_LIMIT", execution["memory_limit"]),
            ("BANDIT_EVAL_IMAGE", execution["image"]),
            ("BANDIT_EVAL_HARDWARE_ID", execution["hardware_id"]),
            (
                "BANDIT_EVAL_ARENA_REVISION",
                execution["image_id"] or execution["image"],
            ),
        ):
            cmd += ["-e", f"{key}={value}"]

        module_mounts = self._module_mounts()
        pythonpath_entries: List[str] = []
        for idx, host_path in enumerate(module_mounts):
            container_path = f"/workspace/module_{idx}"
            cmd += ["-v", f"{host_path}:{container_path}:ro"]
            if (host_path / "src").is_dir():
                pythonpath_entries.append(f"{container_path}/src")
            pythonpath_entries.append(container_path)
        pythonpath_entries.append("/app/python")
        if pythonpath_entries:
            cmd += ["-e", f"PYTHONPATH={':'.join(pythonpath_entries)}"]

        if self.data_dir:
            cmd += ["-v", f"{self.data_dir}:/data:ro"]
        elif dataset in ("movielens", "yelp"):
            default_data = Path("data").resolve()
            if default_data.is_dir():
                cmd += ["-v", f"{default_data}:/data:ro"]

        self.results_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["-v", f"{self.results_dir.resolve()}:/results"]

        output_file = f"/results/{output_relative.as_posix()}"
        cmd += [
            self.image,
            "--dataset",
            dataset,
            "--reward-mode",
            self.reward_mode,
            "--agents",
            *run_agents,
            "--steps",
            str(self.n_steps),
            "--runs",
            str(run_count),
            "--n-arms",
            str(self.n_arms),
            "--n-users",
            str(self.n_users),
            "--n-items",
            str(self.n_items),
            "--dim",
            str(self.dim or 0),
            "--perspectives",
            *self.perspectives,
            "--output",
            output_file,
        ]
        if run_seeds:
            cmd += ["--seeds", *(str(seed) for seed in run_seeds)]
        if include_run_records:
            cmd += ["--include-run-records"]
        if self.data_dir:
            cmd += ["--data-dir", "/data"]
        if self.dataset_params:
            cmd += ["--dataset-params-json", json.dumps(self.dataset_params)]
        selected_agent_params = {
            agent: self.agent_params[agent] for agent in run_agents if agent in self.agent_params
        }
        if selected_agent_params:
            cmd += ["--agent-params-json", json.dumps(selected_agent_params)]
        if self.agent_modules:
            cmd += ["--agent-module", *self.agent_modules]
        if self.arrival_name != "uniform":
            cmd += ["--arrival-name", self.arrival_name]
        if self.arrival_params:
            cmd += ["--arrival-params-json", json.dumps(self.arrival_params)]
        if self.arrival_modules:
            cmd += ["--arrival-module", *self.arrival_modules]
        if self.dataset_modules:
            cmd += ["--dataset-module", *self.dataset_modules]
        if self.mode != "step":
            cmd += ["--mode", self.mode]
        if self.mode == "round":
            if self.participation_name:
                cmd += ["--participation-name", self.participation_name]
            if self.participation_params:
                cmd += ["--participation-params-json", json.dumps(self.participation_params)]
            if self.update_at:
                cmd += ["--update-at", self.update_at]
            if self.feedback_policy:
                cmd += ["--feedback-json", json.dumps(self.feedback_policy)]
        elif self.mode == "task_set":
            if self.task_schedule_name:
                cmd += ["--task-schedule-name", self.task_schedule_name]
            if self.task_schedule_params:
                cmd += [
                    "--task-schedule-params-json",
                    json.dumps(self.task_schedule_params),
                ]
            if self.task_schedule_seed is not None:
                cmd += ["--task-schedule-seed", str(self.task_schedule_seed)]
            if self.task_set_n_rounds is not None:
                cmd += ["--task-set-n-rounds", str(self.task_set_n_rounds)]
            cmd += ["--decision-barrier", self.decision_barrier]
            cmd += ["--feedback-release", self.feedback_release]
            if self.feedback_policy:
                cmd += ["--feedback-json", json.dumps(self.feedback_policy)]
            if self.require_native_batch:
                cmd += ["--require-native-batch"]
        elif self.mode == "replay":
            cmd += ["--replay-config-json", json.dumps(self.replay_config)]
        if self.participation_modules:
            cmd += ["--participation-module", *self.participation_modules]
        if self.task_schedule_modules:
            cmd += ["--task-schedule-module", *self.task_schedule_modules]
        if self.environment_name:
            cmd += ["--environment-name", self.environment_name]
        if self.environment_params:
            cmd += [
                "--environment-params-json",
                json.dumps(self.environment_params),
            ]
        if self.environment_modules:
            cmd += ["--environment-module", *self.environment_modules]

        print(f"[docker-eval] Running: {' '.join(cmd[:10])}...")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            if result.returncode != 0:
                print(f"[docker-eval] Container error for {dataset}:")
                print(result.stderr)
                return None

            result_file = self.results_dir / output_relative
            if result_file.exists():
                with open(result_file, "r") as f:
                    return json.load(f)

            if result.stdout.strip():
                return json.loads(result.stdout)

            return None

        except subprocess.TimeoutExpired:
            print(f"[docker-eval] Timeout ({self.timeout}s) for {dataset}")
            return None
        except Exception as e:
            print(f"[docker-eval] Error running {dataset}: {e}")
            return None

    def _cross_dataset_rankings(self, all_reports: Dict[str, Dict]) -> Dict[str, List[Dict]]:
        if not all_reports:
            return {}

        agent_scores: Dict[str, Dict[str, List[float]]] = {}
        for report in all_reports.values():
            for agent, metrics in report.get("results", {}).items():
                s = agent_scores.setdefault(agent, {"rew": [], "reg": [], "ope": [], "time": []})
                if "cumulative_reward" in metrics:
                    s["rew"].append(metrics["cumulative_reward"].get("mean", 0))
                if "cumulative_regret" in metrics:
                    s["reg"].append(metrics["cumulative_regret"].get("mean", 0))
                primary = metrics.get("off_policy", {}).get("primary_value")
                if isinstance(primary, dict) and primary.get("mean") is not None:
                    s["ope"].append(primary["mean"])
                s["time"].append(metrics.get("time", {}).get("total_seconds_mean", 0))

        def _rank(key, reverse):
            items = [(a, float(np.mean(v[key]))) for a, v in agent_scores.items() if v[key]]
            items.sort(key=lambda x: x[1], reverse=reverse)
            return [
                {"rank": i + 1, "agent": a, "score": round(sc, 4)}
                for i, (a, sc) in enumerate(items)
            ]

        rankings: Dict[str, List] = {}
        if any(values["ope"] for values in agent_scores.values()):
            rankings["overall_off_policy"] = _rank("ope", True)
        if "reward" in self.perspectives:
            rankings["overall_reward"] = _rank("rew", True)
        if "regret" in self.perspectives:
            rankings["overall_regret"] = _rank("reg", False)
        if "efficiency" in self.perspectives:
            rankings["overall_efficiency"] = _rank("time", False)
        return rankings

    def save_report(self, report: Dict, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        class _Enc(json.JSONEncoder):
            def default(self, o):
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, np.ndarray):
                    return o.tolist()
                return super().default(o)

        with open(p, "w", encoding="utf-8") as f:
            json.dump(report, f, cls=_Enc, indent=2)
        print(f"[docker-eval] Report saved to {p}")

    def _module_mounts(self) -> List[Path]:
        """Host directories mounted read-only so custom modules are importable.

        If users pass ``--agent-module`` / ``--participation-module`` without an
        explicit module path, mount the current working directory. That covers
        the common editable-library workflow:

        ``python -m my_pkg`` locally, then ``--agent-module my_pkg.agents`` in
        Docker without rebuilding the image.
        """
        raw_paths = list(self.module_paths)
        if not raw_paths and (
            self.agent_modules
            or self.arrival_modules
            or self.dataset_modules
            or self.participation_modules
            or self.task_schedule_modules
            or self.environment_modules
        ):
            raw_paths.append(str(Path.cwd()))

        mounts: List[Path] = []
        seen = set()
        for raw in raw_paths:
            path = Path(raw).expanduser().resolve()
            key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            if not path.exists():
                raise FileNotFoundError(f"module path does not exist: {path}")
            if not path.is_dir():
                raise NotADirectoryError(f"module path must be a directory: {path}")
            mounts.append(path)
        return mounts

    def _prepare_local_module_paths(self) -> None:
        """Mirror Docker module path behavior for local-mode imports."""
        for path in reversed(self._module_mounts()):
            candidates = [path]
            src = path / "src"
            if src.is_dir():
                candidates.append(src)
            for candidate in candidates:
                text = str(candidate)
                if text not in sys.path:
                    sys.path.insert(0, text)

    def print_summary(self, report: Dict) -> None:
        meta = report["meta"]
        perspectives = meta.get("perspectives", [])
        print(f"\n{'=' * 70}")
        print("  Docker Benchmark Report")
        print(f"  Datasets: {', '.join(meta['datasets'])}")
        print(f"  Agents: {', '.join(meta['agents'])}")
        print(f"  T={meta['n_steps']}, Runs={meta['n_runs']}, Arms={meta.get('n_arms', '?')}")
        print(f"  Perspectives: {', '.join(perspectives)}")
        print(f"{'=' * 70}")

        for dataset, ds_report in report.get("per_dataset", {}).items():
            print(f"\n\n{'=' * 50}")
            print(f"  Dataset: {dataset}")
            print(f"{'=' * 50}")

            results = ds_report.get("results", {})
            if not results:
                continue

            has_ranking = "ranking" in perspectives
            header = f"  {'Agent':<15} {'Cum.Reward':>12} {'Cum.Regret':>12} {'Time(s)':>10}"
            if has_ranking:
                header += f" {'HitRate':>10} {'CTR':>8}"
            print(f"\n{header}")
            print(f"  {'-' * (len(header) - 2)}")
            for name in sorted(results.keys()):
                res = results[name]
                rew = res.get("cumulative_reward", {}).get("mean", 0)
                reg = res.get("cumulative_regret", {}).get("mean", 0)
                t = res.get("time", {}).get("total_seconds_mean", 0)
                line = f"  {name:<15} {rew:>12.1f} {reg:>12.1f} {t:>10.2f}"
                if has_ranking:
                    hr = (
                        res.get("perspectives", {})
                        .get("ranking", {})
                        .get("hit_rate", {})
                        .get("mean", 0)
                    )
                    ctr = (
                        res.get("perspectives", {}).get("ranking", {}).get("ctr", {}).get("mean", 0)
                    )
                    ctr_text = f"{ctr:>8.4f}" if ctr is not None else f"{'N/A':>8}"
                    line += f" {hr:>10.4f} {ctr_text}"
                print(line)

            if "fairness" in perspectives:
                print(f"\n  {'Agent':<15} {'UserGini':>10} {'ItemGini':>10} {'Bottom10%':>12}")
                print(f"  {'-' * 47}")
                for name in sorted(results.keys()):
                    fp = results[name].get("perspectives", {}).get("fairness", {})
                    ug = fp.get("reward_gini", {}).get("mean", 0)
                    ig = fp.get("exposure_gini", {}).get("mean", 0)
                    b10 = fp.get("bottom_10_pct_reward", {}).get("mean", 0)
                    print(f"  {name:<15} {ug:>10.4f} {ig:>10.4f} {b10:>12.1f}")

            if "diversity" in perspectives:
                print(f"\n  {'Agent':<15} {'Coverage':>10} {'Entropy':>10} {'ILD':>8}")
                print(f"  {'-' * 43}")
                for name in sorted(results.keys()):
                    dp = results[name].get("perspectives", {}).get("diversity", {})
                    cov = dp.get("arm_coverage", {}).get("mean", 0)
                    ent = dp.get("normalized_entropy", {}).get("mean", 0)
                    ild = dp.get("ild", {}).get("mean", 0)
                    print(f"  {name:<15} {cov:>10.0f} {ent:>10.4f} {ild:>8.4f}")

            ds_rankings = ds_report.get("rankings", {})
            if ds_rankings:
                print("\n  Rankings:")
                for rname, ranking in ds_rankings.items():
                    top3 = ranking[:3]
                    agents_str = ", ".join(f"#{e['rank']}{e['agent']}" for e in top3)
                    print(f"    {rname:<25} {agents_str}")

        cross = report.get("cross_dataset_rankings", {})
        if cross:
            print(f"\n\n{'=' * 50}")
            print("  Cross-Dataset Rankings (averaged)")
            print(f"{'=' * 50}")
            for ranking_name, entries in cross.items():
                print(f"\n  {ranking_name}:")
                for entry in entries:
                    print(f"    #{entry['rank']} {entry['agent']}")
