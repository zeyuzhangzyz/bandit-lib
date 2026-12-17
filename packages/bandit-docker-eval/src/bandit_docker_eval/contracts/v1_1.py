"""Frozen Docker eval v1.1 — uv + NumPy 2 verified contract.

The authoritative frozen artifact is ``bandit-eval:v1.1`` built from
``docker/Dockerfile.v1.1`` (uv-based image, NumPy 2). This module only overrides
defaults and stamps ``contract_version=docker-eval-v1.1`` on reports.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np

from ..config import (
    BenchmarkConfig as _BaseBenchmarkConfig,
)
from ..config import (
    print_preflight,
    validate_config,
)
from ..docker_runner import DockerBenchmark as _BaseDockerBenchmark
from ..runtime import ALL_PERSPECTIVES, numpy_json_default, print_summary
from ..runtime import run_evaluation as _run_evaluation

CONTRACT_VERSION = "docker-eval-v1.1"
IMAGE_TAG = "bandit-eval:v1.1"
DOCKERFILE = "Dockerfile.v1.1"
_UNSUPPORTED_EXTENSION_FIELDS = (
    "task_schedule_name",
    "task_schedule_params",
    "task_schedule_seed",
    "task_set_n_rounds",
    "task_schedule_modules",
    "environment_name",
    "environment_params",
    "environment_modules",
    "decision_barrier",
    "feedback_release",
    "feedback_policy",
    "require_native_batch",
)


def _reject_extension_fields(source: Any) -> None:
    get = (
        source.get
        if isinstance(source, dict)
        else lambda name, default=None: getattr(source, name, default)
    )
    active = [
        name
        for name in _UNSUPPORTED_EXTENSION_FIELDS
        if get(name, None) not in (None, False, {}, [], ())
    ]
    if active:
        raise ValueError(f"docker-eval-v1.1 does not define extension fields: {active}")


def run_evaluation(*args, **kwargs):
    """Shared runtime + v1.1 contract metadata (contract, env manager, numpy version)."""
    mode = kwargs.get("mode", "step")
    if mode == "task_set":
        raise ValueError(
            "docker-eval-v1.1 does not define task-set semantics; use the "
            "current runtime until a v2 contract is published"
        )
    if mode not in {"step", "round"}:
        raise ValueError(
            "docker-eval-v1.1 only defines step/round semantics; use the "
            "current runtime until a v2 contract is published"
        )
    _reject_extension_fields(kwargs)
    report = _run_evaluation(
        *args,
        _reset_agent=False,
        _default_synthetic_seed=None,
        _allow_legacy_immediate=True,
        **kwargs,
    )
    meta = report.setdefault("meta", {})
    meta["contract_version"] = CONTRACT_VERSION
    meta["environment_manager"] = "uv"
    meta["numpy_runtime_version"] = np.__version__
    return report


@dataclass
class BenchmarkConfig(_BaseBenchmarkConfig):
    """Frozen benchmark config with v1.1 defaults."""

    name: str = "benchmark_v1_1"
    output_filename: str = "benchmark_report_v1_1.json"
    docker_image: str = IMAGE_TAG


class DockerBenchmark(_BaseDockerBenchmark):
    """DockerBenchmark pinned to the v1.1 image and Dockerfile."""

    def __init__(self, *args, image: str = IMAGE_TAG, **kwargs):
        _reject_extension_fields(kwargs)
        super().__init__(*args, image=image, **kwargs)
        self._allow_legacy_immediate = True
        if self.mode == "task_set":
            raise ValueError("docker-eval-v1.1 does not define task-set semantics")
        if self.mode not in {"step", "round"}:
            raise ValueError("docker-eval-v1.1 only defines step/round semantics")

    def _dockerfile(self) -> Path:
        pkg_root = Path(__file__).resolve().parents[3]
        return pkg_root / "docker" / DOCKERFILE

    def run(self) -> Dict[str, Any]:
        report = super().run()
        meta = report.setdefault("meta", {})
        meta["contract_version"] = CONTRACT_VERSION
        meta["environment_manager"] = "uv"
        return report

    def run_local(self) -> Dict[str, Any]:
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

        all_reports: Dict[str, Dict] = {}
        round_kwargs: Dict[str, Any] = {"mode": self.mode}
        if self.mode == "round":
            round_kwargs["participation_name"] = self.participation_name
            round_kwargs["participation_params"] = dict(self.participation_params or {})
            round_kwargs["update_at"] = self.update_at

        for dataset in self.datasets:
            print(f"\n[local-eval] Starting evaluation on {dataset}...")
            report = run_evaluation(
                dataset=dataset,
                agents=self.agents,
                n_steps=self.n_steps,
                n_runs=self.n_runs,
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
                "n_arms": self.n_arms,
                "n_users": self.n_users,
                "n_items": self.n_items,
                "dim": self.dim,
                "reward_mode": self.reward_mode,
                "arrival": {
                    "name": self.arrival_name,
                    "params": dict(self.arrival_params or {}),
                },
                "perspectives": self.perspectives,
                "dataset_modules": list(self.dataset_modules),
                "mode": self.mode,
                **self._round_meta_block(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "contract_version": CONTRACT_VERSION,
                "environment_manager": "uv",
            },
            "per_dataset": all_reports,
            "cross_dataset_rankings": self._cross_dataset_rankings(all_reports),
        }


def run_benchmark(config: BenchmarkConfig) -> Dict[str, Any]:
    """Execute a v1.1 benchmark (preflight → per-dataset Docker/local → save)."""
    _reject_extension_fields(config)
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
            participation_modules=config.participation_modules,
        )

        if config.docker_enabled:
            from ..util import docker_available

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
        "contract_version": CONTRACT_VERSION,
        "environment_manager": "uv",
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, default=numpy_json_default, indent=2)

    print(f"\n[benchmark] Report -> {output_path}")
    return final


__all__ = [
    "ALL_PERSPECTIVES",
    "CONTRACT_VERSION",
    "BenchmarkConfig",
    "DockerBenchmark",
    "numpy_json_default",
    "print_summary",
    "run_benchmark",
    "run_evaluation",
]
