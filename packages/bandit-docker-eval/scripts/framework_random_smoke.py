"""Run a reproducible random-policy acceptance matrix for the current arena.

The matrix covers every concrete built-in environment in step, native task-set,
and multi-arrival round modes.  It intentionally uses a non-learning uniform
random policy so the run tests arena plumbing rather than an algorithm.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

from bandit_docker_eval import (
    list_agents,
    list_datasets,
    register_agent,
    register_dataset,
    run_evaluation,
    unregister_agent,
    unregister_dataset,
)
from bandit_docker_eval.data.bandit_datasets import BANDIT_DATASET_TABLE
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.docker_runner import DockerBenchmark

AGENT_NAME = "_framework_uniform_random"
DATASET_NAME = "_framework_smoke_bundle"
BANDIT_DATASET_NAME = "_framework_smoke_sequence"
AGENT_SEED_OFFSET = 1_000_003
ENVIRONMENT_ORDER = (
    "mab",
    "synthetic",
    "clustering",
    "heterogeneous",
    "real_data",
    "bandit_dataset",
)
MODE_ORDER = ("step", "task_set", "round")
PERSPECTIVES = (
    "reward",
    "regret",
    "efficiency",
    "ranking",
    "fairness",
    "diversity",
    "cold_start",
    "cluster_accuracy",
)


class UniformRandomAgent:
    """Seeded uniform random policy with every supported arena fast path."""

    def __init__(self, n_arms: int, dim: int, seed: Optional[int] = None, **_: Any):
        self.n_arms = int(n_arms)
        self.dim = int(dim)
        self._seed = None if seed is None else (int(seed) + AGENT_SEED_OFFSET) % (2**32)
        self._rng = np.random.RandomState(self._seed)
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.RandomState(self._seed)
        self._decisions = 0
        self._updates = 0
        self._select_arm_calls = 0
        self._select_arms_calls = 0
        self._update_calls = 0
        self._update_batch_calls = 0
        self._update_interactions_calls = 0

    def _draw(self, context: Any) -> int:
        n_available = int(np.asarray(context.features).shape[0])
        if n_available <= 0:
            raise ValueError("random policy received an empty candidate set")
        self._decisions += 1
        return int(self._rng.randint(n_available))

    def select_arm(self, context: Any) -> int:
        self._select_arm_calls += 1
        return self._draw(context)

    def select_arms(self, contexts: Sequence[Any]) -> tuple[int, ...]:
        contexts = tuple(contexts)
        self._select_arms_calls += 1
        return tuple(self._draw(context) for context in contexts)

    def update(self, context: Any, action: int, reward: float) -> None:
        del context, action, reward
        self._update_calls += 1
        self._updates += 1

    def update_batch(self, samples: Iterable[tuple[Any, int, float]]) -> None:
        samples = tuple(samples)
        self._update_batch_calls += 1
        self._updates += len(samples)

    def update_interactions(self, interactions: Iterable[Any]) -> None:
        interactions = tuple(interactions)
        self._update_interactions_calls += 1
        self._updates += len(interactions)

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "decisions": self._decisions,
            "updates": self._updates,
            "select_arm_calls": self._select_arm_calls,
            "select_arms_calls": self._select_arms_calls,
            "update_calls": self._update_calls,
            "update_batch_calls": self._update_batch_calls,
            "update_interactions_calls": self._update_interactions_calls,
        }


class TinySequentialBandit:
    """Dependency-free sequential contexts for ``BanditDatasetEnv``."""

    def __init__(self, n_arms: int, dim: int):
        self.n_arm = int(n_arms)
        self.dim = int(dim)
        self._position = 0

    def step(self) -> tuple[np.ndarray, np.ndarray]:
        phase = self._position % self.n_arm
        base = np.arange(self.n_arm * self.dim, dtype=float).reshape(self.n_arm, self.dim)
        context = np.sin((base + 1.0 + self._position) / (self.dim + 1.0))
        context[:, -1] = 1.0
        rewards = np.zeros(self.n_arm, dtype=float)
        rewards[phase] = 1.0
        self._position += 1
        return context, rewards


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    feedback: str
    params: Mapping[str, Any]


@dataclass(frozen=True)
class ModeSpec:
    name: str
    n_steps: int
    kwargs: Mapping[str, Any]


def _normalized_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return values / norms


def build_smoke_bundle(n_users: int, n_items: int, dim: int) -> DataBundle:
    rng = np.random.RandomState(314159)
    n_clusters = min(2, n_users)
    centres = _normalized_rows(rng.uniform(0.2, 1.0, size=(n_clusters, dim)))
    cluster_ids = np.arange(n_users, dtype=int) % n_clusters
    users = _normalized_rows(
        np.maximum(0.01, centres[cluster_ids] + rng.normal(0.0, 0.02, size=(n_users, dim)))
    )
    items = _normalized_rows(rng.uniform(0.05, 1.0, size=(n_items, dim)))
    reward_matrix = 0.05 + 0.9 * np.clip(users @ items.T, 0.0, 1.0)
    interactions = np.asarray(
        [
            (user_id, item_id, reward_matrix[user_id, item_id])
            for user_id in range(n_users)
            for item_id in range(n_items)
        ],
        dtype=float,
    )
    train_mask = np.asarray(
        [int(user_id + item_id) % 2 == 0 for user_id, item_id, _ in interactions],
        dtype=bool,
    )
    return DataBundle(
        user_features=users,
        item_features=items,
        interactions=interactions,
        name="framework_smoke",
        meta={
            "env_type": "clustering",
            "n_clusters": n_clusters,
            "cluster_ids": cluster_ids,
            "centres": centres,
            "reward_matrix": reward_matrix,
            "train_mask": train_mask,
            "source": "generated_in_memory_for_framework_acceptance",
        },
    )


def environment_specs(bundle: DataBundle, n_arms: int) -> tuple[EnvironmentSpec, ...]:
    n_users = bundle.n_users
    means = np.full((n_users, n_arms), 0.2, dtype=float)
    bandit_rewards = np.full((n_users, n_arms), 0.15, dtype=float)
    for user_id in range(n_users):
        means[user_id, user_id % n_arms] = 0.8
        bandit_rewards[user_id, user_id % n_arms] = 0.9

    return (
        EnvironmentSpec(
            "mab",
            "binary (Bernoulli)",
            {
                "reward_distribution": "bernoulli",
                "arm_mean_scope": "per_user",
                "arm_means": means.tolist(),
            },
        ),
        EnvironmentSpec(
            "synthetic",
            "continuous (Gaussian, unclipped)",
            {"theta_scope": "per_user", "noise_std": 0.05},
        ),
        EnvironmentSpec(
            "clustering",
            "binary (Bernoulli)",
            {
                "n_clusters": int(bundle.meta["n_clusters"]),
                "feedback_type": "binary",
                "reward_model": "generalized_linear",
                "reward_link": "sigmoid",
                "noise_scale": 0.05,
            },
        ),
        EnvironmentSpec(
            "heterogeneous",
            "continuous (Gaussian, clipped)",
            {
                "n_user_clusters": min(2, n_users),
                "n_item_clusters": 2,
                "feedback_type": "continuous",
                "noise_model": "gaussian",
                "noise_scale": 0.05,
            },
        ),
        EnvironmentSpec("real_data", "matrix", {"feedback_type": "matrix"}),
        EnvironmentSpec(
            "bandit_dataset",
            "matrix",
            {
                "dataset": BANDIT_DATASET_NAME,
                "reward_matrix": bandit_rewards.tolist(),
            },
        ),
    )


def mode_specs(args: argparse.Namespace) -> tuple[ModeSpec, ...]:
    return (
        ModeSpec("step", args.step_horizon, {}),
        ModeSpec(
            "task_set",
            args.task_rounds,
            {
                "task_schedule_name": "all_tasks",
                "task_set_n_rounds": args.task_rounds,
                "decision_barrier": "task_set",
                "feedback_release": "task_set_end",
                "require_native_batch": True,
            },
        ),
        ModeSpec(
            "round",
            args.round_horizon,
            {
                "participation_name": "bernoulli_uniform",
                "participation_params": {"p": args.round_participation_probability},
                "feedback_policy": {
                    "delivery": {"kind": "periodic", "period": args.delivery_period},
                    "observation": "all",
                },
            },
        ),
    )


def _summary_value(data: Mapping[str, Any], *path: str) -> Any:
    value: Any = data
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    if isinstance(value, Mapping) and "mean" in value:
        return value.get("mean")
    return value


def _finite_json(value: Any, path: str = "root") -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _finite_json(nested, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _finite_json(nested, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise AssertionError(f"non-finite JSON number at {path}: {value!r}")


def _diagnostic_mean(result: Mapping[str, Any], key: str) -> float:
    value = _summary_value(result, "agent_diagnostics", key)
    if value is None:
        raise AssertionError(f"missing random-agent diagnostic: {key}")
    return float(value)


def validate_report(
    report: Mapping[str, Any], environment: EnvironmentSpec, mode: ModeSpec, n_runs: int
) -> tuple[float, Dict[str, Any]]:
    _finite_json(report)
    if report.get("failures"):
        raise AssertionError(f"seed failures: {report['failures']}")
    meta = report["meta"]
    if int(meta["n_runs"]) != n_runs:
        raise AssertionError(f"completed {meta['n_runs']} of {n_runs} requested runs")
    result = report["results"][AGENT_NAME]
    missing = set(PERSPECTIVES) - set(result.get("perspectives", {}))
    if missing:
        raise AssertionError(f"missing perspective metrics: {sorted(missing)}")

    decisions = _diagnostic_mean(result, "decisions")
    updates = _diagnostic_mean(result, "updates")
    interactions = float(mode.n_steps)
    mode_meta: Mapping[str, Any] = {}
    if mode.name == "task_set":
        mode_meta = result["task_set_meta"]
        interactions = float(_summary_value(mode_meta, "total_interactions"))
        if mode_meta.get("execution_path") != "native_batch" or mode_meta.get("downgrade") is not False:
            raise AssertionError(f"task-set did not use native batch: {mode_meta}")
        if mode_meta.get("selection_api") != "select_arms":
            raise AssertionError("task-set did not use random agent select_arms")
        if mode_meta.get("feedback_api") != "update_interactions":
            raise AssertionError("task-set did not use random agent update_interactions")
        if _diagnostic_mean(result, "select_arms_calls") <= 0:
            raise AssertionError("task-set batch selection was not called")
    elif mode.name == "round":
        mode_meta = result["round_meta"]
        interactions = float(_summary_value(mode_meta, "total_interactions"))
        observed = float(_summary_value(mode_meta, "feedback_observed"))
        released = float(_summary_value(mode_meta, "feedback_released"))
        pending = float(_summary_value(mode_meta, "feedback_pending_end"))
        if not math.isclose(observed, released + pending, abs_tol=1e-9):
            raise AssertionError("round feedback accounting does not balance")
        if mode_meta.get("execution_path") != "round_multi_arrival":
            raise AssertionError("round evaluator did not report its multi-arrival path")
        if mode_meta.get("selection_api") != "select_arm":
            raise AssertionError("round evaluator did not report scalar selection")
        if mode_meta.get("feedback_api") != "update_batch":
            raise AssertionError("round evaluator did not report batch feedback")
        if _diagnostic_mean(result, "update_batch_calls") <= 0:
            raise AssertionError("round batch feedback was not called")

    if not math.isclose(decisions, interactions, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError(f"decisions={decisions} but interactions={interactions}")
    if mode.name != "round" and not math.isclose(updates, interactions, abs_tol=1e-9):
        raise AssertionError(f"updates={updates} but interactions={interactions}")
    if mode.name == "round" and not math.isclose(updates, released, abs_tol=1e-9):
        raise AssertionError(f"updates={updates} but released feedback={released}")

    ctr = _summary_value(result, "perspectives", "ranking", "ctr")
    binary_feedback = environment.feedback.lower().startswith("binary")
    if binary_feedback != (ctr is not None):
        raise AssertionError(
            f"CTR availability disagrees with feedback={environment.feedback!r}: {ctr!r}"
        )

    return interactions, dict(mode_meta)


def summary_row(
    environment: EnvironmentSpec,
    mode: ModeSpec,
    report_path: Path,
    report: Mapping[str, Any],
    interactions: float,
) -> Dict[str, Any]:
    result = report["results"][AGENT_NAME]
    mode_meta = result.get("task_set_meta", result.get("round_meta", {}))
    return {
        "status": "passed",
        "environment": environment.name,
        "feedback": environment.feedback,
        "mode": mode.name,
        "horizon": mode.n_steps,
        "mean_interactions": interactions,
        "mean_reward": _summary_value(result, "avg_reward"),
        "cumulative_reward": _summary_value(result, "cumulative_reward"),
        "mean_regret": _summary_value(result, "avg_regret"),
        "cumulative_regret": _summary_value(result, "cumulative_regret"),
        "normalized_regret_ratio": _summary_value(
            result, "perspectives", "regret", "normalized_regret_ratio"
        ),
        "hit_rate": _summary_value(result, "perspectives", "ranking", "hit_rate"),
        "ctr": _summary_value(result, "perspectives", "ranking", "ctr"),
        "ndcg_at_1": _summary_value(result, "perspectives", "ranking", "ndcg_at_1"),
        "reward_gini": _summary_value(result, "perspectives", "fairness", "reward_gini"),
        "arm_coverage": _summary_value(result, "perspectives", "diversity", "arm_coverage"),
        "normalized_entropy": _summary_value(
            result, "perspectives", "diversity", "normalized_entropy"
        ),
        "cluster_accuracy_available": bool(
            _summary_value(result, "perspectives", "cluster_accuracy", "final_accuracy")
            is not None
        ),
        "total_seconds": _summary_value(result, "time", "total_seconds_mean"),
        "execution_path": mode_meta.get("execution_path", "scalar"),
        "selection_api": mode_meta.get("selection_api", "select_arm"),
        "feedback_api": mode_meta.get("feedback_api", "update"),
        "mean_feedback_observed": _summary_value(mode_meta, "feedback_observed"),
        "mean_feedback_released": _summary_value(mode_meta, "feedback_released"),
        "mean_feedback_pending_end": _summary_value(mode_meta, "feedback_pending_end"),
        "report": report_path.as_posix(),
        "error": "",
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_summary(output_dir: Path, config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    manifest = {"meta": dict(config), "scenarios": list(rows)}
    _write_json(output_dir / "framework_smoke_summary.json", manifest)

    fields = list(rows[0].keys()) if rows else []
    with (output_dir / "framework_smoke_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Random-policy framework acceptance",
        "",
        f"- Scenarios passed: {sum(row['status'] == 'passed' for row in rows)}/{len(rows)}",
        f"- Environments: {', '.join(ENVIRONMENT_ORDER)}",
        f"- Modes: {', '.join(MODE_ORDER)}",
        f"- Seeds: {config['seeds']}",
        "- Policy: seeded uniform random on an independent deterministic RNG stream; no learning",
        "",
        "| Environment | Feedback | Mode | Status | Interactions | Avg reward | Avg regret | Hit rate | CTR | Report |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        def fmt(key: str) -> str:
            value = row.get(key)
            return "N/A" if value is None or value == "" else f"{float(value):.4f}"

        report = str(row.get("report") or "")
        report_link = f"[JSON]({report})" if report else "N/A"
        lines.append(
            f"| {row['environment']} | {row['feedback']} | {row['mode']} | {row['status']} | "
            f"{fmt('mean_interactions')} | {fmt('mean_reward')} | {fmt('mean_regret')} | "
            f"{fmt('hit_rate')} | {fmt('ctr')} | {report_link} |"
        )
    lines.extend(
        [
            "",
            "Open the monorepo's `docs/web/benchmark.html` and drop "
            "`framework_smoke_summary.json` onto it for the complete connectivity matrix, "
            "or drop any linked `benchmark_report.json` for one scenario's detail view.",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _describe(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "agent": AGENT_NAME,
        "policy": "seeded uniform random; feedback is recorded but never learned from",
        "policy_rng": (
            "independent deterministic stream: "
            f"agent_seed=(evaluation_seed+{AGENT_SEED_OFFSET}) mod 2^32"
        ),
        "environments": list(ENVIRONMENT_ORDER),
        "modes": list(MODE_ORDER),
        "scenario_count": len(ENVIRONMENT_ORDER) * len(MODE_ORDER),
        "seeds": list(range(args.n_runs)),
        "n_users": args.n_users,
        "n_arms": args.n_arms,
        "n_items": args.n_items,
        "dim": args.dim,
        "step_horizon": args.step_horizon,
        "task_rounds": args.task_rounds,
        "round_horizon": args.round_horizon,
        "round_participation_probability": args.round_participation_probability,
        "round_feedback": {
            "delivery": "periodic",
            "period": args.delivery_period,
            "observation": "all",
        },
        "perspectives": list(PERSPECTIVES),
        "output_dir": str(Path(args.output_dir).resolve()),
    }


def run(args: argparse.Namespace) -> int:
    config = _describe(args)
    if args.describe:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return 0

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "framework_smoke_summary.json").exists():
        raise FileExistsError(f"refusing to overwrite completed output: {output_dir}")

    if AGENT_NAME in list_agents() or DATASET_NAME in list_datasets():
        raise RuntimeError("framework smoke registry names are already in use")
    if BANDIT_DATASET_NAME in BANDIT_DATASET_TABLE:
        raise RuntimeError("framework smoke sequential dataset name is already in use")

    bundle = build_smoke_bundle(args.n_users, args.n_items, args.dim)
    register_agent(AGENT_NAME, UniformRandomAgent)
    register_dataset(DATASET_NAME, lambda **_: build_smoke_bundle(args.n_users, args.n_items, args.dim))
    BANDIT_DATASET_TABLE[BANDIT_DATASET_NAME] = lambda **_: TinySequentialBandit(
        args.n_arms, args.dim
    )

    rows: list[Dict[str, Any]] = []
    saver = DockerBenchmark()
    seeds = list(range(args.n_runs))
    try:
        for environment in environment_specs(bundle, args.n_arms):
            for mode in mode_specs(args):
                scenario = f"{environment.name}__{mode.name}"
                relative_report = Path("reports") / scenario / "benchmark_report.json"
                report_path = output_dir / relative_report
                print(f"[{len(rows) + 1:02d}/18] {environment.name:<15} {mode.name:<8}")
                try:
                    report = run_evaluation(
                        dataset=DATASET_NAME,
                        agents=[AGENT_NAME],
                        n_steps=mode.n_steps,
                        n_runs=args.n_runs,
                        seeds=seeds,
                        n_arms=args.n_arms,
                        n_users=args.n_users,
                        n_items=args.n_items,
                        dim=args.dim,
                        perspectives=PERSPECTIVES,
                        mode=mode.name,
                        environment_name=environment.name,
                        environment_params=dict(environment.params),
                        search_preprocessed=False,
                        fallback_data_dir=None,
                        log_to_stderr=True,
                        **dict(mode.kwargs),
                    )
                    saver.save_report(report, str(report_path))
                    loaded = json.loads(report_path.read_text(encoding="utf-8"))
                    interactions, _ = validate_report(
                        loaded, environment, mode, args.n_runs
                    )
                    row = summary_row(environment, mode, relative_report, loaded, interactions)
                except Exception as exc:
                    row = {
                        "status": "failed",
                        "environment": environment.name,
                        "feedback": environment.feedback,
                        "mode": mode.name,
                        "horizon": mode.n_steps,
                        "mean_interactions": None,
                        "mean_reward": None,
                        "cumulative_reward": None,
                        "mean_regret": None,
                        "cumulative_regret": None,
                        "normalized_regret_ratio": None,
                        "hit_rate": None,
                        "ctr": None,
                        "ndcg_at_1": None,
                        "reward_gini": None,
                        "arm_coverage": None,
                        "normalized_entropy": None,
                        "cluster_accuracy_available": False,
                        "total_seconds": None,
                        "execution_path": "",
                        "selection_api": "",
                        "feedback_api": "",
                        "mean_feedback_observed": None,
                        "mean_feedback_released": None,
                        "mean_feedback_pending_end": None,
                        "report": relative_report.as_posix() if report_path.exists() else "",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(f"  FAILED: {row['error']}", file=sys.stderr)
                rows.append(row)
    finally:
        BANDIT_DATASET_TABLE.pop(BANDIT_DATASET_NAME, None)
        unregister_dataset(DATASET_NAME)
        unregister_agent(AGENT_NAME)

    _write_summary(output_dir, config, rows)
    failed = [row for row in rows if row["status"] != "passed"]
    print(f"Completed: {len(rows) - len(failed)}/{len(rows)} scenarios passed")
    return 1 if failed else 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--n-users", type=int, default=4)
    parser.add_argument("--n-arms", type=int, default=4)
    parser.add_argument("--n-items", type=int, default=12)
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--step-horizon", type=int, default=48)
    parser.add_argument("--task-rounds", type=int, default=12)
    parser.add_argument("--round-horizon", type=int, default=24)
    parser.add_argument("--round-participation-probability", type=float, default=0.5)
    parser.add_argument("--delivery-period", type=int, default=4)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args(argv)
    for name in (
        "n_runs",
        "n_users",
        "n_arms",
        "n_items",
        "dim",
        "step_horizon",
        "task_rounds",
        "round_horizon",
        "delivery_period",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.n_arms > args.n_items:
        parser.error("--n-arms must not exceed --n-items")
    if not 0.0 <= args.round_participation_probability <= 1.0:
        parser.error("--round-participation-probability must lie in [0, 1]")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
