"""Profile general task-set dispatch and heterogeneous reward resolution.

This is a deterministic CPU-only micro-profile.  It intentionally uses a
scalar agent so evaluator fallback overhead is visible, while the
heterogeneous case exercises the environment's native batch implementation.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from bandit_lib.core.agent import BaseBanditAgent
from bandit_lib.core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from bandit_lib.envs.clustering import HeterogeneousItemEnv
from bandit_lib.envs.participation import AllTasks
from bandit_lib.evaluation.task_set_evaluator import TaskSetEvaluator


class _ScalarAgent(BaseBanditAgent):
    def __init__(self, n_arms: int, dim: int) -> None:
        super().__init__(n_arms=n_arms, dim=dim)
        self.updates = 0

    def select_arm(self, ctx: ArmContext) -> int:
        return 0

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        self.updates += 1

    def reset(self) -> None:
        self.updates = 0


class _MinimalBatchEnv:
    def __init__(self, n_tasks: int, n_arms: int, dim: int) -> None:
        self.n_tasks = n_tasks
        features = np.ones((n_arms, dim), dtype=np.float64)
        self._contexts = tuple(
            ArmContext(features=features, task_id=task_id) for task_id in range(n_tasks)
        )

    def reset(self) -> None:
        return None

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        contexts = tuple(self._contexts[int(task_id)] for task_id in task_set.task_ids)
        return ObservationBatch(task_set=task_set, contexts=contexts, token=self)

    def resolve_task_set(self, batch: ObservationBatch, actions) -> tuple[StepResult, ...]:
        return tuple(StepResult(reward=1.0, opt_reward=1.0) for _ in actions)


def _run_dispatch(n_tasks: int, n_arms: int, dim: int, rounds: int) -> int:
    agent = _ScalarAgent(n_arms=n_arms, dim=dim)
    evaluator = TaskSetEvaluator(
        _MinimalBatchEnv(n_tasks=n_tasks, n_arms=n_arms, dim=dim),
        agent,
        AllTasks(n_tasks=n_tasks),
    )
    result = evaluator.run(rounds)
    assert agent.updates == n_tasks * rounds
    return int(result["task_set_meta"]["total_interactions"])


def _run_heterogeneous(n_tasks: int, n_arms: int, dim: int, rounds: int) -> int:
    env = HeterogeneousItemEnv(
        n_arms=n_arms,
        dim=dim,
        n_users=n_tasks,
        n_user_clusters=8,
        n_item_clusters=5,
        total_arms=max(4 * n_arms, n_arms + 1),
        noise_std=0.0,
        seed=7,
    )
    evaluator = TaskSetEvaluator(
        env,
        _ScalarAgent(n_arms=n_arms, dim=dim),
        AllTasks(n_tasks=n_tasks),
    )
    result = evaluator.run(rounds)
    return int(result["task_set_meta"]["total_interactions"])


def _measure(fn, repeats: int) -> dict[str, float | list[float]]:
    fn()
    timings = []
    peaks = []
    for _ in range(repeats):
        tracemalloc.start()
        started = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - started)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak / (1024 * 1024))
    return {
        "median_seconds": statistics.median(timings),
        "min_seconds": min(timings),
        "peak_memory_mib_median": statistics.median(peaks),
        "timings_seconds": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tasks", type=int, default=64)
    parser.add_argument("--arms", type=int, default=64)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--dispatch-rounds", type=int, default=200)
    parser.add_argument("--environment-rounds", type=int, default=40)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, encoding="utf-8"
    ).strip()
    git_dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            text=True,
            encoding="utf-8",
        ).strip()
    )

    def dispatch() -> int:
        return _run_dispatch(args.tasks, args.arms, args.dim, args.dispatch_rounds)

    def heterogeneous() -> int:
        return _run_heterogeneous(args.tasks, args.arms, args.dim, args.environment_rounds)

    profile_path = args.output / f"{args.label}.prof"
    profiler = cProfile.Profile()
    profiler.enable()
    dispatch()
    heterogeneous()
    profiler.disable()
    profiler.dump_stats(profile_path)

    text_path = args.output / f"{args.label}_top.txt"
    with text_path.open("w", encoding="utf-8") as stream:
        stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative")
        stats.print_stats(40)

    report = {
        "label": args.label,
        "config": {
            "tasks": args.tasks,
            "arms": args.arms,
            "dim": args.dim,
            "dispatch_rounds": args.dispatch_rounds,
            "environment_rounds": args.environment_rounds,
            "repeats": args.repeats,
            "cpu_only": True,
        },
        "provenance": {
            "command": " ".join(sys.argv),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.node(),
        },
        "dispatch": _measure(dispatch, args.repeats),
        "heterogeneous": _measure(heterogeneous, args.repeats),
        "artifacts": {"profile": str(profile_path), "top": str(text_path)},
    }
    report_path = args.output / f"{args.label}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
