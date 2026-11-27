"""Reproducible CPU profile for repeated-arrival event-batch execution."""

from __future__ import annotations

import argparse
import cProfile
import gc
import io
import json
import os
import platform
import pstats
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bandit_lib.agents.classical import LinUCBGlobalAgent
from bandit_lib.agents.clustering import CLUBAgent
from bandit_lib.core.types import (
    ArmContext,
    EventBatch,
    EventObservationBatch,
    StepResult,
)
from bandit_lib.envs.clustering import ClusteringBanditEnv
from bandit_lib.envs.event_schedule import IIDEventSchedule, ScriptedEventBatches
from bandit_lib.evaluation.event_batch_evaluator import EventBatchEvaluator

Builder = Callable[[], Callable[[], dict[str, Any]]]


class _NativeEventEnv:
    """Minimal deterministic environment that isolates evaluator/agent cost."""

    def __init__(self, n_users: int = 50, n_arms: int = 25, dim: int = 20) -> None:
        self.n_users = n_users
        self.n_arms = n_arms
        self.dim = dim
        self.features = np.random.RandomState(7).normal(size=(n_arms, dim))
        self.prepare_calls = 0
        self.resolve_calls = 0

    def reset(self) -> None:
        self.prepare_calls = 0
        self.resolve_calls = 0

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch:
        self.prepare_calls += 1
        contexts = tuple(
            ArmContext(self.features, user_id=int(item.task_id))
            for item in event_batch.occurrences
        )
        return EventObservationBatch(event_batch, contexts, token=self)

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
    ) -> tuple[StepResult, ...]:
        if batch.token is not self:
            raise ValueError("foreign event batch")
        self.resolve_calls += 1
        return tuple(StepResult(float(action == 0), 1.0, 0) for action in actions)


class _ScalarAgentView:
    """Expose only scalar callbacks for a like-for-like dispatch comparison."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def select_arm(self, context: ArmContext) -> int:
        return self.agent.select_arm(context)

    def update(self, context: ArmContext, action: int, reward: float) -> None:
        self.agent.update(context, action, reward)


def _timed(name: str, builder: Builder, repeats: int) -> dict[str, Any]:
    builder()()
    durations = []
    payload: dict[str, Any] = {}
    for _ in range(repeats):
        run = builder()
        gc.collect()
        start = time.perf_counter()
        payload = run()
        durations.append(time.perf_counter() - start)

    memory_run = builder()
    gc.collect()
    tracemalloc.start()
    memory_payload = memory_run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if memory_payload != payload:
        raise AssertionError(f"non-deterministic payload in {name}")
    return {
        "name": name,
        "median_seconds": statistics.median(durations),
        "min_seconds": min(durations),
        "max_seconds": max(durations),
        "python_peak_bytes": peak,
        "payload": payload,
        "repeats": repeats,
    }


def _schedule_builder(count: int) -> Builder:
    def build() -> Callable[[], dict[str, Any]]:
        schedule = IIDEventSchedule(n_tasks=50, arrival_count=count, seed=11)

        def run() -> dict[str, Any]:
            batch = schedule.next_event_batch()
            return {"events": len(batch), "last_event_id": batch.occurrences[-1].event_id}

        return run

    return build


def _coercion_builder(count: int) -> Builder:
    def build() -> Callable[[], dict[str, Any]]:
        batch = IIDEventSchedule(n_tasks=50, arrival_count=count, seed=11).next_event_batch()

        def run() -> dict[str, Any]:
            normalized = EventBatchEvaluator._coerce_event_batch(batch)
            return {
                "events": len(normalized),
                "same_batch_object": normalized is batch,
                "same_first_occurrence": normalized.occurrences[0]
                is batch.occurrences[0],
            }

        return run

    return build


def _algorithm_builder(
    agent_name: str,
    tasks: tuple[int, ...],
    *,
    scalar_api: bool = False,
    pending_aware: bool = False,
    feedback_unit: str = "slot",
    built_in_env: bool = False,
) -> Builder:
    def build() -> Callable[[], dict[str, Any]]:
        if built_in_env:
            env: Any = ClusteringBanditEnv(
                n_arms=25,
                dim=20,
                n_users=50,
                n_clusters=5,
                total_arms=250,
                noise_std=0.0,
                seed=17,
            )
        else:
            env = _NativeEventEnv()
        if agent_name == "club":
            native_agent: Any = CLUBAgent(25, 20, n_users=50)
        elif agent_name == "linucb_global":
            native_agent = LinUCBGlobalAgent(25, 20)
        else:
            raise ValueError(agent_name)
        agent = _ScalarAgentView(native_agent) if scalar_api else native_agent
        evaluator = EventBatchEvaluator(
            env,
            agent,
            ScriptedEventBatches(n_tasks=50, batches=(tasks,)),
            within_batch_policy="pending_aware" if pending_aware else "frozen",
            feedback_trigger={"kind": f"every_{feedback_unit}s", "period": 1},
        )

        def run() -> dict[str, Any]:
            meta = evaluator.run(1)["event_batch_meta"]
            return {
                "events": meta["total_events"],
                "selection_api": meta["selection_api"],
                "feedback_api": meta["feedback_api"],
                "execution_path": meta["execution_path"],
                "pending_end": meta["feedback_pending_end"],
            }

        return run

    return build


def _save_profile(output_dir: Path, name: str, builder: Builder) -> dict[str, Any]:
    run = builder()
    profiler = cProfile.Profile()
    profiler.enable()
    payload = run()
    profiler.disable()
    profile_path = output_dir / f"{name}.prof"
    text_path = output_dir / f"{name}_top.txt"
    profiler.dump_stats(profile_path)
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumtime").print_stats(40)
    text_path.write_text(stream.getvalue(), encoding="utf-8")
    return {"profile": str(profile_path), "top": str(text_path), "payload": payload}


def _git(command: str) -> str:
    return subprocess.check_output(
        ["git", *command.split()], text=True, encoding="utf-8"
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("profile_output/event_batch_efficiency_current"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(23)
    iid_1024 = tuple(int(value) for value in rng.randint(0, 50, size=1024))
    iid_2048 = tuple(int(value) for value in rng.randint(0, 50, size=2048))
    same_user_512 = (0,) * 512
    measurements = [
        _timed("schedule_100k", _schedule_builder(100_000), args.repeats),
        _timed("coerce_native_100k", _coercion_builder(100_000), args.repeats),
        _timed(
            "linucb_frozen_batch_same_user_512",
            _algorithm_builder("linucb_global", same_user_512),
            args.repeats,
        ),
        _timed(
            "linucb_frozen_batch_2048",
            _algorithm_builder("linucb_global", iid_2048),
            args.repeats,
        ),
        _timed(
            "linucb_frozen_scalar_2048",
            _algorithm_builder("linucb_global", iid_2048, scalar_api=True),
            args.repeats,
        ),
        _timed(
            "club_frozen_batch_512",
            _algorithm_builder("club", iid_1024[:512], built_in_env=True),
            args.repeats,
        ),
        _timed(
            "club_frozen_batch_1024",
            _algorithm_builder("club", iid_1024, built_in_env=True),
            args.repeats,
        ),
        _timed(
            "club_frozen_scalar_1024",
            _algorithm_builder(
                "club", iid_1024, scalar_api=True, built_in_env=True
            ),
            args.repeats,
        ),
    ]
    for size in (64, 128, 256, 512, 1024):
        measurements.append(
            _timed(
                f"linucb_pending_event_release_{size}",
                _algorithm_builder(
                    "linucb_global",
                    (0,) * size,
                    pending_aware=True,
                    feedback_unit="event",
                ),
                args.repeats,
            )
        )

    profiles = {
        "club_frozen_batch_1024": _save_profile(
            output_dir,
            "club_frozen_batch_1024",
            _algorithm_builder("club", iid_1024, built_in_env=True),
        ),
        "linucb_pending_event_release_512": _save_profile(
            output_dir,
            "linucb_pending_event_release_512",
            _algorithm_builder(
                "linucb_global",
                (0,) * 512,
                pending_aware=True,
                feedback_unit="event",
            ),
        ),
    }
    full_status = _git("status --short")
    tracked_status = _git("status --short --untracked-files=no")
    output = {
        "provenance": {
            "command": " ".join(sys.argv),
            "git_branch": _git("branch --show-current"),
            "git_commit": _git("rev-parse HEAD"),
            "git_dirty": bool(full_status),
            "git_tracked_dirty": bool(tracked_status),
            "git_untracked_entries": sum(
                line.startswith("??") for line in full_status.splitlines()
            ),
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "timing_scope": "EventBatchEvaluator.run; constructors excluded",
            "memory_scope": "tracemalloc Python allocations; NumPy native buffers excluded",
        },
        "measurements": measurements,
        "profiles": profiles,
    }
    result_path = output_dir / "results.json"
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
