from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from bandit_docker_eval.arena import (
    ARENA_SCHEMA_VERSION,
    attach_arena_metadata,
    build_arena_index,
    pareto_front,
    write_arena_index,
)
from bandit_docker_eval.config import BenchmarkConfig, validate_config
from bandit_docker_eval.docker_runner import DockerBenchmark
from bandit_docker_eval.memory import ProcessMemorySampler, current_rss_bytes
from bandit_docker_eval.runtime import run_evaluation


def _report(*, reward_mode: str = "continuous", peak_mib: float | None = 64.0):
    memory = {}
    if peak_mib is not None:
        memory = {
            "peak_rss_mib_mean": peak_mib,
            "peak_rss_delta_mib_mean": peak_mib / 4,
            "measurement": "test",
        }
    return {
        "meta": {
            "dataset": "synthetic",
            "dataset_identity": {
                "name": "synthetic",
                "n_users": 8,
                "n_items": 20,
                "dim": 4,
                "feedback_type": reward_mode,
            },
            "mode": "task_set",
            "n_steps": 100,
            "horizon_unit": "logical_rounds",
            "n_runs": 2,
            "requested_n_runs": 2,
            "seeds": [3, 7],
            "n_arms": 5,
            "n_users": 8,
            "n_items": 20,
            "dim": 4,
            "reward_mode": reward_mode,
            "environment": {
                "name": "synthetic_linear",
                "params": {"feedback_type": reward_mode},
            },
            "task_schedule": {
                "name": "bernoulli_uniform",
                "params": {"p": 0.25},
                "n_rounds": 100,
                "decision_barrier": "task_set",
                "feedback_release": "task_set_end",
            },
            "perspectives": ["reward", "regret", "efficiency"],
            "completed_runs": {"linucb": 2},
            "agent_params": {"linucb": {"alpha": 1.0}},
            "timestamp": "2026-08-04T00:00:00+00:00",
            "arena_revision": "test",
        },
        "results": {
            "linucb": {
                "avg_regret": {"mean": 0.1, "std": 0.01},
                "time": {
                    "interaction_seconds_mean": 2.0,
                    "algorithm_end_to_end_seconds_mean": 2.1,
                    "per_interaction_ms_mean": 0.5,
                },
                "memory": memory,
            }
        },
        "rankings": {},
        "failures": {},
    }


def _docker_execution(**overrides):
    return {
        "mode": "docker",
        "isolation": "agent_seed",
        "cpus": 2.0,
        "memory_limit": "4g",
        "omp_num_threads": 1,
        "image": "bandit-eval:test",
        "image_id": "sha256:test",
        "hardware_id": "test-host",
        "efficiency_comparable": True,
        **overrides,
    }


def test_arena_ids_separate_setting_protocol_and_run_identity():
    base = attach_arena_metadata(_report(), execution=_docker_execution())
    repeated = copy.deepcopy(base)
    repeated["meta"]["timestamp"] = "2026-08-05T00:00:00+00:00"
    repeated["results"]["linucb"]["avg_regret"]["mean"] = 0.08
    attach_arena_metadata(repeated, execution=_docker_execution())

    assert repeated["arena"]["setting"]["setting_id"] == base["arena"]["setting"]["setting_id"]
    assert repeated["arena"]["protocol"]["protocol_id"] == base["arena"]["protocol"]["protocol_id"]

    binary = attach_arena_metadata(_report(reward_mode="binary"), execution=_docker_execution())
    assert binary["arena"]["setting"]["setting_id"] != base["arena"]["setting"]["setting_id"]

    different_cpu = attach_arena_metadata(_report(), execution=_docker_execution(cpus=4.0))
    assert different_cpu["arena"]["setting"]["setting_id"] == base["arena"]["setting"]["setting_id"]
    assert (
        different_cpu["arena"]["protocol"]["protocol_id"]
        != base["arena"]["protocol"]["protocol_id"]
    )


def test_pareto_front_handles_three_objectives_and_missing_memory():
    points = [
        {
            "run_id": "fast",
            "quality": {"value": {"mean": 0.2}},
            "efficiency": {
                "interaction_seconds": {"mean": 1.0},
                "peak_rss_mib": {"mean": 100.0},
            },
        },
        {
            "run_id": "balanced",
            "quality": {"value": {"mean": 0.1}},
            "efficiency": {
                "interaction_seconds": {"mean": 2.0},
                "peak_rss_mib": {"mean": 50.0},
            },
        },
        {
            "run_id": "dominated",
            "quality": {"value": {"mean": 0.3}},
            "efficiency": {
                "interaction_seconds": {"mean": 3.0},
                "peak_rss_mib": {"mean": 120.0},
            },
        },
        {
            "run_id": "legacy",
            "quality": {"value": {"mean": 0.05}},
            "efficiency": {"interaction_seconds": {"mean": 1.5}},
        },
    ]
    objectives = [
        ("quality.value.mean", "minimize"),
        ("efficiency.interaction_seconds.mean", "minimize"),
        ("efficiency.peak_rss_mib.mean", "minimize"),
    ]
    assert pareto_front(points, objectives) == ["balanced", "fast"]


def test_arena_index_is_path_independent_and_retains_legacy_points():
    payload = _report(peak_mib=None)
    first = build_arena_index([(payload, "/machine-a/report.json")])
    second = build_arena_index([(payload, "/machine-b/copied-report.json")])

    assert first["schema_version"] == ARENA_SCHEMA_VERSION
    first_record = first["arenas"][0]["records"][0]
    second_record = second["arenas"][0]["records"][0]
    assert first_record["run_id"] == second_record["run_id"]
    assert first_record["efficiency"]["peak_rss_mib"] is None
    assert first["arenas"][0]["protocol"]["resources"]["mode"] == "legacy_unknown"
    assert first["arenas"][0]["protocol"]["resources"]["hardware_id"] == "unknown"
    assert first["arenas"][0]["pareto"]["quality_time_memory"] == []


def test_write_arena_index_merges_without_duplicate_runs(tmp_path: Path):
    report_path = tmp_path / "report.json"
    output_path = tmp_path / "arena_index.json"
    report_path.write_text(json.dumps(_report()), encoding="utf-8")

    first = write_arena_index([str(report_path)], str(output_path))
    second = write_arena_index([str(report_path)], str(output_path))

    assert first["summary"]["n_records"] == 1
    assert second["summary"]["n_records"] == 1


def test_process_memory_sampler_reports_finite_rss():
    rss, backend = current_rss_bytes()
    sampler = ProcessMemorySampler(interval_seconds=0.001).start()
    payload = [bytearray(1024 * 1024) for _ in range(2)]
    summary = sampler.stop()

    assert payload
    assert backend != "unavailable"
    assert rss is not None and rss > 0
    assert summary["supported"] is True
    assert summary["peak_rss_mib"] >= summary["baseline_rss_mib"]


def test_runtime_report_contains_arena_timing_and_memory():
    report = run_evaluation(
        dataset="synthetic",
        agents=["ucb1"],
        n_steps=5,
        seeds=[11],
        n_arms=3,
        n_users=2,
        n_items=8,
        dim=20,
        perspectives=["reward", "regret", "efficiency"],
        _include_run_records=True,
        log_to_stderr=False,
    )

    result = report["results"]["ucb1"]
    assert report["arena"]["schema_version"] == ARENA_SCHEMA_VERSION
    assert report["meta"]["dataset_identity"]["name"] == "synthetic"
    assert result["time"]["interaction_seconds_mean"] >= 0
    assert result["time"]["algorithm_end_to_end_seconds_mean"] >= 0
    assert result["memory"]["peak_rss_mib_mean"] > 0
    assert len(report["_run_records"]["ucb1"]) == 1


def test_config_round_trip_and_validation_for_arena_options():
    config = BenchmarkConfig.from_dict(
        {
            "output": {"arena_filename": "leaderboards/arena.json"},
            "docker": {"run_isolation": "dataset"},
        }
    )
    assert config.arena_filename == "leaderboards/arena.json"
    assert config.docker_run_isolation == "dataset"
    assert config.to_dict()["docker"]["run_isolation"] == "dataset"

    config.docker_run_isolation = "process"
    checks = validate_config(config, smoke_test=False)
    assert any(check.name == "docker_run_isolation" and not check.passed for check in checks)

    config.docker_run_isolation = "agent_seed"
    config.arena_filename = config.output_filename
    checks = validate_config(config, smoke_test=False)
    assert any(check.name == "arena_output" and not check.passed for check in checks)


def test_docker_agent_seed_isolation_aggregates_raw_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = DockerBenchmark(
        datasets=["synthetic"],
        agents=["ucb1"],
        seeds=[3, 7],
        n_steps=4,
        n_arms=3,
        n_users=2,
        n_items=8,
        dim=20,
        perspectives=["reward", "regret", "efficiency"],
        results_dir=str(tmp_path),
        run_isolation="agent_seed",
    )
    calls = []

    def fake_container(dataset, **kwargs):
        calls.append((kwargs["agents"], kwargs["seeds"]))
        return run_evaluation(
            dataset=dataset,
            agents=kwargs["agents"],
            n_steps=4,
            seeds=kwargs["seeds"],
            n_arms=3,
            n_users=2,
            n_items=8,
            dim=20,
            perspectives=bench.perspectives,
            _include_run_records=True,
            log_to_stderr=False,
        )

    monkeypatch.setattr(bench, "_run_dataset_container", fake_container)
    report = bench._run_dataset("synthetic")

    assert report is not None
    assert calls == [(["ucb1"], [3]), (["ucb1"], [7])]
    assert report["meta"]["completed_runs"] == {"ucb1": 2}
    assert report["meta"]["execution"]["isolation"] == "agent_seed"
    assert report["meta"]["execution"]["efficiency_comparable"] is True
    assert report["results"]["ucb1"]["memory"]["peak_rss_mib_mean"] > 0
    assert (tmp_path / "synthetic_report.json").is_file()
