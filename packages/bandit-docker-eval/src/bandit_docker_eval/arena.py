"""Versioned Arena identities, report normalization, and Pareto indexing."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ARENA_SCHEMA_VERSION = "bandit-arena/v1"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda x: str(x[0]))
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except (TypeError, ValueError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _json_safe(tolist())
        except (TypeError, ValueError):
            pass
    return str(value)


def _stable_id(prefix: str, payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _full_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _feedback_type(meta: Mapping[str, Any], dataset: Mapping[str, Any]) -> str:
    environment_params = (meta.get("environment") or {}).get("params") or {}
    return str(
        dataset.get("feedback_type")
        or environment_params.get("feedback_type")
        or environment_params.get("reward_distribution")
        or meta.get("reward_mode")
        or "unspecified"
    )


def _setting_spec(meta: Mapping[str, Any]) -> Dict[str, Any]:
    dataset = dict(meta.get("dataset_identity") or {})
    dataset.setdefault("name", meta.get("dataset", "unknown"))
    dataset.setdefault("n_users", meta.get("n_users"))
    dataset.setdefault("n_items", meta.get("n_items"))
    dataset.setdefault("dim", meta.get("dim"))

    mode = str(meta.get("mode", "step"))
    interaction: Dict[str, Any] = {"mode": mode}
    if mode == "round":
        interaction["participation"] = meta.get("participation") or {}
        interaction["feedback"] = meta.get("feedback") or {}
    elif mode == "task_set":
        schedule = dict(meta.get("task_schedule") or {})
        schedule.pop("n_rounds", None)
        interaction["task_schedule"] = schedule
    elif mode == "replay":
        interaction["replay"] = meta.get("replay") or {}
    else:
        interaction["arrival"] = meta.get("arrival") or {}

    environment = dict(meta.get("environment") or {"name": "auto", "params": {}})
    environment.pop("requested_name", None)
    reward = {
        "feedback_type": _feedback_type(meta, dataset),
        "reward_mode": meta.get("reward_mode"),
        "reward_transform": dataset.get("reward_transform"),
    }
    setting = {
        "dataset": dataset,
        "reward": reward,
        "environment": environment,
        "interaction": interaction,
        "candidate_pool": {
            "n_arms": meta.get("n_arms"),
            "dim": dataset.get("dim", meta.get("dim")),
        },
    }
    evaluation_spec = meta.get("evaluation_spec")
    if isinstance(evaluation_spec, Mapping):
        setting.update(
            {
                "evaluation_spec_schema_version": evaluation_spec.get("schema_version"),
                "evaluation_type": evaluation_spec.get("evaluation_type", "unknown"),
                "reward_spec": evaluation_spec.get("reward_spec") or {},
                "candidate_spec": evaluation_spec.get("candidate_spec") or {},
                "cluster_spec": evaluation_spec.get("cluster_spec") or {},
                "semantic_identity_included": True,
            }
        )
    return _json_safe(setting)


def _legacy_semantic_display() -> Dict[str, Any]:
    return {
        "evaluation_type": "legacy",
        "reward_spec": {
            "expected_reward_mode": "unknown",
            "observed_reward_mode": "unknown",
            "regret_definition": "unknown",
            "comparator": "unknown",
        },
        "candidate_spec": {
            "policy": "unknown",
            "scope": "unknown",
            "identity": "unknown",
            "source": "unknown",
        },
        "cluster_spec": {
            "labels_available": None,
            "label_source": "unknown",
            "labels_hash_scope": "none",
        },
        "semantic_identity_included": False,
    }


def _stream_identity(meta: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    stream = meta.get("stream_digests")
    if not isinstance(stream, Mapping):
        return None
    per_seed = []
    for record in stream.get("per_seed", []):
        if not isinstance(record, Mapping) or record.get("seed") is None:
            continue
        per_seed.append(
            {
                "seed": int(record["seed"]),
                "arrival_sha256": record.get("arrival_sha256"),
                "candidate_sha256": record.get("candidate_sha256"),
                "combined_sha256": record.get("combined_sha256"),
            }
        )
    return {
        "schema_version": stream.get("schema_version"),
        "per_seed": sorted(per_seed, key=lambda record: record["seed"]),
    }


def _default_execution() -> Dict[str, Any]:
    omp = os.environ.get("OMP_NUM_THREADS")
    return {
        "mode": os.environ.get("BANDIT_EVAL_EXECUTION_MODE", "local_uncontrolled"),
        "isolation": os.environ.get("BANDIT_EVAL_RUN_ISOLATION", "shared_process"),
        "cpus": _optional_float(os.environ.get("BANDIT_EVAL_CPUS")),
        "memory_limit": os.environ.get("BANDIT_EVAL_MEMORY_LIMIT"),
        "omp_num_threads": _optional_int(omp),
        "image": os.environ.get("BANDIT_EVAL_IMAGE"),
        "image_id": os.environ.get("BANDIT_EVAL_IMAGE_ID"),
        "hardware_id": os.environ.get("BANDIT_EVAL_HARDWARE_ID")
        or f"{platform.system()}-{platform.machine()}-{platform.processor() or 'unknown-cpu'}",
        "efficiency_comparable": os.environ.get("BANDIT_EVAL_EXECUTION_MODE") == "docker",
    }


def _legacy_execution() -> Dict[str, Any]:
    return {
        "mode": "legacy_unknown",
        "isolation": "unknown",
        "cpus": None,
        "memory_limit": None,
        "omp_num_threads": None,
        "image": None,
        "image_id": None,
        "hardware_id": "unknown",
        "efficiency_comparable": False,
    }


def _optional_int(value: Any) -> Optional[int]:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def attach_arena_metadata(
    report: Dict[str, Any],
    *,
    execution: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach deterministic setting and protocol identities to a report."""
    meta = report.setdefault("meta", {})
    has_semantic_spec = isinstance(meta.get("evaluation_spec"), Mapping)
    setting_spec = _setting_spec(meta)
    setting_id = _stable_id("setting", setting_spec)
    setting_identity_basis = copy.deepcopy(setting_spec)
    if not has_semantic_spec:
        setting_spec.update(_legacy_semantic_display())
    resources = {**_default_execution(), **dict(execution or meta.get("execution") or {})}
    meta["execution"] = _json_safe(resources)
    evaluation_identity = {
        "horizon": meta.get("n_steps"),
        "horizon_unit": meta.get("horizon_unit"),
        "n_runs": meta.get("requested_n_runs", meta.get("n_runs")),
        "seeds": list(meta.get("seeds") or []),
        "perspectives": list(meta.get("perspectives") or []),
    }
    implementation_identity = {
        "contract_version": meta.get("contract_version", "current"),
        "arena_revision": meta.get("arena_revision", "source"),
    }
    if meta.get("evaluator_commit"):
        implementation_identity["evaluator_commit"] = meta["evaluator_commit"]
    if meta.get("evaluator_dirty") is not None:
        implementation_identity["evaluator_dirty"] = bool(meta["evaluator_dirty"])
    stream_identity = _stream_identity(meta)
    protocol_spec = _json_safe(
        {
            "setting_id": setting_id,
            "evaluation": evaluation_identity,
            "resources": resources,
            "implementation": implementation_identity,
            **({"stream_identity": stream_identity} if stream_identity is not None else {}),
        }
    )
    protocol_id = _stable_id("protocol", protocol_spec)
    dataset = setting_identity_basis.get("dataset") or {}
    dataset_hash = next(
        (
            dataset.get(key)
            for key in ("snapshot_sha256", "sha256", "source_sha256")
            if dataset.get(key)
        ),
        None,
    )
    provenance = _json_safe(
        {
            "dataset_hash": dataset_hash,
            "config_hash": _full_digest(
                {
                    "setting": setting_identity_basis,
                    "evaluation": evaluation_identity,
                    "implementation": implementation_identity,
                }
            ),
            "evaluator_commit": meta.get("evaluator_commit"),
            "evaluator_dirty": meta.get("evaluator_dirty"),
            "evaluator_revision": meta.get("arena_revision", "source"),
            "image_digest": resources.get("image_id"),
        }
    )
    meta["provenance"] = provenance
    stream_verification = meta.get("stream_digests")
    report["arena"] = {
        "schema_version": ARENA_SCHEMA_VERSION,
        "setting": {"setting_id": setting_id, **setting_spec},
        "protocol": {
            "protocol_id": protocol_id,
            **protocol_spec,
            **(
                {"stream_verification": _json_safe(stream_verification)}
                if isinstance(stream_verification, Mapping)
                else {}
            ),
        },
        "provenance": provenance,
    }
    return report


def _summary(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        mean = value.get("mean")
        if mean is None and isinstance(value.get("value"), Mapping):
            return _summary(value["value"])
        if mean is None:
            return None
        try:
            number = float(mean)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        return {
            "mean": number,
            "std": _finite_or_none(value.get("std")),
            "min": _finite_or_none(value.get("min")),
            "max": _finite_or_none(value.get("max")),
        }
    number = _finite_or_none(value)
    return None if number is None else {"mean": number, "std": None, "min": number, "max": number}


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _named_summary(container: Mapping[str, Any], stem: str) -> Optional[Dict[str, Any]]:
    if isinstance(container.get(stem), Mapping):
        return _summary(container[stem])
    mean = _finite_or_none(container.get(f"{stem}_mean"))
    if mean is None:
        return None
    return {
        "mean": mean,
        "std": _finite_or_none(container.get(f"{stem}_std")),
        "min": _finite_or_none(container.get(f"{stem}_min")),
        "max": _finite_or_none(container.get(f"{stem}_max")),
    }


def _primary_quality(meta: Mapping[str, Any], result: Mapping[str, Any]) -> Dict[str, Any]:
    if meta.get("mode") == "replay" or "off_policy" in result:
        off_policy = result.get("off_policy") or {}
        primary_name = off_policy.get("primary_estimator") or (meta.get("replay") or {}).get(
            "primary_estimator", "replay"
        )
        value = _summary(off_policy.get("primary_value"))
        return {"name": f"off_policy.{primary_name}", "direction": "maximize", "value": value}
    for name, direction in (
        ("avg_regret", "minimize"),
        ("cumulative_regret", "minimize"),
        ("avg_reward", "maximize"),
        ("cumulative_reward", "maximize"),
    ):
        value = _summary(result.get(name))
        if value is not None:
            return {"name": name, "direction": direction, "value": value}
    return {"name": "unavailable", "direction": "maximize", "value": None}


def _efficiency(result: Mapping[str, Any]) -> Dict[str, Any]:
    timing = result.get("time") or {}
    memory = result.get("memory") or {}
    interaction = _named_summary(timing, "interaction_seconds") or _named_summary(
        timing, "total_seconds"
    )
    return {
        "interaction_seconds": interaction,
        "algorithm_end_to_end_seconds": _named_summary(timing, "algorithm_end_to_end_seconds")
        or interaction,
        "agent_init_seconds": _named_summary(timing, "agent_init_seconds"),
        "per_interaction_ms": _named_summary(timing, "per_interaction_ms")
        or _named_summary(timing, "per_step_ms"),
        "peak_rss_mib": _named_summary(memory, "peak_rss_mib"),
        "peak_rss_delta_mib": _named_summary(memory, "peak_rss_delta_mib"),
        "cgroup_peak_mib": _named_summary(memory, "cgroup_peak_mib"),
        "memory_measurement": memory.get("measurement"),
    }


def _record_from_result(
    report: Mapping[str, Any],
    agent: str,
    result: Mapping[str, Any],
    source: str,
) -> Dict[str, Any]:
    meta = report.get("meta") or {}
    arena = report["arena"]
    params = dict((meta.get("agent_params") or {}).get(agent) or {})
    candidate_spec = {"agent": agent, "params": _json_safe(params)}
    candidate_id = _stable_id("candidate", candidate_spec)
    completed = int((meta.get("completed_runs") or {}).get(agent, meta.get("n_runs", 0) or 0))
    requested = int(meta.get("requested_n_runs", meta.get("n_runs", 0) or 0))
    quality = _primary_quality(meta, result)
    efficiency = _efficiency(result)
    timestamp = str(meta.get("timestamp") or "")
    record_basis = {
        "protocol_id": arena["protocol"]["protocol_id"],
        "candidate_id": candidate_id,
        "timestamp": timestamp,
        "quality": quality,
        "efficiency": efficiency,
    }
    return {
        "run_id": _stable_id("run", record_basis),
        "candidate_id": candidate_id,
        "agent": agent,
        "agent_params": _json_safe(params),
        "status": "completed" if requested and completed == requested else "partial",
        "completed_runs": completed,
        "requested_runs": requested,
        "quality": quality,
        "efficiency": efficiency,
        "timestamp": timestamp,
        "source_report": source,
        "failures": copy.deepcopy((report.get("failures") or {}).get(agent) or []),
    }


def _objective_value(point: Mapping[str, Any], path: str) -> Optional[float]:
    value: Any = point
    for key in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return _finite_or_none(value)


def pareto_front(
    points: Sequence[Mapping[str, Any]],
    objectives: Sequence[Tuple[str, str]],
) -> List[str]:
    """Return run IDs not dominated on all finite objectives."""
    valid = [
        point
        for point in points
        if all(_objective_value(point, path) is not None for path, _ in objectives)
    ]
    frontier: List[str] = []
    for point in valid:
        dominated = False
        for other in valid:
            if other is point:
                continue
            no_worse = True
            strictly_better = False
            for path, direction in objectives:
                current = _objective_value(point, path)
                candidate = _objective_value(other, path)
                assert current is not None and candidate is not None
                if direction == "minimize":
                    no_worse &= candidate <= current
                    strictly_better |= candidate < current
                elif direction == "maximize":
                    no_worse &= candidate >= current
                    strictly_better |= candidate > current
                else:
                    raise ValueError(f"unknown objective direction: {direction!r}")
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(str(point["run_id"]))
    return sorted(frontier)


def _report_payloads(payload: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    if isinstance(payload.get("results"), Mapping):
        yield payload
        return
    per_dataset = payload.get("per_dataset")
    if isinstance(per_dataset, Mapping):
        for report in per_dataset.values():
            if isinstance(report, Mapping) and isinstance(report.get("results"), Mapping):
                yield report


def build_arena_index(
    reports: Iterable[Tuple[Mapping[str, Any], str]],
    *,
    existing: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize benchmark reports into logical per-protocol Arenas."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for arena in (existing or {}).get("arenas", []):
        if not isinstance(arena, Mapping) or not arena.get("protocol_id"):
            continue
        grouped[str(arena["protocol_id"])] = {
            "setting_id": arena.get("setting_id"),
            "protocol_id": arena.get("protocol_id"),
            "setting": copy.deepcopy(arena.get("setting") or {}),
            "protocol": copy.deepcopy(arena.get("protocol") or {}),
            "records": copy.deepcopy(arena.get("records") or []),
        }

    for payload, source in reports:
        for raw_report in _report_payloads(payload):
            copied = copy.deepcopy(dict(raw_report))
            raw_execution = (copied.get("meta") or {}).get("execution")
            if not raw_execution:
                raw_execution = (
                    _get_nested(
                        copied,
                        ("arena", "protocol", "resources"),
                    )
                    or _legacy_execution()
                )
            report = attach_arena_metadata(copied, execution=raw_execution)
            arena_meta = report["arena"]
            protocol_id = arena_meta["protocol"]["protocol_id"]
            group = grouped.setdefault(
                protocol_id,
                {
                    "setting_id": arena_meta["setting"]["setting_id"],
                    "protocol_id": protocol_id,
                    "setting": arena_meta["setting"],
                    "protocol": arena_meta["protocol"],
                    "records": [],
                },
            )
            for agent, result in (report.get("results") or {}).items():
                if isinstance(result, Mapping):
                    group["records"].append(_record_from_result(report, str(agent), result, source))

    arenas = []
    for group in grouped.values():
        deduped = {record["run_id"]: record for record in group["records"]}
        records = sorted(
            deduped.values(),
            key=lambda item: (item.get("timestamp", ""), item["run_id"]),
        )
        latest: Dict[str, Dict[str, Any]] = {}
        for record in records:
            latest[record["candidate_id"]] = record
        points = sorted(latest.values(), key=lambda item: (item["agent"], item["candidate_id"]))
        direction = "minimize"
        if points:
            direction = points[0]["quality"].get("direction", "minimize")
        quality_objective = ("quality.value.mean", direction)
        pareto = {
            "quality_time": pareto_front(
                points,
                [quality_objective, ("efficiency.interaction_seconds.mean", "minimize")],
            ),
            "quality_end_to_end": pareto_front(
                points,
                [
                    quality_objective,
                    ("efficiency.algorithm_end_to_end_seconds.mean", "minimize"),
                ],
            ),
            "quality_memory": pareto_front(
                points,
                [quality_objective, ("efficiency.peak_rss_mib.mean", "minimize")],
            ),
            "quality_time_memory": pareto_front(
                points,
                [
                    quality_objective,
                    ("efficiency.interaction_seconds.mean", "minimize"),
                    ("efficiency.peak_rss_mib.mean", "minimize"),
                ],
            ),
        }
        arenas.append(
            {
                **{key: value for key, value in group.items() if key != "records"},
                "primary_metric": (
                    points[0]["quality"]
                    if points
                    else {"name": "unavailable", "direction": "maximize", "value": None}
                ),
                "records": records,
                "points": points,
                "pareto": pareto,
            }
        )
    arenas.sort(
        key=lambda item: (
            str((item.get("setting") or {}).get("dataset", {}).get("name", "")),
            str(item.get("setting_id", "")),
            str(item.get("protocol_id", "")),
        )
    )
    return {
        "schema_version": ARENA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "n_arenas": len(arenas),
            "n_settings": len({arena["setting_id"] for arena in arenas}),
            "n_records": sum(len(arena["records"]) for arena in arenas),
            "n_candidates": sum(len(arena["points"]) for arena in arenas),
        },
        "arenas": arenas,
    }


def _get_nested(value: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _discover_reports(paths: Sequence[str]) -> List[Path]:
    discovered: List[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            discovered.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            discovered.append(path)
        else:
            raise FileNotFoundError(f"report path does not exist: {path}")
    return list(dict.fromkeys(path.resolve() for path in discovered))


def write_arena_index(
    report_paths: Sequence[str],
    output_path: str,
    *,
    merge_existing: bool = True,
) -> Dict[str, Any]:
    output = Path(output_path)
    existing = None
    if merge_existing and output.is_file():
        candidate = json.loads(output.read_text(encoding="utf-8"))
        if candidate.get("schema_version") == ARENA_SCHEMA_VERSION:
            existing = candidate
    payloads: List[Tuple[Mapping[str, Any], str]] = []
    for path in _discover_reports(report_paths):
        if path == output.resolve():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(payload, Mapping):
            payloads.append((payload, str(path)))
    index = build_arena_index(payloads, existing=existing)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return index


__all__ = [
    "ARENA_SCHEMA_VERSION",
    "attach_arena_metadata",
    "build_arena_index",
    "pareto_front",
    "write_arena_index",
]
