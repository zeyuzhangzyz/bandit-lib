"""Machine-readable evaluation semantics and exogenous-stream fingerprints."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .types import ArmContext

EVALUATION_SPEC_SCHEMA_VERSION = "bandit-evaluation-spec/v1"
STREAM_DIGEST_SCHEMA_VERSION = "bandit-exogenous-stream/v1"

_EVALUATION_TYPES = {
    "simulation",
    "semi_synthetic",
    "direct_replay",
    "unknown",
    "legacy",
}
_REGRET_DEFINITIONS = {"pseudo", "realized", "unavailable", "unknown"}


def json_safe(value: Any) -> Any:
    """Convert protocol metadata to deterministic JSON-compatible values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Mapping):
        return {
            str(key): json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        converted = [json_safe(item) for item in value]
        return sorted(converted, key=lambda item: canonical_json(item))
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "value": str(value),
    }


def canonical_json(value: Any) -> str:
    return json.dumps(
        json_safe(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def stable_sha256(value: Any) -> str:
    """Return a full SHA-256 identifier for a JSON-compatible value."""
    payload = canonical_json(value).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def array_sha256(values: Any) -> str:
    """Hash a numeric array using canonical little-endian float64 encoding."""
    array = np.asarray(values)
    if not np.all(np.isfinite(array)):
        raise ValueError("protocol arrays must contain only finite values")
    normalized = np.array(array, dtype="<f8", order="C", copy=True)
    normalized[normalized == 0.0] = 0.0
    digest = hashlib.sha256()
    _update_digest(digest, canonical_json({"shape": normalized.shape}).encode("utf-8"))
    _update_digest(digest, normalized.tobytes(order="C"))
    return f"sha256:{digest.hexdigest()}"


def _normalized_mapping(value: Any, *, field: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")
    return deepcopy(dict(value))


def normalize_evaluation_spec(
    value: Optional[Mapping[str, Any]],
    *,
    environment_name: str,
    n_arms: Optional[int],
) -> Dict[str, Any]:
    """Validate and fill a compact environment evaluation descriptor."""
    spec = _normalized_mapping(value, field="evaluation spec")
    evaluation_type = str(spec.get("evaluation_type", "unknown")).lower()
    if evaluation_type not in _EVALUATION_TYPES:
        raise ValueError(
            f"evaluation_type must be one of {sorted(_EVALUATION_TYPES)}, "
            f"got {evaluation_type!r}"
        )

    reward = _normalized_mapping(spec.get("reward_spec"), field="reward_spec")
    regret_definition = str(reward.get("regret_definition", "unknown")).lower()
    if regret_definition not in _REGRET_DEFINITIONS:
        raise ValueError(
            f"regret_definition must be one of {sorted(_REGRET_DEFINITIONS)}, "
            f"got {regret_definition!r}"
        )
    reward_spec = {
        "expected_reward_mode": str(reward.get("expected_reward_mode", "unknown")),
        "observed_reward_mode": str(reward.get("observed_reward_mode", "unknown")),
        "feedback_type": str(reward.get("feedback_type", "unknown")),
        "noise_model": str(reward.get("noise_model", "unknown")),
        "noise_scale": json_safe(reward.get("noise_scale")),
        "clipped": (
            None if reward.get("clipped") is None else bool(reward.get("clipped"))
        ),
        "regret_definition": regret_definition,
        "comparator": str(reward.get("comparator", "unknown")),
    }

    candidates = _normalized_mapping(spec.get("candidate_spec"), field="candidate_spec")
    candidate_n_arms = candidates.get("n_arms", n_arms)
    if candidate_n_arms is not None:
        if (
            isinstance(candidate_n_arms, bool)
            or not isinstance(candidate_n_arms, (int, np.integer))
            or int(candidate_n_arms) <= 0
        ):
            raise ValueError("candidate_spec.n_arms must be a positive integer or null")
        candidate_n_arms = int(candidate_n_arms)
    candidate_spec = {
        "policy": str(candidates.get("policy", "unknown")),
        "scope": str(candidates.get("scope", "unknown")),
        "n_arms": candidate_n_arms,
        "replacement": (
            None
            if candidates.get("replacement") is None
            else bool(candidates.get("replacement"))
        ),
        "identity": str(candidates.get("identity", "unknown")),
        "source": str(candidates.get("source", "unknown")),
        "seed_source": str(candidates.get("seed_source", "meta.seeds")),
        "stream_hash_source": str(
            candidates.get(
                "stream_hash_source",
                "meta.stream_digests.per_seed.candidate_sha256",
            )
        ),
    }

    clusters = _normalized_mapping(spec.get("cluster_spec"), field="cluster_spec")
    labels_available = clusters.get("labels_available")
    cluster_spec = {
        "labels_available": (
            None if labels_available is None else bool(labels_available)
        ),
        "label_source": str(clusters.get("label_source", "unknown")),
        "labels_hash_scope": str(clusters.get("labels_hash_scope", "none")),
    }

    return {
        "schema_version": EVALUATION_SPEC_SCHEMA_VERSION,
        "spec_source": str(spec.get("spec_source", "environment_capability")),
        "environment_name": str(environment_name),
        "evaluation_type": evaluation_type,
        "reward_spec": reward_spec,
        "candidate_spec": candidate_spec,
        "cluster_spec": cluster_spec,
    }


def describe_environment_protocol(
    environment: Any,
    *,
    environment_name: str,
    n_arms: Optional[int] = None,
) -> Dict[str, Any]:
    """Read an optional environment capability without expanding the core protocol."""
    getter = getattr(environment, "get_protocol_spec", None)
    if not callable(getter):
        return normalize_evaluation_spec(
            {"spec_source": "unavailable"},
            environment_name=environment_name,
            n_arms=n_arms,
        )
    raw = getter()
    if not isinstance(raw, Mapping):
        raise TypeError("environment get_protocol_spec() must return a mapping")
    return normalize_evaluation_spec(
        raw,
        environment_name=environment_name,
        n_arms=n_arms,
    )


def describe_replay_protocol(source: Any) -> Dict[str, Any]:
    """Describe logged-bandit replay independently of estimator configuration."""
    spec = source.spec
    return normalize_evaluation_spec(
        {
            "spec_source": "logged_stream",
            "evaluation_type": "direct_replay",
            "reward_spec": {
                "expected_reward_mode": (
                    "external_per_action_estimates"
                    if spec.has_reward_estimates
                    else "unavailable"
                ),
                "observed_reward_mode": "logged_action_reward",
                "feedback_type": "logged_bandit",
                "noise_model": "source_defined",
                "noise_scale": None,
                "clipped": None,
                "regret_definition": "unavailable",
                "comparator": "off_policy_value_estimator",
            },
            "candidate_spec": {
                "policy": "replayed_menus",
                "scope": "logged_event",
                "n_arms": spec.max_n_actions,
                "replacement": None,
                "identity": "source_candidate_identity",
                "source": spec.candidate_semantics,
            },
            "cluster_spec": {
                "labels_available": False,
                "label_source": "unavailable",
                "labels_hash_scope": "none",
            },
        },
        environment_name="logged_feedback_stream",
        n_arms=spec.max_n_actions,
    )


def _update_digest(digest: Any, payload: bytes) -> None:
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


class ProtocolStreamDigest:
    """Incrementally fingerprint task arrivals and offered candidate menus."""

    def __init__(self) -> None:
        self._arrival = hashlib.sha256()
        self._candidates = hashlib.sha256()
        _update_digest(self._arrival, f"{STREAM_DIGEST_SCHEMA_VERSION}:arrival".encode())
        _update_digest(
            self._candidates,
            f"{STREAM_DIGEST_SCHEMA_VERSION}:candidates".encode(),
        )
        self._count = 0

    def observe(
        self,
        context: ArmContext,
        *,
        event_id: Any = None,
    ) -> None:
        features = np.asarray(context.features)
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("protocol stream contexts must have shape (n_arms, dim)")
        if not np.all(np.isfinite(features)):
            raise ValueError("protocol stream context features must be finite")

        self._count += 1
        task_id = context.task_id
        arrival = {
            "ordinal": self._count,
            "event_id": event_id,
            "task_id": task_id,
        }
        _update_digest(self._arrival, canonical_json(arrival).encode("utf-8"))

        meta = dict(context.meta or {})
        candidate_ids = meta.get("candidate_ids")
        identity_source = "candidate_ids"
        if candidate_ids is None:
            candidate_ids = meta.get("item_indices")
            identity_source = "item_indices"
        if candidate_ids is None:
            candidate_ids = list(range(features.shape[0]))
            identity_source = "local_positions"
        candidate_header = {
            **arrival,
            "shape": features.shape,
            "candidate_ids": candidate_ids,
            "identity_source": identity_source,
            "candidate_policy": meta.get("candidate_policy"),
            "candidate_scope": meta.get("candidate_scope"),
            "candidate_semantics": meta.get("candidate_semantics"),
        }
        _update_digest(
            self._candidates,
            canonical_json(candidate_header).encode("utf-8"),
        )
        normalized = np.array(features, dtype="<f8", order="C", copy=True)
        normalized[normalized == 0.0] = 0.0
        _update_digest(self._candidates, normalized.tobytes(order="C"))

    def summary(self) -> Dict[str, Any]:
        arrival = f"sha256:{self._arrival.hexdigest()}"
        candidates = f"sha256:{self._candidates.hexdigest()}"
        return {
            "schema_version": STREAM_DIGEST_SCHEMA_VERSION,
            "n_interactions": self._count,
            "arrival_sha256": arrival,
            "candidate_sha256": candidates,
            "combined_sha256": stable_sha256(
                {
                    "schema_version": STREAM_DIGEST_SCHEMA_VERSION,
                    "n_interactions": self._count,
                    "arrival_sha256": arrival,
                    "candidate_sha256": candidates,
                }
            ),
            "scope": "pre_action_task_ids_candidate_ids_and_float64_features",
        }

    def reset(self) -> None:
        self.__init__()


def summarize_paired_streams(
    results: Mapping[str, Mapping[str, Any]],
    *,
    requested_agents: Sequence[str],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Compare per-agent stream fingerprints seed by seed."""
    requested = [str(agent) for agent in requested_agents]
    by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for agent, result in results.items():
        stream = result.get("protocol_stream") if isinstance(result, Mapping) else None
        if not isinstance(stream, Mapping):
            continue
        for record in stream.get("per_seed", []):
            if not isinstance(record, Mapping) or record.get("seed") is None:
                continue
            by_seed.setdefault(int(record["seed"]), {})[str(agent)] = dict(record)

    summaries = []
    observed_mismatch = False
    complete = True
    for seed in seeds:
        agent_records = by_seed.get(int(seed), {})
        complete_seed = set(agent_records) == set(requested)
        complete &= complete_seed
        fields = ("arrival_sha256", "candidate_sha256", "combined_sha256")
        common: Dict[str, Optional[str]] = {}
        consistent = True
        for field in fields:
            values = [record.get(field) for record in agent_records.values()]
            normalized_values = {
                str(value) for value in values if value is not None
            }
            field_consistent = (
                bool(agent_records)
                and all(value is not None for value in values)
                and len(normalized_values) == 1
            )
            if field_consistent:
                common[field] = next(iter(normalized_values))
            else:
                common[field] = None
            consistent &= field_consistent
        cluster_values = [
            record.get("cluster_labels_sha256") for record in agent_records.values()
        ]
        present_cluster_values = [value for value in cluster_values if value is not None]
        if present_cluster_values:
            cluster_consistent = (
                len(present_cluster_values) == len(agent_records)
                and len({str(value) for value in present_cluster_values}) == 1
            )
            common["cluster_labels_sha256"] = (
                str(present_cluster_values[0]) if cluster_consistent else None
            )
            consistent &= cluster_consistent
        else:
            common["cluster_labels_sha256"] = None
        if len(agent_records) >= 2 and not consistent:
            observed_mismatch = True
        summaries.append(
            {
                "seed": int(seed),
                "agents": sorted(agent_records),
                "complete_for_requested_agents": complete_seed,
                "consistent": consistent if agent_records else None,
                **common,
                "agent_digests": {
                    agent: {
                        field: record.get(field)
                        for field in (*fields, "cluster_labels_sha256")
                    }
                    for agent, record in sorted(agent_records.items())
                },
            }
        )

    enough_agents = len(requested) >= 2
    pairing_verified = bool(enough_agents and complete and not observed_mismatch)
    reason = None
    if not enough_agents:
        reason = "requires_at_least_two_agents"
    elif not complete:
        reason = "missing_agent_seed_stream_digest"
    elif observed_mismatch:
        reason = "paired_agent_stream_mismatch"
    return {
        "schema_version": STREAM_DIGEST_SCHEMA_VERSION,
        "pairing_verified": pairing_verified,
        "paired_consistent": (
            None if not enough_agents or not complete else not observed_mismatch
        ),
        "unavailable_reason": reason,
        "per_seed": summaries,
    }


__all__ = [
    "EVALUATION_SPEC_SCHEMA_VERSION",
    "STREAM_DIGEST_SCHEMA_VERSION",
    "ProtocolStreamDigest",
    "array_sha256",
    "describe_environment_protocol",
    "describe_replay_protocol",
    "normalize_evaluation_spec",
    "stable_sha256",
    "summarize_paired_streams",
]
