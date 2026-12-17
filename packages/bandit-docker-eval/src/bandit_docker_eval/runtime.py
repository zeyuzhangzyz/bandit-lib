"""Shared benchmark runtime for local and Docker evaluation.

This module is the single execution path for both the ``local`` and ``docker``
modes. Both reach the same ``run_evaluation`` function, so reported metrics are
identical; the modes differ only in the process-isolation wrapper.

All agent / environment / data / metric code referenced here is **vendored**
inside this package (``bandit_docker_eval.{agents,envs,data,core,metrics}``).
The main ``bandit-lib`` package is not a runtime dependency — evaluation
behavior only changes when this package's own source is edited.
"""

from __future__ import annotations

import inspect
import os
import platform
import random
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .arena import attach_arena_metadata
from .core.protocol import (
    STREAM_DIGEST_SCHEMA_VERSION,
    array_sha256,
    describe_environment_protocol,
    describe_replay_protocol,
    normalize_evaluation_spec,
    summarize_paired_streams,
)
from .core.seeding import SEED_DERIVATION_SCHEMA_VERSION, derive_component_seeds
from .core.tracker import (
    ProtocolStreamTracker,
    RegretTracker,
    RewardTracker,
    TimeTracker,
)
from .data.loaders import (
    DataBundle,
    auto_detect_data_dir,
    load_amazon_reviews_2023,
    load_kuairec,
    load_lastfm_2k,
    load_movielens_npy,
    load_preprocessed,
    load_synthetic,
    load_yelp_npy,
)
from .data.logged import (
    InteractionTripletReplayStream,
    TruncatedLoggedBanditStream,
    validate_logged_stream,
)
from .data.transforms import _l2_normalize
from .envs.participation import (
    ParticipationModel,
    create_participation,
    create_task_schedule,
)
from .memory import ProcessMemorySampler
from .metrics.evaluator import Evaluator
from .metrics.perspectives import (
    compute_perspectives,
    create_perspective_trackers,
)
from .metrics.replay_evaluator import ReplayEvaluationConfig, ReplayEvaluator
from .metrics.round_evaluator import (
    UPDATE_AT_IMMEDIATE,
    UPDATE_AT_ROUND_END,
    RoundEvaluator,
)
from .registry import (
    get_agent,
    get_dataset,
    get_environment,
    list_datasets,
)

ALL_PERSPECTIVES = [
    "off_policy",
    "reward",
    "regret",
    "efficiency",
    "ranking",
    "fairness",
    "diversity",
    "cold_start",
    "cluster_accuracy",
]

_DATASET_IDENTITY_KEYS = (
    "dataset",
    "variant",
    "feedback_type",
    "reward_transform",
    "snapshot_schema_version",
    "snapshot_sha256",
    "sha256",
    "source_sha256",
    "requested_user_tier",
    "requested_users",
    "sampling_strategy",
    "sampling_seed",
    "interaction_split",
    "train_ratio",
    "feature_extractor",
    "source_k_core",
    "k_core",
    "category",
    "matrix",
)

_RAW_LOADERS = {
    "movielens": load_movielens_npy,
    "yelp": load_yelp_npy,
    "lastfm": load_lastfm_2k,
    "amazon_reviews_2023": load_amazon_reviews_2023,
    "amazon_2023": load_amazon_reviews_2023,
    "kuairec": load_kuairec,
}


def _declares_parameter(component: Any, name: str, *, include_var_kwargs: bool = False) -> bool:
    """Whether a registered component explicitly declares a structural arg.

    ``include_var_kwargs=True`` also matches components whose constructor
    accepts a bare ``**kwargs`` catch-all, even without an explicit
    ``name`` parameter — used for values (like ``seed``) that are safe to
    pass to any compatible constructor rather than only ones that opted in
    by declaring the exact parameter name.
    """
    param_specs = getattr(component, "param_specs", None)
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
    try:
        signature = inspect.signature(component)
    except (TypeError, ValueError):
        try:
            signature = inspect.signature(component.__init__)
        except (AttributeError, TypeError, ValueError):
            return False
    if name in signature.parameters:
        return True
    specs = getattr(component, "PARAMS", ()) or ()
    if isinstance(specs, dict):
        if name in specs:
            return True
    elif any(getattr(spec, "name", None) == name for spec in specs):
        return True
    return include_var_kwargs and any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _agent_accepts_n_users(agent_cls: type) -> bool:
    """Whether *agent_cls* declares ``n_users`` as a constructor parameter.

    Clustering / sharing agents need ``n_users`` to size their per-user
    state; plain per-arm agents (LinUCB, UCB1, ...) don't. Per
    ``CONTRACTS.md``, agents are pluggable and this arena must not need a
    source change every time bandit-lib (or any other plugin) adds a new
    agent — so instead of hand-listing agent names, ask the class itself.
    ``bandit_lib.agents.AgentAdapter.param_specs()`` is the existing single
    source of truth for an agent's accepted hyperparameters; agents that
    don't expose it (e.g. a plain user-registered class) fall back to
    constructor-signature introspection. Both signals are checked (rather
    than the first one short-circuiting) so a plugin whose ``param_specs()``
    happens not to list ``n_users`` but whose constructor still requires it
    isn't silently starved of the argument.
    """
    return _declares_parameter(agent_cls, "n_users")


VALID_EVAL_MODES = {"step", "round", "task_set", "replay"}
_RUN_SEED_COMPONENTS = (
    "environment",
    "arrival",
    "agent",
    "schedule",
    "replay_source",
)


def _environment_task_ids(env: Any) -> tuple:
    task_ids = getattr(env, "task_ids", None)
    if callable(task_ids):
        task_ids = task_ids()
    if task_ids is not None:
        return tuple(task_ids)

    problem_spec = getattr(env, "problem_spec", None)
    if callable(problem_spec):
        problem_spec = problem_spec()
    if problem_spec is not None:
        if isinstance(problem_spec, dict):
            task_ids = problem_spec.get("task_ids")
            count = problem_spec.get("n_tasks", problem_spec.get("task_count"))
        else:
            task_ids = getattr(problem_spec, "task_ids", None)
            if callable(task_ids):
                task_ids = task_ids()
            count = getattr(problem_spec, "n_tasks", None)
            if count is None:
                count = getattr(problem_spec, "task_count", None)
            if callable(count):
                count = count()
        if task_ids is not None:
            return tuple(task_ids)
        if count is not None:
            return tuple(range(int(count)))
    for name in ("n_tasks", "task_count", "n_users"):
        value = getattr(env, name, None)
        if callable(value):
            value = value()
        if value is not None:
            return tuple(range(int(value)))
    raise ValueError(
        "task-set mode requires the registered environment to expose "
        "task_ids, n_tasks/task_count, or n_users"
    )


def _resolve_environment_name(data: DataBundle, environment_name: Optional[str]) -> str:
    if environment_name and environment_name != "auto":
        return str(environment_name)
    data_name = getattr(data, "name", "")
    data_meta = getattr(data, "meta", {}) or {}
    return (
        "clustering"
        if data_name == "synthetic" or data_meta.get("env_type") == "clustering"
        else "real_data"
    )


def _attach_protocol_to_data(data: Any, evaluation_spec: Mapping[str, Any]) -> None:
    """Expose the active evaluation semantics on an in-memory DataBundle."""
    meta = getattr(data, "meta", None)
    if not isinstance(meta, dict):
        return
    meta.update(
        {
            "evaluation_spec_schema_version": evaluation_spec.get("schema_version"),
            "evaluation_type": evaluation_spec.get("evaluation_type", "unknown"),
            "reward_spec": dict(evaluation_spec.get("reward_spec") or {}),
            "candidate_spec": dict(evaluation_spec.get("candidate_spec") or {}),
            "cluster_spec": dict(evaluation_spec.get("cluster_spec") or {}),
        }
    )


def _build_environment(
    *,
    data: DataBundle,
    n_arms: int,
    feat_dim: int,
    reward_mode: str,
    arrival_name: str,
    arrival_params: Dict[str, Any],
    seed: int,
    environment_name: Optional[str],
    environment_params: Optional[Dict[str, Any]],
    arrival_seed: Optional[int] = None,
) -> Any:
    """Construct a registered environment from environment-derived inputs."""
    environment_name = _resolve_environment_name(data, environment_name)

    factory = get_environment(environment_name)
    params: Dict[str, Any] = dict(environment_params or {})
    metadata_defaults = dict(data.meta.get("env_params") or {})
    for reserved in (
        "n_arms",
        "dim",
        "n_users",
        "n_tasks",
        "total_arms",
        "arrival",
        "arrival_params",
        "arrival_seed",
        "seed",
    ):
        metadata_defaults.pop(reserved, None)
    metadata_defaults.setdefault("n_clusters", int(data.meta.get("n_clusters", 5)))
    # No blanket noise_std default here: ClusteringBanditEnv and RealDataEnv
    # each carry their own sensible constructor default (1.0 vs 0.0). Forcing
    # noise_std=1.0 through this generic path would silently inject synthetic
    # noise into every real-data run once RealDataEnv started declaring the
    # parameter, overriding its own zero-noise default.
    for name, value in metadata_defaults.items():
        if name not in params and _declares_parameter(factory, name):
            params[name] = value

    derived = {
        "data": data,
        "n_arms": n_arms,
        "dim": feat_dim,
        "n_tasks": data.n_users,
        "n_users": data.n_users,
        "total_arms": data.n_items,
        "reward_mode": reward_mode,
        "arrival": arrival_name,
        "arrival_params": arrival_params,
        "arrival_seed": seed if arrival_seed is None else arrival_seed,
        "seed": seed,
    }
    for name, value in derived.items():
        if name not in params and _declares_parameter(factory, name):
            params[name] = value
    return factory(**params)


def _seed_agent_randomness(seed: int) -> None:
    """Reset process-global RNGs before one isolated agent evaluation."""
    random.seed(seed)
    np.random.seed(int(seed) % (2**32))

    # Avoid importing a heavyweight optional dependency solely for seeding.
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "manual_seed"):
        torch.manual_seed(seed)


def _seed_component_fallback(value: Any, fallback: int) -> None:
    """Seed process-global compatibility streams from an integral component seed."""

    selected = value
    if isinstance(selected, bool) or not isinstance(selected, Integral):
        selected = fallback
    _seed_agent_randomness(int(selected))


def _source_git_commit() -> Optional[str]:
    explicit = os.environ.get("BANDIT_EVAL_GIT_COMMIT")
    if explicit:
        return explicit
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = completed.stdout.strip().lower()
    if len(revision) == 40 and all(char in "0123456789abcdef" for char in revision):
        return revision
    return None


def _source_git_dirty() -> Optional[bool]:
    try:
        completed = subprocess.run(
            ["git", "status", "--short", "--untracked-files=no"],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(completed.stdout.strip())


def _build_participation(
    *,
    name: str,
    n_users: int,
    n_rounds: int,
    seed: Optional[int],
    data: Optional[DataBundle],
    params: Optional[Dict[str, Any]],
) -> ParticipationModel:
    """Instantiate a participation model, plumbing dataset-derived counts when relevant."""
    kwargs = dict(params or {})
    resolved_seed = kwargs.pop("seed", seed)
    if name == "empirical_frequency" and "counts" not in kwargs:
        interactions = None if data is None else data.training_interactions
        if interactions is not None and interactions.shape[0] > 0:
            uids = interactions[:, 0].astype(int)
            counts = np.bincount(uids, minlength=n_users)[:n_users]
            kwargs["counts"] = counts.tolist()
        kwargs.setdefault("n_rounds", n_rounds)
    return create_participation(name=name, n_users=n_users, seed=resolved_seed, **kwargs)


def _build_arrival_params(
    *,
    name: str,
    n_users: int,
    data: Optional[DataBundle],
    params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build arrival kwargs, deriving empirical counts from data when requested."""
    kwargs = dict(params or {})
    if name == "frequency" and "counts" not in kwargs:
        interactions = None if data is None else data.training_interactions
        if interactions is not None and interactions.shape[0] > 0:
            uids = interactions[:, 0].astype(int)
            counts = np.bincount(uids, minlength=n_users)[:n_users]
            kwargs["counts"] = counts.tolist()
    return kwargs


def numpy_json_default(obj: Any) -> Any:
    """JSON encoder helper for numpy objects."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _collect_agent_diagnostics(agent: Any) -> Dict[str, Any]:
    """Collect optional final-state diagnostics without changing the loop."""
    getter = getattr(agent, "get_diagnostics", None)
    if not callable(getter):
        return {}
    try:
        diagnostics = getter()
    except Exception as exc:
        return {"diagnostics_error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(diagnostics, dict):
        return {
            "diagnostics_error": (
                f"get_diagnostics() must return a mapping, got {type(diagnostics).__name__}"
            )
        }
    return diagnostics


def _aggregate_diagnostics(values: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate scalar/nested diagnostics while retaining per-seed values."""
    keys = sorted({key for value in values for key in value})
    aggregated: Dict[str, Any] = {}
    for key in keys:
        entries = [value[key] for value in values if key in value]
        if entries and all(isinstance(entry, dict) for entry in entries):
            aggregated[key] = _aggregate_diagnostics(entries)
            continue
        if entries and all(
            isinstance(entry, (bool, int, float, np.integer, np.floating)) for entry in entries
        ):
            numeric = np.asarray(entries, dtype=float)
            aggregated[key] = {
                "mean": float(np.mean(numeric)),
                "std": float(np.std(numeric)),
                "min": float(np.min(numeric)),
                "max": float(np.max(numeric)),
                "values": [
                    bool(entry) if isinstance(entry, (bool, np.bool_)) else float(entry)
                    for entry in entries
                ],
            }
            continue
        if (
            entries
            and all(isinstance(entry, (str, type(None))) for entry in entries)
            and all(entry == entries[0] for entry in entries[1:])
        ):
            aggregated[key] = {"value": entries[0]}
        else:
            aggregated[key] = {"values": entries}
    return aggregated


def _find_preprocessed(dataset: str, bases: Iterable[Path]) -> Optional[str]:
    """Return the largest matching preprocessed directory for *dataset*."""
    for base in bases:
        if not base.is_dir():
            continue
        candidates = sorted(
            base.glob(f"{dataset}_*"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        for candidate in candidates:
            if "sample" not in candidate.name and (candidate / "meta.json").exists():
                return str(candidate)
    return None


def _default_preprocessed_bases() -> List[Path]:
    return [Path("data/processed"), Path.cwd() / "data" / "processed"]


def _truncate_features(data: DataBundle, dim: Optional[int]) -> DataBundle:
    """Truncate user/item features to the first *dim* columns."""
    if dim is None or dim <= 0 or dim >= data.item_dim:
        return data
    return DataBundle(
        user_features=data.user_features[:, :dim],
        item_features=data.item_features[:, :dim],
        interactions=data.interactions,
        name=data.name,
        meta={**data.meta, "truncated_dim": dim},
        logged_feedback=getattr(data, "logged_feedback", None),
    )


def _resolve_logged_stream(
    data: DataBundle,
    *,
    n_arms: int,
    seed: int,
    dim: Optional[int],
    config: ReplayEvaluationConfig,
):
    """Resolve an explicit logged source or the opt-in triplet adapter."""

    source = getattr(data, "logged_feedback", None)
    if source is None:
        source = data.meta.get("logged_feedback")
    if source is None:
        if not config.allow_legacy_triplets:
            raise ValueError(
                "mode='replay' requires DataBundle.logged_feedback with true candidate "
                "sets; set replay.allow_legacy_triplets=true only for exploratory "
                "(user,item,reward) compatibility replay"
            )
        source = InteractionTripletReplayStream(
            data,
            n_arms=n_arms,
            seed=seed,
            assumed_propensity=config.legacy_assumed_propensity,
        )
    source = validate_logged_stream(source)
    if dim is not None and dim > 0:
        if dim > source.spec.dim:
            raise ValueError(f"requested dim={dim} exceeds logged context dim={source.spec.dim}")
        if dim < source.spec.dim:
            source = TruncatedLoggedBanditStream(source, dim)
    return source


def _subsample_data(
    data: DataBundle,
    n_users: int,
    n_items: int,
    *,
    seed: int = 42,
    log_to_stderr: bool = True,
) -> DataBundle:
    """Subsample a data bundle and re-fit SVD on the resulting train split."""
    target_users = n_users or data.n_users
    target_items = n_items or data.n_items
    if target_users >= data.n_users and target_items >= data.n_items:
        return data
    if getattr(data, "logged_feedback", None) is not None:
        raise ValueError(
            "n_users/n_items subsampling is not defined for explicit logged feedback; "
            "filter and remap the historical stream in its dataset loader"
        )

    rng = np.random.RandomState(seed)
    interactions = data.interactions

    user_ids = interactions[:, 0].astype(int)
    user_counts = np.bincount(user_ids)
    keep_users = set(np.argsort(-user_counts)[: min(target_users, len(user_counts))].tolist())
    sub = interactions[np.array([int(uid) in keep_users for uid in user_ids])]

    item_ids = sub[:, 1].astype(int)
    item_counts = np.bincount(item_ids, minlength=int(item_ids.max()) + 1)
    keep_items = set(
        np.argsort(-item_counts)[: min(target_items, int((item_counts > 0).sum()))].tolist()
    )
    sub = sub[np.array([int(iid) in keep_items for iid in sub[:, 1]])]

    user_sorted = sorted(keep_users & set(sub[:, 0].astype(int).tolist()))
    item_sorted = sorted(keep_items & set(sub[:, 1].astype(int).tolist()))
    user_map = {old: new for new, old in enumerate(user_sorted)}
    item_map = {old: new for new, old in enumerate(item_sorted)}
    for idx in range(len(sub)):
        sub[idx, 0] = user_map[int(sub[idx, 0])]
        sub[idx, 1] = item_map[int(sub[idx, 1])]

    n_user_final = len(user_map)
    n_item_final = len(item_map)
    if n_user_final == 0 or n_item_final == 0:
        raise ValueError("subsampling removed every user or item; relax n_users/n_items")

    cluster_ids = data.meta.get("user_cluster_ids", data.meta.get("cluster_ids"))
    if data.meta.get("env_type") == "clustering" and cluster_ids is not None:
        # Semi-synthetic bundles already contain the environment's true latent
        # vectors. Re-fitting SVD here would replace that ground truth with a
        # second, interaction-derived representation.
        selected_cluster_ids = np.asarray(cluster_ids, dtype=np.int64)[user_sorted]
        meta = {
            **data.meta,
            "cluster_ids": selected_cluster_ids,
            "subsampled_from": f"{data.n_users}x{data.n_items}",
            "n_users": n_user_final,
            "n_items": n_item_final,
        }
        if "user_cluster_ids" in meta:
            meta["user_cluster_ids"] = selected_cluster_ids
        env_params = dict(meta.get("env_params") or {})
        n_clusters = int(meta.get("n_clusters", env_params.get("n_clusters", 0)))
        if n_clusters > 0:
            env_params["cluster_sizes"] = np.bincount(
                selected_cluster_ids, minlength=n_clusters
            ).tolist()
        env_params["total_arms"] = n_item_final
        meta["env_params"] = env_params
        return DataBundle(
            user_features=data.user_features[user_sorted].copy(),
            item_features=data.item_features[item_sorted].copy(),
            interactions=sub,
            name=data.name,
            meta=meta,
        )

    perm = rng.permutation(len(sub))
    train_size = int(len(sub) * 0.8)
    train_mask = np.zeros(len(sub), dtype=bool)
    train_mask[perm[:train_size]] = True
    ratings = np.zeros((n_user_final, n_item_final))
    for row in sub[perm[:train_size]]:
        ratings[int(row[0]), int(row[1])] = 1.0 if float(row[2]) >= 4.0 else -1.0

    dim = min(10, n_user_final - 1, n_item_final - 1)
    if dim <= 0:
        raise ValueError("subsampled matrix is too small for SVD; increase n_users/n_items")
    u_mat, s_vals, vt_mat = np.linalg.svd(ratings, full_matrices=False)
    user_features = _l2_normalize(u_mat[:, :dim] * s_vals[:dim])
    item_features = _l2_normalize(vt_mat[:dim, :].T * s_vals[:dim])

    if log_to_stderr:
        print(
            f"  Subsampled: {n_user_final}u x {n_item_final}i from {data.n_users}x{data.n_items}",
            file=sys.stderr,
        )

    meta = {
        **data.meta,
        "subsampled_from": f"{data.n_users}x{data.n_items}",
        "n_users": n_user_final,
        "n_items": n_item_final,
        "train_mask": train_mask,
    }
    if "reward_matrix" in meta:
        reward_matrix = np.asarray(meta["reward_matrix"], dtype=float)
        expected_shape = (data.n_users, data.n_items)
        if reward_matrix.shape != expected_shape:
            raise ValueError(
                f"reward_matrix must have shape {expected_shape}, got {reward_matrix.shape}"
            )
        meta["reward_matrix"] = reward_matrix[np.ix_(user_sorted, item_sorted)]

    return DataBundle(
        user_features=user_features,
        item_features=item_features,
        interactions=sub,
        name=data.name,
        meta=meta,
    )


def load_benchmark_dataset(
    dataset: str,
    *,
    data_dir: Optional[str] = None,
    n_users: int = 0,
    n_items: int = 0,
    dataset_params: Optional[Dict[str, Any]] = None,
    bundled_data_dir: Optional[Path] = None,
    search_preprocessed: bool = True,
    fallback_data_dir: Optional[str] = "/data",
    log_to_stderr: bool = True,
) -> DataBundle:
    """Load a benchmark dataset with shared precedence rules."""
    if dataset in list_datasets():
        data = get_dataset(dataset)(**(dataset_params or {}))
    elif dataset == "synthetic":
        data = load_synthetic(**(dataset_params or {}))
    else:
        data = None

        if data_dir:
            data_path = Path(data_dir)
            if (data_path / "meta.json").exists():
                if log_to_stderr:
                    print(f"  Loading local: {data_dir}", file=sys.stderr)
                data = load_preprocessed(data_dir)
            else:
                resolved_dir = data_dir
        else:
            resolved_dir = None

        if data is None and not data_dir and bundled_data_dir is not None:
            bundled = _find_preprocessed(dataset, [bundled_data_dir])
            if bundled:
                if log_to_stderr:
                    print(f"  Loading bundled: {bundled}", file=sys.stderr)
                data = load_preprocessed(bundled)

        if data is None and not data_dir and search_preprocessed:
            found = _find_preprocessed(dataset, _default_preprocessed_bases())
            if found:
                if log_to_stderr:
                    print(f"  Auto-discovered: {found}", file=sys.stderr)
                data = load_preprocessed(found)

        if data is None:
            resolved_dir = data_dir or auto_detect_data_dir() or fallback_data_dir
            if resolved_dir is None:
                raise ValueError(f"Could not resolve data directory for dataset '{dataset}'")
            resolved_path = Path(resolved_dir)
            if (resolved_path / "meta.json").exists():
                data = load_preprocessed(str(resolved_path))
            else:
                if dataset not in _RAW_LOADERS:
                    raise ValueError(f"Unknown dataset: {dataset}")
                data = _RAW_LOADERS[dataset](
                    str(resolved_path),
                    **(dataset_params or {}),
                )

    if (n_users > 0 and n_users < data.n_users) or (n_items > 0 and n_items < data.n_items):
        data = _subsample_data(
            data,
            n_users=n_users,
            n_items=n_items,
            log_to_stderr=log_to_stderr,
        )

    return data


def _resolved_dataset_identity(
    data: Any,
    *,
    requested_name: str,
    dataset_params: Optional[Mapping[str, Any]],
    requested_dim: Optional[int],
) -> Dict[str, Any]:
    """Keep only stable, comparison-relevant dataset metadata in reports."""
    data_meta = getattr(data, "meta", {})
    if not isinstance(data_meta, Mapping):
        data_meta = {}
    identity = {
        key: data_meta[key]
        for key in _DATASET_IDENTITY_KEYS
        if key in data_meta and data_meta[key] is not None
    }
    identity["name"] = str(getattr(data, "name", requested_name) or requested_name)
    identity["requested_name"] = str(requested_name)
    identity["n_users"] = getattr(data, "n_users", None)
    identity["n_items"] = getattr(data, "n_items", None)
    native_dim = getattr(data, "item_dim", None)
    identity["dim"] = (
        min(int(requested_dim), int(native_dim))
        if requested_dim and native_dim
        else native_dim or requested_dim
    )
    identity["params"] = dict(dataset_params or {})
    return identity


def _augment_efficiency_metrics(
    raw_metrics: Dict[str, Any],
    *,
    agent_init_seconds: float,
    algorithm_end_to_end_seconds: float,
    memory: Mapping[str, Any],
) -> None:
    timing = raw_metrics.setdefault("time", {})
    interaction_seconds = float(timing.get("total_seconds", 0.0))
    timing.update(
        {
            "interaction_seconds": interaction_seconds,
            "agent_init_seconds": float(agent_init_seconds),
            "algorithm_end_to_end_seconds": float(algorithm_end_to_end_seconds),
            "measurement_clock": "time.perf_counter",
        }
    )
    raw_metrics["memory"] = dict(memory)


def _aggregate_protocol_streams(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    records = []
    seen_seeds = set()
    for run in runs:
        stream = run.get("protocol_stream")
        seed = run.get("seed")
        if not isinstance(stream, Mapping) or seed is None:
            continue
        seed = int(seed)
        if seed in seen_seeds:
            raise ValueError(f"duplicate protocol stream digest for seed {seed}")
        seen_seeds.add(seed)
        records.append(
            {
                "seed": seed,
                **dict(stream),
                "cluster_labels_sha256": run.get("cluster_labels_sha256"),
            }
        )
    records.sort(key=lambda record: record["seed"])
    return {
        "schema_version": STREAM_DIGEST_SCHEMA_VERSION,
        "per_seed": records,
    }


def run_single_evaluation(
    agent_name: str,
    data: DataBundle,
    *,
    n_arms: int,
    n_steps: int,
    seed: int,
    perspectives: Sequence[str],
    reward_mode: str = "lookup",
    dim: Optional[int] = None,
    agent_extra_params: Optional[Dict[str, Any]] = None,
    mode: str = "step",
    arrival_name: str = "uniform",
    arrival_params: Optional[Dict[str, Any]] = None,
    participation_name: Optional[str] = None,
    participation_params: Optional[Dict[str, Any]] = None,
    update_at: str = UPDATE_AT_ROUND_END,
    feedback_policy: Optional[Mapping[str, Any]] = None,
    _allow_legacy_immediate: bool = False,
    task_schedule_name: Optional[str] = "sequential",
    task_schedule_params: Optional[Dict[str, Any]] = None,
    task_schedule_seed: Optional[int] = None,
    task_set_n_rounds: Optional[int] = None,
    decision_barrier: str = "task_set",
    feedback_release: str = "task_set_end",
    require_native_batch: bool = False,
    replay_config: Optional[Mapping[str, Any]] = None,
    environment_name: Optional[str] = None,
    environment_params: Optional[Dict[str, Any]] = None,
    reset_agent: bool = True,
) -> Dict[str, Any]:
    """Run one agent for one seed and return raw tracker metrics.

    ``mode='step'`` (default) runs the legacy single-user-per-step loop with
    the env's own arrival model. ``mode='round'`` runs the round-based loop:
    each of ``n_steps`` rounds samples a participating subset from
    ``participation_name`` (with parameters ``participation_params``) and
    updates the agent at ``update_at`` granularity.
    """
    if mode not in VALID_EVAL_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_EVAL_MODES)}, got '{mode}'")

    derived_seeds = derive_component_seeds(seed, _RUN_SEED_COMPONENTS)
    component_seeds: Dict[str, Any] = {
        "schema_version": SEED_DERIVATION_SCHEMA_VERSION,
        "root_seed": int(seed),
        **derived_seeds,
    }
    agent_cls = get_agent(agent_name)

    if mode == "replay":
        replay = ReplayEvaluationConfig.from_dict(replay_config)
        _seed_agent_randomness(derived_seeds["replay_source"])
        source = _resolve_logged_stream(
            data,
            n_arms=n_arms,
            seed=derived_seeds["replay_source"],
            dim=dim,
            config=replay,
        )
        evaluation_spec = describe_replay_protocol(source)
        _attach_protocol_to_data(data, evaluation_spec)
        task_ids = tuple(source.spec.task_ids) or tuple(range(data.n_users))
        agent_params = {
            "n_arms": source.spec.max_n_actions,
            "dim": source.spec.dim,
        }
        if _declares_parameter(agent_cls, "n_tasks"):
            agent_params["n_tasks"] = len(task_ids)
        if _agent_accepts_n_users(agent_cls):
            agent_params["n_users"] = len(task_ids)
        if _declares_parameter(agent_cls, "seed", include_var_kwargs=True):
            agent_params["seed"] = derived_seeds["agent"]
        if agent_extra_params:
            agent_params.update(agent_extra_params)
        if "seed" in agent_params:
            component_seeds["agent"] = agent_params["seed"]
        _seed_component_fallback(component_seeds["agent"], derived_seeds["agent"])
        sampler = ProcessMemorySampler().start()
        algorithm_start = time.perf_counter()
        init_start = time.perf_counter()
        try:
            agent = agent_cls(**agent_params)
            agent_reset = getattr(agent, "reset", None)
            if reset_agent and callable(agent_reset):
                agent_reset()
            agent_init_seconds = time.perf_counter() - init_start
            raw_metrics = ReplayEvaluator(source=source, agent=agent, config=replay).run(n_steps)
            algorithm_end_to_end_seconds = time.perf_counter() - algorithm_start
        finally:
            memory = sampler.stop()
        _augment_efficiency_metrics(
            raw_metrics,
            agent_init_seconds=agent_init_seconds,
            algorithm_end_to_end_seconds=algorithm_end_to_end_seconds,
            memory=memory,
        )
        off_policy = raw_metrics["off_policy"]
        return {
            "seed": int(seed),
            "component_seeds": component_seeds,
            "environment_name": "logged_feedback_stream",
            "evaluation_spec": evaluation_spec,
            "cluster_labels_sha256": None,
            "protocol_stream": raw_metrics["protocol_stream"],
            "raw_metrics": raw_metrics,
            "perspectives": {
                "off_policy": {
                    "primary_estimator": off_policy["primary_estimator"],
                    "primary_value": off_policy["primary_value"],
                    "match_rate": off_policy["match_rate"],
                    "effective_sample_size": off_policy["importance_weights"][
                        "effective_sample_size"
                    ],
                }
            },
            "agent_diagnostics": _collect_agent_diagnostics(agent),
        }

    data = _truncate_features(data, dim)
    feat_dim = data.item_dim
    n_users = data.n_users
    env_arrival_params = _build_arrival_params(
        name=arrival_name,
        n_users=n_users,
        data=data,
        params=arrival_params,
    )

    resolved_environment_name = _resolve_environment_name(data, environment_name)
    environment_overrides = dict(environment_params or {})
    environment_seed = environment_overrides.get("seed", derived_seeds["environment"])
    arrival_seed = environment_overrides.get("arrival_seed", derived_seeds["arrival"])
    component_seeds["environment"] = environment_seed
    component_seeds["arrival"] = arrival_seed
    _seed_component_fallback(environment_seed, derived_seeds["environment"])
    env = _build_environment(
        data=data,
        n_arms=n_arms,
        feat_dim=feat_dim,
        reward_mode=reward_mode,
        arrival_name=arrival_name,
        arrival_params=env_arrival_params,
        seed=environment_seed,
        arrival_seed=arrival_seed,
        environment_name=resolved_environment_name,
        environment_params=environment_params,
    )
    try:
        task_ids = _environment_task_ids(env)
    except ValueError:
        if mode == "task_set":
            raise
        task_ids = tuple(range(data.n_users))
    env_n_arms = int(getattr(env, "n_arms", n_arms))
    env_dim = int(getattr(env, "dim", feat_dim))
    evaluation_spec = describe_environment_protocol(
        env,
        environment_name=resolved_environment_name,
        n_arms=env_n_arms,
    )
    _attach_protocol_to_data(data, evaluation_spec)

    true_labels = None
    if hasattr(env, "get_ground_truth"):
        try:
            ground_truth = env.get_ground_truth()
            if isinstance(ground_truth, dict):
                true_labels = ground_truth.get("user_cluster_ids")
        except Exception:
            true_labels = None
    cluster_labels_sha256 = (
        array_sha256(np.asarray(true_labels)) if true_labels is not None else None
    )
    if (
        evaluation_spec["cluster_spec"]["labels_available"] is True
        and cluster_labels_sha256 is None
    ):
        raise ValueError(
            "environment protocol declares cluster labels available but "
            "get_ground_truth() did not expose user_cluster_ids"
        )

    agent_params = {"n_arms": env_n_arms, "dim": env_dim}
    if _declares_parameter(agent_cls, "n_tasks"):
        agent_params["n_tasks"] = len(task_ids)
    if _agent_accepts_n_users(agent_cls):
        agent_params["n_users"] = len(task_ids)
    if _declares_parameter(agent_cls, "seed", include_var_kwargs=True):
        agent_params["seed"] = derived_seeds["agent"]
    if agent_extra_params:
        agent_params.update(agent_extra_params)
    if "seed" in agent_params:
        component_seeds["agent"] = agent_params["seed"]
    _seed_component_fallback(component_seeds["agent"], derived_seeds["agent"])
    sampler = ProcessMemorySampler().start()
    algorithm_start = time.perf_counter()
    init_start = time.perf_counter()
    try:
        agent = agent_cls(**agent_params)
        agent_reset = getattr(agent, "reset", None)
        if reset_agent and callable(agent_reset):
            agent_reset()
        agent_init_seconds = time.perf_counter() - init_start

        trackers = [
            RegretTracker(),
            RewardTracker(),
            TimeTracker(),
            ProtocolStreamTracker(),
        ]
        # Oracle baselines need the true cluster labels to act as an upper bound.
        if true_labels is not None and hasattr(agent, "set_ground_truth"):
            agent.set_ground_truth(true_labels)
        trackers.extend(
            create_perspective_trackers(
                list(perspectives),
                n_users=len(task_ids),
                n_arms=env_n_arms,
                true_labels=true_labels,
                agent=agent,
            )
        )

        if mode == "step":
            raw_metrics = Evaluator(env=env, agent=agent, trackers=trackers, verbose=False).run(
                n_steps
            )
        elif mode == "round":
            if not participation_name:
                raise ValueError("mode='round' requires participation_name")
            if task_ids != tuple(range(len(task_ids))):
                raise ValueError(
                    "legacy round mode only supports default integer task ids; "
                    "use mode='task_set' for opaque environment task identities"
                )
            participation_seed = (participation_params or {}).get(
                "seed", derived_seeds["schedule"]
            )
            component_seeds["schedule"] = participation_seed
            participation = _build_participation(
                name=participation_name,
                n_users=len(task_ids),
                n_rounds=n_steps,
                seed=derived_seeds["schedule"],
                data=data,
                params=participation_params,
            )
            raw_metrics = RoundEvaluator(
                env=env,
                agent=agent,
                participation=participation,
                trackers=trackers,
                update_at=update_at,
                feedback_policy=feedback_policy,
                _allow_legacy_immediate=_allow_legacy_immediate,
                verbose=False,
            ).run(n_steps)
        else:
            if not task_schedule_name:
                raise ValueError("mode='task_set' requires task_schedule_name")
            from .metrics.task_set_evaluator import TaskSetEvaluator

            schedule_kwargs = dict(task_schedule_params or {})
            overlap = {"n_tasks", "task_ids", "seed"}.intersection(schedule_kwargs)
            if overlap:
                raise ValueError(
                    f"task_schedule_params must not override framework fields: {sorted(overlap)}"
                )
            resolved_schedule_seed = (
                task_schedule_seed
                if task_schedule_seed is not None
                else derived_seeds["schedule"]
            )
            component_seeds["schedule"] = resolved_schedule_seed
            schedule = create_task_schedule(
                task_schedule_name,
                n_tasks=len(task_ids),
                seed=resolved_schedule_seed,
                task_ids=task_ids,
                **schedule_kwargs,
            )
            raw_metrics = TaskSetEvaluator(
                env=env,
                agent=agent,
                schedule=schedule,
                trackers=trackers,
                decision_barrier=decision_barrier,
                feedback_release=feedback_release,
                feedback_policy=feedback_policy,
                require_native_batch=require_native_batch,
                verbose=False,
            ).run(task_set_n_rounds or n_steps)
        algorithm_end_to_end_seconds = time.perf_counter() - algorithm_start
    finally:
        memory = sampler.stop()

    _augment_efficiency_metrics(
        raw_metrics,
        agent_init_seconds=agent_init_seconds,
        algorithm_end_to_end_seconds=algorithm_end_to_end_seconds,
        memory=memory,
    )

    return {
        "seed": int(seed),
        "component_seeds": component_seeds,
        "environment_name": resolved_environment_name,
        "evaluation_spec": evaluation_spec,
        "cluster_labels_sha256": cluster_labels_sha256,
        "protocol_stream": raw_metrics["protocol_stream"],
        "raw_metrics": raw_metrics,
        "perspectives": compute_perspectives(raw_metrics, list(perspectives)),
        "agent_diagnostics": _collect_agent_diagnostics(agent),
    }


def _numeric_summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _aggregate_efficiency_sections(
    runs: Sequence[Dict[str, Any]],
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[float]]]:
    time_fields = (
        "total_seconds",
        "interaction_seconds",
        "agent_init_seconds",
        "algorithm_end_to_end_seconds",
    )
    memory_fields = (
        "baseline_rss_mib",
        "peak_rss_mib",
        "peak_rss_delta_mib",
        "cgroup_peak_mib",
    )
    time_out: Dict[str, Any] = {}
    memory_out: Dict[str, Any] = {}
    samples: Dict[str, List[float]] = {}
    for section_name, fields, output in (
        ("time", time_fields, time_out),
        ("memory", memory_fields, memory_out),
    ):
        for field in fields:
            values = []
            for run in runs:
                value = run.get("raw_metrics", {}).get(section_name, {}).get(field)
                if value is None:
                    continue
                number = float(value)
                if np.isfinite(number):
                    values.append(number)
            if not values:
                continue
            summary = _numeric_summary(values)
            output.update({f"{field}_{key}": value for key, value in summary.items()})
            samples[f"{section_name}.{field}"] = values

    measurements = [
        str(run.get("raw_metrics", {}).get("memory", {}).get("measurement"))
        for run in runs
        if run.get("raw_metrics", {}).get("memory", {}).get("measurement")
    ]
    memory_out["supported_runs"] = sum(
        bool(run.get("raw_metrics", {}).get("memory", {}).get("supported")) for run in runs
    )
    if measurements:
        unique = list(dict.fromkeys(measurements))
        memory_out["measurement"] = unique[0] if len(unique) == 1 else unique
    return time_out, memory_out, samples


def _aggregate_replay_runs(
    runs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    raw_runs = [run["raw_metrics"]["off_policy"] for run in runs]
    primary_names = {raw["primary_estimator"] for raw in raw_runs}
    if len(primary_names) != 1:
        raise ValueError("replay runs disagree on primary_estimator")
    primary_name = primary_names.pop()

    estimator_names = sorted({name for raw in raw_runs for name in raw.get("estimators", {})})
    estimates: Dict[str, Any] = {}
    samples: Dict[str, List[float]] = {}
    for name in estimator_names:
        values = [
            float(raw["estimators"][name]["value"])
            for raw in raw_runs
            if raw.get("estimators", {}).get(name, {}).get("available")
        ]
        standard_errors = [
            float(raw["estimators"][name]["standard_error"])
            for raw in raw_runs
            if raw.get("estimators", {}).get(name, {}).get("available")
            and raw["estimators"][name].get("standard_error") is not None
        ]
        estimates[name] = {
            "available_runs": len(values),
            "requested_runs": len(raw_runs),
            "value": _numeric_summary(values) if values else None,
            "reported_standard_error": (
                _numeric_summary(standard_errors) if standard_errors else None
            ),
        }
        samples[f"off_policy_{name}"] = values

    primary_values = samples.get(f"off_policy_{primary_name}", [])
    time_summary, memory_summary, efficiency_samples = _aggregate_efficiency_sections(runs)
    times = [
        float(
            run["raw_metrics"]
            .get("time", {})
            .get(
                "interaction_seconds",
                run["raw_metrics"].get("time", {}).get("total_seconds", 0.0),
            )
        )
        for run in runs
    ]
    match_rates = [float(raw.get("match_rate", 0.0)) for raw in raw_runs]
    effective_sizes = [
        float(raw.get("importance_weights", {}).get("effective_sample_size", 0.0))
        for raw in raw_runs
    ]
    event_counts = [int(raw.get("n_events", 0)) for raw in raw_runs]
    update_counts = [int(raw.get("updates", 0)) for raw in raw_runs]
    support_violations = [int(raw.get("support", {}).get("violations", 0)) for raw in raw_runs]
    warnings = list(
        dict.fromkeys(warning for raw in raw_runs for warning in raw.get("warnings", []))
    )
    per_event_values = [
        value * 1000 / max(1, event_count) for value, event_count in zip(times, event_counts)
    ]
    per_event_summary = _numeric_summary(per_event_values)
    aggregated: Dict[str, Any] = {
        "off_policy": {
            "primary_estimator": primary_name,
            "primary_value": _numeric_summary(primary_values) if primary_values else None,
            "estimates": estimates,
            "diagnostics": {
                "n_events": _numeric_summary(event_counts),
                "updates": _numeric_summary(update_counts),
                "match_rate": _numeric_summary(match_rates),
                "effective_sample_size": _numeric_summary(effective_sizes),
                "support_violations": _numeric_summary(support_violations),
            },
            "source": raw_runs[0].get("source", {}),
            "source_runs": [raw.get("source", {}) for raw in raw_runs],
            "confidence": raw_runs[0].get("confidence", {}),
            "warnings": warnings,
            "nonstationary_runs": [raw.get("nonstationary", {}) for raw in raw_runs],
        },
        "_samples": {
            **samples,
            "off_policy_primary": primary_values,
            **efficiency_samples,
        },
        "time": {
            **time_summary,
            **{f"per_event_ms_{key}": value for key, value in per_event_summary.items()},
            **{f"per_interaction_ms_{key}": value for key, value in per_event_summary.items()},
            "per_event_ms": per_event_summary["mean"],
            "per_interaction_ms": per_event_summary["mean"],
        },
        "memory": memory_summary,
        "perspectives": {
            "off_policy": {
                "primary_estimator": primary_name,
                "primary_value": (float(np.mean(primary_values)) if primary_values else None),
                "match_rate": float(np.mean(match_rates)),
                "effective_sample_size": float(np.mean(effective_sizes)),
            }
        },
    }
    aggregated["_samples"]["time.per_event_ms"] = per_event_values
    aggregated["_samples"]["time.per_interaction_ms"] = per_event_values
    diagnostic_values = [
        run.get("agent_diagnostics", {}) for run in runs if run.get("agent_diagnostics")
    ]
    if diagnostic_values:
        aggregated["agent_diagnostics"] = _aggregate_diagnostics(diagnostic_values)
    aggregated["protocol_stream"] = _aggregate_protocol_streams(runs)
    return aggregated


def aggregate_runs(
    runs: Sequence[Dict[str, Any]],
    perspectives: Sequence[str],
    n_steps: int,
) -> Dict[str, Any]:
    """Aggregate multiple seed runs for one agent."""

    if runs and all("off_policy" in run.get("raw_metrics", {}) for run in runs):
        return _aggregate_replay_runs(runs)

    def _scalar(path_fn):
        values = [path_fn(run) for run in runs]
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    agg = {
        "cumulative_reward": _scalar(
            lambda run: run["raw_metrics"].get("reward", {}).get("cumulative_reward", 0)
        ),
        "avg_reward": _scalar(
            lambda run: run["raw_metrics"].get("reward", {}).get("avg_reward", 0)
        ),
        "cumulative_regret": _scalar(
            lambda run: run["raw_metrics"].get("regret", {}).get("cumulative_regret", 0)
        ),
        "avg_regret": _scalar(
            lambda run: run["raw_metrics"].get("regret", {}).get("avg_regret", 0)
        ),
    }

    # Per-seed scalar samples (additive) — consumed by scripts/analyze_significance.py
    # to run cross-agent significance tests without re-running the benchmark.
    time_summary, memory_summary, efficiency_samples = _aggregate_efficiency_sections(runs)
    agg["_samples"] = {
        "cumulative_reward": [
            float(run["raw_metrics"].get("reward", {}).get("cumulative_reward", 0)) for run in runs
        ],
        "cumulative_regret": [
            float(run["raw_metrics"].get("regret", {}).get("cumulative_regret", 0)) for run in runs
        ],
        **efficiency_samples,
    }

    times = [
        run["raw_metrics"]
        .get("time", {})
        .get(
            "interaction_seconds",
            run["raw_metrics"].get("time", {}).get("total_seconds", 0),
        )
        for run in runs
    ]
    round_metas = []
    has_task_set_meta = False
    for run in runs:
        raw = run["raw_metrics"]
        meta = raw.get("task_set_meta")
        if isinstance(meta, dict):
            has_task_set_meta = True
            round_metas.append(meta)
        elif isinstance(raw.get("round_meta"), dict):
            round_metas.append(raw["round_meta"])

    agg["time"] = time_summary
    agg["memory"] = memory_summary
    if round_metas:
        total_interactions = [
            int(
                meta.get(
                    "total_interactions",
                    meta.get(
                        "total_steps",
                        sum(
                            meta.get(
                                "task_set_sizes",
                                meta.get("participants_per_round", []),
                            )
                        ),
                    ),
                )
            )
            for meta in round_metas
        ]
        total_rounds = [
            int(meta.get("n_rounds_completed", meta.get("n_rounds", n_steps)))
            for meta in round_metas
        ]
        per_interaction_ms = [
            float(t) * 1000 / max(1, total) for t, total in zip(times, total_interactions)
        ]
        per_round_ms = [float(t) * 1000 / max(1, rounds) for t, rounds in zip(times, total_rounds)]
        per_interaction = _numeric_summary(per_interaction_ms)
        per_round = _numeric_summary(per_round_ms)
        agg["time"].update(
            {f"per_interaction_ms_{key}": value for key, value in per_interaction.items()}
        )
        agg["time"].update({f"per_round_ms_{key}": value for key, value in per_round.items()})
        # Backward-compatible scalar aliases.
        agg["time"]["per_step_ms"] = per_interaction["mean"]
        agg["time"]["per_interaction_ms"] = per_interaction["mean"]
        agg["time"]["per_round_ms"] = per_round["mean"]
        agg["_samples"]["time.per_interaction_ms"] = per_interaction_ms
        agg["_samples"]["time.per_round_ms"] = per_round_ms
    else:
        per_step_ms = [float(value) * 1000 / max(1, n_steps) for value in times]
        per_step = _numeric_summary(per_step_ms)
        agg["time"].update({f"per_step_ms_{key}": value for key, value in per_step.items()})
        agg["time"]["per_step_ms"] = per_step["mean"]
        agg["_samples"]["time.per_step_ms"] = per_step_ms

    for curve_key, tracker_name, metric_key in [
        ("reward_curve", "reward", "per_step_reward"),
        ("regret_curve", "regret", "per_step_regret"),
    ]:
        series = [run["raw_metrics"].get(tracker_name, {}).get(metric_key, []) for run in runs]
        series = [points for points in series if points]
        if series:
            min_len = min(len(points) for points in series)
            arr = np.array([points[:min_len] for points in series])
            if curve_key == "regret_curve":
                arr = np.cumsum(arr, axis=1)
            agg[curve_key] = {"mean": arr.mean(axis=0).tolist(), "std": arr.std(axis=0).tolist()}

    if round_metas:
        meta_key = "task_set_meta" if has_task_set_meta else "round_meta"
        agg[meta_key] = _aggregate_round_meta(round_metas, n_steps)
        agg["regret_per_round"] = _scalar(
            lambda run: (
                run["raw_metrics"].get("regret", {}).get("cumulative_regret", 0)
                / max(
                    1,
                    run["raw_metrics"]
                    .get("task_set_meta", run["raw_metrics"].get("round_meta", {}))
                    .get("n_rounds_completed", n_steps),
                )
            )
        )
        agg["reward_per_round"] = _scalar(
            lambda run: (
                run["raw_metrics"].get("reward", {}).get("cumulative_reward", 0)
                / max(
                    1,
                    run["raw_metrics"]
                    .get("task_set_meta", run["raw_metrics"].get("round_meta", {}))
                    .get("n_rounds_completed", n_steps),
                )
            )
        )
        for out_key, tracker_name, metric_key, cumulative in [
            ("round_reward_curve", "reward", "per_step_reward", False),
            ("round_regret_curve", "regret", "per_step_regret", True),
        ]:
            series = []
            for run in runs:
                raw = run["raw_metrics"]
                meta = raw.get("task_set_meta", raw.get("round_meta", {}))
                counts = meta.get("task_set_sizes", meta.get("participants_per_round", []))
                points = raw.get(tracker_name, {}).get(metric_key, [])
                if counts:
                    series.append(_sum_by_round(points, counts))
            if series:
                min_len = min(len(points) for points in series)
                arr = np.array([points[:min_len] for points in series], dtype=float)
                if cumulative:
                    arr = np.cumsum(arr, axis=1)
                agg[out_key] = {
                    "mean": arr.mean(axis=0).tolist(),
                    "std": arr.std(axis=0).tolist(),
                }

    agg["perspectives"] = {}
    for perspective in perspectives:
        values = [run.get("perspectives", {}).get(perspective, {}) for run in runs]
        agg["perspectives"][perspective] = _average_perspective(values)
    diagnostic_values = [
        run.get("agent_diagnostics", {}) for run in runs if run.get("agent_diagnostics")
    ]
    if diagnostic_values:
        agg["agent_diagnostics"] = _aggregate_diagnostics(diagnostic_values)
    agg["protocol_stream"] = _aggregate_protocol_streams(runs)
    return agg


def _aggregate_round_meta(round_metas: Sequence[Dict[str, Any]], n_steps: int) -> Dict[str, Any]:
    counts_series = [
        list(meta.get("task_set_sizes", meta.get("participants_per_round", [])))
        for meta in round_metas
    ]
    total_rounds = [
        int(meta.get("n_rounds_completed", meta.get("n_rounds", n_steps))) for meta in round_metas
    ]
    total_interactions = [
        int(meta.get("total_interactions", meta.get("total_steps", sum(counts))))
        for meta, counts in zip(round_metas, counts_series)
    ]
    non_empty_rounds = [sum(1 for count in counts if count > 0) for counts in counts_series]
    empty_rounds = [rounds - non_empty for rounds, non_empty in zip(total_rounds, non_empty_rounds)]
    avg_participants = [
        total / max(1, rounds) for total, rounds in zip(total_interactions, total_rounds)
    ]

    out: Dict[str, Any] = {
        "n_rounds": {
            "mean": float(np.mean(total_rounds)),
            "min": int(np.min(total_rounds)),
            "max": int(np.max(total_rounds)),
        },
        "total_interactions": {
            "mean": float(np.mean(total_interactions)),
            "std": float(np.std(total_interactions)),
            "min": int(np.min(total_interactions)),
            "max": int(np.max(total_interactions)),
        },
        "avg_participants_per_round": {
            "mean": float(np.mean(avg_participants)),
            "std": float(np.std(avg_participants)),
        },
        "non_empty_rounds": {
            "mean": float(np.mean(non_empty_rounds)),
            "std": float(np.std(non_empty_rounds)),
        },
        "empty_rounds": {
            "mean": float(np.mean(empty_rounds)),
            "std": float(np.std(empty_rounds)),
        },
        "update_at": round_metas[0].get("update_at"),
        "feedback_policy": round_metas[0].get("feedback_policy"),
        "decision_barrier": round_metas[0].get("decision_barrier"),
        "feedback_release": round_metas[0].get("feedback_release"),
        "execution_path": round_metas[0].get("execution_path"),
        "selection_api": round_metas[0].get("selection_api"),
        "feedback_api": round_metas[0].get("feedback_api"),
        "agent_batch_selection": round_metas[0].get("agent_batch_selection"),
        "agent_batch_feedback": round_metas[0].get("agent_batch_feedback"),
        "downgrade": round_metas[0].get("downgrade"),
    }
    for key in (
        "feedback_observed",
        "feedback_unobserved",
        "feedback_released",
        "feedback_pending_end",
        "feedback_batches",
        "feedback_cost",
    ):
        values = [float(meta.get(key, 0)) for meta in round_metas if key in meta]
        if values:
            out[key] = _numeric_summary(values)

    counts_series = [counts for counts in counts_series if counts]
    if counts_series:
        min_len = min(len(counts) for counts in counts_series)
        arr = np.array([counts[:min_len] for counts in counts_series], dtype=float)
        out["participants_per_round_curve"] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
        }
    return out


def _sum_by_round(points: Sequence[float], counts: Sequence[int]) -> List[float]:
    arr = np.asarray(points, dtype=float)
    out: List[float] = []
    offset = 0
    for count in counts:
        count = int(count)
        if count <= 0:
            out.append(0.0)
            continue
        out.append(float(np.sum(arr[offset : offset + count])))
        offset += count
    return out


def _average_perspective(values: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not values:
        return {}

    out: Dict[str, Any] = {}
    keys = set().union(*(value.keys() for value in values))
    for key in sorted(keys):
        if key.endswith("_unavailable_reason"):
            continue
        raw = [value.get(key) for value in values]
        if not all(
            value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
            for value in raw
        ):
            continue
        nums = [float(value) for value in raw if value is not None and np.isfinite(value)]
        summary: Dict[str, Any] = {
            "available": bool(nums),
            "available_runs": len(nums),
            "requested_runs": len(values),
        }
        if key == "convergence_step":
            valid = [num for num in nums if num >= 0]
            summary.update(
                {"mean": float(np.mean(valid)), "std": float(np.std(valid))}
                if valid
                else {"available": False, "available_runs": 0, "mean": -1, "std": 0.0}
            )
        elif nums:
            summary.update({"mean": float(np.mean(nums)), "std": float(np.std(nums))})
        else:
            summary.update({"mean": None, "std": None})
        reasons = sorted(
            {
                str(value.get(f"{key}_unavailable_reason"))
                for value in values
                if value.get(f"{key}_unavailable_reason")
            }
        )
        if reasons:
            summary["unavailable_reason"] = reasons[0] if len(reasons) == 1 else reasons
        out[key] = summary
    return out


def compute_rankings(
    results: Dict[str, Dict[str, Any]],
    perspectives: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Rank agents for each requested perspective."""
    rankings: Dict[str, List[Dict[str, Any]]] = {}

    def _rank(metric_fn, reverse: bool) -> List[Dict[str, Any]]:
        items = [(name, metric_fn(res)) for name, res in results.items()]
        items.sort(key=lambda item: item[1], reverse=reverse)
        return [
            {"rank": idx + 1, "agent": name, "score": round(score, 4)}
            for idx, (name, score) in enumerate(items)
        ]

    off_policy_items = []
    for name, result in results.items():
        primary = result.get("off_policy", {}).get("primary_value")
        if isinstance(primary, dict) and primary.get("mean") is not None:
            off_policy_items.append((name, float(primary["mean"])))
    if off_policy_items:
        off_policy_items.sort(key=lambda item: item[1], reverse=True)
        rankings["off_policy"] = [
            {"rank": index + 1, "agent": name, "score": round(score, 6)}
            for index, (name, score) in enumerate(off_policy_items)
        ]

    if "reward" in perspectives and not off_policy_items:
        rankings["reward"] = _rank(
            lambda res: res.get("cumulative_reward", {}).get("mean", 0),
            reverse=True,
        )
    if "regret" in perspectives and not off_policy_items:
        rankings["regret"] = _rank(
            lambda res: res.get("cumulative_regret", {}).get("mean", float("inf")),
            reverse=False,
        )
    if "efficiency" in perspectives:
        rankings["efficiency"] = _rank(
            lambda res: res.get("time", {}).get("total_seconds_mean", float("inf")),
            reverse=False,
        )
    if "ranking" in perspectives and not off_policy_items:
        rankings["hit_rate"] = _rank(
            lambda res: (
                res.get("perspectives", {}).get("ranking", {}).get("hit_rate", {}).get("mean", 0)
            ),
            reverse=True,
        )
    if "fairness" in perspectives and not off_policy_items:
        rankings["user_fairness"] = _rank(
            lambda res: (
                res.get("perspectives", {})
                .get("fairness", {})
                .get("reward_gini", {})
                .get("mean", 1.0)
            ),
            reverse=False,
        )
    if "diversity" in perspectives and not off_policy_items:
        rankings["diversity"] = _rank(
            lambda res: (
                res.get("perspectives", {})
                .get("diversity", {})
                .get("gini_simpson", {})
                .get("mean", 0)
            ),
            reverse=True,
        )
    if "cold_start" in perspectives and not off_policy_items:
        rankings["cold_start"] = _rank(
            lambda res: (
                res.get("perspectives", {})
                .get("cold_start", {})
                .get("cold_start_reward", {})
                .get("mean", 0)
            ),
            reverse=True,
        )
    return rankings


def run_evaluation(
    dataset: str,
    agents: Sequence[str],
    *,
    n_steps: int = 5000,
    n_runs: int = 5,
    n_arms: int = 10,
    n_users: int = 0,
    n_items: int = 0,
    dim: Optional[int] = None,
    data_dir: Optional[str] = None,
    dataset_params: Optional[Dict[str, Any]] = None,
    agent_params: Optional[Dict[str, Dict[str, Any]]] = None,
    perspectives: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    reward_mode: str = "lookup",
    mode: str = "step",
    arrival_name: str = "uniform",
    arrival_params: Optional[Dict[str, Any]] = None,
    participation_name: Optional[str] = None,
    participation_params: Optional[Dict[str, Any]] = None,
    update_at: str = UPDATE_AT_ROUND_END,
    feedback_policy: Optional[Mapping[str, Any]] = None,
    task_schedule_name: Optional[str] = "sequential",
    task_schedule_params: Optional[Dict[str, Any]] = None,
    task_schedule_seed: Optional[int] = None,
    task_set_n_rounds: Optional[int] = None,
    decision_barrier: str = "task_set",
    feedback_release: str = "task_set_end",
    require_native_batch: bool = False,
    replay_config: Optional[Mapping[str, Any]] = None,
    environment_name: Optional[str] = None,
    environment_params: Optional[Dict[str, Any]] = None,
    bundled_data_dir: Optional[Path] = None,
    search_preprocessed: bool = True,
    fallback_data_dir: Optional[str] = "/data",
    log_to_stderr: bool = True,
    _reset_agent: bool = True,
    _default_synthetic_seed: Optional[int] = 0,
    _allow_legacy_immediate: bool = False,
    _include_run_records: bool = False,
) -> Dict[str, Any]:
    """Run a full benchmark for one dataset.

    Parameters
    ----------
    mode : {"step", "round", "task_set", "replay"}
        ``step`` runs the legacy one-user-per-step loop. ``round`` samples a
        participating user subset each round via a registered
        :class:`ParticipationModel` and updates at the round boundary.
        ``task_set`` uses the generic task-set protocol, while ``replay``
        consumes chronological logged bandit feedback.
    participation_name, participation_params, update_at
        See :func:`run_single_evaluation`. Only consulted when ``mode='round'``.
    """
    if mode not in VALID_EVAL_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_EVAL_MODES)}, got '{mode}'")
    if mode == "round" and not participation_name:
        raise ValueError("mode='round' requires participation_name")
    if mode == "round" and update_at == UPDATE_AT_IMMEDIATE and not _allow_legacy_immediate:
        raise ValueError(
            "event-level update_at='immediate' is not supported by the current runtime"
        )
    if mode not in {"round", "task_set"} and feedback_policy:
        raise ValueError("feedback_policy is supported only in round/task_set modes")
    if mode == "task_set" and not task_schedule_name:
        raise ValueError("mode='task_set' requires task_schedule_name")
    if task_set_n_rounds is not None and int(task_set_n_rounds) <= 0:
        raise ValueError("task_set_n_rounds must be positive")
    replay = ReplayEvaluationConfig.from_dict(replay_config)
    if perspectives is None:
        perspectives = (
            ["off_policy", "efficiency"]
            if mode == "replay"
            else ["reward", "regret", "efficiency", "ranking"]
        )
    replay_perspectives = {"off_policy", "efficiency"}
    if mode == "replay":
        unsupported = set(perspectives) - replay_perspectives
        if unsupported:
            raise ValueError(
                "mode='replay' supports only off_policy/efficiency perspectives; "
                f"counterfactual metrics are unavailable: {sorted(unsupported)}"
            )
    elif "off_policy" in perspectives:
        raise ValueError("the off_policy perspective requires mode='replay'")
    requested_n_runs = n_runs
    if seeds is None:
        seeds = list(range(n_runs))
    else:
        seeds = list(seeds)
        requested_n_runs = len(seeds)
        n_runs = len(seeds)

    agent_param_map = {name: dict(params or {}) for name, params in (agent_params or {}).items()}

    # Share one dataset even when workers see different subsets of replicate seeds.
    if (
        _default_synthetic_seed is not None
        and dataset == "synthetic"
        and dataset not in list_datasets()
    ):
        dataset_params = {"seed": _default_synthetic_seed, **(dataset_params or {})}

    data = load_benchmark_dataset(
        dataset,
        data_dir=data_dir,
        n_users=n_users,
        n_items=n_items,
        dataset_params=dataset_params,
        bundled_data_dir=bundled_data_dir,
        search_preprocessed=search_preprocessed,
        fallback_data_dir=fallback_data_dir,
        log_to_stderr=log_to_stderr,
    )

    results: Dict[str, Dict[str, Any]] = {}
    run_records: Dict[str, List[Dict[str, Any]]] = {}
    component_seed_records: Dict[str, List[Dict[str, Any]]] = {}
    completed_runs: Dict[str, int] = {}
    failed_runs: Dict[str, int] = {}
    failures: Dict[str, List[Dict[str, Any]]] = {}
    observed_evaluation_specs: List[Dict[str, Any]] = []
    wall_start = time.perf_counter()

    for agent_name in agents:
        agent_runs = []
        agent_failures: List[Dict[str, Any]] = []
        for seed in seeds:
            try:
                run_result = run_single_evaluation(
                    agent_name,
                    data,
                    n_arms=n_arms,
                    n_steps=n_steps,
                    seed=seed,
                    perspectives=perspectives,
                    reward_mode=reward_mode,
                    dim=dim,
                    agent_extra_params=agent_param_map.get(agent_name),
                    mode=mode,
                    arrival_name=arrival_name,
                    arrival_params=arrival_params,
                    participation_name=participation_name,
                    participation_params=participation_params,
                    update_at=update_at,
                    feedback_policy=feedback_policy,
                    _allow_legacy_immediate=_allow_legacy_immediate,
                    task_schedule_name=task_schedule_name,
                    task_schedule_params=task_schedule_params,
                    task_schedule_seed=task_schedule_seed,
                    task_set_n_rounds=task_set_n_rounds,
                    decision_barrier=decision_barrier,
                    feedback_release=feedback_release,
                    require_native_batch=require_native_batch,
                    replay_config=replay.to_dict(),
                    environment_name=environment_name,
                    environment_params=environment_params,
                    reset_agent=_reset_agent,
                )
                agent_runs.append(run_result)
                component_seed_records.setdefault(agent_name, []).append(
                    dict(run_result.get("component_seeds") or {})
                )
                if isinstance(run_result.get("evaluation_spec"), Mapping):
                    observed_evaluation_specs.append(run_result["evaluation_spec"])
                if log_to_stderr:
                    if mode == "replay":
                        reward = run_result["raw_metrics"]["off_policy"].get("primary_value")
                        reward_label = f"ope={reward}" if reward is not None else "ope=unavailable"
                    else:
                        reward = (
                            run_result["raw_metrics"].get("reward", {}).get("cumulative_reward", 0)
                        )
                        reward_label = f"reward={reward:.1f}"
                    total_time = run_result["raw_metrics"].get("time", {}).get("total_seconds", 0)
                    print(
                        f"  [{agent_name}] seed={seed}: {reward_label}, time={total_time:.2f}s",
                        file=sys.stderr,
                    )
            except Exception as exc:
                agent_failures.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                if log_to_stderr:
                    print(f"  [{agent_name}] seed={seed}: FAILED - {exc}", file=sys.stderr)
        completed_runs[agent_name] = len(agent_runs)
        failed_runs[agent_name] = len(agent_failures)
        if agent_failures:
            failures[agent_name] = agent_failures
        if agent_runs:
            aggregate_rounds = (task_set_n_rounds or n_steps) if mode == "task_set" else n_steps
            results[agent_name] = aggregate_runs(agent_runs, perspectives, aggregate_rounds)
            if _include_run_records:
                run_records[agent_name] = agent_runs

    total_wall = time.perf_counter() - wall_start
    effective_n_runs = min(completed_runs.values(), default=0)
    resolved_environment_name = (
        "logged_feedback_stream"
        if mode == "replay"
        else _resolve_environment_name(data, environment_name)
    )
    if observed_evaluation_specs:
        evaluation_spec = observed_evaluation_specs[0]
        if any(spec != evaluation_spec for spec in observed_evaluation_specs[1:]):
            raise ValueError("successful runs disagree on machine-readable evaluation semantics")
    else:
        evaluation_spec = normalize_evaluation_spec(
            {"spec_source": "unavailable_no_successful_run"},
            environment_name=resolved_environment_name,
            n_arms=n_arms,
        )
    stream_digests = summarize_paired_streams(
        results,
        requested_agents=agents,
        seeds=seeds,
    )
    meta = {
        "dataset": dataset,
        "agents": list(agents),
        "n_steps": n_steps,
        "horizon_unit": (
            "logged_events"
            if mode == "replay"
            else "logical_rounds"
            if mode in {"round", "task_set"}
            else "environment_steps"
        ),
        "n_runs": effective_n_runs,
        "requested_n_runs": requested_n_runs,
        "seeds": list(seeds),
        "n_arms": n_arms,
        "n_users": n_users,
        "n_items": n_items,
        "dim": dim,
        "requested_shape": {"n_users": n_users, "n_items": n_items, "dim": dim},
        "dataset_identity": _resolved_dataset_identity(
            data,
            requested_name=dataset,
            dataset_params=dataset_params,
            requested_dim=dim,
        ),
        "dataset_params": dict(dataset_params or {}),
        "agent_params": agent_param_map,
        "reward_mode": "logged_feedback" if mode == "replay" else reward_mode,
        "arrival": {
            "name": arrival_name,
            "params": dict(arrival_params or {}),
        },
        "perspectives": list(perspectives),
        "completed_runs": completed_runs,
        "failed_runs": failed_runs,
        "total_wall_time_seconds": round(total_wall, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "arena_revision": os.environ.get("BANDIT_EVAL_ARENA_REVISION", "source"),
        "evaluator_commit": _source_git_commit(),
        "evaluator_dirty": _source_git_dirty(),
        "mode": mode,
        "evaluation_spec": evaluation_spec,
        "stream_digests": stream_digests,
        "component_seeds": {
            "schema_version": SEED_DERIVATION_SCHEMA_VERSION,
            "per_agent": component_seed_records,
        },
        "environment": (
            {
                "name": "logged_feedback_stream",
                "requested_name": "logged_feedback_stream",
                "params": {},
            }
            if mode == "replay"
            else {
                "name": resolved_environment_name,
                "requested_name": environment_name or "auto",
                "params": dict(environment_params or {}),
            }
        ),
    }
    if mode == "round":
        meta["participation"] = {
            "name": participation_name,
            "params": dict(participation_params or {}),
            "update_at": update_at,
        }
        from .metrics.round_evaluator import FeedbackPolicy

        meta["feedback"] = FeedbackPolicy.from_config(
            feedback_policy,
            legacy_update_at=update_at,
            allow_legacy_immediate=_allow_legacy_immediate,
        ).to_dict()
    elif mode == "task_set":
        from .core.feedback import FeedbackPolicy

        meta["task_schedule"] = {
            "name": task_schedule_name,
            "seed": task_schedule_seed,
            "params": dict(task_schedule_params or {}),
            "n_rounds": task_set_n_rounds or n_steps,
            "decision_barrier": decision_barrier,
            "feedback_release": feedback_release,
            "feedback": FeedbackPolicy.from_config(
                feedback_policy,
                legacy_feedback_release=feedback_release,
                allow_event=True,
            ).to_dict(),
            "require_native_batch": bool(require_native_batch),
        }
    elif mode == "replay":
        meta["replay"] = replay.to_dict()
        meta["replay"]["candidate_count"] = "source_defined"
    report = {
        "meta": meta,
        "results": results,
        "rankings": compute_rankings(results, perspectives),
        "failures": failures,
    }
    if _include_run_records:
        report["_run_records"] = run_records
    return attach_arena_metadata(report)


def print_summary(report: Dict[str, Any], *, file=None) -> None:
    """Print a concise benchmark summary."""
    stream = file or sys.stderr
    meta = report["meta"]
    results = report["results"]
    rankings = report["rankings"]
    requested_runs = meta.get("requested_n_runs", meta.get("n_runs", 0))
    completed_runs = meta.get("completed_runs", {})
    runs_label = str(meta.get("n_runs", requested_runs))
    if requested_runs != meta.get("n_runs", requested_runs):
        runs_label = f"{meta.get('n_runs', 0)}/{requested_runs}"

    if meta.get("mode") == "replay":
        replay_config = meta.get("replay", {})
        primary_name = replay_config.get("primary_estimator", "replay")
        print(f"\n{'=' * 78}", file=stream)
        print("  Logged Bandit Replay / Off-Policy Evaluation", file=stream)
        print(
            f"  Dataset: {meta['dataset']}  |  max events={meta['n_steps']}  |  "
            f"Runs={runs_label}  |  primary={primary_name}",
            file=stream,
        )
        print(f"{'=' * 78}", file=stream)
        print(
            f"  {'Agent':<18} {'OPE value':>14} {'Match rate':>14} {'ESS':>12} {'Time(s)':>10}",
            file=stream,
        )
        print(f"  {'-' * 72}", file=stream)
        for name in sorted(results):
            off_policy = results[name].get("off_policy", {})
            primary = off_policy.get("primary_value") or {}
            diagnostics = off_policy.get("diagnostics", {})
            value = primary.get("mean")
            match = diagnostics.get("match_rate", {}).get("mean", 0.0)
            ess = diagnostics.get("effective_sample_size", {}).get("mean", 0.0)
            total_time = results[name].get("time", {}).get("total_seconds_mean", 0.0)
            value_text = "N/A" if value is None else f"{value:.6f}"
            print(
                f"  {name:<18} {value_text:>14} {match:>14.4f} {ess:>12.1f} {total_time:>10.2f}",
                file=stream,
            )
        ranking = rankings.get("off_policy", [])
        if ranking:
            print("\n  Ranking (off-policy primary value):", file=stream)
            for entry in ranking[:5]:
                print(
                    f"    #{entry['rank']} {entry['agent']} ({entry['score']:.6f})",
                    file=stream,
                )
        print(f"\n{'=' * 78}\n", file=stream)
        return

    print(f"\n{'=' * 70}", file=stream)
    print("  Bandit Evaluation Report", file=stream)
    print(
        f"  Dataset: {meta['dataset']}  |  T={meta['n_steps']}  |  "
        f"Runs={runs_label}  |  Arms={meta['n_arms']}",
        file=stream,
    )
    print(f"  Perspectives: {', '.join(meta['perspectives'])}", file=stream)
    print(f"  Total wall time: {meta['total_wall_time_seconds']:.1f}s", file=stream)
    if completed_runs and any(completed != requested_runs for completed in completed_runs.values()):
        detail = ", ".join(
            f"{agent}={completed}/{requested_runs}"
            for agent, completed in sorted(completed_runs.items())
        )
        print(f"  Successful runs: {detail}", file=stream)
    print(f"{'=' * 70}", file=stream)

    header = (
        f"  {'Agent':<15} {'Cum.Reward':>12} {'Cum.Regret':>12} {'Time(s)':>10} {'HitRate':>10}"
    )
    print(f"\n{header}", file=stream)
    print(f"  {'-' * 59}", file=stream)
    for name in sorted(results.keys()):
        res = results[name]
        reward = res.get("cumulative_reward", {}).get("mean", 0)
        regret = res.get("cumulative_regret", {}).get("mean", 0)
        total_time = res.get("time", {}).get("total_seconds_mean", 0)
        hit_rate = res.get("perspectives", {}).get("ranking", {}).get("hit_rate", {}).get("mean", 0)
        print(
            f"  {name:<15} {reward:>12.1f} {regret:>12.1f} {total_time:>10.2f} {hit_rate:>10.4f}",
            file=stream,
        )

    for ranking_name, ranking in rankings.items():
        print(f"\n  Ranking ({ranking_name}):", file=stream)
        for entry in ranking[:5]:
            print(f"    #{entry['rank']} {entry['agent']}", file=stream)

    print(f"\n{'=' * 70}\n", file=stream)
