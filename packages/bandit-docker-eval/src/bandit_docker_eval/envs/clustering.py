"""
Multi-user clustering bandit environments.

- ``ClusteringBanditEnv``: users share theta within latent clusters.
- ``HeterogeneousItemEnv``: both users and items have latent clusters.
"""

from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.distributions import (
    _sample_gmm_base,
    normalize_rows,
    sample_feature_matrix,
    sample_feature_vector,
)
from ..core.env import BaseEnvironment
from ..core.types import ArmContext, ObservationBatch, StepResult, TaskSet
from ._task_set import TaskSetBatchToken, public_context, validate_token, validated_actions
from .arrival import BaseArrival, create_arrival


def _validate_reward_link(reward_link: str) -> str:
    reward_link = reward_link.lower()
    if reward_link not in {"identity", "sigmoid", "tanh", "exp", "softplus"}:
        raise ValueError(
            "reward_link must be one of: identity, sigmoid, tanh, exp, softplus"
        )
    return reward_link


def _validate_reward_model(reward_model: str) -> str:
    reward_model = reward_model.lower()
    if reward_model not in {"linear", "generalized_linear"}:
        raise ValueError("reward_model must be 'linear' or 'generalized_linear'")
    return reward_model


def _normalize_feedback_type(value: str, *, field: str) -> str:
    normalized = value.lower()
    if normalized == "bernoulli":
        normalized = "binary"
    if normalized == "noiseless":
        normalized = "deterministic"
    if normalized not in {
        "deterministic",
        "deterministic_unclipped",
        "continuous",
        "continuous_unclipped",
        "binary",
    }:
        raise ValueError(
            f"{field} must be 'deterministic', 'deterministic_unclipped', "
            "'continuous', 'continuous_unclipped', or 'binary' "
            "('noiseless' and 'bernoulli' are accepted as aliases)"
        )
    return normalized


def _validate_feedback_type(
    feedback_type: Optional[str], reward_distribution: str
) -> str:
    """Resolve the canonical observation type and its legacy alias."""
    legacy = _normalize_feedback_type(reward_distribution, field="reward_distribution")
    if feedback_type is None:
        return legacy
    canonical = _normalize_feedback_type(feedback_type, field="feedback_type")
    # ``continuous`` is the historical constructor default, so a new explicit
    # feedback_type is allowed to override it. Non-default legacy values must
    # agree to avoid ambiguous configurations.
    if legacy != "continuous" and legacy != canonical:
        raise ValueError("feedback_type conflicts with reward_distribution")
    return canonical


def _legacy_reward_distribution(feedback_type: str) -> str:
    if feedback_type == "binary":
        return "bernoulli"
    return feedback_type


def _feedback_bounds(feedback_type: str) -> Optional[list]:
    if feedback_type in {"deterministic_unclipped", "continuous_unclipped"}:
        return None
    return [0.0, 1.0]


def _uses_continuous_noise(feedback_type: str) -> bool:
    return feedback_type in {"continuous", "continuous_unclipped"}


def _protocol_reward_spec(
    *,
    reward_model: str,
    reward_link: str,
    feedback_type: str,
    noise_model: str,
    noise_scale: float,
) -> Dict[str, Any]:
    expected_mode = (
        "linear_score"
        if reward_model == "linear"
        else f"generalized_linear_score:{reward_link}"
    )
    observed_modes = {
        "binary": "bernoulli_sample_from_expected_reward",
        "deterministic": "clipped_expected_reward",
        "deterministic_unclipped": "expected_reward",
        "continuous": "clipped_noisy_expected_reward",
        "continuous_unclipped": "noisy_expected_reward",
    }
    if feedback_type == "binary":
        effective_noise_model = "bernoulli"
        effective_noise_scale = 0.0
    elif _uses_continuous_noise(feedback_type):
        effective_noise_model = noise_model
        effective_noise_scale = noise_scale
    else:
        effective_noise_model = "none"
        effective_noise_scale = 0.0
    return {
        "expected_reward_mode": expected_mode,
        "observed_reward_mode": observed_modes[feedback_type],
        "feedback_type": feedback_type,
        "noise_model": effective_noise_model,
        "noise_scale": effective_noise_scale,
        "clipped": feedback_type in {"deterministic", "continuous"},
        "regret_definition": "pseudo",
        "comparator": "maximum_conditional_mean_in_event_menu",
    }


_CANDIDATE_POLICIES = frozenset({"fixed_pool", "fresh"})


def _validate_candidate_policy(value: str) -> str:
    normalized = str(value).lower()
    if normalized not in _CANDIDATE_POLICIES:
        raise ValueError(
            f"candidate_policy must be one of {sorted(_CANDIDATE_POLICIES)}, got {value!r}"
        )
    return normalized


def _validate_noise_model(noise_model: str) -> str:
    noise_model = noise_model.lower()
    if noise_model not in {"gaussian", "laplace", "uniform"}:
        raise ValueError("noise_model must be gaussian, laplace, or uniform")
    return noise_model


def _apply_link(values: np.ndarray, reward_link: str) -> np.ndarray:
    if reward_link == "identity":
        return values
    if reward_link == "sigmoid":
        clipped = np.clip(values, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    if reward_link == "tanh":
        return np.tanh(values)
    if reward_link == "exp":
        return np.exp(np.clip(values, -60.0, 60.0))
    if reward_link == "softplus":
        return np.log1p(np.exp(np.clip(values, -60.0, 60.0)))
    raise ValueError(f"Unknown reward_link '{reward_link}'")


def _sample_reward_noise(rng: np.random.RandomState, noise_scale: float, noise_model: str) -> float:
    if noise_scale <= 0:
        return 0.0
    if noise_model == "gaussian":
        return float(rng.randn() * noise_scale)
    if noise_model == "laplace":
        return float(rng.laplace(scale=noise_scale, size=1)[0])
    if noise_model == "uniform":
        return float(rng.uniform(-noise_scale, noise_scale))
    raise ValueError(f"Unknown noise_model '{noise_model}'")


def _bernoulli_probabilities(values: np.ndarray) -> np.ndarray:
    """Validate expected rewards as Bernoulli probabilities."""
    probabilities = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(probabilities)):
        raise ValueError("Bernoulli reward probabilities must be finite")
    tolerance = 1e-12
    if np.any(probabilities < -tolerance) or np.any(probabilities > 1.0 + tolerance):
        raise ValueError(
            "Bernoulli reward probabilities must lie in [0, 1]; "
            "use reward_model='generalized_linear' with reward_link='sigmoid' "
            "when raw scores are not probabilities"
        )
    return np.clip(probabilities, 0.0, 1.0)


def _sample_observed_reward(
    rng: np.random.RandomState,
    mean_reward: float,
    feedback_type: str,
    noise_scale: float,
    noise_model: str,
) -> float:
    if feedback_type == "binary":
        return float(rng.binomial(1, mean_reward))
    if feedback_type == "deterministic":
        return float(np.clip(mean_reward, 0.0, 1.0))
    if feedback_type == "deterministic_unclipped":
        return float(mean_reward)
    noisy_reward = mean_reward + _sample_reward_noise(rng, noise_scale, noise_model)
    if feedback_type == "continuous":
        return float(np.clip(noisy_reward, 0.0, 1.0))
    return float(noisy_reward)


def _apply_rbf_features(features: np.ndarray, kernel_state: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    weights, bias = kernel_state
    return np.sqrt(2.0 / weights.shape[1]) * np.cos(features @ weights + bias)


def _init_context_transform(
    rng: np.random.RandomState,
    input_dim: int,
    kernel_type: Optional[str],
    kernel_params: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[Tuple[np.ndarray, np.ndarray]]]:
    kernel_type = kernel_type.lower() if isinstance(kernel_type, str) else None
    if kernel_type is None:
        return None, None
    if kernel_type != "rbf":
        raise ValueError("kernel_type must be 'rbf'")
    params = dict(kernel_params or {})
    random_features = int(params.get("random_features", 128))
    gamma = float(params.get("gamma", 1.0))
    if random_features <= 0:
        raise ValueError("kernel_params.random_features must be positive")
    if gamma <= 0:
        raise ValueError("kernel_params.gamma must be positive")
    weights = rng.normal(loc=0.0, scale=np.sqrt(2.0 * gamma), size=(input_dim, random_features))
    bias = rng.uniform(0.0, 2.0 * np.pi, size=random_features)
    return kernel_type, (weights, bias)


def _project_features(
    features: np.ndarray,
    kernel_type: Optional[str],
    kernel_state: Optional[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    if kernel_type is None:
        return features
    if kernel_type == "rbf":
        return _apply_rbf_features(features, kernel_state)
    raise ValueError(f"Unknown kernel_type '{kernel_type}'")


def _noncontextual_projection(dim: int) -> np.ndarray:
    axis = np.ones(dim)
    norm = float(np.linalg.norm(axis))
    if norm <= 0:
        return axis
    return axis / norm


def _balanced_cluster_ids(n_entities: int, n_clusters: int) -> np.ndarray:
    cluster_ids = np.zeros(n_entities, dtype=int)
    per = n_entities // n_clusters
    for cluster_id in range(n_clusters):
        start = cluster_id * per
        stop = (cluster_id + 1) * per if cluster_id < n_clusters - 1 else n_entities
        cluster_ids[start:stop] = cluster_id
    return cluster_ids


def _validate_cluster_frequencies(
    cluster_frequencies: Optional[Sequence[float]],
    n_clusters: int,
) -> Optional[np.ndarray]:
    if cluster_frequencies is None:
        return None

    freqs = np.asarray(cluster_frequencies, dtype=float)
    if freqs.ndim != 1 or len(freqs) != n_clusters:
        raise ValueError(f"cluster_frequencies must have length {n_clusters}")
    if np.any(~np.isfinite(freqs)):
        raise ValueError("cluster_frequencies must be finite")
    if np.any(freqs < 0):
        raise ValueError("cluster_frequencies must be non-negative")
    total = float(freqs.sum())
    if total <= 0:
        raise ValueError("cluster_frequencies must sum to a positive value")
    return freqs / total


def _sample_cluster_thetas(
    cluster_ids: np.ndarray,
    cluster_centres: np.ndarray,
    cluster_component_bases: Optional[np.ndarray],
    rng: np.random.RandomState,
    distribution: str,
    params: Optional[Dict[str, Any]],
    scale: float = 1.0,
) -> np.ndarray:
    if distribution != "gmm":
        return cluster_centres[cluster_ids].copy()
    if cluster_component_bases is None:
        raise ValueError("GMM sampling requires cluster_component_bases")
    component_std = float((params or {}).get("component_std", 0.35))
    if component_std < 0.0:
        raise ValueError("component_std must be non-negative")
    return normalize_rows(
        cluster_component_bases[cluster_ids]
        + rng.randn(cluster_ids.shape[0], cluster_centres.shape[1]) * component_std,
        scale=scale,
    )


def _sample_cluster_ids(
    n_users: int,
    n_clusters: int,
    rng: np.random.RandomState,
    cluster_frequencies: Optional[Sequence[float]] = None,
    sample: bool = False,
) -> np.ndarray:
    frequencies = _validate_cluster_frequencies(cluster_frequencies, n_clusters)
    if frequencies is None:
        frequencies = np.full(n_clusters, 1.0 / n_clusters, dtype=float)
    if n_users < 0:
        raise ValueError("n_users must be non-negative")
    if n_users == 0:
        return np.zeros(0, dtype=int)
    if not sample:
        target_counts = np.floor(frequencies * n_users).astype(int)
        remainder = frequencies * n_users - target_counts
        remaining = int(n_users - target_counts.sum())
        if remaining < 0:
            raise ValueError("cluster frequencies rounding produced too many users")
        if remaining > 0:
            extra = np.argsort(-remainder)[:remaining]
            target_counts[extra] += 1
        cluster_ids = np.empty(n_users, dtype=int)
        cursor = 0
        for cluster_id, count in enumerate(target_counts):
            end = cursor + int(count)
            cluster_ids[cursor:end] = cluster_id
            cursor = end
        return cluster_ids
    return rng.choice(np.arange(n_clusters), size=n_users, replace=True, p=frequencies)


def _sample_cluster_centers(
    n_clusters: int,
    dim: int,
    rng: np.random.RandomState,
    *,
    distribution: str = "normal",
    params: Optional[Dict[str, Any]] = None,
    scale: float = 1.0,
    gap: float = 0.0,
    max_tries: int = 10000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    params = params or {}
    if n_clusters <= 0:
        return np.empty((0, dim), dtype=float), None

    if gap <= 0.0:
        if distribution == "gmm":
            component_bases = _sample_gmm_base(n_clusters, dim, rng, params)
            return (
                normalize_rows(component_bases, scale=scale),
                component_bases,
            )
        return (
            sample_feature_matrix(
                n_clusters,
                dim,
                rng,
                distribution=distribution,
                params=params,
                scale=scale,
            ),
            None,
        )

    gap = float(gap)
    if gap < 0.0:
        raise ValueError("cluster_theta_gap must be non-negative")
    max_tries = int(max_tries)
    if max_tries <= 0:
        raise ValueError("cluster_theta_gap_max_tries must be positive")

    if distribution == "gmm":
        component_std = float(params.get("component_std", 0.35))
        component_std_gap_ratio = float(params.get("component_std_gap_ratio", 1.0))
        if component_std < 0.0:
            raise ValueError("component_std must be non-negative")
        if component_std_gap_ratio <= 0.0:
            raise ValueError("component_std_gap_ratio must be positive")
        if component_std > gap / component_std_gap_ratio:
            raise ValueError(
                "component_std is too large relative to cluster_theta_gap and component_std_gap_ratio"
            )

        centres = []
        component_bases = []
        attempts = 0
        for _ in range(n_clusters):
            while True:
                attempts += 1
                if attempts > max_tries:
                    raise ValueError("Failed to sample centers satisfying cluster_theta_gap")
                component_base = _sample_gmm_base(1, dim, rng, params)[0]
                candidate = normalize_rows(component_base.reshape(1, -1), scale=scale)[0]
                if not centres:
                    centres.append(candidate)
                    component_bases.append(component_base)
                    break
                distances = np.linalg.norm(np.stack(centres) - candidate, axis=1)
                if np.all(distances >= gap):
                    centres.append(candidate)
                    component_bases.append(component_base)
                    break
        return np.asarray(centres, dtype=float), np.asarray(component_bases, dtype=float)

    centers = []
    attempts = 0
    for _ in range(n_clusters):
        while True:
            attempts += 1
            if attempts > max_tries:
                raise ValueError("Failed to sample centers satisfying cluster_theta_gap")
            candidate = sample_feature_matrix(
                1,
                dim,
                rng,
                distribution=distribution,
                params=params,
                scale=scale,
            )[0]

            if not centers:
                centers.append(candidate)
                break

            distances = np.linalg.norm(np.stack(centers) - candidate, axis=1)
            if np.all(distances >= gap):
                centers.append(candidate)
                break

    return np.asarray(centers, dtype=float), None


class ClusteringBanditEnv(BaseEnvironment):
    """Standard multi-user clustering bandit environment."""

    def __init__(
        self,
        n_arms: int = 25,
        dim: int = 20,
        n_users: int = 50,
        n_clusters: int = 5,
        total_arms: int = 200,
        noise_std: float = 1.0,
        noise_scale: Optional[float] = None,
        noise_model: str = "gaussian",
        theta_scale: float = 1.0,
        theta_distribution: str = "normal",
        theta_distribution_params: Optional[Dict[str, Any]] = None,
        item_distribution: str = "normal",
        item_distribution_params: Optional[Dict[str, Any]] = None,
        candidate_policy: str = "fixed_pool",
        cluster_frequencies: Optional[Sequence[float]] = None,
        cluster_theta_gap: float = 0.0,
        cluster_theta_gap_max_tries: int = 10000,
        cluster_frequency_sampling: bool = False,
        reward_model: str = "linear",
        reward_link: str = "identity",
        reward_distribution: str = "continuous",
        feedback_type: Optional[str] = None,
        noncontextual: bool = False,
        kernel_type: Optional[str] = None,
        kernel_params: Optional[Dict[str, Any]] = None,
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        data: Optional[Any] = None,
        arrival_seed: Optional[int] = None,
    ):
        for name, value in (
            ("n_arms", n_arms),
            ("dim", dim),
            ("n_users", n_users),
            ("n_clusters", n_clusters),
            ("total_arms", total_arms),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        candidate_policy = _validate_candidate_policy(candidate_policy)
        if candidate_policy == "fixed_pool" and n_arms > total_arms:
            raise ValueError(f"n_arms ({n_arms}) must not exceed total_arms ({total_arms})")
        if theta_scale < 0:
            raise ValueError("theta_scale must be non-negative")
        if cluster_theta_gap < 0:
            raise ValueError("cluster_theta_gap must be non-negative")
        if cluster_theta_gap_max_tries <= 0:
            raise ValueError("cluster_theta_gap_max_tries must be positive")

        self._n_arms = int(n_arms)
        self._raw_dim = int(dim)
        self._n_users = int(n_users)
        self._n_clusters = int(n_clusters)
        self._total_arms = int(total_arms)
        self._reward_model = _validate_reward_model(reward_model)
        self._reward_link = _validate_reward_link(reward_link)
        self._feedback_type = _validate_feedback_type(feedback_type, reward_distribution)
        self._reward_distribution = _legacy_reward_distribution(self._feedback_type)
        self._noncontextual = bool(noncontextual)
        self._kernel_type = kernel_type.lower() if isinstance(kernel_type, str) else None
        self._kernel_params = dict(kernel_params or {})
        if noise_scale is None:
            self._noise_scale = float(noise_std)
        else:
            self._noise_scale = float(noise_scale)
        self._noise_model = _validate_noise_model(noise_model)
        if self._noise_scale < 0:
            raise ValueError("noise_scale must be non-negative")
        self._noise_std = self._noise_scale
        self._rng = np.random.RandomState(seed)
        self._theta_distribution = theta_distribution
        self._theta_distribution_params = dict(theta_distribution_params or {})
        self._item_distribution = item_distribution
        self._item_distribution_params = dict(item_distribution_params or {})
        self._candidate_policy = candidate_policy
        self._data_name = None if data is None else str(data.name or "unknown")
        self._cluster_frequencies = _validate_cluster_frequencies(
            cluster_frequencies, n_clusters
        )
        if self._cluster_frequencies is None:
            self._cluster_frequencies = np.full(n_clusters, 1.0 / n_clusters, dtype=float)
        self._cluster_frequency_sampling = bool(cluster_frequency_sampling)
        self._cluster_theta_gap = float(cluster_theta_gap)
        self._cluster_theta_gap_max_tries = int(cluster_theta_gap_max_tries)

        self._kernel_type, self._kernel_state = _init_context_transform(
            self._rng, self._raw_dim, self._kernel_type, self._kernel_params
        )
        data_cluster_ids = None
        if data is not None:
            data_cluster_ids = data.meta.get("user_cluster_ids", data.meta.get("cluster_ids"))

        if data is not None and data_cluster_ids is not None:
            raw_arm_pool = np.asarray(data.item_features, dtype=float)
            raw_user_thetas = np.asarray(data.user_features, dtype=float)
            if raw_arm_pool.shape != (self._total_arms, self._raw_dim):
                raise ValueError(
                    "data.item_features must have shape "
                    f"({self._total_arms}, {self._raw_dim}), got {raw_arm_pool.shape}"
                )
            if raw_user_thetas.shape != (self._n_users, self._raw_dim):
                raise ValueError(
                    "data.user_features must have shape "
                    f"({self._n_users}, {self._raw_dim}), got {raw_user_thetas.shape}"
                )
            self._user_cluster_ids = np.asarray(data_cluster_ids, dtype=np.int64)
            if self._user_cluster_ids.shape != (self._n_users,):
                raise ValueError(
                    "synthetic cluster ids must have shape "
                    f"({self._n_users},), got {self._user_cluster_ids.shape}"
                )
            if np.any(self._user_cluster_ids < 0) or np.any(
                self._user_cluster_ids >= self._n_clusters
            ):
                raise ValueError(f"synthetic cluster ids must lie in [0, {self._n_clusters})")
            raw_centres = data.meta.get("centres")
            if raw_centres is None:
                raw_centres = np.stack(
                    [
                        raw_user_thetas[self._user_cluster_ids == cluster_id].mean(axis=0)
                        if np.any(self._user_cluster_ids == cluster_id)
                        else np.zeros(self._raw_dim, dtype=float)
                        for cluster_id in range(self._n_clusters)
                    ]
                )
            raw_centres = np.asarray(raw_centres, dtype=float)
            if raw_centres.shape != (self._n_clusters, self._raw_dim):
                raise ValueError(
                    "data.meta['centres'] must have shape "
                    f"({self._n_clusters}, {self._raw_dim}), got {raw_centres.shape}"
                )
            raw_component_bases = None
            self._state_source = "data_bundle"
        else:
            raw_arm_pool = sample_feature_matrix(
                total_arms,
                dim,
                self._rng,
                distribution=item_distribution,
                params=self._item_distribution_params,
            )
            raw_centres, raw_component_bases = _sample_cluster_centers(
                n_clusters,
                self._raw_dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
                scale=theta_scale,
                gap=self._cluster_theta_gap,
                max_tries=self._cluster_theta_gap_max_tries,
            )
            self._user_cluster_ids = _sample_cluster_ids(
                n_users,
                n_clusters,
                self._rng,
                cluster_frequencies=self._cluster_frequencies,
                sample=self._cluster_frequency_sampling,
            )
            raw_user_thetas = _sample_cluster_thetas(
                self._user_cluster_ids,
                raw_centres,
                raw_component_bases,
                self._rng,
                self._theta_distribution,
                self._theta_distribution_params,
                scale=theta_scale,
            )
            self._state_source = "generated"

        kernelized_arm_pool = _project_features(
            raw_arm_pool, self._kernel_type, self._kernel_state
        )
        self._dim = int(kernelized_arm_pool.shape[1]) if kernelized_arm_pool.ndim == 2 else self._raw_dim
        self._arm_pool = kernelized_arm_pool
        self._cluster_centres = _project_features(
            raw_centres,
            self._kernel_type,
            self._kernel_state,
        )
        self._cluster_component_bases = (
            None
            if raw_component_bases is None
            else _project_features(
                raw_component_bases,
                self._kernel_type,
                self._kernel_state,
            )
        )
        self._user_thetas = _project_features(
            raw_user_thetas,
            self._kernel_type,
            self._kernel_state,
        )

        self._noncontextual_projection = (
            _noncontextual_projection(self._dim) if self._noncontextual else None
        )
        self._arm_noncontextual_scores = (
            self._arm_pool @ self._noncontextual_projection
            if self._noncontextual
            else None
        )
        if self._noncontextual:
            self._user_noncontextual_scores = self._user_thetas @ self._noncontextual_projection

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                arrival,
                n_users=n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

        self._current_user: int = -1
        self._current_items: Optional[np.ndarray] = None
        self._current_indices: Optional[np.ndarray] = None
        self._current_context: Optional[ArmContext] = None
        self._generation: int = 0
        self._fresh_menu_counter: int = 0

    def _mean_scores(self, user_id: int, items: np.ndarray, ctx_meta: Dict[str, Any]) -> np.ndarray:
        user_theta = self._user_thetas[user_id]
        if not self._noncontextual:
            return items @ user_theta
        item_scores = np.asarray(ctx_meta["item_noncontextual_scores"], dtype=float)
        return item_scores * float(self._user_noncontextual_scores[user_id])

    @property
    def n_arms(self) -> int:
        return self._n_arms

    def get_protocol_spec(self) -> Dict[str, Any]:
        evaluation_type = (
            "simulation"
            if self._state_source == "generated" or self._data_name == "synthetic"
            else "semi_synthetic"
        )
        if self._candidate_policy == "fresh":
            candidate_spec = {
                "policy": "fresh_iid_menu",
                "scope": "interaction",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "interaction_unique_candidate_id",
                "source": f"generated_item_distribution:{self._item_distribution}",
            }
        else:
            candidate_spec = {
                "policy": "sample_without_replacement_from_fixed_pool",
                "scope": "interaction_menu_from_global_pool",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_item_id",
                "source": (
                    "data_bundle_item_factors"
                    if self._state_source == "data_bundle"
                    else f"generated_item_pool:{self._item_distribution}"
                ),
            }
        return {
            "evaluation_type": evaluation_type,
            "reward_spec": _protocol_reward_spec(
                reward_model=self._reward_model,
                reward_link=self._reward_link,
                feedback_type=self._feedback_type,
                noise_model=self._noise_model,
                noise_scale=self._noise_scale,
            ),
            "candidate_spec": candidate_spec,
            "cluster_spec": {
                "labels_available": True,
                "label_source": (
                    "data_bundle_user_cluster_ids"
                    if self._state_source == "data_bundle"
                    else "generated_latent_clusters"
                ),
                "labels_hash_scope": "complete_user_task_catalog",
            },
        }

    def _resolve_context(self, ctx: ArmContext, action: int) -> StepResult:
        uid = self._validate_task_id(ctx.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        n_available = int(ctx.features.shape[0])
        if not 0 <= action < n_available:
            raise ValueError(f"action={action} out of [0, {n_available})")

        items = ctx.features
        raw_scores = self._mean_scores(uid, items, ctx.meta)
        transformed = _apply_link(raw_scores, self._reward_link) if self._reward_model == "generalized_linear" else raw_scores
        expected_all = (
            _bernoulli_probabilities(transformed)
            if self._feedback_type == "binary"
            else transformed
        )
        mean_r = float(expected_all[action])
        reward = _sample_observed_reward(
            self._rng,
            mean_r,
            self._feedback_type,
            self._noise_scale,
            self._noise_model,
        )
        opt_action = int(np.argmax(expected_all))
        opt_reward = float(expected_all[opt_action])

        cluster = int(self._user_cluster_ids[uid])
        idx = ctx.meta.get("item_indices")
        candidate_ids = ctx.meta.get("candidate_ids")

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "mean_reward": mean_r,
                "expected_reward": mean_r,
                "observed_reward": reward,
                "user_id": uid,
                "true_cluster": cluster,
                "item_indices": list(idx) if idx is not None else None,
                "candidate_ids": (
                    list(candidate_ids) if candidate_ids is not None else None
                ),
                "candidate_policy": self._candidate_policy,
                "mean_arm_reward": float(np.mean(expected_all)),
                "reward_distribution": self._reward_distribution,
                "feedback_type": self._feedback_type,
                "feedback_bounds": _feedback_bounds(self._feedback_type),
                "noise_scale": (
                    self._noise_scale if _uses_continuous_noise(self._feedback_type) else 0.0
                ),
                "configured_noise_scale": self._noise_scale,
                "noise_model": self._noise_model,
            },
        )

    def get_ground_truth(self) -> Dict[str, Any]:
        return {
            "user_cluster_ids": self._user_cluster_ids.copy(),
            "user_thetas": self._user_thetas.copy(),
            "cluster_centres": self._cluster_centres.copy(),
            "arm_pool": (
                None if self._candidate_policy == "fresh" else self._arm_pool.copy()
            ),
            "theta_distribution": self._theta_distribution,
            "theta_distribution_params": dict(self._theta_distribution_params),
            "item_distribution": self._item_distribution,
            "item_distribution_params": dict(self._item_distribution_params),
            "candidate_policy": self._candidate_policy,
            "candidate_scope": (
                "interaction" if self._candidate_policy == "fresh" else "global_pool"
            ),
            "candidate_identity": (
                "interaction_unique"
                if self._candidate_policy == "fresh"
                else "persistent_item_id"
            ),
            "noise_scale": self._noise_scale,
            "effective_noise_scale": (
                self._noise_scale if _uses_continuous_noise(self._feedback_type) else 0.0
            ),
            "noise_model": self._noise_model,
            "reward_model": self._reward_model,
            "reward_link": self._reward_link,
            "reward_distribution": self._reward_distribution,
            "feedback_type": self._feedback_type,
            "feedback_bounds": _feedback_bounds(self._feedback_type),
            "noncontextual": self._noncontextual,
            "kernel_type": self._kernel_type,
            "kernel_params": dict(self._kernel_params) if self._kernel_params is not None else None,
            "state_source": self._state_source,
            "cluster_frequencies": (
                self._cluster_frequencies.tolist()
                if self._cluster_frequencies is not None
                else None
            ),
            "cluster_frequency_sampling": self._cluster_frequency_sampling,
            "cluster_sizes": np.bincount(self._user_cluster_ids, minlength=self._n_clusters).tolist(),
            "cluster_theta_gap": self._cluster_theta_gap,
            "cluster_theta_gap_max_tries": self._cluster_theta_gap_max_tries,
        }

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_users(self) -> int:
        return self._n_users

    @property
    def n_clusters(self) -> int:
        return self._n_clusters

    @property
    def current_user_id(self) -> int:
        return self._current_user

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_items = None
        self._current_indices = None
        self._current_context = None
        self._fresh_menu_counter = 0
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("ClusteringBanditEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        candidate_ids = None
        if self._candidate_policy == "fresh":
            indices = np.arange(self._n_arms, dtype=np.int64)
            menu_id = self._fresh_menu_counter
            self._fresh_menu_counter += 1
            candidate_ids = [
                f"fresh:{self._generation}:{menu_id}:{index}"
                for index in range(self._n_arms)
            ]
            raw_features = sample_feature_matrix(
                self._n_arms,
                self._raw_dim,
                self._rng,
                distribution=self._item_distribution,
                params=self._item_distribution_params,
            )
            features = _project_features(
                raw_features,
                self._kernel_type,
                self._kernel_state,
            )
            item_noncontextual_scores = (
                None
                if not self._noncontextual
                else (features @ self._noncontextual_projection).tolist()
            )
        else:
            indices = self._rng.choice(self._total_arms, self._n_arms, replace=False)
            # NumPy advanced indexing already returns an independent array.
            features = self._arm_pool[indices]
            item_noncontextual_scores = (
                None
                if not self._noncontextual
                else self._arm_noncontextual_scores[indices].tolist()
            )
        meta = {
            "item_indices": indices.tolist(),
            "candidate_policy": self._candidate_policy,
            "candidate_scope": (
                "interaction" if self._candidate_policy == "fresh" else "global_pool"
            ),
        }
        if item_noncontextual_scores is not None:
            meta["item_noncontextual_scores"] = item_noncontextual_scores
        if candidate_ids is not None:
            meta["candidate_ids"] = candidate_ids
        return ArmContext(
            features=features,
            user_id=user_id,
            meta=meta,
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        """Sample all contexts for ``task_set`` before any outcome is resolved."""
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(ctx) for ctx in private_contexts),
            token=token,
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = validate_token(self, self._generation, batch)
        contexts = tuple(token.payloads)
        actions = validated_actions(actions, contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(ctx, action) for ctx, action in zip(contexts, actions)
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        private_ctx = self._context_for_task(self._current_user)
        self._current_context = private_ctx
        self._current_items = private_ctx.features
        self._current_indices = np.asarray(private_ctx.meta["item_indices"], dtype=int)
        return public_context(private_ctx)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        self._current_items = None
        self._current_indices = None
        return result


class HeterogeneousItemEnv(BaseEnvironment):
    """Clustering bandit with latent user clusters and latent item clusters."""

    def __init__(
        self,
        n_arms: int = 25,
        dim: int = 20,
        n_users: int = 50,
        n_user_clusters: int = 5,
        n_item_clusters: int = 3,
        total_arms: int = 200,
        noise_std: float = 1.0,
        noise_scale: Optional[float] = None,
        noise_model: str = "gaussian",
        theta_scale: float = 1.0,
        partial_agreement: bool = True,
        theta_distribution: str = "normal",
        theta_distribution_params: Optional[Dict[str, Any]] = None,
        item_distribution: str = "normal",
        item_distribution_params: Optional[Dict[str, Any]] = None,
        reward_model: str = "linear",
        reward_link: str = "identity",
        reward_distribution: str = "continuous",
        feedback_type: Optional[str] = None,
        noncontextual: bool = False,
        kernel_type: Optional[str] = None,
        kernel_params: Optional[Dict[str, Any]] = None,
        arrival: str = "uniform",
        arrival_params: Optional[Dict] = None,
        seed: Optional[int] = None,
        arrival_seed: Optional[int] = None,
    ):
        for name, value in (
            ("n_arms", n_arms),
            ("dim", dim),
            ("n_users", n_users),
            ("n_user_clusters", n_user_clusters),
            ("n_item_clusters", n_item_clusters),
            ("total_arms", total_arms),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if n_arms > total_arms:
            raise ValueError(f"n_arms ({n_arms}) must not exceed total_arms ({total_arms})")
        if theta_scale < 0:
            raise ValueError("theta_scale must be non-negative")

        self._n_arms = int(n_arms)
        self._raw_dim = int(dim)
        self._n_users = int(n_users)
        self._n_uclusters = int(n_user_clusters)
        self._n_iclusters = int(n_item_clusters)
        self._total_arms = int(total_arms)
        self._reward_model = _validate_reward_model(reward_model)
        self._reward_link = _validate_reward_link(reward_link)
        self._feedback_type = _validate_feedback_type(feedback_type, reward_distribution)
        self._reward_distribution = _legacy_reward_distribution(self._feedback_type)
        self._noncontextual = bool(noncontextual)
        self._kernel_type = kernel_type.lower() if isinstance(kernel_type, str) else None
        self._kernel_params = dict(kernel_params or {})
        if noise_scale is None:
            self._noise_scale = float(noise_std)
        else:
            self._noise_scale = float(noise_scale)
        self._noise_model = _validate_noise_model(noise_model)
        if self._noise_scale < 0:
            raise ValueError("noise_scale must be non-negative")
        self._noise_std = self._noise_scale
        self._rng = np.random.RandomState(seed)
        self._theta_distribution = theta_distribution
        self._theta_distribution_params = dict(theta_distribution_params or {})
        self._item_distribution = item_distribution
        self._item_distribution_params = dict(item_distribution_params or {})

        raw_arm_pool = sample_feature_matrix(
            total_arms,
            dim,
            self._rng,
            distribution=item_distribution,
            params=self._item_distribution_params,
        )
        self._kernel_type, self._kernel_state = _init_context_transform(
            self._rng, self._raw_dim, self._kernel_type, self._kernel_params
        )
        self._arm_pool = _project_features(
            raw_arm_pool,
            self._kernel_type,
            self._kernel_state,
        )
        self._dim = int(self._arm_pool.shape[1]) if self._arm_pool.ndim == 2 else self._raw_dim
        self._item_cluster_ids = np.arange(total_arms) % n_item_clusters

        self._user_cluster_ids = _balanced_cluster_ids(n_users, n_user_clusters)

        if partial_agreement:
            base = sample_feature_vector(
                self._raw_dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
                scale=theta_scale,
            )
            self._cross_theta = np.tile(base, (n_user_clusters, n_item_clusters, 1))
            for item_cluster in range(n_item_clusters):
                deviating_cluster = item_cluster % n_user_clusters
                self._cross_theta[deviating_cluster, item_cluster] = sample_feature_vector(
                    self._raw_dim,
                    self._rng,
                    distribution=theta_distribution,
                    params=self._theta_distribution_params,
                    scale=theta_scale,
                )
        else:
            self._cross_theta = sample_feature_matrix(
                n_user_clusters * n_item_clusters,
                self._raw_dim,
                self._rng,
                distribution=theta_distribution,
                params=self._theta_distribution_params,
                scale=theta_scale,
            ).reshape(n_user_clusters, n_item_clusters, self._raw_dim)
        self._cross_theta = _project_features(
            self._cross_theta.reshape(-1, self._raw_dim),
            self._kernel_type,
            self._kernel_state,
        ).reshape(n_user_clusters, n_item_clusters, -1)

        self._noncontextual_projection = (
            _noncontextual_projection(self._dim) if self._noncontextual else None
        )
        self._arm_noncontextual_scores = (
            self._arm_pool @ self._noncontextual_projection
            if self._noncontextual
            else None
        )
        self._cross_theta_noncontextual_scores = (
            np.einsum(
                "ijk,k->ij",
                self._cross_theta,
                self._noncontextual_projection,
            )
            if self._noncontextual
            else None
        )

        if isinstance(arrival, BaseArrival):
            self._arrival = arrival
        else:
            self._arrival = create_arrival(
                arrival,
                n_users=n_users,
                seed=seed if arrival_seed is None else arrival_seed,
                **(arrival_params or {}),
            )

        self._current_user: int = -1
        self._current_items: Optional[np.ndarray] = None
        self._current_indices: Optional[np.ndarray] = None
        self._current_context: Optional[ArmContext] = None
        self._generation: int = 0

    def _mean_scores(self, user_id: int, ctx: ArmContext) -> np.ndarray:
        user_cluster = int(self._user_cluster_ids[user_id])
        items = ctx.features
        item_clusters = np.asarray(ctx.meta["item_clusters"], dtype=int)
        if not self._noncontextual:
            theta_by_arm = self._cross_theta[user_cluster, item_clusters]
            return np.einsum("ij,ij->i", items, theta_by_arm)

        item_scores = np.asarray(ctx.meta["item_noncontextual_scores"], dtype=float)
        user_pair_scores = self._cross_theta_noncontextual_scores[user_cluster, item_clusters]
        return item_scores * user_pair_scores

    @property
    def n_arms(self) -> int:
        return self._n_arms

    def get_protocol_spec(self) -> Dict[str, Any]:
        return {
            "evaluation_type": "simulation",
            "reward_spec": _protocol_reward_spec(
                reward_model=self._reward_model,
                reward_link=self._reward_link,
                feedback_type=self._feedback_type,
                noise_model=self._noise_model,
                noise_scale=self._noise_scale,
            ),
            "candidate_spec": {
                "policy": "sample_without_replacement_from_fixed_pool",
                "scope": "interaction_menu_from_global_pool",
                "n_arms": self._n_arms,
                "replacement": False,
                "identity": "persistent_item_id",
                "source": f"generated_heterogeneous_item_pool:{self._item_distribution}",
            },
            "cluster_spec": {
                "labels_available": True,
                "label_source": "generated_user_and_item_clusters",
                "labels_hash_scope": "complete_user_task_catalog",
            },
        }

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_users(self) -> int:
        return self._n_users

    @property
    def current_user_id(self) -> int:
        return self._current_user

    def reset(self) -> None:
        self._generation += 1
        self._current_user = -1
        self._current_items = None
        self._current_indices = None
        self._current_context = None
        self._arrival.reset()

    def _validate_task_id(self, task_id: Any) -> int:
        if isinstance(task_id, bool) or not isinstance(task_id, Integral):
            raise TypeError("HeterogeneousItemEnv task ids must be integer user ids")
        user_id = int(task_id)
        if not 0 <= user_id < self._n_users:
            raise ValueError(f"task_id={user_id} out of [0, {self._n_users})")
        return user_id

    def _context_for_task(self, task_id: Any) -> ArmContext:
        user_id = self._validate_task_id(task_id)
        indices = self._rng.choice(self._total_arms, self._n_arms, replace=False)
        meta = {
            "item_indices": indices.tolist(),
            "item_clusters": self._item_cluster_ids[indices].tolist(),
        }
        if self._noncontextual:
            meta["item_noncontextual_scores"] = self._arm_noncontextual_scores[indices].tolist()
        return ArmContext(
            # NumPy advanced indexing already returns an independent array.
            features=self._arm_pool[indices],
            user_id=user_id,
            meta=meta,
        )

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        private_contexts = tuple(self._context_for_task(task_id) for task_id in task_set.task_ids)
        token = TaskSetBatchToken(self, self._generation, task_set, private_contexts)
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(public_context(ctx) for ctx in private_contexts),
            token=token,
        )

    def _resolve_context(self, ctx: ArmContext, action: int) -> StepResult:
        uid = self._validate_task_id(ctx.task_id)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer arm index")
        action = int(action)
        n_available = int(ctx.features.shape[0])
        if not 0 <= action < n_available:
            raise ValueError(f"action={action} out of [0, {n_available})")

        user_cluster = int(self._user_cluster_ids[uid])
        item_clusters = np.asarray(ctx.meta["item_clusters"], dtype=int)
        chosen_item_cluster = int(item_clusters[action])
        raw_scores = self._mean_scores(uid, ctx)
        transformed = (
            _apply_link(raw_scores, self._reward_link)
            if self._reward_model == "generalized_linear"
            else raw_scores
        )
        expected_all = (
            _bernoulli_probabilities(transformed)
            if self._feedback_type == "binary"
            else transformed
        )
        mean_r = float(expected_all[action])
        reward = _sample_observed_reward(
            self._rng,
            mean_r,
            self._feedback_type,
            self._noise_scale,
            self._noise_model,
        )
        opt_action = int(np.argmax(expected_all))
        opt_reward = float(expected_all[opt_action])

        return StepResult(
            reward=reward,
            opt_reward=opt_reward,
            opt_action=opt_action,
            info={
                "mean_reward": mean_r,
                "expected_reward": mean_r,
                "observed_reward": reward,
                "user_id": uid,
                "true_user_cluster": user_cluster,
                "item_cluster_chosen": chosen_item_cluster,
                "mean_arm_reward": float(np.mean(expected_all)),
                "reward_distribution": self._reward_distribution,
                "feedback_type": self._feedback_type,
                "feedback_bounds": _feedback_bounds(self._feedback_type),
                "noise_scale": (
                    self._noise_scale if _uses_continuous_noise(self._feedback_type) else 0.0
                ),
                "configured_noise_scale": self._noise_scale,
                "noise_model": self._noise_model,
            },
        )

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        token = validate_token(self, self._generation, batch)
        contexts = tuple(token.payloads)
        actions = validated_actions(actions, contexts)
        token.resolved = True
        return tuple(
            self._resolve_context(ctx, action) for ctx, action in zip(contexts, actions)
        )

    def get_context(self) -> ArmContext:
        self._current_user = self._validate_task_id(self._arrival.next_user())
        private_ctx = self._context_for_task(self._current_user)
        self._current_context = private_ctx
        self._current_items = private_ctx.features
        self._current_indices = np.asarray(private_ctx.meta["item_indices"], dtype=int)
        return public_context(private_ctx)

    def step(self, action: int) -> StepResult:
        if self._current_context is None:
            raise RuntimeError("Call get_context() before step().")
        result = self._resolve_context(self._current_context, action)
        self._current_context = None
        self._current_items = None
        self._current_indices = None
        return result

    def get_ground_truth(self):
        return {
            "user_cluster_ids": self._user_cluster_ids.copy(),
            "item_cluster_ids": self._item_cluster_ids.copy(),
            "cross_theta": self._cross_theta.copy(),
            "arm_pool": self._arm_pool.copy(),
            "theta_distribution": self._theta_distribution,
            "theta_distribution_params": dict(self._theta_distribution_params),
            "item_distribution": self._item_distribution,
            "item_distribution_params": dict(self._item_distribution_params),
            "noise_scale": self._noise_scale,
            "effective_noise_scale": (
                self._noise_scale if _uses_continuous_noise(self._feedback_type) else 0.0
            ),
            "noise_model": self._noise_model,
            "reward_model": self._reward_model,
            "reward_link": self._reward_link,
            "reward_distribution": self._reward_distribution,
            "feedback_type": self._feedback_type,
            "feedback_bounds": _feedback_bounds(self._feedback_type),
            "noncontextual": self._noncontextual,
            "kernel_type": self._kernel_type,
            "kernel_params": dict(self._kernel_params) if self._kernel_params is not None else None,
        }
