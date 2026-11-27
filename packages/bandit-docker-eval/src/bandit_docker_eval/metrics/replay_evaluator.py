"""Chronological replay and off-policy evaluation on logged bandit feedback."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import islice
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.decision import is_base_default, select_decisions
from ..core.protocol import ProtocolStreamDigest
from ..data.logged import (
    LoggedBanditEvent,
    ReplayableLoggedBanditStream,
    copy_context,
    validate_logged_stream,
)

VALID_REPLAY_ESTIMATORS = {"replay", "ips", "snips", "dm", "dr"}
VALID_REPLAY_UPDATE_MODES = {"matched", "none"}


@dataclass(frozen=True)
class NonStationaryReplayConfig:
    """Optional time-local diagnostics; disabled by default.

    Windows are non-overlapping and follow source order.  They do not reset the
    agent, reshuffle events, or change which feedback it receives.  An optional
    exponential half-life adds a recency-weighted point estimate.
    """

    enabled: bool = False
    window_size: int = 1000
    half_life: Optional[float] = None
    require_timestamps: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.require_timestamps, bool):
            raise TypeError("replay.nonstationary boolean fields must be bool")
        if isinstance(self.window_size, bool) or not isinstance(
            self.window_size, (int, np.integer)
        ):
            raise TypeError("replay.nonstationary.window_size must be an integer")
        if int(self.window_size) <= 0:
            raise ValueError("replay.nonstationary.window_size must be positive")
        object.__setattr__(self, "window_size", int(self.window_size))
        if self.half_life is not None:
            if isinstance(self.half_life, bool):
                raise TypeError("replay.nonstationary.half_life must be numeric")
            half_life = float(self.half_life)
            if not np.isfinite(half_life) or half_life <= 0.0:
                raise ValueError("replay.nonstationary.half_life must be positive")
            object.__setattr__(self, "half_life", half_life)

    @classmethod
    def from_dict(cls, values: Optional[Mapping[str, Any]]) -> "NonStationaryReplayConfig":
        if values is None:
            return cls()
        if isinstance(values, cls):
            return values
        if not isinstance(values, Mapping):
            raise TypeError("replay.nonstationary must be a mapping")
        known = {"enabled", "window_size", "half_life", "require_timestamps"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown replay.nonstationary fields: {sorted(unknown)}")
        return cls(**dict(values))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "window_size": self.window_size,
            "half_life": self.half_life,
            "require_timestamps": bool(self.require_timestamps),
        }


@dataclass(frozen=True)
class ReplayEvaluationConfig:
    """Configuration for logged-feedback replay.

    The conservative default computes rejection replay only.  Add ``ips`` or
    ``snips`` after supplying real logging propensities; add ``dm``/``dr`` only
    when each event carries externally produced per-action reward estimates.
    """

    estimators: Sequence[str] = ("replay",)
    primary_estimator: str = "replay"
    update_mode: str = "matched"
    weight_clip: Optional[float] = None
    confidence_level: float = 0.95
    strict_support: bool = True
    support_tolerance: float = 1e-12
    validate_timestamps: bool = True
    allow_legacy_triplets: bool = False
    legacy_assumed_propensity: Optional[float] = None
    nonstationary: NonStationaryReplayConfig = field(
        default_factory=NonStationaryReplayConfig
    )

    def __post_init__(self) -> None:
        if isinstance(self.estimators, str):
            raise TypeError("replay.estimators must be a sequence of estimator names")
        estimators = tuple(str(value).lower() for value in self.estimators)
        if not estimators:
            raise ValueError("replay.estimators must not be empty")
        if len(set(estimators)) != len(estimators):
            raise ValueError("replay.estimators must not contain duplicates")
        unknown = set(estimators) - VALID_REPLAY_ESTIMATORS
        if unknown:
            raise ValueError(f"unknown replay estimators: {sorted(unknown)}")
        object.__setattr__(self, "estimators", estimators)

        primary = str(self.primary_estimator).lower()
        if primary not in estimators:
            raise ValueError("replay.primary_estimator must be listed in replay.estimators")
        object.__setattr__(self, "primary_estimator", primary)

        update_mode = str(self.update_mode).lower()
        if update_mode not in VALID_REPLAY_UPDATE_MODES:
            raise ValueError(
                f"replay.update_mode must be one of {sorted(VALID_REPLAY_UPDATE_MODES)}"
            )
        object.__setattr__(self, "update_mode", update_mode)

        for field_name in (
            "strict_support",
            "validate_timestamps",
            "allow_legacy_triplets",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"replay.{field_name} must be bool")

        if self.weight_clip is not None:
            if isinstance(self.weight_clip, bool):
                raise TypeError("replay.weight_clip must be numeric")
            clip = float(self.weight_clip)
            if not np.isfinite(clip) or clip <= 0.0:
                raise ValueError("replay.weight_clip must be positive")
            object.__setattr__(self, "weight_clip", clip)

        if isinstance(self.confidence_level, bool):
            raise TypeError("replay.confidence_level must be numeric")
        confidence = float(self.confidence_level)
        if not 0.0 < confidence < 1.0:
            raise ValueError("replay.confidence_level must be in (0, 1)")
        object.__setattr__(self, "confidence_level", confidence)

        if isinstance(self.support_tolerance, bool):
            raise TypeError("replay.support_tolerance must be numeric")
        tolerance = float(self.support_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("replay.support_tolerance must be non-negative")
        object.__setattr__(self, "support_tolerance", tolerance)

        if self.legacy_assumed_propensity is not None:
            if isinstance(self.legacy_assumed_propensity, bool):
                raise TypeError("replay.legacy_assumed_propensity must be numeric")
            propensity = float(self.legacy_assumed_propensity)
            if not np.isfinite(propensity) or not 0.0 < propensity <= 1.0:
                raise ValueError("replay.legacy_assumed_propensity must be in (0, 1]")
            if not self.allow_legacy_triplets:
                raise ValueError(
                    "replay.legacy_assumed_propensity requires allow_legacy_triplets=true"
                )
            object.__setattr__(self, "legacy_assumed_propensity", propensity)

        object.__setattr__(
            self,
            "nonstationary",
            NonStationaryReplayConfig.from_dict(self.nonstationary),
        )

    @classmethod
    def from_dict(cls, values: Optional[Mapping[str, Any]]) -> "ReplayEvaluationConfig":
        if values is None:
            return cls()
        if isinstance(values, cls):
            return values
        if not isinstance(values, Mapping):
            raise TypeError("evaluation.replay must be a mapping")
        known = {
            "estimators",
            "primary_estimator",
            "update_mode",
            "weight_clip",
            "confidence_level",
            "strict_support",
            "support_tolerance",
            "validate_timestamps",
            "allow_legacy_triplets",
            "legacy_assumed_propensity",
            "nonstationary",
        }
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown evaluation.replay fields: {sorted(unknown)}")
        kwargs = dict(values)
        kwargs["nonstationary"] = NonStationaryReplayConfig.from_dict(
            kwargs.get("nonstationary")
        )
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimators": list(self.estimators),
            "primary_estimator": self.primary_estimator,
            "update_mode": self.update_mode,
            "weight_clip": self.weight_clip,
            "confidence_level": self.confidence_level,
            "strict_support": bool(self.strict_support),
            "support_tolerance": self.support_tolerance,
            "validate_timestamps": bool(self.validate_timestamps),
            "allow_legacy_triplets": bool(self.allow_legacy_triplets),
            "legacy_assumed_propensity": self.legacy_assumed_propensity,
            "nonstationary": self.nonstationary.to_dict(),
        }


@dataclass
class _Moments:
    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0

    def add(self, value: float) -> None:
        value = float(value)
        self.count += 1
        self.total += value
        self.total_sq += value * value

    def summary(self, confidence_level: float) -> Dict[str, Any]:
        if self.count == 0:
            return {"available": False, "reason": "no eligible events"}
        value = self.total / self.count
        if self.count > 1:
            variance = max(
                0.0,
                (self.total_sq - self.count * value * value) / (self.count - 1),
            )
            standard_error = math.sqrt(variance / self.count)
            radius = _normal_quantile(confidence_level) * standard_error
            confidence_interval = [float(value - radius), float(value + radius)]
        else:
            standard_error = None
            confidence_interval = None
        return {
            "available": True,
            "value": float(value),
            "standard_error": (
                None if standard_error is None else float(standard_error)
            ),
            "confidence_interval": confidence_interval,
            "n": self.count,
        }


def _normal_quantile(confidence_level: float) -> float:
    return NormalDist().inv_cdf(0.5 + confidence_level / 2.0)


class _ReplayAccumulator:
    """O(1)-memory sufficient statistics for one stream interval."""

    def __init__(self, weight_clip: Optional[float]) -> None:
        self.weight_clip = weight_clip
        self.events = 0
        self.matches = 0
        self.updates = 0
        self.propensity_events = 0
        self.reward_model_events = 0
        self.full_behavior_events = 0
        self.support_violations = 0
        self.unsupported_target_mass = 0.0
        self.zero_target_logged_action = 0
        self.target_logged_mass = 0.0
        self.replay = _Moments()
        self.ips = _Moments()
        self.dm = _Moments()
        self.dr = _Moments()
        self.clipped_ips = _Moments()
        self.clipped_dr = _Moments()
        self.sum_w = 0.0
        self.sum_w2 = 0.0
        self.sum_wr = 0.0
        self.sum_w2r = 0.0
        self.sum_w2r2 = 0.0
        self.clipped_sum_w = 0.0
        self.clipped_sum_w2 = 0.0
        self.clipped_sum_wr = 0.0
        self.clipped_sum_w2r = 0.0
        self.clipped_sum_w2r2 = 0.0
        self.min_propensity = math.inf
        self.max_weight = 0.0
        self.clipped_events = 0
        self.clipped_weight_mass = 0.0

    def add(
        self,
        *,
        event: LoggedBanditEvent,
        probabilities: np.ndarray,
        selected_action: int,
        support_tolerance: float,
        updated: bool,
    ) -> None:
        self.events += 1
        logged_action = event.logged_action
        pi_logged = float(probabilities[logged_action])
        self.target_logged_mass += pi_logged
        if pi_logged <= support_tolerance:
            self.zero_target_logged_action += 1

        matched = selected_action == logged_action
        if matched:
            self.matches += 1
            self.replay.add(event.reward)
        if updated:
            self.updates += 1

        if event.behavior_probabilities is not None:
            self.full_behavior_events += 1
            unsupported = float(
                np.sum(probabilities[event.behavior_probabilities <= support_tolerance])
            )
            if unsupported > support_tolerance:
                self.support_violations += 1
                self.unsupported_target_mass += unsupported

        q_pi = None
        q_logged = None
        if event.reward_estimates is not None:
            self.reward_model_events += 1
            q_pi = float(np.dot(probabilities, event.reward_estimates))
            q_logged = float(event.reward_estimates[logged_action])
            self.dm.add(q_pi)

        if event.propensity is None:
            return

        self.propensity_events += 1
        propensity = float(event.propensity)
        weight = pi_logged / propensity
        self.min_propensity = min(self.min_propensity, propensity)
        self.max_weight = max(self.max_weight, weight)
        contribution = weight * event.reward
        self.ips.add(contribution)
        self.sum_w += weight
        self.sum_w2 += weight * weight
        self.sum_wr += contribution
        self.sum_w2r += weight * weight * event.reward
        self.sum_w2r2 += weight * weight * event.reward * event.reward

        if q_pi is not None and q_logged is not None:
            self.dr.add(q_pi + weight * (event.reward - q_logged))

        if self.weight_clip is not None:
            clipped = min(weight, self.weight_clip)
            if clipped < weight:
                self.clipped_events += 1
                self.clipped_weight_mass += weight - clipped
            clipped_contribution = clipped * event.reward
            self.clipped_ips.add(clipped_contribution)
            self.clipped_sum_w += clipped
            self.clipped_sum_w2 += clipped * clipped
            self.clipped_sum_wr += clipped_contribution
            self.clipped_sum_w2r += clipped * clipped * event.reward
            self.clipped_sum_w2r2 += clipped * clipped * event.reward * event.reward
            if q_pi is not None and q_logged is not None:
                self.clipped_dr.add(q_pi + clipped * (event.reward - q_logged))

    def _snips_summary(self, confidence_level: float, *, clipped: bool) -> Dict[str, Any]:
        if clipped:
            count = self.propensity_events
            sum_w = self.clipped_sum_w
            sum_w2 = self.clipped_sum_w2
            sum_wr = self.clipped_sum_wr
            sum_w2r = self.clipped_sum_w2r
            sum_w2r2 = self.clipped_sum_w2r2
        else:
            count = self.propensity_events
            sum_w = self.sum_w
            sum_w2 = self.sum_w2
            sum_wr = self.sum_wr
            sum_w2r = self.sum_w2r
            sum_w2r2 = self.sum_w2r2
        if count == 0 or sum_w <= 0.0:
            return {"available": False, "reason": "importance weights sum to zero"}

        value = sum_wr / sum_w
        if count > 1:
            sum_centered_sq = max(
                0.0,
                sum_w2r2 - 2.0 * value * sum_w2r + value * value * sum_w2,
            )
            mean_weight = sum_w / count
            standard_error = math.sqrt(sum_centered_sq / (count - 1) / count) / mean_weight
            radius = _normal_quantile(confidence_level) * standard_error
            confidence_interval = [float(value - radius), float(value + radius)]
        else:
            standard_error = None
            confidence_interval = None
        return {
            "available": True,
            "value": float(value),
            "standard_error": (
                None if standard_error is None else float(standard_error)
            ),
            "confidence_interval": confidence_interval,
            "n": count,
        }

    def finalize(
        self,
        config: ReplayEvaluationConfig,
        *,
        enforce_complete_inputs: bool,
    ) -> Dict[str, Any]:
        estimators = set(config.estimators)
        needs_propensity = bool(estimators & {"ips", "snips", "dr"})
        needs_reward_model = bool(estimators & {"dm", "dr"})
        if enforce_complete_inputs and needs_propensity and self.propensity_events != self.events:
            raise ValueError(
                "IPS/SNIPS/DR requires a valid logging propensity on every replayed event"
            )
        if (
            enforce_complete_inputs
            and needs_reward_model
            and self.reward_model_events != self.events
        ):
            raise ValueError(
                "DM/DR requires per-action reward_estimates on every replayed event"
            )

        summaries: Dict[str, Any] = {}
        for estimator in config.estimators:
            if estimator == "replay":
                summaries[estimator] = self.replay.summary(config.confidence_level)
            elif estimator == "ips":
                summaries[estimator] = self.ips.summary(config.confidence_level)
            elif estimator == "snips":
                summaries[estimator] = self._snips_summary(
                    config.confidence_level, clipped=False
                )
            elif estimator == "dm":
                summaries[estimator] = self.dm.summary(config.confidence_level)
            elif estimator == "dr":
                summaries[estimator] = self.dr.summary(config.confidence_level)

        clipped_summaries: Dict[str, Any] = {}
        if self.weight_clip is not None:
            if "ips" in estimators:
                clipped_summaries["ips"] = self.clipped_ips.summary(
                    config.confidence_level
                )
            if "snips" in estimators:
                clipped_summaries["snips"] = self._snips_summary(
                    config.confidence_level, clipped=True
                )
            if "dr" in estimators:
                clipped_summaries["dr"] = self.clipped_dr.summary(
                    config.confidence_level
                )

        ess = self.sum_w * self.sum_w / self.sum_w2 if self.sum_w2 > 0.0 else 0.0
        clipped_ess = (
            self.clipped_sum_w * self.clipped_sum_w / self.clipped_sum_w2
            if self.clipped_sum_w2 > 0.0
            else 0.0
        )
        primary = summaries.get(config.primary_estimator, {})
        return {
            "n_events": self.events,
            "matched_events": self.matches,
            "updates": self.updates,
            "match_rate": self.matches / self.events if self.events else 0.0,
            "estimators": summaries,
            "primary_estimator": config.primary_estimator,
            "primary_value": primary.get("value") if primary.get("available") else None,
            "importance_weights": {
                "events_with_propensity": self.propensity_events,
                "min_propensity": (
                    None if not np.isfinite(self.min_propensity) else self.min_propensity
                ),
                "max_weight": self.max_weight,
                "mean_weight": self.sum_w / self.events if self.events else 0.0,
                "effective_sample_size": float(ess),
                "effective_sample_fraction": ess / self.events if self.events else 0.0,
                "zero_target_probability_events": self.zero_target_logged_action,
                "mean_target_probability_logged_action": (
                    self.target_logged_mass / self.events if self.events else 0.0
                ),
            },
            "support": {
                "full_behavior_events": self.full_behavior_events,
                "check": (
                    "full_action_distribution"
                    if self.full_behavior_events == self.events and self.events
                    else "logged_action_only"
                ),
                "violations": self.support_violations,
                "unsupported_target_mass": self.unsupported_target_mass,
            },
            "reward_model_events": self.reward_model_events,
            **(
                {
                    "clipped_estimators": {
                        "weight_clip": self.weight_clip,
                        "estimates": clipped_summaries,
                    },
                    "clipping": {
                        "events_clipped": self.clipped_events,
                        "fraction_clipped": (
                            self.clipped_events / self.events if self.events else 0.0
                        ),
                        "removed_weight_mass": self.clipped_weight_mass,
                        "effective_sample_size": float(clipped_ess),
                    },
                }
                if self.weight_clip is not None
                else {}
            ),
        }


class _DiscountedAccumulator:
    def __init__(self, half_life: float) -> None:
        self.decay = math.exp(math.log(0.5) / float(half_life))
        self.normalizer = 0.0
        self.match_mass = 0.0
        self.match_reward = 0.0
        self.sum_w = 0.0
        self.sum_wr = 0.0
        self.sum_dm = 0.0
        self.sum_dr = 0.0
        self.propensity_complete = True
        self.reward_model_complete = True

    def add(
        self,
        event: LoggedBanditEvent,
        probabilities: np.ndarray,
        selected_action: int,
    ) -> None:
        for name in (
            "normalizer",
            "match_mass",
            "match_reward",
            "sum_w",
            "sum_wr",
            "sum_dm",
            "sum_dr",
        ):
            setattr(self, name, getattr(self, name) * self.decay)
        self.normalizer += 1.0
        if selected_action == event.logged_action:
            self.match_mass += 1.0
            self.match_reward += event.reward

        q_pi = None
        q_logged = None
        if event.reward_estimates is None:
            self.reward_model_complete = False
        else:
            q_pi = float(np.dot(probabilities, event.reward_estimates))
            q_logged = float(event.reward_estimates[event.logged_action])
            self.sum_dm += q_pi

        if event.propensity is None:
            self.propensity_complete = False
        else:
            weight = float(probabilities[event.logged_action]) / float(event.propensity)
            self.sum_w += weight
            self.sum_wr += weight * event.reward
            if q_pi is not None and q_logged is not None:
                self.sum_dr += q_pi + weight * (event.reward - q_logged)

    def finalize(self, estimators: Sequence[str]) -> Dict[str, Optional[float]]:
        values: Dict[str, Optional[float]] = {}
        for estimator in estimators:
            if estimator == "replay":
                values[estimator] = (
                    self.match_reward / self.match_mass if self.match_mass > 0.0 else None
                )
            elif estimator == "ips":
                values[estimator] = (
                    self.sum_wr / self.normalizer
                    if self.propensity_complete and self.normalizer > 0.0
                    else None
                )
            elif estimator == "snips":
                values[estimator] = (
                    self.sum_wr / self.sum_w
                    if self.propensity_complete and self.sum_w > 0.0
                    else None
                )
            elif estimator == "dm":
                values[estimator] = (
                    self.sum_dm / self.normalizer
                    if self.reward_model_complete and self.normalizer > 0.0
                    else None
                )
            elif estimator == "dr":
                values[estimator] = (
                    self.sum_dr / self.normalizer
                    if self.propensity_complete
                    and self.reward_model_complete
                    and self.normalizer > 0.0
                    else None
                )
        return values


class ReplayEvaluator:
    """Evaluate an adaptive bandit algorithm on an immutable logged stream.

    Every event is presented in source order.  The observed reward is released
    to the agent only when its sampled/selected action matches the logged
    action.  IPS-family estimators may still use the target probability of the
    logged action on all events; this affects scoring only, never feedback.
    """

    def __init__(
        self,
        *,
        source: ReplayableLoggedBanditStream,
        agent: Any,
        config: Optional[ReplayEvaluationConfig] = None,
    ) -> None:
        self.source = validate_logged_stream(source)
        self.agent = agent
        self.config = ReplayEvaluationConfig.from_dict(config)

    def run(self, max_events: Optional[int] = None) -> Dict[str, Any]:
        if max_events is not None:
            if isinstance(max_events, bool) or not isinstance(max_events, (int, np.integer)):
                raise TypeError("max_events must be an integer")
            max_events = int(max_events)
            if max_events <= 0:
                raise ValueError("max_events must be positive")
        config = self.config
        total = _ReplayAccumulator(config.weight_clip)
        window = _ReplayAccumulator(config.weight_clip)
        windows: List[Dict[str, Any]] = []
        window_start = 1
        window_start_timestamp = None
        last_timestamp = None
        api_names = set()
        protocol_stream = ProtocolStreamDigest()
        discounted = (
            _DiscountedAccumulator(config.nonstationary.half_life)
            if config.nonstationary.enabled
            and config.nonstationary.half_life is not None
            else None
        )
        t0 = time.perf_counter()

        events = self.source.iter_events()
        if max_events is not None:
            events = islice(events, int(max_events))
        for index, event in enumerate(events, start=1):
            if not isinstance(event, LoggedBanditEvent):
                raise TypeError("logged stream iter_events() must yield LoggedBanditEvent")
            if event.context.features.shape[1] != self.source.spec.dim:
                raise ValueError("logged event dimension does not match stream spec")
            if event.context.features.shape[0] > self.source.spec.max_n_actions:
                raise ValueError("logged event action count exceeds stream spec")
            protocol_stream.observe(
                event.context,
                event_id=event.event_id if event.event_id is not None else index,
            )

            if config.nonstationary.require_timestamps and event.timestamp is None:
                raise ValueError("non-stationary replay requires a timestamp on every event")
            if config.validate_timestamps and event.timestamp is not None:
                if last_timestamp is not None and event.timestamp < last_timestamp:
                    raise ValueError("logged events must be ordered by non-decreasing timestamp")
                last_timestamp = event.timestamp
            if window.events == 0:
                window_start_timestamp = event.timestamp

            context = copy_context(event.context)
            selected_action, probabilities, api_name = self._policy_decision(context)
            api_names.add(api_name)

            unsupported = 0.0
            if event.behavior_probabilities is not None:
                unsupported = float(
                    np.sum(
                        probabilities[
                            event.behavior_probabilities <= config.support_tolerance
                        ]
                    )
                )
                if config.strict_support and unsupported > config.support_tolerance:
                    raise ValueError(
                        "target policy assigns positive mass outside logging-policy support "
                        f"at event {event.event_id if event.event_id is not None else index}"
                    )

            updated = False
            if config.update_mode == "matched" and selected_action == event.logged_action:
                self.agent.update(context, selected_action, event.reward)
                updated = True

            kwargs = {
                "event": event,
                "probabilities": probabilities,
                "selected_action": selected_action,
                "support_tolerance": config.support_tolerance,
                "updated": updated,
            }
            total.add(**kwargs)
            window.add(**kwargs)
            if discounted is not None:
                discounted.add(event, probabilities, selected_action)

            if (
                config.nonstationary.enabled
                and window.events >= config.nonstationary.window_size
            ):
                windows.append(
                    self._finalize_window(
                        window,
                        start=window_start,
                        end=index,
                        start_timestamp=window_start_timestamp,
                        end_timestamp=event.timestamp,
                    )
                )
                window = _ReplayAccumulator(config.weight_clip)
                window_start = index + 1
                window_start_timestamp = None

        if total.events == 0:
            raise ValueError("logged stream produced no events")
        declared_events = self.source.spec.n_events
        if declared_events is not None:
            expected_events = (
                declared_events
                if max_events is None
                else min(declared_events, max_events)
            )
            if total.events != expected_events:
                raise ValueError(
                    "logged stream event count disagrees with spec: "
                    f"expected {expected_events}, replayed {total.events}"
                )
        if config.nonstationary.enabled and window.events:
            windows.append(
                self._finalize_window(
                    window,
                    start=window_start,
                    end=total.events,
                    start_timestamp=window_start_timestamp,
                    end_timestamp=last_timestamp,
                )
            )

        elapsed = time.perf_counter() - t0
        result = total.finalize(config, enforce_complete_inputs=True)
        source_description = dict(self.source.describe())
        source_description["stream_spec"] = {
            "n_events": self.source.spec.n_events,
            "dim": self.source.spec.dim,
            "max_n_actions": self.source.spec.max_n_actions,
            "n_tasks": len(self.source.spec.task_ids),
            "has_propensities": self.source.spec.has_propensities,
            "has_reward_estimates": self.source.spec.has_reward_estimates,
            "has_timestamps": self.source.spec.has_timestamps,
            "candidate_semantics": self.source.spec.candidate_semantics,
        }
        source_description["max_events_requested"] = max_events
        warnings = list(source_description.get("validity_warnings", []))
        if "replay" in config.estimators:
            warnings.append(
                "replay value is an accepted-event mean; unbiasedness requires a compatible "
                "randomized logging design"
            )
        if set(config.estimators) & {"ips", "snips", "dr"} and (
            result["support"]["check"] != "full_action_distribution"
        ):
            warnings.append(
                "only logged-action propensity was supplied; full target/logging support "
                "cannot be verified"
            )
        if config.weight_clip is not None:
            warnings.append("clipped estimates trade lower variance for potential bias")
        if config.update_mode == "matched":
            warnings.append(
                "normal-approximation intervals do not account for dependence from an "
                "adaptively updated target policy"
            )
        if config.nonstationary.enabled:
            warnings.append(
                "window trends are descriptive; aggregate normal-approximation intervals "
                "do not correct for temporal dependence"
            )

        result.update(
            {
                "source": source_description,
                "policy": {
                    "probability_api": sorted(api_names),
                    "update_mode": config.update_mode,
                    "feedback_rule": "logged reward released only on selected-action match",
                },
                "confidence": {
                    "level": config.confidence_level,
                    "method": "normal_approximation",
                    "assumptions": "event contributions treated as independent",
                },
                "nonstationary": self._nonstationary_summary(windows, discounted),
                "warnings": list(dict.fromkeys(warnings)),
            }
        )
        return {
            "off_policy": result,
            "time": {"total_seconds": elapsed},
            "protocol_stream": protocol_stream.summary(),
        }

    def _policy_decision(self, context: Any) -> Tuple[int, np.ndarray, str]:
        decision_api = None
        for candidate in ("select_decisions", "select_decision"):
            if callable(getattr(self.agent, candidate, None)) and not is_base_default(
                self.agent, candidate
            ):
                decision_api = candidate
                break

        if decision_api is not None:
            decision = select_decisions(
                self.agent,
                (context,),
                api_name=decision_api,
            )[0]
            action = decision.action
            probabilities = decision.probabilities
            api_name = decision_api
            if probabilities is None:
                probability_fn = getattr(self.agent, "action_probabilities", None)
                if callable(probability_fn):
                    probabilities = probability_fn(context)
                    api_name += "+action_probabilities"
        else:
            joint = getattr(self.agent, "select_arm_with_probabilities", None)
        if decision_api is None and callable(joint):
            decision = joint(context)
            if not isinstance(decision, (tuple, list)) or len(decision) != 2:
                raise TypeError(
                    "select_arm_with_probabilities() must return (action, probabilities)"
                )
            action, probabilities = decision
            api_name = "select_arm_with_probabilities"
        elif decision_api is None:
            probability_fn = getattr(self.agent, "action_probabilities", None)
            probabilities = probability_fn(context) if callable(probability_fn) else None
            action = self.agent.select_arm(context)
            api_name = (
                "action_probabilities+select_arm"
                if probabilities is not None
                else "deterministic_select_arm"
            )

        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError("agent action must be an integer local action index")
        action = int(action)
        n_actions = int(context.features.shape[0])
        if not 0 <= action < n_actions:
            raise ValueError(f"agent action={action} out of [0, {n_actions})")

        if probabilities is None:
            vector = np.zeros(n_actions, dtype=float)
            vector[action] = 1.0
        else:
            vector = np.asarray(probabilities, dtype=float)
            if vector.shape != (n_actions,) or not np.all(np.isfinite(vector)):
                raise ValueError(
                    f"target action probabilities must have shape ({n_actions},) and be finite"
                )
            if np.any(vector < 0.0) or not np.isclose(
                float(np.sum(vector)), 1.0, rtol=1e-7, atol=1e-9
            ):
                raise ValueError("target action probabilities must sum to one")
            if vector[action] <= self.config.support_tolerance:
                raise ValueError("selected action has zero probability under target policy")
            vector = vector.copy()
        return action, vector, api_name

    def _finalize_window(
        self,
        accumulator: _ReplayAccumulator,
        *,
        start: int,
        end: int,
        start_timestamp: Optional[float],
        end_timestamp: Optional[float],
    ) -> Dict[str, Any]:
        summary = accumulator.finalize(self.config, enforce_complete_inputs=False)
        return {
            "start_event": start,
            "end_event": end,
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "n_events": summary["n_events"],
            "matched_events": summary["matched_events"],
            "match_rate": summary["match_rate"],
            "primary_value": summary["primary_value"],
            "estimators": summary["estimators"],
            "importance_weights": summary["importance_weights"],
        }

    def _nonstationary_summary(
        self,
        windows: Sequence[Dict[str, Any]],
        discounted: Optional[_DiscountedAccumulator],
    ) -> Dict[str, Any]:
        cfg = self.config.nonstationary
        if not cfg.enabled:
            return {"enabled": False}

        primary_values = [
            float(window["primary_value"])
            for window in windows
            if window.get("primary_value") is not None
        ]
        drift: Dict[str, Any] = {"n_value_windows": len(primary_values)}
        if primary_values:
            adjacent = np.diff(primary_values)
            slope = (
                float(np.polyfit(np.arange(len(primary_values)), primary_values, 1)[0])
                if len(primary_values) > 1
                else 0.0
            )
            drift.update(
                {
                    "first_to_last_change": primary_values[-1] - primary_values[0],
                    "max_adjacent_change": (
                        float(np.max(np.abs(adjacent))) if len(adjacent) else 0.0
                    ),
                    "window_value_std": float(np.std(primary_values)),
                    "linear_slope_per_window": slope,
                }
            )

        output: Dict[str, Any] = {
            "enabled": True,
            "ordering": "source_order",
            "window_size": cfg.window_size,
            "windows": list(windows),
            "drift_summary": drift,
        }
        if discounted is not None:
            output["recency_weighted"] = {
                "half_life_events": cfg.half_life,
                "estimators": discounted.finalize(self.config.estimators),
            }
        return output


__all__ = [
    "NonStationaryReplayConfig",
    "ReplayEvaluationConfig",
    "ReplayEvaluator",
    "VALID_REPLAY_ESTIMATORS",
    "VALID_REPLAY_UPDATE_MODES",
]
