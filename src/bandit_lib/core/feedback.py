"""Shared feedback acquisition and delivery policy."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Dict, Mapping, Optional

DELIVERY_EVENT = "event"
DELIVERY_IMMEDIATE = "immediate"
DELIVERY_ROUND_END = "round_end"
DELIVERY_PERIODIC = "periodic"

OBSERVATION_ALL = "all"
OBSERVATION_PERIODIC = "periodic"
OBSERVATION_BUDGETED = "budgeted"

_EXPLICIT_DELIVERY = {DELIVERY_ROUND_END, DELIVERY_PERIODIC}
_OBSERVATION = {OBSERVATION_ALL, OBSERVATION_PERIODIC, OBSERVATION_BUDGETED}


@dataclass(frozen=True)
class FeedbackPolicy:
    """Independent feedback delivery and observation semantics.

    Delivery controls *when* acquired feedback reaches the policy. Observation
    controls *whether* each outcome is acquired at all. ``event`` delivery is
    enabled only by task-set evaluators; ``immediate`` is retained solely as a
    legacy round-mode alias.
    """

    delivery: str = DELIVERY_ROUND_END
    period: int = 1
    observation: str = OBSERVATION_ALL
    observation_period: int = 1
    budget: Optional[int] = None

    @classmethod
    def from_config(
        cls,
        config: Optional[Mapping[str, Any]],
        *,
        legacy_update_at: str = DELIVERY_ROUND_END,
        legacy_feedback_release: Optional[str] = None,
        allow_event: bool = False,
        allow_legacy_immediate: bool = False,
    ) -> "FeedbackPolicy":
        default_delivery = cls._legacy_delivery(
            legacy_update_at=legacy_update_at,
            legacy_feedback_release=legacy_feedback_release,
        )
        if config is None:
            if default_delivery == DELIVERY_EVENT and not allow_event:
                raise ValueError("event-level feedback is not supported by this evaluator")
            if default_delivery == DELIVERY_IMMEDIATE and not allow_legacy_immediate:
                raise ValueError(
                    "event-level immediate feedback is not supported by the current round policy"
                )
            return cls(delivery=default_delivery)

        raw = dict(config)
        unknown = set(raw) - {"delivery", "observation"}
        if unknown:
            raise ValueError(f"unknown feedback policy fields: {sorted(unknown)}")

        delivery_block = raw.get("delivery", default_delivery)
        if isinstance(delivery_block, str):
            delivery_block = {"kind": delivery_block}
        if not isinstance(delivery_block, Mapping):
            raise TypeError("feedback.delivery must be a string or mapping")
        delivery_values = dict(delivery_block)
        unknown_delivery = set(delivery_values) - {"kind", "period"}
        if unknown_delivery:
            raise ValueError(
                f"unknown feedback delivery fields: {sorted(unknown_delivery)}"
            )
        delivery = str(delivery_values.get("kind", default_delivery)).lower()
        delivery = {
            "periodic_release": DELIVERY_PERIODIC,
            "task_set_end": DELIVERY_ROUND_END,
        }.get(delivery, delivery)
        valid_delivery = set(_EXPLICIT_DELIVERY)
        if allow_event:
            valid_delivery.add(DELIVERY_EVENT)
        # Explicit ``immediate`` remains intentionally unsupported; frozen
        # contracts reach it only through legacy_update_at above.
        if delivery not in valid_delivery:
            raise ValueError(f"feedback delivery must be one of {sorted(valid_delivery)}")

        observation_block = raw.get("observation", OBSERVATION_ALL)
        if isinstance(observation_block, str):
            observation_block = {"kind": observation_block}
        if not isinstance(observation_block, Mapping):
            raise TypeError("feedback.observation must be a string or mapping")
        observation_values = dict(observation_block)
        unknown_observation = set(observation_values) - {"kind", "period", "budget"}
        if unknown_observation:
            raise ValueError(
                f"unknown feedback observation fields: {sorted(unknown_observation)}"
            )
        observation = str(observation_values.get("kind", OBSERVATION_ALL)).lower()
        observation = {
            "periodic_observation": OBSERVATION_PERIODIC,
            "budgeted_observation": OBSERVATION_BUDGETED,
        }.get(observation, observation)
        if observation not in _OBSERVATION:
            raise ValueError(f"feedback observation must be one of {sorted(_OBSERVATION)}")

        period = cls._positive_int(
            1 if delivery_values.get("period") is None else delivery_values["period"],
            "feedback delivery period",
        )
        observation_period = cls._positive_int(
            (
                1
                if observation_values.get("period") is None
                else observation_values["period"]
            ),
            "feedback observation period",
        )
        budget = observation_values.get("budget")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, Integral) or int(budget) < 0:
                raise ValueError("feedback observation budget must be a non-negative integer")
            budget = int(budget)
        if observation == OBSERVATION_BUDGETED and budget is None:
            raise ValueError("budgeted feedback observation requires budget")

        return cls(
            delivery=delivery,
            period=period,
            observation=observation,
            observation_period=observation_period,
            budget=budget,
        )

    @staticmethod
    def _legacy_delivery(
        *,
        legacy_update_at: str,
        legacy_feedback_release: Optional[str],
    ) -> str:
        if legacy_feedback_release is not None:
            aliases = {
                "event": DELIVERY_EVENT,
                "task_set_end": DELIVERY_ROUND_END,
            }
            try:
                return aliases[str(legacy_feedback_release).lower()]
            except KeyError as exc:
                raise ValueError(
                    "legacy feedback_release must be 'event' or 'task_set_end'"
                ) from exc
        aliases = {
            "immediate": DELIVERY_IMMEDIATE,
            "round_end": DELIVERY_ROUND_END,
        }
        try:
            return aliases[str(legacy_update_at).lower()]
        except KeyError as exc:
            raise ValueError("legacy update_at must be 'immediate' or 'round_end'") from exc

    @staticmethod
    def _positive_int(value: Any, field_name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
            raise ValueError(f"{field_name} must be a positive integer")
        return int(value)

    def should_observe(self, round_index: int, observed_count: int) -> bool:
        """Return whether the next event in a logical round is acquired."""

        if self.budget is not None and observed_count >= self.budget:
            return False
        if self.observation == OBSERVATION_PERIODIC:
            return round_index % self.observation_period == 0
        return True

    def due_round(self, action_round: int) -> int:
        """Return the logical round at whose end acquired feedback is released."""

        if self.delivery in {DELIVERY_EVENT, DELIVERY_IMMEDIATE, DELIVERY_ROUND_END}:
            return action_round
        if self.delivery == DELIVERY_PERIODIC:
            return ((action_round + self.period - 1) // self.period) * self.period
        raise RuntimeError(f"unsupported feedback delivery: {self.delivery}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "delivery": {
                "kind": self.delivery,
                "period": self.period if self.delivery == DELIVERY_PERIODIC else None,
            },
            "observation": {
                "kind": self.observation,
                "period": (
                    self.observation_period
                    if self.observation == OBSERVATION_PERIODIC
                    else None
                ),
                "budget": self.budget,
            },
        }


__all__ = [
    "DELIVERY_EVENT",
    "DELIVERY_IMMEDIATE",
    "DELIVERY_PERIODIC",
    "DELIVERY_ROUND_END",
    "FeedbackPolicy",
    "OBSERVATION_ALL",
    "OBSERVATION_BUDGETED",
    "OBSERVATION_PERIODIC",
]
