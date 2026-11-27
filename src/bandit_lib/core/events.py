"""Event-batch trigger semantics."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Optional

TRIGGER_SLOT = "slot"
TRIGGER_EVENT = "event"


@dataclass(frozen=True)
class FeedbackTrigger:
    """Release acquired feedback every fixed number of slots or events."""

    unit: str = TRIGGER_SLOT
    period: int = 1

    def __post_init__(self) -> None:
        unit = {
            "round": TRIGGER_SLOT,
            "slots": TRIGGER_SLOT,
            "interaction": TRIGGER_EVENT,
            "events": TRIGGER_EVENT,
        }.get(str(self.unit).lower(), str(self.unit).lower())
        if unit not in {TRIGGER_SLOT, TRIGGER_EVENT}:
            raise ValueError("FeedbackTrigger.unit must be 'slot' or 'event'")
        if (
            isinstance(self.period, bool)
            or not isinstance(self.period, Integral)
            or int(self.period) <= 0
        ):
            raise ValueError("FeedbackTrigger.period must be a positive integer")
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "period", int(self.period))

    @classmethod
    def from_config(cls, config: Optional[Any]) -> "FeedbackTrigger":
        if config is None:
            return cls()
        if isinstance(config, str):
            raw = {"kind": config}
        elif isinstance(config, Mapping):
            raw = dict(config)
        else:
            raise TypeError("feedback trigger must be a string or mapping")
        unknown = set(raw) - {"kind", "unit", "period"}
        if unknown:
            raise ValueError(f"unknown feedback trigger fields: {sorted(unknown)}")

        kind = str(raw.get("kind", "")).lower()
        kind_unit = {
            "every_slot": TRIGGER_SLOT,
            "every_slots": TRIGGER_SLOT,
            "slot": TRIGGER_SLOT,
            "every_event": TRIGGER_EVENT,
            "every_events": TRIGGER_EVENT,
            "event": TRIGGER_EVENT,
        }.get(kind)
        if kind and kind_unit is None:
            raise ValueError(
                "feedback trigger kind must be 'every_slots' or 'every_events'"
            )
        explicit_unit = raw.get("unit")
        if explicit_unit is not None and kind_unit is not None:
            normalized = cls(unit=str(explicit_unit), period=1).unit
            if normalized != kind_unit:
                raise ValueError("feedback trigger kind and unit disagree")
        unit = explicit_unit if explicit_unit is not None else (kind_unit or TRIGGER_SLOT)
        return cls(unit=str(unit), period=raw.get("period", 1))

    def due_after_slot(self, slot_index: int) -> bool:
        return self.unit == TRIGGER_SLOT and slot_index % self.period == 0

    def due_after_event(self, event_index: int) -> bool:
        return self.unit == TRIGGER_EVENT and event_index % self.period == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "every_slots" if self.unit == TRIGGER_SLOT else "every_events",
            "period": self.period,
        }


__all__ = ["FeedbackTrigger", "TRIGGER_EVENT", "TRIGGER_SLOT"]
