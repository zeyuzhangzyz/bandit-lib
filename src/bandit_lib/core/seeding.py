"""Stable component-keyed seed derivation for reproducible experiments."""

from __future__ import annotations

import hashlib
from numbers import Integral
from typing import Iterable

SEED_DERIVATION_SCHEMA_VERSION = "bandit-component-seeds/v1"


def derive_component_seed(root_seed: int, component: str) -> int:
    """Derive a stable unsigned 32-bit seed from a root seed and component key."""

    if isinstance(root_seed, bool) or not isinstance(root_seed, Integral):
        raise TypeError("root_seed must be an integer")
    if not isinstance(component, str) or not component:
        raise ValueError("component must be a non-empty string")
    payload = (
        f"{SEED_DERIVATION_SCHEMA_VERSION}\0{int(root_seed)}\0{component}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def derive_component_seeds(root_seed: int, components: Iterable[str]) -> dict[str, int]:
    """Derive independently keyed streams without depending on request order."""

    labels = tuple(components)
    if len(set(labels)) != len(labels):
        raise ValueError("component keys must be unique")
    return {label: derive_component_seed(root_seed, label) for label in labels}


__all__ = [
    "SEED_DERIVATION_SCHEMA_VERSION",
    "derive_component_seed",
    "derive_component_seeds",
]
