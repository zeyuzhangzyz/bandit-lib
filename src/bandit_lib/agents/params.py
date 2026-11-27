"""Agent parameter schema helpers.

This module centralizes user-facing hyperparameter metadata so the CLI,
dashboard, and thin agent wrappers can share a single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Tuple


@dataclass(frozen=True)
class ParamSpec:
    """Descriptor for one user-facing agent hyperparameter."""

    name: str
    default: Any
    type: type | None = None
    description: str = ""
    expose: bool = True


def get_param_specs(agent_cls: type) -> Tuple[ParamSpec, ...]:
    """Return the declared parameter specs for an agent class."""
    specs = getattr(agent_cls, "PARAMS", ())
    return tuple(specs)


def resolve_param_defaults(agent_cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Merge declared defaults into *kwargs* without rejecting extra keys."""
    resolved = dict(kwargs)
    for spec in get_param_specs(agent_cls):
        if spec.expose and spec.name not in resolved:
            resolved[spec.name] = spec.default
    return resolved


def get_tunable_defaults(agent_cls: type) -> dict[str, Any]:
    """Return JSON-friendly tunable defaults for UI/CLI discovery."""
    params: dict[str, Any] = {}
    for spec in get_param_specs(agent_cls):
        if spec.expose and isinstance(spec.default, (int, float, bool, str)):
            params[spec.name] = spec.default
    return params


def iter_param_rows(agent_cls: type) -> Iterable[tuple[str, Any, str]]:
    """Yield rows suitable for CLI help rendering."""
    for spec in get_param_specs(agent_cls):
        if spec.expose:
            yield spec.name, spec.default, spec.description
