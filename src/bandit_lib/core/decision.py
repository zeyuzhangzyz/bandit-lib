"""Policy-decision capability detection and structural compatibility helpers."""

from __future__ import annotations

from numbers import Integral
from typing import Any, Sequence, Tuple

from ._actions import normalize_available_actions
from .types import Decision


def is_base_default(agent: Any, method_name: str) -> bool:
    """Return whether *method_name* resolves to this framework's base wrapper."""

    for cls in type(agent).__mro__:
        if method_name not in cls.__dict__:
            continue
        return cls.__name__ == "BaseBanditAgent" and cls.__module__.endswith(".core.agent")
    return False


def detect_selection_api(agent: Any) -> str:
    """Choose the richest non-default selection method exposed by an agent."""

    for method_name in ("select_decisions", "select_decision", "select_arms"):
        if callable(getattr(agent, method_name, None)) and not is_base_default(agent, method_name):
            return method_name
    if callable(getattr(agent, "select_arm", None)):
        return "select_arm_fallback"
    raise TypeError(
        "agent must provide select_decisions(), select_arms(), select_decision(), or select_arm()"
    )


def coerce_decision(
    value: Any,
    context: Any,
    *,
    n_arms: int | None = None,
) -> Decision:
    """Normalize and validate a native, structural, or scalar policy decision."""

    if isinstance(value, Decision):
        decision = value
    elif isinstance(value, bool):
        raise TypeError("agent actions must be integer arm indices")
    elif isinstance(value, Integral):
        decision = Decision(action=int(value))
    else:
        try:
            action = value.action
        except AttributeError as exc:
            raise TypeError("decision output must be Decision-like or an integer action") from exc
        decision = Decision(
            action=action,
            probabilities=getattr(value, "probabilities", None),
            scores=getattr(value, "scores", None),
            info=getattr(value, "info", {}),
        )

    try:
        feature_shape = context.features.shape
    except (AttributeError, IndexError, TypeError) as exc:
        raise TypeError("context must expose a feature array") from exc
    if len(feature_shape) == 0:
        raise TypeError("context must expose an arm table or one-dimensional feature vector")
    if len(feature_shape) == 1:
        if isinstance(n_arms, bool) or not isinstance(n_arms, Integral) or int(n_arms) < 1:
            raise TypeError(
                "one-dimensional contexts require the agent to expose a positive integer n_arms"
            )
        n_actions = int(n_arms)
    else:
        n_actions = int(feature_shape[0])
        if n_actions < 1:
            raise ValueError("context must expose at least one candidate arm")
    if not 0 <= decision.action < n_actions:
        raise ValueError(f"agent action={decision.action} out of [0, {n_actions})")
    available = None
    available_actions = getattr(context, "meta", {}).get("available_actions")
    if available_actions is not None:
        available = normalize_available_actions(available_actions, n_arms=n_actions)
        if decision.action not in available:
            raise ValueError(
                f"agent action={decision.action} is not in context available_actions"
            )
    for name, vector in (
        ("probabilities", decision.probabilities),
        ("scores", decision.scores),
    ):
        if vector is not None and vector.shape != (n_actions,):
            raise ValueError(f"Decision.{name} must have shape ({n_actions},)")
    if available is not None and decision.probabilities is not None:
        available_set = set(available.tolist())
        if any(
            probability > 0.0
            for index, probability in enumerate(decision.probabilities)
            if index not in available_set
        ):
            raise ValueError(
                "Decision.probabilities must be zero for unavailable actions"
            )
    return decision


def select_decisions(
    agent: Any,
    contexts: Sequence[Any],
    *,
    api_name: str | None = None,
) -> Tuple[Decision, ...]:
    """Select one normalized decision per context without exposing feedback."""

    contexts = tuple(contexts)
    api_name = api_name or detect_selection_api(agent)
    if api_name == "select_decisions":
        raw = tuple(agent.select_decisions(contexts))
    elif api_name == "select_arms":
        raw = tuple(agent.select_arms(contexts))
    elif api_name == "select_decision":
        raw = tuple(agent.select_decision(context) for context in contexts)
    elif api_name == "select_arm_fallback":
        raw = tuple(agent.select_arm(context) for context in contexts)
    else:
        raise ValueError(f"unknown selection API: {api_name!r}")
    if len(raw) != len(contexts):
        raise ValueError("agent decisions must align one-to-one with contexts")
    n_arms = getattr(agent, "n_arms", None)
    return tuple(
        coerce_decision(value, context, n_arms=n_arms)
        for value, context in zip(raw, contexts)
    )


def attach_decision_info(info: Any, decision: Decision) -> dict[str, Any]:
    """Copy result metadata and add only compact decision diagnostics."""

    output = dict(info or {})
    if decision.propensity is not None:
        output.setdefault("decision_probability", decision.propensity)
    if decision.info:
        output.setdefault("decision_info", dict(decision.info))
    return output


__all__ = [
    "attach_decision_info",
    "coerce_decision",
    "detect_selection_api",
    "is_base_default",
    "select_decisions",
]
