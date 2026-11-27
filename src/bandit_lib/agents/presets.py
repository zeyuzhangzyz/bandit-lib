"""Presets that reproduce the authors' released code of the clustering baselines.

The default agents follow the papers (square-root UCB width, raw estimates in
the edge tests). Each ``*_released`` agent is the same implementation with the
defaults of a released code base, so that it chooses the same arms as that code
on the same stream (checked in ``tests/test_reference_parity.py``):

- ``linucb_ind_released``, ``linucb_global_released``, ``club_released``,
  ``unicorn_released``, ``sclub_released``, ``uniscorn_released``: the code
  released with UniCLUB (Li et al., ICLR 2025), which uses the quadratic width
  ``alpha * x'M^-1x`` and, for CLUB and UniCorn, unit-normalised estimates in
  the edge test.
- ``locb_released``: github.com/banyikun/LOCB (Ban & He, WWW 2021).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Type

from .adapter import AgentAdapter
from .classical import LinUCBGlobalAgent, LinUCBIndAgent
from .clustering import CLUBAgent, LOCBAgent, SCLUBAgent, UniCornAgent, UniSCornAgent


def released_preset(
    base: Type[AgentAdapter], name: str, defaults: Dict[str, Any], doc: str
) -> Type[AgentAdapter]:
    """Subclass ``base`` with other parameter defaults (every key must be declared)."""
    declared = {spec.name for spec in base.PARAMS}
    unknown = set(defaults) - declared
    if unknown:
        raise ValueError(f"{base.__name__} declares no parameter(s) {sorted(unknown)}")
    params = tuple(
        dataclasses.replace(spec, default=defaults[spec.name]) if spec.name in defaults else spec
        for spec in base.PARAMS
    )
    return type(name, (base,), {"PARAMS": params, "__doc__": doc, "__module__": __name__})


_UNICLUB = "as released with UniCLUB (Li et al., ICLR 2025)"

LinUCBIndReleasedAgent = released_preset(
    LinUCBIndAgent,
    "LinUCBIndReleasedAgent",
    {"sqrt_width": False, "alpha": 3.0},
    f"Per-user LinUCB {_UNICLUB}: quadratic width, alpha 3.",
)
LinUCBGlobalReleasedAgent = released_preset(
    LinUCBGlobalAgent,
    "LinUCBGlobalReleasedAgent",
    {"sqrt_width": False, "alpha": 0.5},
    f"Shared LinUCB {_UNICLUB}: quadratic width, alpha 0.5.",
)
CLUBReleasedAgent = released_preset(
    CLUBAgent,
    "CLUBReleasedAgent",
    {"sqrt_width": False, "normalize_theta": True},
    f"CLUB {_UNICLUB}: quadratic width, normalised estimates in the edge test.",
)
UniCornReleasedAgent = released_preset(
    UniCornAgent,
    "UniCornReleasedAgent",
    {"sqrt_width": False, "normalize_theta": True},
    f"UniCorn (UniCLUB) {_UNICLUB}: quadratic width, normalised estimates.",
)
SCLUBReleasedAgent = released_preset(
    SCLUBAgent,
    "SCLUBReleasedAgent",
    {"sqrt_width": False},
    f"SCLUB {_UNICLUB}: quadratic width.",
)
UniSCornReleasedAgent = released_preset(
    UniSCornAgent,
    "UniSCornReleasedAgent",
    {"sqrt_width": False},
    f"UniSCorn (UniSCLUB) {_UNICLUB}: quadratic width.",
)
LOCBReleasedAgent = released_preset(
    LOCBAgent,
    "LOCBReleasedAgent",
    {"sqrt_width": False, "released_code": True},
    "LOCB as released at github.com/banyikun/LOCB: quadratic width, stale cluster "
    "inverses after membership changes, own model from round 40,000.",
)

RELEASED_PRESETS = {
    "linucb_ind_released": LinUCBIndReleasedAgent,
    "linucb_global_released": LinUCBGlobalReleasedAgent,
    "club_released": CLUBReleasedAgent,
    "unicorn_released": UniCornReleasedAgent,
    "sclub_released": SCLUBReleasedAgent,
    "uniscorn_released": UniSCornReleasedAgent,
    "locb_released": LOCBReleasedAgent,
}
