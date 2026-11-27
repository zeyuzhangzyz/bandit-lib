"""
Adapter that bridges the internal ``_impl`` agent implementations
to the new ``bandit_lib`` :class:`BaseBanditAgent` interface.

All concrete agent classes in ``bandit_lib.agents`` inherit from
:class:`AgentAdapter`.  The adapter delegates ``select_arm`` → inner
``select_action`` and ``update`` → inner ``update``, handling the
``ArmContext`` ↔ raw-ndarray + kwargs translation.
"""

from typing import Any, Dict, Tuple

from ..core.agent import BaseBanditAgent
from ..core.types import ArmContext
from .params import ParamSpec, get_param_specs, resolve_param_defaults


class AgentAdapter(BaseBanditAgent):
    """Thin wrapper around an ``_impl`` agent.

    Subclasses only need to set ``self._inner`` to the wrapped agent
    instance (in their ``__init__``), and everything else is handled.
    """

    _inner: Any  # agent implementation from _impl/
    PARAMS: Tuple[ParamSpec, ...] = ()
    _FRAMEWORK_PARAMS = (
        ParamSpec(
            "seed",
            None,
            int,
            "Per-run random seed injected by the experiment runner.",
            expose=False,
        ),
    )

    @classmethod
    def param_specs(cls) -> Tuple[ParamSpec, ...]:
        """Return the declared user-facing hyperparameter schema."""
        specs = get_param_specs(cls)
        names = {spec.name for spec in specs}
        return specs + tuple(spec for spec in cls._FRAMEWORK_PARAMS if spec.name not in names)

    @classmethod
    def resolve_params(cls, **kwargs: Any) -> Dict[str, Any]:
        """Fill declared defaults while remaining permissive about extra kwargs."""
        return resolve_param_defaults(cls, kwargs)

    def select_arm(self, ctx: ArmContext) -> int:
        features = ctx.features  # (n_items, dim) or (dim,)
        kwargs: Dict[str, Any] = {}
        if ctx.user_id is not None:
            kwargs["user_id"] = ctx.user_id
        kwargs.update(ctx.meta)
        return int(self._inner.select_action(features, **kwargs))

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        features = ctx.features
        info: Dict[str, Any] = {}
        if ctx.user_id is not None:
            info["user_id"] = ctx.user_id
        info.update(ctx.meta)
        self._inner.update(features, action, reward, **info)

    def reset(self) -> None:
        self._inner.reset()

    def get_cluster_labels(self):
        """Return current user->cluster assignment (or ``None`` if not a clustering agent)."""
        inner = self._inner
        assignments = getattr(inner, "cluster_assignments", None)
        if assignments is None:
            return None
        # ``cluster_assignments`` may be a property (ndarray) or a method
        return assignments() if callable(assignments) else assignments

    def set_ground_truth(self, true_cluster_ids) -> None:
        """Inject ground-truth cluster labels (used by oracle baselines)."""
        if hasattr(self._inner, "set_ground_truth"):
            self._inner.set_ground_truth(true_cluster_ids)

    @property
    def name(self) -> str:
        return self._inner.get_name()

    # Expose internals for introspection
    @property
    def inner(self):
        return self._inner
