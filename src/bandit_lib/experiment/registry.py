"""
Decorator-based registry for agents, environments, and trackers.

Usage::

    from bandit_lib.experiment import Registry

    Registry.list_agents()
    agent_cls = Registry.get_agent("club")
    env_cls   = Registry.get_env("clustering")
"""

from typing import Dict, Optional, Type

from ..agents import AGENT_TABLE
from ..core.agent import BaseBanditAgent
from ..core.env import BaseEnvironment
from ..core.tracker import TRACKER_TABLE, BaseTracker
from ..envs import ENV_TABLE


class Registry:
    """Unified registry for all framework components."""

    _agents: Dict[str, Type] = dict(AGENT_TABLE)
    _envs: Dict[str, Type] = dict(ENV_TABLE)
    _trackers: Dict[str, Type] = dict(TRACKER_TABLE)

    # -- Agent --

    @classmethod
    def register_agent(cls, name: str, agent_cls: Type[BaseBanditAgent]) -> None:
        cls._agents[name] = agent_cls
        AGENT_TABLE[name] = agent_cls

    @classmethod
    def get_agent(cls, name: str) -> Type[BaseBanditAgent]:
        if name not in cls._agents:
            raise KeyError(f"Unknown agent '{name}'. Available: {cls.list_agents()}")
        return cls._agents[name]

    @classmethod
    def list_agents(cls):
        return sorted(cls._agents.keys())

    # -- Env --

    @classmethod
    def register_env(cls, name: str, env_cls: Type[BaseEnvironment]) -> None:
        cls._envs[name] = env_cls
        ENV_TABLE[name] = env_cls

    @classmethod
    def get_env(cls, name: str) -> Type[BaseEnvironment]:
        if name not in cls._envs:
            raise KeyError(f"Unknown env '{name}'. Available: {cls.list_envs()}")
        return cls._envs[name]

    @classmethod
    def list_envs(cls):
        return sorted(cls._envs.keys())

    # -- Tracker --

    @classmethod
    def register_tracker(cls, name: str, tracker_cls: Type[BaseTracker]) -> None:
        cls._trackers[name] = tracker_cls
        TRACKER_TABLE[name] = tracker_cls

    @classmethod
    def get_tracker(cls, name: str) -> Type[BaseTracker]:
        if name not in cls._trackers:
            raise KeyError(f"Unknown tracker '{name}'. Available: {cls.list_trackers()}")
        return cls._trackers[name]

    @classmethod
    def list_trackers(cls):
        return sorted(cls._trackers.keys())


def register_agent(name: str, agent_cls: Optional[Type[BaseBanditAgent]] = None):
    """Register an agent under ``name``.

    Usable either as ``register_agent("my_agent", MyAgent)`` or as a
    decorator. The registration feeds both ``Registry`` and ``AGENT_TABLE`` so
    high-level helpers and sibling packages that inspect bandit-lib's agent
    table see the same set of algorithms.
    """
    if agent_cls is not None:
        Registry.register_agent(name, agent_cls)
        return agent_cls

    def _decorator(inner_cls: Type[BaseBanditAgent]) -> Type[BaseBanditAgent]:
        Registry.register_agent(name, inner_cls)
        return inner_cls

    return _decorator


def unregister_agent(name: str) -> None:
    """Remove an agent registration if present."""
    Registry._agents.pop(name, None)
    AGENT_TABLE.pop(name, None)


def get_agent(name: str) -> Type[BaseBanditAgent]:
    """Return a registered agent class."""
    return Registry.get_agent(name)


def list_agents():
    """Return sorted registered agent names."""
    return Registry.list_agents()


def register_env(name: str, env_cls: Optional[Type[BaseEnvironment]] = None):
    """Register an environment under ``name`` (call or decorator form)."""
    if env_cls is not None:
        Registry.register_env(name, env_cls)
        return env_cls

    def _decorator(inner_cls: Type[BaseEnvironment]) -> Type[BaseEnvironment]:
        Registry.register_env(name, inner_cls)
        return inner_cls

    return _decorator


register_environment = register_env


def register_tracker(name: str, tracker_cls: Optional[Type[BaseTracker]] = None):
    """Register a metric (a :class:`BaseTracker` subclass) under ``name``.

    Call or decorator form. Campaigns and ``ExperimentConfig(metrics=[...])``
    then accept ``name``. The constructor may declare any of ``checkpoints``
    (rounds at which to record a curve, or ``None``), ``agent``, ``env`` and
    ``n_steps``; each is passed when declared. Results are read from
    ``get_results()``: numbers become final values, ``curve_cumulative_<key>``
    with ``curve_rounds`` or ``per_step_<key>`` become curves.
    """
    if tracker_cls is not None:
        Registry.register_tracker(name, tracker_cls)
        return tracker_cls

    def _decorator(inner_cls: Type[BaseTracker]) -> Type[BaseTracker]:
        Registry.register_tracker(name, inner_cls)
        return inner_cls

    return _decorator


def unregister_tracker(name: str) -> None:
    """Remove a metric registration if present."""
    Registry._trackers.pop(name, None)
    TRACKER_TABLE.pop(name, None)


def unregister_env(name: str) -> None:
    """Remove an environment registration if present."""
    Registry._envs.pop(name, None)
    ENV_TABLE.pop(name, None)


unregister_environment = unregister_env


def get_env(name: str) -> Type[BaseEnvironment]:
    """Return a registered environment class."""
    return Registry.get_env(name)


get_environment = get_env


def list_envs():
    """Return sorted registered environment names."""
    return Registry.list_envs()


list_environments = list_envs


def _entry_points_for(group: str):
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover
        return []

    try:
        return entry_points(group=group)
    except TypeError:  # pragma: no cover - Python <3.10 compatibility
        return entry_points().get(group, [])


def _try_auto_load_agent_entry_points() -> int:
    """Load third-party algorithms from neutral and legacy groups."""
    before = len(Registry._agents)
    seen = set()
    for group in ("bandit.agents", "bandit_lib.agents"):
        for entry in _entry_points_for(group):
            if entry.name in seen:
                continue
            seen.add(entry.name)
            try:
                agent_cls = entry.load()
            except Exception:
                continue
            if entry.name not in Registry._agents:
                Registry.register_agent(entry.name, agent_cls)
    return len(Registry._agents) - before


def _try_auto_load_environment_entry_points() -> int:
    """Load third-party environments from the public entry-point group."""

    before = len(Registry._envs)
    seen = set()
    for group in ("bandit.environments", "bandit_lib.environments"):
        for entry in _entry_points_for(group):
            if entry.name in seen:
                continue
            seen.add(entry.name)
            try:
                env_cls = entry.load()
            except Exception:
                continue
            if entry.name not in Registry._envs:
                Registry.register_env(entry.name, env_cls)
    return len(Registry._envs) - before


def _try_auto_load_tracker_entry_points() -> int:
    """Load third-party metrics from the ``bandit.trackers`` entry-point group."""
    before = len(Registry._trackers)
    for entry in _entry_points_for("bandit.trackers"):
        try:
            tracker_cls = entry.load()
        except Exception:
            continue
        if entry.name not in Registry._trackers:
            Registry.register_tracker(entry.name, tracker_cls)
    return len(Registry._trackers) - before


_try_auto_load_agent_entry_points()
_try_auto_load_environment_entry_points()
_try_auto_load_tracker_entry_points()
