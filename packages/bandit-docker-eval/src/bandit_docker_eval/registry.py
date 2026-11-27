"""Registries for pluggable benchmark components.

``bandit-docker-eval`` is an **arena**: the environment, the interaction loop,
the data loaders, the metrics, and the Docker resource caps are vendored and
frozen. The algorithms themselves are *not* vendored — they live wherever the
user wants and are plugged into the arena through this registry.

Usage
-----

Manual registration::

    from bandit_docker_eval import register_agent
    from my_pkg.agents import MyAgent

    register_agent("my_agent", MyAgent)
    # or as a decorator
    @register_agent("my_agent")
    class MyAgent: ...

Bulk registration from an existing table::

    from bandit_docker_eval import register_agents
    register_agents({"a": A, "b": B})

Dataset registration::

    from bandit_docker_eval import register_dataset

    @register_dataset("my_dataset")
    def load_my_dataset(**params):
        ...

Discovery via entry points (for published packages)::

    # in your pyproject.toml
    [project.entry-points."bandit_docker_eval.agents"]
    my_agent = "my_pkg.agents:MyAgent"

    [project.entry-points."bandit_docker_eval.datasets"]
    my_dataset = "my_pkg.datasets:load_my_dataset"

Zero-config default
-------------------

If ``bandit-lib`` is installed in the same environment, its built-in agents
(``linucb``, ``ucb1``, ``club``, ``neural_ucb``, …) are auto-registered on
first import of ``bandit_docker_eval``. This is a convenience only — the eval
package does not declare ``bandit-lib`` as a runtime dependency, and
evaluation will run fine without it as long as *something* registers the
agent names you reference.

Agent interface
---------------

Registered classes must follow the ``BaseBanditAgent`` protocol:
``select_arm(context)`` and ``update(context, action, reward)``. Constructors
receive ``n_arms`` and ``dim`` as keyword arguments; agents that declare an
``n_users`` constructor parameter (clustering / sharing agents) also receive
``n_users`` — the runtime detects this automatically (via ``param_specs()``
when available, else constructor introspection), so no agent name needs to
be registered here just to opt into it. Any extra per-agent hyperparameters
come from ``BenchmarkConfig.agents[*].params`` and are passed through as
kwargs.

For reproducible paired runs, compatible constructors also receive the
evaluation ``seed``. A constructor is compatible when it declares ``seed``,
lists it in ``param_specs()``, or accepts ``**kwargs``. An explicit seed in
the per-agent parameter map takes precedence over the evaluation seed.

Agents may optionally expose ``get_diagnostics() -> dict``. The runtime calls
it once after an evaluation and aggregates scalar final-state values across
seeds without feeding them back into the interaction loop.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Type

AGENT_REGISTRY: Dict[str, type] = {}
DATASET_REGISTRY: Dict[str, Callable] = {}
ENVIRONMENT_REGISTRY: Dict[str, Callable] = {}


def register_agent(name: str, cls: Type = None):
    """Register *cls* under *name*. Usable as a decorator or a plain call.

    As a function::

        register_agent("my_agent", MyAgent)

    As a decorator::

        @register_agent("my_agent")
        class MyAgent: ...
    """
    if cls is not None:
        AGENT_REGISTRY[name] = cls
        return cls

    def _decorator(inner_cls: Type) -> Type:
        AGENT_REGISTRY[name] = inner_cls
        return inner_cls

    return _decorator


def register_agents(table: Mapping[str, Type]) -> None:
    """Bulk-register from a ``{name: class}`` mapping."""
    AGENT_REGISTRY.update(table)


def unregister_agent(name: str) -> None:
    """Remove an agent from the registry (no-op if missing)."""
    AGENT_REGISTRY.pop(name, None)


def get_agent(name: str) -> Type:
    """Look up a registered agent class by name.

    Raises ``KeyError`` with a helpful message if not registered.
    """
    if name not in AGENT_REGISTRY:
        raise KeyError(
            f"Agent '{name}' is not registered. "
            f"Registered agents: {sorted(AGENT_REGISTRY.keys())}. "
            f"Call register_agent(name, cls) or import a module that "
            f"registers it before running the benchmark."
        )
    return AGENT_REGISTRY[name]


def list_agents() -> list[str]:
    """Return the sorted list of currently registered agent names."""
    return sorted(AGENT_REGISTRY.keys())


def register_dataset(name: str, loader: Callable = None):
    """Register a dataset loader under *name*.

    The loader is called as ``loader(**dataset_params)`` and must return a
    ``DataBundle``-compatible object. Usable as a decorator or plain function.
    """
    if loader is not None:
        DATASET_REGISTRY[name] = loader
        return loader

    def _decorator(inner_loader: Callable) -> Callable:
        DATASET_REGISTRY[name] = inner_loader
        return inner_loader

    return _decorator


def unregister_dataset(name: str) -> None:
    """Remove a dataset loader from the registry (no-op if missing)."""
    DATASET_REGISTRY.pop(name, None)


def get_dataset(name: str) -> Callable:
    """Look up a registered dataset loader by name."""
    if name not in DATASET_REGISTRY:
        raise KeyError(
            f"Dataset '{name}' is not registered. "
            f"Registered datasets: {sorted(DATASET_REGISTRY.keys())}. "
            f"Call register_dataset(name, loader) or import a module that "
            f"registers it before running the benchmark."
        )
    return DATASET_REGISTRY[name]


def list_datasets() -> list[str]:
    """Return the sorted list of registered custom dataset names."""
    return sorted(DATASET_REGISTRY.keys())


def register_environment(name: str, factory: Callable = None):
    """Register a task environment factory (call or decorator form).

    The runtime supplies only constructor parameters the factory declares,
    plus explicit ``environment_params``. This keeps environment plugins
    independent from dataset and algorithm names.
    """
    if factory is not None:
        ENVIRONMENT_REGISTRY[name] = factory
        return factory

    def _decorator(inner_factory: Callable) -> Callable:
        ENVIRONMENT_REGISTRY[name] = inner_factory
        return inner_factory

    return _decorator


register_env = register_environment


def unregister_environment(name: str) -> None:
    ENVIRONMENT_REGISTRY.pop(name, None)


unregister_env = unregister_environment


def get_environment(name: str) -> Callable:
    if name not in ENVIRONMENT_REGISTRY:
        raise KeyError(
            f"Environment '{name}' is not registered. "
            f"Registered environments: {sorted(ENVIRONMENT_REGISTRY)}. "
            "Call register_environment(name, factory) or import its module."
        )
    return ENVIRONMENT_REGISTRY[name]


get_env = get_environment


def list_environments() -> list[str]:
    return sorted(ENVIRONMENT_REGISTRY)


list_envs = list_environments


# ── Optional auto-loaders ────────────────────────────────────────────


def _try_auto_load_bandit_lib() -> int:
    """Populate the registry from ``bandit_lib.agents.AGENT_TABLE`` if present.

    Silent no-op when ``bandit-lib`` is not installed. Returns the number of
    agents added (useful for diagnostics).
    """
    try:
        from bandit_lib.agents import AGENT_TABLE  # type: ignore
    except ImportError:
        return 0

    before = len(AGENT_REGISTRY)
    for name, cls in AGENT_TABLE.items():
        AGENT_REGISTRY.setdefault(name, cls)
    return len(AGENT_REGISTRY) - before


def _try_auto_load_entry_points() -> int:
    """Populate the registry from the ``bandit_docker_eval.agents`` entry point group.

    Users / third-party packages can declare agents in their ``pyproject.toml``::

        [project.entry-points."bandit_docker_eval.agents"]
        my_agent = "my_pkg.agents:MyAgent"

    Returns the number of agents added.
    """
    try:
        from importlib.metadata import entry_points
    except ImportError:
        return 0

    eps = []
    for group in ("bandit.agents", "bandit_docker_eval.agents"):
        try:
            eps.extend(entry_points(group=group))
        except TypeError:
            eps.extend(entry_points().get(group, []))

    before = len(AGENT_REGISTRY)
    seen = set()
    for ep in eps:
        if ep.name in seen:
            continue
        seen.add(ep.name)
        try:
            cls = ep.load()
        except Exception:
            continue
        AGENT_REGISTRY.setdefault(ep.name, cls)
    return len(AGENT_REGISTRY) - before


def _try_auto_load_dataset_entry_points() -> int:
    """Populate the dataset registry from ``bandit_docker_eval.datasets``."""
    try:
        from importlib.metadata import entry_points
    except ImportError:
        return 0

    try:
        eps = entry_points(group="bandit_docker_eval.datasets")
    except TypeError:
        grouped = entry_points()
        eps = grouped.get("bandit_docker_eval.datasets", [])

    before = len(DATASET_REGISTRY)
    for ep in eps:
        try:
            loader = ep.load()
        except Exception:
            continue
        DATASET_REGISTRY.setdefault(ep.name, loader)
    return len(DATASET_REGISTRY) - before


def _try_auto_load_environment_entry_points() -> int:
    """Populate environments from ``bandit_docker_eval.environments``."""
    try:
        from importlib.metadata import entry_points
    except ImportError:
        return 0

    eps = []
    for group in ("bandit.environments", "bandit_docker_eval.environments"):
        try:
            eps.extend(entry_points(group=group))
        except TypeError:  # pragma: no cover - Python 3.9 compatibility
            eps.extend(entry_points().get(group, []))

    before = len(ENVIRONMENT_REGISTRY)
    seen = set()
    for ep in eps:
        if ep.name in seen:
            continue
        seen.add(ep.name)
        try:
            factory = ep.load()
        except Exception:
            continue
        ENVIRONMENT_REGISTRY.setdefault(ep.name, factory)
    return len(ENVIRONMENT_REGISTRY) - before


# Auto-load on module import — cheap and covers the common case.
_try_auto_load_bandit_lib()
_try_auto_load_entry_points()
_try_auto_load_dataset_entry_points()

# Built-in arena environments use the same registry as third-party plugins.
from .envs.bandit_dataset import BanditDatasetEnv  # noqa: E402
from .envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv  # noqa: E402
from .envs.mab import StochasticMABEnv  # noqa: E402
from .envs.real_data import RealDataEnv  # noqa: E402
from .envs.synthetic import SyntheticLinearEnv  # noqa: E402

ENVIRONMENT_REGISTRY.setdefault("mab", StochasticMABEnv)
ENVIRONMENT_REGISTRY.setdefault("synthetic", SyntheticLinearEnv)
ENVIRONMENT_REGISTRY.setdefault("clustering", ClusteringBanditEnv)
ENVIRONMENT_REGISTRY.setdefault("heterogeneous", HeterogeneousItemEnv)
ENVIRONMENT_REGISTRY.setdefault("real_data", RealDataEnv)
ENVIRONMENT_REGISTRY.setdefault("bandit_dataset", BanditDatasetEnv)
_try_auto_load_environment_entry_points()
