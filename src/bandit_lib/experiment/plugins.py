"""Load user code that registers agents, environments or metrics.

A plugin is a Python file (``my_methods.py``) or an importable module name
(``my_package.methods``). Importing it runs its ``@register_agent``,
``@register_env`` and ``@register_tracker`` decorators, after which campaign
files and the Python API can use the new names like built-in ones::

    # my_methods.py
    from bandit_lib import register_agent, BaseBanditAgent

    @register_agent("my_agent")
    class MyAgent(BaseBanditAgent):
        ...

    # campaign.yaml
    plugins: [my_methods.py]
    agents:
      my_agent: {}

Nothing is copied into bandit-lib: the plugin stays in your own repository.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_LOADED: Dict[str, str] = {}  # resolved source -> sha256 of the code that was imported


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_plugin(entry: str, base_dirs: Iterable[Path] = ()) -> str:
    """Return an absolute path for a ``.py`` entry, or the module name unchanged.

    A relative path is looked up in the current directory first and then in each
    of ``base_dirs`` (the campaign file's directory, for example).
    """
    entry = str(entry)
    if not entry.endswith(".py"):
        return entry
    path = Path(entry).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [Path.cwd() / path] + [Path(d) / path for d in base_dirs]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"plugin file '{entry}' not found (tried {tried})")


def _module_file(name: str) -> Optional[Path]:
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ModuleNotFoundError(f"plugin module '{name}' not found")
    origin = getattr(spec, "origin", None)
    return Path(origin) if origin and origin.endswith(".py") else None


def load_plugin(source: str) -> str:
    """Import one resolved plugin once and return the sha256 of its code."""
    if source in _LOADED:
        return _LOADED[source]
    if source.endswith(".py"):
        path = Path(source)
        digest = _sha256(path)
        module_name = f"bandit_plugin_{path.stem}_{digest[:8]}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load plugin file '{source}'")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    else:
        file = _module_file(source)
        digest = _sha256(file) if file is not None else ""
        importlib.import_module(source)
    _LOADED[source] = digest
    return digest


def load_plugins(entries: Iterable[str], base_dirs: Iterable[Path] = ()) -> List[Dict[str, str]]:
    """Resolve and import plugins; return ``[{"source", "name", "sha256"}, ...]``.

    ``name`` is the file name or module name; with ``sha256`` it identifies the
    code independently of where the file sits on a given machine.
    """
    base_dirs = list(base_dirs)
    loaded = []
    for entry in entries or ():
        source = resolve_plugin(entry, base_dirs)
        digest = load_plugin(source)
        name = Path(source).name if source.endswith(".py") else source
        loaded.append({"source": source, "name": name, "sha256": digest})
    return loaded
