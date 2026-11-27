"""Shared utilities for the Docker evaluation harness."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def docker_available() -> bool:
    """Return True if the ``docker`` CLI is installed and the daemon answers."""
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


# Back-compat alias.
_docker_available = docker_available


def find_repo_root(start: Path) -> Path:
    """Walk upward from *start* until a ``pyproject.toml`` + ``docker/`` is found.

    Used by the Docker runner to locate the build context without baking a
    specific ``parents[N]`` depth into the code — which breaks whenever the
    package is relocated.
    """
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "docker").is_dir():
            return candidate
    # Fallback: grandparent of the package src layout
    # __file__ = <repo>/src/bandit_docker_eval/util.py
    #              parents[0]      [1]      [2]
    #           = bandit_docker_eval, src, <repo-root>
    return current.parents[2] if len(current.parents) >= 3 else current
