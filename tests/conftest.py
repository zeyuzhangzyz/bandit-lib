"""Skip the cross-package tests when the evaluation arena is not installed.

They need ``bandit-docker-eval`` (``uv sync --extra dev --extra benchmark``).
"""

import importlib.util

_ARENA_TESTS = [
    "test_component_seeding.py",
    "test_monorepo_integration.py",
    "test_recommendation_snapshots.py",
]

collect_ignore = [] if importlib.util.find_spec("bandit_docker_eval") else list(_ARENA_TESTS)
