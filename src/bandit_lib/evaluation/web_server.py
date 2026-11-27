"""Compatibility exports for the unified Flask dashboard server.

The implementation lives in :mod:`bandit_lib.dashboard.app`.  Keeping these
exports preserves the public API used by older scripts without maintaining a
second HTTP server with a different set of endpoints.
"""


def create_dashboard_server(*args, **kwargs):
    from bandit_lib.dashboard.app import create_dashboard_server as _create

    return _create(*args, **kwargs)


def run_dashboard_server(*args, **kwargs):
    from bandit_lib.dashboard.app import run_dashboard_server as _run

    return _run(*args, **kwargs)


__all__ = ["create_dashboard_server", "run_dashboard_server"]
