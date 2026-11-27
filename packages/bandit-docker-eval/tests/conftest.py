"""Test-only fallback agents for environments without ``bandit-lib``.

CI installs the arena without optional baseline dependencies.  Most runtime
tests only need a protocol-compliant agent under the historical baseline names,
so register tiny deterministic stand-ins when auto-discovery found nothing.
"""

import pytest

from bandit_docker_eval import register_agent, unregister_agent
from bandit_docker_eval.registry import AGENT_REGISTRY


class _FallbackLinUCB:
    def __init__(self, n_arms=1, **kwargs):
        self.n_arms = int(n_arms)

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None


@pytest.fixture(scope="session", autouse=True)
def _register_fallback_agents():
    originals = {name: AGENT_REGISTRY.get(name) for name in ("linucb", "linucb_ind")}
    for name, original in originals.items():
        if original is None:
            register_agent(name, _FallbackLinUCB)

    yield

    for name, original in originals.items():
        if original is None:
            unregister_agent(name)
