from __future__ import annotations

import inspect
import subprocess
import sys
import unittest

from bandit_lib.agents.classical import LinUCBAgent
from bandit_lib.dashboard.app import _get_agent_tunables


class AgentParamSchemaTests(unittest.TestCase):
    def test_wrapper_signature_is_thin(self):
        sig = inspect.signature(LinUCBAgent.__init__)
        self.assertNotIn("alpha", sig.parameters)
        self.assertNotIn("reg", sig.parameters)
        self.assertIn("kw", sig.parameters)

    def test_cli_info_uses_declared_schema(self):
        result = subprocess.run(
            [sys.executable, "-m", "bandit_lib", "info", "linucb"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("alpha: 1.0", result.stdout)
        self.assertIn("reg: 1.0", result.stdout)

    def test_dashboard_tunables_use_declared_schema(self):
        linucb = _get_agent_tunables("linucb")
        locb = _get_agent_tunables("locb")
        self.assertEqual(linucb["alpha"], 1.0)
        self.assertEqual(linucb["reg"], 1.0)
        self.assertEqual(locb["num_seeds"], 20)
        self.assertFalse(locb["detect_cluster"])

    def test_wrapper_still_accepts_public_kwargs(self):
        agent = LinUCBAgent(n_arms=3, dim=2, alpha=2.5, reg=0.25, seed=7)
        self.assertAlmostEqual(agent.inner.alpha, 2.5)
        self.assertAlmostEqual(agent.inner.reg, 0.25)


if __name__ == "__main__":
    unittest.main()
