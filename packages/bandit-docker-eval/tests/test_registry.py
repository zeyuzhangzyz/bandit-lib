"""Tests for the pluggable agent registry."""

import unittest

from bandit_docker_eval import (
    AGENT_REGISTRY,
    get_agent,
    list_agents,
    register_agent,
    register_agents,
    run_evaluation,
    unregister_agent,
)
from bandit_docker_eval.runtime import _agent_accepts_n_users


class _DummyAgent:
    """Minimal agent: always picks arm 0, records no state."""

    def __init__(self, n_arms, dim, **kwargs):
        self.n_arms = n_arms
        self.dim = dim
        self.kwargs = kwargs

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None


class _DummyClusteringAgent:
    """Agent that names ``n_users`` directly in its constructor signature.

    Records the ``n_users`` it was constructed with on the class itself so
    tests can confirm the value actually reached the agent, not just that
    the run didn't raise.
    """

    last_n_users = None

    def __init__(self, n_arms, dim, n_users=50, **kwargs):
        self.n_arms = n_arms
        self.dim = dim
        self.n_users = n_users
        self.kwargs = kwargs
        type(self).last_n_users = n_users

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None


class _FakeParamSpec:
    """Stand-in for ``bandit_lib.agents.params.ParamSpec`` — only ``.name`` matters."""

    def __init__(self, name):
        self.name = name


class _DummyParamSpecsAgent:
    """Agent that hides ``n_users`` behind ``**kwargs`` but declares it via ``param_specs()``,
    mirroring how every ``bandit_lib.agents.AgentAdapter`` subclass works."""

    @classmethod
    def param_specs(cls):
        return (_FakeParamSpec("n_users"), _FakeParamSpec("alpha"))

    def __init__(self, n_arms, dim, **kwargs):
        self.n_arms = n_arms
        self.dim = dim
        self.kwargs = kwargs

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None


class _DummyIncompleteParamSpecsAgent:
    """Agent whose param_specs() omits n_users even though the constructor
    still requires it — e.g. a plugin author forgot to declare it, or only
    lists *tunable* hyperparameters and treats n_users as structural. The
    runtime must not trust param_specs() alone and skip the constructor."""

    @classmethod
    def param_specs(cls):
        return (_FakeParamSpec("alpha"),)

    def __init__(self, n_arms, dim, n_users, alpha=1.0, **kwargs):
        self.n_arms = n_arms
        self.dim = dim
        self.n_users = n_users
        self.kwargs = kwargs

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None


class RegistryTests(unittest.TestCase):
    def tearDown(self):
        unregister_agent("dummy_test_agent")
        unregister_agent("dummy_via_decorator")

    def test_register_and_get(self):
        register_agent("dummy_test_agent", _DummyAgent)
        self.assertIn("dummy_test_agent", AGENT_REGISTRY)
        self.assertIs(get_agent("dummy_test_agent"), _DummyAgent)
        self.assertIn("dummy_test_agent", list_agents())

    def test_register_as_decorator(self):
        @register_agent("dummy_via_decorator")
        class A(_DummyAgent):
            pass

        self.assertIs(AGENT_REGISTRY["dummy_via_decorator"], A)

    def test_register_agents_bulk(self):
        register_agents({"dummy_test_agent": _DummyAgent})
        self.assertIn("dummy_test_agent", AGENT_REGISTRY)

    def test_unknown_agent_raises_with_registered_list(self):
        with self.assertRaises(KeyError) as ctx:
            get_agent("does_not_exist_XYZ")
        msg = str(ctx.exception)
        self.assertIn("does_not_exist_XYZ", msg)
        self.assertIn("Registered agents", msg)

    def test_dummy_agent_runs_end_to_end(self):
        """Smoke: a freshly registered agent can be evaluated by the arena."""
        register_agent("dummy_test_agent", _DummyAgent)
        report = run_evaluation(
            dataset="synthetic",
            agents=["dummy_test_agent"],
            n_steps=5,
            n_runs=1,
            n_arms=5,
            perspectives=["reward"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        self.assertIn("dummy_test_agent", report["results"])


class AgentAcceptsNUsersTests(unittest.TestCase):
    """`_agent_accepts_n_users` must detect a need for `n_users` from the
    agent class itself, without bandit-docker-eval hand-listing agent names
    (the old `_CLUSTERING_AGENTS` set went stale every time bandit-lib added
    a clustering agent — see CONTRACTS.md's "no source-level promotion"
    guarantee for pluggable agents)."""

    def test_agent_accepts_n_users_constructor_signature_returns_true(self):
        # Arrange: agent names n_users directly in its __init__ signature.
        agent_cls = _DummyClusteringAgent

        # Act
        accepts = _agent_accepts_n_users(agent_cls)

        # Assert
        self.assertTrue(accepts)

    def test_agent_accepts_n_users_param_specs_returns_true(self):
        # Arrange: agent only exposes n_users via param_specs(), as every
        # bandit_lib.agents.AgentAdapter clustering subclass does.
        agent_cls = _DummyParamSpecsAgent

        # Act
        accepts = _agent_accepts_n_users(agent_cls)

        # Assert
        self.assertTrue(accepts)

    def test_agent_accepts_n_users_incomplete_param_specs_falls_back_to_signature(self):
        # Arrange: param_specs() omits n_users, but the constructor still
        # requires it — regression test for a bug where param_specs() short-
        # circuited the check and the constructor signature was never
        # consulted, starving the agent of a required argument.
        agent_cls = _DummyIncompleteParamSpecsAgent

        # Act
        accepts = _agent_accepts_n_users(agent_cls)

        # Assert
        self.assertTrue(accepts)

    def test_agent_accepts_n_users_plain_agent_returns_false(self):
        # Arrange: agent has neither an explicit n_users parameter nor
        # param_specs() metadata declaring one.
        agent_cls = _DummyAgent

        # Act
        accepts = _agent_accepts_n_users(agent_cls)

        # Assert
        self.assertFalse(accepts)

    def test_agent_accepts_n_users_unregistered_clustering_agent_runs_end_to_end(self):
        # Arrange: register a clustering-style agent under a brand-new name
        # that bandit-docker-eval has never seen — regression test for the
        # bug where only hand-listed agent names received n_users.
        register_agent("dummy_n_users_signature", _DummyClusteringAgent)
        self.addCleanup(unregister_agent, "dummy_n_users_signature")
        _DummyClusteringAgent.last_n_users = None

        # Act
        report = run_evaluation(
            dataset="synthetic",
            agents=["dummy_n_users_signature"],
            n_steps=5,
            n_runs=1,
            n_arms=4,
            n_users=7,
            perspectives=["reward"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )

        # Assert: the run completed and the runtime-resolved n_users (7)
        # actually reached the agent constructor.
        self.assertIn("dummy_n_users_signature", report["results"])
        self.assertEqual(_DummyClusteringAgent.last_n_users, 7)


if __name__ == "__main__":
    unittest.main()
