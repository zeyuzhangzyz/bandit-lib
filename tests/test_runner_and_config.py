import unittest
from unittest.mock import patch

import bandit_lib
from bandit_lib import (
    AgentSpec,
    EnvSpec,
    ExperimentConfig,
    ExperimentRunner,
    compare_agents,
    register_agent,
    run_experiment,
    unregister_agent,
)
from bandit_lib.experiment.runner import run_neural_bandit_benchmark


class ConfigAndRunnerTests(unittest.TestCase):
    def test_config_normalizes_metrics_and_seeds(self):
        cfg = ExperimentConfig(
            agents=[AgentSpec("linucb", {})],
            env=EnvSpec("synthetic", {}),
            n_steps=10,
            n_runs=5,
            seeds=[7, 8],
            metrics=["regret", "reward"],
        )
        self.assertEqual(cfg.n_runs, 2)
        self.assertEqual(cfg.seeds, [7, 8])
        self.assertEqual(cfg.metrics, ["regret", "reward"])

    def test_runner_smoke_synthetic(self):
        result = run_experiment(
            agents=["linucb", "ucb1"],
            env="synthetic",
            n_steps=50,
            n_runs=2,
            plot=False,
            verbose=False,
        )
        self.assertEqual(len(result.runs), 4)
        self.assertTrue(all(r.success for r in result.runs))
        summary = result.get_summary("linucb")
        self.assertIn("regret_cumulative_regret_mean", summary)
        self.assertIn("reward_cumulative_reward_mean", summary)

    def test_runner_parallel_smoke(self):
        result = run_experiment(
            agents=["linucb", "club"],
            env="clustering",
            n_steps=40,
            n_runs=2,
            n_arms=10,
            dim=8,
            parallel=True,
            n_jobs=2,
            plot=False,
            verbose=False,
        )
        self.assertEqual(len(result.runs), 4)
        self.assertEqual(sum(1 for r in result.runs if r.success), 4)

    def test_runner_smoke_mab(self):
        result = run_experiment(
            agents=["ucb1", "egreedy"],
            env="mab",
            env_params={"reward_distribution": "bernoulli"},
            n_steps=40,
            n_runs=2,
            n_arms=5,
            dim=1,
            plot=False,
            verbose=False,
        )
        self.assertEqual(len(result.runs), 4)
        self.assertTrue(all(r.success for r in result.runs))

    def test_legacy_runner_injects_structural_defaults_by_capability(self):
        from bandit_lib.core.types import SingleRunConfig
        from bandit_lib.experiment.registry import Registry
        from bandit_lib.experiment.runner import _run_single_legacy

        class _CapabilityEnv:
            def __init__(self, n_arms, dim, n_tasks, seed=None):
                self.n_arms = n_arms
                self.dim = dim
                self.n_tasks = n_tasks
                self.seed = seed

            def reset(self):
                return None

        class _CapabilityAgent:
            def __init__(self, n_arms, dim, n_users):
                self.n_arms = n_arms
                self.dim = dim
                self.n_users = n_users

        captured = {}

        class _Evaluator:
            def __init__(self, env, agent, trackers, verbose):
                captured.update(env=env, agent=agent, trackers=trackers, verbose=verbose)

            def run(self, n_steps):
                return {"n_steps": n_steps}

        Registry.register_env("_capability_env", _CapabilityEnv)
        Registry.register_agent("_capability_agent", _CapabilityAgent)
        self.addCleanup(Registry._envs.pop, "_capability_env", None)
        self.addCleanup(Registry._agents.pop, "_capability_agent", None)
        try:
            cfg = SingleRunConfig(
                agent="_capability_agent",
                agent_params={},
                env="_capability_env",
                env_params={},
                n_arms=7,
                dim=3,
                n_users=11,
                n_steps=5,
                seed=19,
                trackers=[],
            )
            with patch("bandit_lib.evaluation.evaluator.Evaluator", _Evaluator):
                self.assertEqual(_run_single_legacy(cfg), {"n_steps": 5})
        finally:
            from bandit_lib.agents import AGENT_TABLE
            from bandit_lib.envs import ENV_TABLE

            Registry._envs.pop("_capability_env", None)
            Registry._agents.pop("_capability_agent", None)
            ENV_TABLE.pop("_capability_env", None)
            AGENT_TABLE.pop("_capability_agent", None)

        self.assertEqual(captured["env"].n_tasks, 11)
        self.assertEqual(captured["env"].seed, 19)
        self.assertEqual(captured["agent"].n_users, 11)
        self.assertEqual(captured["agent"].n_arms, 7)


class PublicAPITests(unittest.TestCase):
    """Verify the top-level bandit_lib API matches the documented examples."""

    def test_top_level_version(self):
        self.assertIsNotNone(bandit_lib.__version__)

    def test_compare_agents_public_api(self):
        """README quick-start: compare_agents with named params."""
        results = compare_agents(
            agent_names=["linucb", "ucb1"],
            env="synthetic",
            n_steps=40,
            n_runs=2,
            plot=False,
            verbose=False,
        )
        self.assertIsNotNone(results)

    def test_run_experiment_named_params(self):
        """README custom-experiment: run_experiment with named params."""
        result = run_experiment(
            agents=["linucb", "egreedy"],
            env="synthetic",
            n_steps=40,
            n_runs=2,
            agent_params={"linucb": {"alpha": 2.0}},
            plot=False,
            verbose=False,
        )
        self.assertTrue(all(r.success for r in result.runs))

    def test_registered_custom_agent_runs_through_public_api(self):
        @register_agent("_test_custom_public_agent")
        class _CustomAgent:
            def __init__(self, n_arms, dim, **_):
                self.n_arms = n_arms

            def select_arm(self, ctx):
                return 0

            def update(self, ctx, action, reward):
                return None

            def reset(self):
                return None

        try:
            result = run_experiment(
                agents=["_test_custom_public_agent"],
                env="synthetic",
                n_steps=5,
                n_runs=1,
                plot=False,
                verbose=False,
            )
            self.assertEqual(len(result.runs), 1)
            self.assertTrue(result.runs[0].success, result.runs[0].error)
        finally:
            unregister_agent("_test_custom_public_agent")

    def test_experiment_runner_config_api(self):
        """README config-builder API: ExperimentRunner(config).run()."""
        config = ExperimentConfig(
            agents=[AgentSpec("linucb", {}), AgentSpec("ucb1", {})],
            env=EnvSpec("synthetic", {}),
            n_steps=40,
            n_runs=2,
        )
        result = ExperimentRunner(config).run()
        self.assertEqual(len(result.runs), 4)

    def test_neural_benchmark_default_config_path_points_to_repo_root(self):
        captured = {}

        class _StopHere(Exception):
            pass

        def fake_load_yaml(path):
            captured["path"] = path
            raise _StopHere()

        from pathlib import Path
        from unittest.mock import patch

        with patch("bandit_lib.experiment.runner._load_yaml", side_effect=fake_load_yaml):
            with self.assertRaises(_StopHere):
                run_neural_bandit_benchmark(plot=False)

        self.assertEqual(
            Path(captured["path"]).resolve(),
            Path("configs/neural_bandit.yaml").resolve(),
        )


if __name__ == "__main__":
    unittest.main()
