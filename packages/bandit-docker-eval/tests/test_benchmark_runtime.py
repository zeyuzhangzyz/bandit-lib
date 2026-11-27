import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from bandit_docker_eval import local_runner
from bandit_docker_eval.core.seeding import derive_component_seed
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.docker_runner import DockerBenchmark
from bandit_docker_eval.envs.real_data import RealDataEnv
from bandit_docker_eval.runtime import run_evaluation


class BenchmarkRuntimeTests(unittest.TestCase):
    def test_local_runner_reuses_shared_runtime(self):
        self.assertIs(local_runner.run_evaluation, run_evaluation)

    def test_shared_runtime_smoke_synthetic(self):
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=20,
            n_runs=1,
            n_arms=5,
            perspectives=["reward", "regret"],
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        self.assertEqual(report["meta"]["dataset"], "synthetic")
        self.assertEqual(report["meta"]["n_runs"], 1)
        self.assertEqual(report["meta"]["n_arms"], 5)
        self.assertIn("linucb", report["results"])
        self.assertIn("reward", report["rankings"])

    def test_shared_runtime_applies_agent_params(self):
        captured = {}

        class RecordingAgent:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def select_arm(self, context):
                return 0

            def update(self, context, action, reward):
                return None

        from bandit_docker_eval import register_agent, unregister_agent

        register_agent("recording_agent", RecordingAgent)
        try:
            report = run_evaluation(
                dataset="synthetic",
                agents=["recording_agent"],
                agent_params={"recording_agent": {"alpha": 3.5}},
                n_steps=1,
                n_runs=1,
                n_arms=5,
                perspectives=["reward"],
                search_preprocessed=False,
                fallback_data_dir=None,
                log_to_stderr=False,
            )
        finally:
            unregister_agent("recording_agent")

        self.assertIn("recording_agent", report["results"])
        self.assertEqual(captured["n_arms"], 5)
        self.assertEqual(captured["alpha"], 3.5)
        self.assertEqual(captured["seed"], derive_component_seed(0, "agent"))

    def test_shared_runtime_passes_component_seed_and_preserves_explicit_override(self):
        captured = []

        class SeedRecordingAgent:
            def __init__(self, n_arms, dim, seed):
                captured.append(seed)

            def select_arm(self, context):
                return 0

            def update(self, context, action, reward):
                return None

        from bandit_docker_eval import register_agent, unregister_agent

        register_agent("seed_recording_agent", SeedRecordingAgent)
        try:
            run_evaluation(
                dataset="synthetic",
                agents=["seed_recording_agent"],
                n_steps=1,
                n_runs=2,
                n_arms=5,
                perspectives=["reward"],
                search_preprocessed=False,
                fallback_data_dir=None,
                log_to_stderr=False,
            )
            run_evaluation(
                dataset="synthetic",
                agents=["seed_recording_agent"],
                agent_params={"seed_recording_agent": {"seed": 37}},
                n_steps=1,
                n_runs=1,
                n_arms=5,
                perspectives=["reward"],
                search_preprocessed=False,
                fallback_data_dir=None,
                log_to_stderr=False,
            )
        finally:
            unregister_agent("seed_recording_agent")

        self.assertEqual(
            captured,
            [derive_component_seed(0, "agent"), derive_component_seed(1, "agent"), 37],
        )

    def test_shared_runtime_reseeds_global_numpy_for_each_evaluation(self):
        histories = []

        class StrictGlobalRandomAgent:
            def __init__(self, n_arms, dim):
                self.actions = []
                histories.append(self.actions)

            def select_arm(self, context):
                action = int(np.random.randint(context.features.shape[0]))
                self.actions.append(action)
                return action

            def update(self, context, action, reward):
                return None

        from bandit_docker_eval import register_agent, unregister_agent

        register_agent("strict_global_random_agent", StrictGlobalRandomAgent)
        try:
            for _ in range(2):
                run_evaluation(
                    dataset="synthetic",
                    agents=["strict_global_random_agent"],
                    n_steps=12,
                    n_runs=1,
                    n_arms=5,
                    perspectives=["reward"],
                    search_preprocessed=False,
                    fallback_data_dir=None,
                    log_to_stderr=False,
                )
        finally:
            unregister_agent("strict_global_random_agent")

        self.assertEqual(histories[0], histories[1])

    def test_shared_runtime_aggregates_optional_agent_diagnostics(self):
        class DiagnosticAgent:
            def __init__(self, n_arms, dim, seed):
                self.seed = seed

            def select_arm(self, context):
                return 0

            def update(self, context, action, reward):
                return None

            def get_diagnostics(self):
                return {
                    "switch_time": 10 + self.seed,
                    "switched": True,
                    "mode": "uniform-prefix",
                    "cluster": {"count": 3 + self.seed},
                }

        from bandit_docker_eval import register_agent, unregister_agent

        register_agent("diagnostic_agent", DiagnosticAgent)
        try:
            report = run_evaluation(
                dataset="synthetic",
                agents=["diagnostic_agent"],
                n_steps=1,
                n_runs=2,
                n_arms=5,
                perspectives=["reward"],
                search_preprocessed=False,
                fallback_data_dir=None,
                log_to_stderr=False,
            )
        finally:
            unregister_agent("diagnostic_agent")

        seed_0 = derive_component_seed(0, "agent")
        seed_1 = derive_component_seed(1, "agent")
        diagnostics = report["results"]["diagnostic_agent"]["agent_diagnostics"]
        self.assertEqual(
            diagnostics["switch_time"]["values"],
            [float(10 + seed_0), float(10 + seed_1)],
        )
        self.assertEqual(diagnostics["switch_time"]["mean"], 10.0 + (seed_0 + seed_1) / 2)
        self.assertEqual(diagnostics["switched"]["mean"], 1.0)
        self.assertEqual(diagnostics["mode"]["value"], "uniform-prefix")
        self.assertEqual(
            diagnostics["cluster"]["count"]["values"],
            [float(3 + seed_0), float(3 + seed_1)],
        )

    def test_real_dataset_metadata_configures_noise_and_cluster_ground_truth(self):
        from bandit_docker_eval import (
            register_dataset,
            unregister_dataset,
        )

        labels = np.array([0, 0, 1], dtype=np.int64)

        def metadata_dataset(**_kwargs):
            return DataBundle(
                user_features=np.array(
                    [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    dtype=float,
                ),
                item_features=np.eye(2, dtype=float),
                interactions=np.empty((0, 3), dtype=float),
                name="metadata_dataset",
                meta={
                    "env_params": {"noise_std": 0.75},
                    "user_cluster_ids": labels,
                },
            )

        captured = {}

        class RecordingRealDataEnv(RealDataEnv):
            def __init__(self, *args, noise_std=0.0, **kwargs):
                captured["noise_std"] = noise_std
                super().__init__(*args, noise_std=noise_std, **kwargs)

        register_dataset("metadata_dataset", metadata_dataset)
        try:
            with patch.dict(
                "bandit_docker_eval.registry.ENVIRONMENT_REGISTRY",
                {"real_data": RecordingRealDataEnv},
            ):
                run_evaluation(
                    dataset="metadata_dataset",
                    agents=["linucb"],
                    n_steps=1,
                    n_runs=1,
                    n_arms=2,
                    perspectives=["reward"],
                    search_preprocessed=False,
                    fallback_data_dir=None,
                    log_to_stderr=False,
                )

            env = RealDataEnv(data=metadata_dataset(), n_arms=2)
            ground_truth = env.get_ground_truth()
        finally:
            unregister_dataset("metadata_dataset")

        self.assertEqual(captured["noise_std"], 0.75)
        np.testing.assert_array_equal(ground_truth["user_cluster_ids"], labels)
        self.assertEqual(ground_truth["user_thetas"].shape, (3, 2))

    def test_real_dataset_without_explicit_noise_std_keeps_zero_noise_default(self):
        # Arrange: a dataset that declares no env_params at all. RealDataEnv's
        # own constructor default (noise_std=0.0) must win here — regression
        # test for a bug where _build_environment's generic metadata-default
        # injection (originally clustering-only, defaulting noise_std=1.0)
        # started applying to real_data too once RealDataEnv began declaring
        # a noise_std parameter, silently adding synthetic reward noise to
        # every real-data run that didn't explicitly configure it.
        from bandit_docker_eval import register_dataset, unregister_dataset

        def bare_dataset(**_kwargs):
            return DataBundle(
                user_features=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float),
                item_features=np.eye(2, dtype=float),
                interactions=np.empty((0, 3), dtype=float),
                name="bare_dataset",
                meta={},
            )

        captured = {}

        class RecordingRealDataEnv(RealDataEnv):
            def __init__(self, *args, noise_std=0.0, **kwargs):
                captured["noise_std"] = noise_std
                super().__init__(*args, noise_std=noise_std, **kwargs)

        register_dataset("bare_dataset", bare_dataset)
        try:
            with patch.dict(
                "bandit_docker_eval.registry.ENVIRONMENT_REGISTRY",
                {"real_data": RecordingRealDataEnv},
            ):
                # Act
                run_evaluation(
                    dataset="bare_dataset",
                    agents=["linucb"],
                    n_steps=1,
                    n_runs=1,
                    n_arms=2,
                    perspectives=["reward"],
                    search_preprocessed=False,
                    fallback_data_dir=None,
                    log_to_stderr=False,
                )
        finally:
            unregister_dataset("bare_dataset")

        # Assert
        self.assertEqual(captured["noise_std"], 0.0)

    def test_partial_failures_are_reflected_in_meta(self):
        success = {
            "raw_metrics": {
                "reward": {"cumulative_reward": 1.0, "avg_reward": 1.0, "per_step_reward": [1.0]},
                "regret": {"cumulative_regret": 0.0, "per_step_regret": [0.0]},
                "time": {"total_seconds": 0.1},
            },
            "perspectives": {"reward": {}, "regret": {}},
        }

        def fake_run_single(agent_name, data, **kwargs):
            if kwargs["seed"] == 1:
                raise RuntimeError("boom")
            return success

        with (
            patch(
                "bandit_docker_eval.runtime.load_benchmark_dataset",
                return_value=object(),
            ),
            patch(
                "bandit_docker_eval.runtime.run_single_evaluation",
                side_effect=fake_run_single,
            ),
        ):
            report = run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                n_steps=1,
                n_runs=2,
                perspectives=["reward", "regret"],
                log_to_stderr=False,
            )

        self.assertEqual(report["meta"]["requested_n_runs"], 2)
        self.assertEqual(report["meta"]["n_runs"], 1)
        self.assertEqual(report["meta"]["completed_runs"]["linucb"], 1)
        self.assertEqual(report["meta"]["failed_runs"]["linucb"], 1)
        self.assertEqual(report["failures"]["linucb"][0]["seed"], 1)

    def test_docker_runner_passes_runtime_args(self):
        with (
            tempfile.TemporaryDirectory() as results_dir,
            tempfile.TemporaryDirectory() as data_dir,
        ):
            expected = {
                "meta": {"dataset": "movielens"},
                "results": {"linucb": {}},
                "rankings": {},
            }

            def fake_run(cmd, capture_output, text, timeout):
                self.assertIn("-e", cmd)
                self.assertIn("PYTHONPATH=/workspace/module_0:/app/python", cmd)
                self.assertIn("--reward-mode", cmd)
                self.assertEqual(cmd[cmd.index("--reward-mode") + 1], "linear")
                self.assertEqual(cmd[cmd.index("--n-users") + 1], "12")
                self.assertEqual(cmd[cmd.index("--n-items") + 1], "34")
                self.assertEqual(cmd[cmd.index("--dim") + 1], "8")
                self.assertEqual(cmd[cmd.index("--seeds") + 1], "37")
                self.assertEqual(cmd[cmd.index("--data-dir") + 1], "/data")
                self.assertIn("--dataset-params-json", cmd)
                self.assertEqual(
                    json.loads(cmd[cmd.index("--dataset-params-json") + 1])["n_clusters"],
                    7,
                )
                self.assertIn("--agent-params-json", cmd)
                self.assertEqual(
                    json.loads(cmd[cmd.index("--agent-params-json") + 1])["linucb"]["alpha"],
                    2.5,
                )
                report_path = Path(results_dir) / "movielens_report.json"
                report_path.write_text(json.dumps(expected), encoding="utf-8")
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            bench = DockerBenchmark(
                datasets=["movielens"],
                agents=["linucb"],
                n_steps=10,
                n_runs=1,
                seeds=[37],
                n_arms=5,
                n_users=12,
                n_items=34,
                dim=8,
                dataset_params={"n_clusters": 7},
                agent_params={"linucb": {"alpha": 2.5}},
                reward_mode="linear",
                data_dir=data_dir,
                module_paths=[data_dir],
                results_dir=results_dir,
                image="bandit-eval:test",
                run_isolation="dataset",
            )

            with patch("bandit_docker_eval.docker_runner.subprocess.run", side_effect=fake_run):
                report = bench._run_dataset("movielens")

        self.assertEqual(report, expected)

    def test_docker_build_targets_runtime_image(self):
        captured = {}

        def fake_run(cmd, check):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=0)

        bench = DockerBenchmark(image="bandit-eval:test")
        with patch("bandit_docker_eval.docker_runner.subprocess.run", side_effect=fake_run):
            bench._build_image()

        self.assertEqual(captured["cmd"][:4], ["docker", "build", "--target", "runtime"])

    def test_docker_build_includes_build_args(self):
        captured = {}

        def fake_run(cmd, check):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=0)

        bench = DockerBenchmark(
            image="bandit-eval:test",
            build_args={"PYTHON_BASE_IMAGE": "mirror.local/python:3.11-slim"},
        )
        with patch("bandit_docker_eval.docker_runner.subprocess.run", side_effect=fake_run):
            bench._build_image()

        self.assertIn("--build-arg", captured["cmd"])
        self.assertIn(
            "PYTHON_BASE_IMAGE=mirror.local/python:3.11-slim",
            captured["cmd"],
        )

    def test_docker_build_accepts_custom_dockerfile(self):
        captured = {}

        def fake_run(cmd, check):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=0)

        bench = DockerBenchmark(
            image="bandit-eval:test",
            dockerfile="docker/Dockerfile.pip",
        )
        with patch("bandit_docker_eval.docker_runner.subprocess.run", side_effect=fake_run):
            bench._build_image()

        dockerfile = captured["cmd"][captured["cmd"].index("-f") + 1]
        dockerfile_path = Path(dockerfile)
        self.assertEqual(dockerfile_path.name, "Dockerfile.pip")
        self.assertEqual(dockerfile_path.parent.name, "docker")

    def test_pip_fallback_dockerfile_uses_target_pythonpath(self):
        dockerfile = Path(__file__).resolve().parents[1] / "docker" / "Dockerfile.pip"
        text = dockerfile.read_text(encoding="utf-8")

        self.assertIn("--target=/install/python", text)
        self.assertIn('PYTHONPATH="/app/python"', text)


if __name__ == "__main__":
    unittest.main()
