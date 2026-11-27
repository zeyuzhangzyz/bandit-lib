import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bandit_docker_eval.cli import _cmd_benchmark
from bandit_docker_eval.contracts.v1_1 import (
    BenchmarkConfig,
    DockerBenchmark,
    run_evaluation,
)


class DockerEvalV11Tests(unittest.TestCase):
    def test_v1_1_defaults_are_versioned(self):
        cfg = BenchmarkConfig()
        self.assertEqual(cfg.name, "benchmark_v1_1")
        self.assertEqual(cfg.docker_image, "bandit-eval:v1.1")
        self.assertEqual(cfg.output_filename, "benchmark_report_v1_1.json")

    def test_v1_1_runner_builds_from_dockerfile_v1_1(self):
        captured = {}

        def fake_run(cmd, check):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=0)

        bench = DockerBenchmark(image="bandit-eval:v1.1-test")
        with patch("bandit_docker_eval.docker_runner.subprocess.run", side_effect=fake_run):
            bench._build_image()

        self.assertEqual(captured["cmd"][:4], ["docker", "build", "--target", "runtime"])
        dockerfile = captured["cmd"][captured["cmd"].index("-f") + 1].replace("\\", "/")
        self.assertIn("docker/Dockerfile.v1.1", dockerfile)

    def test_cli_v1_1_honors_build_flag(self):
        cfg = BenchmarkConfig()
        args = SimpleNamespace(
            config="configs/docker_benchmark_v1_1.yaml",
            group="quick",
            local=False,
            build=True,
            datasets=None,
            agents=None,
            steps=None,
            runs=None,
            n_arms=None,
            dim=None,
            perspectives=None,
            output=None,
            reward_mode="lookup",
            n_users=0,
            n_items=0,
            data_dir=None,
        )

        with (
            patch(
                "bandit_docker_eval.cli.BenchmarkConfig.from_file",
                return_value=cfg,
            ),
            patch(
                "bandit_docker_eval.contracts.v1_1.run_benchmark",
                return_value={"ok": True},
            ) as mock_run,
        ):
            _cmd_benchmark(args, contract="v1.1")

        self.assertTrue(mock_run.called)
        v11_cfg = mock_run.call_args.args[0]
        self.assertTrue(v11_cfg.docker_build)

    def test_v1_1_runtime_reports_contract_and_environment(self):
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=5,
            n_runs=1,
            n_arms=5,
            n_users=10,
            n_items=20,
            dim=4,
            perspectives=["reward", "regret"],
        )

        self.assertEqual(report["meta"]["contract_version"], "docker-eval-v1.1")
        self.assertEqual(report["meta"]["environment_manager"], "uv")
        # numpy version stamp is present (exact value depends on runtime env).
        self.assertIn("numpy_runtime_version", report["meta"])

    def test_v1_1_runtime_rejects_new_task_set_semantics(self):
        with self.assertRaisesRegex(ValueError, "does not define task-set"):
            run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                mode="task_set",
                task_schedule_name="all_tasks",
            )

    def test_v1_1_runtime_rejects_post_contract_environment_extensions(self):
        with self.assertRaisesRegex(ValueError, "extension fields"):
            run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                environment_name="clustering",
            )

    def test_v1_1_runtime_rejects_task_set_timing_extensions_in_step_mode(self):
        with self.assertRaisesRegex(ValueError, "extension fields"):
            run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                decision_barrier="task_set",
            )

    def test_v1_1_runtime_rejects_feedback_policy_extension(self):
        with self.assertRaisesRegex(ValueError, "extension fields"):
            run_evaluation(
                dataset="synthetic",
                agents=["linucb"],
                mode="round",
                participation_name="bernoulli_uniform",
                feedback_policy={"delivery": "periodic"},
            )

    def test_v1_1_local_runner_forwards_round_mode(self):
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=4,
            n_runs=1,
            n_arms=3,
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params={"p": 1.0},
            update_at="round_end",
        )
        report = bench.run_local()

        self.assertEqual(report["meta"]["mode"], "round")
        self.assertEqual(report["meta"]["participation"]["name"], "bernoulli_uniform")
        ds_report = report["per_dataset"]["synthetic"]
        self.assertEqual(ds_report["meta"]["mode"], "round")
        self.assertEqual(ds_report["meta"]["participation"]["update_at"], "round_end")

    def test_v1_1_preserves_legacy_event_level_immediate(self):
        report = run_evaluation(
            dataset="synthetic",
            agents=["linucb"],
            n_steps=2,
            n_runs=1,
            n_arms=3,
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params={"p": 1.0},
            update_at="immediate",
            perspectives=["reward"],
            log_to_stderr=False,
        )
        self.assertIn("linucb", report["results"])


if __name__ == "__main__":
    unittest.main()
