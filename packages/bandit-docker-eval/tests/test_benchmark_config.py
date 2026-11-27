import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bandit_docker_eval.cli import _cmd_benchmark, _config_from_cli_args, run_benchmark
from bandit_docker_eval.config import (
    BenchmarkConfig,
    CheckResult,
    validate_config,
)


class BenchmarkConfigTests(unittest.TestCase):
    def test_from_dict_supports_grouped_rich_config(self):
        raw = {
            "evaluation": {
                "n_steps": 5000,
                "n_runs": 5,
                "n_arms": 25,
                "timeout": 90,
                "omp_num_threads": 1,
            },
            "datasets": {
                "synthetic": {
                    "params": {"n_users": 30, "n_items": 80, "dim": 12, "n_clusters": 4}
                },
                "movielens": {"data_dir": "/data/ml", "n_users": 200},
            },
            "agents": {
                "linucb": {"category": "classical", "params": {"alpha": 1.25}},
                "club": {"category": "clustering", "params": {"alpha": 0.75}},
            },
            "perspectives": {
                "reward": {},
                "regret": {},
                "ranking": {},
            },
            "benchmark_groups": {
                "quick": {
                    "datasets": ["synthetic"],
                    "agents": ["linucb"],
                    "n_steps": 100,
                    "n_runs": 2,
                    "perspectives": ["reward", "regret"],
                }
            },
            "docker": {
                "cpus": 1.5,
                "memory": "3g",
                "build_args": {"PYTHON_BASE_IMAGE": "mirror/python:3.11-slim"},
                "dockerfile": "docker/Dockerfile.pip",
            },
        }

        cfg = BenchmarkConfig.from_dict(raw, group="quick")

        self.assertEqual(cfg.name, "quick")
        self.assertEqual([d.name for d in cfg.datasets], ["synthetic"])
        self.assertEqual(cfg.datasets[0].params["n_clusters"], 4)
        self.assertEqual([a.name for a in cfg.agents], ["linucb"])
        self.assertEqual(cfg.agents[0].params, {"alpha": 1.25})
        self.assertEqual(cfg.n_steps, 100)
        self.assertEqual(cfg.n_runs, 2)
        self.assertEqual(cfg.perspectives, ["reward", "regret"])
        self.assertEqual(cfg.docker_timeout, 90)
        self.assertEqual(cfg.omp_num_threads, 1)
        self.assertEqual(cfg.docker_cpus, 1.5)
        self.assertEqual(cfg.docker_memory, "3g")
        self.assertEqual(
            cfg.docker_build_args,
            {"PYTHON_BASE_IMAGE": "mirror/python:3.11-slim"},
        )
        self.assertEqual(
            cfg.to_dict()["docker"]["build_args"],
            {"PYTHON_BASE_IMAGE": "mirror/python:3.11-slim"},
        )
        self.assertEqual(cfg.dockerfile, "docker/Dockerfile.pip")
        self.assertEqual(cfg.to_dict()["docker"]["dockerfile"], "docker/Dockerfile.pip")

    def test_from_dict_plumbs_explicit_seed_list(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "evaluation": {
                    "n_steps": 10,
                    "n_runs": 99,
                    "seeds": [2756048, 675510, 807110],
                },
            }
        )

        self.assertEqual(cfg.seeds, [2756048, 675510, 807110])
        self.assertEqual(cfg.n_runs, 3)
        self.assertEqual(cfg.to_dict()["eval"]["seeds"], cfg.seeds)
        self.assertIn("seeds=2756048,675510,807110", cfg.summary())

    def test_validate_config_uses_runtime_auto_discovery(self):
        cfg = BenchmarkConfig.from_dict({"datasets": ["movielens"], "agents": ["linucb"]})

        with patch(
            "bandit_docker_eval.runtime._default_preprocessed_bases",
            return_value=[],
        ), patch(
            "bandit_docker_eval.runtime._find_preprocessed",
            return_value="data/processed/movielens_5000x5000",
        ):
            results = validate_config(cfg, smoke_test=False)

        data_checks = [r for r in results if r.name == "data:movielens"]
        self.assertEqual(len(data_checks), 1)
        self.assertTrue(data_checks[0].passed)
        self.assertIn("auto-discovered", data_checks[0].detail)

    def test_run_benchmark_passes_agent_and_dataset_params(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": {"synthetic": {"params": {"n_clusters": 3}}},
                "agents": {"linucb": {"alpha": 2.0}},
                "eval": {"n_steps": 10, "seeds": [37], "n_arms": 5},
                "docker": {
                    "enabled": False,
                    "build": True,
                    "build_args": {"PYTHON_BASE_IMAGE": "local/python:3.11-slim"},
                    "dockerfile": "docker/Dockerfile.pip",
                },
            }
        )

        captured = {}

        class FakeBenchmark:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def run(self):
                raise AssertionError("docker path should not be used in this test")

            def run_local(self):
                return {
                    "meta": {"datasets": ["synthetic"], "agents": ["linucb"], "n_steps": 10, "n_runs": 1, "n_arms": 5, "perspectives": cfg.perspectives},
                    "per_dataset": {"synthetic": {"results": {"linucb": {}}, "rankings": {}}},
                    "cross_dataset_rankings": {},
                }

            def print_summary(self, report):
                return None

        with tempfile.TemporaryDirectory() as out_dir:
            cfg.output_dir = out_dir
            with patch(
                "bandit_docker_eval.cli.validate_config",
                return_value=[CheckResult("ok", True)],
            ), patch(
                "bandit_docker_eval.cli.print_preflight",
                return_value=True,
            ), patch(
                "bandit_docker_eval.cli.DockerBenchmark",
                FakeBenchmark,
            ):
                run_benchmark(cfg)

        self.assertEqual(captured["agent_params"]["linucb"]["alpha"], 2.0)
        self.assertEqual(captured["dataset_params"]["n_clusters"], 3)
        self.assertEqual(captured["seeds"], [37])
        self.assertTrue(captured["build"])
        self.assertEqual(
            captured["build_args"],
            {"PYTHON_BASE_IMAGE": "local/python:3.11-slim"},
        )
        self.assertEqual(captured["dockerfile"], "docker/Dockerfile.pip")


class BenchmarkCliTests(unittest.TestCase):
    def _args(self, **overrides):
        values = dict(
            config=None,
            group=None,
            local=False,
            build=False,
            datasets=None,
            agents=None,
            steps=None,
            runs=None,
            n_arms=None,
            dim=None,
            perspectives=None,
            output=None,
            reward_mode=None,
            n_users=None,
            n_items=None,
            data_dir=None,
            mode=None,
            participation_name=None,
            participation_params_json=None,
            update_at=None,
            participation_module=None,
            agent_module=None,
            arrival_module=None,
            dataset_module=None,
            module_path=None,
            arrival_name=None,
            arrival_params_json=None,
            docker_build_arg=None,
            dockerfile=None,
            default_output="results",
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_config_mode_preserves_yaml_output_without_cli_override(self):
        cfg = BenchmarkConfig(datasets=[], agents=[])
        cfg.output_dir = "yaml-results"
        args = SimpleNamespace(
            config="configs/docker_benchmark.yaml",
            group=None,
            local=False,
            build=False,
            output=None,
        )

        with patch(
            "bandit_docker_eval.cli.BenchmarkConfig.from_file",
            return_value=cfg,
        ):
            parsed = _config_from_cli_args(args)

        self.assertEqual(parsed.output_dir, "yaml-results")

    def test_config_mode_respects_explicit_cli_output_override(self):
        cfg = BenchmarkConfig(datasets=[], agents=[])
        cfg.output_dir = "yaml-results"
        args = SimpleNamespace(
            config="configs/docker_benchmark.yaml",
            group=None,
            local=False,
            build=False,
            output="cli-results",
        )

        with patch(
            "bandit_docker_eval.cli.BenchmarkConfig.from_file",
            return_value=cfg,
        ):
            parsed = _config_from_cli_args(args)

        self.assertEqual(parsed.output_dir, "cli-results")

    def test_config_mode_respects_cli_docker_build_args_override(self):
        raw = {
            "datasets": ["synthetic"],
            "agents": ["linucb"],
            "docker": {
                "build_args": {"PYTHON_BASE_IMAGE": "old/python:3.11-slim"}
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/benchmark.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            parsed = _config_from_cli_args(
                self._args(
                    config=path,
                    docker_build_arg=[
                        "PYTHON_BASE_IMAGE=mirror/python:3.11-slim",
                        "EXTRA_FLAG=1",
                    ],
                )
            )

        self.assertEqual(
            parsed.docker_build_args,
            {
                "PYTHON_BASE_IMAGE": "mirror/python:3.11-slim",
                "EXTRA_FLAG": "1",
            },
        )

    def test_config_mode_respects_cli_dockerfile_override(self):
        raw = {
            "datasets": ["synthetic"],
            "agents": ["linucb"],
            "docker": {"dockerfile": "docker/Dockerfile"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/benchmark.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            parsed = _config_from_cli_args(
                self._args(config=path, dockerfile="docker/Dockerfile.pip")
            )

        self.assertEqual(parsed.dockerfile, "docker/Dockerfile.pip")

    def test_config_mode_does_not_apply_implicit_cli_defaults(self):
        raw = {
            "datasets": {
                "cluster": {"params": {"n_users": 8}},
                "gmm": {"params": {"cluster_std": 0.2}},
            },
            "agents": {"linucb": {}, "club": {}},
            "benchmark_groups": {
                "quick": {
                    "datasets": ["gmm"],
                    "agents": ["club"],
                    "n_steps": 123,
                    "n_runs": 2,
                    "n_arms": 7,
                    "perspectives": ["regret"],
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/benchmark.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            parsed = _config_from_cli_args(self._args(config=path, group="quick"))

        self.assertEqual([d.name for d in parsed.datasets], ["gmm"])
        self.assertEqual(parsed.datasets[0].params, {"cluster_std": 0.2})
        self.assertEqual([a.name for a in parsed.agents], ["club"])
        self.assertEqual(parsed.n_steps, 123)
        self.assertEqual(parsed.n_runs, 2)
        self.assertEqual(parsed.n_arms, 7)
        self.assertEqual(parsed.perspectives, ["regret"])

    def test_config_mode_respects_explicit_cli_core_overrides(self):
        raw = {
            "datasets": {
                "cluster": {"params": {"n_users": 8}},
                "gmm": {"reward_mode": "linear", "params": {"cluster_std": 0.2}},
            },
            "agents": {
                "linucb": {"params": {"alpha": 1.0}},
                "club": {"params": {"alpha": 0.1}},
            },
            "benchmark_groups": {
                "quick": {
                    "datasets": ["cluster"],
                    "agents": ["linucb"],
                    "n_steps": 5000,
                    "seeds": [11, 13, 17, 19, 23],
                    "n_arms": 25,
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/benchmark.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            parsed = _config_from_cli_args(
                self._args(
                    config=path,
                    group="quick",
                    datasets=["gmm"],
                    agents=["club"],
                    steps=50,
                    runs=3,
                    n_arms=11,
                    dim=4,
                    perspectives=["regret", "efficiency"],
                )
            )

        self.assertEqual([d.name for d in parsed.datasets], ["gmm"])
        self.assertEqual(parsed.datasets[0].reward_mode, "linear")
        self.assertEqual(parsed.datasets[0].params, {"cluster_std": 0.2})
        self.assertEqual([a.name for a in parsed.agents], ["club"])
        self.assertEqual(parsed.agents[0].params, {"alpha": 0.1})
        self.assertEqual(parsed.n_steps, 50)
        self.assertEqual(parsed.n_runs, 3)
        self.assertEqual(parsed.seeds, [])
        self.assertEqual(parsed.n_arms, 11)
        self.assertEqual(parsed.dim, 4)
        self.assertEqual(parsed.perspectives, ["regret", "efficiency"])

    def test_docker_eval_config_mode_respects_group_and_build(self):
        cfg = BenchmarkConfig(datasets=[], agents=[])
        args = SimpleNamespace(
            config="configs/docker_benchmark.yaml",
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

        with patch(
            "bandit_docker_eval.cli.BenchmarkConfig.from_file",
            return_value=cfg,
        ) as mock_from_file, patch(
            "bandit_docker_eval.cli.run_benchmark",
            return_value={"ok": True},
        ) as mock_run:
            _cmd_benchmark(args, contract=None)

        self.assertEqual(mock_from_file.call_args.kwargs["group"], "quick")
        self.assertTrue(cfg.docker_build)
        self.assertTrue(mock_run.called)


if __name__ == "__main__":
    unittest.main()
