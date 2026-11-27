"""End-to-end tests for the round-mode plumbing.

These tests cover the surface area that didn't exist before:

* ``BenchmarkConfig`` parses ``evaluation.mode`` / ``evaluation.participation``
  / ``evaluation.update_at`` from both the structured and flat YAML forms.
* ``DockerBenchmark.run_local`` forwards round-mode kwargs to
  ``run_evaluation`` and stamps the resulting metadata.
* The host CLI argparse path (``--mode``/``--participation-*``) round-trips
  through ``_config_from_cli_args``.
* ``validate_config`` blocks malformed round-mode configs.
"""

from __future__ import annotations

import argparse
import json
import unittest
from typing import List

from bandit_docker_eval.config import BenchmarkConfig, validate_config
from bandit_docker_eval.docker_runner import DockerBenchmark
from bandit_docker_eval.envs.participation import (
    ParticipationModel,
    register_participation,
    unregister_participation,
)


class _MarkerAgent:
    """Minimal duck-typed agent used to keep the smoke runs fast and deterministic."""

    def __init__(self, n_arms, dim, **_):
        self.n_arms = n_arms
        self.dim = dim

    def select_arm(self, ctx):
        return 0

    def update(self, ctx, action, reward):
        return None


class _CountingParticipation(ParticipationModel):
    """Always returns the first user — used to keep tests deterministic."""

    def __init__(self, n_users, seed=None, **_):
        super().__init__(n_users=n_users, seed=seed)
        self.calls: List[int] = []

    def next_round(self) -> List[int]:
        self._round += 1
        self.calls.append(self._round)
        return [0]


class BenchmarkConfigRoundModeTests(unittest.TestCase):
    def test_structured_form_parses_round_mode(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "n_steps": 10,
                    "n_runs": 1,
                    "n_arms": 5,
                    "mode": "round",
                    "participation": {
                        "name": "bernoulli_uniform",
                        "params": {"p": 0.2},
                    },
                    "update_at": "round_end",
                    "feedback": {
                        "delivery": {"kind": "periodic", "period": 3},
                        "observation": {"kind": "periodic", "period": 2, "budget": 7},
                    },
                },
            }
        )
        self.assertEqual(cfg.mode, "round")
        self.assertEqual(cfg.participation_name, "bernoulli_uniform")
        self.assertEqual(cfg.participation_params, {"p": 0.2})
        self.assertEqual(cfg.update_at, "round_end")
        self.assertEqual(cfg.feedback_policy["delivery"]["period"], 3)
        self.assertEqual(cfg.feedback_policy["observation"]["budget"], 7)

    def test_flat_form_parses_round_mode(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "n_steps": 10,
                    "n_runs": 1,
                    "n_arms": 5,
                    "mode": "round",
                    "participation_name": "bernoulli_uniform",
                    "participation_params": {"p": 0.3},
                    "update_at": "round_end",
                },
            }
        )
        self.assertEqual(cfg.participation_name, "bernoulli_uniform")
        self.assertEqual(cfg.participation_params, {"p": 0.3})
        self.assertEqual(cfg.update_at, "round_end")

    def test_to_dict_round_trips_round_mode(self):
        original = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "n_steps": 10,
                    "n_runs": 1,
                    "n_arms": 4,
                    "mode": "round",
                    "participation": {"name": "bernoulli_uniform", "params": {"p": 0.4}},
                    "update_at": "round_end",
                    "feedback": {
                        "delivery": "round_end",
                        "observation": {"kind": "budgeted", "budget": 4},
                    },
                },
                "participation_modules": ["bandit_docker_eval.envs.participation"],
            }
        )
        round_tripped = BenchmarkConfig.from_dict(original.to_dict())
        self.assertEqual(round_tripped.mode, "round")
        self.assertEqual(round_tripped.participation_name, "bernoulli_uniform")
        self.assertEqual(round_tripped.participation_params, {"p": 0.4})
        self.assertEqual(round_tripped.update_at, "round_end")
        self.assertEqual(round_tripped.feedback_policy, original.feedback_policy)
        self.assertEqual(
            round_tripped.participation_modules,
            ["bandit_docker_eval.envs.participation"],
        )

    def test_module_paths_round_trip(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "module_paths": ["."],
            }
        )
        self.assertEqual(cfg.module_paths, ["."])
        self.assertEqual(BenchmarkConfig.from_dict(cfg.to_dict()).module_paths, ["."])

    def test_default_mode_is_step(self):
        cfg = BenchmarkConfig.from_dict({"datasets": ["synthetic"], "agents": ["linucb"]})
        self.assertEqual(cfg.mode, "step")
        self.assertEqual(cfg.arrival_name, "uniform")
        # to_dict should not leak round-mode fields when the user didn't ask for them.
        self.assertNotIn("participation", cfg.to_dict()["eval"])

    def test_step_arrival_config_parses(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "mode": "step",
                    "arrival": {
                        "name": "probability",
                        "params": {"probabilities": [0.7, 0.2, 0.1]},
                    },
                },
                "arrival_modules": ["my_pkg.arrivals"],
            }
        )
        self.assertEqual(cfg.arrival_name, "probability")
        self.assertEqual(cfg.arrival_params, {"probabilities": [0.7, 0.2, 0.1]})
        self.assertEqual(cfg.arrival_modules, ["my_pkg.arrivals"])

    def test_validate_config_flags_missing_participation_name(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {"n_steps": 5, "n_runs": 1, "mode": "round"},
            }
        )
        results = validate_config(cfg, smoke_test=False)
        names = {r.name: r for r in results}
        self.assertIn("participation", names)
        self.assertFalse(names["participation"].passed)

    def test_validate_config_flags_unknown_participation(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "n_steps": 5,
                    "n_runs": 1,
                    "mode": "round",
                    "participation": {"name": "no_such_arrival_model"},
                },
            }
        )
        results = validate_config(cfg, smoke_test=False)
        names = {r.name: r for r in results}
        self.assertIn("participation:no_such_arrival_model", names)
        self.assertFalse(names["participation:no_such_arrival_model"].passed)

    def test_validate_config_flags_invalid_feedback_policy(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {
                    "mode": "round",
                    "participation": {"name": "bernoulli_uniform", "params": {"p": 1.0}},
                    "feedback": {"delivery": {"kind": "periodic", "period": 0}},
                },
            }
        )
        checks = {result.name: result for result in validate_config(cfg, smoke_test=False)}
        self.assertFalse(checks["feedback_policy"].passed)

    def test_feedback_policy_is_rejected_outside_round_mode(self):
        cfg = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "eval": {"mode": "step", "feedback": {"delivery": "immediate"}},
            }
        )
        checks = [
            result
            for result in validate_config(cfg, smoke_test=False)
            if result.name == "feedback_policy"
        ]
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0].passed)


class DockerBenchmarkRunLocalRoundModeTests(unittest.TestCase):
    def test_run_local_round_mode_synthetic(self):
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=10,
            n_runs=1,
            n_arms=5,
            perspectives=["reward", "regret"],
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params={"p": 0.4},
            update_at="round_end",
            feedback_policy={
                "delivery": {"kind": "periodic", "period": 2},
                "observation": "all",
            },
        )
        report = bench.run_local()
        self.assertEqual(report["meta"]["mode"], "round")
        part = report["meta"]["participation"]
        self.assertEqual(part["name"], "bernoulli_uniform")
        self.assertEqual(part["update_at"], "round_end")
        self.assertEqual(report["meta"]["feedback"]["delivery"]["kind"], "periodic")

        per_dataset = report["per_dataset"]["synthetic"]
        self.assertEqual(per_dataset["meta"]["mode"], "round")
        self.assertIn("linucb", per_dataset["results"])

    def test_run_local_step_mode_unaffected(self):
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=10,
            n_runs=1,
            n_arms=5,
            perspectives=["reward"],
        )
        report = bench.run_local()
        self.assertEqual(report["meta"]["mode"], "step")
        self.assertEqual(report["meta"]["arrival"]["name"], "uniform")
        self.assertNotIn("participation", report["meta"])

    def test_run_local_step_mode_probability_arrival(self):
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=10,
            n_runs=1,
            n_arms=5,
            n_users=3,
            perspectives=["reward"],
            arrival_name="probability",
            arrival_params={"probabilities": [0.8, 0.1, 0.1]},
        )
        report = bench.run_local()
        self.assertEqual(report["meta"]["mode"], "step")
        self.assertEqual(report["meta"]["arrival"]["name"], "probability")
        self.assertEqual(
            report["per_dataset"]["synthetic"]["meta"]["arrival"]["params"],
            {"probabilities": [0.8, 0.1, 0.1]},
        )


class DockerBenchmarkSubprocessCommandTests(unittest.TestCase):
    def test_round_mode_appends_cli_flags(self):
        # We don't actually invoke docker — we monkey-patch _run_dataset's
        # subprocess call to capture the assembled command.
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=5,
            n_runs=1,
            n_arms=3,
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params={"p": 0.2},
            update_at="round_end",
            feedback_policy={"delivery": {"kind": "periodic", "period": 2}},
            participation_modules=["my_pkg.arrivals"],
        )

        captured = {}

        def fake_run(cmd, *args, **kwargs):
            captured["cmd"] = list(cmd)
            return argparse.Namespace(returncode=1, stdout="", stderr="")

        import subprocess

        original = subprocess.run
        subprocess.run = fake_run  # type: ignore[assignment]
        try:
            bench._run_dataset("synthetic")
        finally:
            subprocess.run = original

        cmd = captured["cmd"]
        self.assertIn("--mode", cmd)
        self.assertEqual(cmd[cmd.index("--mode") + 1], "round")
        self.assertIn("--participation-name", cmd)
        self.assertEqual(
            cmd[cmd.index("--participation-name") + 1], "bernoulli_uniform"
        )
        self.assertIn("--participation-params-json", cmd)
        self.assertIn("--update-at", cmd)
        self.assertEqual(cmd[cmd.index("--update-at") + 1], "round_end")
        self.assertIn("--feedback-json", cmd)
        self.assertEqual(
            json.loads(cmd[cmd.index("--feedback-json") + 1])["delivery"]["period"],
            2,
        )
        self.assertIn("--participation-module", cmd)
        self.assertIn("-v", cmd)
        self.assertTrue(any("/workspace/module_0" in str(part) for part in cmd))
        self.assertIn("-e", cmd)
        self.assertTrue(any(str(part).startswith("PYTHONPATH=") for part in cmd))

    def test_step_arrival_appends_cli_flags(self):
        bench = DockerBenchmark(
            datasets=["synthetic"],
            agents=["linucb"],
            n_steps=5,
            n_runs=1,
            n_arms=3,
            arrival_name="zipf",
            arrival_params={"s": 1.4},
            arrival_modules=["my_pkg.arrivals"],
        )

        captured = {}

        def fake_run(cmd, *args, **kwargs):
            captured["cmd"] = list(cmd)
            return argparse.Namespace(returncode=1, stdout="", stderr="")

        import subprocess

        original = subprocess.run
        subprocess.run = fake_run  # type: ignore[assignment]
        try:
            bench._run_dataset("synthetic")
        finally:
            subprocess.run = original

        cmd = captured["cmd"]
        self.assertIn("--arrival-name", cmd)
        self.assertEqual(cmd[cmd.index("--arrival-name") + 1], "zipf")
        self.assertIn("--arrival-params-json", cmd)
        self.assertIn("--arrival-module", cmd)


class CliArgparseRoundTripTests(unittest.TestCase):
    """Smoke-test the host CLI's argument plumbing for round mode."""

    def _make_args(self, **overrides):
        ns = argparse.Namespace(
            config=None,
            group=None,
            datasets=["synthetic"],
            agents=["linucb"],
            steps=10,
            runs=1,
            n_arms=5,
            n_users=0,
            n_items=0,
            dim=0,
            perspectives=["reward"],
            data_dir=None,
            output="results",
            local=True,
            build=False,
            reward_mode="lookup",
            mode=None,
            participation_name=None,
            participation_params_json=None,
            update_at=None,
            feedback_json=None,
            participation_module=None,
            agent_module=None,
            arrival_name=None,
            arrival_params_json=None,
            arrival_module=None,
            module_path=None,
        )
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    def test_cli_round_mode_kwargs_flow_into_config(self):
        from bandit_docker_eval.cli import _config_from_cli_args

        args = self._make_args(
            mode="round",
            participation_name="bernoulli_uniform",
            participation_params_json='{"p":0.25}',
            update_at="round_end",
            feedback_json=(
                '{"delivery":{"kind":"periodic","period":2},'
                '"observation":"all"}'
            ),
            participation_module=["my_pkg.arrivals"],
            agent_module=["my_pkg.agents"],
            arrival_name="zipf",
            arrival_params_json='{"s":1.5}',
            arrival_module=["my_pkg.step_arrivals"],
            module_path=["."],
        )
        cfg = _config_from_cli_args(args)
        self.assertEqual(cfg.mode, "round")
        self.assertEqual(cfg.participation_name, "bernoulli_uniform")
        self.assertEqual(cfg.participation_params, {"p": 0.25})
        self.assertEqual(cfg.update_at, "round_end")
        self.assertEqual(cfg.feedback_policy["delivery"]["period"], 2)
        self.assertEqual(cfg.participation_modules, ["my_pkg.arrivals"])
        self.assertEqual(cfg.agent_modules, ["my_pkg.agents"])
        self.assertEqual(cfg.arrival_name, "zipf")
        self.assertEqual(cfg.arrival_params, {"s": 1.5})
        self.assertEqual(cfg.arrival_modules, ["my_pkg.step_arrivals"])
        self.assertEqual(cfg.module_paths, ["."])


class CustomParticipationRegistrationTests(unittest.TestCase):
    def test_custom_participation_runs_through_run_local(self):
        register_participation("_test_first_user_only", _CountingParticipation)
        try:
            bench = DockerBenchmark(
                datasets=["synthetic"],
                agents=["linucb"],
                n_steps=4,
                n_runs=1,
                n_arms=3,
                perspectives=["reward"],
                mode="round",
                participation_name="_test_first_user_only",
                participation_params={},
                update_at="round_end",
            )
            report = bench.run_local()
            ds_report = report["per_dataset"]["synthetic"]
            self.assertEqual(ds_report["meta"]["mode"], "round")
            self.assertEqual(
                ds_report["meta"]["participation"]["name"], "_test_first_user_only"
            )
        finally:
            unregister_participation("_test_first_user_only")


if __name__ == "__main__":
    unittest.main()
