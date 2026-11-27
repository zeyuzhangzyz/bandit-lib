import unittest

import numpy as np

from bandit_docker_eval import (
    ArmContext,
    BenchmarkConfig,
    ObservationBatch,
    StepResult,
    register_agent,
    register_environment,
    run_evaluation,
    unregister_agent,
    unregister_environment,
)
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.runtime import _build_environment, run_single_evaluation


class _OpaqueEnvironment:
    n_arms = 2
    dim = 1
    task_ids = ("alpha", "beta")

    def reset(self):
        return None

    def get_ground_truth(self):
        return {"user_cluster_ids": np.array([0, 1])}

    def prepare_task_set(self, task_set):
        return ObservationBatch(
            task_set=task_set,
            contexts=tuple(
                ArmContext(features=np.array([[0.0], [1.0]]), task_id=task_id)
                for task_id in task_set.task_ids
            ),
            token=self,
        )

    def resolve_task_set(self, batch, actions):
        if batch.token is not self:
            raise ValueError("foreign batch")
        return tuple(
            StepResult(reward=float(action), opt_reward=1.0, opt_action=1) for action in actions
        )


class _TaskAwareAgent:
    last_n_tasks = None
    lifecycle = []

    def __init__(self, n_arms, dim, n_tasks):
        type(self).last_n_tasks = n_tasks

    def select_arm(self, context):
        return 1

    def update(self, context, action, reward):
        return None

    def reset(self):
        type(self).lifecycle.append("reset")

    def set_ground_truth(self, labels):
        type(self).lifecycle.append("ground_truth")


class _ProblemSpecEnvironment(_OpaqueEnvironment):
    task_ids = None
    problem_spec = {"task_ids": ("alpha", "beta")}


class _DeclaredDefaultsEnvironment:
    def __init__(
        self,
        n_arms,
        dim,
        n_users,
        total_arms,
        noise_std,
        marker="default",
        seed=None,
    ):
        self.n_arms = n_arms
        self.dim = dim
        self.n_users = n_users
        self.total_arms = total_arms
        self.noise_std = noise_std
        self.marker = marker
        self.seed = seed

    def reset(self):
        return None


class TaskSetRuntimeTests(unittest.TestCase):
    def tearDown(self):
        unregister_agent("_task_aware")
        unregister_environment("_opaque")
        unregister_environment("_problem_spec")
        unregister_environment("_declared_defaults")

    def test_config_round_trip(self):
        config = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "evaluation": {
                    "n_steps": 3,
                    "mode": "task_set",
                    "interaction": {
                        "n_rounds": 7,
                        "schedule": {
                            "name": "scripted",
                            "seed": 19,
                            "params": {"task_sets": [[0, 1], [2], []]},
                        },
                        "decision_barrier": "task_set",
                        "feedback_release": "task_set_end",
                        "feedback": {
                            "delivery": {"kind": "periodic", "period": 2},
                            "observation": "all",
                        },
                        "require_native_batch": True,
                    },
                    "environment": {"name": "clustering", "params": {}},
                },
                "task_schedule_modules": ["pkg.schedules"],
                "environment_modules": ["pkg.environments"],
            }
        )

        restored = BenchmarkConfig.from_dict(config.to_dict())
        self.assertEqual(restored.mode, "task_set")
        self.assertEqual(restored.task_schedule_name, "scripted")
        self.assertEqual(restored.task_schedule_seed, 19)
        self.assertEqual(restored.task_set_n_rounds, 7)
        self.assertEqual(restored.task_schedule_params["task_sets"], [[0, 1], [2], []])
        self.assertTrue(restored.require_native_batch)
        self.assertEqual(restored.feedback_policy["delivery"]["period"], 2)
        self.assertEqual(restored.environment_name, "clustering")
        self.assertEqual(restored.task_schedule_modules, ["pkg.schedules"])
        self.assertEqual(restored.environment_modules, ["pkg.environments"])
        self.assertNotIn("schedule", config.to_dict()["eval"])
        self.assertEqual(config.to_dict()["eval"]["interaction"]["schedule"]["name"], "scripted")

    def test_minimal_interaction_defaults_to_task_set_and_sequential(self):
        config = BenchmarkConfig.from_dict(
            {
                "datasets": ["synthetic"],
                "agents": ["linucb"],
                "evaluation": {"interaction": {}},
            }
        )
        self.assertEqual(config.mode, "task_set")
        self.assertEqual(config.task_schedule_name, "sequential")

    def test_registered_environment_and_opaque_tasks_run_end_to_end(self):
        register_environment("_opaque", _OpaqueEnvironment)
        register_agent("_task_aware", _TaskAwareAgent)
        _TaskAwareAgent.last_n_tasks = None
        _TaskAwareAgent.lifecycle = []

        report = run_evaluation(
            dataset="synthetic",
            agents=["_task_aware"],
            n_steps=2,
            n_runs=1,
            n_arms=2,
            perspectives=["reward", "regret"],
            mode="task_set",
            task_schedule_name="all_tasks",
            task_schedule_seed=23,
            task_set_n_rounds=3,
            decision_barrier="task_set",
            feedback_release="task_set_end",
            feedback_policy={"delivery": {"kind": "periodic", "period": 2}},
            require_native_batch=True,
            environment_name="_opaque",
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )

        self.assertEqual(_TaskAwareAgent.last_n_tasks, 2)
        self.assertIn("_task_aware", report["results"])
        meta = report["results"]["_task_aware"]["task_set_meta"]
        self.assertEqual(meta["total_interactions"]["mean"], 6.0)
        self.assertEqual(report["meta"]["task_schedule"]["name"], "all_tasks")
        self.assertEqual(report["meta"]["task_schedule"]["seed"], 23)
        self.assertEqual(report["meta"]["task_schedule"]["n_rounds"], 3)
        self.assertEqual(
            report["meta"]["task_schedule"]["feedback"]["delivery"]["kind"],
            "periodic",
        )
        self.assertEqual(report["meta"]["environment"]["name"], "_opaque")
        self.assertEqual(_TaskAwareAgent.lifecycle, ["reset", "ground_truth"])

    def test_problem_spec_task_catalog_is_discovered(self):
        register_environment("_problem_spec", _ProblemSpecEnvironment)
        register_agent("_task_aware", _TaskAwareAgent)
        report = run_evaluation(
            dataset="synthetic",
            agents=["_task_aware"],
            n_steps=2,
            n_runs=1,
            n_arms=2,
            perspectives=["reward"],
            mode="task_set",
            environment_name="_problem_spec",
            search_preprocessed=False,
            fallback_data_dir=None,
            log_to_stderr=False,
        )
        self.assertEqual(
            report["results"]["_task_aware"]["task_set_meta"]["total_interactions"]["mean"],
            2.0,
        )

    def test_schedule_params_cannot_replace_environment_catalog(self):
        register_environment("_opaque", _OpaqueEnvironment)
        register_agent("_task_aware", _TaskAwareAgent)
        data = DataBundle(
            user_features=np.ones((2, 1)),
            item_features=np.ones((2, 1)),
            interactions=np.empty((0, 3)),
            name="tiny",
        )
        with self.assertRaisesRegex(ValueError, "must not override framework fields"):
            run_single_evaluation(
                "_task_aware",
                data,
                n_arms=2,
                n_steps=1,
                seed=0,
                perspectives=["reward"],
                mode="task_set",
                task_schedule_name="all_tasks",
                task_schedule_params={"task_ids": ["wrong"]},
                environment_name="_opaque",
            )

    def test_partial_synthetic_environment_override_keeps_dataset_defaults(self):
        data = DataBundle(
            user_features=np.ones((4, 2)),
            item_features=np.ones((7, 2)),
            interactions=np.empty((0, 3)),
            name="synthetic",
            meta={"n_clusters": 2, "env_params": {"n_clusters": 2, "total_arms": 7}},
        )
        env = _build_environment(
            data=data,
            n_arms=2,
            feat_dim=2,
            reward_mode="linear",
            arrival_name="uniform",
            arrival_params={},
            seed=0,
            environment_name="clustering",
            environment_params={"noise_std": 0.2},
        )
        self.assertEqual(env.n_clusters, 2)

    def test_registered_environment_receives_only_declared_metadata_defaults(self):
        register_environment("_declared_defaults", _DeclaredDefaultsEnvironment)
        data = DataBundle(
            user_features=np.ones((4, 2)),
            item_features=np.ones((7, 2)),
            interactions=np.empty((0, 3)),
            name="synthetic",
            meta={
                "n_clusters": 2,
                "env_params": {
                    "total_arms": 7,
                    "noise_std": 0.4,
                    "marker": "from-data",
                    "undeclared": "must-not-leak",
                },
            },
        )
        env = _build_environment(
            data=data,
            n_arms=3,
            feat_dim=2,
            reward_mode="linear",
            arrival_name="uniform",
            arrival_params={},
            seed=13,
            environment_name="_declared_defaults",
            environment_params={"noise_std": 0.25},
        )
        self.assertEqual(env.total_arms, 7)
        self.assertEqual(env.noise_std, 0.25)
        self.assertEqual(env.marker, "from-data")
        self.assertEqual(env.n_users, 4)
        self.assertEqual(env.seed, 13)


if __name__ == "__main__":
    unittest.main()
