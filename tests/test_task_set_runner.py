import unittest

import numpy as np

from bandit_lib import (
    AgentSpec,
    ArmContext,
    EnvSpec,
    ExperimentConfig,
    InteractionSpec,
    ObservationBatch,
    ScheduleSpec,
    StepResult,
    register_agent,
    register_environment,
    run_experiment,
    unregister_agent,
    unregister_environment,
)


class _OpaqueTaskEnvironment:
    n_arms = 2
    dim = 1
    task_ids = ("north", "south")

    def __init__(self):
        self.reset_calls = 0
        type(self).last_instance = self

    def reset(self):
        self.reset_calls += 1

    def get_ground_truth(self):
        return {"user_cluster_ids": np.array([0, 1])}

    def get_context(self):  # pragma: no cover - task-set path must not call it
        raise AssertionError("legacy context path used")

    def step(self, action):  # pragma: no cover - task-set path must not call it
        raise AssertionError("legacy step path used")

    def prepare_task_set(self, task_set):
        contexts = tuple(
            ArmContext(
                features=np.array([[1.0], [2.0]]),
                task_id=task_id,
            )
            for task_id in task_set.task_ids
        )
        return ObservationBatch(task_set, contexts, token=self)

    def resolve_task_set(self, batch, actions):
        if batch.token is not self:
            raise ValueError("foreign batch")
        return tuple(
            StepResult(reward=float(action), opt_reward=1.0, opt_action=1) for action in actions
        )


class _TaskCountingAgent:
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


class _UserCountingAgent:
    last_n_users = None

    def __init__(self, n_arms, dim, n_users):
        type(self).last_n_users = n_users

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        return None

    def reset(self):
        return None


class TaskSetRunnerTests(unittest.TestCase):
    def tearDown(self):
        unregister_agent("_task_counting")
        unregister_agent("_user_counting")
        unregister_environment("_opaque_tasks")

    def test_config_round_trip_preserves_general_interaction(self):
        config = ExperimentConfig(
            agents=[AgentSpec("linucb")],
            env=EnvSpec("clustering", {"n_users": 3}),
            n_steps=7,
            n_runs=1,
            interaction=InteractionSpec(
                schedule=ScheduleSpec("scripted", {"task_sets": [[0, 1], [2], []]}),
                n_rounds=3,
                decision_barrier="task_set",
                feedback_release="task_set_end",
                feedback_policy={
                    "delivery": {"kind": "periodic", "period": 2},
                    "observation": "all",
                },
                require_native_batch=True,
            ),
        )

        restored = ExperimentConfig.from_dict(config.to_dict())
        self.assertEqual(restored.interaction.schedule.name, "scripted")
        self.assertEqual(restored.interaction.schedule.params["task_sets"], [[0, 1], [2], []])
        self.assertEqual(restored.interaction.n_rounds, 3)
        self.assertTrue(restored.interaction.require_native_batch)
        self.assertEqual(restored.interaction.feedback_policy["delivery"]["period"], 2)

    def test_empty_interaction_mapping_defaults_to_sequential_task_sets(self):
        config = ExperimentConfig.from_dict(
            {
                "agents": [{"name": "linucb"}],
                "env": {"name": "clustering", "params": {"n_users": 2}},
                "interaction": {},
            }
        )
        self.assertIsNotNone(config.interaction)
        self.assertEqual(config.interaction.schedule.name, "sequential")

    def test_registered_opaque_task_environment_runs_without_scenario_logic(self):
        register_environment("_opaque_tasks", _OpaqueTaskEnvironment)
        register_agent("_task_counting", _TaskCountingAgent)
        _TaskCountingAgent.last_n_tasks = None
        _TaskCountingAgent.lifecycle = []

        result = run_experiment(
            agents=["_task_counting"],
            env="_opaque_tasks",
            n_steps=2,
            n_runs=1,
            plot=False,
            verbose=False,
            interaction={
                "schedule": {"name": "all_tasks", "params": {}},
                "decision_barrier": "task_set",
                "feedback_release": "task_set_end",
                "require_native_batch": True,
            },
        )

        self.assertTrue(result.runs[0].success, result.runs[0].error)
        self.assertEqual(_TaskCountingAgent.last_n_tasks, 2)
        meta = result.runs[0].metrics["task_set_meta"]
        self.assertEqual(meta["task_set_sizes"], [2, 2])
        self.assertEqual(meta["total_interactions"], 4)
        self.assertEqual(meta["execution_path"], "native_batch")
        self.assertEqual(_OpaqueTaskEnvironment.last_instance.reset_calls, 1)
        self.assertEqual(_TaskCountingAgent.lifecycle, ["reset", "ground_truth"])

    def test_schedule_params_cannot_replace_environment_task_catalog(self):
        register_environment("_opaque_tasks", _OpaqueTaskEnvironment)
        register_agent("_task_counting", _TaskCountingAgent)
        result = run_experiment(
            agents=["_task_counting"],
            env="_opaque_tasks",
            n_steps=1,
            n_runs=1,
            plot=False,
            verbose=False,
            interaction={
                "schedule": {"name": "all_tasks", "params": {"task_ids": ["wrong"]}},
            },
        )
        self.assertFalse(result.runs[0].success)
        self.assertIn("must not override framework fields", result.runs[0].error)

    def test_environment_task_count_reaches_agent_without_name_allow_list(self):
        register_agent("_user_counting", _UserCountingAgent)
        _UserCountingAgent.last_n_users = None

        result = run_experiment(
            agents=["_user_counting"],
            env="clustering",
            env_params={"n_users": 73, "n_clusters": 1, "total_arms": 8},
            n_arms=3,
            dim=2,
            n_steps=1,
            n_runs=1,
            plot=False,
            verbose=False,
        )

        self.assertTrue(result.runs[0].success, result.runs[0].error)
        self.assertEqual(_UserCountingAgent.last_n_users, 73)


if __name__ == "__main__":
    unittest.main()
