"""Repeated-arrival event batches, feedback clocks, and pending planning."""

from __future__ import annotations

import unittest
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np

from bandit_lib import (
    AgentSpec,
    ArmContext,
    EnvSpec,
    EventBatch,
    EventBatchEvaluator,
    EventInteractionSpec,
    EventObservationBatch,
    ExperimentConfig,
    FeedbackTrigger,
    IIDEventSchedule,
    ObservationBatch,
    ScheduleSpec,
    ScriptedEventBatches,
    StepResult,
    TaskOccurrence,
    TaskSet,
    run_experiment,
)
from bandit_lib.agents.classical import LinUCBIndAgent
from bandit_lib.data.loaders import DataBundle
from bandit_lib.envs.bandit_dataset import BanditDatasetEnv
from bandit_lib.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_lib.envs.mab import StochasticMABEnv
from bandit_lib.envs.real_data import RealDataEnv
from bandit_lib.envs.synthetic import SyntheticLinearEnv


class _AtomicTaskEnv:
    n_arms = 2
    dim = 2
    n_users = 3

    def __init__(self) -> None:
        self.prepared: list[tuple[Any, ...]] = []
        self.actions: list[tuple[int, ...]] = []

    def reset(self) -> None:
        self.prepared.clear()
        self.actions.clear()

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        self.prepared.append(task_set.task_ids)
        contexts = tuple(
            ArmContext(
                features=np.eye(2),
                user_id=int(task_id),
                meta={"prepared_index": len(self.prepared)},
            )
            for task_id in task_set.task_ids
        )
        return ObservationBatch(task_set, contexts, token=object())

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> tuple[StepResult, ...]:
        values = tuple(int(action) for action in actions)
        self.actions.append(values)
        return tuple(
            StepResult(
                reward=float(action),
                opt_reward=1.0,
                opt_action=1,
                info={"task": task_id},
            )
            for task_id, action in zip(batch.task_set.task_ids, values)
        )


class _NativeEventEnv:
    n_arms = 2
    dim = 2
    n_users = 2

    def reset(self) -> None:
        pass

    def prepare_event_batch(self, event_batch: EventBatch) -> EventObservationBatch:
        contexts = tuple(
            ArmContext(np.eye(2), user_id=int(item.task_id))
            for item in event_batch.occurrences
        )
        return EventObservationBatch(event_batch, contexts, token=self)

    def resolve_event_batch(
        self, batch: EventObservationBatch, actions: Sequence[int]
    ) -> tuple[StepResult, ...]:
        if batch.token is not self:
            raise ValueError("foreign batch")
        return tuple(
            StepResult(float(action), 1.0, 1) for action in actions
        )


class _RecordingAgent:
    def __init__(self) -> None:
        self.feedback_count = 0
        self.selection_feedback_counts: list[int] = []
        self.feedback_batches: list[tuple[Any, ...]] = []

    def select_arm(self, context: ArmContext) -> int:
        self.selection_feedback_counts.append(self.feedback_count)
        return 0

    def update_interactions(self, interactions: Sequence[Any]) -> None:
        values = tuple(interactions)
        self.feedback_batches.append(values)
        self.feedback_count += len(values)


class _PendingAwareAgent(_RecordingAgent):
    def __init__(self) -> None:
        super().__init__()
        self._events: dict[Any, Any] = {}
        self._counts: dict[Any, int] = {}
        self.selected_actions: list[int] = []

    def select_arm(self, context: ArmContext) -> int:
        task_id = context.task_id
        action = self._counts.get(task_id, 0) % 2
        self.selected_actions.append(action)
        return action

    def record_pending_decisions(self, decisions: Sequence[Any]) -> None:
        for item in decisions:
            event_id = item.occurrence.event_id
            task_id = item.occurrence.task_id
            self._events[event_id] = task_id
            self._counts[task_id] = self._counts.get(task_id, 0) + 1

    def resolve_pending_decisions(self, event_ids: Sequence[Any]) -> None:
        for event_id in event_ids:
            task_id = self._events.pop(event_id)
            self._counts[task_id] -= 1


class EventTypeAndScheduleTests(unittest.TestCase):
    def test_event_identity_is_distinct_from_repeated_task_identity(self):
        batch = EventBatch(
            1,
            (
                TaskOccurrence("e0", "same-user", 1, 0),
                TaskOccurrence("e1", "same-user", 1, 1),
            ),
        )
        self.assertEqual(batch.task_ids, ("same-user", "same-user"))
        with self.assertRaisesRegex(ValueError, "event ids"):
            EventBatch(
                1,
                (
                    TaskOccurrence("duplicate", 0, 1, 0),
                    TaskOccurrence("duplicate", 1, 1, 1),
                ),
            )

    def test_iid_schedule_samples_with_replacement_and_unique_event_ids(self):
        schedule = IIDEventSchedule(n_tasks=1, arrival_count=3, seed=4)
        first = schedule.next_event_batch()
        second = schedule.next_event_batch()
        self.assertEqual(first.task_ids, (0, 0, 0))
        self.assertEqual(second.task_ids, (0, 0, 0))
        self.assertEqual(
            [item.event_id for item in first.occurrences + second.occurrences],
            list(range(6)),
        )

    def test_arrival_count_models_are_independent_of_feedback(self):
        uniform = IIDEventSchedule(
            n_tasks=2,
            arrival_count={"kind": "uniform", "low": 0, "high": 3},
            seed=2,
        )
        counts = [len(uniform.next_event_batch()) for _ in range(20)]
        self.assertTrue(all(0 <= count <= 3 for count in counts))
        self.assertGreater(len(set(counts)), 1)
        poisson = IIDEventSchedule(
            n_tasks=2,
            arrival_count={"kind": "poisson", "rate": 2.0},
            seed=2,
        )
        self.assertTrue(all(len(poisson.next_event_batch()) >= 0 for _ in range(10)))

    def test_feedback_trigger_has_explicit_clock(self):
        self.assertEqual(
            FeedbackTrigger.from_config({"kind": "every_slots", "period": 3}).to_dict(),
            {"kind": "every_slots", "period": 3},
        )
        self.assertTrue(FeedbackTrigger("event", 2).due_after_event(4))
        self.assertFalse(FeedbackTrigger("event", 2).due_after_slot(4))


class EventBatchEvaluatorTests(unittest.TestCase):
    def test_repeated_tasks_are_chunked_without_fake_task_ids(self):
        env = _AtomicTaskEnv()
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            env,
            agent,
            ScriptedEventBatches(
                n_tasks=3,
                batches=((0, 1, 0, 2, 2),),
            ),
        ).run(1)

        self.assertEqual(env.prepared, [(0, 1), (0, 2), (2,)])
        interactions = agent.feedback_batches[0]
        self.assertEqual([item.task_id for item in interactions], [0, 1, 0, 2, 2])
        self.assertEqual([item.event_id for item in interactions], list(range(5)))
        self.assertEqual(result["event_batch_meta"]["repeated_events"], 2)
        self.assertEqual(result["event_batch_meta"]["execution_path"], "task_set_event_adapter")

    def test_slot_trigger_releases_on_an_empty_slot(self):
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(
                n_tasks=2,
                batches=((0, 0), (), (1,), (0, 1)),
            ),
            feedback_trigger={"kind": "every_slots", "period": 2},
        ).run(4)

        meta = result["event_batch_meta"]
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [2, 3])
        self.assertEqual(meta["arrivals_per_slot"], [2, 0, 1, 2])
        self.assertEqual(meta["feedback_releases_per_slot"], [0, 2, 0, 3])
        self.assertEqual(meta["feedback_pending_per_slot"], [2, 0, 1, 0])
        self.assertEqual(meta["feedback_pending_end"], 0)

    def test_event_trigger_counts_events_across_slot_boundaries(self):
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0,), (0, 0), (0,))),
            decision_barrier="event",
            feedback_trigger={"kind": "every_events", "period": 2},
        ).run(3)

        self.assertEqual(agent.selection_feedback_counts, [0, 0, 2, 2])
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [2, 2])
        self.assertEqual(
            result["event_batch_meta"]["feedback_releases_per_slot"],
            [0, 2, 2],
        )

    def test_event_barrier_can_use_feedback_before_later_arrival(self):
        agent = _RecordingAgent()
        EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
            decision_barrier="event",
            feedback_trigger={"kind": "every_events", "period": 1},
        ).run(1)
        self.assertEqual(agent.selection_feedback_counts, [0, 1])
        self.assertEqual(
            [batch[0].result.info["event_batch_size"] for batch in agent.feedback_batches],
            [2, 2],
        )

    def test_horizon_does_not_implicitly_drain_feedback(self):
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
            feedback_trigger={"kind": "every_events", "period": 3},
        ).run(1)
        self.assertEqual(agent.feedback_count, 0)
        self.assertEqual(result["event_batch_meta"]["feedback_pending_end"], 2)

    def test_budget_limits_learning_but_not_metric_events(self):
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0, 0),)),
            feedback_policy={"observation": {"kind": "budgeted", "budget": 1}},
        ).run(1)
        meta = result["event_batch_meta"]
        self.assertEqual(agent.feedback_count, 1)
        self.assertEqual(meta["feedback_observed"], 1)
        self.assertEqual(meta["feedback_unobserved"], 2)
        self.assertEqual(meta["total_events"], 3)

    def test_periodic_observation_acquires_only_designated_slots(self):
        agent = _RecordingAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(
                n_tasks=1,
                batches=((0, 0), (0,), (0, 0), (0,)),
            ),
            feedback_policy={
                "observation": {"kind": "periodic", "period": 2},
            },
        ).run(4)
        meta = result["event_batch_meta"]
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [1, 1])
        self.assertEqual(meta["feedback_observed"], 2)
        self.assertEqual(meta["feedback_unobserved"], 4)
        self.assertEqual(meta["feedback_observed_per_slot"], [0, 1, 0, 1])
        self.assertEqual(meta["feedback_unobserved_per_slot"], [2, 0, 2, 0])

    def test_pending_aware_repeated_user_updates_exposure_not_reward(self):
        agent = _PendingAwareAgent()
        result = EventBatchEvaluator(
            _AtomicTaskEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
            within_batch_policy="pending_aware",
            feedback_trigger={"kind": "every_slots", "period": 2},
        ).run(1)

        self.assertEqual(agent.selected_actions, [0, 1])
        self.assertEqual(agent.feedback_count, 0)
        self.assertEqual(result["event_batch_meta"]["feedback_pending_end"], 2)

    def test_pending_aware_requires_explicit_agent_hooks(self):
        with self.assertRaisesRegex(TypeError, "record_pending_decisions"):
            EventBatchEvaluator(
                _AtomicTaskEnv(),
                _RecordingAgent(),
                ScriptedEventBatches(n_tasks=1, batches=((0,),)),
                within_batch_policy="pending_aware",
            )

    def test_failed_resolution_rolls_back_pending_planning_state(self):
        class FailingEnv(_AtomicTaskEnv):
            def resolve_task_set(self, batch, actions):
                raise RuntimeError("outcome failure")

        agent = _PendingAwareAgent()
        evaluator = EventBatchEvaluator(
            FailingEnv(),
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
            within_batch_policy="pending_aware",
        )
        with self.assertRaisesRegex(RuntimeError, "outcome failure"):
            evaluator.run(1)
        self.assertEqual(agent._events, {})
        self.assertEqual(agent._counts[0], 0)

    def test_linucb_ind_uses_pending_covariance_without_reward_leakage(self):
        env = _AtomicTaskEnv()
        agent = LinUCBIndAgent(n_arms=2, dim=2, n_users=1, alpha=1.0, reg=1.0)
        result = EventBatchEvaluator(
            env,
            agent,
            ScriptedEventBatches(n_tasks=1, batches=((0, 0),)),
            within_batch_policy="pending_aware",
            feedback_trigger={"kind": "every_slots", "period": 2},
        ).run(1)

        self.assertEqual(env.actions, [(0,), (1,)])
        np.testing.assert_array_equal(agent.inner._b[0], np.zeros(2))
        self.assertEqual(agent._pending_planner.pending_count, 2)
        self.assertEqual(result["event_batch_meta"]["feedback_released"], 0)

    def test_native_event_protocol_is_detected(self):
        result = EventBatchEvaluator(
            _NativeEventEnv(),
            _RecordingAgent(),
            ScriptedEventBatches(n_tasks=2, batches=((0, 0, 1),)),
            require_native_event_batch=True,
        ).run(1)
        self.assertEqual(result["event_batch_meta"]["execution_path"], "native_event_batch")
        self.assertFalse(result["event_batch_meta"]["downgrade"])


class BuiltInEnvironmentAndRunnerTests(unittest.TestCase):
    def test_all_builtin_environments_run_repeated_event_batches(self):
        class FakeLoader:
            n_arm = 2
            dim = 2

            def step(self):
                return np.eye(2), np.array([0.3, 0.7])

        bundle = DataBundle(
            user_features=np.eye(2),
            item_features=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            interactions=np.empty((0, 3)),
            name="tiny",
        )
        with patch(
            "bandit_lib.envs.bandit_dataset.create_bandit_dataset",
            return_value=FakeLoader(),
        ):
            environments = {
                "mab": StochasticMABEnv(
                    n_arms=2,
                    n_users=2,
                    reward_distribution="deterministic",
                    arm_means=[0.2, 0.8],
                    seed=0,
                ),
                "synthetic": SyntheticLinearEnv(
                    n_arms=2,
                    dim=2,
                    n_users=2,
                    noise_std=0.0,
                    seed=0,
                ),
                "clustering": ClusteringBanditEnv(
                    n_arms=2,
                    dim=2,
                    n_users=2,
                    n_clusters=1,
                    total_arms=4,
                    noise_std=0.0,
                    seed=0,
                ),
                "heterogeneous": HeterogeneousItemEnv(
                    n_arms=2,
                    dim=2,
                    n_users=2,
                    n_user_clusters=1,
                    n_item_clusters=1,
                    total_arms=4,
                    noise_std=0.0,
                    seed=0,
                ),
                "real_data": RealDataEnv(
                    bundle,
                    n_arms=2,
                    reward_mode="linear",
                    seed=0,
                ),
                "bandit_dataset": BanditDatasetEnv(
                    dataset="fake",
                    n_users=2,
                    reward_matrix=np.array([[1.0, 0.0], [0.0, 1.0]]),
                ),
            }
            for name, env in environments.items():
                with self.subTest(environment=name):
                    result = EventBatchEvaluator(
                        env,
                        _RecordingAgent(),
                        ScriptedEventBatches(n_tasks=2, batches=((0, 0, 1),)),
                        require_native_event_batch=True,
                    ).run(1)
                    meta = result["event_batch_meta"]
                    self.assertEqual(meta["total_events"], 3)
                    self.assertEqual(meta["feedback_released"], 3)
                    self.assertEqual(meta["feedback_pending_end"], 0)
                    self.assertEqual(meta["execution_path"], "native_event_batch")
                    self.assertFalse(meta["downgrade"])

    def test_mab_supports_global_and_per_user_task_sets(self):
        global_env = StochasticMABEnv(
            n_arms=2,
            n_users=2,
            arm_mean_scope="global",
            arm_means=[0.2, 0.8],
            reward_distribution="deterministic",
            seed=0,
        )
        global_results = global_env.resolve_task_set(
            global_env.prepare_task_set(TaskSet((1, 0))),
            (1, 0),
        )
        self.assertEqual([item.reward for item in global_results], [0.8, 0.2])

        per_user_env = StochasticMABEnv(
            n_arms=2,
            n_users=2,
            arm_mean_scope="per_user",
            arm_means=[[0.9, 0.1], [0.2, 0.8]],
            reward_distribution="deterministic",
            seed=0,
        )
        per_user_results = per_user_env.resolve_task_set(
            per_user_env.prepare_task_set(TaskSet((0, 1))),
            (0, 1),
        )
        self.assertEqual([item.reward for item in per_user_results], [0.9, 0.8])

    def test_synthetic_supports_per_user_theta_task_sets(self):
        theta = np.array(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            ]
        )
        env = SyntheticLinearEnv(
            n_arms=2,
            dim=2,
            n_users=2,
            theta_scope="per_user",
            theta=theta,
            noise_std=0.0,
            seed=1,
        )
        batch = env.prepare_task_set(TaskSet((1, 0)))
        results = env.resolve_task_set(batch, (0, 1))
        self.assertEqual([item.info["user_id"] for item in results], [1, 0])
        self.assertEqual([context.user_id for context in batch.contexts], [1, 0])

    def test_bandit_dataset_supports_per_user_reward_matrix(self):
        class FakeLoader:
            n_arm = 2
            dim = 2

            def step(self):
                return np.eye(2), np.array([0.3, 0.7])

        with patch(
            "bandit_lib.envs.bandit_dataset.create_bandit_dataset",
            return_value=FakeLoader(),
        ):
            env = BanditDatasetEnv(
                dataset="fake",
                n_users=2,
                reward_matrix=np.array([[1.0, 0.0], [0.0, 1.0]]),
            )
            batch = env.prepare_task_set(TaskSet((1, 0)))
            results = env.resolve_task_set(batch, (1, 0))
        self.assertEqual([item.reward for item in results], [1.0, 1.0])
        self.assertEqual([item.info["user_id"] for item in results], [1, 0])

    def test_event_config_round_trip_and_high_level_runner(self):
        config = ExperimentConfig(
            agents=[AgentSpec("ucb1")],
            env=EnvSpec("mab", {"n_users": 2}),
            n_steps=9,
            n_runs=1,
            interaction=EventInteractionSpec(
                schedule=ScheduleSpec(
                    "scripted_events",
                    {"batches": [[0, 0, 1], []]},
                ),
                n_slots=2,
                decision_barrier="slot",
                feedback_trigger={"kind": "every_slots", "period": 2},
            ),
        )
        restored = ExperimentConfig.from_dict(config.to_dict())
        self.assertIsInstance(restored.interaction, EventInteractionSpec)
        self.assertEqual(restored.interaction.n_slots, 2)
        self.assertEqual(restored.interaction.schedule.params["batches"][0], [0, 0, 1])

        result = run_experiment(
            agents="ucb1",
            env="mab",
            n_arms=2,
            dim=1,
            n_steps=9,
            n_runs=1,
            env_params={
                "n_users": 2,
                "arm_mean_scope": "per_user",
                "arm_means": [[0.9, 0.1], [0.1, 0.9]],
                "reward_distribution": "deterministic",
            },
            interaction=config.interaction,
            plot=False,
            verbose=False,
        )
        self.assertTrue(result.runs[0].success, result.runs[0].error)
        meta = result.runs[0].metrics["event_batch_meta"]
        self.assertEqual(meta["n_slots_completed"], 2)
        self.assertEqual(meta["total_events"], 3)
        self.assertEqual(meta["feedback_pending_end"], 0)

    def test_event_config_rejects_boolean_slot_count(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            EventInteractionSpec(n_slots=True)


if __name__ == "__main__":
    unittest.main()
