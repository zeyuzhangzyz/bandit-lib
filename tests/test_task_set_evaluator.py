"""Focused tests for the general arbitrary-task-set protocol."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, List, Sequence
from unittest.mock import patch

import numpy as np

from bandit_lib.core.agent import BaseBanditAgent
from bandit_lib.core.tracker import RewardTracker
from bandit_lib.core.types import (
    ArmContext,
    Decision,
    Interaction,
    ObservationBatch,
    StepResult,
    TaskSet,
)
from bandit_lib.data.loaders import DataBundle
from bandit_lib.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_lib.envs.participation import ScriptedTaskSets
from bandit_lib.envs.real_data import RealDataEnv
from bandit_lib.evaluation.perspectives import FairnessTracker
from bandit_lib.evaluation.task_set_evaluator import (
    DECISION_BARRIER_EVENT,
    DECISION_BARRIER_TASK_SET,
    FEEDBACK_RELEASE_EVENT,
    FEEDBACK_RELEASE_TASK_SET_END,
    TaskSetEvaluator,
)


class _NativeTaskEnv:
    def __init__(self) -> None:
        self.prepare_sizes: List[int] = []
        self.resolve_sizes: List[int] = []
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def prepare_task_set(self, task_set: TaskSet) -> ObservationBatch:
        self.prepare_sizes.append(len(task_set))
        contexts = tuple(
            ArmContext(
                features=np.array([[float(index + 1)]]),
                task_id=task_id,
                meta={"source": "native"},
            )
            for index, task_id in enumerate(task_set.task_ids)
        )
        return ObservationBatch(task_set, contexts, token=self)

    def resolve_task_set(
        self, batch: ObservationBatch, actions: Sequence[int]
    ) -> Sequence[StepResult]:
        self.resolve_sizes.append(len(batch.contexts))
        return tuple(
            StepResult(
                reward=float(index + 1),
                opt_reward=float(index + 1),
                opt_action=0,
                info={"detail": f"outcome-{task_id}"},
            )
            for index, task_id in enumerate(batch.task_set.task_ids)
        )


class _RecordingAgent:
    def __init__(self) -> None:
        self.feedback_count = 0
        self.selection_feedback_counts: List[int] = []
        self.feedback_batches: List[List[Interaction]] = []
        self.boundaries: List[tuple[str, tuple[Any, ...]]] = []

    def select_arm(self, context: ArmContext) -> int:
        self.selection_feedback_counts.append(self.feedback_count)
        return 0

    def select_arms(self, contexts: Sequence[ArmContext]) -> Sequence[int]:
        return tuple(self.select_arm(context) for context in contexts)

    def update_interactions(self, interactions: Sequence[Interaction]) -> None:
        values = list(interactions)
        self.feedback_batches.append(values)
        self.feedback_count += len(values)

    def begin_task_set(self, task_set: TaskSet) -> None:
        self.boundaries.append(("begin", task_set.task_ids))

    def end_task_set(self, task_set: TaskSet) -> None:
        self.boundaries.append(("end", task_set.task_ids))


class _LegacyArrival:
    def __init__(self) -> None:
        self.reset_calls = 0

    def next_user(self) -> int:
        return 99

    def reset(self, seed=None) -> None:
        self.reset_calls += 1


class _LegacyEnv:
    n_users = 3

    def __init__(self) -> None:
        self._arrival = _LegacyArrival()
        self.current = None

    def reset(self) -> None:
        self.current = None
        self._arrival.reset()

    def get_context(self) -> ArmContext:
        self.current = self._arrival.next_user()
        return ArmContext(features=np.ones((1, 1)), user_id=self.current)

    def step(self, action: int) -> StepResult:
        return StepResult(
            reward=float(self.current),
            opt_reward=float(self.current),
            info={"legacy": True},
        )


class _ScalarAgent:
    def __init__(self) -> None:
        self.users: List[int] = []

    def select_arm(self, context: ArmContext) -> int:
        return 0

    def update(self, context: ArmContext, action: int, reward: float) -> None:
        self.users.append(int(context.user_id))


class _SingleLegacyEnv:
    def reset(self) -> None:
        pass

    def get_context(self) -> ArmContext:
        return ArmContext(features=np.ones((1, 1)))

    def step(self, action: int) -> StepResult:
        return StepResult(reward=1.0, opt_reward=1.0)


class _BaseAgent(BaseBanditAgent):
    def __init__(self) -> None:
        super().__init__(n_arms=1, dim=1)
        self.batch_sizes: List[int] = []

    def select_arm(self, ctx: ArmContext) -> int:
        return 0

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        raise AssertionError("update_batch override should be preserved")

    def update_batch(self, samples) -> None:
        self.batch_sizes.append(len(list(samples)))

    def reset(self) -> None:
        pass


class _ScalarBaseAgent(BaseBanditAgent):
    def __init__(self) -> None:
        super().__init__(n_arms=1, dim=1)
        self.selection_calls = 0
        self.update_calls = 0

    def select_arm(self, ctx: ArmContext) -> int:
        self.selection_calls += 1
        return 0

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        self.update_calls += 1

    def reset(self) -> None:
        pass


class TaskSetEvaluatorTests(unittest.TestCase):
    def _run_barriers(self, decision: str, feedback: str):
        env = _NativeTaskEnv()
        agent = _RecordingAgent()
        schedule = ScriptedTaskSets(
            task_ids=("alpha", "beta"),
            task_sets=(("alpha", "beta"),),
        )
        result = TaskSetEvaluator(
            env,
            agent,
            schedule,
            trackers=[RewardTracker()],
            decision_barrier=decision,
            feedback_release=feedback,
        ).run(1)
        return env, agent, result

    def test_task_set_decisions_are_fixed_before_event_feedback(self):
        env, agent, result = self._run_barriers(DECISION_BARRIER_TASK_SET, FEEDBACK_RELEASE_EVENT)
        self.assertEqual(agent.selection_feedback_counts, [0, 0])
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [1, 1])
        self.assertEqual(env.prepare_sizes, [2])
        self.assertEqual(result["task_set_meta"]["execution_path"], "native_batch")

    def test_event_decisions_can_observe_event_feedback(self):
        env, agent, result = self._run_barriers(DECISION_BARRIER_EVENT, FEEDBACK_RELEASE_EVENT)
        self.assertEqual(agent.selection_feedback_counts, [0, 1])
        self.assertEqual(env.prepare_sizes, [1, 1])
        self.assertEqual(result["task_set_meta"]["execution_path"], "native_event")

    def test_event_decisions_can_defer_feedback_to_task_set_end(self):
        env, agent, _ = self._run_barriers(DECISION_BARRIER_EVENT, FEEDBACK_RELEASE_TASK_SET_END)
        self.assertEqual(agent.selection_feedback_counts, [0, 0])
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [2])
        self.assertEqual(env.resolve_sizes, [1, 1])

    def test_task_set_end_uses_full_interactions_and_preserves_info(self):
        _, agent, result = self._run_barriers(
            DECISION_BARRIER_TASK_SET, FEEDBACK_RELEASE_TASK_SET_END
        )
        batch = agent.feedback_batches[0]
        self.assertEqual([item.task_id for item in batch], ["alpha", "beta"])
        self.assertEqual(batch[1].result.info["detail"], "outcome-beta")
        self.assertEqual(batch[1].round_index, 1)
        self.assertEqual(result["reward"]["per_step_reward"], [1.0, 2.0])
        self.assertEqual(result["task_set_meta"]["total_interactions"], 2)

    def test_decision_probabilities_are_preserved_in_interactions(self):
        class DecisionAgent(_RecordingAgent):
            def select_decisions(self, contexts):
                return tuple(Decision(0, probabilities=np.array([1.0])) for _ in contexts)

        agent = DecisionAgent()
        result = TaskSetEvaluator(
            _NativeTaskEnv(),
            agent,
            ScriptedTaskSets(task_ids=("alpha", "beta"), task_sets=(("alpha", "beta"),)),
        ).run(1)

        self.assertEqual(result["task_set_meta"]["selection_api"], "select_decisions")
        self.assertEqual(agent.feedback_batches[0][0].decision.propensity, 1.0)
        self.assertEqual(
            agent.feedback_batches[0][0].result.info["decision_probability"],
            1.0,
        )

    def test_periodic_delivery_releases_on_empty_task_set(self):
        agent = _RecordingAgent()
        result = TaskSetEvaluator(
            _NativeTaskEnv(),
            agent,
            ScriptedTaskSets(
                n_tasks=2,
                task_sets=((0, 1), (), (0,), (1,)),
                cycle=False,
            ),
            feedback_policy={"delivery": {"kind": "periodic", "period": 2}},
        ).run(4)

        meta = result["task_set_meta"]
        self.assertEqual([len(batch) for batch in agent.feedback_batches], [2, 2])
        self.assertEqual(meta["feedback_releases_per_round"], [0, 2, 0, 2])
        self.assertEqual(meta["feedback_pending_end"], 0)

    def test_budgeted_observation_limits_learning_not_metrics(self):
        agent = _RecordingAgent()
        result = TaskSetEvaluator(
            _NativeTaskEnv(),
            agent,
            ScriptedTaskSets(n_tasks=2, task_sets=((0, 1), (0, 1)), cycle=False),
            trackers=[RewardTracker()],
            feedback_policy={
                "delivery": "round_end",
                "observation": {"kind": "budgeted", "budget": 2},
            },
        ).run(2)

        meta = result["task_set_meta"]
        self.assertEqual(agent.feedback_count, 2)
        self.assertEqual(meta["feedback_observed"], 2)
        self.assertEqual(meta["feedback_unobserved"], 2)
        self.assertEqual(len(result["reward"]["per_step_reward"]), 4)

    def test_missing_oracle_reward_is_rejected(self):
        class MissingOracleEnv(_NativeTaskEnv):
            def resolve_task_set(self, batch, actions):
                return tuple(SimpleNamespace(reward=1.0, info={}) for _ in actions)

        evaluator = TaskSetEvaluator(
            MissingOracleEnv(),
            _RecordingAgent(),
            ScriptedTaskSets(n_tasks=1, task_sets=((0,),)),
        )
        with self.assertRaisesRegex(ValueError, "regret identically zero"):
            evaluator.run(1)

    def test_base_agent_full_feedback_falls_back_to_update_batch(self):
        env = _NativeTaskEnv()
        agent = _BaseAgent()
        schedule = ScriptedTaskSets(n_tasks=2, task_sets=((0, 1),))
        TaskSetEvaluator(env, agent, schedule).run(1)
        self.assertEqual(agent.batch_sizes, [2])

    def test_scalar_fallback_bypasses_inherited_batch_wrappers(self):
        agent = _ScalarBaseAgent()
        schedule = ScriptedTaskSets(n_tasks=2, task_sets=((0, 1),))
        with (
            patch.object(
                BaseBanditAgent,
                "select_arms",
                side_effect=AssertionError("inherited select_arms must be bypassed"),
            ),
            patch.object(
                BaseBanditAgent,
                "update_interactions",
                side_effect=AssertionError("inherited update_interactions must be bypassed"),
            ),
            patch.object(
                BaseBanditAgent,
                "update_batch",
                side_effect=AssertionError("inherited update_batch must be bypassed"),
            ),
        ):
            result = TaskSetEvaluator(_NativeTaskEnv(), agent, schedule).run(1)
        self.assertEqual(agent.selection_calls, 2)
        self.assertEqual(agent.update_calls, 2)
        self.assertEqual(result["task_set_meta"]["selection_api"], "select_arm_fallback")
        self.assertEqual(result["task_set_meta"]["feedback_api"], "update")

    def test_empty_task_set_still_emits_boundary_hooks(self):
        env = _NativeTaskEnv()
        agent = _RecordingAgent()
        schedule = ScriptedTaskSets(n_tasks=1, task_sets=((),))
        result = TaskSetEvaluator(env, agent, schedule).run(1)
        self.assertEqual(agent.boundaries, [("begin", ()), ("end", ())])
        self.assertEqual(env.prepare_sizes, [])
        self.assertEqual(result["task_set_meta"]["task_set_sizes"], [0])

    def test_structural_foreign_task_set_and_batch_are_normalized(self):
        class StructuralSchedule:
            n_tasks = 2

            def next_task_set(self):
                return SimpleNamespace(task_ids=("a", "b"), meta={"foreign": True})

        class StructuralEnv(_NativeTaskEnv):
            def prepare_task_set(self, task_set):
                self.prepare_sizes.append(len(task_set))
                contexts = tuple(
                    ArmContext(np.ones((1, 1)), task_id=task_id) for task_id in task_set.task_ids
                )
                foreign_set = SimpleNamespace(task_ids=task_set.task_ids, meta=task_set.meta)
                return SimpleNamespace(task_set=foreign_set, contexts=contexts, token=self)

        result = TaskSetEvaluator(StructuralEnv(), _RecordingAgent(), StructuralSchedule()).run(1)
        self.assertEqual(result["task_set_meta"]["total_interactions"], 2)

    def test_end_hook_runs_when_environment_resolution_fails(self):
        class FailingEnv(_NativeTaskEnv):
            def resolve_task_set(self, batch, actions):
                raise RuntimeError("boom")

        agent = _RecordingAgent()
        evaluator = TaskSetEvaluator(
            FailingEnv(), agent, ScriptedTaskSets(n_tasks=1, task_sets=((0,),))
        )
        with self.assertRaisesRegex(RuntimeError, "boom"):
            evaluator.run(1)
        self.assertEqual(agent.boundaries, [("begin", (0,)), ("end", (0,))])

    def test_failed_begin_hook_does_not_emit_end_hook(self):
        class FailingBeginAgent(_RecordingAgent):
            def begin_task_set(self, task_set):
                self.boundaries.append(("begin", task_set.task_ids))
                raise RuntimeError("begin failed")

        agent = FailingBeginAgent()
        evaluator = TaskSetEvaluator(
            _NativeTaskEnv(), agent, ScriptedTaskSets(n_tasks=1, task_sets=((0,),))
        )
        with self.assertRaisesRegex(RuntimeError, "begin failed"):
            evaluator.run(1)
        self.assertEqual(agent.boundaries, [("begin", (0,))])

    def test_schedule_exhaustion_is_reported(self):
        env = _NativeTaskEnv()
        agent = _RecordingAgent()
        schedule = ScriptedTaskSets(n_tasks=1, task_sets=((0,),), cycle=False)
        result = TaskSetEvaluator(env, agent, schedule).run(5)
        self.assertEqual(result["task_set_meta"]["n_rounds_requested"], 5)
        self.assertEqual(result["task_set_meta"]["n_rounds_completed"], 1)

    def test_legacy_adapter_preserves_event_semantics_and_restores_arrival(self):
        env = _LegacyEnv()
        original_arrival = env._arrival
        agent = _ScalarAgent()
        schedule = ScriptedTaskSets(n_tasks=3, task_sets=((2, 0),))
        result = TaskSetEvaluator(
            env,
            agent,
            schedule,
            decision_barrier=DECISION_BARRIER_EVENT,
            feedback_release=FEEDBACK_RELEASE_EVENT,
        ).run(1)
        self.assertIs(env._arrival, original_arrival)
        self.assertEqual(agent.users, [2, 0])
        self.assertTrue(result["task_set_meta"]["downgrade"])

    def test_legacy_single_task_environment_needs_no_private_arrival(self):
        agent = _RecordingAgent()
        result = TaskSetEvaluator(
            _SingleLegacyEnv(),
            agent,
            ScriptedTaskSets(n_tasks=1, task_sets=((0,),)),
            decision_barrier=DECISION_BARRIER_EVENT,
        ).run(1)
        self.assertEqual(result["task_set_meta"]["total_interactions"], 1)

    def test_legacy_adapter_cannot_fake_task_set_barrier(self):
        with self.assertRaisesRegex(ValueError, "cannot be preserved"):
            TaskSetEvaluator(
                _LegacyEnv(),
                _ScalarAgent(),
                ScriptedTaskSets(n_tasks=2, task_sets=((0, 1),)),
            ).run(1)

    def test_require_native_batch_rejects_legacy_environment(self):
        with self.assertRaisesRegex(TypeError, "require_native_batch"):
            TaskSetEvaluator(
                _LegacyEnv(),
                _ScalarAgent(),
                ScriptedTaskSets(n_tasks=1, task_sets=((0,),)),
                decision_barrier=DECISION_BARRIER_EVENT,
                require_native_batch=True,
            ).run(1)

    def test_invalid_barrier_names_raise(self):
        with self.assertRaises(ValueError):
            TaskSetEvaluator(
                _NativeTaskEnv(),
                _RecordingAgent(),
                ScriptedTaskSets(n_tasks=1, task_sets=((0,),)),
                decision_barrier="sometimes",
            )
        with self.assertRaises(ValueError):
            TaskSetEvaluator(
                _NativeTaskEnv(),
                _RecordingAgent(),
                ScriptedTaskSets(n_tasks=1, task_sets=((0,),)),
                feedback_release="later",
            )


class NativeEnvironmentTests(unittest.TestCase):
    def test_clustering_environment_resolves_arbitrary_user_subset(self):
        env = ClusteringBanditEnv(
            n_arms=3,
            dim=2,
            n_users=4,
            n_clusters=2,
            total_arms=10,
            noise_std=0.0,
            seed=7,
        )
        task_set = TaskSet((3, 1))
        batch = env.prepare_task_set(task_set)
        self.assertEqual([ctx.user_id for ctx in batch.contexts], [3, 1])
        results = env.resolve_task_set(batch, (0, 1))
        self.assertEqual([result.info["user_id"] for result in results], [3, 1])
        self.assertEqual(env.current_user_id, -1)

    def test_native_batch_is_single_use_and_rejects_non_integer_actions(self):
        env = ClusteringBanditEnv(n_arms=2, dim=2, n_users=2, n_clusters=1, total_arms=5, seed=0)
        batch = env.prepare_task_set(TaskSet((0,)))
        with self.assertRaises(TypeError):
            env.resolve_task_set(batch, (0.5,))
        env.resolve_task_set(batch, (0,))
        with self.assertRaisesRegex(RuntimeError, "already been resolved"):
            env.resolve_task_set(batch, (0,))

    def test_reset_invalidates_pending_native_batch(self):
        env = ClusteringBanditEnv(n_arms=2, dim=2, n_users=2, n_clusters=1, seed=0)
        batch = env.prepare_task_set(TaskSet((0,)))
        env.reset()
        with self.assertRaisesRegex(RuntimeError, "previous environment generation"):
            env.resolve_task_set(batch, (0,))

    def test_agent_mutation_of_public_context_does_not_change_outcome(self):
        kwargs = dict(
            n_arms=2,
            dim=2,
            n_users=2,
            n_clusters=1,
            total_arms=5,
            noise_std=0.0,
            seed=11,
        )
        mutated_env = ClusteringBanditEnv(**kwargs)
        reference_env = ClusteringBanditEnv(**kwargs)
        mutated_batch = mutated_env.prepare_task_set(TaskSet((1,)))
        reference_batch = reference_env.prepare_task_set(TaskSet((1,)))
        mutated_batch.contexts[0].features[:] = 12345.0
        mutated_batch.contexts[0].meta["item_indices"] = [-1, -1]
        actual = mutated_env.resolve_task_set(mutated_batch, (0,))[0]
        expected = reference_env.resolve_task_set(reference_batch, (0,))[0]
        self.assertAlmostEqual(actual.reward, expected.reward)
        self.assertEqual(actual.info["item_indices"], expected.info["item_indices"])

    def test_clustering_environment_rejects_non_user_task_ids(self):
        env = ClusteringBanditEnv(n_users=2, n_clusters=1, seed=0)
        with self.assertRaises(TypeError):
            env.prepare_task_set(TaskSet(("user-0",)))

    def test_heterogeneous_environment_supports_native_task_batches(self):
        env = HeterogeneousItemEnv(
            n_arms=3,
            dim=2,
            n_users=4,
            n_user_clusters=2,
            n_item_clusters=2,
            total_arms=8,
            noise_std=0.0,
            seed=5,
        )
        batch = env.prepare_task_set(TaskSet((2, 0)))
        references = []
        for context in batch.contexts:
            user_cluster = int(env._user_cluster_ids[int(context.task_id)])
            item_clusters = np.asarray(context.meta["item_clusters"], dtype=int)
            references.append(
                np.array(
                    [
                        context.features[arm]
                        @ env._cross_theta[user_cluster, int(item_clusters[arm])]
                        for arm in range(context.features.shape[0])
                    ]
                )
            )
        results = env.resolve_task_set(batch, (1, 2))
        self.assertEqual([result.info["user_id"] for result in results], [2, 0])
        for result, expected, action in zip(results, references, (1, 2)):
            self.assertAlmostEqual(result.info["mean_reward"], expected[action])
            self.assertAlmostEqual(result.opt_reward, float(np.max(expected)))
            self.assertEqual(result.opt_action, int(np.argmax(expected)))

    def test_real_data_environment_has_native_task_batch(self):
        bundle = DataBundle(
            user_features=np.array([[1.0, 0.0], [0.0, 1.0]]),
            item_features=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]),
            interactions=np.empty((0, 3)),
            name="tiny",
        )
        env = RealDataEnv(bundle, n_arms=2, reward_mode="linear", seed=3)
        batch = env.prepare_task_set(TaskSet((1, 0)))
        self.assertEqual([ctx.task_id for ctx in batch.contexts], [1, 0])
        results = env.resolve_task_set(batch, (0, 1))
        self.assertEqual([result.info["user_id"] for result in results], [1, 0])

    def test_fairness_tracks_opaque_tasks_separately(self):
        tracker = FairnessTracker(n_users=2, n_arms=1)
        result = TaskSetEvaluator(
            _NativeTaskEnv(),
            _RecordingAgent(),
            ScriptedTaskSets(task_ids=("alpha", "beta"), task_sets=(("alpha", "beta"),)),
            trackers=[tracker],
        ).run(1)
        self.assertEqual(result["fairness"]["n_users_served"], 2)
        self.assertGreater(result["fairness"]["reward_gini"], 0.0)
        self.assertAlmostEqual(result["fairness"]["reward_cv"], 1.0 / 3.0)
        self.assertEqual(result["fairness"]["bottom_10_pct_reward"], 1.0)

    def test_top_level_exports(self):
        import bandit_lib

        self.assertIs(bandit_lib.TaskSetEvaluator, TaskSetEvaluator)
        self.assertIs(bandit_lib.TaskSet, TaskSet)
        self.assertEqual(bandit_lib.DECISION_BARRIER_TASK_SET, "task_set")


if __name__ == "__main__":
    unittest.main()
