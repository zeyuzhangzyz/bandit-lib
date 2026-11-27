"""Contract tests for the general task-set evaluator."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

from bandit_docker_eval.core.agent import BaseBanditAgent
from bandit_docker_eval.core.decision import detect_selection_api
from bandit_docker_eval.core.feedback import FeedbackPolicy
from bandit_docker_eval.core.tracker import RewardTracker
from bandit_docker_eval.core.types import (
    ArmContext,
    Decision,
    ObservationBatch,
    StepResult,
    TaskSet,
)
from bandit_docker_eval.envs.participation import AllTasks, ScriptedTaskSets
from bandit_docker_eval.metrics.perspectives import FairnessTracker
from bandit_docker_eval.metrics.task_set_evaluator import TaskSetEvaluator


class _NativeEnvironment:
    """Minimal native environment with opaque task identities."""

    def __init__(self):
        self.prepare_calls: List[TaskSet] = []
        self.resolve_sizes: List[int] = []
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def prepare_task_set(self, task_set):
        self.prepare_calls.append(task_set)
        contexts = tuple(
            ArmContext(
                features=np.ones((1, 1)),
                task_id=task_id,
                meta={"prepared": task_id},
            )
            for task_id in task_set.task_ids
        )
        return ObservationBatch(task_set, contexts, token=self)

    def resolve_task_set(self, batch, actions):
        actions = tuple(actions)
        self.resolve_sizes.append(len(actions))
        return tuple(
            StepResult(
                reward=float({"a": 1, "b": 2}.get(context.task_id, index + 1)),
                opt_reward=float({"a": 1, "b": 2}.get(context.task_id, index + 1)),
                opt_action=0,
                info={"marker": context.task_id},
            )
            for index, context in enumerate(batch.contexts)
        )


class _RecordingAgent:
    def __init__(self):
        self.interactions = []
        self.feedback_batch_sizes = []
        self.selection_feedback_counts = []
        self.selection_batch_sizes = []
        self.begin = []
        self.end = []

    def select_arms(self, contexts):
        self.selection_feedback_counts.append(len(self.interactions))
        self.selection_batch_sizes.append(len(contexts))
        return (0,) * len(contexts)

    def update_interactions(self, interactions):
        interactions = tuple(interactions)
        self.feedback_batch_sizes.append(len(interactions))
        self.interactions.extend(interactions)

    def begin_task_set(self, task_set):
        self.begin.append(task_set.task_ids)

    def end_task_set(self, task_set):
        self.end.append(task_set.task_ids)


class _ScalarBaseAgent(BaseBanditAgent):
    def __init__(self):
        super().__init__(n_arms=1, dim=1)
        self.selection_calls = 0
        self.update_calls = 0

    def select_arm(self, ctx):
        self.selection_calls += 1
        return 0

    def update(self, ctx, action, reward):
        self.update_calls += 1

    def reset(self):
        return None


class _AgentStateTracker:
    name = "agent_state"

    def __init__(self, agent):
        self.agent = agent
        self.feedback_counts = []

    def on_step(self, step, ctx, action, result):
        self.feedback_counts.append(len(self.agent.interactions))

    def summary(self):
        return {"feedback_counts": list(self.feedback_counts)}


def test_decision_output_precedes_action_only_batch_selection():
    class Agent:
        def select_decision(self, context):
            return Decision(0, probabilities=[1.0])

        def select_arms(self, contexts):
            return (0,) * len(contexts)

    assert detect_selection_api(Agent()) == "select_decision"


def test_normalized_feedback_policy_round_trips():
    policy = FeedbackPolicy.from_config(
        {
            "delivery": {"kind": "periodic", "period": 3},
            "observation": {"kind": "budgeted", "budget": 7},
        }
    )
    assert FeedbackPolicy.from_config(policy.to_dict()) == policy
    default = FeedbackPolicy.from_config(None)
    assert FeedbackPolicy.from_config(default.to_dict()) == default


@pytest.mark.parametrize(
    (
        "decision_barrier",
        "feedback_release",
        "selection_counts",
        "feedback_sizes",
        "tracker_counts",
    ),
    [
        ("task_set", "task_set_end", [0], [2], [2, 2]),
        ("task_set", "event", [0], [1, 1], [1, 2]),
        ("event", "task_set_end", [0, 0], [2], [2, 2]),
        ("event", "event", [0, 1], [1, 1], [1, 2]),
    ],
)
def test_decision_and_feedback_boundaries_are_orthogonal(
    decision_barrier,
    feedback_release,
    selection_counts,
    feedback_sizes,
    tracker_counts,
):
    env = _NativeEnvironment()
    agent = _RecordingAgent()
    state_tracker = _AgentStateTracker(agent)
    schedule = ScriptedTaskSets(task_ids=("a", "b"), task_sets=(("a", "b"),))

    out = TaskSetEvaluator(
        env,
        agent,
        schedule,
        decision_barrier=decision_barrier,
        feedback_release=feedback_release,
        trackers=[RewardTracker(), state_tracker],
    ).run(1)

    assert agent.selection_feedback_counts == selection_counts
    assert agent.feedback_batch_sizes == feedback_sizes
    assert [item.result.info["marker"] for item in agent.interactions] == ["a", "b"]
    assert [item.result.info["task_set_size"] for item in agent.interactions] == [2, 2]
    assert out["reward"]["per_step_reward"] == [1.0, 2.0]
    assert out["agent_state"]["feedback_counts"] == tracker_counts
    expected_path = "native_batch" if decision_barrier == "task_set" else "native_event"
    assert out["task_set_meta"]["execution_path"] == expected_path
    assert out["task_set_meta"]["native_task_set_environment"] is True
    assert out["task_set_meta"]["downgrade"] is False
    assert out["task_set_meta"]["feedback_api"] == "update_interactions"


def test_finite_schedule_empty_sets_and_hooks_are_preserved():
    env = _NativeEnvironment()
    agent = _RecordingAgent()
    schedule = ScriptedTaskSets(task_ids=("a", "b"), task_sets=(("b", "a"), ()), cycle=False)

    out = TaskSetEvaluator(env, agent, schedule).run(10)

    assert out["task_set_meta"]["n_rounds_requested"] == 10
    assert out["task_set_meta"]["n_rounds_completed"] == 2
    assert out["task_set_meta"]["task_set_sizes"] == [2, 0]
    assert out["task_set_meta"]["total_interactions"] == 2
    assert agent.begin == [("b", "a"), ()]
    assert agent.end == [("b", "a"), ()]
    assert agent.feedback_batch_sizes == [2]
    assert env.resolve_sizes == [2]


def test_decision_probabilities_are_kept_in_full_feedback():
    class DecisionAgent(_RecordingAgent):
        def select_decisions(self, contexts):
            return tuple(Decision(0, probabilities=np.array([1.0])) for _ in contexts)

    agent = DecisionAgent()
    out = TaskSetEvaluator(
        _NativeEnvironment(),
        agent,
        AllTasks(task_ids=("a", "b")),
    ).run(1)

    assert out["task_set_meta"]["selection_api"] == "select_decisions"
    assert agent.interactions[0].decision.propensity == 1.0
    assert agent.interactions[0].result.info["decision_probability"] == 1.0


def test_periodic_delivery_and_budgeted_observation_are_shared_with_round_mode():
    periodic_agent = _RecordingAgent()
    periodic = TaskSetEvaluator(
        _NativeEnvironment(),
        periodic_agent,
        ScriptedTaskSets(
            task_ids=("a", "b"),
            task_sets=(("a", "b"), (), ("a",), ("b",)),
            cycle=False,
        ),
        feedback_policy={"delivery": {"kind": "periodic", "period": 2}},
    ).run(4)
    assert periodic_agent.feedback_batch_sizes == [2, 2]
    assert periodic["task_set_meta"]["feedback_releases_per_round"] == [0, 2, 0, 2]
    assert periodic["task_set_meta"]["feedback_pending_end"] == 0

    budget_agent = _RecordingAgent()
    budgeted = TaskSetEvaluator(
        _NativeEnvironment(),
        budget_agent,
        ScriptedTaskSets(
            task_ids=("a", "b"),
            task_sets=(("a", "b"), ("a", "b")),
            cycle=False,
        ),
        trackers=[RewardTracker()],
        feedback_policy={
            "delivery": "round_end",
            "observation": {"kind": "budgeted", "budget": 2},
        },
    ).run(2)
    assert budget_agent.feedback_batch_sizes == [2]
    assert budgeted["task_set_meta"]["feedback_observed"] == 2
    assert budgeted["task_set_meta"]["feedback_unobserved"] == 2
    assert budgeted["reward"]["per_step_reward"] == [1.0, 2.0, 1.0, 2.0]


def test_scalar_fallback_bypasses_inherited_batch_wrappers(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("inherited batch wrapper must be bypassed")

    monkeypatch.setattr(BaseBanditAgent, "select_arms", fail)
    monkeypatch.setattr(BaseBanditAgent, "update_interactions", fail)
    monkeypatch.setattr(BaseBanditAgent, "update_batch", fail)
    agent = _ScalarBaseAgent()
    out = TaskSetEvaluator(_NativeEnvironment(), agent, AllTasks(n_tasks=2)).run(1)

    assert agent.selection_calls == 2
    assert agent.update_calls == 2
    assert out["task_set_meta"]["selection_api"] == "select_arm_fallback"
    assert out["task_set_meta"]["feedback_api"] == "update"


def test_structural_foreign_task_set_and_observation_batch_are_accepted():
    class StructuralSchedule:
        n_tasks = 2

        def next_task_set(self):
            return SimpleNamespace(task_ids=("a", "b"), meta={"source": "foreign"})

    class StructuralEnv(_NativeEnvironment):
        def prepare_task_set(self, task_set):
            self.prepare_calls.append(task_set)
            contexts = tuple(
                ArmContext(np.ones((1, 1)), task_id=task_id) for task_id in task_set.task_ids
            )
            return SimpleNamespace(
                task_set=SimpleNamespace(task_ids=task_set.task_ids, meta=task_set.meta),
                contexts=contexts,
                token=self,
            )

    out = TaskSetEvaluator(StructuralEnv(), _RecordingAgent(), StructuralSchedule()).run(1)
    assert out["task_set_meta"]["total_interactions"] == 2


def test_end_hook_is_exception_safe():
    class FailingEnv(_NativeEnvironment):
        def resolve_task_set(self, batch, actions):
            raise RuntimeError("boom")

    agent = _RecordingAgent()
    evaluator = TaskSetEvaluator(FailingEnv(), agent, AllTasks(n_tasks=1))
    with pytest.raises(RuntimeError, match="boom"):
        evaluator.run(1)
    assert agent.begin == [(0,)]
    assert agent.end == [(0,)]


def test_fairness_keeps_opaque_tasks_distinct():
    out = TaskSetEvaluator(
        _NativeEnvironment(),
        _RecordingAgent(),
        AllTasks(task_ids=("a", "b")),
        trackers=[FairnessTracker(n_users=2, n_arms=1)],
    ).run(1)
    assert out["fairness"]["n_users_served"] == 2


class _FallbackArrival:
    def reset(self, seed=None):
        pass

    def next_user(self):
        return 99


class _LegacyEnvironment:
    n_users = 2

    def __init__(self):
        self._arrival = _FallbackArrival()
        self._user = None

    def reset(self):
        self._arrival.reset()
        self._user = None

    def get_context(self):
        self._user = self._arrival.next_user()
        return ArmContext(np.ones((1, 1)), user_id=self._user)

    def step(self, action):
        return StepResult(
            reward=float(self._user),
            opt_reward=float(self._user),
            info={"legacy_user": self._user},
        )


def test_legacy_compatibility_is_isolated_reported_and_restores_arrival():
    env = _LegacyEnvironment()
    original_arrival = env._arrival
    agent = _RecordingAgent()

    out = TaskSetEvaluator(
        env,
        agent,
        AllTasks(n_tasks=2),
        decision_barrier="event",
        feedback_release="event",
    ).run(1)

    assert agent.selection_feedback_counts == [0, 1]
    assert agent.feedback_batch_sizes == [1, 1]
    assert [item.task_id for item in agent.interactions] == [0, 1]
    assert env._arrival is original_arrival
    assert out["task_set_meta"]["execution_path"] == "legacy_event_adapter"
    assert out["task_set_meta"]["downgrade"] is True

    # The canonical evaluator itself contains no legacy private-field access.
    assert "_arrival" not in inspect.getsource(TaskSetEvaluator)


def test_task_set_barrier_rejects_non_atomic_legacy_environment():
    with pytest.raises(ValueError, match="atomic task-set environment"):
        TaskSetEvaluator(
            _LegacyEnvironment(),
            _RecordingAgent(),
            AllTasks(n_tasks=2),
            decision_barrier="task_set",
        )


def test_require_native_batch_rejects_legacy_environment_without_mutation():
    env = _LegacyEnvironment()
    original_arrival = env._arrival
    with pytest.raises(TypeError, match="require_native_batch"):
        TaskSetEvaluator(
            env,
            _RecordingAgent(),
            AllTasks(n_tasks=2),
            require_native_batch=True,
        )
    assert env._arrival is original_arrival


def test_scalar_agent_protocol_remains_compatible():
    class ClassicAgent:
        def __init__(self):
            self.updates = []
            self.selection_feedback_counts = []

        def select_arm(self, context):
            self.selection_feedback_counts.append(len(self.updates))
            return 0

        def update(self, context, action, reward):
            self.updates.append((context.task_id, action, reward))

    env = _NativeEnvironment()
    agent = ClassicAgent()
    out = TaskSetEvaluator(env, agent, AllTasks(task_ids=("a", "b"))).run(1)

    assert agent.selection_feedback_counts == [0, 0]
    assert [item[0] for item in agent.updates] == ["a", "b"]
    assert out["task_set_meta"]["feedback_api"] == "update"


def test_invalid_boundary_names_are_rejected_explicitly():
    env = _NativeEnvironment()
    schedule = AllTasks(n_tasks=1)
    with pytest.raises(ValueError, match="decision_barrier"):
        TaskSetEvaluator(env, _RecordingAgent(), schedule, decision_barrier="mixed")
    with pytest.raises(ValueError, match="feedback_release"):
        TaskSetEvaluator(env, _RecordingAgent(), schedule, feedback_release="delayed")
