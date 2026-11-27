"""End-to-end smoke matrix for environments, feedback, selection, and reports."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bandit_docker_eval.core.tracker import BaseTracker, RegretTracker, RewardTracker, TimeTracker
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.docker_runner import DockerBenchmark
from bandit_docker_eval.envs import ENV_TABLE
from bandit_docker_eval.envs.bandit_dataset import BanditDatasetEnv
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_docker_eval.envs.mab import StochasticMABEnv
from bandit_docker_eval.envs.participation import AllTasks, BernoulliUniform
from bandit_docker_eval.envs.real_data import RealDataEnv
from bandit_docker_eval.envs.synthetic import SyntheticLinearEnv
from bandit_docker_eval.metrics.evaluator import Evaluator
from bandit_docker_eval.metrics.round_evaluator import RoundEvaluator
from bandit_docker_eval.metrics.task_set_evaluator import TaskSetEvaluator

CONTEXTUAL_FEEDBACK = (
    "deterministic",
    "deterministic_unclipped",
    "continuous",
    "continuous_unclipped",
    "binary",
)
REAL_DATA_FEEDBACK = ("lookup", "linear", "matrix")

SCALAR_CASES = (
    *(("mab", mode) for mode in ("bernoulli", "gaussian", "deterministic")),
    ("synthetic", "noise_free"),
    ("synthetic", "gaussian"),
    *(("clustering", mode) for mode in CONTEXTUAL_FEEDBACK),
    *(("heterogeneous", mode) for mode in CONTEXTUAL_FEEDBACK),
    *(("real_data", mode) for mode in REAL_DATA_FEEDBACK),
    ("bandit_dataset", "dataset"),
    ("bandit_dataset", "matrix"),
)

NATIVE_TASK_SET_CASES = (
    *(("mab", mode) for mode in ("bernoulli", "gaussian", "deterministic")),
    ("synthetic", "noise_free"),
    ("synthetic", "gaussian"),
    *(("clustering", mode) for mode in CONTEXTUAL_FEEDBACK),
    *(("heterogeneous", mode) for mode in CONTEXTUAL_FEEDBACK),
    *(("real_data", mode) for mode in REAL_DATA_FEEDBACK),
    ("bandit_dataset", "dataset"),
    ("bandit_dataset", "matrix"),
)

ROUND_ENV_CASES = (
    ("mab", "deterministic"),
    ("synthetic", "noise_free"),
    ("clustering", "binary"),
    ("heterogeneous", "continuous"),
    ("real_data", "matrix"),
    ("bandit_dataset", "matrix"),
)

ROUND_FEEDBACK_POLICIES = (
    ("round_end_all", None),
    (
        "round_end_periodic_observation",
        {
            "delivery": "round_end",
            "observation": {"kind": "periodic", "period": 2},
        },
    ),
    (
        "round_end_budgeted_observation",
        {
            "delivery": "round_end",
            "observation": {"kind": "budgeted", "budget": 2},
        },
    ),
    ("periodic_delivery_all", {"delivery": {"kind": "periodic", "period": 2}}),
    (
        "periodic_delivery_periodic_observation",
        {
            "delivery": {"kind": "periodic", "period": 2},
            "observation": {"kind": "periodic", "period": 2},
        },
    ),
    (
        "periodic_delivery_budgeted_observation",
        {
            "delivery": {"kind": "periodic", "period": 2},
            "observation": {"kind": "budgeted", "budget": 2},
        },
    ),
)


class _SmokeAgent:
    """Small deterministic agent that records every selected arm and feedback item."""

    def __init__(self):
        self.actions = []
        self.updates = []
        self.selection_batch_sizes = []
        self.feedback_batches = []

    def select_arm(self, context):
        features = np.asarray(context.features, dtype=float)
        action = int(np.argmax(np.sum(features, axis=1)))
        assert 0 <= action < features.shape[0]
        self.actions.append(action)
        return action

    def select_arms(self, contexts):
        contexts = tuple(contexts)
        self.selection_batch_sizes.append(len(contexts))
        return tuple(self.select_arm(context) for context in contexts)

    def update(self, context, action, reward):
        self.updates.append((context, int(action), float(reward)))

    def update_batch(self, samples):
        samples = tuple(samples)
        self.feedback_batches.append(("update_batch", len(samples)))
        for context, action, reward in samples:
            self.update(context, action, reward)

    def update_interactions(self, interactions):
        interactions = tuple(interactions)
        self.feedback_batches.append(("update_interactions", len(interactions)))
        for interaction in interactions:
            self.update(interaction.context, interaction.action, interaction.result.reward)


class _CaptureTracker(BaseTracker):
    name = "capture"

    def __init__(self):
        self.events = []

    def on_step(self, step, ctx, action, result):
        self.events.append(
            {
                "step": int(step),
                "action": int(action),
                "reward": float(result.reward),
                "opt_reward": float(result.opt_reward),
                "info": dict(result.info),
            }
        )

    def get_results(self):
        return {"events": list(self.events)}

    def reset(self):
        self.events.clear()


class _TinyBanditLoader:
    n_arm = 3
    dim = 2

    def step(self):
        return (
            np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.8]]),
            np.array([0.1, 0.9, 0.4]),
        )


def _tiny_real_data() -> DataBundle:
    reward_matrix = np.array(
        [
            [0.1, 0.8, 0.3, 0.5],
            [0.6, 0.2, 0.9, 0.4],
        ]
    )
    interactions = np.array(
        [
            [user_id, item_id, reward_matrix[user_id, item_id]]
            for user_id in range(reward_matrix.shape[0])
            for item_id in range(reward_matrix.shape[1])
        ]
    )
    return DataBundle(
        user_features=np.array([[0.2, 0.4, 0.1], [0.5, 0.1, 0.3]]),
        item_features=np.array(
            [
                [0.1, 0.2, 0.3],
                [0.7, 0.2, 0.1],
                [0.2, 0.8, 0.4],
                [0.4, 0.3, 0.9],
            ]
        ),
        interactions=interactions,
        name="tiny_real_data",
        meta={"reward_matrix": reward_matrix},
    )


def _make_environment(name, feedback, monkeypatch):
    if name == "mab":
        return StochasticMABEnv(
            n_arms=3,
            dim=2,
            n_users=2,
            reward_distribution=feedback,
            arm_means=[0.2, 0.5, 0.8],
            noise_std=0.05,
            seed=11,
        )
    if name == "synthetic":
        return SyntheticLinearEnv(
            n_arms=3,
            dim=3,
            n_users=2,
            noise_std=0.0 if feedback == "noise_free" else 0.05,
            seed=11,
        )
    if name in {"clustering", "heterogeneous"}:
        kwargs = {
            "n_arms": 3,
            "dim": 3,
            "n_users": 2,
            "total_arms": 6,
            "feedback_type": feedback,
            "noise_model": "uniform",
            "noise_scale": 0.05,
            "seed": 11,
        }
        if feedback == "binary":
            kwargs.update(reward_model="generalized_linear", reward_link="sigmoid")
        if name == "clustering":
            return ClusteringBanditEnv(n_clusters=2, **kwargs)
        return HeterogeneousItemEnv(
            n_user_clusters=2,
            n_item_clusters=2,
            **kwargs,
        )
    if name == "real_data":
        kwargs = {
            "data": _tiny_real_data(),
            "n_arms": 3,
            "noise_std": 0.05,
            "seed": 11,
        }
        if feedback == "matrix":
            kwargs["feedback_type"] = "matrix"
        else:
            kwargs["reward_mode"] = feedback
        return RealDataEnv(**kwargs)
    if name == "bandit_dataset":
        monkeypatch.setattr(
            "bandit_docker_eval.envs.bandit_dataset.create_bandit_dataset",
            lambda *_args, **_kwargs: _TinyBanditLoader(),
        )
        reward_matrix = (
            np.array([[0.9, 0.2, 0.1], [0.1, 0.3, 0.8]])
            if feedback == "matrix"
            else None
        )
        return BanditDatasetEnv(
            dataset="tiny",
            n_users=2,
            reward_matrix=reward_matrix,
            seed=11,
        )
    raise AssertionError(f"unknown smoke environment: {name}")


def _trackers():
    capture = _CaptureTracker()
    return [RewardTracker(), RegretTracker(), TimeTracker(), capture], capture


def _assert_feedback_semantics(name, feedback, events):
    assert all(np.isfinite(event["reward"]) for event in events)
    assert all(np.isfinite(event["opt_reward"]) for event in events)

    if name == "mab":
        assert {event["info"]["reward_distribution"] for event in events} == {feedback}
        expected_type = {
            "bernoulli": "binary",
            "gaussian": "continuous_unclipped",
            "deterministic": "deterministic_unclipped",
        }[feedback]
        assert {event["info"]["feedback_type"] for event in events} == {expected_type}
    elif name in {"clustering", "heterogeneous", "real_data"}:
        assert {event["info"]["feedback_type"] for event in events} == {feedback}
    elif name == "bandit_dataset":
        assert {event["info"]["dataset"] for event in events} == {"tiny"}
        expected_type = "matrix" if feedback == "matrix" else "dataset"
        assert {event["info"]["feedback_type"] for event in events} == {expected_type}

    rewards = [event["reward"] for event in events]
    if feedback in {"binary", "bernoulli"}:
        assert set(rewards).issubset({0.0, 1.0})
    if feedback in {"deterministic", "continuous"} and name != "mab":
        assert all(0.0 <= reward <= 1.0 for reward in rewards)
    if name == "synthetic" and feedback == "noise_free":
        assert rewards == pytest.approx([event["info"]["expected_reward"] for event in events])


def test_environment_inventory_contains_six_concrete_builtins():
    assert tuple(ENV_TABLE) == (
        "mab",
        "synthetic",
        "clustering",
        "heterogeneous",
        "real_data",
        "bandit_dataset",
    )


@pytest.mark.parametrize(("name", "feedback"), SCALAR_CASES, ids=lambda value: str(value))
def test_every_environment_feedback_case_runs_scalar_selection_and_update(
    name,
    feedback,
    monkeypatch,
):
    env = _make_environment(name, feedback, monkeypatch)
    agent = _SmokeAgent()
    trackers, capture = _trackers()

    result = Evaluator(env, agent, trackers=trackers).run(4)

    assert len(agent.actions) == 4
    assert len(agent.updates) == 4
    assert len(capture.events) == 4
    assert len(result["reward"]["per_step_reward"]) == 4
    assert len(result["regret"]["per_step_regret"]) == 4
    assert result["time"]["total_seconds"] >= 0.0
    _assert_feedback_semantics(name, feedback, capture.events)


@pytest.mark.parametrize(("name", "feedback"), NATIVE_TASK_SET_CASES, ids=lambda value: str(value))
def test_every_native_environment_feedback_case_runs_batch_selection_and_feedback(
    name,
    feedback,
    monkeypatch,
):
    env = _make_environment(name, feedback, monkeypatch)
    agent = _SmokeAgent()
    trackers, capture = _trackers()

    result = TaskSetEvaluator(
        env,
        agent,
        AllTasks(n_tasks=2),
        trackers=trackers,
        require_native_batch=True,
    ).run(2)

    meta = result["task_set_meta"]
    assert meta["execution_path"] == "native_batch"
    assert meta["selection_api"] == "select_arms"
    assert meta["feedback_api"] == "update_interactions"
    assert meta["total_interactions"] == 4
    assert agent.selection_batch_sizes == [2, 2]
    assert agent.feedback_batches == [("update_interactions", 2)] * 2
    assert len(agent.actions) == len(agent.updates) == len(capture.events) == 4
    _assert_feedback_semantics(name, feedback, capture.events)


@pytest.mark.parametrize(("name", "feedback"), ROUND_ENV_CASES, ids=lambda value: str(value))
@pytest.mark.parametrize(
    ("policy_name", "feedback_policy"),
    ROUND_FEEDBACK_POLICIES,
    ids=[item[0] for item in ROUND_FEEDBACK_POLICIES],
)
def test_multi_arrival_environments_run_every_round_feedback_policy(
    name,
    feedback,
    policy_name,
    feedback_policy,
    monkeypatch,
):
    env = _make_environment(name, feedback, monkeypatch)
    agent = _SmokeAgent()
    trackers, capture = _trackers()

    result = RoundEvaluator(
        env,
        agent,
        BernoulliUniform(n_users=2, p=1.0, seed=11),
        trackers=trackers,
        feedback_policy=feedback_policy,
    ).run(3)

    meta = result["round_meta"]
    assert meta["total_steps"] == 6
    assert meta["participants_per_round"] == [2, 2, 2]
    assert meta["feedback_observed"] + meta["feedback_unobserved"] == 6
    assert meta["feedback_released"] + meta["feedback_pending_end"] == meta["feedback_observed"]
    assert len(agent.actions) == len(capture.events) == 6
    assert len(agent.updates) == meta["feedback_released"]
    _assert_feedback_semantics(name, feedback, capture.events)

    expected = {
        "round_end_all": (6, 6, 0),
        "round_end_periodic_observation": (2, 2, 0),
        "round_end_budgeted_observation": (2, 2, 0),
        "periodic_delivery_all": (6, 4, 2),
        "periodic_delivery_periodic_observation": (2, 2, 0),
        "periodic_delivery_budgeted_observation": (2, 2, 0),
    }[policy_name]
    assert (
        meta["feedback_observed"],
        meta["feedback_released"],
        meta["feedback_pending_end"],
    ) == expected


def test_evaluation_result_can_be_saved_and_loaded_as_json(tmp_path):
    env = StochasticMABEnv(
        n_arms=3,
        reward_distribution="deterministic",
        arm_means=[0.2, 0.5, 0.8],
        seed=11,
    )
    agent = _SmokeAgent()
    trackers, _ = _trackers()
    metrics = Evaluator(env, agent, trackers=trackers).run(3)
    report = {
        "meta": {"environment": "mab", "feedback": "deterministic"},
        "selected_actions": np.asarray(agent.actions, dtype=np.int64),
        "results": metrics,
    }
    path = tmp_path / "nested" / "simple_case_report.json"

    DockerBenchmark().save_report(report, str(path))
    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert loaded["meta"] == report["meta"]
    assert loaded["selected_actions"] == agent.actions
    assert loaded["results"]["reward"] == metrics["reward"]
    assert loaded["results"]["capture"] == metrics["capture"]
