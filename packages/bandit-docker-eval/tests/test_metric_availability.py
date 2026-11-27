"""Regression tests for perspective applicability and finite aggregation."""

from types import SimpleNamespace

import numpy as np
import pytest

from bandit_docker_eval.core.tracker import RegretTracker
from bandit_docker_eval.docker_runner import DockerBenchmark
from bandit_docker_eval.metrics.evaluator import Evaluator
from bandit_docker_eval.metrics.perspectives import (
    ColdStartTracker,
    NormalizedRegretTracker,
    RankingTracker,
    compute_perspectives,
    create_perspective_trackers,
)
from bandit_docker_eval.runtime import _average_perspective


def _step(
    reward,
    opt_reward=1.0,
    *,
    feedback_type=None,
    mean_arm_reward=None,
    mean_reward=None,
):
    info = {}
    if feedback_type is not None:
        info["feedback_type"] = feedback_type
    if mean_arm_reward is not None:
        info["mean_arm_reward"] = mean_arm_reward
    if mean_reward is not None:
        info["mean_reward"] = mean_reward
    return SimpleNamespace(reward=reward, opt_reward=opt_reward, opt_action=0, info=info)


def test_average_perspective_filters_nonfinite_values_and_reports_coverage():
    result = _average_perspective(
        [
            {"final_accuracy": float("nan")},
            {"final_accuracy": 0.75},
            {"final_accuracy": None},
        ]
    )

    assert result["final_accuracy"] == {
        "available": True,
        "available_runs": 1,
        "requested_runs": 3,
        "mean": pytest.approx(0.75),
        "std": pytest.approx(0.0),
    }


def test_average_perspective_marks_all_unavailable_instead_of_emitting_nan():
    result = _average_perspective(
        [
            {
                "ctr": None,
                "ctr_unavailable_reason": "requires_explicit_binary_feedback",
            },
            {"ctr": float("nan")},
        ]
    )["ctr"]

    assert result["available"] is False
    assert result["available_runs"] == 0
    assert result["mean"] is None
    assert result["std"] is None
    assert result["unavailable_reason"] == "requires_explicit_binary_feedback"


def test_cluster_tracker_is_only_created_for_cluster_capable_agents():
    labels = np.array([0, 1])
    ordinary = create_perspective_trackers(
        ["cluster_accuracy"], true_labels=labels, agent=object()
    )
    assert ordinary == []

    class ClusterAgent:
        def get_cluster_labels(self):
            return labels

    capable = create_perspective_trackers(
        ["cluster_accuracy", "cluster_accuracy"],
        true_labels=labels,
        agent=ClusterAgent(),
    )
    assert [tracker.name for tracker in capable] == ["cluster_accuracy"]

    unavailable = compute_perspectives({}, ["cluster_accuracy"])["cluster_accuracy"]
    assert unavailable["final_accuracy"] is None
    assert unavailable["final_accuracy_unavailable_reason"] == "cluster_labels_unavailable"


def test_duplicate_regret_perspective_creates_one_nrr_tracker():
    trackers = create_perspective_trackers(["regret", "regret"])
    assert [tracker.name for tracker in trackers] == ["normalized_regret"]


def test_ctr_requires_binary_feedback_but_positive_reward_rate_is_general():
    binary = RankingTracker()
    binary.on_step(1, None, 0, _step(1.0, feedback_type="binary"))
    binary.on_step(2, None, 0, _step(0.0, feedback_type="binary"))
    assert binary.get_results()["ctr"] == pytest.approx(0.5)

    continuous = RankingTracker()
    continuous.on_step(1, None, 0, _step(0.3, feedback_type="continuous"))
    result = continuous.get_results()
    assert result["positive_reward_rate"] == pytest.approx(1.0)
    assert result["ctr"] is None
    assert result["ctr_unavailable_reason"] == "requires_explicit_binary_feedback"


def test_ndcg_at_one_is_unavailable_for_negative_rewards():
    tracker = RankingTracker()
    tracker.on_step(1, None, 0, _step(-0.2, opt_reward=0.5, feedback_type="continuous_unclipped"))

    result = tracker.get_results()
    assert result["ndcg_at_1"] is None
    assert result["ndcg_at_1_unavailable_reason"] == "requires_nonnegative_rewards"


def test_nrr_requires_exact_mean_arm_reward():
    missing = NormalizedRegretTracker()
    missing.on_step(1, None, 0, _step(0.5))
    result = missing.get_results()
    assert result["normalized_regret_ratio"] is None
    assert result["normalized_regret_ratio_unavailable_reason"] == "mean_arm_reward_unavailable"

    exact = NormalizedRegretTracker()
    exact.on_step(1, None, 0, _step(0.5, mean_arm_reward=0.25))
    assert exact.get_results()["normalized_regret_ratio"] == pytest.approx(2 / 3)


def test_regret_metrics_use_selected_mean_instead_of_sampled_binary_outcome():
    step = _step(0.0, opt_reward=0.8, mean_reward=0.2, mean_arm_reward=0.35)

    regret = RegretTracker()
    regret.on_step(1, None, 0, step)
    assert regret.get_results()["cumulative_regret"] == pytest.approx(0.6)

    normalized = NormalizedRegretTracker()
    normalized.on_step(1, None, 0, step)
    assert normalized.get_results()["normalized_regret_ratio"] == pytest.approx(4 / 3)

    cold_start = ColdStartTracker(cold_steps=1)
    cold_start.on_step(1, None, 0, step)
    assert cold_start.get_results()["cold_start_regret"] == pytest.approx(0.6)


def test_evaluator_rejects_steps_without_oracle_reward():
    with pytest.raises(ValueError, match="must provide opt_reward or optimal_reward"):
        Evaluator._normalize_step(SimpleNamespace(reward=0.4))


def test_docker_runner_default_perspectives_match_entrypoint():
    assert DockerBenchmark().perspectives == ["reward", "regret", "efficiency", "ranking"]
