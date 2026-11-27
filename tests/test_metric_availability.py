"""Regression tests for top-level metric applicability and pseudo-regret."""

from types import SimpleNamespace

import numpy as np
import pytest

from bandit_lib.core.tracker import ClusterAccuracyTracker, RegretTracker
from bandit_lib.evaluation.perspectives import (
    ColdStartTracker,
    NormalizedRegretTracker,
    RankingTracker,
    compute_perspectives,
    create_perspective_trackers,
)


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


def test_cluster_metric_is_optional_and_never_uses_nan_as_missing_value():
    tracker = ClusterAccuracyTracker(np.array([0, 1]))
    result = tracker.get_results()
    assert result["final_accuracy"] is None
    assert result["unavailable_reason"] == "no_valid_cluster_labels_observed"

    unavailable = compute_perspectives({}, ["cluster_accuracy"])["cluster_accuracy"]
    assert unavailable["final_accuracy"] is None
    assert unavailable["final_accuracy_unavailable_reason"] == "cluster_labels_unavailable"


def test_cluster_tracker_requires_cluster_capable_agent_and_deduplicates():
    labels = np.array([0, 1])
    assert create_perspective_trackers(
        ["cluster_accuracy"], true_labels=labels, agent=object()
    ) == []

    class ClusterAgent:
        def get_cluster_labels(self):
            return labels

    trackers = create_perspective_trackers(
        ["cluster_accuracy", "cluster_accuracy"],
        true_labels=labels,
        agent=ClusterAgent(),
    )
    assert [tracker.name for tracker in trackers] == ["cluster_accuracy"]


def test_duplicate_regret_perspective_creates_one_nrr_tracker():
    trackers = create_perspective_trackers(["regret", "regret"])
    assert [tracker.name for tracker in trackers] == ["normalized_regret"]


def test_ctr_requires_explicit_binary_feedback():
    binary = RankingTracker()
    binary.on_step(1, None, 0, _step(1.0, feedback_type="binary"))
    binary.on_step(2, None, 0, _step(0.0, feedback_type="binary"))
    assert binary.get_results()["ctr"] == pytest.approx(0.5)

    continuous = RankingTracker()
    continuous.on_step(1, None, 0, _step(0.3, feedback_type="continuous"))
    result = continuous.get_results()
    assert result["positive_reward_rate"] == pytest.approx(1.0)
    assert result["ctr"] is None


def test_regret_metrics_use_selected_mean_not_sampled_binary_outcome():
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


def test_nrr_is_unavailable_without_exact_random_policy_baseline():
    tracker = NormalizedRegretTracker()
    tracker.on_step(1, None, 0, _step(0.5))
    result = tracker.get_results()
    assert result["normalized_regret_ratio"] is None
    assert result["normalized_regret_ratio_unavailable_reason"] == "mean_arm_reward_unavailable"
