"""Checkpoint-only regret/reward recording gives the same curves in O(points) memory."""

import numpy as np
import pytest

from bandit_lib.core.tracker import RegretTracker, RewardTracker, checkpoint_rounds
from bandit_lib.experiment.config import AgentSpec, EnvSpec, ExperimentConfig
from bandit_lib.experiment.runner import _execute_run


def test_checkpoint_rounds_linear_and_log():
    assert checkpoint_rounds(100, 4).tolist() == [25, 50, 75, 100]
    log = checkpoint_rounds(10**6, 7, "log")
    assert log[0] == 1 and log[-1] == 10**6 and np.all(np.diff(log) > 0)
    assert checkpoint_rounds(3, 10).tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        checkpoint_rounds(10, 3, "cubic")


def _config(**extra):
    return ExperimentConfig(
        agents=[AgentSpec("club")],
        env=EnvSpec("clustering", params={"n_users": 8, "n_clusters": 2}, n_arms=6, dim=4),
        n_steps=500,
        metrics=["regret", "reward"],
        verbose=False,
        plot=False,
        **extra,
    )


@pytest.mark.parametrize("spacing", ["linear", "log"])
def test_compact_run_matches_full_run(spacing):
    full = _execute_run(_config(), AgentSpec("club"), 4)
    compact = _execute_run(
        _config(record_checkpoints=20, checkpoint_spacing=spacing), AgentSpec("club"), 4
    )
    assert full.success and compact.success
    for key in ("regret", "reward"):
        series = np.asarray(full.metrics[key][f"per_step_{key}"])
        record = compact.metrics[key]
        assert f"per_step_{key}" not in record
        rounds = np.asarray(record["curve_rounds"])
        assert rounds[-1] == 500
        expected = np.cumsum(series)[rounds - 1]
        assert np.array_equal(np.asarray(record[f"curve_cumulative_{key}"]), expected)
        assert record[f"cumulative_{key}"] == pytest.approx(full.metrics[key][f"cumulative_{key}"],
                                                         rel=1e-12)


def test_compact_tracker_keeps_no_per_step_list():
    class Result:
        def __init__(self, r):
            self.reward = r
            self.opt_reward = 1.0
            self.expected_reward = r
            self.expected_rewards = None

    tracker = RewardTracker(checkpoints=[10, 20])
    for step in range(25):
        tracker.on_step(step, None, 0, Result(1.0))
    out = tracker.get_results()
    assert tracker._per_step == []
    assert out["curve_rounds"] == [10, 20, 25]
    assert out["curve_cumulative_reward"] == [10.0, 20.0, 25.0]
    assert RegretTracker(checkpoints=[5]).get_results()["curve_rounds"] == []
