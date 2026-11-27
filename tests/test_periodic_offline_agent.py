from __future__ import annotations

import numpy as np
import pytest

from bandit_lib.agents import AGENT_TABLE
from bandit_lib.agents.periodic_offline import PeriodicOfflineRouteAgent
from bandit_lib.core.types import ArmContext
from bandit_lib.dashboard.app import AGENT_CATEGORIES, _get_agent_tunables, app


def _context(task_id=7, item_indices=(10, 20)) -> ArmContext:
    return ArmContext(
        features=np.eye(len(item_indices), dtype=float),
        task_id=task_id,
        meta={"item_indices": list(item_indices)},
    )


def test_periodic_offline_publishes_only_at_refit_boundaries() -> None:
    agent = PeriodicOfflineRouteAgent(n_arms=2, dim=2, update_interval=2, seed=3)
    ctx = _context()

    agent.update(ctx, 0, 0.2)
    assert agent.routing_table == {}
    assert agent.get_diagnostics()["offline_refits"] == 0

    agent.update(ctx, 1, 0.8)
    assert agent.routing_table == {(7, 10): 0.2, (7, 20): 0.8}
    assert agent.select_arm(ctx) == 1

    # New observations remain staged until the next boundary.
    agent.update(ctx, 0, 2.0)
    assert agent.routing_table[(7, 10)] == pytest.approx(0.2)
    assert agent.select_arm(ctx) == 1

    agent.update(ctx, 0, 2.0)
    assert agent.routing_table[(7, 10)] == pytest.approx(1.4)
    assert agent.select_arm(ctx) == 0


def test_periodic_offline_falls_back_to_published_item_means_for_new_tasks() -> None:
    agent = PeriodicOfflineRouteAgent(n_arms=2, dim=2, update_interval=2, seed=5)
    trained = _context(task_id="known")
    agent.update_batch(((trained, 0, 0.1), (trained, 1, 0.9)))

    unseen_task = _context(task_id="new")
    assert agent.select_arm(unseen_task) == 1


def test_periodic_offline_treats_a_released_batch_as_one_atomic_refit() -> None:
    agent = PeriodicOfflineRouteAgent(n_arms=2, dim=2, update_interval=3, seed=0)
    ctx = _context()
    agent.update_batch((ctx, index % 2, float(index)) for index in range(4))

    diagnostics = agent.get_diagnostics()
    assert diagnostics["feedback_seen"] == 4
    assert diagnostics["offline_refits"] == 1
    assert diagnostics["last_refit_at"] == 4
    assert diagnostics["staged_feedback"] == 0

    agent.update(ctx, 0, 4.0)
    assert agent.get_diagnostics()["offline_refits"] == 1
    agent.update(ctx, 1, 5.0)
    assert agent.get_diagnostics()["offline_refits"] == 2
    assert agent.get_diagnostics()["last_refit_at"] == 6


def test_periodic_offline_reset_restores_prior_and_seeded_tie_breaking() -> None:
    agent = PeriodicOfflineRouteAgent(
        n_arms=2,
        dim=2,
        update_interval=4,
        prior_reward=0.25,
        seed=11,
    )
    ctx = _context()
    first = [agent.select_arm(ctx) for _ in range(6)]
    agent.update(ctx, 0, 1.0)
    agent.reset()

    assert [agent.select_arm(ctx) for _ in range(6)] == first
    diagnostics = agent.get_diagnostics()
    assert diagnostics["feedback_seen"] == 0
    assert diagnostics["deployed_global_mean"] == pytest.approx(0.25)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_periodic_offline_rejects_invalid_update_intervals(value) -> None:
    expected = TypeError if isinstance(value, (bool, float)) else ValueError
    with pytest.raises(expected):
        PeriodicOfflineRouteAgent(n_arms=2, dim=2, update_interval=value)


def test_periodic_offline_validates_item_alignment_and_public_registration() -> None:
    agent = PeriodicOfflineRouteAgent(n_arms=2, dim=2)
    bad = ArmContext(features=np.eye(2), task_id=0, meta={"item_indices": [10]})
    with pytest.raises(ValueError, match="align"):
        agent.select_arm(bad)

    assert AGENT_TABLE["periodic_offline"] is PeriodicOfflineRouteAgent
    assert AGENT_CATEGORIES["periodic_offline"] == "offline"
    assert _get_agent_tunables("periodic_offline") == {
        "update_interval": 100,
        "prior_reward": 0.0,
    }

    web_meta = app.test_client().get("/api/meta").get_json()
    assert web_meta["agents"]["periodic_offline"] == {
        "category": "offline",
        "params": {"update_interval": 100, "prior_reward": 0.0},
    }


def test_periodic_offline_uses_unique_ids_for_interaction_scoped_candidates() -> None:
    agent = PeriodicOfflineRouteAgent(n_arms=2, dim=2, update_interval=1, seed=0)
    fresh = ArmContext(
        features=np.eye(2),
        task_id=7,
        meta={
            "item_indices": [0, 1],
            "candidate_ids": ["fresh:0:0", "fresh:0:1"],
            "candidate_scope": "interaction",
        },
    )
    agent.update(fresh, 1, 0.8)
    assert agent.routing_table == {(7, "fresh:0:1"): 0.8}

    missing_ids = ArmContext(
        features=np.eye(2),
        task_id=7,
        meta={"item_indices": [0, 1], "candidate_scope": "interaction"},
    )
    with pytest.raises(ValueError, match="unique candidate_ids"):
        agent.select_arm(missing_ids)
