import json

import numpy as np
import pytest

from bandit_docker_eval import (
    ArmContext,
    BenchmarkConfig,
    Decision,
    InMemoryLoggedBanditStream,
    ItemCandidateLoggedBanditStream,
    LoggedBanditEvent,
    LoggedStreamSpec,
    NonStationaryReplayConfig,
    ReplayEvaluationConfig,
    ReplayEvaluator,
    register_agent,
    register_dataset,
    run_evaluation,
    unregister_agent,
    unregister_dataset,
)
from bandit_docker_eval.core.seeding import derive_component_seed
from bandit_docker_eval.data.loaders import DataBundle, load_preprocessed


class SequenceAgent:
    def __init__(self, actions):
        self.actions = list(actions)
        self.index = 0
        self.updates = []

    def select_arm(self, context):
        action = self.actions[self.index]
        self.index += 1
        return action

    def update(self, context, action, reward):
        self.updates.append((action, reward))


def _event(
    event_id,
    *,
    logged_action,
    reward,
    propensity=None,
    behavior=None,
    estimates=None,
    timestamp=None,
):
    return LoggedBanditEvent(
        context=ArmContext(
            features=np.array([[1.0, 0.0], [0.0, 1.0]]),
            user_id=event_id % 2,
            meta={"event": event_id},
        ),
        logged_action=logged_action,
        reward=reward,
        propensity=propensity,
        behavior_probabilities=behavior,
        reward_estimates=estimates,
        timestamp=timestamp,
        event_id=event_id,
    )


def test_replay_ips_snips_dm_dr_and_matched_feedback_are_exact():
    events = [
        _event(
            0,
            logged_action=0,
            reward=1.0,
            propensity=0.5,
            behavior=[0.5, 0.5],
            estimates=[0.5, 0.0],
            timestamp=1,
        ),
        _event(
            1,
            logged_action=0,
            reward=2.0,
            propensity=0.25,
            behavior=[0.25, 0.75],
            estimates=[1.0, 1.5],
            timestamp=2,
        ),
        _event(
            2,
            logged_action=1,
            reward=3.0,
            propensity=0.5,
            behavior=[0.5, 0.5],
            estimates=[2.5, 2.0],
            timestamp=3,
        ),
        _event(
            3,
            logged_action=1,
            reward=4.0,
            propensity=0.25,
            behavior=[0.75, 0.25],
            estimates=[3.0, 3.5],
            timestamp=4,
        ),
    ]
    source = InMemoryLoggedBanditStream(events)
    agent = SequenceAgent([0, 1, 0, 1])
    config = ReplayEvaluationConfig(
        estimators=("replay", "ips", "snips", "dm", "dr"),
        primary_estimator="snips",
        nonstationary=NonStationaryReplayConfig(
            enabled=True,
            window_size=2,
            half_life=2,
            require_timestamps=True,
        ),
    )

    raw = ReplayEvaluator(source=source, agent=agent, config=config).run()
    result = raw["off_policy"]

    assert raw["protocol_stream"]["n_interactions"] == 4
    assert raw["protocol_stream"]["combined_sha256"].startswith("sha256:")
    assert result["matched_events"] == 2
    assert result["updates"] == 2
    assert result["match_rate"] == pytest.approx(0.5)
    assert agent.updates == [(0, 1.0), (1, 4.0)]
    assert result["estimators"]["replay"]["value"] == pytest.approx(2.5)
    assert result["estimators"]["ips"]["value"] == pytest.approx(4.5)
    assert result["estimators"]["snips"]["value"] == pytest.approx(3.0)
    assert result["estimators"]["dm"]["value"] == pytest.approx(2.0)
    assert result["estimators"]["dr"]["value"] == pytest.approx(2.75)
    assert result["importance_weights"]["effective_sample_size"] == pytest.approx(1.8)
    assert result["support"]["check"] == "full_action_distribution"
    assert result["support"]["violations"] == 0
    assert result["nonstationary"]["enabled"] is True
    assert [window["primary_value"] for window in result["nonstationary"]["windows"]] == [
        pytest.approx(1.0),
        pytest.approx(4.0),
    ]
    assert "recency_weighted" in result["nonstationary"]


def test_default_replay_accepts_missing_propensity_but_ips_does_not():
    source = InMemoryLoggedBanditStream(
        [_event(0, logged_action=0, reward=1.0), _event(1, logged_action=1, reward=2.0)]
    )
    result = ReplayEvaluator(
        source=source,
        agent=SequenceAgent([0, 1]),
    ).run()["off_policy"]
    assert result["primary_value"] == pytest.approx(1.5)

    with pytest.raises(ValueError, match="propensity on every"):
        ReplayEvaluator(
            source=source,
            agent=SequenceAgent([0, 1]),
            config=ReplayEvaluationConfig(
                estimators=("ips",),
                primary_estimator="ips",
            ),
        ).run()


def test_weight_clipping_is_reported_separately_from_raw_ips():
    source = InMemoryLoggedBanditStream(
        [
            _event(
                0,
                logged_action=0,
                reward=1.0,
                propensity=0.01,
                behavior=[0.01, 0.99],
            )
        ]
    )
    result = ReplayEvaluator(
        source=source,
        agent=SequenceAgent([0]),
        config=ReplayEvaluationConfig(
            estimators=("ips",),
            primary_estimator="ips",
            weight_clip=10,
        ),
    ).run()["off_policy"]
    assert result["estimators"]["ips"]["value"] == pytest.approx(100.0)
    assert result["clipped_estimators"]["estimates"]["ips"][
        "value"
    ] == pytest.approx(10.0)
    assert result["clipping"]["events_clipped"] == 1
    assert result["clipping"]["removed_weight_mass"] == pytest.approx(90.0)


def test_strict_full_support_check_rejects_target_mass_on_unsupported_action():
    source = InMemoryLoggedBanditStream(
        [
            _event(
                0,
                logged_action=0,
                reward=1.0,
                propensity=1.0,
                behavior=[1.0, 0.0],
            )
        ]
    )
    with pytest.raises(ValueError, match="outside logging-policy support"):
        ReplayEvaluator(source=source, agent=SequenceAgent([1])).run()


def test_stochastic_probability_api_scores_logged_action_without_releasing_feedback():
    class StochasticAgent:
        def __init__(self):
            self.updates = 0

        def action_probabilities(self, context):
            return np.array([0.25, 0.75])

        def select_arm(self, context):
            return 1

        def update(self, context, action, reward):
            self.updates += 1

    source = InMemoryLoggedBanditStream(
        [
            _event(
                0,
                logged_action=0,
                reward=2.0,
                propensity=0.5,
                behavior=[0.5, 0.5],
            )
        ]
    )
    agent = StochasticAgent()
    result = ReplayEvaluator(
        source=source,
        agent=agent,
        config=ReplayEvaluationConfig(
            estimators=("ips",),
            primary_estimator="ips",
        ),
    ).run()["off_policy"]
    assert result["primary_value"] == pytest.approx(1.0)
    assert result["matched_events"] == 0
    assert result["updates"] == 0
    assert agent.updates == 0
    assert result["policy"]["probability_api"] == [
        "action_probabilities+select_arm"
    ]


def test_decision_protocol_is_the_primary_replay_probability_api():
    class DecisionAgent:
        def select_decision(self, context):
            return Decision(action=1, probabilities=np.array([0.2, 0.8]))

        def update(self, context, action, reward):
            pass

    source = InMemoryLoggedBanditStream(
        [
            _event(
                0,
                logged_action=0,
                reward=2.0,
                propensity=0.5,
                behavior=[0.5, 0.5],
            )
        ]
    )
    result = ReplayEvaluator(
        source=source,
        agent=DecisionAgent(),
        config=ReplayEvaluationConfig(
            estimators=("ips",),
            primary_estimator="ips",
        ),
    ).run()["off_policy"]

    assert result["primary_value"] == pytest.approx(0.8)
    assert result["policy"]["probability_api"] == ["select_decision"]


def test_context_mutation_cannot_change_replayed_source():
    event = _event(0, logged_action=0, reward=1.0)
    source = InMemoryLoggedBanditStream([event])

    class MutatingAgent:
        def select_arm(self, context):
            context.features.fill(np.nan)
            context.meta["event"] = "changed"
            return 0

        def update(self, context, action, reward):
            pass

    ReplayEvaluator(source=source, agent=MutatingAgent()).run()
    replayed = next(source.iter_events())
    assert np.all(np.isfinite(replayed.context.features))
    assert replayed.context.meta["event"] == 0


def test_timestamp_validation_preserves_causal_stream_order():
    source = InMemoryLoggedBanditStream(
        [
            _event(0, logged_action=0, reward=1.0, timestamp=2),
            _event(1, logged_action=0, reward=1.0, timestamp=1),
        ]
    )
    with pytest.raises(ValueError, match="non-decreasing timestamp"):
        ReplayEvaluator(source=source, agent=SequenceAgent([0, 0])).run()


def test_stream_event_count_and_integer_horizon_are_validated():
    event = _event(0, logged_action=0, reward=1.0)

    class ShortStream:
        spec = LoggedStreamSpec(dim=2, max_n_actions=2, n_events=2)

        def iter_events(self):
            yield event

        def describe(self):
            return {"name": "short"}

    evaluator = ReplayEvaluator(source=ShortStream(), agent=SequenceAgent([0]))
    with pytest.raises(TypeError, match="integer"):
        evaluator.run(1.5)
    with pytest.raises(ValueError, match="event count disagrees"):
        evaluator.run()


def test_item_candidate_stream_maps_global_logged_items_and_variable_sets():
    source = ItemCandidateLoggedBanditStream.from_logged_item_ids(
        item_features=np.eye(4),
        candidate_item_ids=[[2, 0], [3, 1, 2]],
        logged_item_ids=[0, 3],
        rewards=[1.0, 2.0],
        propensities=[0.5, 0.25],
        user_ids=[3, 4],
    )
    events = list(source.iter_events())
    assert source.spec.max_n_actions == 3
    assert source.spec.dim == 4
    assert [event.logged_action for event in events] == [1, 0]
    assert events[1].context.meta["item_indices"] == [3, 1, 2]
    assert events[0].context.task_id == 3

    with pytest.raises(TypeError, match="integer values"):
        ItemCandidateLoggedBanditStream(
            item_features=np.eye(3),
            candidate_item_ids=[[0, 1]],
            logged_actions=[0.5],
            rewards=[1.0],
        )


def test_preprocessed_loader_detects_true_logged_bandit_arrays(tmp_path):
    np.save(tmp_path / "user_features.npy", np.eye(2))
    np.save(tmp_path / "item_features.npy", np.eye(3, 2))
    np.save(tmp_path / "interactions.npy", np.empty((0, 3)))
    np.save(tmp_path / "logged_candidate_items.npy", np.array([[0, 1], [1, 2]]))
    np.save(tmp_path / "logged_actions.npy", np.array([0, 1]))
    np.save(tmp_path / "logged_rewards.npy", np.array([1.0, 0.0]))
    np.save(tmp_path / "logged_propensities.npy", np.array([0.5, 0.25]))
    np.save(tmp_path / "logged_user_ids.npy", np.array([0, 1]))
    np.save(tmp_path / "logged_timestamps.npy", np.array([10.0, 20.0]))
    (tmp_path / "meta.json").write_text(json.dumps({"dataset": "logged_tiny"}))

    bundle = load_preprocessed(str(tmp_path))
    assert bundle.logged_feedback is not None
    assert bundle.logged_feedback.spec.has_propensities is True
    events = list(bundle.logged_feedback.iter_events())
    assert [event.timestamp for event in events] == [10.0, 20.0]


def test_config_round_trip_keeps_replay_and_nonstationary_disabled_by_default():
    config = BenchmarkConfig.from_dict(
        {
            "datasets": {"logged": {}},
            "agents": {"policy": {}},
            "evaluation": {
                "mode": "replay",
                "replay": {
                    "estimators": ["replay", "ips", "snips"],
                    "primary_estimator": "snips",
                    "weight_clip": 20,
                },
            },
            "docker": {"enabled": False},
        }
    )
    assert config.perspectives == ["off_policy", "efficiency"]
    assert config.replay.nonstationary.enabled is False
    round_trip = BenchmarkConfig.from_dict(config.to_dict())
    assert round_trip.mode == "replay"
    assert round_trip.replay == config.replay


def test_runtime_replay_aggregates_seed_values_and_ranks_agents():
    class FirstActionAgent:
        constructed = []

        def __init__(self, n_arms, dim, seed=None):
            self.__class__.constructed.append((n_arms, dim, seed))

        def select_arm(self, context):
            return 0

        def update(self, context, action, reward):
            pass

    def logged_dataset(**kwargs):
        events = [
            _event(0, logged_action=0, reward=1.0, timestamp=1),
            _event(1, logged_action=0, reward=3.0, timestamp=2),
        ]
        return DataBundle(
            user_features=np.ones((2, 2)),
            item_features=np.eye(2),
            interactions=np.empty((0, 3)),
            name="logged_runtime",
            logged_feedback=InMemoryLoggedBanditStream(events, name="runtime"),
        )

    register_agent("first_logged_action", FirstActionAgent)
    register_dataset("logged_runtime", logged_dataset)
    try:
        report = run_evaluation(
            dataset="logged_runtime",
            agents=["first_logged_action"],
            n_steps=10,
            n_runs=2,
            seeds=[7, 9],
            n_arms=10,
            perspectives=["off_policy", "efficiency"],
            mode="replay",
            log_to_stderr=False,
        )
    finally:
        unregister_dataset("logged_runtime")
        unregister_agent("first_logged_action")

    result = report["results"]["first_logged_action"]
    assert result["off_policy"]["primary_value"]["mean"] == pytest.approx(2.0)
    assert result["off_policy"]["diagnostics"]["n_events"]["mean"] == 2
    assert report["rankings"]["off_policy"][0]["agent"] == "first_logged_action"
    assert report["meta"]["environment"]["name"] == "logged_feedback_stream"
    assert FirstActionAgent.constructed[-2:] == [
        (2, 2, derive_component_seed(7, "agent")),
        (2, 2, derive_component_seed(9, "agent")),
    ]


def test_legacy_triplets_are_opt_in_and_report_exploratory_validity():
    class FirstAgent:
        def __init__(self, n_arms, dim):
            pass

        def select_arm(self, context):
            return 0

        def update(self, context, action, reward):
            pass

    def ratings_dataset(**kwargs):
        return DataBundle(
            user_features=np.ones((1, 2)),
            item_features=np.eye(3, 2),
            interactions=np.array([[0, 1, 5.0], [0, 2, 3.0]]),
            name="ratings_only",
        )

    register_agent("legacy_first", FirstAgent)
    register_dataset("ratings_only", ratings_dataset)
    try:
        rejected = run_evaluation(
            dataset="ratings_only",
            agents=["legacy_first"],
            n_steps=2,
            n_runs=1,
            n_arms=2,
            mode="replay",
            log_to_stderr=False,
        )
        assert rejected["meta"]["failed_runs"]["legacy_first"] == 1
        assert "allow_legacy_triplets" in rejected["failures"]["legacy_first"][0][
            "error"
        ]

        report = run_evaluation(
            dataset="ratings_only",
            agents=["legacy_first"],
            n_steps=2,
            n_runs=1,
            n_arms=2,
            mode="replay",
            replay_config={"allow_legacy_triplets": True},
            log_to_stderr=False,
        )
    finally:
        unregister_dataset("ratings_only")
        unregister_agent("legacy_first")

    source = report["results"]["legacy_first"]["off_policy"]["source"]
    assert source["validity"] == "exploratory_only"
    assert source["logging_policy"] == "unknown"
