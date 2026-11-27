from __future__ import annotations

import copy

import numpy as np

from bandit_docker_eval.arena import attach_arena_metadata
from bandit_docker_eval.core.protocol import (
    ProtocolStreamDigest,
    describe_environment_protocol,
    normalize_evaluation_spec,
    summarize_paired_streams,
)
from bandit_docker_eval.core.tracker import ProtocolStreamTracker
from bandit_docker_eval.core.types import ArmContext
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.envs.bandit_dataset import BanditDatasetEnv
from bandit_docker_eval.envs.clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from bandit_docker_eval.envs.mab import StochasticMABEnv
from bandit_docker_eval.envs.real_data import RealDataEnv
from bandit_docker_eval.envs.synthetic import SyntheticLinearEnv
from bandit_docker_eval.metrics.evaluator import Evaluator
from bandit_docker_eval.runtime import run_evaluation, run_single_evaluation


def _real_bundle() -> DataBundle:
    reward_matrix = np.array(
        [
            [0.2, 0.7, 0.4],
            [0.8, 0.1, 0.6],
        ],
        dtype=float,
    )
    interactions = np.array(
        [
            [user_id, item_id, reward_matrix[user_id, item_id]]
            for user_id in range(2)
            for item_id in range(3)
        ],
        dtype=float,
    )
    return DataBundle(
        user_features=np.array([[0.8, 0.2], [0.1, 0.9]], dtype=float),
        item_features=np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4]], dtype=float),
        interactions=interactions,
        name="real_latent_fixture",
        meta={
            "reward_matrix": reward_matrix,
            "user_cluster_ids": np.array([0, 1], dtype=np.int64),
            "centres": np.array([[0.8, 0.2], [0.1, 0.9]], dtype=float),
        },
    )


def test_protocol_stream_digest_is_stable_and_detects_candidate_changes():
    first = ArmContext(
        features=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        user_id=3,
        meta={"item_indices": [4, 9]},
    )
    second = ArmContext(
        features=np.array([[0.5, 0.5], [0.2, 0.8]], dtype=np.float64),
        user_id=1,
        meta={"candidate_ids": ["fresh:0", "fresh:1"]},
    )

    left = ProtocolStreamDigest()
    right = ProtocolStreamDigest()
    changed = ProtocolStreamDigest()
    for digest in (left, right, changed):
        digest.observe(first)
    left.observe(second)
    right.observe(second)
    changed.observe(
        ArmContext(
            features=second.features + np.array([[0.0, 0.0], [0.0, 0.01]]),
            user_id=second.user_id,
            meta=second.meta,
        )
    )

    assert left.summary() == right.summary()
    assert left.summary()["arrival_sha256"] == changed.summary()["arrival_sha256"]
    assert left.summary()["candidate_sha256"] != changed.summary()["candidate_sha256"]


def test_protocol_tracker_hashes_before_an_agent_can_mutate_context():
    class Agent:
        def __init__(self, mutate):
            self.mutate = mutate

        def select_arm(self, context):
            if self.mutate:
                context.features.fill(99.0)
            return 0

        def update(self, context, action, reward):
            return None

    def run(mutate):
        tracker = ProtocolStreamTracker()
        Evaluator(
            env=StochasticMABEnv(
                n_arms=2,
                dim=2,
                reward_distribution="deterministic",
                arm_means=[0.2, 0.8],
                seed=9,
            ),
            agent=Agent(mutate),
            trackers=[tracker],
        ).run(3)
        return tracker.summary()

    assert run(False) == run(True)


def test_semi_synthetic_fresh_factors_fixed_factors_and_matrix_are_distinct():
    data = _real_bundle()
    fresh = ClusteringBanditEnv(
        data=data,
        n_arms=2,
        dim=2,
        n_users=2,
        n_clusters=2,
        total_arms=3,
        candidate_policy="fresh",
        feedback_type="deterministic_unclipped",
        seed=7,
    ).get_protocol_spec()
    factor = RealDataEnv(
        data=data,
        n_arms=2,
        reward_mode="linear",
        seed=7,
    ).get_protocol_spec()
    matrix = RealDataEnv(
        data=data,
        n_arms=2,
        reward_mode="lookup",
        feedback_type="matrix",
        seed=7,
    ).get_protocol_spec()

    assert fresh["evaluation_type"] == "semi_synthetic"
    assert fresh["candidate_spec"]["policy"] == "fresh_iid_menu"
    assert factor["evaluation_type"] == "semi_synthetic"
    assert factor["reward_spec"]["expected_reward_mode"] == "user_factor_dot_item_factor"
    assert factor["candidate_spec"]["source"] == "data_bundle_item_factors"
    assert matrix["evaluation_type"] == "direct_replay"
    assert matrix["reward_spec"]["observed_reward_mode"] == "direct_reward_matrix_value"
    assert len({str(fresh), str(factor), str(matrix)}) == 3


def test_optional_capability_keeps_third_party_environment_runnable_as_unknown():
    spec = describe_environment_protocol(
        object(),
        environment_name="third_party",
        n_arms=4,
    )

    assert spec["evaluation_type"] == "unknown"
    assert spec["spec_source"] == "unavailable"
    assert spec["candidate_spec"]["n_arms"] == 4
    assert spec["cluster_spec"]["labels_available"] is None


def test_all_six_builtin_environments_expose_normalizable_specs(monkeypatch):
    class TinyLoader:
        n_arm = 2
        dim = 2

        def step(self):
            return np.eye(2, dtype=float), np.array([0.2, 0.8], dtype=float)

    monkeypatch.setattr(
        "bandit_docker_eval.envs.bandit_dataset.create_bandit_dataset",
        lambda *_args, **_kwargs: TinyLoader(),
    )
    environments = {
        "mab": StochasticMABEnv(n_arms=2, seed=3),
        "synthetic_linear": SyntheticLinearEnv(n_arms=2, dim=2, seed=3),
        "clustering": ClusteringBanditEnv(
            n_arms=2,
            dim=2,
            n_users=2,
            n_clusters=2,
            total_arms=3,
            seed=3,
        ),
        "heterogeneous": HeterogeneousItemEnv(
            n_arms=2,
            dim=2,
            n_users=2,
            n_user_clusters=2,
            total_arms=3,
            seed=3,
        ),
        "real_data": RealDataEnv(_real_bundle(), n_arms=2, reward_mode="linear", seed=3),
        "bandit_dataset": BanditDatasetEnv(dataset="tiny", n_users=2, seed=3),
    }

    normalized = {
        name: describe_environment_protocol(
            environment,
            environment_name=name,
            n_arms=environment.n_arms,
        )
        for name, environment in environments.items()
    }
    assert all(spec["spec_source"] == "environment_capability" for spec in normalized.values())
    assert normalized["mab"]["evaluation_type"] == "simulation"
    assert normalized["real_data"]["evaluation_type"] == "semi_synthetic"
    assert normalized["bandit_dataset"]["evaluation_type"] == "direct_replay"


def test_paired_stream_summary_detects_match_and_mismatch():
    common = {
        "schema_version": "bandit-exogenous-stream/v1",
        "per_seed": [
            {
                "seed": 5,
                "arrival_sha256": "sha256:arrival",
                "candidate_sha256": "sha256:candidates",
                "combined_sha256": "sha256:combined",
            }
        ],
    }
    results = {"a": {"protocol_stream": common}, "b": {"protocol_stream": copy.deepcopy(common)}}
    matched = summarize_paired_streams(results, requested_agents=["a", "b"], seeds=[5])
    assert matched["pairing_verified"] is True
    assert matched["paired_consistent"] is True

    results["b"]["protocol_stream"]["per_seed"][0]["candidate_sha256"] = "sha256:changed"
    mismatched = summarize_paired_streams(results, requested_agents=["a", "b"], seeds=[5])
    assert mismatched["pairing_verified"] is False
    assert mismatched["paired_consistent"] is False
    assert mismatched["unavailable_reason"] == "paired_agent_stream_mismatch"


def test_runtime_report_is_self_describing_and_verifies_paired_streams():
    report = run_evaluation(
        dataset="synthetic",
        agents=["ucb1", "egreedy"],
        n_steps=5,
        seeds=[11],
        n_arms=3,
        n_users=2,
        n_items=8,
        dim=4,
        dataset_params={
            "n_users": 2,
            "n_items": 8,
            "dim": 4,
            "n_clusters": 2,
            "seed": 19,
        },
        perspectives=["reward", "regret"],
        environment_params={"feedback_type": "deterministic"},
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
    )

    meta = report["meta"]
    assert meta["environment"] == {
        "name": "clustering",
        "requested_name": "auto",
        "params": {"feedback_type": "deterministic"},
    }
    assert meta["evaluation_spec"]["evaluation_type"] == "simulation"
    assert meta["evaluation_spec"]["reward_spec"]["regret_definition"] == "pseudo"
    assert meta["evaluation_spec"]["cluster_spec"]["labels_available"] is True
    assert meta["stream_digests"]["pairing_verified"] is True
    assert meta["stream_digests"]["per_seed"][0]["seed"] == 11
    assert meta["stream_digests"]["per_seed"][0]["cluster_labels_sha256"].startswith(
        "sha256:"
    )
    assert report["arena"]["setting"]["semantic_identity_included"] is True
    assert report["arena"]["setting"]["evaluation_type"] == "simulation"
    assert report["arena"]["protocol"]["stream_verification"]["pairing_verified"] is True
    assert meta["provenance"] == report["arena"]["provenance"]
    assert meta["provenance"]["config_hash"].startswith("sha256:")


def test_active_protocol_is_published_on_data_bundle_meta():
    data = _real_bundle()
    run_single_evaluation(
        "linucb",
        data,
        n_arms=2,
        n_steps=2,
        seed=5,
        perspectives=["reward", "regret"],
        reward_mode="linear",
        environment_name="real_data",
    )

    assert data.meta["evaluation_type"] == "semi_synthetic"
    assert data.meta["reward_spec"]["expected_reward_mode"] == "user_factor_dot_item_factor"
    assert data.meta["candidate_spec"]["source"] == "data_bundle_item_factors"
    assert data.meta["cluster_spec"]["labels_available"] is True


def test_arena_semantics_change_setting_identity_and_legacy_remains_explicit():
    def report_with(spec=None):
        meta = {
            "dataset": "fixture",
            "dataset_identity": {"name": "fixture", "dim": 2},
            "mode": "step",
            "n_steps": 3,
            "n_runs": 1,
            "requested_n_runs": 1,
            "seeds": [1],
            "n_arms": 2,
            "dim": 2,
            "reward_mode": "linear",
            "environment": {"name": "fixture", "params": {}},
            "perspectives": ["reward"],
        }
        if spec is not None:
            meta["evaluation_spec"] = spec
        return {"meta": meta, "results": {}, "rankings": {}, "failures": {}}

    simulation = normalize_evaluation_spec(
        {"evaluation_type": "simulation"},
        environment_name="fixture",
        n_arms=2,
    )
    direct = normalize_evaluation_spec(
        {"evaluation_type": "direct_replay"},
        environment_name="fixture",
        n_arms=2,
    )
    simulation_report = attach_arena_metadata(report_with(simulation))
    direct_report = attach_arena_metadata(report_with(direct))
    legacy_report = attach_arena_metadata(report_with())
    legacy_id = legacy_report["arena"]["setting"]["setting_id"]
    attach_arena_metadata(legacy_report)

    assert (
        simulation_report["arena"]["setting"]["setting_id"]
        != direct_report["arena"]["setting"]["setting_id"]
    )
    assert legacy_report["arena"]["setting"]["setting_id"] == legacy_id
    assert legacy_report["arena"]["setting"]["evaluation_type"] == "legacy"
    assert legacy_report["arena"]["setting"]["semantic_identity_included"] is False
