"""Multi-user semantics for the formerly single-event built-in environments."""

from __future__ import annotations

import numpy as np
import pytest

from bandit_docker_eval.core.env import TaskSetEnvironment
from bandit_docker_eval.core.tracker import RewardTracker
from bandit_docker_eval.core.types import TaskSet
from bandit_docker_eval.data.loaders import DataBundle
from bandit_docker_eval.envs.bandit_dataset import BanditDatasetEnv
from bandit_docker_eval.envs.mab import StochasticMABEnv
from bandit_docker_eval.envs.participation import BernoulliUniform
from bandit_docker_eval.envs.synthetic import SyntheticLinearEnv
from bandit_docker_eval.metrics.round_evaluator import RoundEvaluator
from bandit_docker_eval.registry import list_environments
from bandit_docker_eval.runtime import _build_environment, run_evaluation


class _TinyLoader:
    n_arm = 2
    dim = 2

    def __init__(self):
        self.position = 0

    def step(self):
        offset = self.position * 0.01
        self.position += 1
        return (
            np.array([[1.0 + offset, 0.0], [0.0, 1.0 + offset]]),
            np.array([0.25, 0.75]),
        )


class _AlwaysFirstAgent:
    def __init__(self):
        self.feedback = []

    def select_arm(self, context):
        return 0

    def update(self, context, action, reward):
        self.feedback.append((context.user_id, int(action), float(reward)))

    def update_batch(self, samples):
        for sample in samples:
            self.update(*sample)


def _patch_tiny_loader(monkeypatch):
    monkeypatch.setattr(
        "bandit_docker_eval.envs.bandit_dataset.create_bandit_dataset",
        lambda *_args, **_kwargs: _TinyLoader(),
    )


@pytest.mark.parametrize(
    ("scope", "means", "actions", "expected", "optimal"),
    [
        ("global", [0.2, 0.8], (1, 1), (0.8, 0.8), (1, 1)),
        (
            "per_user",
            [[0.9, 0.1], [0.2, 0.8]],
            (0, 1),
            (0.9, 0.8),
            (0, 1),
        ),
    ],
)
def test_mab_supports_shared_and_per_user_arm_means(
    scope,
    means,
    actions,
    expected,
    optimal,
):
    env = StochasticMABEnv(
        n_arms=2,
        n_users=2,
        arm_mean_scope=scope,
        arm_means=means,
        reward_distribution="deterministic",
        seed=7,
    )

    batch = env.prepare_task_set(TaskSet((0, 1)))
    results = env.resolve_task_set(batch, actions)

    assert [result.reward for result in results] == pytest.approx(expected)
    assert [result.opt_action for result in results] == list(optimal)
    assert [result.info["user_id"] for result in results] == [0, 1]
    assert {result.info["feedback_type"] for result in results} == {"deterministic_unclipped"}
    assert env.get_ground_truth()["arm_mean_scope"] == scope


@pytest.mark.parametrize("name", ["mab", "synthetic", "bandit_dataset"])
def test_new_multi_user_environments_honor_user_specific_arrival_weights(name, monkeypatch):
    arrival_kwargs = {
        "n_users": 2,
        "arrival": "probability",
        "arrival_params": {"probabilities": [0.0, 1.0]},
        "seed": 23,
    }
    if name == "mab":
        env = StochasticMABEnv(
            n_arms=2,
            arm_means=[0.2, 0.8],
            reward_distribution="deterministic",
            **arrival_kwargs,
        )
    elif name == "synthetic":
        env = SyntheticLinearEnv(n_arms=2, dim=2, noise_std=0.0, **arrival_kwargs)
    else:
        _patch_tiny_loader(monkeypatch)
        env = BanditDatasetEnv(dataset="tiny", **arrival_kwargs)

    user_ids = []
    for _ in range(4):
        context = env.get_context()
        user_ids.append(context.user_id)
        env.step(0)

    assert user_ids == [1, 1, 1, 1]


def test_mab_per_user_fixed_gap_accepts_one_best_arm_per_user():
    env = StochasticMABEnv(
        n_arms=3,
        n_users=2,
        arm_mean_scope="per_user",
        mean_distribution="fixed_gap",
        mean_distribution_params={"best_arm": [0, 2], "best_mean": 0.9, "gap": 0.3},
        reward_distribution="deterministic",
        seed=3,
    )
    np.testing.assert_allclose(
        env.arm_means,
        np.array([[0.9, 0.6, 0.6], [0.6, 0.6, 0.9]]),
    )


def test_multi_user_parameter_tables_reject_ambiguous_shapes(monkeypatch):
    with pytest.raises(ValueError, match="arm_means must have shape"):
        StochasticMABEnv(
            n_arms=2,
            n_users=2,
            arm_mean_scope="per_user",
            arm_means=[0.2, 0.8],
        )

    with pytest.raises(ValueError, match="theta must have shape"):
        SyntheticLinearEnv(
            n_arms=2,
            dim=2,
            n_users=2,
            theta_scope="per_user",
            theta=np.zeros((2, 2)),
        )

    _patch_tiny_loader(monkeypatch)
    with pytest.raises(ValueError, match="reward_matrix must have shape"):
        BanditDatasetEnv(
            dataset="tiny",
            n_users=2,
            reward_matrix=np.zeros((2, 3)),
        )


@pytest.mark.parametrize("scope", ["global", "per_user"])
def test_synthetic_linear_supports_shared_and_per_user_theta(scope):
    global_theta = np.array([[0.0, 1.0], [0.0, 0.0]])
    per_user_theta = np.array(
        [
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
        ]
    )
    env = SyntheticLinearEnv(
        n_arms=2,
        dim=2,
        n_users=2,
        theta_scope=scope,
        theta=global_theta if scope == "global" else per_user_theta,
        noise_std=0.0,
        seed=5,
    )
    actions = (0, 0) if scope == "global" else (0, 1)

    batch = env.prepare_task_set(TaskSet((0, 1)))
    results = env.resolve_task_set(batch, actions)

    assert [result.opt_action for result in results] == list(actions)
    assert all(result.reward > 0.0 for result in results)
    assert [result.info["theta_scope"] for result in results] == [scope, scope]
    expected_shape = global_theta.shape if scope == "global" else per_user_theta.shape
    assert env.theta.shape == expected_shape


@pytest.mark.parametrize(
    ("reward_matrix", "actions", "expected", "scope"),
    [
        (None, (1, 1), (0.75, 0.75), "dataset_event"),
        ([0.6, 0.4], (0, 0), (0.6, 0.6), "global"),
        ([[0.8, 0.2], [0.1, 0.9]], (0, 1), (0.8, 0.9), "per_user"),
    ],
)
def test_bandit_dataset_supports_event_global_and_per_user_rewards(
    monkeypatch,
    reward_matrix,
    actions,
    expected,
    scope,
):
    _patch_tiny_loader(monkeypatch)
    env = BanditDatasetEnv(
        dataset="tiny",
        n_users=2,
        reward_matrix=reward_matrix,
        seed=9,
    )

    batch = env.prepare_task_set(TaskSet((0, 1)))
    assert env._loader.position == 2
    results = env.resolve_task_set(batch, actions)

    assert [result.reward for result in results] == pytest.approx(expected)
    assert [result.info["reward_scope"] for result in results] == [scope, scope]
    assert [result.info["user_id"] for result in results] == [0, 1]


@pytest.mark.parametrize("name", ["mab", "synthetic", "bandit_dataset"])
def test_new_native_environments_isolate_public_context_and_reject_stale_batches(
    name,
    monkeypatch,
):
    if name == "mab":
        env = StochasticMABEnv(
            n_arms=2,
            n_users=2,
            arm_means=[0.2, 0.8],
            reward_distribution="deterministic",
        )
    elif name == "synthetic":
        env = SyntheticLinearEnv(n_arms=2, dim=2, n_users=2, noise_std=0.0)
    else:
        _patch_tiny_loader(monkeypatch)
        env = BanditDatasetEnv(dataset="tiny", n_users=2)

    assert isinstance(env, TaskSetEnvironment)
    batch = env.prepare_task_set(TaskSet((1, 0)))
    batch.contexts[0].features.fill(np.nan)
    results = env.resolve_task_set(batch, (0, 1))
    assert all(np.isfinite(result.reward) for result in results)
    with pytest.raises(RuntimeError, match="already been resolved"):
        env.resolve_task_set(batch, (0, 1))

    pending = env.prepare_task_set(TaskSet((0,)))
    env.reset()
    with pytest.raises(RuntimeError, match="previous environment generation"):
        env.resolve_task_set(pending, (0,))


def test_mab_per_user_rewards_work_in_multi_arrival_round_mode():
    env = StochasticMABEnv(
        n_arms=2,
        n_users=2,
        arm_mean_scope="per_user",
        arm_means=[[0.9, 0.1], [0.2, 0.8]],
        reward_distribution="deterministic",
        seed=13,
    )
    agent = _AlwaysFirstAgent()
    result = RoundEvaluator(
        env,
        agent,
        BernoulliUniform(n_users=2, p=1.0, seed=13),
        trackers=[RewardTracker()],
    ).run(1)

    assert result["reward"]["per_step_reward"] == pytest.approx([0.9, 0.2])
    assert agent.feedback == [(0, 0, 0.9), (1, 0, 0.2)]


def _tiny_bundle() -> DataBundle:
    return DataBundle(
        user_features=np.ones((2, 2)),
        item_features=np.ones((3, 2)),
        interactions=np.empty((0, 3)),
        name="tiny",
    )


@pytest.mark.parametrize(
    ("name", "params"),
    [
        (
            "mab",
            {
                "reward_distribution": "deterministic",
                "arm_mean_scope": "per_user",
                "arm_means": [[0.8, 0.2], [0.1, 0.9]],
            },
        ),
        ("synthetic", {"theta_scope": "per_user", "noise_std": 0.0}),
    ],
)
def test_runtime_builds_registered_multi_user_native_environment(name, params):
    env = _build_environment(
        data=_tiny_bundle(),
        n_arms=2,
        feat_dim=2,
        reward_mode="linear",
        arrival_name="uniform",
        arrival_params={},
        seed=17,
        environment_name=name,
        environment_params=params,
    )
    assert isinstance(env, TaskSetEnvironment)
    assert env.n_users == 2
    batch = env.prepare_task_set(TaskSet((0, 1)))
    assert len(env.resolve_task_set(batch, (0, 1))) == 2


def test_runtime_registry_exposes_all_six_builtin_environments():
    assert {
        "mab",
        "synthetic",
        "clustering",
        "heterogeneous",
        "real_data",
        "bandit_dataset",
    }.issubset(list_environments())


@pytest.mark.parametrize("mode", ["task_set", "round"])
@pytest.mark.parametrize(
    ("environment_name", "environment_params"),
    [
        (
            "mab",
            {
                "reward_distribution": "deterministic",
                "arm_mean_scope": "global",
                "arm_means": [0.2, 0.8],
            },
        ),
        ("synthetic", {"noise_std": 0.0}),
        (
            "bandit_dataset",
            {
                "dataset": "tiny",
                "reward_matrix": [[0.8, 0.2], [0.1, 0.9]],
            },
        ),
    ],
)
def test_current_runtime_runs_new_multi_user_environments_end_to_end(
    monkeypatch,
    mode,
    environment_name,
    environment_params,
):
    _patch_tiny_loader(monkeypatch)
    kwargs = {}
    if mode == "task_set":
        kwargs.update(
            task_schedule_name="all_tasks",
            task_set_n_rounds=2,
            require_native_batch=True,
        )
    else:
        kwargs.update(
            participation_name="bernoulli_uniform",
            participation_params={"p": 1.0},
        )

    report = run_evaluation(
        dataset="synthetic",
        agents=["linucb"],
        n_steps=2,
        n_runs=1,
        n_arms=2,
        n_users=2,
        dim=2,
        perspectives=["reward", "regret"],
        mode=mode,
        environment_name=environment_name,
        environment_params=environment_params,
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
        **kwargs,
    )

    assert report["meta"]["environment"]["name"] == environment_name
    assert "linucb" in report["results"]
    mode_meta = report["results"]["linucb"][f"{mode}_meta"]
    if mode == "task_set":
        assert mode_meta["execution_path"] == "native_batch"
        assert mode_meta["downgrade"] is False
        assert mode_meta["total_interactions"]["mean"] == 4.0
    else:
        assert mode_meta["total_interactions"]["mean"] == 4.0
