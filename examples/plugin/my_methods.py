"""A plugin that adds one agent, one environment and one metric.

Run it with the campaign next to this file:

    bandit-lib list --plugin examples/plugin/my_methods.py
    bandit-lib run examples/plugin/campaign.yaml --jobs 4
    bandit-lib report results/plugin_example --baseline linucb_ind --metric best_arm_rate.rate

Nothing here is part of bandit-lib: copy this file into your own project,
replace the classes, and point ``plugins:`` in a campaign file at it.
"""

import numpy as np

from bandit_lib import (
    ArmContext,
    BaseBanditAgent,
    BaseEnvironment,
    BaseTracker,
    StepResult,
    register_agent,
    register_environment,
    register_tracker,
)

# ---------------------------------------------------------------------------
# Agent: per-user ridge regression with epsilon-greedy exploration.
# Constructor arguments are the parameters a campaign may set; n_arms, dim,
# n_users and seed are filled in by the framework when declared.
# ---------------------------------------------------------------------------


@register_agent("ridge_egreedy")
class RidgeEpsilonGreedy(BaseBanditAgent):
    def __init__(self, n_arms, dim, n_users=1, epsilon=0.05, lam=1.0, seed=None):
        super().__init__(n_arms, dim)
        self.n_users, self.epsilon, self.lam, self.seed = n_users, epsilon, lam, seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.A = np.tile(self.lam * np.eye(self.dim), (self.n_users, 1, 1))
        self.b = np.zeros((self.n_users, self.dim))

    def select_arm(self, ctx: ArmContext) -> int:
        x = ctx.features
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(x)))
        u = ctx.user_id or 0
        theta = np.linalg.solve(self.A[u], self.b[u])
        return int(np.argmax(x @ theta))

    def update(self, ctx: ArmContext, action: int, reward: float) -> None:
        u, x = ctx.user_id or 0, ctx.features[action]
        self.A[u] += np.outer(x, x)
        self.b[u] += reward * x


# ---------------------------------------------------------------------------
# Environment: two clusters of users whose preferences are `gap` apart on the
# unit sphere; a fresh set of unit-sphere arms each round; Gaussian noise.
# ---------------------------------------------------------------------------


def _unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


@register_environment("two_clusters")
class TwoClusters(BaseEnvironment):
    """Two user clusters at a chosen distance, unit-sphere arms."""

    def __init__(self, n_arms=20, dim=8, n_users=20, gap=0.5, noise_std=0.5, zipf_s=0.0, seed=None):
        self._n_arms, self._dim, self._n_users = n_arms, dim, n_users
        self.gap, self.noise_std, self.zipf_s, self.seed = gap, noise_std, zipf_s, seed
        self.reset()

    @property
    def n_arms(self):
        return self._n_arms

    @property
    def dim(self):
        return self._dim

    @property
    def n_users(self):
        return self._n_users

    @property
    def current_user_id(self):
        return self._user

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        a, b = _unit(self.rng.normal(size=(2, self._dim)))
        b = _unit(b - (b @ a) * a)  # orthogonal to a
        angle = 2 * np.arcsin(min(self.gap, 2.0) / 2)  # chord length gap
        centres = np.stack([a, np.cos(angle) * a + np.sin(angle) * b])
        self.labels = np.arange(self._n_users) % 2
        self.theta = centres[self.labels]
        weights = 1.0 / np.arange(1, self._n_users + 1) ** self.zipf_s
        self.arrival = weights / weights.sum()
        self._user = None

    def get_context(self) -> ArmContext:
        self._user = int(self.rng.choice(self._n_users, p=self.arrival))
        self._x = _unit(self.rng.normal(size=(self._n_arms, self._dim)))
        return ArmContext(features=self._x, user_id=self._user)

    def step(self, action: int) -> StepResult:
        means = self._x @ self.theta[self._user]
        best = int(np.argmax(means))
        reward = float(means[action] + self.noise_std * self.rng.normal())
        return StepResult(
            reward=reward,
            opt_reward=float(means[best]),
            opt_action=best,
            info={"expected_reward": float(means[action]), "user_id": self._user},
        )

    def get_ground_truth(self):
        return {"user_cluster_ids": self.labels, "thetas": self.theta}


# ---------------------------------------------------------------------------
# Metric: how often the best arm is chosen. `checkpoints` (the rounds at which
# the campaign keeps curve points) is passed because the constructor names it;
# `agent`, `env` and `n_steps` can be requested the same way.
# ---------------------------------------------------------------------------


@register_tracker("best_arm_rate")
class BestArmRate(BaseTracker):
    name = "best_arm_rate"

    def __init__(self, checkpoints=None):
        self.checkpoints = None if checkpoints is None else set(int(r) for r in checkpoints)
        self.reset()

    def reset(self):
        self.rounds = self.hits = 0
        self.curve_rounds, self.curve_hits = [], []

    def on_step(self, step, ctx, action, result):
        self.rounds += 1
        self.hits += int(result.opt_action is not None and action == result.opt_action)
        if self.checkpoints is not None and self.rounds in self.checkpoints:
            self.curve_rounds.append(self.rounds)
            self.curve_hits.append(self.hits)

    def get_results(self):
        out = {"rate": self.hits / max(self.rounds, 1), "hits": self.hits}
        if self.checkpoints is not None:
            out.update(curve_rounds=self.curve_rounds, curve_cumulative_hits=self.curve_hits)
        return out
