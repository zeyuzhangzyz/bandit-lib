"""End-to-end example: plug a custom algorithm into the arena.

Run::

    python examples/custom_agent.py

Requires only ``bandit-docker-eval`` to be installed. If ``bandit-lib`` is
also installed the built-in baselines (linucb, ucb1, ...) join the lineup
automatically.
"""

from __future__ import annotations

import numpy as np

from bandit_docker_eval import (
    BenchmarkConfig,
    list_agents,
    register_agent,
    run_benchmark,
    run_evaluation,
)

# ── Minimal custom agent ──────────────────────────────────────────────
#
# The arena passes an ``ArmContext`` dataclass to ``select_arm`` and
# ``update``:
#   context.features  shape (n_arms, dim)
#   context.user_id   int
#   context.meta      dict
#
# The constructor always receives n_arms and dim as kwargs; clustering-style
# agents also receive n_users. Everything else comes from
# ``BenchmarkConfig.agents[*].params``.


@register_agent("greedy_ridge")
class GreedyRidgeAgent:
    """Ridge-regression point estimate over linear rewards; greedy on mean."""

    def __init__(self, n_arms, dim, lam=1.0, **_):
        self.n_arms = n_arms
        self.dim = dim
        self.A = np.eye(dim) * float(lam)
        self.b = np.zeros(dim)

    def _theta(self):
        return np.linalg.solve(self.A, self.b)

    def select_arm(self, context):
        arms = np.asarray(context.features)
        return int(np.argmax(arms @ self._theta()))

    def update(self, context, action, reward):
        x = np.asarray(context.features)[int(action)]
        self.A += np.outer(x, x)
        self.b += float(reward) * x


def main() -> None:
    print(f"Registered agents: {list_agents()}\n")

    # ── Path 1: programmatic API, local mode (fast, for iteration) ───
    report = run_evaluation(
        dataset="synthetic",
        agents=[a for a in ("linucb", "ucb1") if a in list_agents()] + ["greedy_ridge"],
        n_steps=300,
        n_runs=3,
        n_arms=10,
        perspectives=["reward", "regret", "efficiency"],
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
    )

    print("Per-agent results (3-seed mean):")
    print(f"  {'agent':<16} {'reward':>10} {'regret':>10} {'time_s':>10}")
    print("  " + "-" * 48)
    for name, res in report["results"].items():
        rew = res["cumulative_reward"]["mean"]
        reg = res["cumulative_regret"]["mean"]
        t = res["time"]["total_seconds_mean"]
        print(f"  {name:<16} {rew:>10.2f} {reg:>10.2f} {t:>10.3f}")

    print("\nRankings (reward):")
    for entry in report["rankings"]["reward"]:
        print(f"  #{entry['rank']} {entry['agent']:<16} score={entry['score']}")

    # ── Path 2: config-driven, still local mode; Docker is identical ─
    print("\n--- config-driven run ---")
    cfg = BenchmarkConfig.from_dict(
        {
            "name": "custom_agent_demo",
            "datasets": ["synthetic"],
            "agents": {
                "greedy_ridge": {"lam": 0.5},
            },
            "eval": {"n_steps": 200, "n_runs": 2, "n_arms": 8},
            "perspectives": ["reward", "regret"],
            "output": {"dir": "examples_out"},
            "docker": {"enabled": False},
            # In Docker mode, list importable modules here so ``register_agent``
            # runs inside the container:
            # "agent_modules": ["my_pkg.agents"],
        }
    )
    run_benchmark(cfg, mode="local")


if __name__ == "__main__":
    main()
