"""End-to-end round-mode example: stochastic per-slot user arrivals.

Real-world contextual bandits rarely see one user per step — instead, each
time slot has a *random* number of users that happen to interact with the
system simultaneously. This example shows how the arena models that:

* Every round is a discrete time slot of length T.
* Each user independently decides to participate via a probabilistic
  ``ParticipationModel`` (uniform p, heterogeneous Beta, empirical frequency,
  or any custom subclass you register).
* Regret is accumulated over every participant (so a slot with many
  arrivals contributes more than a sparse one — matching deployment).
* The agent is updated once per non-empty slot (``update_at='round_end'``),
  with all of that slot's interactions delivered together via
  ``update_batch`` when the agent supports it.

The example registers a *custom* algorithm AND a *custom* participation
model so both extension hooks are exercised. Run::

    python examples/round_mode.py

For Docker mode, point the entrypoint at this file's importable module path
so the registrations execute inside the container::

    bandit-eval benchmark \\
        --datasets synthetic --agents greedy_ridge linucb \\
        --steps 500 --runs 3 \\
        --mode round \\
        --participation-name diurnal_pulse \\
        --participation-params-json '{"peak_step":250,"sigma":80}' \\
        --update-at round_end \\
        --participation-module examples.round_mode \\
        --agent-module examples.round_mode \\
        --local
"""

from __future__ import annotations

import numpy as np

from bandit_docker_eval import (
    BenchmarkConfig,
    ParticipationModel,
    list_agents,
    list_participation,
    register_agent,
    register_participation,
    run_benchmark,
    run_evaluation,
)

# ── A custom algorithm (greedy ridge regression) ─────────────────────


@register_agent("greedy_ridge")
class GreedyRidgeAgent:
    """Ridge-regression point estimate; greedy on the posterior mean.

    Implements the optional ``update_batch`` so round-mode agents can soak up a
    slot's interactions in one shot — much cheaper than per-sample updates
    when traffic is bursty.
    """

    def __init__(self, n_arms, dim, lam=1.0, **_):
        self.n_arms = n_arms
        self.dim = dim
        self.A = np.eye(dim) * float(lam)
        self.b = np.zeros(dim)

    def _theta(self):
        return np.linalg.solve(self.A, self.b)

    def select_arm(self, context):
        return int(np.argmax(np.asarray(context.features) @ self._theta()))

    def update(self, context, action, reward):
        x = np.asarray(context.features)[int(action)]
        self.A += np.outer(x, x)
        self.b += float(reward) * x

    def update_batch(self, samples):
        for ctx, action, reward in samples:
            self.update(ctx, action, reward)


# ── A custom slot-arrival model (time-varying "rush hour") ───────────


@register_participation("diurnal_pulse")
class DiurnalPulse(ParticipationModel):
    """Each user's per-slot probability follows a Gaussian centred on a peak round.

    Models a daily/diurnal traffic pattern: most users participate near the
    busy hour, far fewer at the edges. Mirrors what production recommenders
    actually see far better than a uniform Bernoulli.
    """

    def __init__(self, n_users, peak_step=100, sigma=30.0, base=0.05, amplitude=0.6, seed=None):
        super().__init__(n_users=n_users, seed=seed)
        self._peak = float(peak_step)
        self._sigma = float(sigma)
        self._base = float(base)
        self._amp = float(amplitude)

    def _p_at(self, t):
        return self._base + self._amp * np.exp(
            -((t - self._peak) ** 2) / (2 * self._sigma ** 2)
        )

    def next_round(self):
        self._round += 1
        p_t = self._p_at(self._round)
        mask = self._rng.rand(self.n_users) < p_t
        return np.where(mask)[0].tolist()


# ── Demo ─────────────────────────────────────────────────────────────


def _print_results(report, *, header):
    print(f"\n{header}")
    meta = report["meta"]
    print(
        f"  mode={meta['mode']}  "
        f"participation={meta.get('participation', {}).get('name')}  "
        f"update_at={meta.get('participation', {}).get('update_at')}"
    )
    print(f"  {'agent':<16} {'cum.reward':>12} {'cum.regret':>12} {'time(s)':>10}")
    print("  " + "-" * 53)
    for name, res in sorted(report["results"].items()):
        rew = res["cumulative_reward"]["mean"]
        reg = res["cumulative_regret"]["mean"]
        t = res["time"]["total_seconds_mean"]
        print(f"  {name:<16} {rew:>12.2f} {reg:>12.2f} {t:>10.3f}")


def main() -> None:
    print(f"Registered agents:        {list_agents()}")
    print(f"Registered participations: {list_participation()}")

    candidate_agents = [a for a in ("linucb", "ucb1") if a in list_agents()] + ["greedy_ridge"]

    # 1) Programmatic API — uniform per-slot Bernoulli arrivals.
    bern_report = run_evaluation(
        dataset="synthetic",
        agents=candidate_agents,
        n_steps=300,
        n_runs=3,
        n_arms=8,
        mode="round",
        participation_name="bernoulli_uniform",
        participation_params={"p": 0.15},
        update_at="round_end",
        perspectives=["reward", "regret", "efficiency"],
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
    )
    _print_results(bern_report, header="bernoulli_uniform (each user p=0.15/slot)")

    # 2) Programmatic API — custom diurnal-pulse arrivals.
    diurnal_report = run_evaluation(
        dataset="synthetic",
        agents=candidate_agents,
        n_steps=300,
        n_runs=3,
        n_arms=8,
        mode="round",
        participation_name="diurnal_pulse",
        participation_params={"peak_step": 150, "sigma": 60.0, "amplitude": 0.7},
        update_at="round_end",
        perspectives=["reward", "regret", "efficiency"],
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
    )
    _print_results(diurnal_report, header="diurnal_pulse (rush-hour Gaussian)")

    # 3) Config-driven path — same machinery, would also drive Docker mode.
    print("\n--- config-driven round-mode run (local) ---")
    cfg = BenchmarkConfig.from_dict(
        {
            "name": "round_mode_demo",
            "datasets": ["synthetic"],
            "agents": {"greedy_ridge": {"lam": 0.5}},
            "eval": {
                "n_steps": 200,
                "n_runs": 2,
                "n_arms": 8,
                "mode": "round",
                "participation": {
                    "name": "bernoulli_distribution",
                    "params": {
                        "distribution": "beta",
                        "params": {"alpha": 2.0, "beta": 8.0},
                    },
                },
                "update_at": "round_end",
            },
            "perspectives": ["reward", "regret"],
            "output": {"dir": "examples_out"},
            "docker": {"enabled": False},
            # In Docker mode, list importable modules so registrations run
            # inside the container:
            # "agent_modules": ["examples.round_mode"],
            # "participation_modules": ["examples.round_mode"],
        }
    )
    run_benchmark(cfg, mode="local")


if __name__ == "__main__":
    main()
