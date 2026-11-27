"""Round-mode example: plug a custom participation model into the arena.

Demonstrates the same registration pattern as ``custom_agent.py``: a user
package declares a participation model, the arena picks it up via the
registry, and the evaluation runs in round mode where each round's
participants are sampled by the model.

Run::

    python examples/custom_participation.py

For Docker mode, point the entrypoint at this file's importable module path::

    docker run ... bandit-eval:v1.1 \
        --mode round --participation-name diurnal_pulse \
        --participation-module examples.custom_participation \
        --participation-params-json '{"peak_step":50,"sigma":15}' \
        --dataset synthetic --steps 200 --agents linucb ...
"""

from __future__ import annotations

import numpy as np

from bandit_docker_eval import (
    ParticipationModel,
    register_participation,
    run_evaluation,
)


@register_participation("diurnal_pulse")
class DiurnalPulse(ParticipationModel):
    """Time-varying participation: each user's p_i follows a Gaussian over rounds.

    Models a "rush hour" pattern where everyone is more active near a peak
    round and quiet at the edges of the experiment.
    """

    def __init__(self, n_users, peak_step=100, sigma=30.0, base=0.05, amplitude=0.6, seed=None):
        super().__init__(n_users=n_users, seed=seed)
        self._peak = float(peak_step)
        self._sigma = float(sigma)
        self._base = float(base)
        self._amp = float(amplitude)

    def _p_at(self, t):
        return self._base + self._amp * np.exp(-((t - self._peak) ** 2) / (2 * self._sigma ** 2))

    def next_round(self):
        self._round += 1
        p_t = self._p_at(self._round)
        mask = self._rng.rand(self.n_users) < p_t
        return np.where(mask)[0].tolist()


def main() -> None:
    report = run_evaluation(
        dataset="synthetic",
        agents=["linucb"],
        n_steps=120,
        n_runs=2,
        n_arms=8,
        mode="round",
        participation_name="diurnal_pulse",
        participation_params={"peak_step": 60, "sigma": 20.0},
        update_at="round_end",
        perspectives=["reward", "regret"],
        search_preprocessed=False,
        fallback_data_dir=None,
        log_to_stderr=False,
    )

    meta = report["meta"]
    print(f"mode={meta['mode']}  participation={meta['participation']['name']}")
    for name, res in report["results"].items():
        rew = res["cumulative_reward"]["mean"]
        reg = res["cumulative_regret"]["mean"]
        print(f"  {name:<12}  reward={rew:.2f}  regret={reg:.2f}")


if __name__ == "__main__":
    main()
