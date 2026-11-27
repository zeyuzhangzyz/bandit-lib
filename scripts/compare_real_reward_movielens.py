"""
Compare LinUCB / SCLUB / NeuralUCB on MovieLens with real-rating rewards.

Uses ``RealDataEnv(reward_mode="lookup")`` so the reward each step is the
actual rating from the interaction log (0.5-5.0), not an SVD reconstruction.
Arm contexts still use the 11-d item features shipped in
``data/processed/movielens_5000x5000/`` — that is a feature representation
choice, independent of how the reward is generated.

Single seed, T=10000 steps, n_arms=25.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandit_lib.agents import (
    LinUCBAgent,
    LinUCBIndAgent,
    NeuralUCBAgent,
    NeuralUCBIndAgent,
    SCLUBAgent,
)
from bandit_lib.data.loaders import load_preprocessed
from bandit_lib.envs.real_data import RealDataEnv

DATA_DIR = "data/processed/movielens_5000x5000"
OUT_DIR = Path("outputs/real_reward_compare_v3")
T = 10_000
N_ARMS = 25
SEED = 0


def build_env(data) -> RealDataEnv:
    return RealDataEnv(
        data,
        n_arms=N_ARMS,
        reward_mode="lookup",
        arrival="uniform",
        seed=SEED,
    )


def build_agents(dim: int, n_users: int):
    return {
        "linucb": LinUCBAgent(n_arms=N_ARMS, dim=dim, alpha=1.0),
        "linucb_ind": LinUCBIndAgent(
            n_arms=N_ARMS, dim=dim, n_users=n_users, alpha=1.0
        ),
        "sclub": SCLUBAgent(
            n_arms=N_ARMS,
            dim=dim,
            n_users=n_users,
            alpha=0.5,
            alpha_cluster=1.75,
        ),
        "neural_ucb": NeuralUCBAgent(
            n_arms=N_ARMS,
            dim=dim,
            hidden=64,
            nu=0.1,
            lr=0.01,
            lam=1.0,
            train_every=50,
        ),
        "neural_ucb_ind": NeuralUCBIndAgent(
            n_arms=N_ARMS,
            dim=dim,
            n_users=n_users,
            hidden=64,
            nu=0.1,
            lr=0.01,
            lam=1.0,
            train_every=10,
            train_iters_cap=200,
        ),
    }


def run_one(name: str, agent, env) -> dict:
    env.reset()
    rewards = np.zeros(T)
    opt_rewards = np.zeros(T)
    t0 = time.time()
    for t in range(T):
        ctx = env.get_context()
        action = agent.select_arm(ctx)
        sr = env.step(action)
        agent.update(ctx, action, sr.reward)
        rewards[t] = sr.reward
        opt_rewards[t] = sr.opt_reward
        if (t + 1) % 1000 == 0:
            elapsed = time.time() - t0
            print(
                f"  [{name}] step {t + 1}/{T} "
                f"cum_reward={rewards[: t + 1].sum():.1f} "
                f"elapsed={elapsed:.1f}s"
            )
    dt = time.time() - t0
    cum_reward = np.cumsum(rewards)
    cum_regret = np.cumsum(opt_rewards - rewards)
    return {
        "cum_reward": cum_reward,
        "cum_regret": cum_regret,
        "rewards": rewards,
        "opt_rewards": opt_rewards,
        "runtime_sec": dt,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_preprocessed(DATA_DIR, mode="lookup")
    print(
        f"Loaded {data.name}: users={data.n_users} items={data.n_items} "
        f"dim={data.item_dim} interactions={len(data.interactions)}"
    )

    agents = build_agents(data.item_dim, data.n_users)
    results: dict[str, dict] = {}
    for name, agent in agents.items():
        print(f"\n=== {name} ===")
        env = build_env(data)
        results[name] = run_one(name, agent, env)

    stride = max(1, T // 500)
    xs = np.arange(T)

    summary = {
        "config": {
            "dataset": DATA_DIR,
            "T": T,
            "n_arms": N_ARMS,
            "seed": SEED,
            "reward_mode": "lookup",
            "arrival": "uniform",
        },
        "agents": {},
    }
    for name, r in results.items():
        final_r = float(r["cum_reward"][-1])
        final_g = float(r["cum_regret"][-1])
        summary["agents"][name] = {
            "final_cum_reward": final_r,
            "final_cum_regret": final_g,
            "mean_reward": float(r["rewards"].mean()),
            "mean_opt_reward": float(r["opt_rewards"].mean()),
            "runtime_sec": float(r["runtime_sec"]),
            "cum_reward_curve": r["cum_reward"][::stride].tolist(),
            "cum_regret_curve": r["cum_regret"][::stride].tolist(),
            "x_stride": stride,
        }

    out_json = OUT_DIR / "summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, r in results.items():
        axes[0].plot(xs, r["cum_reward"], label=name)
        axes[1].plot(xs, r["cum_regret"], label=name)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("cumulative reward")
    axes[0].set_title("Cumulative reward (higher is better)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("cumulative pseudo-regret")
    axes[1].set_title("Cumulative pseudo-regret (lower is better)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(
        f"MovieLens {data.n_users}x{data.n_items}, real-rating reward, "
        f"T={T}, seed={SEED}"
    )
    fig.tight_layout()
    out_png = OUT_DIR / "compare.png"
    fig.savefig(out_png, dpi=120)

    print("\n=== Summary ===")
    header = f"{'agent':<12} {'final_reward':>14} {'final_regret':>14} {'mean_r':>8} {'mean_opt':>10} {'time(s)':>10}"
    print(header)
    print("-" * len(header))
    for name, s in summary["agents"].items():
        print(
            f"{name:<12} {s['final_cum_reward']:>14.1f} {s['final_cum_regret']:>14.1f} "
            f"{s['mean_reward']:>8.3f} {s['mean_opt_reward']:>10.3f} {s['runtime_sec']:>10.1f}"
        )
    print(f"\nSaved: {out_json}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
