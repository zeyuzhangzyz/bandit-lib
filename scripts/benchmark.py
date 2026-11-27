#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

"""
统一 Bandit 算法基准测试
========================

对比来自 ClusBandit_with good_exp 集合及该领域经典论文的各类 bandit 算法，
在标准 synthetic clustering 环境和 heterogeneous 环境下评估其性能。

已集成算法来源论文:
  - LinUCB        (Li et al., WWW 2010)
  - UCB1          (Auer et al., 2002)
  - ε-Greedy      (Sutton & Barto)
  - Thompson      (Thompson 1933 / Agrawal & Goyal, 2013)
  - CLUB          (Gentile et al., ICML 2014)      [Online Clustering of Bandits]
  - SCLUB         (Li et al., 2019)                 [Improved Algorithm on Online Clustering of Bandits]
  - COFIBA        (Li et al., 2016)                 [Collaborative Filtering Bandits]
  - LOCB          (Ban & He, 2023)                  [Local Clustering in Contextual MAB]
  - UniCorn       (Li et al., ICLR 2025)            [Demystifying Online Clustering of Bandits]
  - UniSCorn      (Li et al., ICLR 2025)
  - NeuralUCB     (Zhou et al., ICML 2020)          [Neural Contextual Bandits with UCB]
  - EE-Net        (Ban et al., ICLR 2022)           [Exploitation-Exploration Neural Networks]

关联开源代码仓库:
  - LOCB:     https://github.com/banyikun/LOCB
  - EE-Net:   https://github.com/banyikun/EE-Net-ICLR-2022
  - MuFasa:   https://github.com/banyikun/KDD2021_MuFasa
  - PRB:      https://github.com/jiaruzouu/PRB
  - CLUB/SCLUB/COFIBA: OnlineClusteringOfBandits/
  - UniCLUB/UniSCLUB: ICLR2025Demystifying/
  - NeuralUCB: CNN-UCB/ & NeuralUCB/

用法:
  python run_bandit_benchmark.py                    # 运行完整benchmark
  python run_bandit_benchmark.py --quick            # 快速测试 (少步数)
  python run_bandit_benchmark.py --algorithms club sclub locb  # 指定算法
  python run_bandit_benchmark.py --env heterogeneous  # 换环境
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Ensure bandit_lib is importable when running this script directly
_pkg_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_pkg_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from bandit_lib.agents import AGENT_TABLE as _AGENT_TABLE
from bandit_lib.core.types import SingleRunConfig as ExperimentConfig  # legacy alias
from bandit_lib.experiment.runner import run_experiment_legacy as run_experiment

# ======================================================================
# 算法配置
# ======================================================================

# 每个算法的默认参数
ALGORITHM_CONFIGS: Dict[str, Dict[str, Any]] = {
    # --- 基础 Bandit ---
    "linucb": {
        "type": "contextual",
        "paper": "Li et al., WWW 2010",
        "model_params": {"alpha": 1.0, "reg": 1.0},
    },
    "ucb1": {
        "type": "non-contextual",
        "paper": "Auer et al., 2002",
        "model_params": {},
    },
    "egreedy": {
        "type": "contextual",
        "paper": "Sutton & Barto",
        "model_params": {"epsilon": 0.1},
    },
    "thompson": {
        "type": "contextual",
        "paper": "Agrawal & Goyal, 2013",
        "model_params": {},
    },
    # --- Clustering Bandit ---
    "club": {
        "type": "clustering",
        "paper": "Gentile et al., ICML 2014",
        "model_params": {"alpha": 1.0, "alpha2": 1.0},
    },
    "sclub": {
        "type": "clustering",
        "paper": "Li et al., 2019",
        "model_params": {"alpha": 1.0, "alpha2": 1.0},
    },
    "cofiba": {
        "type": "clustering",
        "paper": "Li et al., 2016",
        "model_params": {"alpha": 1.0, "alpha2": 1.0},
    },
    "locb": {
        "type": "clustering",
        "paper": "Ban & He, 2023",
        "model_params": {"num_seeds": 10, "gamma": 0.5, "alpha": 0.5},
    },
    "unicorn": {
        "type": "clustering",
        "paper": "Li et al., ICLR 2025",
        "model_params": {"alpha": 1.0, "alpha2": 1.0},
    },
    "uniscorn": {
        "type": "clustering",
        "paper": "Li et al., ICLR 2025",
        "model_params": {"alpha": 1.0, "alpha2": 1.0},
    },
    # --- Neural Bandit ---
    "neural_ucb": {
        "type": "neural",
        "paper": "Zhou et al., ICML 2020",
        "model_params": {"hidden": 100, "lam": 1.0, "nu": 0.1, "train_every": 10},
    },
    "eenet": {
        "type": "neural",
        "paper": "Ban et al., ICLR 2022",
        "model_params": {"hidden": 100, "pool_step_size": 100, "train_every": 10},
    },
}


# ======================================================================
# 环境配置
# ======================================================================

ENV_CONFIGS: Dict[str, Dict[str, Any]] = {
    "clustering": {
        "description": "Synthetic multi-user clustering (CLUB/SCLUB standard setting)",
        "env": "clustering",
        "n_arms": 25,
        "dim": 20,
        "n_users": 50,
        "env_params": {
            "n_clusters": 5,
            "total_arms": 200,
            "noise_std": 0.5,
        },
    },
    "clustering_hard": {
        "description": "Hard clustering: more users, smaller gap",
        "env": "clustering",
        "n_arms": 25,
        "dim": 20,
        "n_users": 100,
        "env_params": {
            "n_clusters": 10,
            "total_arms": 500,
            "noise_std": 1.0,
        },
    },
    "heterogeneous": {
        "description": "Heterogeneous item features (diverse arm pool)",
        "env": "heterogeneous",
        "n_arms": 25,
        "dim": 20,
        "n_users": 50,
        "env_params": {},
    },
    "synthetic": {
        "description": "Simple synthetic linear bandit (single user)",
        "env": "synthetic",
        "n_arms": 10,
        "dim": 10,
        "env_params": {"noise_std": 0.5},
    },
}


# ======================================================================
# Benchmark runner
# ======================================================================


def get_available_benchmark_algorithms() -> List[str]:
    """Return algorithm names that are actually available."""
    return [name for name in ALGORITHM_CONFIGS if name in _AGENT_TABLE]


def run_single_algorithm(
    algo_name: str,
    env_config: Dict[str, Any],
    n_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """Run a single algorithm on a given environment."""
    algo_cfg = ALGORITHM_CONFIGS[algo_name]

    cfg = ExperimentConfig(
        agent=algo_name,
        agent_params=algo_cfg["model_params"].copy(),
        env=env_config["env"],
        env_params=env_config.get("env_params", {}),
        n_arms=env_config.get("n_arms", 25),
        dim=env_config.get("dim", 20),
        n_users=env_config.get("n_users", 50),
        n_steps=n_steps,
        seed=seed,
        trackers=["regret", "reward", "time"],
    )

    start = time.time()
    try:
        result = run_experiment(cfg)
        elapsed = time.time() - start

        regret_data = result.get("regret", {})
        reward_data = result.get("reward", {})

        per_step_regret = regret_data.get("per_step_regret")
        cum_regret_arr = np.cumsum(per_step_regret).tolist() if per_step_regret else None
        per_step_reward = reward_data.get("per_step_reward")
        cum_reward_arr = np.cumsum(per_step_reward).tolist() if per_step_reward else None

        return {
            "_success": True,
            "_elapsed": elapsed,
            "agent_name": algo_name,
            "total_reward": float(reward_data.get("cumulative_reward", 0)),
            "total_regret": float(regret_data.get("cumulative_regret", 0)),
            "avg_reward": float(reward_data.get("avg_reward", 0)),
            "avg_regret": float(regret_data.get("avg_regret", 0)),
            "cumulative_regret": cum_regret_arr,
            "cumulative_reward": cum_reward_arr,
        }
    except Exception as e:
        return {
            "_success": False,
            "_error": str(e),
            "_elapsed": time.time() - start,
            "agent_name": algo_name,
        }


def run_benchmark(
    algorithms: Optional[List[str]] = None,
    env_name: str = "clustering",
    n_steps: int = 5000,
    n_repeats: int = 5,
    base_seed: int = 42,
    output_dir: str = "results/benchmark",
) -> Dict[str, Any]:
    """
    Run a full benchmark comparing multiple bandit algorithms.

    Parameters
    ----------
    algorithms : list of str, optional
        Algorithm names. If None, uses all available.
    env_name : str
        Environment preset name.
    n_steps : int
        Steps per run.
    n_repeats : int
        Number of random seed repeats.
    base_seed : int
        Base random seed.
    output_dir : str
        Directory to save results.

    Returns
    -------
    dict
        Benchmark results with per-algorithm metrics.
    """
    available = get_available_benchmark_algorithms()
    if algorithms is None:
        algorithms = available
    else:
        algorithms = [a for a in algorithms if a in available]

    if env_name not in ENV_CONFIGS:
        raise ValueError(f"Unknown env '{env_name}'. Available: {list(ENV_CONFIGS.keys())}")

    env_config = ENV_CONFIGS[env_name]

    print("=" * 70)
    print("  Bandit Algorithm Benchmark")
    print(f"  Environment: {env_name} — {env_config['description']}")
    print(f"  Steps: {n_steps} | Repeats: {n_repeats} | Seed: {base_seed}")
    print(f"  Algorithms ({len(algorithms)}): {', '.join(algorithms)}")
    print("=" * 70)

    all_results: Dict[str, Dict[str, Any]] = {}

    for algo_name in algorithms:
        algo_cfg = ALGORITHM_CONFIGS[algo_name]
        print(f"\n▶ {algo_name:12s}  ({algo_cfg['paper']})")

        run_rewards = []
        run_regrets = []
        run_times = []
        run_regret_curves = []
        successes = 0

        for r in range(n_repeats):
            seed = base_seed + r
            result = run_single_algorithm(algo_name, env_config, n_steps, seed)

            if result["_success"]:
                successes += 1
                cum_reward = result["total_reward"]
                cum_regret = result["total_regret"]
                elapsed = result["_elapsed"]

                run_rewards.append(cum_reward)
                run_regrets.append(cum_regret)
                run_times.append(elapsed)
                if result.get("cumulative_regret") is not None:
                    run_regret_curves.append(result["cumulative_regret"])

                print(
                    f"  Run {r + 1}/{n_repeats}: reward={cum_reward:.1f}  "
                    f"regret={cum_regret:.1f}  time={elapsed:.2f}s"
                )
            else:
                print(f"  Run {r + 1}/{n_repeats}: FAILED — {result['_error']}")

        if successes > 0:
            entry: Dict[str, Any] = {
                "paper": algo_cfg["paper"],
                "type": algo_cfg["type"],
                "successes": successes,
                "total_runs": n_repeats,
                "mean_reward": float(np.mean(run_rewards)),
                "std_reward": float(np.std(run_rewards)),
                "mean_regret": float(np.mean(run_regrets)),
                "std_regret": float(np.std(run_regrets)),
                "mean_time": float(np.mean(run_times)),
            }
            if run_regret_curves:
                curves = np.array(run_regret_curves)
                entry["regret_curve_mean"] = np.mean(curves, axis=0).tolist()
                entry["regret_curve_std"] = np.std(curves, axis=0).tolist()
            all_results[algo_name] = entry
        else:
            all_results[algo_name] = {
                "paper": algo_cfg["paper"],
                "type": algo_cfg["type"],
                "successes": 0,
                "total_runs": n_repeats,
                "error": "All runs failed",
            }

    # Print summary table
    _print_summary(all_results, env_name, n_steps)

    # Plot regret curves
    plot_regret_curves(all_results, env_name, n_steps, output_dir)

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = output_path / f"benchmark_{env_name}_{timestamp}.json"

    save_data = {
        "env_name": env_name,
        "env_config": env_config,
        "n_steps": n_steps,
        "n_repeats": n_repeats,
        "base_seed": base_seed,
        "timestamp": timestamp,
        "results": all_results,
    }
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {result_file}")

    return all_results


def _print_summary(results: Dict[str, Any], env_name: str, n_steps: int) -> None:
    """Print a formatted summary table."""
    print("\n" + "=" * 70)
    print(f"  Benchmark Summary: {env_name} ({n_steps} steps)")
    print("=" * 70)
    print(
        f"{'Algorithm':<14s} {'Type':<12s} {'Reward':>10s} {'Regret':>12s} {'Time(s)':>8s} {'Paper'}"
    )
    print("-" * 70)

    # Sort by mean reward descending
    sorted_algos = sorted(
        results.items(),
        key=lambda x: x[1].get("mean_reward", -1e9),
        reverse=True,
    )

    for name, data in sorted_algos:
        if data["successes"] == 0:
            print(f"{name:<14s} {'FAILED':<12s}")
            continue
        rew = f"{data['mean_reward']:.1f}±{data['std_reward']:.1f}"
        reg = f"{data['mean_regret']:.1f}±{data['std_regret']:.1f}"
        tm = f"{data['mean_time']:.2f}"
        print(f"{name:<14s} {data['type']:<12s} {rew:>10s} {reg:>12s} {tm:>8s} {data['paper']}")

    print("=" * 70)
    if sorted_algos and sorted_algos[0][1]["successes"] > 0:
        best = sorted_algos[0][0]
        print(f"🏆 Best algorithm: {best} (highest cumulative reward)")


def plot_regret_curves(
    results: Dict[str, Any],
    env_name: str,
    n_steps: int,
    output_dir: str = "results/benchmark",
) -> Optional[str]:
    """Plot cumulative regret curves for all algorithms and save as PNG."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    steps = np.arange(1, n_steps + 1)

    # Color cycle for algorithms
    colors = plt.cm.tab10.colors
    plotted = 0

    sorted_algos = sorted(
        results.items(),
        key=lambda x: x[1].get("mean_regret", 1e9),
    )

    for name, data in sorted_algos:
        if data.get("successes", 0) == 0:
            continue
        curve_mean = data.get("regret_curve_mean")
        if curve_mean is None:
            continue
        curve_mean = np.array(curve_mean)
        curve_std = np.array(data.get("regret_curve_std", np.zeros_like(curve_mean)))

        color = colors[plotted % len(colors)]
        label = f"{name} ({data['mean_regret']:.1f}±{data['std_regret']:.1f})"
        ax.plot(steps[: len(curve_mean)], curve_mean, label=label, color=color, linewidth=1.5)
        if curve_std.sum() > 0:
            ax.fill_between(
                steps[: len(curve_mean)],
                curve_mean - curve_std,
                curve_mean + curve_std,
                alpha=0.15,
                color=color,
            )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("No regret curves available to plot.")
        return None

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Cumulative Regret", fontsize=12)
    ax.set_title(f"Bandit Algorithm Comparison — {env_name} ({n_steps} steps)", fontsize=13)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = output_path / f"regret_curve_{env_name}_{timestamp}.png"
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)
    print(f"📈 Regret curve saved to: {plot_file}")
    return str(plot_file)


def list_algorithms():
    """Print all available algorithms and their details."""
    available = get_available_benchmark_algorithms()
    all_algos = list(ALGORITHM_CONFIGS.keys())

    print("=" * 70)
    print("  Available Bandit Algorithms")
    print("=" * 70)
    print(f"{'Name':<14s} {'Type':<12s} {'Status':<10s} {'Paper'}")
    print("-" * 70)

    for name in all_algos:
        cfg = ALGORITHM_CONFIGS[name]
        status = "✅" if name in available else "❌ (missing)"
        print(f"{name:<14s} {cfg['type']:<12s} {status:<10s} {cfg['paper']}")

    print("-" * 70)
    print(f"Total: {len(available)}/{len(all_algos)} algorithms available")
    print()
    print("Open-source repositories in workspace:")
    repos = [
        ("LOCB/", "Ban & He 2023", "Local Clustering in Contextual MAB"),
        ("EE-Net-ICLR-2022/", "Ban et al. 2022", "EE-Net Neural Bandits"),
        ("MuFasa/", "Ban et al. 2021", "Multi-facet Contextual Bandits"),
        ("PRB/", "Ban et al. 2024", "PageRank Bandits for Link Prediction"),
        ("OnlineClusteringOfBandits/", "Gentile et al. 2014", "CLUB/COFIBA/SCLUB"),
        ("ICLR2025Demystifying/", "Li et al. 2025", "UniCLUB/UniSCLUB"),
        ("CNN-UCB/", "Zhou et al. 2020", "NeuralUCB/NeuralTS"),
        ("NeuralUCB/", "Zhou et al. 2020", "Neural UCB"),
        ("ConLinUCB/", "-", "ConLinUCB"),
        ("ConUCB/", "-", "ConUCB"),
        ("OfflineClusteringBandit-master/", "Liu et al. 2025", "Offline Clustering"),
        ("clustering-master/", "-", "Clustering framework"),
    ]
    for path, paper, desc in repos:
        exists = "✅" if os.path.isdir(os.path.join(os.path.dirname(__file__), path)) else "❌"
        print(f"  {exists} {path:<36s} {paper:<22s} {desc}")


# ======================================================================
# CLI
# ======================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Bandit Algorithm Benchmark — 统一评估各类 bandit 算法性能",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "list", "quick"],
        default="benchmark",
        help="benchmark=完整测试, list=列出算法, quick=快速测试",
    )
    parser.add_argument(
        "--algorithms",
        "-a",
        nargs="+",
        default=None,
        help="指定算法 (如: club sclub locb linucb)",
    )
    parser.add_argument(
        "--env",
        "-e",
        default="clustering",
        choices=list(ENV_CONFIGS.keys()),
        help="环境名称",
    )
    parser.add_argument(
        "--steps",
        "-n",
        type=int,
        default=5000,
        help="每次运行步数",
    )
    parser.add_argument(
        "--repeats",
        "-r",
        type=int,
        default=5,
        help="重复次数",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="基础随机种子",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="results/benchmark",
        help="结果输出目录",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速测试模式 (1000步, 2次重复)",
    )

    args = parser.parse_args()

    if args.mode == "list":
        list_algorithms()
        return

    if args.quick or args.mode == "quick":
        args.steps = 1000
        args.repeats = 2

    run_benchmark(
        algorithms=args.algorithms,
        env_name=args.env,
        n_steps=args.steps,
        n_repeats=args.repeats,
        base_seed=args.seed,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
