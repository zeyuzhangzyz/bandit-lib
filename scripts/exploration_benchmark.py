"""
Example: experiment-driven exploration tuning benchmark.

Run:
    python examples/exploration_benchmark.py
"""

from __future__ import annotations

from pathlib import Path

try:
    from bandit_lib.experiment.exploration import run_exploration_benchmark
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bandit_lib.experiment.exploration import run_exploration_benchmark


def main() -> None:
    report = run_exploration_benchmark(
        agents=["linucb", "ucb1", "egreedy", "thompson"],
        env="synthetic",
        n_steps=500,
        n_runs=3,
        verbose=False,
    )

    out = Path("results/exploration_benchmark")
    out.mkdir(parents=True, exist_ok=True)
    json_path = report.save_json(out / "report.json")
    md_path = out / "report.md"
    md_path.write_text(report.to_markdown(), encoding="utf-8")

    print("Best by agent:")
    for agent, best in sorted(report.best_by_agent.items()):
        print(
            f"  {agent:10s} {best['param']}={best['value']:<6} "
            f"regret={best['cumulative_regret']:.3f} reward={best['cumulative_reward']:.3f}"
        )
    print(f"\nSaved:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    main()
