"""
End-to-end demo for an exploration-first research pipeline.

This demo:
1) runs exploration benchmark on multiple environments,
2) exports JSON + Markdown reports,
3) prints a compact summary for paper drafting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

try:
    from bandit_lib.experiment.exploration import run_exploration_benchmark
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bandit_lib.experiment.exploration import run_exploration_benchmark


def run_for_env(env: str, out_root: Path) -> Dict[str, Dict]:
    report = run_exploration_benchmark(
        agents=["linucb", "ucb1", "egreedy", "thompson"],
        env=env,
        n_steps=300,
        n_runs=3,
        n_arms=12,
        dim=10,
        parallel=False,
        verbose=False,
    )
    out_dir = out_root / env
    out_dir.mkdir(parents=True, exist_ok=True)
    report.save_json(out_dir / "exploration_report.json")
    (out_dir / "exploration_report.md").write_text(report.to_markdown(), encoding="utf-8")
    return report.best_by_agent


def main() -> None:
    out_root = Path("results/research_demo")
    out_root.mkdir(parents=True, exist_ok=True)

    envs: List[str] = ["synthetic", "clustering"]
    all_best: Dict[str, Dict[str, Dict]] = {}
    for env in envs:
        all_best[env] = run_for_env(env, out_root)

    print("=== Exploration Best Config Summary ===")
    for env in envs:
        print(f"\n[{env}]")
        for agent, best in sorted(all_best[env].items()):
            print(
                f"  {agent:10s} {best['param']}={best['value']:<6} "
                f"regret={best['cumulative_regret']:.3f} reward={best['cumulative_reward']:.3f}"
            )
    print(f"\nReports saved in: {out_root}")


if __name__ == "__main__":
    main()
