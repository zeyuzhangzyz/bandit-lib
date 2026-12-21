"""
Command-line interface for bandit_lib.

Usage:
    bandit-lib run campaign.yaml --jobs 8          # config-file campaign (resumable)
    bandit-lib report results/<name> --baseline linucb --plot curves.png
    bandit-lib run --agents linucb ucb1 --env synthetic --steps 5000
    bandit-lib compare linucb club sclub --env clustering
    bandit-lib list
    bandit-lib info linucb
"""

import argparse

from .agents import AGENT_TABLE
from .envs import ENV_TABLE
from .evaluation.visualization import generate_summary_table
from .experiment.exploration import run_exploration_benchmark
from .experiment.runner import compare_agents, run_ablation, run_experiment


def list_all(args):
    """List available agents and/or environments."""
    if getattr(args, "plugin", None):
        from .experiment.plugins import load_plugins

        for plugin in load_plugins(args.plugin):
            print(f"loaded plugin {plugin['name']} ({plugin['sha256'][:12]})")
    show_agents = getattr(args, "agents", False)
    show_envs = getattr(args, "envs", False)
    show_metrics = getattr(args, "metrics", False)
    # Default: show everything when no flag is given.
    if not (show_agents or show_envs or show_metrics):
        show_agents = show_envs = show_metrics = True
    if show_agents:
        _print_agents()
    if show_envs:
        _print_envs()
    if show_metrics:
        _print_metrics()


def _print_metrics():
    """Print metric names accepted by campaigns."""
    from .experiment.registry import Registry
    from .experiment.runner import BUILTIN_METRICS

    print("\nAvailable Metrics:")
    print("-" * 50)
    for name in sorted(set(BUILTIN_METRICS) | set(Registry.list_trackers())):
        print(f"  + {name}")


def _print_agents():
    """Print available agents."""
    print("\nAvailable Agents:")
    print("-" * 50)

    categories = {
        "Classical": [
            "greedy_global",
            "greedy_input",
            "linucb",
            "linucb_global",
            "linucb_ind",
            "linucb_input",
            "ucb1",
            "egreedy",
            "thompson",
        ],
        "Offline": ["periodic_offline"],
        "Clustering": [
            "club",
            "lc_club_l",
            "lc_club_l_pw",
            "lc_club_u",
            "phase_lc_club_l",
            "sclub",
            "cofiba",
            "unicorn",
            "uniscorn",
            "locb",
            "oracle",
            "oracle_cluster",
        ],
        "Neural": [
            "neural_ucb",
            "neural_ucb_ind",
            "eenet",
            "neural_ts",
            "neural_epsilon",
            "cnn_ucb",
            "cnn_ts",
            "cnn_epsilon",
        ],
        "Released-code presets": [
            "linucb_ind_released",
            "linucb_global_released",
            "club_released",
            "unicorn_released",
            "sclub_released",
            "uniscorn_released",
            "locb_released",
        ],
    }

    # Use ASCII markers on encodings that cannot represent Unicode check marks

    ok, fail = "+", "-"
    listed = set()
    for category, agents in categories.items():
        print(f"\n{category}:")
        for agent in agents:
            listed.add(agent)
            if agent in AGENT_TABLE:
                print(f"  {ok} {agent}")
            else:
                print(f"  {fail} {agent} (not implemented)")

    # Anything registered in AGENT_TABLE but not covered by a category above
    # still needs to show up here — otherwise `list --agents` silently hides
    # real agents whenever one is added without also updating this file.
    uncategorized = sorted(set(AGENT_TABLE) - listed)
    if uncategorized:
        print("\nOther:")
        for agent in uncategorized:
            print(f"  {ok} {agent}")


def _print_envs():
    """Print available environments."""
    print("\nAvailable Environments:")
    print("-" * 50)

    env_descriptions = {
        "synthetic": "Synthetic linear contextual bandit",
        "clustering": "Multi-user clustering bandit",
        "heterogeneous": "Heterogeneous item features",
        "real_data": "Real-world dataset wrapper",
        "bandit_dataset": "Bandit dataset environment",
    }


    ok, fail = "+", "-"
    for env_name, desc in env_descriptions.items():
        if env_name in ENV_TABLE:
            print(f"  {ok} {env_name:<15} - {desc}")
        else:
            print(f"  {fail} {env_name:<15} - {desc} (not implemented)")
    for env_name in sorted(set(ENV_TABLE) - set(env_descriptions)):
        doc = (getattr(ENV_TABLE[env_name], "__doc__", None) or "").strip().splitlines()
        print(f"  {ok} {env_name:<15} - {doc[0] if doc else 'registered environment'}")


def run_campaign_cli(args):
    """``bandit-lib run campaign.yaml``: expand, skip finished tasks, run the rest."""
    from .experiment.campaign import apply_overrides, load_spec, run_campaign

    spec = apply_overrides(load_spec(args.config), args.set or [])
    if args.plugin:
        spec["plugins"] = list(spec.get("plugins") or []) + list(args.plugin)
    state = run_campaign(
        spec,
        output=args.output or "results",
        jobs=args.jobs or 1,
        shard=args.shard,
        force=args.force,
        dry_run=args.dry_run,
    )
    if not args.dry_run and state.done < state.total:
        raise RuntimeError(f"{state.total - state.done} task(s) did not finish")


def tune(args):
    from .experiment.campaign import apply_overrides, load_spec
    from .experiment.compass import tune_campaign

    directory = tune_campaign(
        apply_overrides(load_spec(args.config), args.set or []),
        budget=args.budget, validation_seeds=args.validation_seeds, test_seeds=args.test_seeds,
        jobs=args.jobs, output=args.output,
    )
    print(f"Selected parameters: {directory.parent / 'selection.json'}")
    print(f"Held-out results: {directory}")


def report(args):
    """``bandit-lib report results/<name>``: table, CSV and curves from task records."""
    from .experiment.campaign import report_campaign

    report_campaign(
        args.directory,
        metric=args.metric,
        baseline=args.baseline,
        csv_path=args.csv,
        plot_path=args.plot,
    )


def show_info(args):
    """Show information about a specific agent."""
    agent_name = args.agent

    from .agents import AGENT_TABLE

    if agent_name not in AGENT_TABLE:
        print(f"Error: Unknown agent '{agent_name}'")
        print(f"Available: {list(AGENT_TABLE.keys())}")
        return
    agent_cls = AGENT_TABLE[agent_name]

    print(f"\nAgent: {agent_name}")
    print("=" * 50)

    # Get docstring
    if agent_cls.__doc__:
        print(agent_cls.__doc__.strip())

    print("\nParameters:")
    try:
        from .agents.params import iter_param_rows

        rows = list(iter_param_rows(agent_cls))
    except Exception:
        rows = []

    if rows:
        print("  n_arms: required")
        print("  dim: required")
        for name, default, desc in rows:
            suffix = f"  # {desc}" if desc else ""
            print(f"  {name}: {default}{suffix}")
        return

    # Fallback for agents that do not yet declare PARAMS
    import inspect

    sig = inspect.signature(agent_cls.__init__)
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        default = param.default if param.default != inspect.Parameter.empty else "required"
        print(f"  {name}: {default}")


_CLI_UNSUPPORTED_ENVS = {"real_data", "bandit_dataset"}


def _check_env_cli(env: str) -> None:
    if env in _CLI_UNSUPPORTED_ENVS:
        print(f"Error: '{env}' requires a DataBundle and is not available via CLI.")
        print("Use the Python API or web dashboard instead.")
        raise SystemExit(1)


def run(args):
    """Run an experiment: a campaign file if one is given, else the flag interface."""
    if getattr(args, "config", None):
        return run_campaign_cli(args)
    if args.set or args.shard or args.dry_run or args.force:
        raise ValueError("--set, --shard, --dry-run and --force need a campaign file")
    agents = args.agents or ["linucb"]
    env = args.env or "synthetic"
    _check_env_cli(env)
    n_steps = args.steps or 5000
    n_runs = args.runs or 5

    # Parse agent params
    agent_params = {}
    if args.params:
        for p in args.params:
            key, value = p.split("=", 1)
            agent, param = key.split(".")
            if agent not in agent_params:
                agent_params[agent] = {}
            # Try to parse as number
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
            agent_params[agent][param] = value

    result = run_experiment(
        agents=agents,
        env=env,
        n_steps=n_steps,
        n_runs=n_runs,
        agent_params=agent_params,
        n_arms=args.n_arms,
        dim=args.dim,
        metrics=args.metrics,
        parallel=args.parallel,
        n_jobs=args.jobs or 2,
        save_dir=args.output,
        plot=args.plot,
        verbose=args.verbose,
    )

    # Print summary
    summary = {}
    for agent in agents:
        summary[agent] = result.get_summary(agent)

    print("\n" + generate_summary_table(summary))


def compare(args):
    """Compare multiple agents."""
    _check_env_cli(args.env)
    compare_agents(
        agent_names=args.agents,
        env=args.env,
        n_steps=args.steps,
        n_runs=args.runs,
    )


def ablation(args):
    """Run ablation study."""
    _check_env_cli(args.env)
    values = []
    for v in args.values:
        try:
            values.append(int(v))
        except ValueError:
            try:
                values.append(float(v))
            except ValueError:
                values.append(v)

    results = run_ablation(
        agent_name=args.agent,
        param_name=args.param,
        param_values=values,
        env=args.env,
        n_steps=args.steps,
        n_runs=args.runs,
    )

    # Print results
    print("\nAblation Results:")
    print("-" * 50)
    print(f"{'Value':<15} {'Regret':>12} {'Reward':>12}")
    print("-" * 50)
    for value, summary in results.items():
        reg = summary.get("regret_mean", 0)
        rew = summary.get("reward_mean", 0)
        print(f"{value:<15} {reg:>12.2f} {rew:>12.2f}")


def explore(args):
    """Run exploration hyperparameter benchmark."""
    _check_env_cli(args.env)
    agents = args.agents or ["linucb", "ucb1", "egreedy", "thompson"]
    report = run_exploration_benchmark(
        agents=agents,
        env=args.env,
        n_steps=args.steps,
        n_runs=args.runs,
        n_arms=args.n_arms,
        dim=args.dim,
        parallel=args.parallel,
        n_jobs=args.jobs,
        verbose=args.verbose,
    )

    print("\nBest exploration config by agent:")
    print("-" * 60)
    for agent, best in sorted(report.best_by_agent.items()):
        print(
            f"{agent:<12} {best['param']}={best['value']:<8} "
            f"regret={best['cumulative_regret']:.3f} reward={best['cumulative_reward']:.3f}"
        )

    if args.output:
        from pathlib import Path

        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        json_path = report.save_json(out / "exploration_report.json")
        md_path = out / "exploration_report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(report.to_markdown())
        print(f"\nSaved:\n  {json_path}\n  {md_path}")


def _docker_available() -> bool:
    """Deprecated — moved to ``bandit_docker_eval.util.docker_available``.

    Kept as a back-compat shim; the evaluation harness uses the new location.
    """
    try:
        from bandit_docker_eval.util import docker_available

        return docker_available()
    except ImportError:
        import shutil
        import subprocess

        if not shutil.which("docker"):
            return False
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
            return r.returncode == 0
        except Exception:
            return False


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="bandit_lib - General Bandit Algorithm Comparison Library",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List command
    list_parser = subparsers.add_parser("list", help="List available agents and environments")
    list_parser.add_argument("--agents", action="store_true", help="List agents")
    list_parser.add_argument("--envs", action="store_true", help="List environments")
    list_parser.add_argument(
        "--metrics", action="store_true", help="List metrics (registered trackers)"
    )
    list_parser.add_argument(
        "--plugin", action="append", metavar="FILE_OR_MODULE",
        help="Import a plugin first so its agents, environments and metrics are listed",
    )
    list_parser.set_defaults(func=list_all)

    # Info command
    info_parser = subparsers.add_parser("info", help="Show agent information")
    info_parser.add_argument("agent", help="Agent name")
    info_parser.set_defaults(func=show_info)

    from .experiment.lc_club import STAGES, reproduce_lc_club

    paper = subparsers.add_parser("reproduce", help="Run an official paper protocol")
    paper.add_argument("paper", choices=["lc-club"])
    paper.add_argument("--paper-dir", required=True, help="Trusted local LC-CLUB repository")
    paper.add_argument("--stage", choices=STAGES, default="reference")
    paper.add_argument("--full", action="store_true", help="Run the full paper horizon (expensive)")
    paper.add_argument("--output", default="results/lc_club_paper")
    paper.add_argument("--jobs", type=int, default=1)
    paper.add_argument("--python", help="Paper environment Python path (default: isolated uv)")
    paper.add_argument("--dry-run", action="store_true", help="Show commands without running them")
    paper.set_defaults(func=lambda a: reproduce_lc_club(
        a.paper_dir, stage=a.stage, output=a.output, jobs=a.jobs, full=a.full,
        python=a.python, dry_run=a.dry_run,
    ))

    tuning = subparsers.add_parser("tune", help="Tune a campaign and evaluate on held-out seeds")
    tuning.add_argument("config", help="Campaign containing compass.parameters")
    tuning.add_argument("--method", choices=["compass"], default="compass")
    tuning.add_argument("--budget", type=int, default=10, help="Maximum configurations per tuned agent")
    tuning.add_argument("--validation-seeds", default="110-112")
    tuning.add_argument("--test-seeds", default="210-214")
    tuning.add_argument("--set", nargs="+", metavar="PATH=VALUE")
    tuning.add_argument("--jobs", type=int, default=1)
    tuning.add_argument("--output", default="results")
    tuning.set_defaults(func=tune)

    # Run command
    run_parser = subparsers.add_parser(
        "run",
        help="Run an experiment (a campaign file, or agents given by flags)",
        description=(
            "With a campaign file (YAML/JSON), every (setting, agent, seed) task is written to "
            "<output>/<name>/tasks/ and finished tasks are skipped on the next call. "
            "See configs/campaign_example.yaml."
        ),
    )
    run_parser.add_argument("config", nargs="?", help="Campaign file (YAML or JSON)")
    run_parser.add_argument(
        "--set",
        nargs="+",
        metavar="PATH=VALUE",
        help="Override campaign entries, e.g. env.params.n_users=1000 seeds=0-9 "
        "sweep.agents.club.alpha=[0.5,1]",
    )
    run_parser.add_argument("--shard", metavar="I/N", help="Run only shard I of N (1-based)")
    run_parser.add_argument(
        "--plugin", action="append", metavar="FILE_OR_MODULE",
        help="Python file or module that registers agents, environments or metrics "
        "(repeatable; adds to the campaign's plugins:)",
    )
    run_parser.add_argument(
        "--dry-run", action="store_true", help="List the tasks without running them"
    )
    run_parser.add_argument(
        "--force", action="store_true", help="Rerun tasks that already have results"
    )
    run_parser.add_argument("--agents", "-a", nargs="+", help="Agent names")
    run_parser.add_argument("--env", "-e", default="synthetic", help="Environment name")
    run_parser.add_argument("--steps", "-n", type=int, default=5000, help="Number of steps")
    run_parser.add_argument("--runs", "-r", type=int, default=5, help="Number of runs")
    run_parser.add_argument("--n-arms", type=int, default=10, help="Number of arms")
    run_parser.add_argument("--dim", type=int, default=20, help="Feature dimension")
    run_parser.add_argument(
        "--metrics", nargs="+", default=["regret", "reward", "time"], help="Metrics"
    )
    run_parser.add_argument("--parallel", action="store_true", help="Enable parallel execution")
    run_parser.add_argument(
        "--jobs", type=int, help="Parallel workers (campaign default 1, flag interface 2)"
    )
    run_parser.add_argument(
        "--params", "-p", nargs="+", help="Agent parameters (e.g., linucb.alpha=2.0)"
    )
    run_parser.add_argument(
        "--output", "-o", help="Output directory (campaign default: results)"
    )
    run_parser.add_argument("--no-plot", dest="plot", action="store_false", help="Skip plotting")
    run_parser.add_argument("--verbose", action="store_true", help="Verbose run logs")
    run_parser.set_defaults(plot=True)
    run_parser.set_defaults(func=run)

    # Report command
    report_parser = subparsers.add_parser(
        "report", help="Summarise a campaign: table (mean ± SE), CSV and curves"
    )
    report_parser.add_argument("directory", help="Campaign result directory, results/<name>")
    report_parser.add_argument(
        "--metric",
        default="regret.cumulative_regret",
        help="Final metric to tabulate (default regret.cumulative_regret)",
    )
    report_parser.add_argument(
        "--baseline", help="Agent label for paired changes, e.g. linucb"
    )
    report_parser.add_argument("--csv", help="Also write the table as CSV")
    report_parser.add_argument("--plot", help="Also plot cumulative curves (PNG/PDF)")
    report_parser.set_defaults(func=report)

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare agents")
    compare_parser.add_argument("agents", nargs="+", help="Agent names")
    compare_parser.add_argument("--env", "-e", default="synthetic", help="Environment")
    compare_parser.add_argument("--steps", "-n", type=int, default=5000, help="Steps")
    compare_parser.add_argument("--runs", "-r", type=int, default=5, help="Runs")
    compare_parser.set_defaults(func=compare)

    # Ablation command
    ablation_parser = subparsers.add_parser("ablation", help="Run ablation study")
    ablation_parser.add_argument("agent", help="Agent name")
    ablation_parser.add_argument("param", help="Parameter name")
    ablation_parser.add_argument("values", nargs="+", help="Parameter values")
    ablation_parser.add_argument("--env", "-e", default="synthetic", help="Environment")
    ablation_parser.add_argument("--steps", "-n", type=int, default=5000, help="Steps")
    ablation_parser.add_argument("--runs", "-r", type=int, default=5, help="Runs")
    ablation_parser.set_defaults(func=ablation)

    # Exploration command
    explore_parser = subparsers.add_parser(
        "explore",
        help="Benchmark exploration hyperparameters for classical agents",
    )
    explore_parser.add_argument(
        "--agents",
        nargs="+",
        default=["linucb", "ucb1", "egreedy", "thompson"],
        help="Agents to include",
    )
    explore_parser.add_argument("--env", "-e", default="synthetic", help="Environment")
    explore_parser.add_argument("--steps", "-n", type=int, default=2000, help="Steps")
    explore_parser.add_argument("--runs", "-r", type=int, default=3, help="Runs")
    explore_parser.add_argument("--n-arms", type=int, default=10, help="Number of arms")
    explore_parser.add_argument("--dim", type=int, default=20, help="Feature dimension")
    explore_parser.add_argument("--parallel", action="store_true", help="Enable parallel")
    explore_parser.add_argument("--jobs", type=int, default=2, help="Parallel workers")
    explore_parser.add_argument("--output", "-o", help="Output directory for reports")
    explore_parser.add_argument("--verbose", action="store_true", help="Verbose run logs")
    explore_parser.set_defaults(func=explore)

    # Docker evaluation is exposed by the separately versioned ``bandit-eval``
    # CLI in the monorepo's ``bandit-docker-eval`` package.
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # Execute command
    if hasattr(args, "func"):
        try:
            args.func(args)
        except Exception as exc:
            import sys as _sys

            print(f"Error: {exc}", file=_sys.stderr)
            _sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
