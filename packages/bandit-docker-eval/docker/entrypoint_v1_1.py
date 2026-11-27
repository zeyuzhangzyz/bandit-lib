#!/usr/bin/env python3
"""Docker entrypoint for frozen Docker eval v1.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bandit_docker_eval.contracts.v1_1 import (
    ALL_PERSPECTIVES,
    numpy_json_default,
    print_summary,
    run_evaluation,
)

BUNDLED_DATA_DIR = Path("/app/benchmark_data")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="bandit_lib Docker evaluation entrypoint (v1.1)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="synthetic",
        help=(
            "Dataset name. Built-ins are movielens, yelp, lastfm, synthetic; "
            "custom names can be registered via --dataset-module."
        ),
    )
    parser.add_argument("--data-dir", default=None, help="Local data path (overrides bundled data)")
    parser.add_argument("--agents", nargs="+", default=["linucb", "ucb1", "egreedy"])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--n-arms", type=int, default=10)
    parser.add_argument("--n-users", type=int, default=0)
    parser.add_argument("--n-items", type=int, default=0)
    parser.add_argument("--dim", type=int, default=0)
    parser.add_argument(
        "--reward-mode",
        choices=["lookup", "linear"],
        default="lookup",
        help="Reward protocol for real-data evaluation",
    )
    parser.add_argument(
        "--perspectives",
        nargs="+",
        default=["reward", "regret", "efficiency", "ranking"],
        choices=ALL_PERSPECTIVES,
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dataset-params-json", default=None)
    parser.add_argument("--agent-params-json", default=None)
    parser.add_argument(
        "--arrival-name",
        default="uniform",
        help="Step-mode user-arrival model.",
    )
    parser.add_argument(
        "--arrival-params-json",
        default=None,
        help="JSON dict forwarded as kwargs to the step-mode arrival model.",
    )
    parser.add_argument(
        "--agent-module",
        nargs="+",
        default=None,
        help="Modules to import so their agents self-register into bandit_docker_eval.AGENT_REGISTRY",
    )
    parser.add_argument(
        "--arrival-module",
        nargs="+",
        default=None,
        help="Modules to import so their arrival models self-register.",
    )
    parser.add_argument(
        "--dataset-module",
        nargs="+",
        default=None,
        help="Modules to import so their datasets self-register via register_dataset().",
    )
    parser.add_argument(
        "--mode",
        choices=["step", "round"],
        default="step",
        help="Evaluation loop mode. 'round' samples a participating user subset each round.",
    )
    parser.add_argument(
        "--participation-name",
        default=None,
        help="Registered ParticipationModel name (required when --mode=round).",
    )
    parser.add_argument(
        "--participation-params-json",
        default=None,
        help="JSON dict forwarded as kwargs to the participation model constructor.",
    )
    parser.add_argument(
        "--participation-module",
        nargs="+",
        default=None,
        help="Modules to import so their participation models self-register.",
    )
    parser.add_argument(
        "--update-at",
        choices=["immediate", "round_end"],
        default="round_end",
        help="When to apply agent updates in round mode.",
    )
    args = parser.parse_args()

    dataset_params = json.loads(args.dataset_params_json) if args.dataset_params_json else None
    agent_params = json.loads(args.agent_params_json) if args.agent_params_json else None
    arrival_params = json.loads(args.arrival_params_json) if args.arrival_params_json else None
    participation_params = (
        json.loads(args.participation_params_json) if args.participation_params_json else None
    )

    if args.agent_module:
        import importlib

        for mod in args.agent_module:
            importlib.import_module(mod)
    if args.arrival_module:
        import importlib

        for mod in args.arrival_module:
            importlib.import_module(mod)
    if args.dataset_module:
        import importlib

        for mod in args.dataset_module:
            importlib.import_module(mod)
    if args.participation_module:
        import importlib

        for mod in args.participation_module:
            importlib.import_module(mod)

    if args.mode == "round" and not args.participation_name:
        parser.error("--mode=round requires --participation-name")

    report = run_evaluation(
        dataset=args.dataset,
        agents=args.agents,
        n_steps=args.steps,
        n_runs=args.runs,
        n_arms=args.n_arms,
        n_users=args.n_users,
        n_items=args.n_items,
        dim=args.dim or None,
        data_dir=args.data_dir,
        dataset_params=dataset_params,
        agent_params=agent_params,
        perspectives=args.perspectives,
        seeds=args.seeds,
        reward_mode=args.reward_mode,
        arrival_name=args.arrival_name,
        arrival_params=arrival_params,
        mode=args.mode,
        participation_name=args.participation_name,
        participation_params=participation_params,
        update_at=args.update_at,
        bundled_data_dir=BUNDLED_DATA_DIR,
        search_preprocessed=False,
        fallback_data_dir="/data",
        log_to_stderr=True,
    )

    print_summary(report)
    json_output = json.dumps(report, indent=2, default=numpy_json_default)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json_output, encoding="utf-8")
        print(f"Report saved to {args.output}")
    else:
        print(json_output)


if __name__ == "__main__":
    main()
