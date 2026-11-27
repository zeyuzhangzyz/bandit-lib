#!/usr/bin/env python3
"""Docker entrypoint for fair benchmark execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bandit_docker_eval.runtime import (
    ALL_PERSPECTIVES,
    numpy_json_default,
    print_summary,
    run_evaluation,
)

BUNDLED_DATA_DIR = Path("/app/benchmark_data")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="bandit_lib Docker evaluation entrypoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="synthetic",
        help=(
            "Dataset name. Built-ins are movielens, yelp, lastfm, "
            "amazon_reviews_2023, kuairec, synthetic; custom names can be "
            "registered via --dataset-module."
        ),
    )
    parser.add_argument("--data-dir", default=None, help="Local data path (overrides bundled data)")
    parser.add_argument("--agents", nargs="+", default=["linucb", "ucb1", "egreedy"])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--n-arms", type=int, default=10)
    parser.add_argument(
        "--n-users", type=int, default=0, help="Subsample to N users (0 = use full data)"
    )
    parser.add_argument(
        "--n-items", type=int, default=0, help="Subsample to N items (0 = use full data)"
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=0,
        help="Feature dimension (0 = use data-native dimension)",
    )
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
    parser.add_argument(
        "--include-run-records",
        action="store_true",
        help="Include raw per-seed records for host-side isolated aggregation.",
    )
    parser.add_argument(
        "--dataset-params-json",
        default=None,
        help="JSON object of dataset-specific parameters",
    )
    parser.add_argument(
        "--agent-params-json",
        default=None,
        help="JSON object mapping agent name to extra constructor kwargs",
    )
    parser.add_argument(
        "--arrival-name",
        default="uniform",
        help=(
            "Step-mode user-arrival model: uniform, round_robin, zipf, periodic, "
            "bursty, frequency, probability/weighted, or a custom registered name."
        ),
    )
    parser.add_argument(
        "--arrival-params-json",
        default=None,
        help="JSON object forwarded as kwargs to the step-mode arrival model.",
    )
    parser.add_argument(
        "--agent-module",
        nargs="+",
        default=None,
        help=(
            "Python modules to import *before* evaluation so their agents "
            "self-register (e.g. 'my_pkg.agents'). "
            "bandit_lib.agents is auto-loaded when available."
        ),
    )
    parser.add_argument(
        "--arrival-module",
        nargs="+",
        default=None,
        help="Modules to import so their arrival models self-register via register_arrival().",
    )
    parser.add_argument(
        "--dataset-module",
        nargs="+",
        default=None,
        help="Modules to import so their datasets self-register via register_dataset().",
    )
    parser.add_argument(
        "--mode",
        choices=["step", "round", "task_set", "replay"],
        default="step",
        help=(
            "Evaluation loop. 'step' = one user per environment step (default). "
            "'round' = each of --steps rounds is a discrete time slot, a random "
            "user subset participates, and the agent is updated at --update-at "
            "granularity; 'task_set' uses arbitrary active task sets; 'replay' "
            "consumes chronological logged bandit feedback."
        ),
    )
    parser.add_argument(
        "--participation-name",
        default=None,
        help=(
            "Per-slot user-participation model (round mode). Built-in names: "
            "bernoulli_uniform, bernoulli_distribution, empirical_frequency. "
            "Custom names must be exposed via --participation-module."
        ),
    )
    parser.add_argument(
        "--participation-params-json",
        default=None,
        help="JSON object of participation-model parameters (e.g. '{\"p\":0.1}').",
    )
    parser.add_argument(
        "--update-at",
        choices=["immediate", "round_end"],
        default="round_end",
        help=(
            "When round-mode agents see updates. 'round_end' (default) batches "
            "the slot's interactions then calls update_batch once per "
            "non-empty slot. 'immediate' updates after every participant "
            "within the slot."
        ),
    )
    parser.add_argument("--feedback-json", default=None)
    parser.add_argument(
        "--participation-module",
        nargs="+",
        default=None,
        help=(
            "Python modules to import *before* evaluation so their participation "
            "models self-register via register_participation()."
        ),
    )
    parser.add_argument("--task-schedule-name", default=None)
    parser.add_argument("--task-schedule-params-json", default=None)
    parser.add_argument("--task-schedule-seed", type=int, default=None)
    parser.add_argument("--task-set-n-rounds", type=int, default=None)
    parser.add_argument("--decision-barrier", choices=["task_set", "event"], default="task_set")
    parser.add_argument(
        "--feedback-release", choices=["task_set_end", "event"], default="task_set_end"
    )
    parser.add_argument("--require-native-batch", action="store_true")
    parser.add_argument("--replay-config-json", default=None)
    parser.add_argument("--task-schedule-module", nargs="+", default=None)
    parser.add_argument("--environment-name", default=None)
    parser.add_argument("--environment-params-json", default=None)
    parser.add_argument("--environment-module", nargs="+", default=None)
    args = parser.parse_args()
    dataset_params = json.loads(args.dataset_params_json) if args.dataset_params_json else None
    agent_params = json.loads(args.agent_params_json) if args.agent_params_json else None
    arrival_params = json.loads(args.arrival_params_json) if args.arrival_params_json else None
    participation_params = (
        json.loads(args.participation_params_json) if args.participation_params_json else None
    )
    feedback_policy = json.loads(args.feedback_json) if args.feedback_json else None
    task_schedule_params = (
        json.loads(args.task_schedule_params_json) if args.task_schedule_params_json else None
    )
    environment_params = (
        json.loads(args.environment_params_json) if args.environment_params_json else None
    )
    replay_config = (
        json.loads(args.replay_config_json) if args.replay_config_json else None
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

    if args.task_schedule_module or args.environment_module:
        import importlib

        for mod in (args.task_schedule_module or []) + (args.environment_module or []):
            importlib.import_module(mod)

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
        feedback_policy=feedback_policy,
        task_schedule_name=args.task_schedule_name,
        task_schedule_params=task_schedule_params,
        task_schedule_seed=args.task_schedule_seed,
        task_set_n_rounds=args.task_set_n_rounds,
        decision_barrier=args.decision_barrier,
        feedback_release=args.feedback_release,
        require_native_batch=args.require_native_batch,
        replay_config=replay_config,
        environment_name=args.environment_name,
        environment_params=environment_params,
        bundled_data_dir=BUNDLED_DATA_DIR,
        search_preprocessed=False,
        fallback_data_dir="/data",
        log_to_stderr=True,
        _include_run_records=args.include_run_records,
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
