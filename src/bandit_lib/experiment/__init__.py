"""Experiment package - registry, runners, and exploration utilities."""

from .config import InteractionSpec, ScheduleSpec
from .exploration import (
    ExplorationReport,
    ExplorationTrial,
    run_exploration_benchmark,
    run_exploration_scan,
)
from .registry import (
    Registry,
    get_agent,
    get_environment,
    list_agents,
    list_environments,
    register_agent,
    register_environment,
    unregister_agent,
    unregister_environment,
)
from .runner import (
    ExperimentRunner,
    compare_agents,
    run_ablation,
    run_benchmark,
    run_cross_validation,
    run_experiment,
    run_neural_bandit_benchmark,
)

# Legacy alias kept for backward compatibility
run_experiment_legacy = run_experiment
