"""
bandit_lib — A General Bandit Algorithm Comparison Library

A comprehensive framework for implementing, testing, and comparing
contextual bandit algorithms with support for:
- Classical bandits (LinUCB, UCB1, ε-Greedy, Thompson Sampling)
- Periodic offline routing-table baseline
- Clustering bandits (CLUB, SCLUB, COFIBA, LOCB, UniCorn)
- Neural bandits (NeuralUCB, EE-Net, NeuralTS)

Quick start::

    # Simple comparison
    from bandit_lib import compare_agents

    results = compare_agents(
        ["linucb", "club", "sclub"],
        env="clustering",
        n_steps=5000,
    )

    # Custom experiment (named-parameter API)
    from bandit_lib import run_experiment

    result = run_experiment(
        agents=["linucb", "ucb1", "egreedy"],
        env="synthetic",
        n_steps=10000,
        n_runs=5,
        plot=False,
    )

    # Config-builder API
    from bandit_lib import ExperimentConfig, ExperimentRunner

    config = ExperimentConfig.compare_agents(
        ["linucb", "ucb1", "egreedy"],
        env="synthetic",
        n_steps=10000,
        n_runs=5,
    )
    result = ExperimentRunner(config).run()
"""

try:
    from importlib.metadata import version as _meta_version

    __version__ = _meta_version("bandit-lib")
except Exception:
    __version__ = "0.2.0"  # fallback for uninstalled / editable installs

# Core components
from .core.agent import BaseBanditAgent
from .core.env import BaseEnvironment, EventBatchEnvironment, TaskSetEnvironment
from .core.events import FeedbackTrigger
from .core.feedback import FeedbackPolicy
from .core.tracker import BaseTracker, checkpoint_rounds
from .core.types import (
    AgentFamily,
    ArmContext,
    Decision,
    EventBatch,
    EventId,
    EventObservationBatch,
    Interaction,
    ObservationBatch,
    PendingDecision,
    SingleRunConfig,
    StepResult,
    TaskId,
    TaskOccurrence,
    TaskSet,
)
from .envs.arrival import (
    ARRIVAL_TABLE,
    BaseArrival,
    ProbabilityArrival,
    create_arrival,
    get_arrival,
    list_arrivals,
    register_arrival,
    unregister_arrival,
)
from .envs.event_schedule import (
    EVENT_SCHEDULE_REGISTRY,
    EventBatchSchedule,
    IIDEventSchedule,
    ScriptedEventBatches,
    create_event_schedule,
    get_event_schedule,
    list_event_schedules,
    register_event_schedule,
    unregister_event_schedule,
)

# Round-based / per-time-slot stochastic user arrivals.
from .envs.participation import (
    PARTICIPATION_REGISTRY,
    TASK_SCHEDULE_REGISTRY,
    AllTasks,
    BernoulliDistribution,
    BernoulliUniform,
    EmpiricalFrequency,
    ParticipationModel,
    ScriptedTaskSets,
    SequentialTasks,
    TaskSetSchedule,
    create_participation,
    create_task_schedule,
    get_participation,
    get_task_schedule,
    list_participation,
    list_task_schedules,
    register_participation,
    register_task_schedule,
    unregister_participation,
    unregister_task_schedule,
)
from .evaluation.event_batch_evaluator import (
    DECISION_BARRIER_SLOT,
    WITHIN_BATCH_FROZEN,
    WITHIN_BATCH_PENDING_AWARE,
    EventBatchEvaluator,
)

# Multi-perspective metrics (the Docker evaluation harness lives in the
# sibling ``bandit-docker-eval`` repository).
from .evaluation.perspectives import (
    ColdStartTracker,
    DiversityTracker,
    FairnessTracker,
    NormalizedRegretTracker,
    RankingTracker,
    compute_perspectives,
    create_perspective_trackers,
)
from .evaluation.round_evaluator import (
    UPDATE_AT_IMMEDIATE,
    UPDATE_AT_ROUND_END,
    RoundEvaluator,
)
from .evaluation.task_set_evaluator import (
    DECISION_BARRIER_EVENT,
    DECISION_BARRIER_TASK_SET,
    FEEDBACK_RELEASE_EVENT,
    FEEDBACK_RELEASE_TASK_SET_END,
    TaskSetEvaluator,
)

# Experiment management
from .experiment.config import (
    AgentSpec,
    EnvSpec,
    EventInteractionSpec,
    ExperimentConfig,
    InteractionSpec,
    ScheduleSpec,
)
from .experiment.exploration import (
    ExplorationReport,
    ExplorationTrial,
    run_exploration_benchmark,
    run_exploration_scan,
)

# Experiment management (unified)
from .experiment.registry import (
    Registry,
    get_agent,
    get_environment,
    list_agents,
    list_environments,
    register_agent,
    register_environment,
    register_tracker,
    unregister_agent,
    unregister_environment,
    unregister_tracker,
)
from .experiment.runner import (
    ExperimentRunner,
    compare_agents,
    run_ablation,
    run_benchmark,
    run_cross_validation,
    run_experiment,
)
