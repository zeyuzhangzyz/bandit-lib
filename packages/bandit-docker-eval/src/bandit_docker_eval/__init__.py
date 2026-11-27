"""Docker-based evaluation harness for contextual bandit algorithms.

Arena + pluggable algorithms
----------------------------
This package ships the **arena**: environments, data loaders, the evaluation
loop, perspective metrics, and the Docker resource-caps wrapper — all
vendored under ``bandit_docker_eval.{envs,data,core,metrics}`` and frozen at
the contract version. Evaluation semantics don't drift when the outside
world changes.

Algorithms are **not** vendored. Users plug their agent classes into the
arena through the registry:

    from bandit_docker_eval import register_agent

    @register_agent("my_agent")
    class MyAgent: ...

If ``bandit-lib`` is installed, its built-in agents (``linucb``, ``club``,
``neural_ucb``, …) are auto-registered on import as a convenience.

Two execution modes
-------------------
* ``mode="docker"`` — launches each (setting, agent, seed) run inside an
  isolated container with CPU/memory/OMP thread caps. Use for *fair* comparison
  across algorithms and for results that appear in papers.
* ``mode="local"`` — runs the same benchmark code in-process, no container
  overhead. Use for fast iteration and to validate an algorithm before a fair
  run.

Both modes share ``bandit_docker_eval.runtime.run_evaluation`` so metrics are
identical; the only difference is resource isolation.

Quick start
-----------
Programmatic::

    from bandit_docker_eval import BenchmarkConfig, run_benchmark

    config = BenchmarkConfig.from_file("benchmark.yaml")
    # Fair / reproducible:
    run_benchmark(config, mode="docker")
    # Fast / exploratory:
    run_benchmark(config, mode="local")

CLI::

    bandit-eval benchmark --config configs/docker_benchmark.yaml            # docker
    bandit-eval benchmark --config configs/docker_benchmark.yaml --local    # local
    bandit-eval benchmark-v1 --config configs/docker_benchmark_v1.yaml
    bandit-eval benchmark-v1.1 --config configs/docker_benchmark_v1_1.yaml

Frozen contracts
----------------
Version contracts ``v1`` / ``v1.1`` live under ``bandit_docker_eval.contracts``.
They pin image tags and stamp ``contract_version`` metadata. The true frozen
artifact is the Docker image digest built from the matching Dockerfile; the
Python shell only orchestrates runs and annotates reports.
"""

from ._version import __version__
from .arena import (
    ARENA_SCHEMA_VERSION,
    attach_arena_metadata,
    build_arena_index,
    pareto_front,
    write_arena_index,
)
from .cli import run_benchmark  # noqa: E402  (keep last: depends on the above)
from .config import AgentConfig, BenchmarkConfig, DatasetConfig, print_preflight, validate_config
from .core.env import TaskSetEnvironment
from .core.feedback import FeedbackPolicy
from .core.types import (
    ArmContext,
    Decision,
    Interaction,
    ObservationBatch,
    StepResult,
    TaskId,
    TaskSet,
)
from .data.logged import (
    InMemoryLoggedBanditStream,
    InteractionTripletReplayStream,
    ItemCandidateLoggedBanditStream,
    LoggedBanditEvent,
    LoggedStreamSpec,
    ReplayableLoggedBanditStream,
)
from .docker_runner import DockerBenchmark
from .envs.arrival import (
    ARRIVAL_TABLE,
    BaseArrival,
    create_arrival,
    get_arrival,
    list_arrivals,
    register_arrival,
    unregister_arrival,
)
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
from .metrics.replay_evaluator import (
    NonStationaryReplayConfig,
    ReplayEvaluationConfig,
    ReplayEvaluator,
)
from .metrics.round_evaluator import RoundEvaluator
from .metrics.task_set_evaluator import (
    DECISION_BARRIER_EVENT,
    DECISION_BARRIER_TASK_SET,
    FEEDBACK_RELEASE_EVENT,
    FEEDBACK_RELEASE_TASK_SET_END,
    TaskSetEvaluator,
)
from .registry import (
    AGENT_REGISTRY,
    DATASET_REGISTRY,
    ENVIRONMENT_REGISTRY,
    get_agent,
    get_dataset,
    get_environment,
    list_agents,
    list_datasets,
    list_environments,
    register_agent,
    register_agents,
    register_dataset,
    register_environment,
    unregister_agent,
    unregister_dataset,
    unregister_environment,
)
from .runtime import (
    ALL_PERSPECTIVES,
    numpy_json_default,
    print_summary,
    run_evaluation,
)

__all__ = [
    "AGENT_REGISTRY",
    "ALL_PERSPECTIVES",
    "ARENA_SCHEMA_VERSION",
    "AllTasks",
    "ARRIVAL_TABLE",
    "DATASET_REGISTRY",
    "ENVIRONMENT_REGISTRY",
    "AgentConfig",
    "ArmContext",
    "BaseArrival",
    "BernoulliDistribution",
    "BernoulliUniform",
    "BenchmarkConfig",
    "DatasetConfig",
    "Decision",
    "DockerBenchmark",
    "DECISION_BARRIER_EVENT",
    "DECISION_BARRIER_TASK_SET",
    "EmpiricalFrequency",
    "FEEDBACK_RELEASE_EVENT",
    "FEEDBACK_RELEASE_TASK_SET_END",
    "FeedbackPolicy",
    "Interaction",
    "InMemoryLoggedBanditStream",
    "InteractionTripletReplayStream",
    "ItemCandidateLoggedBanditStream",
    "LoggedBanditEvent",
    "LoggedStreamSpec",
    "ReplayableLoggedBanditStream",
    "ObservationBatch",
    "NonStationaryReplayConfig",
    "PARTICIPATION_REGISTRY",
    "ParticipationModel",
    "ReplayEvaluationConfig",
    "ReplayEvaluator",
    "RoundEvaluator",
    "ScriptedTaskSets",
    "SequentialTasks",
    "TASK_SCHEDULE_REGISTRY",
    "TaskId",
    "TaskSet",
    "TaskSetEnvironment",
    "TaskSetEvaluator",
    "TaskSetSchedule",
    "StepResult",
    "__version__",
    "create_participation",
    "create_task_schedule",
    "create_arrival",
    "attach_arena_metadata",
    "build_arena_index",
    "get_arrival",
    "get_agent",
    "get_dataset",
    "get_environment",
    "get_participation",
    "get_task_schedule",
    "list_arrivals",
    "list_agents",
    "list_datasets",
    "list_environments",
    "list_participation",
    "list_task_schedules",
    "numpy_json_default",
    "pareto_front",
    "print_preflight",
    "print_summary",
    "register_arrival",
    "register_agent",
    "register_agents",
    "register_dataset",
    "register_environment",
    "register_participation",
    "register_task_schedule",
    "run_benchmark",
    "run_evaluation",
    "unregister_arrival",
    "unregister_agent",
    "unregister_dataset",
    "unregister_environment",
    "unregister_participation",
    "unregister_task_schedule",
    "validate_config",
    "write_arena_index",
]
