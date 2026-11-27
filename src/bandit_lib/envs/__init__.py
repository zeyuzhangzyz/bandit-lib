"""Environment package — synthetic, clustering, real-data, arrival/participation models."""

from .arrival import (
    ARRIVAL_TABLE,
    BaseArrival,
    BurstyArrival,
    FrequencyArrival,
    PeriodicArrival,
    ProbabilityArrival,
    RoundRobinArrival,
    UniformArrival,
    ZipfArrival,
    create_arrival,
    get_arrival,
    list_arrivals,
    register_arrival,
    unregister_arrival,
)
from .bandit_dataset import BanditDatasetEnv
from .clustering import ClusteringBanditEnv, HeterogeneousItemEnv
from .event_schedule import (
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
from .mab import StochasticMABEnv
from .participation import (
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
from .real_data import RealDataEnv
from .synthetic import SyntheticLinearEnv

ENV_TABLE = {
    "mab": StochasticMABEnv,
    "synthetic": SyntheticLinearEnv,
    "clustering": ClusteringBanditEnv,
    "heterogeneous": HeterogeneousItemEnv,
    "real_data": RealDataEnv,
    "bandit_dataset": BanditDatasetEnv,
}
