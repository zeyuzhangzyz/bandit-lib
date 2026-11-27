"""Vendored evaluation metrics — the Evaluator loop and perspective trackers.

These are copied from the main ``bandit_lib.evaluation`` at the freeze point
so evaluation behavior is not affected when the main library evolves.
"""

from .evaluator import Evaluator, EvaluatorV2
from .perspectives import (
    ColdStartTracker,
    DiversityTracker,
    FairnessTracker,
    NormalizedRegretTracker,
    RankingTracker,
    compute_perspectives,
    create_perspective_trackers,
    format_perspective_report,
)
from .replay_evaluator import (
    NonStationaryReplayConfig,
    ReplayEvaluationConfig,
    ReplayEvaluator,
)
from .round_evaluator import FeedbackPolicy, RoundEvaluator
from .task_set_evaluator import (
    DECISION_BARRIER_EVENT,
    DECISION_BARRIER_TASK_SET,
    FEEDBACK_RELEASE_EVENT,
    FEEDBACK_RELEASE_TASK_SET_END,
    TaskSetEvaluator,
)

__all__ = [
    "ColdStartTracker",
    "DiversityTracker",
    "DECISION_BARRIER_EVENT",
    "DECISION_BARRIER_TASK_SET",
    "Evaluator",
    "EvaluatorV2",
    "FairnessTracker",
    "FEEDBACK_RELEASE_EVENT",
    "FEEDBACK_RELEASE_TASK_SET_END",
    "FeedbackPolicy",
    "NormalizedRegretTracker",
    "NonStationaryReplayConfig",
    "RankingTracker",
    "ReplayEvaluationConfig",
    "ReplayEvaluator",
    "RoundEvaluator",
    "TaskSetEvaluator",
    "compute_perspectives",
    "create_perspective_trackers",
    "format_perspective_report",
]
