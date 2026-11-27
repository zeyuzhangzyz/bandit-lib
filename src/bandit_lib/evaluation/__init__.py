"""Evaluation metrics, visualization, and dashboard.

The Docker evaluation harness (benchmark runtime, DockerBenchmark,
frozen contracts) lives in the separate ``bandit_docker_eval`` package:

    from bandit_docker_eval import BenchmarkConfig, run_benchmark

This subpackage only holds metric primitives that the harness *and* the
dashboard both depend on.
"""

from .evaluator import Evaluator, EvaluatorV2
from .event_batch_evaluator import (
    DECISION_BARRIER_SLOT,
    WITHIN_BATCH_FROZEN,
    WITHIN_BATCH_PENDING_AWARE,
    EventBatchEvaluator,
)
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
from .round_evaluator import (
    UPDATE_AT_IMMEDIATE,
    UPDATE_AT_ROUND_END,
    FeedbackPolicy,
    RoundEvaluator,
)
from .task_set_evaluator import (
    DECISION_BARRIER_EVENT,
    DECISION_BARRIER_TASK_SET,
    FEEDBACK_RELEASE_EVENT,
    FEEDBACK_RELEASE_TASK_SET_END,
    TaskSetEvaluator,
)
from .visualization import (
    generate_summary_table,
    plot_cluster_accuracy,
    plot_regret_comparison_bar,
    plot_regret_curves,
    plot_reward_curves,
    summary_table,
)
from .web_dashboard import build_demo_payload, write_demo_data_js
from .web_server import create_dashboard_server, run_dashboard_server
