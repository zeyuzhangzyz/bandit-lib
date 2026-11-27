"""Minimal true logged-feedback replay example (CPU-only, in memory)."""

import json

import numpy as np

from bandit_docker_eval import (
    ItemCandidateLoggedBanditStream,
    numpy_json_default,
    register_agent,
    register_dataset,
    run_evaluation,
)
from bandit_docker_eval.data import DataBundle


@register_agent("fixed_context_policy")
class FixedContextPolicy:
    def __init__(self, n_arms, dim, **kwargs):
        self.n_arms = n_arms
        self.dim = dim

    def select_arm(self, context):
        return int(np.argmax(context.features[:, 0]))

    def update(self, context, action, reward):
        # A fixed policy does not learn. Use replay.update_mode=none in a real
        # fixed-policy study; this no-op also demonstrates matched feedback.
        pass


@register_dataset("tiny_logged_traffic")
def tiny_logged_traffic(**kwargs):
    item_features = np.array(
        [
            [1.0, 0.0],
            [0.2, 0.8],
            [0.7, 0.3],
        ]
    )
    stream = ItemCandidateLoggedBanditStream.from_logged_item_ids(
        item_features=item_features,
        candidate_item_ids=[[0, 1], [1, 2], [0, 2]],
        logged_item_ids=[0, 1, 2],
        rewards=[1.0, 0.0, 1.0],
        propensities=[0.5, 0.5, 0.5],
        behavior_probabilities=[[0.5, 0.5]] * 3,
        user_ids=[0, 1, 0],
        timestamps=[1, 2, 3],
        name="tiny_logged_traffic",
        metadata={"snapshot": "example-v1"},
    )
    return DataBundle(
        user_features=np.ones((2, 2)),
        item_features=item_features,
        interactions=np.empty((0, 3)),
        name="tiny_logged_traffic",
        logged_feedback=stream,
    )


if __name__ == "__main__":
    report = run_evaluation(
        dataset="tiny_logged_traffic",
        agents=["fixed_context_policy"],
        n_steps=3,
        n_runs=1,
        n_arms=2,
        mode="replay",
        perspectives=["off_policy", "efficiency"],
        replay_config={
            "estimators": ["replay", "ips", "snips"],
            "primary_estimator": "snips",
            "update_mode": "none",
        },
        log_to_stderr=False,
    )
    print(json.dumps(report, indent=2, default=numpy_json_default))
