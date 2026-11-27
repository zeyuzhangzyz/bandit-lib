"""Public API and scalar-equivalence tests for linear batch kernels."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from bandit_lib import ArmContext
from bandit_lib.agents import (
    BATCH_CHUNK_SIZE,
    context_chunks,
    grouped_ucb_actions,
    selected_feature_batch,
    shared_ucb_actions,
    single_disjoint_ucb_action,
    single_ucb_action,
)
from bandit_lib.agents import _linear_batch as private_compat


def test_public_batch_kernels_keep_private_import_compatibility() -> None:
    assert BATCH_CHUNK_SIZE == 2048
    assert private_compat.grouped_ucb_actions is grouped_ucb_actions
    assert private_compat.shared_ucb_actions is shared_ucb_actions
    assert private_compat.single_ucb_action is single_ucb_action
    assert private_compat.single_disjoint_ucb_action is single_disjoint_ucb_action


def test_zero_alpha_single_menu_skips_unused_confidence_width() -> None:
    features = np.asarray(((1.0, 0.0), (2.0, 0.0)))
    with patch(
        "bandit_lib.agents.linear_batch.np.maximum",
        side_effect=AssertionError("confidence width should not be computed"),
    ):
        assert single_ucb_action(
            features,
            [0, 1],
            np.asarray((1.0, 0.0)),
            np.eye(2),
            0.0,
        ) == 1


@pytest.mark.parametrize("sqrt_width", (False, True))
@pytest.mark.parametrize("events_per_posterior", (2, 8))
def test_grouped_ucb_matches_individual_shared_scoring(
    sqrt_width: bool,
    events_per_posterior: int,
) -> None:
    rng = np.random.RandomState(11 + events_per_posterior)
    n_posteriors, n_arms, dim = 3, 5, 4
    posterior_indices = np.repeat(np.arange(n_posteriors), events_per_posterior)
    features = rng.normal(size=(len(posterior_indices), n_arms, dim))
    theta = rng.normal(size=(n_posteriors, dim))
    raw = rng.normal(size=(n_posteriors, dim, dim))
    precision = np.einsum("bij,bkj->bik", raw, raw) + np.eye(dim)[None, :, :]
    inverses = np.linalg.inv(precision)

    expected = np.asarray(
        [
            shared_ucb_actions(
                features[index : index + 1],
                theta[posterior_index],
                inverses[posterior_index],
                0.7,
                sqrt_width=sqrt_width,
            )[0]
            for index, posterior_index in enumerate(posterior_indices)
        ]
    )
    actual = grouped_ucb_actions(
        features,
        posterior_indices,
        theta,
        inverses,
        0.7,
        sqrt_width=sqrt_width,
        rowwise_max_events_per_posterior=4,
    )
    np.testing.assert_array_equal(actual, expected)


def test_grouped_ucb_rejects_misaligned_posterior_indices() -> None:
    with pytest.raises(ValueError, match="one entry per context"):
        grouped_ucb_actions(
            np.zeros((3, 2, 2)),
            np.zeros(2, dtype=np.int64),
            np.zeros((1, 2)),
            np.eye(2)[None, :, :],
            1.0,
        )
    with pytest.raises(ValueError, match="unavailable posterior"):
        grouped_ucb_actions(
            np.zeros((1, 2, 2)),
            np.asarray((2,)),
            np.zeros((1, 2)),
            np.eye(2)[None, :, :],
            1.0,
        )


def test_context_chunks_and_empty_selected_batch_have_total_behavior() -> None:
    contexts = tuple(ArmContext(np.ones((2, 3)), user_id=index) for index in range(5))
    assert tuple(len(chunk) for chunk in context_chunks(contexts, 2)) == (2, 2, 1)
    with pytest.raises(ValueError, match="positive"):
        tuple(context_chunks(contexts, 0))
    features, rewards = selected_feature_batch((), dim=3)
    assert features.shape == (0, 3)
    assert rewards.shape == (0,)
