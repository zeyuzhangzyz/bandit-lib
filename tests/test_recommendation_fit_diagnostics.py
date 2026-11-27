from __future__ import annotations

import json

import numpy as np
import pytest
from scripts.analyze_recommendation_fit import main as analyze_fit

from bandit_lib.data.fit_diagnostics import (
    evaluate_small_mlp,
    make_model_selection_split,
    sweep_svd_dimensions,
)
from bandit_lib.data.loaders import DataBundle
from bandit_lib.data.snapshots import write_preprocessed_snapshot


def _low_rank_bundle() -> DataBundle:
    rng = np.random.RandomState(7)
    n_users, n_items = 12, 10
    user_latent = rng.normal(size=(n_users, 2))
    item_latent = rng.normal(size=(n_items, 2))
    matrix = user_latent @ item_latent.T
    matrix = (matrix - matrix.min()) / (matrix.max() - matrix.min())
    users = np.repeat(np.arange(n_users), n_items)
    items = np.tile(np.arange(n_items), n_users)
    interactions = np.column_stack((users, items, matrix.reshape(-1)))
    train_mask = np.ones(interactions.shape[0], dtype=bool)
    for user in range(n_users):
        train_mask[np.flatnonzero(users == user)[-2:]] = False
    return DataBundle(
        user_features=np.zeros((n_users, 2)),
        item_features=np.zeros((n_items, 2)),
        interactions=interactions,
        name="low-rank-fixture",
        meta={
            "dataset": "low-rank-fixture",
            "variant": "test",
            "feedback_type": "continuous",
            "reward_transform": "minmax_fixture",
            "interaction_split": "per_user_random",
            "train_mask": train_mask,
        },
    )


def test_model_selection_split_never_touches_final_evaluation_rows():
    bundle = _low_rank_bundle()

    fit_mask, validation_mask = make_model_selection_split(
        bundle,
        validation_ratio=0.25,
        seed=11,
    )

    snapshot_train = bundle.meta["train_mask"]
    assert np.any(fit_mask)
    assert np.any(validation_mask)
    assert not np.any(fit_mask & validation_mask)
    assert not np.any((fit_mask | validation_mask) & ~snapshot_train)
    np.testing.assert_array_equal(fit_mask | validation_mask, snapshot_train)


def test_svd_sweep_reports_nested_energy_and_validation_metrics():
    bundle = _low_rank_bundle()

    sweep = sweep_svd_dimensions(
        bundle,
        [1, 2, 4],
        validation_ratio=0.25,
        seed=13,
    )

    points = sweep.report["points"]
    energy = [point["train_matrix_energy_explained"] for point in points]
    assert [point["dimension"] for point in points] == [1, 2, 4]
    assert all(left <= right + 1e-12 for left, right in zip(energy, energy[1:]))
    assert all(np.isfinite(point["validation_rmse"]) for point in points)
    assert sweep.report["n_final_evaluation_untouched"] == 24
    assert sweep.report["n_fit_validation_row_overlap"] == 0
    assert sweep.report["n_fit_validation_pair_overlap"] == 0
    assert sweep.report["baseline"]["model"] == "global_mean"


def test_model_selection_rejects_same_matrix_entry_on_both_sides():
    interactions = np.asarray(
        [
            [0, 0, 0.1],
            [0, 1, 0.2],
            [0, 0, 0.3],
            [0, 2, 0.4],
        ]
    )
    bundle = DataBundle(
        user_features=np.zeros((1, 2)),
        item_features=np.zeros((3, 2)),
        interactions=interactions,
        name="duplicate-pair-fixture",
        meta={
            "interaction_split": "per_user_chronological",
            "interaction_timestamps": np.asarray([1.0, 2.0, 3.0, 4.0]),
            "train_mask": np.ones(4, dtype=bool),
        },
    )

    with pytest.raises(RuntimeError, match="same user-item pair"):
        make_model_selection_split(bundle, validation_ratio=0.5, seed=7)


def test_small_mlp_learns_embeddings_independently_of_svd_dimension():
    pytest.importorskip("torch")
    bundle = _low_rank_bundle()
    sweep = sweep_svd_dimensions(bundle, [1, 2], validation_ratio=0.25, seed=13)

    point = evaluate_small_mlp(
        bundle,
        sweep,
        [3],
        hidden=5,
        epochs=1,
        batch_size=32,
        max_train_samples=None,
        max_validation_samples=None,
        seed=19,
    )[0]

    assert point["model"] == "learned_embedding_mlp"
    assert point["dimension"] == 3
    assert point["embedding_source"] == "random_initialized_trainable"
    assert point["model_input"] == "concat_user_item_embeddings"
    assert point["optimizer"] == "AdamW"
    assert point["weight_decay"] == pytest.approx(1e-5)
    assert point["device"] == "cpu"
    assert point["embedding_parameter_count"] == (bundle.n_users + bundle.n_items) * 3
    assert point["predictor_parameter_count"] == (2 * 3 + 1) * 5 + (5 + 1)
    assert point["parameter_count"] == (
        point["embedding_parameter_count"] + point["predictor_parameter_count"]
    )
    assert np.isfinite(point["validation_rmse"])


def test_fit_cli_writes_report_csv_figure_and_provenance(tmp_path):
    snapshot = tmp_path / "snapshot"
    output = tmp_path / "fit-output"
    write_preprocessed_snapshot(_low_rank_bundle(), snapshot)

    assert (
        analyze_fit(
            [
                "--snapshot",
                str(snapshot),
                "--output",
                str(output),
                "--dimensions",
                "1",
                "2",
                "4",
                "--validation-ratio",
                "0.25",
                "--seed",
                "17",
            ]
        )
        == 0
    )
    report = json.loads((output / "fit_report.json").read_text(encoding="utf-8"))

    assert report["dimensions"] == [1, 2, 4]
    assert report["n_final_evaluation_untouched"] == 24
    assert report["n_fit_validation_row_overlap"] == 0
    assert report["n_fit_validation_pair_overlap"] == 0
    assert (output / "fit_by_dimension.csv").is_file()
    assert (output / "fit_curve.png").stat().st_size > 0
    provenance = (output / "provenance.txt").read_text(encoding="utf-8")
    assert "fit_validation_row_overlap=0" in provenance
    assert "fit_validation_pair_overlap=0" in provenance
    assert "final_evaluation_rows_untouched=24" in provenance
