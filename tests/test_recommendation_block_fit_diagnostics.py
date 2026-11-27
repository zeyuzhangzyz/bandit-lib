from __future__ import annotations

import json

import numpy as np
import pytest
from scripts.analyze_recommendation_block_fit import main as analyze_block_fit

from bandit_lib.data.block_fit_diagnostics import (
    evaluate_block_embedding_mlp,
    evaluate_block_masked_mf,
    make_block_model_selection_split,
)
from bandit_lib.data.loaders import DataBundle
from bandit_lib.data.snapshots import write_preprocessed_snapshot


def _dense_low_rank_bundle() -> DataBundle:
    rng = np.random.RandomState(5)
    n_users, n_items = 12, 10
    user_latent = rng.normal(size=(n_users, 2))
    item_latent = rng.normal(size=(n_items, 2))
    matrix = user_latent @ item_latent.T
    matrix = (matrix - matrix.min()) / (matrix.max() - matrix.min())
    users = np.repeat(np.arange(n_users), n_items)
    items = np.tile(np.arange(n_items), n_users)
    interactions = np.column_stack((users, items, matrix.reshape(-1)))
    train_mask = items < 8
    return DataBundle(
        user_features=np.zeros((n_users, 2)),
        item_features=np.zeros((n_items, 2)),
        interactions=interactions,
        name="dense-low-rank-fixture",
        meta={
            "dataset": "dense-low-rank-fixture",
            "variant": "test",
            "feedback_type": "continuous",
            "reward_transform": "minmax_fixture",
            "interaction_split": "per_user_random",
            "train_mask": train_mask,
        },
    )


def _sparse_low_rank_bundle() -> DataBundle:
    dense = _dense_low_rank_bundle()
    users = dense.interactions[:, 0].astype(np.int64)
    items = dense.interactions[:, 1].astype(np.int64)
    train_mask = np.asarray(dense.meta["train_mask"]).copy()
    train_mask &= (users + 2 * items) % 7 != 0
    return DataBundle(
        user_features=dense.user_features,
        item_features=dense.item_features,
        interactions=dense.interactions,
        name="sparse-low-rank-fixture",
        meta={**dense.meta, "dataset": "sparse-low-rank-fixture", "train_mask": train_mask},
    )


def _split(bundle: DataBundle):
    return make_block_model_selection_split(
        bundle,
        holdout_user_ratio=0.25,
        holdout_item_ratio=0.25,
        support_ratio=0.5,
        min_support=1,
        max_holdout_users=None,
        max_holdout_items=None,
        seed=11,
    )


def test_block_split_uses_only_snapshot_training_and_has_disjoint_roles():
    bundle = _dense_low_rank_bundle()
    split = _split(bundle)
    interactions = bundle.interactions
    users = interactions[:, 0].astype(np.int64)
    items = interactions[:, 1].astype(np.int64)
    roles = (
        split.a_fit,
        split.b_support,
        split.b_query,
        split.c_support,
        split.c_query,
        split.d_query,
    )

    assert not np.any(np.sum(np.stack(roles), axis=0) > 1)
    assert not np.any(np.logical_or.reduce(roles) & ~bundle.meta["train_mask"])
    assert np.all(np.isin(users[split.a_fit], split.core_users))
    assert np.all(np.isin(items[split.a_fit], split.core_items))
    assert np.all(np.isin(users[split.b_query], split.core_users))
    assert np.all(np.isin(items[split.b_query], split.fold_items))
    assert np.all(np.isin(users[split.c_query], split.fold_users))
    assert np.all(np.isin(items[split.c_query], split.core_items))
    assert np.all(np.isin(users[split.d_query], split.fold_users))
    assert np.all(np.isin(items[split.d_query], split.fold_items))
    assert split.report["final_evaluation_rows_untouched"] == 24
    assert split.report["role_row_overlap"] == 0
    assert split.report["role_pair_overlap"] == 0


def test_block_masked_mf_excludes_missing_entries_and_reports_query_metrics():
    pytest.importorskip("torch")
    bundle = _sparse_low_rank_bundle()
    split = _split(bundle)

    report = evaluate_block_masked_mf(
        bundle,
        split,
        [1, 2],
        epochs=2,
        batch_size=64,
        learning_rate=1e-2,
        l2_regularization=2e-4,
        fold_in_l2=0.2,
        seed=13,
        device="cpu",
    )

    assert report["dimensions"] == [1, 2]
    assert report["missing_entry_policy"] == "excluded"
    assert report["objective"] == "squared_error_on_observed_a_entries_only"
    assert report["optimizer"] == "SparseAdam"
    assert report["a_unobserved_entries_excluded"] > 0
    assert report["a_observed_unique_entries"] < report["a_candidate_matrix_entries"]
    assert report["l2_regularization"] == pytest.approx(2e-4)
    assert report["fold_in_l2"] == pytest.approx(0.2)
    assert report["baseline"]["model"] == "a_global_mean"
    for point in report["points"]:
        assert point["model"] == "masked_dot_matrix_factorization"
        assert point["a_observed_rows"] == int(split.a_fit.sum())
        assert np.isfinite(point["a_observed_rmse"])
        assert np.isfinite(point["b_query_rmse"])
        assert np.isfinite(point["c_query_rmse"])
        assert np.isfinite(point["d_query_rmse"])


def test_block_mlp_uses_adamw_and_finite_fold_in_predictions():
    pytest.importorskip("torch")
    bundle = _dense_low_rank_bundle()
    split = _split(bundle)

    point = evaluate_block_embedding_mlp(
        bundle,
        split,
        [2],
        hidden=5,
        epochs=1,
        fold_in_epochs=1,
        batch_size=64,
        weight_decay=2e-5,
        fold_in_weight_decay=3e-4,
        seed=17,
        device="cpu",
    )[0]

    assert point["optimizer"] == "AdamW"
    assert point["weight_decay"] == pytest.approx(2e-5)
    assert point["fold_in_weight_decay"] == pytest.approx(3e-4)
    assert point["device"] == "cpu"
    assert point["parameter_count"] > 0
    assert np.isfinite(point["b_query_rmse"])
    assert np.isfinite(point["c_query_rmse"])
    assert np.isfinite(point["d_query_rmse"])


@pytest.mark.parametrize(
    ("architecture", "model_name"),
    [
        ("bias_dot", "bias_dot_embedding_fold_in"),
        ("residual_neumf", "residual_neumf_fold_in"),
    ],
)
def test_block_structured_models_use_ridge_initialization_and_small_fold_batches(
    architecture,
    model_name,
):
    pytest.importorskip("torch")
    bundle = _dense_low_rank_bundle()
    split = _split(bundle)

    point = evaluate_block_embedding_mlp(
        bundle,
        split,
        [2],
        architecture=architecture,
        hidden=8,
        epochs=1,
        pretrain_epochs=1,
        fold_in_epochs=2,
        batch_size=32,
        fold_in_batch_size=4,
        fold_in_l2=0.2,
        fold_in_bias_l2=0.7,
        seed=23,
        device="cpu",
    )[0]

    assert point["model"] == model_name
    assert point["architecture"] == architecture
    assert point["fold_in_initialization"] == "ridge_factor_and_bias"
    assert point["fold_in_batch_size"] == 4
    assert point["fold_in_l2"] == pytest.approx(0.2)
    assert point["fold_in_bias_l2"] == pytest.approx(0.7)
    assert point["core_optimizer_steps"] > 0
    assert point["item_fold_optimizer_steps"] > point["fold_in_epochs"]
    assert point["user_fold_optimizer_steps"] > point["fold_in_epochs"]
    for metric in (
        "a_observed_rmse",
        "b_support_rmse",
        "c_support_rmse",
        "b_query_rmse",
        "c_query_rmse",
        "d_query_rmse",
    ):
        assert np.isfinite(point[metric])


def test_block_fit_cli_writes_report_csv_figure_and_provenance(tmp_path):
    pytest.importorskip("torch")
    snapshot = tmp_path / "snapshot"
    output = tmp_path / "block-fit-output"
    write_preprocessed_snapshot(_dense_low_rank_bundle(), snapshot)

    assert (
        analyze_block_fit(
            [
                "--snapshot",
                str(snapshot),
                "--output",
                str(output),
                "--dimensions",
                "1",
                "2",
                "--holdout-user-ratio",
                "0.25",
                "--holdout-item-ratio",
                "0.25",
                "--support-ratio",
                "0.5",
                "--min-support",
                "1",
                "--max-holdout-users",
                "0",
                "--max-holdout-items",
                "0",
                "--mf-epochs",
                "1",
                "--mf-batch-size",
                "64",
                "--neural",
                "--neural-dimensions",
                "2",
                "--neural-architectures",
                "bias_dot",
                "residual_neumf",
                "--neural-hidden",
                "8",
                "--neural-pretrain-epochs",
                "1",
                "--neural-epochs",
                "1",
                "--neural-fold-in-epochs",
                "1",
                "--neural-batch-size",
                "64",
                "--neural-fold-in-batch-size",
                "4",
                "--seed",
                "19",
            ]
        )
        == 0
    )
    report = json.loads((output / "block_fit_report.json").read_text(encoding="utf-8"))

    assert report["dimensions"] == [1, 2]
    assert report["schema_version"] == 3
    assert report["neural_architectures"] == ["bias_dot", "residual_neumf"]
    assert {point["architecture"] for point in report["neural_points"]} == {
        "bias_dot",
        "residual_neumf",
    }
    assert report["matrix_factorization"]["missing_entry_policy"] == "excluded"
    assert report["block_split"]["final_evaluation_rows_untouched"] == 24
    assert (output / "block_fit_by_dimension.csv").is_file()
    assert (output / "block_fit_curve.png").stat().st_size > 0
    provenance = (output / "provenance.txt").read_text(encoding="utf-8")
    assert "role_row_overlap=0" in provenance
    assert "role_pair_overlap=0" in provenance
    assert "mf_missing_entry_policy=excluded" in provenance
    assert "neural_architectures=bias_dot,residual_neumf" in provenance
    assert "final_evaluation_rows_untouched=24" in provenance
