#!/usr/bin/env python3
"""Evaluate recommendation factors with an A/B/C/D cold-start block split."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bandit_lib.data.block_fit_diagnostics import (  # noqa: E402
    evaluate_block_embedding_mlp,
    evaluate_block_masked_mf,
    make_block_model_selection_split,
    plot_block_fit,
)
from bandit_lib.data.loaders import load_preprocessed  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--holdout-user-ratio", type=float, default=0.2)
    parser.add_argument("--holdout-item-ratio", type=float, default=0.2)
    parser.add_argument("--support-ratio", type=float, default=0.5)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--max-holdout-users", type=int, default=200)
    parser.add_argument("--max-holdout-items", type=int, default=1000)
    parser.add_argument("--mf-epochs", type=int, default=10)
    parser.add_argument("--mf-batch-size", type=int, default=32768)
    parser.add_argument("--mf-learning-rate", type=float, default=5e-3)
    parser.add_argument("--mf-l2", type=float, default=1e-4)
    parser.add_argument("--mf-fold-in-l2", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--neural-dimensions", type=int, nargs="*", default=None)
    parser.add_argument(
        "--neural-architectures",
        nargs="+",
        choices=("concat_mlp", "bias_dot", "residual_neumf"),
        default=["concat_mlp"],
    )
    parser.add_argument("--neural-hidden", type=int, default=64)
    parser.add_argument("--neural-epochs", type=int, default=5)
    parser.add_argument("--neural-pretrain-epochs", type=int, default=0)
    parser.add_argument("--neural-fold-in-epochs", type=int, default=10)
    parser.add_argument("--neural-batch-size", type=int, default=8192)
    parser.add_argument("--neural-fold-in-batch-size", type=int, default=0)
    parser.add_argument("--neural-learning-rate", type=float, default=1e-3)
    parser.add_argument("--neural-weight-decay", type=float, default=1e-5)
    parser.add_argument("--neural-fold-in-weight-decay", type=float, default=1e-4)
    parser.add_argument("--neural-fold-in-l2", type=float, default=0.1)
    parser.add_argument("--neural-fold-in-bias-l2", type=float, default=1.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _git_value(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def _optional_cap(value: int):
    return None if value <= 0 else int(value)


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {path}; use --overwrite")
    path.mkdir(parents=True, exist_ok=True)


def _write_csv(report: dict, path: Path) -> None:
    rows = list(report["matrix_factorization"]["points"]) + list(
        report.get("neural_points", [])
    )
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_provenance(args: argparse.Namespace, report: dict, path: Path) -> None:
    command = shlex.join([sys.executable, *sys.argv])
    outer_command = os.environ.get("RUN_COMMAND_ORIGINAL", command)
    status = _git_value("status", "--porcelain")
    split = report["block_split"]
    lines = [
        "task_type=cpu_only" if args.device == "cpu" else "task_type=gpu_single",
        f"command={command}",
        f"run_command_original={outer_command}",
        f"script={Path(__file__).resolve()}",
        f"snapshot={args.snapshot.resolve()}",
        f"output={args.output.resolve()}",
        f"git_branch={_git_value('branch', '--show-current')}",
        f"git_commit={_git_value('rev-parse', 'HEAD')}",
        f"git_dirty={str(bool(status)).lower()}",
        f"machine={platform.node()}",
        f"platform={platform.platform()}",
        f"python={platform.python_version()}",
        f"device={args.device}",
        f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER', '')}",
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
        f"dimensions={','.join(str(value) for value in report['dimensions'])}",
        f"seed={args.seed}",
        "mf_missing_entry_policy=excluded",
        f"mf_epochs={args.mf_epochs}",
        f"mf_batch_size={args.mf_batch_size}",
        f"mf_learning_rate={args.mf_learning_rate}",
        f"mf_l2={args.mf_l2}",
        f"mf_fold_in_l2={args.mf_fold_in_l2}",
        f"neural_weight_decay={args.neural_weight_decay}",
        f"neural_fold_in_weight_decay={args.neural_fold_in_weight_decay}",
        f"neural_architectures={','.join(args.neural_architectures)}",
        f"neural_pretrain_epochs={args.neural_pretrain_epochs}",
        f"neural_fold_in_batch_size={args.neural_fold_in_batch_size}",
        f"neural_fold_in_l2={args.neural_fold_in_l2}",
        f"neural_fold_in_bias_l2={args.neural_fold_in_bias_l2}",
        "role_row_overlap=0",
        "role_pair_overlap=0",
        f"final_evaluation_rows_untouched={split['final_evaluation_rows_untouched']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    _prepare_output(args.output, args.overwrite)
    bundle = load_preprocessed(str(args.snapshot), mode="linear")
    split = make_block_model_selection_split(
        bundle,
        holdout_user_ratio=args.holdout_user_ratio,
        holdout_item_ratio=args.holdout_item_ratio,
        support_ratio=args.support_ratio,
        min_support=args.min_support,
        max_holdout_users=_optional_cap(args.max_holdout_users),
        max_holdout_items=_optional_cap(args.max_holdout_items),
        seed=args.seed,
    )
    matrix_factorization = evaluate_block_masked_mf(
        bundle,
        split,
        args.dimensions,
        epochs=args.mf_epochs,
        batch_size=args.mf_batch_size,
        learning_rate=args.mf_learning_rate,
        l2_regularization=args.mf_l2,
        fold_in_l2=args.mf_fold_in_l2,
        seed=args.seed,
        device=args.device,
    )
    report = {
        "schema_version": 3,
        "dataset": bundle.name,
        "variant": bundle.meta.get("variant"),
        "feedback_type": bundle.meta.get("feedback_type", "unknown"),
        "reward_transform": bundle.meta.get("reward_transform"),
        "source_snapshot": str(args.snapshot.resolve()),
        "n_users": bundle.n_users,
        "n_items": bundle.n_items,
        "n_interactions": int(bundle.interactions.shape[0]),
        "dimensions": matrix_factorization["dimensions"],
        "block_split": split.report,
        "matrix_factorization": matrix_factorization,
        "neural_architectures": list(args.neural_architectures) if args.neural else [],
        "neural_points": [],
    }
    if args.neural:
        neural_dimensions = args.neural_dimensions or args.dimensions
        for architecture in args.neural_architectures:
            report["neural_points"].extend(
                evaluate_block_embedding_mlp(
                    bundle,
                    split,
                    neural_dimensions,
                    architecture=architecture,
                    hidden=args.neural_hidden,
                    epochs=args.neural_epochs,
                    pretrain_epochs=args.neural_pretrain_epochs,
                    fold_in_epochs=args.neural_fold_in_epochs,
                    batch_size=args.neural_batch_size,
                    fold_in_batch_size=_optional_cap(args.neural_fold_in_batch_size),
                    learning_rate=args.neural_learning_rate,
                    weight_decay=args.neural_weight_decay,
                    fold_in_weight_decay=args.neural_fold_in_weight_decay,
                    fold_in_l2=args.neural_fold_in_l2,
                    fold_in_bias_l2=args.neural_fold_in_bias_l2,
                    seed=args.seed,
                    device=args.device,
                )
            )

    report_path = args.output / "block_fit_report.json"
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    _write_csv(report, args.output / "block_fit_by_dimension.csv")
    plot_block_fit(report, args.output / "block_fit_curve.png")
    _write_provenance(args, report, args.output / "provenance.txt")
    print(f"Report: {report_path}")
    print(f"Figure: {args.output / 'block_fit_curve.png'}")
    print(f"Block counts: {split.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
