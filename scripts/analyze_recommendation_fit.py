#!/usr/bin/env python3
"""Sweep recommendation latent dimensions and visualize held-out fit quality."""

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

from bandit_lib.data.fit_diagnostics import (  # noqa: E402
    evaluate_small_mlp,
    plot_fit_sweep,
    sweep_svd_dimensions,
)
from bandit_lib.data.loaders import load_preprocessed  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[4, 8, 16, 20, 32, 64])
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--neural",
        action="store_true",
        help="also fit randomly initialized trainable user/item embeddings plus a [u,v] MLP",
    )
    parser.add_argument(
        "--neural-dimensions",
        type=int,
        nargs="*",
        default=None,
        help="embedding dimensions; independent of the SVD dimension path",
    )
    parser.add_argument("--neural-hidden", type=int, default=64)
    parser.add_argument("--neural-epochs", type=int, default=5)
    parser.add_argument("--neural-batch-size", type=int, default=1024)
    parser.add_argument("--neural-learning-rate", type=float, default=1e-3)
    parser.add_argument("--neural-weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--neural-max-train-samples",
        type=int,
        default=0,
        help="optional training-row cap; 0 uses the complete inner-training partition",
    )
    parser.add_argument(
        "--neural-max-validation-samples",
        type=int,
        default=0,
        help="optional validation-row cap; 0 uses the complete model-selection partition",
    )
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


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {path}; use --overwrite")
    path.mkdir(parents=True, exist_ok=True)


def _write_csv(report: dict, path: Path) -> None:
    rows = list(report["points"]) + list(report.get("neural_points", []))
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_provenance(args: argparse.Namespace, report: dict, path: Path) -> None:
    command = shlex.join([sys.executable, *sys.argv])
    outer_command = os.environ.get("RUN_COMMAND_ORIGINAL", command)
    status = _git_value("status", "--porcelain")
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
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
        f"dimensions={','.join(str(value) for value in report['dimensions'])}",
        f"seed={args.seed}",
        f"fit_validation_row_overlap={report['n_fit_validation_row_overlap']}",
        f"fit_validation_pair_overlap={report['n_fit_validation_pair_overlap']}",
        f"final_evaluation_rows_untouched={report['n_final_evaluation_untouched']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    _prepare_output(args.output, args.overwrite)
    bundle = load_preprocessed(str(args.snapshot), mode="linear")
    sweep = sweep_svd_dimensions(
        bundle,
        args.dimensions,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    sweep.report["source_snapshot"] = str(args.snapshot.resolve())

    if args.neural:
        neural_dimensions = args.neural_dimensions
        if not neural_dimensions:
            neural_dimensions = [20 if 20 in sweep.report["dimensions"] else max(args.dimensions)]
        sweep.report["neural_points"] = list(
            evaluate_small_mlp(
                bundle,
                sweep,
                neural_dimensions,
                hidden=args.neural_hidden,
                epochs=args.neural_epochs,
                batch_size=args.neural_batch_size,
                learning_rate=args.neural_learning_rate,
                weight_decay=args.neural_weight_decay,
                max_train_samples=(
                    None
                    if args.neural_max_train_samples <= 0
                    else args.neural_max_train_samples
                ),
                max_validation_samples=(
                    None
                    if args.neural_max_validation_samples <= 0
                    else args.neural_max_validation_samples
                ),
                seed=args.seed,
                device=args.device,
            )
        )

    report_path = args.output / "fit_report.json"
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(sweep.report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    _write_csv(sweep.report, args.output / "fit_by_dimension.csv")
    plot_fit_sweep(sweep.report, args.output / "fit_curve.png")
    _write_provenance(args, sweep.report, args.output / "provenance.txt")

    print(f"Report: {report_path}")
    print(f"Figure: {args.output / 'fit_curve.png'}")
    print(f"Fit/validation row overlap: {sweep.report['n_fit_validation_row_overlap']}")
    print(f"Fit/validation pair overlap: {sweep.report['n_fit_validation_pair_overlap']}")
    print(f"Final evaluation rows untouched: {sweep.report['n_final_evaluation_untouched']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
