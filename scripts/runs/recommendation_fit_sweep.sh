#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
snapshot="${FIT_SNAPSHOT:-$project_root/data/snapshots/v1/snapshots/movielens__ml-32m__continuous__u1000}"
output="${FIT_OUTPUT:-$project_root/outputs/fit/v1/movielens__ml-32m__continuous__u1000}"
dimensions="${FIT_DIMENSIONS:-4 8 16 20 32 64}"
neural_dimensions="${FIT_NEURAL_DIMENSIONS:-$dimensions}"
log_path="${FIT_LOG_PATH:-${output}_run.log}"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUTF8=1

cd "$project_root"
read -r -a dimension_args <<< "$dimensions"
read -r -a neural_dimension_args <<< "$neural_dimensions"

run_command=(
  uv run --extra neural python scripts/analyze_recommendation_fit.py
  --snapshot "$snapshot"
  --output "$output"
  --dimensions "${dimension_args[@]}"
  --validation-ratio 0.2
  --seed 42
  --neural
  --neural-dimensions "${neural_dimension_args[@]}"
  --neural-hidden 64
  --neural-epochs 5
  --neural-batch-size 1024
  --neural-weight-decay 1e-5
  --neural-max-train-samples 0
  --neural-max-validation-samples 0
  --device cpu
)
export RUN_COMMAND_ORIGINAL="${run_command[*]}"

mkdir -p "$(dirname "$log_path")"
printf 'Snapshot: %s\n' "$snapshot"
printf 'Output: %s\n' "$output"
printf 'SVD dimensions: %s\n' "$dimensions"
printf 'MLP dimensions: %s\n' "$neural_dimensions"
printf 'CPU threads: %s\n' "$OMP_NUM_THREADS"
printf 'Log: %s\n' "$log_path"

"${run_command[@]}" 2>&1 | tee "$log_path"
