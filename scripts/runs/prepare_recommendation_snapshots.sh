#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
raw_root="${RAW_DATA_ROOT:-$project_root/data/raw}"
output_root="${SNAPSHOT_OUTPUT_ROOT:-$project_root/data/snapshots/v1}"
datasets="${SNAPSHOT_DATASETS:-movielens yelp lastfm kuairec}"
user_tiers="${SNAPSHOT_USER_TIERS:-1000 10000 100000}"
feedback_types="${SNAPSHOT_FEEDBACK_TYPES:-continuous binary}"
log_path="${SNAPSHOT_LOG_PATH:-${output_root}_run.log}"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUTF8=1

cd "$project_root"

read -r -a dataset_args <<< "$datasets"
read -r -a tier_args <<< "$user_tiers"
read -r -a feedback_args <<< "$feedback_types"

run_command=(
  uv run --extra data python scripts/prepare_recommendation_snapshots.py
  --raw-root "$raw_root"
  --output "$output_root"
  --datasets "${dataset_args[@]}"
  --user-tiers "${tier_args[@]}"
  --feedback-types "${feedback_args[@]}"
  --k-core 5
  --dim 20
  --train-ratio 0.8
  --seed 42
  --chunksize 1000000
  --kuairec-matrix big
)

export RUN_COMMAND_ORIGINAL="${run_command[*]}"

mkdir -p "$(dirname "$log_path")"

printf 'Raw root: %s\n' "$raw_root"
printf 'Output: %s\n' "$output_root"
printf 'Datasets: %s\n' "$datasets"
printf 'User tiers: %s\n' "$user_tiers"
printf 'Feedback: %s\n' "$feedback_types"
printf 'CPU threads: %s\n' "$OMP_NUM_THREADS"
printf 'Log: %s\n' "$log_path"

"${run_command[@]}" 2>&1 | tee "$log_path"
