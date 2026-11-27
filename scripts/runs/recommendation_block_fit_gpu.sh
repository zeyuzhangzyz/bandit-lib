#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="${CUDA_PYTHON:-$( [[ -x $project_root/.venv-cuda/bin/python ]] && echo $project_root/.venv-cuda/bin/python || echo $project_root/.venv-cuda/Scripts/python.exe )}"
snapshot="${BLOCK_FIT_SNAPSHOT:-$project_root/data/snapshots/v1/snapshots/movielens__ml-32m__continuous__u1000}"
output="${BLOCK_FIT_OUTPUT:-$project_root/outputs/fit/v1/movielens__ml-32m__continuous__u1000__abcd_masked_mf_gpu_seed42}"
dimensions="${BLOCK_FIT_DIMENSIONS:-4 8 16 32 64}"
neural_dimensions="${BLOCK_FIT_NEURAL_DIMENSIONS:-$dimensions}"
log_path="${BLOCK_FIT_LOG_PATH:-${output}_run.log}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export PYTHONUTF8=1

cd "$project_root"
if [[ ! -x "$python" ]]; then
  printf 'CUDA Python does not exist: %s\n' "$python" >&2
  printf 'Run scripts/runs/setup_cuda_torch.sh first.\n' >&2
  exit 1
fi
"$python" -c \
  "import torch; assert torch.cuda.is_available(), torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0))"
read -r -a dimension_args <<< "$dimensions"
read -r -a neural_dimension_args <<< "$neural_dimensions"

run_command=(
  "$python" scripts/analyze_recommendation_block_fit.py
  --snapshot "$snapshot"
  --output "$output"
  --dimensions "${dimension_args[@]}"
  --holdout-user-ratio 0.2
  --holdout-item-ratio 0.2
  --support-ratio 0.5
  --min-support 2
  --max-holdout-users 200
  --max-holdout-items 1000
  --mf-epochs 10
  --mf-batch-size 32768
  --mf-learning-rate 5e-3
  --mf-l2 1e-4
  --mf-fold-in-l2 0.1
  --seed 42
  --neural
  --neural-dimensions "${neural_dimension_args[@]}"
  --neural-hidden 64
  --neural-epochs 5
  --neural-fold-in-epochs 10
  --neural-batch-size 32768
  --neural-learning-rate 1e-3
  --neural-weight-decay 1e-5
  --neural-fold-in-weight-decay 1e-4
  --device cuda
)
mkdir -p "$(dirname "$log_path")"
printf 'Snapshot: %s\n' "$snapshot"
printf 'Output: %s\n' "$output"
printf 'Dimensions: %s\n' "$dimensions"
printf 'CUDA_VISIBLE_DEVICES: %s\n' "$CUDA_VISIBLE_DEVICES"
printf 'CPU threads for ridge fold-in: %s\n' "$OMP_NUM_THREADS"
printf 'Log: %s\n' "$log_path"

"${run_command[@]}" 2>&1 | tee "$log_path"
