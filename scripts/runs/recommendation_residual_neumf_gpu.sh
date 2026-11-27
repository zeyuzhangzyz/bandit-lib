#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="${CUDA_PYTHON:-$( [[ -x $project_root/.venv-cuda/bin/python ]] && echo $project_root/.venv-cuda/bin/python || echo $project_root/.venv-cuda/Scripts/python.exe )}"
snapshot="${BLOCK_FIT_SNAPSHOT:-$project_root/data/snapshots/v1/snapshots/movielens__ml-32m__continuous__u1000}"
output="${BLOCK_FIT_OUTPUT:-$project_root/outputs/fit/v1/movielens__ml-32m__continuous__u1000__bias_residual_neumf_gpu_seed42}"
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

run_command=(
  "$python" scripts/analyze_recommendation_block_fit.py
  --snapshot "$snapshot"
  --output "$output"
  --dimensions 8 16 32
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
  --neural-dimensions 8 16 32
  --neural-architectures bias_dot residual_neumf
  --neural-hidden 128
  --neural-pretrain-epochs 15
  --neural-epochs 10
  --neural-fold-in-epochs 30
  --neural-batch-size 8192
  --neural-fold-in-batch-size 2048
  --neural-learning-rate 1e-3
  --neural-weight-decay 1e-5
  --neural-fold-in-weight-decay 1e-3
  --neural-fold-in-l2 0.1
  --neural-fold-in-bias-l2 1.0
  --device cuda
)
export RUN_COMMAND_ORIGINAL="bash scripts/runs/recommendation_residual_neumf_gpu.sh"

mkdir -p "$(dirname "$log_path")"
printf 'Snapshot: %s\n' "$snapshot"
printf 'Output: %s\n' "$output"
printf 'CUDA_VISIBLE_DEVICES: %s\n' "$CUDA_VISIBLE_DEVICES"
printf 'CPU threads: %s\n' "$OMP_NUM_THREADS"
printf 'Log: %s\n' "$log_path"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader
"$python" -c \
  "import torch; torch.manual_seed(0); x=torch.randn(8,8,device='cuda'); y=x@x; assert y.numel()==64; print('WITNESS', tuple(y.shape), torch.cuda.get_device_name(0), float(y[0,0]))"

"${run_command[@]}" 2>&1 | tee "$log_path"
