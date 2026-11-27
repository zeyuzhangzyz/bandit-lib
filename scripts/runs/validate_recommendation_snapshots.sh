#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
release_root="${SNAPSHOT_RELEASE_ROOT:-$project_root/data/snapshots/v1}"
report_path="${SNAPSHOT_VALIDATION_REPORT:-${release_root}/validation.json}"
log_path="${SNAPSHOT_VALIDATION_LOG:-${release_root}/validation.log}"
provenance_path="${release_root}/validation_provenance.txt"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1

cd "$project_root"

run_command=(
  uv run python scripts/validate_recommendation_snapshots.py
  --root "$release_root"
  --output "$report_path"
  --check-arena
)
export RUN_COMMAND_ORIGINAL="${run_command[*]}"

{
  printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'task_type=cpu_only\n'
  printf 'gpu=N/A\n'
  printf 'git_branch=%s\n' "$(git branch --show-current)"
  printf 'git_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'git_dirty=%s\n' "$(test -z "$(git status --porcelain)" && printf false || printf true)"
  printf 'command=%s\n' "$RUN_COMMAND_ORIGINAL"
  printf 'input=%s\n' "$release_root/manifest.json"
  printf 'output=%s\n' "$report_path"
  printf 'log=%s\n' "$log_path"
} > "$provenance_path"

"${run_command[@]}" 2>&1 | tee "$log_path"
