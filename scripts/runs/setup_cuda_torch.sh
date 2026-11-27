#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cuda_venv="${CUDA_VENV:-$project_root/.venv-cuda}"
base_python="${BASE_PYTHON:-$( [[ -x $project_root/.venv/bin/python ]] && echo $project_root/.venv/bin/python || echo $project_root/.venv/Scripts/python.exe )}"
cuda_python="$( [[ -d $cuda_venv/bin ]] && echo $cuda_venv/bin/python || echo $cuda_venv/Scripts/python.exe )"

cd "$project_root"
if [[ ! -x "$base_python" ]]; then
  printf 'Base Python does not exist: %s\n' "$base_python" >&2
  exit 1
fi
if [[ ! -x "$cuda_python" ]]; then
  uv venv --python "$base_python" "$cuda_venv"
fi

uv pip install --python "$cuda_python" --editable ".[dev]"
uv pip install \
  --python "$cuda_python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.11.0"

"$cuda_python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit(f"CUDA unavailable in torch {torch.__version__}")
device = torch.device("cuda:0")
x = torch.randn(4096, 64, device=device, requires_grad=True)
loss = x.square().mean()
loss.backward()
torch.cuda.synchronize(device)
print(f"torch={torch.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"device={torch.cuda.get_device_name(device)}")
print(f"witness_loss={loss.item():.8f}")
PY
