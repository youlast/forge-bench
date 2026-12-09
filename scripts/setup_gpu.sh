#!/usr/bin/env bash
# One-shot setup of forge-bench on a rented GPU machine (RunPod pod or AWS VM).
# Usage:  cd forge-bench && bash scripts/setup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# Pip cache on the pod disk, not on a network volume (RunPod sets it to /workspace).
export PIP_CACHE_DIR="$HOME/.cache/pip"

echo "== 1. GPU and driver"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
CUDA_MAJOR=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -1)
echo "Driver supports CUDA ${CUDA_MAJOR}"

echo "== 2. Python env (reuses the image's CUDA PyTorch if it has one)"
PY=${PY:-python3}
$PY -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "CUDA PyTorch already present: $(python -c 'import torch;print(torch.__version__)')"
else
  echo "Installing CUDA PyTorch (cu12x wheels)"
  pip install -q torch --index-url https://download.pytorch.org/whl/cu124
fi

echo "== 3. forge-bench with all extras"
if [ "${CUDA_MAJOR}" = "11" ]; then
  pip install -q -e ".[gpu,dev]" cupy-cuda11x
else
  pip install -q -e ".[all]"
fi

echo "== 4. Nsight tools on PATH (needed only for section 9)"
for d in /usr/local/cuda/bin /opt/nvidia/nsight-compute/* /opt/nvidia/nsight-systems/*/bin; do
  [ -d "$d" ] && export PATH="$d:$PATH"
done
command -v nsys >/dev/null && nsys --version || echo "nsys: not found (only needed for 9.2-9.5)"
command -v ncu  >/dev/null && ncu --version | tail -1 || echo "ncu: not found (only needed for 9.3-9.5)"

echo
echo "Done. In every new terminal run:  source $(pwd)/.venv/bin/activate"
echo "Next: bash scripts/preflight.sh"
