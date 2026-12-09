#!/usr/bin/env bash
# 5-minute check before recording. Prints OK / FAIL for everything the lectures need.
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
for d in /usr/local/cuda/bin /opt/nvidia/nsight-compute/* /opt/nvidia/nsight-systems/*/bin; do [ -d "$d" ] && export PATH="$d:$PATH"; done
ok(){ echo "  OK   $1"; }; bad(){ echo "  FAIL $1"; }
chk(){ local name="$1"; shift; if "$@" >/tmp/pf.log 2>&1; then ok "$name"; else bad "$name  (see: $*)"; tail -3 /tmp/pf.log | sed 's/^/        /'; fi; }

echo "== Machine"
nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
GPUS=$(nvidia-smi -L | wc -l)

echo "== Core"
chk "forge-bench installed"          forge-bench version
chk "device-info"                    forge-bench device-info
chk "CPU tests (pytest)"             pytest -q
chk "gpu-matmul fp16"                forge-bench gpu-matmul --n 1024 --dtype fp16
chk "bandwidth (4.5)"                forge-bench bandwidth --mb 256
chk "CuPy kernels: occupancy (8.4)"  forge-bench occupancy --smem-kb 0,16
chk "roofline (5.4)"                 forge-bench roofline
chk "pcie (6.2/6.4)"                 forge-bench pcie --mb 256 --pinned

echo "== FP8 (7.3 needs H100/H200 or Ada/Blackwell)"
if forge-bench gpu-matmul --n 1024 --dtype fp8 >/tmp/pf.log 2>&1; then ok "fp8 matmul"; else bad "fp8 matmul (fine on AWS L4? no: record 7.3 on RunPod H100)"; fi

echo "== Multi-GPU (6.3 needs 2 GPUs, ideally NVLink)"
if [ "$GPUS" -ge 2 ]; then
  nvidia-smi topo -m | head -4
  nvidia-smi topo -m | grep -q "NV[0-9]" && ok "NVLink between GPUs" || bad "no NVLink (PIX/SYS): 6.3 shows PCIe only"
  chk "p2p" forge-bench p2p
else
  echo "  SKIP only $GPUS GPU (6.3 needs 2)"
fi

echo "== Nsight (section 9)"
command -v nsys >/dev/null && ok "nsys $(nsys --version | awk '{print $NF}')" || bad "nsys missing"
if command -v ncu >/dev/null; then
  if ncu --query-metrics >/tmp/pf.log 2>&1 && ! grep -q ERR_NVGPUCTRPERM /tmp/pf.log; then ok "ncu counters open"
  else bad "ncu counters blocked (ERR_NVGPUCTRPERM): record 9.3-9.5 on AWS"; fi
else bad "ncu missing"; fi
