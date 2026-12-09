# Changelog

## 0.2.0 — Course 1 complete

- New commands for every lab: `sync-demo`, `launch-overhead`, `memory-probe`, `coalescing`,
  `kv-cache`, `vram-estimate`, `roofline`, `intensity-sweep`, `pcie-sweep`, `overlap`, `p2p`,
  `formats`, `accuracy`, `launch-config`, `divergence`, `occupancy`, `util-trap`,
  `profile-target`, `suite`, `report show|diff`, `list`, `run`.
- Real CUDA C kernels (via CuPy/NVRTC) in `forge_bench/kernels/*.cu`.
- `gpu-matmul` / `dtype-sweep`: `tf32`, real `fp8` via `torch._scaled_mm` (sm_89+), TFLOP/s.
- `device-info`: compute capability, L2, per-SM limits, theoretical bandwidth and PCIe link (NVML).
- `bandwidth` now reports read + write traffic and uses CUDA events.
- Plugin registry (`forge_bench/plugins/`), Markdown/JSON suite reports, CPU-only test suite + CI.

## 0.1.0

- CPU/GPU MatMul, compare, dtype sweep, bandwidth, PCIe, JSON reports.
