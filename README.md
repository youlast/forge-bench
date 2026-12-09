# forge-bench

**ForgeLLM · Course 1 companion** — a teaching-first GPU benchmarking CLI.

Not an LLM server. A toolkit to *see* why GPUs are fast for LLMs — and when they are not — with numbers from your own machine.

```text
CPU MatMul    184.00 ms   (numpy float32)
GPU MatMul      4.70 ms   (torch.cuda fp32)
Speedup        39.15x                          ← example: laptop CPU vs Tesla T4
```

## Install

```bash
cd forge-bench
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                # numpy, rich, typer, torch, pytest, ruff
```

PyTorch must be a **CUDA build** for GPU commands — copy the command for your platform from <https://pytorch.org/get-started/locally/>.

Optional extras:

```bash
pip install -e ".[gpu]"                # + nvidia-ml-py: bus width, theoretical bandwidth, PCIe link, GPU-Util sampling
pip install -e ".[kernels]"            # + CuPy: real CUDA C kernels for warps / divergence / memory-probe / coalescing / occupancy
```

CuPy wheel must match your driver's CUDA major version: `cupy-cuda12x` (default) or `cupy-cuda11x`.

## Commands — one per lab

| Section | Command | What you learn |
|---|---|---|
| 1 CPU vs GPU | `cpu-matmul`, `gpu-matmul`, `compare` | the same math on two machines |
| | `sync-demo` | why timing without `synchronize()` lies |
| | `launch-overhead` | the fixed cost of every kernel launch |
| 2 Architecture | `device-info` | SMs, compute capability, caches, limits |
| 3 Warps | `launch-config`, `divergence` | block size, warps, branch divergence (CUDA C) |
| 4 Memory | `bandwidth`, `memory-probe`, `coalescing` | VRAM speed, L2 cliff, strided access |
| | `kv-cache`, `vram-estimate` | will this model fit? (CPU-only) |
| 5 Roofline | `roofline`, `intensity-sweep` | memory- vs compute-bound; decode vs prefill |
| 6 Interconnect | `pcie`, `pcie-sweep`, `overlap`, `p2p` | pinned vs pageable, streams, multi-GPU |
| 7 Formats | `formats`, `dtype-sweep`, `accuracy` | fp32 / tf32 / fp16 / bf16 / fp8: speed vs error |
| 8 Occupancy | `occupancy`, `util-trap` | occupancy limits; "100% util but slow" |
| 9 Nsight | `profile-target` | NVTX-annotated workloads + planted bottlenecks |
| 10 Capstone | `suite`, `report show/diff`, `list`, `run` | reports and plugins |

Every command has `--help`; most accept `--json PATH`.

## Quick tour

```bash
forge-bench device-info
forge-bench compare --n 2048
forge-bench sync-demo
forge-bench kv-cache --model llama-3-8b --ctx 8192 --batch 8      # no GPU needed
forge-bench roofline
forge-bench intensity-sweep --m 1,16,256,4096
forge-bench dtype-sweep --n 4096
forge-bench accuracy --device cpu                                  # no GPU needed
forge-bench suite --quick --json report.json --md report.md
```

## Profiling with Nsight (Section 9)

```bash
nsys profile -t cuda,nvtx,osrt -o fb_matmul forge-bench profile-target --scenario matmul
nsys stats fb_matmul.nsys-rep
ncu --set full -k regex:gemm -c 1 -o fb_gemm forge-bench profile-target --scenario matmul --steps 3

# find the bottleneck yourself, then check:
forge-bench profile-target --scenario planted-1
forge-bench profile-target --scenario planted-1 --reveal
```

## Write your own benchmark (Section 10)

Drop a file into `forge_bench/plugins/`:

```python
from forge_bench.plugins import BenchResult, register
from forge_bench.timing import benchmark
from forge_bench.util import require_cuda, torch_dtype

@register("rmsnorm", help="RMSNorm over rows, memory-bound")
def run(n: int = 8192, dtype: str = "fp16", runs: int = 5) -> BenchResult:
    torch = require_cuda()
    x = torch.randn(n, n, device="cuda", dtype=torch_dtype(torch, dtype))
    w = torch.ones(n, device="cuda", dtype=x.dtype)
    f = lambda: x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * w
    t = benchmark(f, runs=runs)
    return BenchResult("rmsnorm", t, metrics={"GB/s": 2 * x.numel() * x.element_size() / (t.min_ms / 1e3) / 1e9})
```

```bash
forge-bench list
forge-bench run rmsnorm --n 4096 --dtype bf16
```

Keyword arguments become flags. Third-party packages can register plugins through the `forge_bench.plugins` entry-point group.

## Measurement rules this tool follows

1. Warmup before measuring; several runs; report min and mean.
2. GPU timing uses CUDA events or `torch.cuda.synchronize()` — never a bare CPU timer.
3. Every number is a rate with its unit (GFLOP/s, TFLOP/s, GB/s), and GB = 10⁹ bytes.
4. Every report records device, driver, torch version and time — numbers without context are noise.

## Layout

```text
forge_bench/
├── cli.py              # all commands
├── timing.py, util.py  # warmup + sync, CUDA-event timer, units
├── device.py           # device-info
├── cpu_matmul.py  gpu_matmul.py  compare.py  sync_demo.py
├── bandwidth.py   memory_probe.py  llm_math.py
├── roofline.py    pcie.py  formats.py  dtype_sweep.py
├── kernel_bench.py util_trap.py  profile_target.py
├── suite.py       report.py
├── kernels/        # CUDA C sources: saxpy, divergence, strided, occupancy, spin
└── plugins/        # softmax.py — copy it to add a benchmark
tests/              # CPU-only tests: pytest -q
```

## Development

```bash
pytest -q            # runs without a GPU
ruff check forge_bench tests
```

## License

MIT

> CI: copy `ci/github-actions-ci.yml` to `.github/workflows/ci.yml` when you publish the repo (CPU-only: ruff + pytest).
