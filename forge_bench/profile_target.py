"""Section 9 — workloads to profile with Nsight Systems / Nsight Compute.

Each step is wrapped in an NVTX range ("step 0", "step 1", …) so it shows up as a
labelled bar on the nsys timeline.

  matmul     fp16 GEMM 4096³ per step — healthy, compute-bound
  decode     a decode-like step: 16 GEMVs over different weight matrices — memory-bound
  planted-1  ┐
  planted-2  ├ each hides one classic bottleneck. Profile first, then run with --reveal.
  planted-3  ┘
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from forge_bench.util import require_cuda

SCENARIOS = ("matmul", "decode", "planted-1", "planted-2", "planted-3")

REVEAL = {
    "planted-1": (
        "pageable host->device copy + .item() sync every step",
        "Memcpy HtoD (Pageable) every step, followed by cudaStreamSynchronize / a gap on the GPU row",
        "pin + preallocate the input buffer, copy with non_blocking=True, read the scalar every N steps",
    ),
    "planted-2": (
        "hundreds of tiny elementwise kernels launched from a Python loop",
        "a dense comb of very short kernels; CUDA API row full of cudaLaunchKernel; GPU mostly idle between them",
        "fuse: one vectorized op (or torch.compile / a custom kernel) instead of a Python loop",
    ),
    "planted-3": (
        "CPU-side NumPy preprocessing starves the GPU",
        "long gaps on the GPU row while the CPU thread (osrt / Python) is busy; kernels themselves are short",
        "move preprocessing to the GPU, overlap it in a DataLoader worker, or prepare the next batch while the GPU works",
    ),
}


@contextmanager
def nvtx(torch, name: str):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@dataclass
class ProfileResult:
    scenario: str
    steps: int
    step_ms: list[float]

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.step_ms)

    @property
    def stdev_ms(self) -> float:
        return statistics.stdev(self.step_ms) if len(self.step_ms) > 1 else 0.0


def _make_step(torch, scenario: str) -> Callable[[], None]:
    dev = "cuda"
    if scenario == "matmul":
        a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
        b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
        return lambda: a @ b

    if scenario == "decode":
        # 16 "layers", each a different 4096×4096 fp16 matrix (512 MB total > any L2) times one token
        ws = [torch.randn(4096, 4096, device=dev, dtype=torch.float16) for _ in range(16)]
        x = torch.randn(4096, 1, device=dev, dtype=torch.float16)

        def step() -> None:
            h = x
            for w in ws:
                h = w @ h
            return h

        return step

    if scenario == "planted-1":
        w = torch.randn(2048, 2048, device=dev)

        def step() -> None:
            batch = torch.randn(2048, 2048)          # fresh pageable host tensor every step
            xb = batch.to(dev)                       # synchronous pageable H2D copy
            y = xb @ w
            _ = y.sum().item()                       # forces a full sync every step

        return step

    if scenario == "planted-2":
        x = torch.randn(1 << 16, device=dev)

        def step() -> None:
            h = x
            for _ in range(400):                     # 400 iterations × (mul + add) = ~800 tiny kernel launches
                h = h * 1.0001 + 0.0001
            return h

        return step

    if scenario == "planted-3":
        w = torch.randn(1024, 1024, device=dev)
        rng = np.random.default_rng(0)
        pinned = torch.empty(1024, 1024).pin_memory()

        def step() -> None:
            raw = rng.standard_normal((1024, 1024)).astype(np.float32)
            feat = np.sort(raw, axis=1)              # heavy CPU work on the critical path
            feat = (feat - feat.mean(axis=1, keepdims=True)) / (feat.std(axis=1, keepdims=True) + 1e-6)
            pinned.copy_(torch.from_numpy(feat))
            xb = pinned.to(dev, non_blocking=True)
            return xb @ w

        return step

    raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")


def run_profile_target(scenario: str = "matmul", steps: int = 50, warmup: int = 3) -> ProfileResult:
    torch = require_cuda()
    step = _make_step(torch, scenario)
    with nvtx(torch, "warmup"):
        for _ in range(warmup):
            step()
            # sync every step: planted-3 refills a pinned buffer that the previous step's
            # non_blocking copy may still be reading
            torch.cuda.synchronize()
    times = []
    with nvtx(torch, f"profile-target {scenario}"):
        for i in range(steps):
            t0 = time.perf_counter()
            with nvtx(torch, f"step {i}"):
                step()
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    return ProfileResult(scenario, steps, times)
