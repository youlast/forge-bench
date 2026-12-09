"""Section 1, lab 1.7 — the timing trap.

GPU work is asynchronous: the CPU enqueues a kernel and returns immediately.
Stop the clock without synchronizing and you measure *placing the order*, not the work.
Also: launch overhead of tiny kernels (Sections 1 and 8).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from forge_bench.util import require_cuda


@dataclass
class SyncDemoResult:
    n: int
    no_sync_ms: float
    with_sync_ms: float

    @property
    def ratio(self) -> float:
        return self.with_sync_ms / self.no_sync_ms if self.no_sync_ms > 0 else float("inf")


def run_sync_demo(n: int = 4096, repeats: int = 5) -> SyncDemoResult:
    torch = require_cuda()
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    _ = a @ b
    torch.cuda.synchronize()  # warmup

    no_sync, with_sync = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _c = a @ b                      # WRONG: only enqueues the kernel
        no_sync.append((time.perf_counter() - t0) * 1e3)
        torch.cuda.synchronize()        # let it finish before the next sample

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _c = a @ b
        torch.cuda.synchronize()        # RIGHT: wait for the GPU
        with_sync.append((time.perf_counter() - t0) * 1e3)
    return SyncDemoResult(n=n, no_sync_ms=min(no_sync), with_sync_ms=min(with_sync))


@dataclass
class LaunchOverheadResult:
    size: int
    iters: int
    per_launch_us: float
    fused_us: float
    fused_equiv_per_elem_ns: float


def run_launch_overhead(size: int = 1024, iters: int = 1000) -> LaunchOverheadResult:
    """`iters` tiny kernels on `size` elements vs one kernel on size·iters elements."""
    torch = require_cuda()
    x = torch.zeros(size, device="cuda")
    big = torch.zeros(size * iters, device="cuda")
    for _ in range(50):
        x.add_(1.0)
    big.add_(1.0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        x.add_(1.0)                     # one launch each
    torch.cuda.synchronize()
    tiny_total = time.perf_counter() - t0

    t0 = time.perf_counter()
    big.add_(1.0)                       # same total elements, one launch
    torch.cuda.synchronize()
    fused = time.perf_counter() - t0
    return LaunchOverheadResult(
        size=size,
        iters=iters,
        per_launch_us=tiny_total / iters * 1e6,
        fused_us=fused * 1e6,
        fused_equiv_per_elem_ns=fused / (size * iters) * 1e9,
    )
