"""Device memory bandwidth (VRAM → VRAM copy). Sections 4–5.

A copy reads N bytes and writes N bytes, so DRAM traffic is 2·N. We report that traffic,
which is what you compare to the datasheet bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass

from forge_bench.util import cuda_event_timer, gbps, require_cuda


@dataclass
class BandwidthResult:
    bytes_copied: int
    bytes_moved: int
    mean_ms: float
    min_ms: float
    gb_per_s: float
    direction: str


def run_bandwidth(mb: int = 512, *, warmup: int = 3, runs: int = 10) -> BandwidthResult:
    torch = require_cuda()
    nbytes = mb * 1024 * 1024
    src = torch.empty(nbytes // 4, device="cuda", dtype=torch.float32).fill_(1.0)
    dst = torch.empty_like(src)
    t = cuda_event_timer(lambda: dst.copy_(src), warmup=warmup, runs=runs, label="d2d-copy")
    moved = 2 * nbytes  # read src + write dst
    return BandwidthResult(
        bytes_copied=nbytes,
        bytes_moved=moved,
        mean_ms=t.mean_ms,
        min_ms=t.min_ms,
        gb_per_s=gbps(moved, t.min_ms),
        direction="device→device copy (read + write)",
    )


def measure_peak_bandwidth_gbs(mb: int = 512) -> float:
    return run_bandwidth(mb, runs=10).gb_per_s
