"""Section 4, lab 4.6 — where do caches end and VRAM begin?

Sweep the working-set size. Each size is read many times *inside one kernel*
(forge_bench/kernels/memory_probe.cu), so launch overhead does not hide the cache effect.
Small working sets are served from L2; once the set is larger than L2, reads go to
VRAM (HBM/GDDR) and effective bandwidth drops to the DRAM roof.

Why a hand-written CuPy kernel and not ``x.expand(reps, n).sum()`` in PyTorch?
A reduction over a stride-0 view is not contiguous, so PyTorch falls back to a generic
indexed kernel (integer index math per element, no vector loads); and ordinary loads are
also cached in each SM's L1. Both distort the curve. The kernel uses 16-byte loads that
bypass L1 (``__ldcg``), and we count exactly the bytes it reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forge_bench.kernels import get_kernel, require_cupy, time_kernel
from forge_bench.util import gbps


@dataclass
class ProbeRow:
    size_bytes: int
    reps: int
    ms: float
    gb_per_s: float


def _sizes(min_kb: int, max_mb: int) -> list[int]:
    if min_kb < 1:
        raise ValueError("--min-kb must be >= 1")  # 0 would double forever
    s, out = min_kb * 1024, []
    while s <= max_mb * 1024 * 1024:
        out.append(s)
        s *= 2
    return out


def run_memory_probe(min_kb: int = 64, max_mb: int = 1024, target_mb: int = 2048) -> list[ProbeRow]:
    cp = require_cupy()
    k = get_kernel("memory_probe", "probe_read")
    attrs = cp.cuda.Device().attributes
    threads = 256
    # enough blocks to fill every SM once (one "wave")
    resident_blocks = attrs["MultiProcessorCount"] * max(1, attrs["MaxThreadsPerMultiProcessor"] // threads)
    out = cp.zeros(1, dtype=cp.float32)
    rows: list[ProbeRow] = []
    for size in _sizes(min_kb, max_mb):
        n4 = size // 16                                    # float4 elements
        x = cp.ones(n4 * 4, dtype=cp.float32)
        gx = min(math.ceil(n4 / threads), resident_blocks)  # blocks across the working set
        gy = max(1, resident_blocks // gx)                  # copies reading the same bytes
        reps = max(1, math.ceil(target_mb * 1024 * 1024 / (size * gy)))
        args = (x, np.int64(n4), np.int32(reps), out)
        ms = min(time_kernel(lambda g=(gx, gy), a=args: k(g, (threads,), a), warmup=2, runs=5))
        bytes_read = size * gy * reps                       # what the kernel really read
        rows.append(ProbeRow(size_bytes=size, reps=gy * reps, ms=ms, gb_per_s=gbps(bytes_read, ms)))
        del x
    return rows
