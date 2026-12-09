"""CPU matrix multiply benchmark (NumPy → BLAS). Section 1, lab 1.6."""

from __future__ import annotations

import numpy as np

from forge_bench.timing import TimingResult, benchmark


def matmul_flops(n: int) -> float:
    """An n×n @ n×n matmul does n³ multiply-adds = 2·n³ floating-point operations."""
    return 2.0 * n**3


def run_cpu_matmul(
    n: int = 2048,
    *,
    warmup: int = 2,
    runs: int = 5,
    seed: int = 0,
) -> TimingResult:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)

    def once() -> None:
        _ = a @ b  # NumPy hands this to an optimized, multi-threaded BLAS

    return benchmark(once, warmup=warmup, runs=runs, label=f"cpu-matmul n={n}", sync_cuda=False)
