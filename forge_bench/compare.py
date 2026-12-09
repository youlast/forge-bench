"""CPU vs GPU MatMul comparison."""

from __future__ import annotations

from dataclasses import dataclass

from forge_bench.cpu_matmul import run_cpu_matmul
from forge_bench.gpu_matmul import run_gpu_matmul
from forge_bench.timing import TimingResult


@dataclass
class CompareResult:
    n: int
    cpu: TimingResult
    gpu: TimingResult

    @property
    def speedup(self) -> float:
        if self.gpu.mean_ms <= 0:
            return float("inf")
        return self.cpu.mean_ms / self.gpu.mean_ms


def run_compare(
    n: int = 2048,
    *,
    warmup: int = 3,
    runs: int = 5,
) -> CompareResult:
    cpu = run_cpu_matmul(n, warmup=max(1, warmup - 1), runs=runs)
    gpu = run_gpu_matmul(n, dtype="fp32", warmup=warmup, runs=runs)
    return CompareResult(n=n, cpu=cpu, gpu=gpu)
