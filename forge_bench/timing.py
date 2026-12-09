"""Warmup + timing helpers. Always synchronize CUDA before stopping the clock."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class TimingResult:
    times_ms: list[float]
    label: str

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.times_ms)

    @property
    def stdev_ms(self) -> float:
        if len(self.times_ms) < 2:
            return 0.0
        return statistics.stdev(self.times_ms)

    @property
    def min_ms(self) -> float:
        return min(self.times_ms)


def _cuda_synchronize() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def benchmark(
    fn: Callable[[], None],
    *,
    warmup: int = 3,
    runs: int = 5,
    label: str = "",
    sync_cuda: bool = True,
) -> TimingResult:
    """Run ``fn`` repeatedly and return wall times in milliseconds."""
    for _ in range(warmup):
        fn()
        if sync_cuda:
            _cuda_synchronize()

    times: list[float] = []
    for _ in range(runs):
        if sync_cuda:
            _cuda_synchronize()
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            _cuda_synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    return TimingResult(times_ms=times, label=label)
