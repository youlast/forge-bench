"""Basic CPU-path tests (no GPU required)."""

from forge_bench.cpu_matmul import run_cpu_matmul
from forge_bench.timing import benchmark


def test_cpu_matmul_runs():
    result = run_cpu_matmul(64, warmup=1, runs=2)
    assert result.mean_ms > 0
    assert len(result.times_ms) == 2


def test_benchmark_sync_false():
    n = {"i": 0}

    def fn() -> None:
        n["i"] += 1

    result = benchmark(fn, warmup=1, runs=3, sync_cuda=False, label="noop")
    assert n["i"] == 4
    assert result.mean_ms >= 0
