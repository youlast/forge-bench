"""Example plugin: row-wise softmax (memory-bound). Copy this file to add your own benchmark."""

from __future__ import annotations

from forge_bench.plugins import BenchResult, register
from forge_bench.timing import benchmark
from forge_bench.util import require_cuda, torch_dtype


@register("softmax", help="Row-wise softmax, memory-bound")
def run(n: int = 8192, dtype: str = "fp16", runs: int = 5) -> BenchResult:
    torch = require_cuda()
    x = torch.randn(n, n, device="cuda", dtype=torch_dtype(torch, dtype))
    t = benchmark(lambda: torch.softmax(x, dim=-1), warmup=3, runs=runs, sync_cuda=True)
    bytes_moved = 2 * x.numel() * x.element_size()  # read x once, write y once (ideal)
    return BenchResult(
        name="softmax",
        timing=t,
        params={"n": n, "dtype": dtype},
        metrics={"GB/s": bytes_moved / (t.min_ms / 1e3) / 1e9},
    )
