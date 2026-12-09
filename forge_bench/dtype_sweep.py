"""Dtype sweep: FP32 / TF32 / FP16 / BF16 / FP8. Section 7, lab 7.5."""

from __future__ import annotations

from dataclasses import dataclass

from forge_bench.cpu_matmul import matmul_flops
from forge_bench.gpu_matmul import run_gpu_matmul
from forge_bench.timing import TimingResult
from forge_bench.util import tflops

DEFAULT_DTYPES = ("fp32", "tf32", "fp16", "bf16", "fp8")


@dataclass
class DtypeRun:
    dtype: str
    result: TimingResult | None
    error: str | None = None
    tflops: float | None = None
    speedup_vs_fp32: float | None = None


def run_dtype_sweep(
    n: int = 4096,
    *,
    dtypes: tuple[str, ...] = DEFAULT_DTYPES,
    warmup: int = 3,
    runs: int = 5,
) -> list[DtypeRun]:
    out: list[DtypeRun] = []
    for dtype in dtypes:
        try:
            r = run_gpu_matmul(n, dtype=dtype, warmup=warmup, runs=runs)
            out.append(DtypeRun(dtype=dtype, result=r, tflops=tflops(matmul_flops(n), r.min_ms)))
        except Exception as e:  # noqa: BLE001 — teach failures clearly, keep sweeping
            out.append(DtypeRun(dtype=dtype, result=None, error=str(e)))
    base = next((r.result.min_ms for r in out if r.dtype == "fp32" and r.result), None)
    for r in out:
        if base and r.result:
            r.speedup_vs_fp32 = base / r.result.min_ms
    return out
