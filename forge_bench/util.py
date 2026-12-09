"""Shared helpers: torch/CUDA access, dtype parsing, GPU timing with CUDA events."""

from __future__ import annotations

import statistics
from collections.abc import Callable

from forge_bench.timing import TimingResult

DTYPE_BYTES = {"fp64": 8, "fp32": 4, "tf32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def require_torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depends on env
        raise RuntimeError(
            "PyTorch is required for this benchmark. Install: pip install -e '.[gpu]' "
            "(pick the CUDA build at https://pytorch.org/get-started/locally/)"
        ) from e
    return torch


def require_cuda():
    torch = require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check `nvidia-smi` and that torch is a CUDA build "
            "(python -c 'import torch; print(torch.version.cuda)')."
        )
    return torch


def torch_dtype(torch, name: str):
    key = name.lower().replace("float", "fp").replace("bfloat", "bf")
    mapping = {
        "fp64": torch.float64,
        "fp32": torch.float32,
        "tf32": torch.float32,  # TF32 is an fp32 tensor with TF32 math enabled
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp8": getattr(torch, "float8_e4m3fn", None),
        "fp8_e5m2": getattr(torch, "float8_e5m2", None),
    }
    if key not in mapping or mapping[key] is None:
        available = ", ".join(k for k, v in mapping.items() if v is not None)
        raise ValueError(f"Unsupported dtype {name!r}. Available: {available}")
    return mapping[key]


def cuda_event_timer(fn: Callable[[], None], *, warmup: int = 3, runs: int = 10, inner: int = 1, label: str = "") -> TimingResult:
    """Time GPU work with CUDA events (device-side clock). ``inner`` repeats fn per sample
    so very short kernels are measurable; reported time is per single call."""
    torch = require_cuda()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / inner)
    return TimingResult(times_ms=times, label=label)


def gbps(nbytes: float, ms: float) -> float:
    return nbytes / (ms / 1000.0) / 1e9 if ms > 0 else float("inf")


def tflops(flops: float, ms: float) -> float:
    return flops / (ms / 1000.0) / 1e12 if ms > 0 else float("inf")


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


def parse_int_list(s: str) -> list[int]:
    return [int(float(x)) for x in str(s).replace(" ", "").split(",") if x]
