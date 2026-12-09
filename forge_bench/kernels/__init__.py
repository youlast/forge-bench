"""Real CUDA C kernels, compiled at runtime with NVRTC through CuPy.

Install: pip install -e ".[kernels]"   (cupy-cuda12x; use cupy-cuda11x for CUDA 11 drivers)
Read the .cu files next to this module — they are part of the course material.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent


def require_cupy():
    try:
        import cupy as cp
    except ImportError as e:
        raise RuntimeError(
            "This lab compiles real CUDA kernels with CuPy. Install: pip install -e '.[kernels]' "
            "(package cupy-cuda12x; cupy-cuda11x for CUDA 11 drivers)."
        ) from e
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("CuPy is installed but no CUDA device is usable.") from e
    if count == 0:
        raise RuntimeError("CuPy is installed but no CUDA device is usable.")
    return cp


def source(name: str) -> str:
    return (HERE / f"{name}.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def get_kernel(file: str, func: str):
    cp = require_cupy()
    module = cp.RawModule(code=source(file), options=("-std=c++14",))
    return module.get_function(func)


def time_kernel(launch, *, warmup: int = 3, runs: int = 10) -> list[float]:
    """Time a launch callable with CUDA events. Returns per-run ms."""
    cp = require_cupy()
    for _ in range(warmup):
        launch()
    cp.cuda.Device().synchronize()
    out = []
    for _ in range(runs):
        s, e = cp.cuda.Event(), cp.cuda.Event()
        s.record()
        launch()
        e.record()
        e.synchronize()
        out.append(cp.cuda.get_elapsed_time(s, e))
    return out
