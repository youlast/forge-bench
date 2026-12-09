"""Section 8 — "100% GPU-Util and still slow".

nvidia-smi / NVML "GPU utilization" = share of the sample period during which at least
one kernel was running. It says nothing about how many SMs were busy or how close the
kernel came to the hardware's peak. Here we run two workloads and sample utilization:

  1. a Python loop of tiny kernels (1024 elements) — util looks high, real work ~0
  2. a big fp16 GEMM — util 100% AND high TFLOP/s
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

from forge_bench.util import require_cuda


class UtilSampler:
    """Samples GPU utilization every `period` seconds via NVML, falling back to nvidia-smi."""

    def __init__(self, index: int = 0, period: float = 0.1):
        self.index, self.period = index, period
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self.source = "none"
        self._nv = None
        try:
            import pynvml as nv

            nv.nvmlInit()
            self._h = nv.nvmlDeviceGetHandleByIndex(index)
            self._nv = nv
            self.source = "NVML"
        except Exception:  # noqa: BLE001
            if shutil.which("nvidia-smi"):
                self.source = "nvidia-smi"
                self.period = max(period, 0.25)

    def _read(self) -> int | None:
        if self._nv is not None:
            return int(self._nv.nvmlDeviceGetUtilizationRates(self._h).gpu)
        if self.source == "nvidia-smi":
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.index}", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            return int(out) if out.isdigit() else None
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                v = self._read()
                if v is not None:
                    self.samples.append(v)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.period)

    def __enter__(self):
        if self.source != "none":
            self._thr = threading.Thread(target=self._loop, daemon=True)
            self._thr.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2)

    @property
    def mean(self) -> float | None:
        # drop the first sample: the window may include idle time before the workload started
        s = self.samples[1:] or self.samples
        return sum(s) / len(s) if s else None


@dataclass
class TrapRow:
    workload: str
    seconds: float
    util_pct: float | None
    achieved_tflops: float
    util_source: str


def run_util_trap(seconds: float = 5.0, tiny: int = 1024, gemm_n: int = 8192) -> list[TrapRow]:
    torch = require_cuda()
    rows = []

    # 1) tiny-kernel loop: GPU always has *something* queued, but each kernel is ~1 µs of work
    x = torch.zeros(tiny, device="cuda")
    flops = 0
    with UtilSampler(torch.cuda.current_device()) as s:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for _ in range(200):
                x.add_(1.0)
            flops += 200 * tiny
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    rows.append(TrapRow(f"tiny-kernel loop (size {tiny})", dt, s.mean, flops / dt / 1e12, s.source))

    # 2) big GEMM
    a = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    b = torch.randn(gemm_n, gemm_n, device="cuda", dtype=torch.float16)
    flops = 0
    with UtilSampler(torch.cuda.current_device()) as s:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            _ = a @ b
            flops += 2.0 * gemm_n**3
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    rows.append(TrapRow(f"big GEMM (n={gemm_n}, fp16)", dt, s.mean, flops / dt / 1e12, s.source))
    return rows
