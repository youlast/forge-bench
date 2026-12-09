"""Section 5 — arithmetic intensity and the roofline model.

    arithmetic intensity (AI) = FLOPs / bytes moved to/from DRAM
    attainable = min(peak_compute, AI × peak_bandwidth)
    ridge point = peak_compute / peak_bandwidth   (FLOP/byte)

Below the ridge a kernel is memory-bound, above it compute-bound.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from forge_bench.util import cuda_event_timer, require_cuda, tflops


@dataclass
class KernelPoint:
    name: str
    flops: float
    bytes: float
    ms: float
    peak_tflops: float
    peak_gbs: float

    @property
    def ai(self) -> float:
        return self.flops / self.bytes

    @property
    def achieved_tflops(self) -> float:
        return tflops(self.flops, self.ms)

    @property
    def achieved_gbs(self) -> float:
        return self.bytes / (self.ms / 1e3) / 1e9

    @property
    def roof_tflops(self) -> float:
        return min(self.peak_tflops, self.ai * self.peak_gbs / 1e3)

    @property
    def pct_of_roof(self) -> float:
        return 100.0 * self.achieved_tflops / self.roof_tflops if self.roof_tflops else 0.0

    @property
    def bound(self) -> str:
        return "memory" if self.ai < ridge(self.peak_tflops, self.peak_gbs) else "compute"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(ai=self.ai, achieved_tflops=self.achieved_tflops, achieved_gbs=self.achieved_gbs,
                 roof_tflops=self.roof_tflops, pct_of_roof=self.pct_of_roof, bound=self.bound)
        return d


def ridge(peak_tflops: float, peak_gbs: float) -> float:
    return peak_tflops * 1e12 / (peak_gbs * 1e9)


def gemm_ai(m: int, k: int, n: int, bytes_per_elem: float = 2) -> float:
    """Ideal AI for C[m,n] = A[m,k] @ B[k,n]: each matrix touches DRAM once."""
    return (2.0 * m * k * n) / (bytes_per_elem * (m * k + k * n + m * n))


def measure_peak_tflops_fp16(n: int = 8192) -> float:
    torch = require_cuda()
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    t = cuda_event_timer(lambda: a @ b, warmup=3, runs=5)
    return tflops(2.0 * n**3, t.min_ms)


def run_roofline(peak_tflops: float | None = None, peak_gbs: float | None = None, size: int = 4096) -> tuple[list[KernelPoint], float, float, bool]:
    """Returns (points, peak_tflops, peak_gbs, measured_peaks)."""
    torch = require_cuda()
    measured = peak_tflops is None or peak_gbs is None
    if peak_gbs is None:
        from forge_bench.bandwidth import measure_peak_bandwidth_gbs

        peak_gbs = measure_peak_bandwidth_gbs()
    if peak_tflops is None:
        peak_tflops = measure_peak_tflops_fp16()

    pts: list[KernelPoint] = []
    # 1) vector add fp32: c = a + b  → 1 FLOP per 12 bytes
    n = 64 * 1024 * 1024
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c = torch.empty_like(a)
    t = cuda_event_timer(lambda: torch.add(a, b, out=c), runs=10)
    pts.append(KernelPoint("vector add (fp32)", n, 12.0 * n, t.min_ms, peak_tflops, peak_gbs))

    # 2) GEMV fp16 (decode at batch 1): y = W x  → ~1 FLOP/byte
    k = size * 2
    w = torch.randn(k, k, device="cuda", dtype=torch.float16)
    x = torch.randn(k, 1, device="cuda", dtype=torch.float16)
    t = cuda_event_timer(lambda: w @ x, runs=10)
    pts.append(KernelPoint("GEMV fp16 (decode, batch 1)", 2.0 * k * k, 2.0 * (k * k + 2 * k), t.min_ms, peak_tflops, peak_gbs))

    # 3) GEMM fp16 (prefill-like): C = A B  → AI = n/3
    a = torch.randn(size, size, device="cuda", dtype=torch.float16)
    b = torch.randn(size, size, device="cuda", dtype=torch.float16)
    t = cuda_event_timer(lambda: a @ b, runs=10)
    pts.append(KernelPoint(f"GEMM fp16 (prefill, n={size})", 2.0 * size**3, 2.0 * 3 * size * size, t.min_ms, peak_tflops, peak_gbs))
    return pts, peak_tflops, peak_gbs, measured


@dataclass
class SweepRow:
    m: int
    k: int
    n: int
    ai: float
    ms: float
    achieved_tflops: float
    achieved_gbs: float
    bound: str


def run_intensity_sweep(m_list: list[int], k: int = 4096, n: int = 4096, dtype: str = "fp16", peak_tflops: float | None = None, peak_gbs: float | None = None) -> tuple[list[SweepRow], float | None]:
    """GEMM with growing M (= tokens in flight). M=1 is decode at batch 1, large M is prefill."""
    from forge_bench.util import torch_dtype

    torch = require_cuda()
    dt = torch_dtype(torch, dtype)
    rdg = ridge(peak_tflops, peak_gbs) if (peak_tflops and peak_gbs) else None
    w = torch.randn(k, n, device="cuda", dtype=dt)
    bpe = w.element_size()  # works for every alias torch_dtype accepts ("float16", "bf16", ...)
    rows = []
    for m in m_list:
        a = torch.randn(m, k, device="cuda", dtype=dt)
        t = cuda_event_timer(lambda a=a: a @ w, runs=10, inner=5 if m < 64 else 1)
        flops = 2.0 * m * k * n
        nbytes = bpe * (m * k + k * n + m * n)
        ai = flops / nbytes
        bound = ("memory" if ai < rdg else "compute") if rdg else ("memory" if ai < 100 else "compute?")
        rows.append(SweepRow(m, k, n, ai, t.min_ms, tflops(flops, t.min_ms), nbytes / (t.min_ms / 1e3) / 1e9, bound))
    return rows, rdg


def ascii_roofline(points: list[KernelPoint], peak_tflops: float, peak_gbs: float, width: int = 64, height: int = 16) -> str:
    """Tiny log-log roofline for the terminal. Letters mark kernels."""
    xmin, xmax = -2, 4  # log10 FLOP/byte
    ymax = math.ceil(math.log10(peak_tflops * 2))
    ymin = ymax - 5
    grid = [[" "] * width for _ in range(height)]

    def col(ai):
        return int((math.log10(ai) - xmin) / (xmax - xmin) * (width - 1))

    def row(tf):
        return height - 1 - int((math.log10(max(tf, 10**ymin)) - ymin) / (ymax - ymin) * (height - 1))

    for cx in range(width):
        ai = 10 ** (xmin + cx / (width - 1) * (xmax - xmin))
        roof = min(peak_tflops, ai * peak_gbs / 1e3)
        r = row(roof)
        if 0 <= r < height:
            grid[r][cx] = "-" if roof >= peak_tflops else "/"
    legend = []
    for i, p in enumerate(points):
        ch = "ABCDEFGH"[i]
        r, cx = row(p.achieved_tflops), col(p.ai)
        if 0 <= r < height and 0 <= cx < width:
            grid[r][cx] = ch
        legend.append(f"  {ch} = {p.name}")
    lines = ["TFLOP/s (log)"] + ["|" + "".join(g) for g in grid] + ["+" + "-" * width + "> FLOP/byte (log, 0.01 .. 10000)"]
    return "\n".join(lines + legend)
