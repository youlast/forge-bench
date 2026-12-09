"""Run every benchmark this machine can run; skip the rest with a reason (Section 10, lab 10.3)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from forge_bench.cpu_matmul import matmul_flops


@dataclass
class SuiteEntry:
    name: str
    status: str            # ok | skipped | error
    headline: str
    metric: str | None = None
    value: float | None = None
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _steps(quick: bool) -> list[tuple[str, Callable[[], tuple[str, str | None, float | None, dict]]]]:
    n = 2048 if quick else 4096
    mb = 256 if quick else 1024

    def device():
        from forge_bench.device import get_device_info

        d = get_device_info()
        if not d.available:
            raise RuntimeError("SKIP: no CUDA device")
        return f"{d.name}, {d.sm_count} SMs, {d.total_memory_gb} GB", None, None, d.to_dict()

    def cpu():
        from forge_bench.cpu_matmul import run_cpu_matmul

        r = run_cpu_matmul(1024 if quick else 2048, runs=3)
        g = matmul_flops(1024 if quick else 2048) / (r.min_ms / 1e3) / 1e9
        return f"{g:.1f} GFLOP/s", "GFLOP/s", g, {"min_ms": r.min_ms}

    def gpu(dtype):
        def f():
            from forge_bench.gpu_matmul import run_gpu_matmul

            r = run_gpu_matmul(n, dtype=dtype, runs=5)
            t = matmul_flops(n) / (r.min_ms / 1e3) / 1e12
            return f"{dtype} {t:.1f} TFLOP/s (n={n})", "TFLOP/s", t, {"min_ms": r.min_ms, "n": n}
        return f

    def bw():
        from forge_bench.bandwidth import run_bandwidth

        r = run_bandwidth(mb)
        return f"{r.gb_per_s:.1f} GB/s", "GB/s", r.gb_per_s, {"mb": mb}

    def pcie():
        from forge_bench.pcie import run_pcie

        r = run_pcie(mb, pinned=True)
        return f"H->D {r.h2d_gb_s:.1f} GB/s pinned", "GB/s", r.h2d_gb_s, r.__dict__

    def launch():
        from forge_bench.sync_demo import run_launch_overhead

        r = run_launch_overhead()
        return f"{r.per_launch_us:.1f} us per tiny launch", "us", r.per_launch_us, r.__dict__

    def roof():
        from forge_bench.roofline import run_roofline

        pts, pt, pg, _ = run_roofline()
        g = next(p for p in pts if p.name.startswith("GEMV"))
        return f"ridge {pt * 1e3 / pg:.0f} FLOP/B; GEMV {g.pct_of_roof:.0f}% of roof", "ridge FLOP/B", pt * 1e3 / pg, {"points": [p.to_dict() for p in pts]}

    def p2p():
        from forge_bench.pcie import run_p2p

        r = run_p2p()
        if r.gb_s is None:
            raise RuntimeError("SKIP: needs 2 GPUs")
        return f"GPU0->GPU1 {r.gb_s:.1f} GB/s", "GB/s", r.gb_s, r.__dict__

    def plugins():
        from forge_bench.plugins import discover

        res = {}
        for name, p in discover().items():
            try:
                res[name] = p.fn().to_dict()
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": str(e)[:120]}
        bad = sum(1 for v in res.values() if "error" in v)
        if res and bad == len(res):
            raise RuntimeError("SKIP: plugins need CUDA" if all("CUDA" in v["error"] for v in res.values()) else "all plugins failed")
        return f"{len(res)} plugin(s){f', {bad} failed' if bad else ''}", None, None, res

    steps = [("device-info", device), ("cpu-matmul", cpu), ("gpu-matmul fp32", gpu("fp32")),
             ("gpu-matmul fp16", gpu("fp16")), ("bandwidth", bw), ("pcie", pcie),
             ("launch-overhead", launch), ("roofline", roof), ("p2p", p2p), ("plugins", plugins)]
    if not quick:
        steps.insert(4, ("gpu-matmul bf16", gpu("bf16")))
    return steps


def run_suite(quick: bool = True, on_step: Callable[[SuiteEntry], None] | None = None) -> list[SuiteEntry]:
    out: list[SuiteEntry] = []
    for name, fn in _steps(quick):
        t0 = time.perf_counter()
        try:
            headline, metric, value, details = fn()
            e = SuiteEntry(name, "ok", headline, metric, value, details=details)
        except Exception as ex:  # noqa: BLE001
            msg = str(ex)
            if msg.startswith("SKIP:") or "CUDA is not available" in msg or "PyTorch is required" in msg:
                e = SuiteEntry(name, "skipped", msg.replace("SKIP: ", "").split(".")[0])
            else:
                e = SuiteEntry(name, "error", msg[:100])
        e.seconds = time.perf_counter() - t0
        out.append(e)
        if on_step:
            on_step(e)
    return out


def to_markdown(entries: list[SuiteEntry], device: dict[str, Any], version: str, timestamp: str) -> str:
    lines = [
        "# forge-bench report",
        "",
        f"- **Device:** {device.get('name')} (cc {device.get('compute_capability')}, {device.get('sm_count')} SMs, {device.get('total_memory_gb')} GB)",
        f"- **forge-bench:** {version} · torch {device.get('torch_version')} · CUDA {device.get('cuda_version')}",
        f"- **Time (UTC):** {timestamp}",
        "",
        "| Benchmark | Status | Result |",
        "|---|---|---|",
    ]
    for e in entries:
        lines.append(f"| {e.name} | {e.status} | {e.headline} |")
    lines += ["", "_Numbers are from one machine at one moment. Compare runs with `forge-bench report diff`._", ""]
    return "\n".join(lines)
