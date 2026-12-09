"""forge-bench CLI — every lab of Course 1 is one command."""

from __future__ import annotations

import functools
import json
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forge_bench import __version__
from forge_bench.report import write_report

app = typer.Typer(
    name="forge-bench",
    help="ForgeLLM v0.2 — teaching-first GPU / CPU benchmarks.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
report_app = typer.Typer(help="Show or compare JSON reports.", no_args_is_help=True)
app.add_typer(report_app, name="report")
console = Console()

JsonOpt = typer.Option(None, "--json", help="Write a JSON report to this path")


def _banner() -> None:
    console.print(f"[bold]forge-bench[/bold] v{__version__}", highlight=False)


def _save(json_out: Optional[str], payload: dict) -> None:
    if json_out:
        path = write_report(json_out, payload)
        console.print(f"[dim]wrote {path}[/dim]")


def friendly(fn):
    """Turn RuntimeError/ValueError into a one-line message instead of a traceback."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (RuntimeError, ValueError) as e:
            console.print(f"[red]error:[/red] {e}")
            raise typer.Exit(code=1) from None

    return wrapper


def _ints(s: str) -> list[int]:
    from forge_bench.util import parse_int_list

    return parse_int_list(s)


# ───────────────────────── Section 1 ─────────────────────────
@app.command("version")
def version() -> None:
    """Print version."""
    console.print(__version__)


@app.command("cpu-matmul")
@friendly
def cpu_matmul(
    n: int = typer.Option(2048, "--n", help="Matrix size (n×n)"),
    runs: int = typer.Option(5, "--runs"),
    warmup: int = typer.Option(2, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Benchmark CPU (NumPy → BLAS) matrix multiply."""
    from forge_bench.cpu_matmul import matmul_flops, run_cpu_matmul

    _banner()
    r = run_cpu_matmul(n, warmup=warmup, runs=runs)
    gfl = matmul_flops(n) / (r.mean_ms / 1e3) / 1e9
    console.print(Panel.fit(
        f"[bold]CPU MatMul[/bold]  n={n}\n"
        f"mean [cyan]{r.mean_ms:.2f} ms[/cyan]  min {r.min_ms:.2f} ms  stdev {r.stdev_ms:.2f}\n"
        f"{gfl:.1f} GFLOP/s",
        title="cpu-matmul",
    ))
    _save(json_out, {"benchmark": "cpu-matmul", "n": n, "mean_ms": r.mean_ms, "min_ms": r.min_ms,
                     "stdev_ms": r.stdev_ms, "gflops": gfl, "times_ms": r.times_ms})


@app.command("gpu-matmul")
@friendly
def gpu_matmul(
    n: int = typer.Option(2048, "--n"),
    dtype: str = typer.Option("fp32", "--dtype", help="fp32 | tf32 | fp16 | bf16 | fp8"),
    runs: int = typer.Option(5, "--runs"),
    warmup: int = typer.Option(3, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Benchmark GPU (PyTorch CUDA) matrix multiply."""
    from forge_bench.cpu_matmul import matmul_flops
    from forge_bench.gpu_matmul import run_gpu_matmul

    _banner()
    r = run_gpu_matmul(n, dtype=dtype, warmup=warmup, runs=runs)
    tf = matmul_flops(n) / (r.mean_ms / 1e3) / 1e12
    console.print(Panel.fit(
        f"[bold]GPU MatMul[/bold]  n={n}  dtype={dtype}\n"
        f"mean [green]{r.mean_ms:.3f} ms[/green]  min {r.min_ms:.3f} ms  stdev {r.stdev_ms:.3f}\n"
        f"{tf:.1f} TFLOP/s",
        title="gpu-matmul",
    ))
    _save(json_out, {"benchmark": "gpu-matmul", "n": n, "dtype": dtype, "mean_ms": r.mean_ms,
                     "min_ms": r.min_ms, "tflops": tf, "times_ms": r.times_ms})


@app.command("compare")
@friendly
def compare(
    n: int = typer.Option(2048, "--n"),
    runs: int = typer.Option(5, "--runs"),
    warmup: int = typer.Option(3, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Side-by-side CPU vs GPU MatMul (fp32)."""
    from forge_bench.compare import run_compare

    _banner()
    r = run_compare(n, warmup=warmup, runs=runs)
    console.print(Panel.fit(
        f"CPU MatMul   [cyan]{r.cpu.mean_ms:9.2f} ms[/cyan]   (numpy float32)\n"
        f"GPU MatMul   [green]{r.gpu.mean_ms:9.2f} ms[/green]   (torch.cuda fp32)\n"
        f"Speedup      [bold]{r.speedup:9.2f}×[/bold]",
        title=f"forge-bench compare  n={n}  runs={runs}",
    ))
    _save(json_out, {"benchmark": "compare", "n": n, "cpu_mean_ms": r.cpu.mean_ms,
                     "gpu_mean_ms": r.gpu.mean_ms, "speedup": r.speedup})


@app.command("sync-demo")
@friendly
def sync_demo(n: int = typer.Option(4096, "--n"), json_out: Optional[str] = JsonOpt) -> None:
    """Show why GPU timing without torch.cuda.synchronize() lies."""
    from forge_bench.sync_demo import run_sync_demo

    _banner()
    r = run_sync_demo(n)
    console.print(Panel.fit(
        f"no sync    [red]{r.no_sync_ms:8.3f} ms[/red]   ← measured only the kernel *launch*\n"
        f"with sync  [green]{r.with_sync_ms:8.3f} ms[/green]   ← measured the actual work\n"
        f"the honest number is [bold]{r.ratio:.0f}×[/bold] larger",
        title=f"sync-demo  matmul n={n}",
    ))
    _save(json_out, {"benchmark": "sync-demo", "n": n, "no_sync_ms": r.no_sync_ms, "with_sync_ms": r.with_sync_ms})


@app.command("launch-overhead")
@friendly
def launch_overhead(
    size: int = typer.Option(1024, "--size", help="Elements per tiny kernel"),
    iters: int = typer.Option(1000, "--iters", help="Number of tiny kernels"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Cost of launching many tiny kernels vs one big op with the same math."""
    from forge_bench.sync_demo import run_launch_overhead

    _banner()
    r = run_launch_overhead(size, iters)
    tiny_ms = r.per_launch_us * iters / 1e3
    console.print(Panel.fit(
        f"{iters} tiny kernels ({size:,} elems each)   total {tiny_ms:.2f} ms   [yellow]{r.per_launch_us:.1f} us/launch[/yellow]\n"
        f"1 fused op ({size * iters:,} elems)        total {r.fused_us / 1e3:.3f} ms\n"
        f"same math, [bold]~{tiny_ms * 1e3 / max(r.fused_us, 1e-9):.0f}×[/bold] faster as one launch",
        title=f"launch-overhead  size={size} iters={iters}",
    ))
    _save(json_out, {"benchmark": "launch-overhead", **r.__dict__})


# ───────────────────────── Section 2 ─────────────────────────
@app.command("device-info")
@friendly
def device_info(json_out: Optional[str] = JsonOpt) -> None:
    """Print GPU / runtime properties (SMs, memory, caches, limits)."""
    from forge_bench.device import get_device_info

    _banner()
    info = get_device_info()
    table = Table(title="Device")
    table.add_column("Field")
    table.add_column("Value")
    for k, v in info.to_dict().items():
        if v is None or k in ("major", "minor", "multi_processor_count"):
            continue
        table.add_row(k, str(v))
    console.print(table)
    if info.available and info.theoretical_bandwidth_gbs is None:
        console.print("[dim]tip: pip install nvidia-ml-py to also see bus width, memory clock, theoretical bandwidth, PCIe link[/dim]")
    _save(json_out, {"benchmark": "device-info", "result": info.to_dict()})


# ───────────────────────── Section 3 (CuPy kernels) ─────────────────────────
@app.command("launch-config")
@friendly
def launch_config(
    n: int = typer.Option(1 << 24, "--n", help="Number of elements"),
    blocks: str = typer.Option("32,64,128,256,512,1024", "--blocks", help="Comma-separated threads per block"),
    grid_stride: bool = typer.Option(False, "--grid-stride", help="Use the grid-stride kernel (fixed grid)"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """saxpy kernel: how threads-per-block changes runtime."""
    from forge_bench.kernel_bench import run_launch_config

    _banner()
    rows = run_launch_config(n, _ints(blocks), grid_stride)
    t = Table(title=f"launch-config  saxpy{' (grid-stride)' if grid_stride else ''}  n={n:,}")
    for c in ("block", "grid", "warps/block", "ms", "GB/s", "waves"):
        t.add_column(c, justify="right")
    best = min(rows, key=lambda r: r.ms)
    for r in rows:
        style = "bold green" if r is best else None
        t.add_row(str(r.block), f"{r.grid:,}", str(max(1, r.block // 32)), f"{r.ms:.3f}", f"{r.gb_per_s:.0f}", f"{r.waves:.1f}", style=style)
    console.print(t)
    console.print(f"best: block {best.block} ({best.ms:.3f} ms). Kernel source: forge_bench/kernels/saxpy.cu")
    _save(json_out, {"benchmark": "launch-config", "n": n, "rows": [r.__dict__ for r in rows]})


@app.command("divergence")
@friendly
def divergence(
    n: int = typer.Option(1 << 24, "--n"),
    iters: int = typer.Option(256, "--iters", help="Math iterations per branch"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Uniform vs warp-aligned vs divergent branches."""
    from forge_bench.kernel_bench import run_divergence

    _banner()
    rows = run_divergence(n, iters)
    rules = {"uniform (no branch)": "all lanes -> A", "warp-aligned branch": "(tid / 32) % 2", "divergent (lane % 2)": "tid % 2"}
    t = Table(title=f"divergence  n={n:,}")
    for c in ("variant", "branch rule", "ms", "vs uniform"):
        t.add_column(c, justify="right" if c in ("ms", "vs uniform") else "left")
    for r in rows:
        t.add_row(r.variant, rules[r.variant], f"{r.ms:.3f}", f"{r.vs_uniform:.2f}×")
    console.print(t)
    console.print("Kernel source: forge_bench/kernels/divergence.cu")
    _save(json_out, {"benchmark": "divergence", "n": n, "rows": [r.__dict__ for r in rows]})


# ───────────────────────── Section 4 ─────────────────────────
@app.command("bandwidth")
@friendly
def bandwidth(
    mb: int = typer.Option(512, "--mb", help="Buffer size in MiB (two buffers are allocated)"),
    runs: int = typer.Option(10, "--runs"),
    warmup: int = typer.Option(3, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Device memory bandwidth (VRAM copy, read + write)."""
    from forge_bench.bandwidth import run_bandwidth

    _banner()
    r = run_bandwidth(mb, warmup=warmup, runs=runs)
    console.print(Panel.fit(
        f"{r.direction}\nbuffer {mb} MiB · best {r.min_ms:.3f} ms\n[bold]{r.gb_per_s:.1f} GB/s[/bold]",
        title="bandwidth",
    ))
    _save(json_out, {"benchmark": "bandwidth", "mb": mb, "gb_per_s": r.gb_per_s, "mean_ms": r.mean_ms, "min_ms": r.min_ms})


@app.command("memory-probe")
@friendly
def memory_probe(
    min_kb: int = typer.Option(64, "--min-kb"),
    max_mb: int = typer.Option(1024, "--max-mb"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Working-set sweep: find where L2 ends and VRAM begins."""
    from forge_bench.device import get_device_info
    from forge_bench.memory_probe import run_memory_probe
    from forge_bench.util import human_bytes

    _banner()
    rows = run_memory_probe(min_kb, max_mb)
    l2 = get_device_info().l2_cache_mb
    t = Table(title=f"memory-probe  (repeated reads, CuPy kernel){f'  L2 = {l2} MiB' if l2 else ''}")
    t.add_column("working set", justify="right")
    t.add_column("read GB/s", justify="right")
    t.add_column("")
    peak = max(r.gb_per_s for r in rows)
    for r in rows:
        where = ""
        if l2:
            where = "fits in L2" if r.size_bytes <= l2 * 1024 * 1024 * 0.75 else ("~L2 size" if r.size_bytes <= l2 * 1024 * 1024 * 1.5 else "VRAM")
        bar = "#" * int(30 * r.gb_per_s / peak)
        t.add_row(human_bytes(r.size_bytes), f"{r.gb_per_s:,.0f}", f"{bar} {where}")
    console.print(t)
    _save(json_out, {"benchmark": "memory-probe", "rows": [r.__dict__ for r in rows]})


@app.command("coalescing")
@friendly
def coalescing(
    mb: int = typer.Option(256, "--mb"),
    strides: str = typer.Option("1,2,4,8,16,32", "--strides"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Strided reads: why neighbouring threads should read neighbouring addresses."""
    from forge_bench.kernel_bench import run_coalescing

    _banner()
    rows = run_coalescing(mb, _ints(strides))
    t = Table(title=f"coalescing  ({mb} MiB, float32)")
    for c in ("stride", "ms", "useful GB/s", "efficiency"):
        t.add_column(c, justify="right")
    for r in rows:
        t.add_row(str(r.stride), f"{r.ms:.3f}", f"{r.useful_gb_per_s:,.0f}", f"{r.efficiency_pct:.0f}%")
    console.print(t)
    console.print("Kernel source: forge_bench/kernels/strided.cu")
    _save(json_out, {"benchmark": "coalescing", "mb": mb, "rows": [r.__dict__ for r in rows]})


@app.command("kv-cache")
@friendly
def kv_cache_cmd(
    model: Optional[str] = typer.Option(None, "--model", help="llama-3-8b | llama-3-70b | llama-2-7b | mistral-7b | qwen2.5-7b"),
    ctx: int = typer.Option(4096, "--ctx", help="Tokens per sequence"),
    batch: int = typer.Option(1, "--batch"),
    dtype: str = typer.Option("fp16", "--dtype", help="fp16 | bf16 | fp8 | fp32"),
    layers: Optional[int] = typer.Option(None, "--layers"),
    kv_heads: Optional[int] = typer.Option(None, "--kv-heads"),
    head_dim: Optional[int] = typer.Option(None, "--head-dim"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """KV-cache size: 2 × layers × kv_heads × head_dim × bytes × tokens × batch (CPU-only)."""
    from forge_bench.llm_math import kv_cache, resolve_model
    from forge_bench.util import DTYPE_BYTES

    spec = resolve_model(model, layers=layers, kv_heads=kv_heads, head_dim=head_dim)
    r = kv_cache(spec, ctx=ctx, batch=batch, dtype=dtype)
    b = DTYPE_BYTES[dtype]
    console.print(Panel.fit(
        f"layers {r.layers} | kv_heads {r.kv_heads} | head_dim {r.head_dim}\n"
        f"dtype {dtype} ({b:g} B) | ctx {ctx} | batch {batch}\n"
        f"formula    2 x {r.layers} x {r.kv_heads} x {r.head_dim} x {b:g} B\n"
        f"per token  {r.bytes_per_token:,.0f} B  ({r.bytes_per_token / 1024:.1f} KiB)\n"
        f"total      {r.total_bytes:,.0f} B  ([bold]{r.total_gib:.2f} GiB[/bold])",
        title=f"kv-cache: {spec.name}",
    ))
    _save(json_out, {"benchmark": "kv-cache", **r.to_dict()})


@app.command("vram-estimate")
@friendly
def vram_estimate_cmd(
    model: Optional[str] = typer.Option(None, "--model"),
    params: Optional[float] = typer.Option(None, "--params", help="Parameter count, e.g. 8e9"),
    dtype: str = typer.Option("fp16", "--dtype", help="Weights: fp32 | fp16 | bf16 | fp8 | int8 | int4"),
    kv_dtype: Optional[str] = typer.Option(None, "--kv-dtype"),
    ctx: int = typer.Option(4096, "--ctx"),
    batch: int = typer.Option(1, "--batch"),
    layers: Optional[int] = typer.Option(None, "--layers"),
    kv_heads: Optional[int] = typer.Option(None, "--kv-heads"),
    head_dim: Optional[int] = typer.Option(None, "--head-dim"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Will this model fit? weights + KV cache + overhead (CPU-only, heuristic)."""
    from forge_bench.llm_math import PRESETS, kv_cache, resolve_model, vram_estimate
    from forge_bench.util import DTYPE_BYTES

    if model is None and params is not None and not (layers and kv_heads and head_dim):
        raise ValueError("with --params also give --layers --kv-heads --head-dim (or use --model)")
    spec = resolve_model(model, params=params, layers=layers, kv_heads=kv_heads, head_dim=head_dim)
    e = vram_estimate(spec, dtype=dtype, ctx=ctx, batch=batch, kv_dtype=kv_dtype)
    per_tok = kv_cache(spec, ctx=1, dtype=e.kv_dtype).bytes_per_token
    fits = "   ".join(f"{cap} GB: {'yes' if e.fits(cap) else '[red]NO[/red]'}" for cap in (24, 48, 80))
    console.print(Panel.fit(
        f"weights   {spec.params / 1e9:.2f}B params x {DTYPE_BYTES[dtype]:g} B     {e.weights_gb:7.2f} GB\n"
        f"kv-cache  {per_tok / 1024:.0f} KiB x {ctx} ctx x {batch}       {e.kv_gb:7.2f} GB\n"
        f"overhead  context + activations (est.)  {e.overhead_gb:7.2f} GB\n"
        f"total                                   [bold]{e.total_gb:7.2f} GB[/bold]\n"
        f"fits on   {fits}   (keeping 10% headroom)",
        title=f"vram-estimate: {spec.name}",
    ))
    if model is None:
        console.print(f"[dim]presets: {', '.join(PRESETS)}[/dim]")
    _save(json_out, {"benchmark": "vram-estimate", **e.to_dict()})


# ───────────────────────── Section 5 ─────────────────────────
@app.command("roofline")
@friendly
def roofline(
    peak_tflops: Optional[float] = typer.Option(None, "--peak-tflops", help="Compute roof (else measured with fp16 GEMM)"),
    peak_gbs: Optional[float] = typer.Option(None, "--peak-gbs", help="Memory roof (else measured with a copy)"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Place vector add, GEMV (decode) and GEMM (prefill) on your GPU's roofline."""
    from forge_bench.roofline import ascii_roofline, ridge, run_roofline

    _banner()
    pts, pt, pg, measured = run_roofline(peak_tflops, peak_gbs)
    console.print(f"roofs{' (measured)' if measured else ''}: compute {pt:.1f} TFLOP/s | memory {pg:.0f} GB/s | ridge {ridge(pt, pg):.0f} FLOP/B")
    t = Table()
    for c in ("kernel", "GFLOP", "MB", "AI", "TFLOP/s", "% roof", "verdict"):
        t.add_column(c, justify="left" if c in ("kernel", "verdict") else "right")
    for p in pts:
        t.add_row(p.name, f"{p.flops / 1e9:.2f}", f"{p.bytes / 1e6:.1f}", f"{p.ai:.3g}", f"{p.achieved_tflops:.3g}", f"{p.pct_of_roof:.0f}%", p.bound)
    console.print(t)
    console.print(ascii_roofline(pts, pt, pg), highlight=False)
    _save(json_out, {"benchmark": "roofline", "peak_tflops": pt, "peak_gbs": pg, "measured_peaks": measured,
                     "points": [p.to_dict() for p in pts]})


@app.command("intensity-sweep")
@friendly
def intensity_sweep(
    m: str = typer.Option("1,4,16,64,256,1024,4096", "--m", help="Rows of A = tokens in flight"),
    k: int = typer.Option(4096, "--k"),
    n: int = typer.Option(4096, "--n"),
    dtype: str = typer.Option("fp16", "--dtype"),
    peak_tflops: Optional[float] = typer.Option(None, "--peak-tflops"),
    peak_gbs: Optional[float] = typer.Option(None, "--peak-gbs"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """GEMM with growing M: watch a decode-like kernel walk from memory roof to compute roof."""
    from forge_bench.roofline import measure_peak_tflops_fp16, run_intensity_sweep

    _banner()
    measured = peak_tflops is None or peak_gbs is None
    if peak_gbs is None:
        from forge_bench.bandwidth import measure_peak_bandwidth_gbs

        peak_gbs = measure_peak_bandwidth_gbs()
    if peak_tflops is None:
        peak_tflops = measure_peak_tflops_fp16()
    rows, rdg = run_intensity_sweep(_ints(m), k, n, dtype, peak_tflops, peak_gbs)
    console.print(f"roofs{' (measured)' if measured else ''}: {peak_tflops:.1f} TFLOP/s | {peak_gbs:.0f} GB/s | ridge {rdg:.0f} FLOP/B")
    t = Table(title=f"intensity-sweep  A[M,{k}] @ B[{k},{n}]  {dtype}")
    for c in ("M", "AI", "time", "TFLOP/s", "% roof", "us/token", "bound"):
        t.add_column(c, justify="right")
    for r in rows:
        roof = min(peak_tflops, r.ai * peak_gbs / 1e3)
        tm = f"{r.ms * 1e3:.1f} us" if r.ms < 1 else f"{r.ms:.2f} ms"
        t.add_row(str(r.m), f"{r.ai:.1f}", tm, f"{r.achieved_tflops:.2f}", f"{100 * r.achieved_tflops / roof:.0f}%", f"{r.ms * 1e3 / r.m:.2f}", r.bound)
    console.print(t)
    _save(json_out, {"benchmark": "intensity-sweep", "peak_tflops": peak_tflops, "peak_gbs": peak_gbs, "rows": [r.__dict__ for r in rows]})


# ───────────────────────── Section 6 ─────────────────────────
@app.command("pcie")
@friendly
def pcie(
    mb: int = typer.Option(512, "--mb"),
    pinned: bool = typer.Option(True, "--pinned/--pageable"),
    runs: int = typer.Option(5, "--runs"),
    warmup: int = typer.Option(3, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Host ↔ device transfer bandwidth (the PCIe path)."""
    from forge_bench.pcie import run_pcie

    _banner()
    r = run_pcie(mb, pinned=pinned, warmup=warmup, runs=runs)
    console.print(Panel.fit(
        f"pinned={r.pinned}  size={r.mb} MiB\n"
        f"H→D  [cyan]{r.h2d_gb_s:.1f} GB/s[/cyan]  ({r.h2d_ms:.2f} ms)\n"
        f"D→H  [cyan]{r.d2h_gb_s:.1f} GB/s[/cyan]  ({r.d2h_ms:.2f} ms)",
        title="pcie",
    ))
    _save(json_out, {"benchmark": "pcie", "mb": r.mb, "pinned": r.pinned, "h2d_gb_s": r.h2d_gb_s, "d2h_gb_s": r.d2h_gb_s, "gb_per_s": r.h2d_gb_s})


@app.command("pcie-sweep")
@friendly
def pcie_sweep(
    sizes_kb: str = typer.Option("4,64,1024,16384,262144", "--sizes-kb"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """H→D bandwidth vs transfer size, pinned vs pageable."""
    from forge_bench.pcie import run_pcie_sweep
    from forge_bench.util import human_bytes

    _banner()
    rows = run_pcie_sweep(_ints(sizes_kb))
    t = Table(title="pcie-sweep  (host -> device)")
    for c in ("size", "pinned GB/s", "pageable GB/s", "pinned us/copy"):
        t.add_column(c, justify="right")
    for r in rows:
        t.add_row(human_bytes(r.size_kb * 1024), f"{r.pinned_gbs:.2f}", f"{r.pageable_gbs:.2f}", f"{r.pinned_us:.1f}")
    console.print(t)
    _save(json_out, {"benchmark": "pcie-sweep", "rows": [r.__dict__ for r in rows]})


@app.command("overlap")
@friendly
def overlap(mb: int = typer.Option(256, "--mb"), json_out: Optional[str] = JsonOpt) -> None:
    """Copy-then-compute vs copies on a side stream overlapped with compute."""
    from forge_bench.pcie import run_overlap

    _banner()
    r = run_overlap(mb)
    console.print(Panel.fit(
        f"copy only                        {r.copy_only_ms:7.2f} ms\n"
        f"compute only                     {r.compute_only_ms:7.2f} ms\n"
        f"copy then compute (serial)       {r.serial_ms:7.2f} ms\n"
        f"copy on side stream (overlap)    [green]{r.overlapped_ms:7.2f} ms[/green]\n"
        f"speedup                          [bold]{r.speedup:7.2f}×[/bold]   (best case ≈ max(copy, compute))",
        title=f"overlap  {mb} MiB in {r.chunks} chunks",
    ))
    _save(json_out, {"benchmark": "overlap", **r.__dict__, "speedup": r.speedup})


@app.command("p2p")
@friendly
def p2p(mb: int = typer.Option(512, "--mb"), json_out: Optional[str] = JsonOpt) -> None:
    """GPU0 → GPU1 copy bandwidth and peer access (needs 2+ GPUs)."""
    from forge_bench.pcie import run_p2p

    _banner()
    r = run_p2p(mb)
    if r.gb_s is None:
        console.print(f"p2p: skipped ({r.note})")
    else:
        console.print(Panel.fit(
            f"GPUs visible      {r.gpus}\npeer access 0->1  {r.peer_access}\nGPU0 -> GPU1      [bold]{r.gb_s:.1f} GB/s[/bold]\n{r.note}",
            title="p2p",
        ))
    _save(json_out, {"benchmark": "p2p", **r.__dict__, "gb_per_s": r.gb_s})


# ───────────────────────── Section 7 ─────────────────────────
@app.command("formats")
def formats() -> None:
    """Range vs precision of fp32 / tf32 / bf16 / fp16 / fp8 (from torch.finfo)."""
    from forge_bench.formats import format_table

    t = Table(title="formats  (sign | exponent | mantissa)")
    for c in ("dtype", "bits", "exp", "mant", "max", "min normal", "eps"):
        t.add_column(c, justify="left" if c == "dtype" else "right")
    for r in format_table():
        t.add_row(r.name, str(r.bits), str(r.exponent_bits), str(r.mantissa_bits), f"{r.max:.3g}", f"{r.smallest_normal:.3g}", f"{r.eps:.3g}")
    console.print(t)
    console.print("[dim]tf32 is not a storage type: fp32 range with a 10-bit mantissa inside Tensor Cores[/dim]")


@app.command("dtype-sweep")
@friendly
def dtype_sweep(
    n: int = typer.Option(4096, "--n"),
    runs: int = typer.Option(5, "--runs"),
    warmup: int = typer.Option(3, "--warmup"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """MatMul across fp32 / tf32 / fp16 / bf16 / fp8."""
    from forge_bench.device import get_device_info
    from forge_bench.dtype_sweep import run_dtype_sweep

    _banner()
    d = get_device_info()
    rows = run_dtype_sweep(n, warmup=warmup, runs=runs)
    t = Table(title=f"dtype-sweep  n={n}  {d.name}  (sm_{(d.compute_capability or '').replace('.', '')})")
    for c in ("dtype", "min ms", "TFLOP/s", "vs fp32", "status"):
        t.add_column(c, justify="left" if c in ("dtype", "status") else "right")
    payload = []
    for r in rows:
        if r.result:
            t.add_row(r.dtype, f"{r.result.min_ms:.3f}", f"{r.tflops:.1f}", f"{r.speedup_vs_fp32 or 0:.1f}×", "ok (TF32 off)" if r.dtype == "fp32" else "ok")
            payload.append({"dtype": r.dtype, "min_ms": r.result.min_ms, "tflops": r.tflops, "speedup_vs_fp32": r.speedup_vs_fp32, "ok": True})
        else:
            t.add_row(r.dtype, "-", "-", "-", (r.error or "")[:48])
            payload.append({"dtype": r.dtype, "ok": False, "error": r.error})
    console.print(t)
    _save(json_out, {"benchmark": "dtype-sweep", "n": n, "results": payload})


@app.command("accuracy")
@friendly
def accuracy(
    n: int = typer.Option(1024, "--n"),
    device: str = typer.Option("cpu", "--device", help="cpu | cuda"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """MatMul error per dtype vs an fp64 reference (+ overflow demo). Works on CPU."""
    from forge_bench.formats import run_accuracy

    _banner()
    rows, demos = run_accuracy(n, device)
    t = Table(title=f"accuracy  n={n}  device={device}  (reference: fp64)")
    for c in ("dtype", "mean rel err", "max rel err", "notes"):
        t.add_column(c, justify="left" if c in ("dtype", "notes") else "right")
    for r in rows:
        def f(v):
            return (f"{v:.1e}" if v is not None else "-")
        t.add_row(r.dtype, f(r.mean_rel_err), f(r.max_rel_err), r.note)
    console.print(t)
    for label, val in demos:
        console.print(f"  {label:<20} = {val}")
    _save(json_out, {"benchmark": "accuracy", "n": n, "device": device, "rows": [r.__dict__ for r in rows], "demos": demos})


# ───────────────────────── Section 8 ─────────────────────────
@app.command("occupancy")
@friendly
def occupancy(
    smem_kb: str = typer.Option("0,8,16,32,48,64,96", "--smem-kb", help="Dynamic shared memory per block (KB)"),
    threads: int = typer.Option(256, "--threads"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Limit blocks/SM with shared memory; see theoretical occupancy vs achieved bandwidth."""
    from forge_bench.kernel_bench import run_occupancy

    _banner()
    rows, info = run_occupancy(_ints(smem_kb), threads)
    console.print(f"sm_{info['compute_capability'].replace('.', '')} · {info['sm_count']} SMs · max {info['max_warps_per_sm']} warps/SM · "
                  f"{info['regs_per_thread']} regs/thread · block = {threads} threads")
    t = Table(title="occupancy  (memory-bound read kernel)")
    for c in ("smem KB", "blocks/SM", "warps/SM", "theor. occ.", "limited by", "GB/s"):
        t.add_column(c, justify="left" if c == "limited by" else "right")
    for r in rows:
        t.add_row(str(r.smem_kb), str(r.blocks_per_sm), str(r.warps_per_sm), f"{r.occupancy_pct:.0f} %", r.limiter, f"{r.gb_per_s:,.0f}")
    console.print(t)
    console.print("Kernel source: forge_bench/kernels/occupancy.cu · ~1 KB/block of shared memory is reserved by CUDA (sm_80+)")
    _save(json_out, {"benchmark": "occupancy", "info": info, "rows": [r.__dict__ for r in rows]})


@app.command("util-trap")
@friendly
def util_trap(seconds: float = typer.Option(5.0, "--seconds"), json_out: Optional[str] = JsonOpt) -> None:
    """Why 100% GPU-Util does not mean the GPU is doing useful work."""
    from forge_bench.util_trap import run_util_trap

    _banner()
    rows = run_util_trap(seconds)
    t = Table(title=f"util-trap  ({seconds:g} s per workload)")
    for c in ("workload", "GPU-Util", "achieved TFLOP/s"):
        t.add_column(c, justify="left" if c == "workload" else "right")
    for r in rows:
        t.add_row(r.workload, f"{r.util_pct:.0f} %" if r.util_pct is not None else "n/a", f"{r.achieved_tflops:.4g}")
    console.print(t)
    console.print(f"[dim]util source: {rows[0].util_source} — percent of time at least one kernel was running[/dim]")
    _save(json_out, {"benchmark": "util-trap", "rows": [r.__dict__ for r in rows]})


# ───────────────────────── Section 9 ─────────────────────────
@app.command("profile-target")
@friendly
def profile_target(
    scenario: str = typer.Option("matmul", "--scenario", help="matmul | decode | planted-1 | planted-2 | planted-3"),
    steps: int = typer.Option(50, "--steps"),
    reveal: bool = typer.Option(False, "--reveal", help="Print what the planted scenario hides (spoiler!)"),
) -> None:
    """NVTX-annotated workload to run under nsys / ncu."""
    from forge_bench.profile_target import REVEAL, SCENARIOS, run_profile_target

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
    if reveal:
        if scenario not in REVEAL:
            console.print(f"{scenario}: nothing hidden here — it is a reference workload.")
            return
        what, look, fix = REVEAL[scenario]
        console.print(f"[bold]{scenario}[/bold]: {what}\n  look for : {look}\n  fix      : {fix}")
        return
    r = run_profile_target(scenario, steps)
    console.print(Panel.fit(
        f"steps        {r.steps}   (NVTX range per step: \"step N\")\n"
        f"step time    mean {r.mean_ms:.2f} ms   stdev {r.stdev_ms:.2f} ms\n"
        f"total        {sum(r.step_ms):.0f} ms",
        title=f"profile-target  scenario={scenario}",
    ))


# ───────────────────────── Section 10 ─────────────────────────
@app.command("suite")
@friendly
def suite(
    quick: bool = typer.Option(False, "--quick", help="Smaller sizes, ~1 minute"),
    json_out: Optional[str] = typer.Option(None, "--json"),
    md_out: Optional[str] = typer.Option(None, "--md", help="Also write a Markdown report"),
) -> None:
    """Run every benchmark this machine supports; write JSON + Markdown."""
    from pathlib import Path

    from forge_bench.device import get_device_info
    from forge_bench.report import build_report
    from forge_bench.suite import run_suite, to_markdown

    _banner()
    color = {"ok": "green", "skipped": "yellow", "error": "red"}
    entries = run_suite(quick, on_step=lambda e: console.print(f"  [{color[e.status]}]{e.status:<8}[/{color[e.status]}] {e.name:<18} {e.headline}"))
    t = Table(title=f"forge-bench suite{' --quick' if quick else ''}")
    for c in ("benchmark", "status", "headline"):
        t.add_column(c)
    for e in entries:
        t.add_row(e.name, f"[{color[e.status]}]{e.status}[/{color[e.status]}]", e.headline)
    console.print(t)
    rep = build_report({"benchmark": "suite", "quick": quick, "results": [e.to_dict() for e in entries]})
    if json_out:
        Path(json_out).write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
        console.print(f"[dim]wrote {json_out}[/dim]")
    if md_out:
        Path(md_out).write_text(to_markdown(entries, get_device_info().to_dict(), __version__, rep["timestamp"]), encoding="utf-8")
        console.print(f"[dim]wrote {md_out}[/dim]")


@report_app.command("show")
@friendly
def report_show(path: str) -> None:
    """Pretty-print a JSON report."""
    from forge_bench.report import flatten, load_report

    rep = load_report(path)
    t = Table(title=f"{path}  ({rep.get('benchmark', '?')})")
    t.add_column("key")
    t.add_column("value")
    for k, v in flatten(rep).items():
        if k.startswith("device.") and v is None:
            continue
        t.add_row(k, f"{v:.4g}" if isinstance(v, float) else str(v))
    console.print(t)


@report_app.command("diff")
@friendly
def report_diff(base: str, new: str) -> None:
    """Compare headline metrics of two reports (e.g. two suite runs)."""
    from forge_bench.report import diff_reports, load_report

    rows = diff_reports(load_report(base), load_report(new))
    if not rows:
        console.print("no comparable metrics found (are both files suite reports or the same benchmark?)")
        return
    t = Table(title=f"report diff  {base} -> {new}")
    for c in ("benchmark", "metric", "base", "new", "delta"):
        t.add_column(c, justify="left" if c in ("benchmark", "metric") else "right")
    for name, metric, a, b, pct in rows:
        better = -pct if metric in ("ms", "us") else pct  # for times, lower is better
        col = "green" if better > 2 else "red" if better < -2 else "white"
        t.add_row(name, metric, f"{a:.4g}", f"{b:.4g}", f"[{col}]{pct:+.1f}%[/{col}]")
    console.print(t)
    console.print("[dim]|delta| < ~2-3% is usually run-to-run noise — run twice to learn your noise floor[/dim]")


@app.command("list")
def list_plugins() -> None:
    """List benchmark plugins (forge_bench/plugins/*.py)."""
    from forge_bench.plugins import discover

    t = Table(title="plugins")
    t.add_column("Name")
    t.add_column("Help")
    t.add_column("Options")
    for name, p in sorted(discover().items()):
        t.add_row(name, p.help, " ".join(f"--{k} {v}" for k, v in p.params.items()))
    console.print(t)


@app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
@friendly
def run_plugin(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Plugin name (see `forge-bench list`)"),
    json_out: Optional[str] = JsonOpt,
) -> None:
    """Run a plugin: forge-bench run softmax --n 4096 --dtype bf16"""
    from forge_bench.plugins import coerce_args, discover

    plugins = discover()
    if name not in plugins:
        raise ValueError(f"no plugin {name!r}. Available: {', '.join(sorted(plugins)) or 'none'}")
    p = plugins[name]
    kwargs = coerce_args(p, list(ctx.args))
    _banner()
    r = p.fn(**kwargs)
    params = " ".join(f"{k}={v}" for k, v in {**p.params, **kwargs}.items() if k != "runs")
    metrics = "\n".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.metrics.items())
    console.print(Panel.fit(
        f"mean {r.timing.mean_ms:.3f} ms   min {r.timing.min_ms:.3f} ms   stdev {r.timing.stdev_ms:.3f}\n{metrics}",
        title=f"run {name}  {params}",
    ))
    _save(json_out, {"benchmark": f"plugin:{name}", **r.to_dict()})


if __name__ == "__main__":
    app()
