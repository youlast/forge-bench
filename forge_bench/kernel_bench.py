"""Kernel-level labs (CuPy + CUDA C): launch config (3.6), divergence (3.5/3.6),
coalescing (4.6), occupancy (8.5), util trap (8.3/8.6)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forge_bench.kernels import get_kernel, require_cupy, time_kernel


def _sm_count(cp) -> int:
    return cp.cuda.Device().attributes["MultiProcessorCount"]


# ───────────────────────── 3.6 launch config ─────────────────────────
@dataclass
class LaunchRow:
    block: int
    grid: int
    ms: float
    gb_per_s: float
    waves: float


def run_launch_config(n: int = 1 << 24, blocks: list[int] | None = None, grid_stride: bool = False) -> list[LaunchRow]:
    cp = require_cupy()
    blocks = blocks or [32, 64, 128, 256, 512, 1024]
    x = cp.ones(n, dtype=cp.float32)
    y = cp.ones(n, dtype=cp.float32)
    a = np.float32(2.0)
    nn = np.int64(n)
    k = get_kernel("saxpy", "saxpy_grid_stride" if grid_stride else "saxpy")
    from forge_bench.device import MAX_BLOCKS_PER_SM

    dev = cp.cuda.Device()
    attrs = dev.attributes
    ccs = str(dev.compute_capability)
    max_blocks = MAX_BLOCKS_PER_SM.get((int(ccs[:-1]), int(ccs[-1])), 16)
    sms = attrs["MultiProcessorCount"]
    max_threads_sm = attrs["MaxThreadsPerMultiProcessor"]
    rows = []
    for b in blocks:
        g = sms * 4 if grid_stride else (n + b - 1) // b
        t = time_kernel(lambda g=g, b=b: k((g,), (b,), (a, x, y, nn)))
        ms = min(t)
        resident = max(1, min(max_threads_sm // b, max_blocks)) * sms  # rough: blocks that fit at once
        rows.append(LaunchRow(b, g, ms, 12 * n / (ms / 1e3) / 1e9, g / resident))
    return rows


# ───────────────────────── 3.5 divergence ─────────────────────────
@dataclass
class DivRow:
    variant: str
    ms: float
    vs_uniform: float


def run_divergence(n: int = 1 << 24, iters: int = 256, block: int = 256) -> list[DivRow]:
    cp = require_cupy()
    out = cp.empty(n, dtype=cp.float32)
    g = (n + block - 1) // block
    rows = []
    base = None
    for name, label in (("branch_uniform", "uniform (no branch)"),
                        ("branch_warp_aligned", "warp-aligned branch"),
                        ("branch_divergent", "divergent (lane % 2)")):
        k = get_kernel("divergence", name)
        ms = min(time_kernel(lambda k=k: k((g,), (block,), (out, np.int64(n), np.int32(iters)))))
        base = base or ms
        rows.append(DivRow(label, ms, ms / base))
    return rows


# ───────────────────────── 4.6 coalescing ─────────────────────────
@dataclass
class StrideRow:
    stride: int
    ms: float
    useful_gb_per_s: float
    efficiency_pct: float


def run_coalescing(mb: int = 256, strides: list[int] | None = None) -> list[StrideRow]:
    cp = require_cupy()
    strides = strides or [1, 2, 4, 8, 16, 32]
    n_in = mb * 1024 * 1024 // 4
    src = cp.ones(n_in, dtype=cp.float32)
    k = get_kernel("strided", "strided_read")
    rows = []
    base = None
    for s in strides:
        n_out = n_in // s
        dst = cp.empty(n_out, dtype=cp.float32)
        g = (n_out + 255) // 256
        ms = min(time_kernel(lambda d=dst, g=g, s=s, no=n_out: k((g,), (256,), (src, d, np.int64(no), np.int32(s)))))
        useful = 8 * n_out / (ms / 1e3) / 1e9  # 4 B read + 4 B written per output element
        base = base or useful
        rows.append(StrideRow(s, ms, useful, 100 * useful / base))
    return rows


# ───────────────────────── 8.5 occupancy ─────────────────────────
@dataclass
class OccRow:
    smem_kb: int
    blocks_per_sm: int
    warps_per_sm: int
    occupancy_pct: float
    limiter: str
    ms: float
    gb_per_s: float


def theoretical_blocks_per_sm(threads: int, regs_per_thread: int, smem_bytes: int, attrs: dict, max_blocks: int, reserved_smem: int = 1024) -> tuple[int, str]:
    warps = math.ceil(threads / 32)
    lim = {}
    lim["threads"] = attrs["MaxThreadsPerMultiProcessor"] // (warps * 32)
    lim["blocks"] = max_blocks
    regs_per_warp = math.ceil(regs_per_thread * 32 / 256) * 256 if regs_per_thread else 0
    regs_sm = attrs.get("MaxRegistersPerMultiprocessor", 65536)
    lim["registers"] = regs_sm // (regs_per_warp * warps) if regs_per_warp else 10**9
    smem_sm = attrs.get("MaxSharedMemoryPerMultiprocessor", 0)
    per_block = smem_bytes + reserved_smem
    lim["shared memory"] = smem_sm // per_block if per_block else 10**9
    limiter = min(lim, key=lim.get)
    return max(0, lim[limiter]), limiter


def run_occupancy(smem_kb_list: list[int] | None = None, threads: int = 256, mb: int = 256) -> tuple[list[OccRow], dict]:
    cp = require_cupy()
    from forge_bench.device import MAX_BLOCKS_PER_SM

    smem_kb_list = smem_kb_list or [0, 8, 16, 32, 48, 64, 96]
    dev = cp.cuda.Device()
    attrs = dev.attributes
    ccs = str(dev.compute_capability)  # e.g. "89", "90", "100"
    cc = (int(ccs[:-1]), int(ccs[-1]))
    max_blocks = MAX_BLOCKS_PER_SM.get(cc, 16)
    sms = attrs["MultiProcessorCount"]
    max_warps = attrs["MaxThreadsPerMultiProcessor"] // 32
    n = mb * 1024 * 1024 // 4
    x = cp.ones(n, dtype=cp.float32)
    out = cp.zeros(1, dtype=cp.float32)
    k = get_kernel("occupancy", "read_sum")
    regs = int(k.num_regs)
    smem_optin = attrs.get("MaxSharedMemoryPerBlockOptin", 48 * 1024)
    # CUDA reserves 1 KB of shared memory per block on sm_80 and newer (0 on Volta/Turing)
    reserved = 1024 if cc[0] >= 8 else 0
    # Ask for the largest shared-memory carveout so the SM really has
    # MaxSharedMemoryPerMultiprocessor bytes, as the theoretical calculation assumes.
    k.preferred_shared_memory_carveout = 100
    rows = []
    for kb in smem_kb_list:
        smem = max(128, kb * 1024)
        if smem > smem_optin:
            continue
        if smem > 48 * 1024:
            k.max_dynamic_shared_size_bytes = smem
        bps, limiter = theoretical_blocks_per_sm(threads, regs, smem, attrs, max_blocks, reserved_smem=reserved)
        grid = max(1, bps) * sms * 4
        ms = min(time_kernel(lambda s=smem, g=grid: k((g,), (threads,), (x, out, np.int64(n)), shared_mem=s)))
        warps = bps * math.ceil(threads / 32)  # a partial warp still occupies a whole warp slot
        rows.append(OccRow(kb, bps, warps, 100 * warps / max_warps, limiter, ms, 4 * n / (ms / 1e3) / 1e9))
    info = {"regs_per_thread": regs, "threads_per_block": threads, "max_warps_per_sm": max_warps,
            "max_blocks_per_sm": max_blocks, "sm_count": sms, "compute_capability": f"{cc[0]}.{cc[1]}"}
    return rows, info


# ───────────────────────── 8.3 / 8.6 util trap ─────────────────────────
def spin_once(iters: int):
    cp = require_cupy()
    out = cp.empty(32, dtype=cp.float32)
    k = get_kernel("spin", "spin")
    return lambda: k((1,), (32,), (out, np.int32(iters)))
