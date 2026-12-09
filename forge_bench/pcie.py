"""Section 6 — host ↔ device transfers (PCIe), overlap with streams, multi-GPU P2P.

Pinned (page-locked) host memory lets the GPU DMA engine copy directly.
Pageable memory is first staged through a pinned buffer by the driver → slower.
"""

from __future__ import annotations

from dataclasses import dataclass

from forge_bench.timing import benchmark
from forge_bench.util import gbps, require_cuda


@dataclass
class PcieResult:
    mb: int
    h2d_gb_s: float
    d2h_gb_s: float
    h2d_ms: float
    d2h_ms: float
    pinned: bool


def run_pcie(mb: int = 512, *, pinned: bool = True, warmup: int = 3, runs: int = 5) -> PcieResult:
    torch = require_cuda()
    nbytes = mb * 1024 * 1024
    n = nbytes // 4
    host = torch.empty(n, dtype=torch.float32, pin_memory=pinned)
    host.fill_(1.0)
    dev = torch.empty(n, device="cuda", dtype=torch.float32)

    h2d_t = benchmark(lambda: dev.copy_(host), warmup=warmup, runs=runs, label="h2d", sync_cuda=True)
    d2h_t = benchmark(lambda: host.copy_(dev), warmup=warmup, runs=runs, label="d2h", sync_cuda=True)
    return PcieResult(
        mb=mb,
        h2d_gb_s=gbps(nbytes, h2d_t.min_ms),
        d2h_gb_s=gbps(nbytes, d2h_t.min_ms),
        h2d_ms=h2d_t.min_ms,
        d2h_ms=d2h_t.min_ms,
        pinned=pinned,
    )


@dataclass
class SweepPoint:
    size_kb: int
    pinned_gbs: float
    pageable_gbs: float
    pinned_us: float


def run_pcie_sweep(sizes_kb: list[int]) -> list[SweepPoint]:
    """Small copies are latency-bound (~µs each), large copies approach link bandwidth."""
    torch = require_cuda()
    out = []
    for kb in sizes_kb:
        nbytes = kb * 1024
        n = max(1, nbytes // 4)
        dev = torch.empty(n, device="cuda")
        res = {}
        for pinned in (True, False):
            host = torch.ones(n, pin_memory=pinned)
            inner = max(1, min(200, (64 * 1024 * 1024) // max(nbytes, 1)))

            def many(h=host, k=inner) -> None:
                for _ in range(k):
                    dev.copy_(h)

            t = benchmark(many, warmup=2, runs=5, sync_cuda=True)
            res[pinned] = t.min_ms / inner
        out.append(SweepPoint(kb, gbps(n * 4, res[True]), gbps(n * 4, res[False]), res[True] * 1e3))
    return out


@dataclass
class OverlapResult:
    mb: int
    chunks: int
    serial_ms: float
    overlapped_ms: float
    copy_only_ms: float
    compute_only_ms: float

    @property
    def speedup(self) -> float:
        return self.serial_ms / self.overlapped_ms


def run_overlap(mb: int = 256, chunks: int = 8, compute_iters: int = 4) -> OverlapResult:
    """Copy chunk i+1 on a side stream while computing on chunk i on the default stream."""
    torch = require_cuda()
    n = mb * 1024 * 1024 // 4 // chunks
    side = int(n**0.5)
    n = side * side
    host = [torch.randn(n).pin_memory() for _ in range(chunks)]
    dev = [torch.empty(n, device="cuda") for _ in range(chunks)]
    w = torch.randn(side, side, device="cuda")

    def compute(i: int) -> None:
        x = dev[i].view(side, side)
        for _ in range(compute_iters):
            x = x @ w
        return x

    def copy_only() -> None:
        for i in range(chunks):
            dev[i].copy_(host[i], non_blocking=True)

    def compute_only() -> None:
        for i in range(chunks):
            compute(i)

    def serial() -> None:
        for i in range(chunks):
            dev[i].copy_(host[i], non_blocking=True)
            compute(i)

    copy_stream = torch.cuda.Stream()

    def overlapped() -> None:
        ready = [torch.cuda.Event() for _ in range(chunks)]
        # dev[i] may still be read by earlier work on the default stream: the side stream
        # must not overwrite it before that work is done (write-after-read hazard).
        copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            for i in range(chunks):
                dev[i].copy_(host[i], non_blocking=True)
                ready[i].record(copy_stream)
        for i in range(chunks):
            torch.cuda.current_stream().wait_event(ready[i])
            compute(i)

    times = {}
    for name, fn in (("copy", copy_only), ("compute", compute_only), ("serial", serial), ("overlap", overlapped)):
        times[name] = benchmark(fn, warmup=2, runs=5, sync_cuda=True).min_ms
    return OverlapResult(mb, chunks, times["serial"], times["overlap"], times["copy"], times["compute"])


@dataclass
class P2PResult:
    gpus: int
    peer_access: bool
    gb_s: float | None
    note: str


def run_p2p(mb: int = 512) -> P2PResult:
    torch = require_cuda()
    g = torch.cuda.device_count()
    if g < 2:
        return P2PResult(g, False, None, "only one GPU visible — P2P needs 2+ (try a multi-GPU cloud node)")
    peer = torch.cuda.can_device_access_peer(0, 1)
    n = mb * 1024 * 1024 // 4
    a = torch.ones(n, device="cuda:0")
    b = torch.empty(n, device="cuda:1")

    def once() -> None:
        b.copy_(a)

    def sync() -> None:
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    for _ in range(3):
        once()
    sync()
    import time

    best = float("inf")
    for _ in range(5):
        sync()
        t0 = time.perf_counter()
        once()
        sync()
        best = min(best, time.perf_counter() - t0)
    note = "direct peer access (NVLink or PCIe P2P)" if peer else "no peer access: copy is staged through host memory"
    return P2PResult(g, peer, n * 4 / best / 1e9, note)
