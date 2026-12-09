"""GPU matrix multiply benchmark (PyTorch CUDA). Sections 1 and 7.

dtypes: fp32, tf32, fp16, bf16, fp8 (fp8 = E4M3 via torch._scaled_mm, needs sm_89+).
"""

from __future__ import annotations

from forge_bench.timing import TimingResult, benchmark
from forge_bench.util import require_cuda, torch_dtype


class UnsupportedDtype(RuntimeError):
    pass


def _fp8_matmul_fn(torch, n: int, gen):
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        raise UnsupportedDtype(f"fp8 not supported: needs sm_89+ (Ada/Hopper), this GPU is sm_{major}{minor}")
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        raise UnsupportedDtype("fp8 not supported: this PyTorch has no torch._scaled_mm (upgrade to 2.4+)")
    a = torch.randn(n, n, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    # _scaled_mm wants the second operand in column-major layout
    b = torch.randn(n, n, device="cuda", generator=gen).to(torch.float8_e4m3fn).t().contiguous().t()
    one = torch.tensor(1.0, device="cuda")

    def once() -> None:
        _ = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)

    try:
        once()
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        raise UnsupportedDtype(f"fp8 not supported on this torch/GPU combo: {str(e)[:80]}") from e
    return once


def run_gpu_matmul(
    n: int = 2048,
    *,
    dtype: str = "fp32",
    warmup: int = 3,
    runs: int = 5,
    seed: int = 0,
) -> TimingResult:
    torch = require_cuda()
    dt = dtype.lower()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = dt == "tf32"
    try:
        if dt == "fp8":
            once = _fp8_matmul_fn(torch, n, gen)
        else:
            t = torch_dtype(torch, dt)
            a = torch.randn(n, n, device="cuda", dtype=t, generator=gen)
            b = torch.randn(n, n, device="cuda", dtype=t, generator=gen)

            def once() -> None:
                _ = a @ b

        return benchmark(once, warmup=warmup, runs=runs, label=f"gpu-matmul n={n} dtype={dt}", sync_cuda=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
