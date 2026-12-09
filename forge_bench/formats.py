"""Section 7 — numeric formats: range vs precision, and accuracy vs an fp64 reference."""

from __future__ import annotations

from dataclasses import dataclass

from forge_bench.util import require_torch

# (name, sign, exponent bits, mantissa bits)
LAYOUTS = [
    ("fp32", 1, 8, 23),
    ("tf32", 1, 8, 10),
    ("bf16", 1, 8, 7),
    ("fp16", 1, 5, 10),
    ("fp8_e4m3", 1, 4, 3),
    ("fp8_e5m2", 1, 5, 2),
]


@dataclass
class FormatRow:
    name: str
    bits: int
    exponent_bits: int
    mantissa_bits: int
    max: float
    smallest_normal: float
    eps: float


def format_table() -> list[FormatRow]:
    torch = require_torch()
    tmap = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8_e4m3": getattr(torch, "float8_e4m3fn", None),
        "fp8_e5m2": getattr(torch, "float8_e5m2", None),
    }
    rows = []
    for name, s, e, m in LAYOUTS:
        if name == "tf32":  # not a storage type: fp32 range, 10-bit mantissa inside Tensor Cores
            f = torch.finfo(torch.float32)
            rows.append(FormatRow(name, 19, e, m, f.max, f.tiny, 2.0**-10))
            continue
        t = tmap[name]
        if t is None:
            continue
        f = torch.finfo(t)
        rows.append(FormatRow(name, s + e + m, e, m, float(f.max), float(f.tiny), float(f.eps)))
    return rows


@dataclass
class AccuracyRow:
    dtype: str
    mean_rel_err: float | None
    max_rel_err: float | None
    note: str = "ok"


def _quant_fp8(torch, x, kind: str = "e4m3"):
    """Per-tensor scaled FP8 quantization (the way FP8 inference recipes do it), back to fp32."""
    f8, fmax = (torch.float8_e4m3fn, 448.0) if kind == "e4m3" else (torch.float8_e5m2, 57344.0)
    scale = x.abs().max().clamp(min=1e-12) / fmax
    return (x / scale).to(f8).to(torch.float32) * scale


def run_accuracy(n: int = 1024, device: str = "cpu", seed: int = 0) -> tuple[list[AccuracyRow], list[tuple[str, str]]]:
    torch = require_torch()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; use --device cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    a64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    b64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    ref = a64 @ b64
    ref_abs = ref.abs()

    def err(c) -> tuple[float, float]:
        """mean|C - ref| / mean|ref|  and  max|C - ref| / max|ref|"""
        d = (c.double().cpu() - ref).abs()
        return float(d.mean() / ref_abs.mean()), float(d.max() / ref_abs.max())

    rows: list[AccuracyRow] = []
    dev = torch.device(device)
    for name, dt in (("fp32", torch.float32), ("tf32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        if name == "tf32" and device != "cuda":
            rows.append(AccuracyRow(name, None, None, "skipped (CUDA only)"))
            continue
        prev = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = name == "tf32"
            c = a64.to(dev, dt) @ b64.to(dev, dt)
            r, m = err(c)
            rows.append(AccuracyRow(name, r, m, "ok (TF32 off)" if (name == "fp32" and device == "cuda") else "ok"))
        except Exception as e:  # noqa: BLE001
            rows.append(AccuracyRow(name, None, None, f"not supported here: {str(e)[:60]}"))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
    for kind in ("e4m3", "e5m2"):
        if not hasattr(torch, f"float8_{kind}fn" if kind == "e4m3" else "float8_e5m2"):
            continue
        try:
            a8 = _quant_fp8(torch, a64.float(), kind)
            b8 = _quant_fp8(torch, b64.float(), kind)
            r, m = err(a8 @ b8)
            rows.append(AccuracyRow(f"fp8_{kind}", r, m, "emulated, scaled"))
        except Exception as e:  # noqa: BLE001
            rows.append(AccuracyRow(f"fp8_{kind}", None, None, str(e)[:60]))

    demos = []
    x = torch.tensor(300.0)
    demos.append(("300 * 300 in fp16", str((x.half() * x.half()).item())))
    demos.append(("300 * 300 in bf16", str((x.bfloat16() * x.bfloat16()).item())))
    demos.append(("1 + 0.001 in fp16", str((torch.tensor(1.0).half() + torch.tensor(0.001).half()).item())))
    demos.append(("1 + 0.001 in bf16", str((torch.tensor(1.0).bfloat16() + torch.tensor(0.001).bfloat16()).item())))
    return rows, demos
