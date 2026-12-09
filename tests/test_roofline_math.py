"""CPU-only: arithmetic intensity and roofline math (Section 5)."""

import pytest

from forge_bench.roofline import KernelPoint, gemm_ai, ridge


def test_ridge_h100_like():
    assert ridge(989, 3350) == pytest.approx(295, abs=1)


def test_square_gemm_ai_is_n_over_3():
    assert gemm_ai(4096, 4096, 4096, 2) == pytest.approx(4096 / 3)


def test_gemv_ai_is_about_one():
    assert gemm_ai(1, 8192, 8192, 2) == pytest.approx(1.0, rel=1e-3)


def test_kernel_point_bound_and_roof():
    p = KernelPoint("vadd", flops=1e6, bytes=12e6, ms=0.02, peak_tflops=100, peak_gbs=1000)
    assert p.ai == pytest.approx(1 / 12)
    assert p.bound == "memory"
    assert p.roof_tflops == pytest.approx(1 / 12 * 1000 / 1e3)
    big = KernelPoint("gemm", flops=1e12, bytes=1e8, ms=10, peak_tflops=100, peak_gbs=1000)
    assert big.bound == "compute"
    assert big.roof_tflops == 100
