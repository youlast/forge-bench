"""CPU-only: KV-cache and VRAM math (Section 4)."""

import pytest

from forge_bench.llm_math import PRESETS, kv_cache, resolve_model, vram_estimate


def test_llama3_8b_kv_per_token_is_128_kib():
    r = kv_cache(PRESETS["llama-3-8b"], ctx=4096, batch=1, dtype="fp16")
    assert r.bytes_per_token == 2 * 32 * 8 * 128 * 2 == 128 * 1024
    assert r.total_gib == pytest.approx(0.5)


def test_gqa_vs_mha():
    mha = kv_cache(PRESETS["llama-2-7b"], ctx=1, dtype="fp16").bytes_per_token
    gqa = kv_cache(PRESETS["llama-3-8b"], ctx=1, dtype="fp16").bytes_per_token
    assert mha / gqa == 4  # 32 KV heads vs 8


def test_kv_scales_linearly():
    a = kv_cache(PRESETS["mistral-7b"], ctx=1000, batch=2).total_bytes
    b = kv_cache(PRESETS["mistral-7b"], ctx=2000, batch=4).total_bytes
    assert b == 4 * a


def test_custom_geometry():
    spec = resolve_model(None, layers=32, kv_heads=32, head_dim=128)
    assert kv_cache(spec, ctx=512).total_bytes == 268_435_456


def test_vram_estimate_llama3_8b():
    e = vram_estimate(PRESETS["llama-3-8b"], dtype="fp16", ctx=8192, batch=8)
    assert e.weights_gb == pytest.approx(16.06, abs=0.01)
    assert e.kv_gb == pytest.approx(8.59, abs=0.01)
    assert not e.fits(24)
    assert e.fits(48)


def test_int4_weights_are_a_quarter_of_fp16():
    a = vram_estimate(PRESETS["llama-3-70b"], dtype="fp16").weights_gb
    b = vram_estimate(PRESETS["llama-3-70b"], dtype="int4").weights_gb
    assert b == pytest.approx(a / 4)


def test_unknown_model():
    with pytest.raises(ValueError):
        resolve_model("gpt-17")
