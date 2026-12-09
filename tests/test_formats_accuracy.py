"""CPU-only: numeric formats (Section 7). Skipped when torch is not installed."""

import pytest

torch = pytest.importorskip("torch")

from forge_bench.formats import format_table, run_accuracy  # noqa: E402


def test_fp16_max_and_bf16_range():
    rows = {r.name: r for r in format_table()}
    assert rows["fp16"].max == 65504
    assert rows["bf16"].max > 3e38
    assert rows["bf16"].eps > rows["fp16"].eps  # bf16: more range, less precision


def test_accuracy_ordering_on_cpu():
    rows, demos = run_accuracy(n=128, device="cpu")
    err = {r.dtype: r.mean_rel_err for r in rows if r.mean_rel_err is not None}
    assert err["fp32"] < err["fp16"] < err["bf16"]
    assert dict(demos)["300 * 300 in fp16"] == "inf"
