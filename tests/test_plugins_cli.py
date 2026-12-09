"""CPU-only: plugin registry and CLI wiring (Section 10)."""

from typer.testing import CliRunner

from forge_bench.cli import app
from forge_bench.plugins import Plugin, coerce_args, discover

runner = CliRunner()


def test_softmax_plugin_is_discovered():
    assert "softmax" in discover()


def test_coerce_args_uses_default_types():
    def fn(n: int = 8, dtype: str = "fp16", scale: float = 1.0, fast: bool = False):
        return None

    p = Plugin("x", fn)
    assert coerce_args(p, ["--n", "4096", "--dtype", "bf16", "--scale=0.5", "--fast", "true"]) == {
        "n": 4096, "dtype": "bf16", "scale": 0.5, "fast": True,
    }


def test_version_and_list():
    assert runner.invoke(app, ["version"]).stdout.strip() == "0.2.0"
    res = runner.invoke(app, ["list"])
    assert res.exit_code == 0 and "softmax" in res.stdout


def test_kv_cache_cli():
    res = runner.invoke(app, ["kv-cache", "--model", "llama-3-8b", "--ctx", "4096"])
    assert res.exit_code == 0
    assert "128.0 KiB" in res.stdout


def test_unknown_plugin_is_a_clean_error():
    res = runner.invoke(app, ["run", "nope"])
    assert res.exit_code == 1
    assert "no plugin" in res.stdout


def test_planted_reveal_works_without_gpu():
    res = runner.invoke(app, ["profile-target", "--scenario", "planted-1", "--reveal"])
    assert res.exit_code == 0 and "pageable" in res.stdout
