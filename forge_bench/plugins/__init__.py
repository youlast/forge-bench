"""Plugin registry (Section 10, lab 10.2).

A plugin is any module in this package (or registered via the `forge_bench.plugins`
entry-point group) that decorates a function with @register:

    from forge_bench.plugins import register, BenchResult
    from forge_bench.timing import benchmark

    @register("softmax", help="Row-wise softmax, memory-bound")
    def run(n: int = 8192, dtype: str = "fp16", runs: int = 5) -> BenchResult:
        ...

`forge-bench list` shows plugins, `forge-bench run softmax --n 4096` runs one.
Keyword arguments become CLI flags; values are converted using the default's type.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from forge_bench.timing import TimingResult


@dataclass
class BenchResult:
    name: str
    timing: TimingResult
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": self.params,
            "mean_ms": self.timing.mean_ms,
            "min_ms": self.timing.min_ms,
            "stdev_ms": self.timing.stdev_ms,
            "times_ms": self.timing.times_ms,
            "metrics": self.metrics,
            "notes": self.notes,
        }


@dataclass
class Plugin:
    name: str
    fn: Callable[..., BenchResult]
    help: str = ""

    @property
    def params(self) -> dict[str, Any]:
        sig = inspect.signature(self.fn)
        return {k: p.default for k, p in sig.parameters.items() if p.default is not inspect.Parameter.empty}


REGISTRY: dict[str, Plugin] = {}


def register(name: str, help: str = "") -> Callable[[Callable[..., BenchResult]], Callable[..., BenchResult]]:
    def deco(fn: Callable[..., BenchResult]) -> Callable[..., BenchResult]:
        if name in REGISTRY and REGISTRY[name].fn is not fn:
            raise ValueError(f"plugin {name!r} is already registered")
        REGISTRY[name] = Plugin(name, fn, help or (fn.__doc__ or "").strip().split("\n")[0])
        return fn

    return deco


_discovered = False


def discover() -> dict[str, Plugin]:
    """Import every module in this package + entry points, so their @register calls run."""
    global _discovered
    if _discovered:
        return REGISTRY
    for mod in pkgutil.iter_modules(__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{__name__}.{mod.name}")
    try:
        from importlib.metadata import entry_points

        for ep in entry_points(group="forge_bench.plugins"):
            ep.load()
    except Exception:  # noqa: BLE001
        pass
    _discovered = True
    return REGISTRY


def coerce_args(plugin: Plugin, raw: list[str]) -> dict[str, Any]:
    """Turn ['--n', '4096', '--dtype', 'bf16'] into {'n': 4096, 'dtype': 'bf16'} using defaults' types."""
    defaults = plugin.params
    out: dict[str, Any] = {}
    i = 0
    while i < len(raw):
        tok = raw[i]
        if not tok.startswith("--"):
            raise ValueError(f"unexpected argument {tok!r}")
        key = tok[2:].replace("-", "_")
        if "=" in key:
            key, val = key.split("=", 1)
            i += 1
        else:
            if i + 1 >= len(raw):
                raise ValueError(f"missing value for {tok}")
            val = raw[i + 1]
            i += 2
        if key not in defaults:
            raise ValueError(f"{plugin.name} has no option --{key}. Options: {', '.join('--' + k for k in defaults)}")
        d = defaults[key]
        if isinstance(d, bool):
            out[key] = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(d, int):
            out[key] = int(float(val))
        elif isinstance(d, float):
            out[key] = float(val)
        else:
            out[key] = val
    return out
