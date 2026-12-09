"""JSON reports: write, show, diff (Section 10, lab 10.3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forge_bench import __version__
from forge_bench.device import get_device_info


def build_report(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "forge_bench_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": get_device_info().to_dict(),
        **payload,
    }


def write_report(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_report(payload), indent=2, default=float), encoding="utf-8")
    return out


def load_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        out[prefix] = f"[{len(d)} values]"
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def headline_metrics(report: dict[str, Any]) -> dict[str, tuple[str, float]]:
    """{benchmark: (metric, value)} for a suite report or a single-benchmark report."""
    if "results" in report and isinstance(report["results"], list) and report.get("benchmark") == "suite":
        return {
            r["name"]: (r["metric"], float(r["value"]))
            for r in report["results"]
            if r.get("status") == "ok" and r.get("metric") and isinstance(r.get("value"), (int, float))
        }
    name = report.get("benchmark", "?")
    for key, label in (("gb_per_s", "GB/s"), ("tflops", "TFLOP/s"), ("speedup", "speedup"), ("mean_ms", "ms")):
        if isinstance(report.get(key), (int, float)):
            return {name: (label, float(report[key]))}
    return {}


def diff_reports(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str, float, float, float]]:
    ha, hb = headline_metrics(a), headline_metrics(b)
    rows = []
    for name in ha:
        if name in hb and ha[name][0] == hb[name][0]:
            va, vb = ha[name][1], hb[name][1]
            rows.append((name, ha[name][0], va, vb, 100.0 * (vb - va) / va if va else 0.0))
    return rows
