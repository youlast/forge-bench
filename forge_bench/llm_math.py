"""Section 4 — back-of-envelope LLM memory math (CPU-only, no GPU needed).

    weights  = params × bytes_per_param
    KV cache = 2 (K and V) × layers × kv_heads × head_dim × bytes × tokens × batch
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from forge_bench.util import DTYPE_BYTES

GiB = 1024**3
GB = 1e9


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params: float
    layers: int
    heads: int
    kv_heads: int
    head_dim: int


# Public model configs (config.json on Hugging Face).
PRESETS: dict[str, ModelSpec] = {
    "llama-3-8b": ModelSpec("llama-3-8b", 8.03e9, 32, 32, 8, 128),
    "llama-3-70b": ModelSpec("llama-3-70b", 70.6e9, 80, 64, 8, 128),
    "llama-2-7b": ModelSpec("llama-2-7b", 6.74e9, 32, 32, 32, 128),
    "mistral-7b": ModelSpec("mistral-7b", 7.24e9, 32, 32, 8, 128),
    "qwen2.5-7b": ModelSpec("qwen2.5-7b", 7.62e9, 28, 28, 4, 128),
}


def resolve_model(
    model: str | None = None,
    *,
    params: float | None = None,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
) -> ModelSpec:
    if model:
        key = model.lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown model {model!r}. Presets: {', '.join(PRESETS)}")
        base = PRESETS[key]
        return ModelSpec(
            base.name,
            params or base.params,
            layers or base.layers,
            base.heads,
            kv_heads or base.kv_heads,
            head_dim or base.head_dim,
        )
    if not (layers and kv_heads and head_dim):
        raise ValueError("Give --model PRESET or all of --layers --kv-heads --head-dim")
    return ModelSpec("custom", params or 0.0, layers, kv_heads, kv_heads, head_dim)


@dataclass
class KVResult:
    model: str
    dtype: str
    ctx: int
    batch: int
    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_token: float
    total_bytes: float

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GiB

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_gib"] = self.total_gib
        d["kib_per_token"] = self.bytes_per_token / 1024
        return d


def kv_cache(spec: ModelSpec, *, ctx: int, batch: int = 1, dtype: str = "fp16") -> KVResult:
    b = DTYPE_BYTES[dtype]
    per_token = 2 * spec.layers * spec.kv_heads * spec.head_dim * b
    return KVResult(spec.name, dtype, ctx, batch, spec.layers, spec.kv_heads, spec.head_dim, per_token, per_token * ctx * batch)


@dataclass
class VramEstimate:
    model: str
    dtype: str
    kv_dtype: str
    ctx: int
    batch: int
    weights_gb: float
    kv_gb: float
    overhead_gb: float

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.kv_gb + self.overhead_gb

    def fits(self, capacity_gb: float, headroom: float = 0.9) -> bool:
        """We keep ~10% headroom: allocator fragmentation, other processes, spikes."""
        return self.total_gb <= capacity_gb * headroom

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_gb"] = self.total_gb
        return d


def vram_estimate(
    spec: ModelSpec,
    *,
    dtype: str = "fp16",
    ctx: int = 4096,
    batch: int = 1,
    kv_dtype: str | None = None,
    context_overhead_gb: float = 1.0,
    activation_frac: float = 0.05,
) -> VramEstimate:
    """Heuristic overhead = CUDA context + allocator/workspace (~1 GB) + activations (~5% of weights).
    Real serving engines differ; this is a first estimate, not a guarantee."""
    if spec.params <= 0:
        raise ValueError("vram-estimate needs a parameter count (--params or --model)")
    kv_dt = kv_dtype or (dtype if dtype in ("fp16", "bf16", "fp8") else "fp16")
    weights = spec.params * DTYPE_BYTES[dtype] / GB
    kv = kv_cache(spec, ctx=ctx, batch=batch, dtype=kv_dt).total_bytes / GB
    overhead = context_overhead_gb + activation_frac * weights
    return VramEstimate(spec.name, dtype, kv_dt, ctx, batch, weights, kv, overhead)
