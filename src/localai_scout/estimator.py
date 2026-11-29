"""Transparent first-pass memory estimation for decoder-only LLMs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MemoryEstimate:
    parameters_billions: float
    weight_bits: int
    context_tokens: int
    weights_gb: float
    kv_cache_gb: float
    runtime_overhead_gb: float
    safety_reserve_gb: float
    total_gb: float
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_llm_memory(
    parameters_billions: float,
    weight_bits: int,
    context_tokens: int,
    layers: int,
    kv_heads: int,
    head_dim: int,
    *,
    kv_bytes_per_element: int = 2,
    runtime_overhead_fraction: float = 0.15,
    safety_reserve_fraction: float = 0.10,
) -> MemoryEstimate:
    """Estimate memory in decimal GB (1 GB = 1,000,000,000 bytes).

    This is a planning estimate. It excludes architecture-specific buffers,
    tokenizer memory, allocator fragmentation, and runtime-specific behavior.
    """
    if parameters_billions <= 0:
        raise ValueError("parameters_billions must be greater than zero")
    if weight_bits <= 0 or weight_bits > 16:
        raise ValueError("weight_bits must be between 1 and 16")
    if min(context_tokens, layers, kv_heads, head_dim, kv_bytes_per_element) <= 0:
        raise ValueError("context and architecture dimensions must be positive")
    if not 0 <= runtime_overhead_fraction <= 2:
        raise ValueError("runtime_overhead_fraction must be between 0 and 2")
    if not 0 <= safety_reserve_fraction <= 1:
        raise ValueError("safety_reserve_fraction must be between 0 and 1")

    weights = parameters_billions * 1_000_000_000 * weight_bits / 8 / 1_000_000_000
    kv_bytes = (
        2 * layers * kv_heads * head_dim * context_tokens * kv_bytes_per_element
    )
    kv_cache = kv_bytes / 1_000_000_000
    runtime = (weights + kv_cache) * runtime_overhead_fraction
    subtotal = weights + kv_cache + runtime
    reserve = subtotal * safety_reserve_fraction
    total = subtotal + reserve
    return MemoryEstimate(
        parameters_billions=parameters_billions,
        weight_bits=weight_bits,
        context_tokens=context_tokens,
        weights_gb=weights,
        kv_cache_gb=kv_cache,
        runtime_overhead_gb=runtime,
        safety_reserve_gb=reserve,
        total_gb=total,
        assumptions=(
            "Weight storage is approximated as parameters × bits per weight.",
            "KV cache assumes the supplied layer, KV-head, head-dimension and context values.",
            "KV cache uses the configured bytes per element; default is FP16.",
            "Runtime overhead and safety reserve are configurable allowances, not measured facts.",
            "Actual fit depends on the model artifact, runtime, offloading and other processes.",
        ),
    )
