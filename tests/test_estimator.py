import pytest

from localai_scout.estimator import estimate_llm_memory


def test_estimate_includes_weights_kv_and_overhead():
    result = estimate_llm_memory(7, 4, 4096, 32, 8, 128)
    assert result.weights_gb == pytest.approx(3.5)
    assert result.kv_cache_gb == pytest.approx(0.536870912)
    assert result.total_gb > result.weights_gb + result.kv_cache_gb


def test_kv_cache_scales_with_context():
    short = estimate_llm_memory(7, 4, 2048, 32, 8, 128)
    long = estimate_llm_memory(7, 4, 4096, 32, 8, 128)
    assert long.kv_cache_gb == pytest.approx(short.kv_cache_gb * 2)


@pytest.mark.parametrize("kwargs", [
    {"parameters_billions": 0, "weight_bits": 4, "context_tokens": 4096, "layers": 32, "kv_heads": 8, "head_dim": 128},
    {"parameters_billions": 7, "weight_bits": 32, "context_tokens": 4096, "layers": 32, "kv_heads": 8, "head_dim": 128},
])
def test_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        estimate_llm_memory(**kwargs)
