import pytest

from localai_scout.compatibility import assess_llm_fit
from localai_scout.estimator import estimate_llm_memory
from localai_scout.hardware import GPU, HardwareProfile


def profile(ram_mb, gpus=None):
    return HardwareProfile(
        system="Test",
        release="1",
        machine="x86_64",
        processor="Test CPU",
        logical_cores=8,
        physical_cores=4,
        ram_total_mb=ram_mb * 2,
        ram_available_mb=ram_mb,
        gpus=gpus or [],
        runtimes=[],
    )


def estimate(total_gb):
    return estimate_llm_memory(
        parameters_billions=total_gb,
        weight_bits=8,
        context_tokens=1,
        layers=1,
        kv_heads=1,
        head_dim=1,
        runtime_overhead_fraction=0,
        safety_reserve_fraction=0,
    )


def test_dedicated_gpu_fit_uses_free_vram():
    gpu = GPU("GPU", "NVIDIA", memory_total_mb=16000, memory_free_mb=12000,
              memory_type="dedicated")
    result = assess_llm_fit(estimate(5), profile(8192, [gpu]))
    assert result.placement == "GPU"
    assert result.status == "comfortable"


def test_unified_memory_is_not_counted_twice():
    gpu = GPU("Apple GPU", "Apple", memory_total_mb=16384, memory_type="unified")
    result = assess_llm_fit(estimate(10), profile(8192, [gpu]))
    assert result.placement == "UNIFIED"
    assert result.status == "not_recommended"
    assert result.available_gib == pytest.approx(8)


def test_cpu_fit_when_gpu_is_too_small():
    gpu = GPU("Small GPU", "NVIDIA", memory_total_mb=2048, memory_free_mb=1024,
              memory_type="dedicated")
    result = assess_llm_fit(estimate(4), profile(16384, [gpu]))
    assert result.placement == "CPU"
    assert result.status == "comfortable"


def test_offload_is_marked_conditional():
    gpu = GPU("GPU", "NVIDIA", memory_total_mb=4096, memory_free_mb=4096,
              memory_type="dedicated")
    result = assess_llm_fit(estimate(10), profile(8192, [gpu]))
    assert result.status == "possible_with_offload"
    assert result.confidence == "low"


def test_rejects_estimator_values_that_exceed_available_memory():
    result = assess_llm_fit(estimate(32), profile(4096))
    assert result.status == "not_recommended"



def test_shared_gpu_uses_system_ram_without_double_counting():
    gpu = GPU("Integrated GPU", "Intel", memory_total_mb=8192, memory_type="shared")
    result = assess_llm_fit(estimate(5), profile(8192, [gpu]))
    assert result.placement == "SHARED"
    assert result.available_gib == pytest.approx(8)
