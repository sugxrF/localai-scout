"""Explainable first-pass placement assessment for LLM memory estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from localai_scout.estimator import MemoryEstimate
from localai_scout.hardware import HardwareProfile


@dataclass(frozen=True)
class FitAssessment:
    status: str
    placement: str
    required_gib: float
    available_gib: float | None
    device: str | None
    confidence: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _mb_to_gib(value_mb: int) -> float:
    return value_mb / 1024


def _gb_to_gib(value_gb: float) -> float:
    return value_gb * 1_000_000_000 / (1024**3)


def assess_llm_fit(
    estimate: MemoryEstimate,
    hardware: HardwareProfile,
) -> FitAssessment:
    """Assess a rough memory placement without claiming runtime certainty.

    Dedicated GPU memory is evaluated separately from system RAM. Shared and
    unified memory use the system's currently available RAM and are never added
    to it a second time. CPU/GPU offload is only marked possible when the
    aggregate budget is sufficient; runtime support is not assumed.
    """
    required = _gb_to_gib(estimate.total_gb)
    ram_available = _mb_to_gib(hardware.ram_available_mb)
    reasons: list[str] = []

    dedicated = [
        gpu for gpu in hardware.gpus
        if gpu.memory_type == "dedicated" and gpu.memory_total_mb is not None
    ]
    selected_gpu = None
    if dedicated:
        gpu = max(
            dedicated,
            key=lambda item: (
                item.memory_free_mb
                if item.memory_free_mb is not None
                else int(item.memory_total_mb * 0.75)
            ),
        )
        selected_gpu = gpu
        if gpu.memory_free_mb is not None:
            gpu_available = _mb_to_gib(gpu.memory_free_mb)
            confidence = "medium"
            reasons.append("GPU capacity uses the currently reported free dedicated memory.")
        else:
            gpu_available = _mb_to_gib(int(gpu.memory_total_mb * 0.75))
            confidence = "low"
            reasons.append(
                "Free VRAM was unavailable; 75% of total VRAM is a conservative planning proxy."
            )
        if required <= gpu_available * 0.80:
            return FitAssessment(
                "comfortable", "GPU", required, gpu_available, gpu.name, confidence,
                tuple(reasons + ["Estimated requirement leaves at least 20% additional GPU headroom."]),
            )
        if required <= gpu_available:
            return FitAssessment(
                "tight", "GPU", required, gpu_available, gpu.name, confidence,
                tuple(reasons + ["Estimated requirement fits, but additional GPU headroom is limited."]),
            )

    unified = [gpu for gpu in hardware.gpus if gpu.memory_type == "unified"]
    if unified:
        gpu = unified[0]
        if required <= ram_available * 0.80:
            return FitAssessment(
                "comfortable", "UNIFIED", required, ram_available, gpu.name, "medium",
                ("Unified memory shares the system memory pool; it is not counted twice.",
                 "Estimated requirement leaves at least 20% additional system-memory headroom."),
            )
        if required <= ram_available:
            return FitAssessment(
                "tight", "UNIFIED", required, ram_available, gpu.name, "medium",
                ("Unified memory shares the system memory pool; other applications also need memory.",
                 "Estimated requirement fits the currently available system-memory budget."),
            )

    shared = [gpu for gpu in hardware.gpus if gpu.memory_type == "shared"]
    if shared:
        gpu = shared[0]
        if required <= ram_available * 0.80:
            return FitAssessment(
                "comfortable", "SHARED", required, ram_available, gpu.name, "medium",
                ("This GPU uses shared system memory; the memory pool is not counted twice.",
                 "Estimated requirement leaves at least 20% additional system-memory headroom."),
            )
        if required <= ram_available:
            return FitAssessment(
                "tight", "SHARED", required, ram_available, gpu.name, "medium",
                ("This GPU uses shared system memory; other applications also need memory.",
                 "Estimated requirement fits the currently available system-memory budget."),
            )

    if required <= ram_available * 0.80:
        return FitAssessment(
            "comfortable", "CPU", required, ram_available, None, "medium",
            ("Estimated requirement fits within available system RAM with additional headroom.",
             "CPU execution may be substantially slower than GPU execution."),
        )
    if required <= ram_available:
        return FitAssessment(
            "tight", "CPU", required, ram_available, None, "medium",
            ("Estimated requirement fits available system RAM, but headroom is limited.",
             "CPU execution may be substantially slower than GPU execution."),
        )

    if selected_gpu is not None:
        gpu = selected_gpu
        gpu_available = (
            _mb_to_gib(gpu.memory_free_mb)
            if gpu.memory_free_mb is not None
            else _mb_to_gib(int(gpu.memory_total_mb * 0.75))
        )
        combined = gpu_available + ram_available
        if required <= combined:
            return FitAssessment(
                "possible_with_offload", "GPU+CPU", required, combined, gpu.name, "low",
                ("The combined GPU and system-memory budget is large enough in this rough estimate.",
                 "This is not a guarantee: the runtime must support layer/tensor offloading.",
                 "Memory fragmentation, runtime buffers and other processes can still prevent loading."),
            )

    if unified:
        gpu = unified[0]
        return FitAssessment(
            "not_recommended", "UNIFIED", required, ram_available, gpu.name, "medium",
            ("The unified memory pool is smaller than the estimated requirement.",
             "System RAM and unified GPU memory are the same physical pool, not additive.",
             "A smaller quantization, shorter context or a machine with more unified memory is needed."),
        )

    return FitAssessment(
        "not_recommended", "NONE", required, max(ram_available, 0), None, "medium",
        ("Estimated requirement exceeds the available standalone memory budgets.",
         "A smaller quantization, shorter context, more RAM or more VRAM may be required."),
    )
