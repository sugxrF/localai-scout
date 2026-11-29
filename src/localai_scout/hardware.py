"""Best-effort, read-only hardware discovery.

Unknown values stay unknown: this module never guesses GPU memory or capabilities.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass
class GPU:
    name: str
    vendor: str
    memory_total_mb: int | None = None
    memory_free_mb: int | None = None
    detection_method: str = "unknown"


@dataclass
class HardwareProfile:
    system: str
    release: str
    machine: str
    processor: str
    logical_cores: int
    physical_cores: int | None
    ram_total_mb: int
    ram_available_mb: int
    gpus: list[GPU]
    runtimes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run(command: list[str], timeout: float = 3.0) -> str | None:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def detect_nvidia_gpus() -> list[GPU]:
    """Detect NVIDIA devices through nvidia-smi when available."""
    if not shutil.which("nvidia-smi"):
        return []
    output = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if not output:
        return []
    devices: list[GPU] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            total, free = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        devices.append(GPU(
            name=parts[0], vendor="NVIDIA", memory_total_mb=total,
            memory_free_mb=free, detection_method="nvidia-smi",
        ))
    return devices


def detect_gpus() -> list[GPU]:
    """Return detected GPUs; unsupported vendors are not inferred."""
    return detect_nvidia_gpus()


def detect_runtimes() -> list[str]:
    candidates = ("ollama", "llama-server", "llama-cli", "python")
    return [name for name in candidates if shutil.which(name)]


def scan_hardware() -> HardwareProfile:
    memory = psutil.virtual_memory()
    return HardwareProfile(
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        processor=platform.processor() or platform.machine(),
        logical_cores=psutil.cpu_count(logical=True) or 1,
        physical_cores=psutil.cpu_count(logical=False),
        ram_total_mb=memory.total // (1024 * 1024),
        ram_available_mb=memory.available // (1024 * 1024),
        gpus=detect_gpus(),
        runtimes=detect_runtimes(),
    )


def profile_json(profile: HardwareProfile) -> str:
    return json.dumps(profile.to_dict(), indent=2)
