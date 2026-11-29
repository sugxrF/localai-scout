"""Best-effort, read-only hardware discovery.

Unknown values stay unknown. GPU memory types distinguish dedicated VRAM,
shared system memory, and Apple unified memory.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass
class GPU:
    name: str
    vendor: str
    memory_total_mb: int | None = None
    memory_free_mb: int | None = None
    detection_method: str = "unknown"
    memory_type: str = "unknown"
    vendor_id: str | None = None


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


def _run(command: list[str], timeout: float = 4.0) -> str | None:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _vendor_from_id(vendor_id: str) -> str:
    return {
        "0x10de": "NVIDIA",
        "0x1002": "AMD",
        "0x1022": "AMD",
        "0x8086": "Intel",
        "0x106b": "Apple",
    }.get(vendor_id.lower(), "Unknown")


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
            name=parts[0],
            vendor="NVIDIA",
            memory_total_mb=total,
            memory_free_mb=free,
            detection_method="nvidia-smi",
            memory_type="dedicated",
            vendor_id="0x10de",
        ))
    return devices


def detect_linux_drm_gpus() -> list[GPU]:
    """Read Linux DRM sysfs metadata without requiring vendor utilities."""
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return []
    devices: list[GPU] = []
    seen: set[str] = set()
    for card in sorted(drm.glob("card[0-9]*")):
        device = card / "device"
        vendor_id = _read_text(device / "vendor")
        if not vendor_id:
            continue
        # Multiple DRM nodes can refer to the same physical PCI device.
        real_path = str(device.resolve())
        if real_path in seen:
            continue
        seen.add(real_path)
        vendor = _vendor_from_id(vendor_id)
        if vendor == "Unknown":
            continue
        device_id = _read_text(device / "device") or "unknown"
        name = f"{vendor} GPU ({device_id})"
        vram_bytes = _read_text(device / "mem_info_vram_total")
        gtt_bytes = _read_text(device / "mem_info_gtt_total")
        total_mb: int | None = None
        memory_type = "unknown"
        try:
            if vram_bytes and int(vram_bytes) > 0:
                total_mb = int(vram_bytes) // (1024 * 1024)
                memory_type = "dedicated"
            elif gtt_bytes and int(gtt_bytes) > 0:
                total_mb = int(gtt_bytes) // (1024 * 1024)
                memory_type = "shared"
        except ValueError:
            pass
        devices.append(GPU(
            name=name,
            vendor=vendor,
            memory_total_mb=total_mb,
            detection_method="linux-sysfs",
            memory_type=memory_type,
            vendor_id=vendor_id.lower(),
        ))
    return devices


def detect_windows_gpus() -> list[GPU]:
    """Use Windows CIM for display adapters when PowerShell is available."""
    if platform.system() != "Windows":
        return []
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return []
    script = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,PNPDeviceID,AdapterRAM | ConvertTo-Json -Compress"
    )
    output = _run([shell, "-NoProfile", "-NonInteractive", "-Command", script])
    if not output:
        return []
    try:
        records = json.loads(output)
    except json.JSONDecodeError:
        return []
    if isinstance(records, dict):
        records = [records]
    devices: list[GPU] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        name = str(record.get("Name") or "").strip()
        pnp_id = str(record.get("PNPDeviceID") or "")
        match = re.search(r"VEN_([0-9A-Fa-f]{4})", pnp_id)
        vendor_id = f"0x{match.group(1).lower()}" if match else None
        vendor = _vendor_from_id(vendor_id or "")
        if not name or vendor == "Unknown":
            continue
        # Win32_VideoController.AdapterRAM is a 32-bit field and can overflow.
        # Never trust it as a capacity source.
        devices.append(GPU(
            name=name,
            vendor=vendor,
            detection_method="windows-cim",
            memory_type="unknown",
            vendor_id=vendor_id,
        ))
    return devices


def detect_apple_silicon_gpu() -> list[GPU]:
    """Identify Apple GPUs; unified memory capacity is reported from system RAM."""
    if platform.system() != "Darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        return []
    output = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if not output:
        return []
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return []
    devices: list[GPU] = []
    for item in payload.get("SPDisplaysDataType", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("sppci_model") or item.get("_name") or "Apple GPU")
        devices.append(GPU(
            name=name,
            vendor="Apple",
            memory_total_mb=psutil.virtual_memory().total // (1024 * 1024),
            detection_method="system_profiler",
            memory_type="unified",
            vendor_id="0x106b",
        ))
    return devices


def detect_gpus() -> list[GPU]:
    """Detect supported GPUs using available platform-specific sources."""
    system = platform.system()
    detected: list[GPU] = []
    detected.extend(detect_nvidia_gpus())
    if system == "Linux":
        linux_devices = detect_linux_drm_gpus()
        if any(gpu.vendor == "NVIDIA" for gpu in detected):
            linux_devices = [gpu for gpu in linux_devices if gpu.vendor != "NVIDIA"]
        detected.extend(linux_devices)
    elif system == "Windows":
        windows_devices = detect_windows_gpus()
        if any(gpu.vendor == "NVIDIA" for gpu in detected):
            windows_devices = [gpu for gpu in windows_devices if gpu.vendor != "NVIDIA"]
        detected.extend(windows_devices)
    elif system == "Darwin":
        detected.extend(detect_apple_silicon_gpu())

    # Prefer the richer vendor utility result over a generic OS inventory entry.
    unique: dict[tuple[str, str], GPU] = {}
    for gpu in detected:
        key = (gpu.vendor.lower(), gpu.name.lower())
        current = unique.get(key)
        if current is None or (
            current.memory_total_mb is None and gpu.memory_total_mb is not None
        ):
            unique[key] = gpu
    return list(unique.values())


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
