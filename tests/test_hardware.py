from localai_scout.hardware import (
    GPU,
    _vendor_from_id,
    detect_linux_drm_gpus,
    scan_hardware,
)


def test_scan_returns_a_usable_profile():
    profile = scan_hardware()
    assert profile.system
    assert profile.machine
    assert profile.logical_cores >= 1
    assert profile.ram_total_mb > 0
    assert isinstance(profile.gpus, list)
    assert isinstance(profile.runtimes, list)


def test_vendor_ids_are_mapped_without_guessing():
    assert _vendor_from_id("0x10de") == "NVIDIA"
    assert _vendor_from_id("0x1002") == "AMD"
    assert _vendor_from_id("0x8086") == "Intel"
    assert _vendor_from_id("0xffff") == "Unknown"


def test_gpu_schema_distinguishes_memory_types():
    gpu = GPU(
        name="Example",
        vendor="AMD",
        memory_total_mb=8192,
        memory_type="dedicated",
        detection_method="test",
    )
    assert gpu.memory_type == "dedicated"
    assert gpu.memory_free_mb is None


def test_linux_sysfs_detection_is_safe_when_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr("localai_scout.hardware.Path", lambda _: tmp_path)
    assert detect_linux_drm_gpus() == []


def test_linux_sysfs_reads_vendor_and_dedicated_memory(monkeypatch, tmp_path):
    card = tmp_path / "card0"
    device = card / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002", encoding="utf-8")
    (device / "device").write_text("0x73bf", encoding="utf-8")
    (device / "mem_info_vram_total").write_text(str(8 * 1024**3), encoding="utf-8")
    monkeypatch.setattr("localai_scout.hardware.Path", lambda _: tmp_path)

    devices = detect_linux_drm_gpus()

    assert len(devices) == 1
    assert devices[0].vendor == "AMD"
    assert devices[0].memory_total_mb == 8192
    assert devices[0].memory_type == "dedicated"
