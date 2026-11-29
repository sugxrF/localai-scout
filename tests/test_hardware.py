from localai_scout.hardware import scan_hardware


def test_scan_returns_a_usable_profile():
    profile = scan_hardware()
    assert profile.system
    assert profile.machine
    assert profile.logical_cores >= 1
    assert profile.ram_total_mb > 0
    assert isinstance(profile.gpus, list)
    assert isinstance(profile.runtimes, list)
