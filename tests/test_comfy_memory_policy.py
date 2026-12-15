from types import SimpleNamespace

from backend.physical_vram import PhysicalVRAMProbe
from backend.deferred_pins import pin_once


def test_nvml_uses_uuid_and_only_tightens_driver_free():
    class NVML:
        def __init__(self):
            self.calls = []
            self.free = 100
        def nvmlDeviceGetHandleByUUID(self, uuid):
            self.calls.append(uuid)
            return uuid
        def nvmlDeviceGetMemoryInfo(self, handle):
            return SimpleNamespace(free=self.free)
    nvml = NVML()
    probe = PhysicalVRAMProbe(nvml)
    assert probe.clamp(200, "abc") == 100
    assert probe.clamp(20, "abc") == 20
    nvml.free = 40
    assert probe.clamp(200, "abc") == 40
    assert nvml.calls == ["GPU-abc"]
    assert probe.clamp(200, "MIG-abc") == 40
    assert nvml.calls[-1] == "MIG-abc"
    assert probe.clamp(200, None) == 200


def test_nvml_failure_and_invalid_read_keep_driver_fallback():
    class Broken:
        def nvmlDeviceGetHandleByUUID(self, uuid):
            return uuid
        def nvmlDeviceGetMemoryInfo(self, handle):
            raise RuntimeError("device removed")
    probe = PhysicalVRAMProbe(Broken())
    assert probe.clamp(123, "GPU-abc") == 123
    assert not probe.handles


def test_pin_once_does_not_repeat_failed_registration():
    attempted, calls = set(), []
    register = lambda: calls.append("register")
    assert not pin_once(attempted, "a", register, lambda: False)
    assert not pin_once(attempted, "a", register, lambda: False)
    assert pin_once(attempted, "b", register, lambda: True)
    assert calls == ["register"]
    assert attempted == {"a"}


def test_pin_once_accepts_completed_registration():
    attempted, calls = set(), []
    def register():
        calls.append(1)
    assert pin_once(attempted, "a", register, lambda: bool(calls))
    assert pin_once(attempted, "a", register, lambda: bool(calls))
    assert calls == [1]
