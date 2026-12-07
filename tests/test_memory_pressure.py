from types import SimpleNamespace

from backend.memory_pressure import GIB, MIB, PressureMonitor, pressure_level, transfer_limits


def test_laptop_host_pressure_and_hysteresis():
    total = 16 * GIB
    assert pressure_level(total, 8 * GIB) == 0
    assert pressure_level(total, 3 * GIB) == 1
    assert pressure_level(total, GIB) == 2
    assert pressure_level(total, 10 * GIB, GIB) == 2
    assert pressure_level(total, 2 * GIB, previous=2) == 2
    assert pressure_level(total, 3 * GIB, previous=2) == 1
    assert pressure_level(total, 4 * GIB, previous=1) == 0


def test_transfer_limits_reduce_only_optional_resources():
    assert transfer_limits(0, 2, 64 * MIB) == (2, 64 * MIB)
    assert transfer_limits(1, 2, 64 * MIB) == (1, 32 * MIB)
    assert transfer_limits(2, 2, 64 * MIB) == (0, 0)
    assert transfer_limits(1, 0, 0) == (0, 0)


def test_probe_is_cached_and_forced_phase_boundary_refreshes():
    now = [0.0]
    memory = SimpleNamespace(total=16 * GIB, available=8 * GIB)
    monitor = PressureMonitor(lambda: memory, lambda: None, lambda: now[0])
    assert monitor.sample() == 0
    memory.available = GIB
    assert monitor.sample() == 0
    assert monitor.sample(force=True) == 2
    memory.available = 8 * GIB
    now[0] = 1.0
    assert monitor.sample() == 0
