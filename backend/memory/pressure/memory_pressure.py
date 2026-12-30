"""Small, dependency-free policy for live host-memory pressure.

Capacity is physical RAM visible to the OS, not the nominal DIMM size.
Windows commit headroom is an additional constraint when it is available.
"""
from time import monotonic

MIB = 1024**2
GIB = 1024**3


def pressure_level(total, available, commit=None, previous=0):
    """0 = normal, 1 = restrained, 2 = critical; recover with hysteresis."""
    headroom = min(available, commit) if commit is not None else available
    critical = max(1536 * MIB, total // 10)
    restrained = max(3 * GIB, total // 5)
    if headroom < critical or (previous == 2 and headroom < critical + 512 * MIB):
        return 2
    if headroom < restrained or (previous >= 1 and headroom < restrained + 512 * MIB):
        return 1
    return 0


def transfer_limits(level, streams, prefetch_bytes):
    if level >= 2:
        return 0, 0
    if level == 1:
        return min(1, streams), prefetch_bytes // 2
    return streams, prefetch_bytes


def windows_commit_headroom():
    """Return available process/system commit, not pagefile free disk space."""
    import sys
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                    *[(name, ctypes.c_uint64) for name in
                      ("total_phys", "avail_phys", "total_pagefile", "avail_pagefile",
                       "total_virtual", "avail_virtual", "avail_extended_virtual")]]
    status = Status()
    status.length = ctypes.sizeof(status)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.avail_pagefile)
    except (OSError, AttributeError):
        pass
    return None


class PressureMonitor:
    def __init__(self, read, commit=windows_commit_headroom, clock=monotonic, interval=0.25):
        self.read, self.commit, self.clock = read, commit, clock
        self.interval = interval
        self.last = float("-inf")
        self.level = 0

    def sample(self, force=False):
        now = self.clock()
        if force or now - self.last >= self.interval:
            memory = self.read()
            self.level = pressure_level(memory.total, memory.available, self.commit(), self.level)
            self.last = now
        return self.level
