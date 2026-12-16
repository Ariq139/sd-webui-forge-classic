"""Two reusable pageable-to-pinned INT8 tile sources.

The caller owns copy completion and must drain its H2D stream before
discarding this ring. A slot cannot be overwritten until its H2D event
finishes. The GPU destination has an independent consumer event.
"""
from weakref import WeakSet

import torch

MIB = 1024**2
MAX_RING_BYTES = 32 * MIB
_LIVE = WeakSet()


def retained_host_ring_bytes():
    return sum(ring.bytes for ring in tuple(_LIVE))


def track_host_ring(owner):
    """Charge other request-local pinned staging owners to the same cap."""
    _LIVE.add(owner)


def ring_admitted(size, registered, retained, limit, available, reserve, pressure):
    return (not pressure and 0 < size <= MAX_RING_BYTES
            and retained + size <= MAX_RING_BYTES
            and registered + retained + size <= limit
            and available >= size + reserve)


class HostTileRing:
    def __init__(self, width, k, scales, *, allocate=None):
        if allocate is None:
            allocate = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        self.raw = tuple(allocate((width, k), torch.int8) for _ in range(2))
        self.scales = tuple(allocate((scales,), torch.float32) for _ in range(2))
        self.bytes = sum(v.untyped_storage().nbytes() for v in (*self.raw, *self.scales))
        self.events = [None, None]
        _LIVE.add(self)

    def fill(self, slot, raw, scale):
        previous = self.events[slot]
        if previous is not None:
            previous.synchronize()
            self.events[slot] = None
        q = self.raw[slot][:raw.shape[0]]
        s = self.scales[slot][:scale.numel()]
        q.copy_(raw)
        s.copy_(scale.reshape(-1))
        return q, s

    def submitted(self, slot, event):
        self.events[slot] = event

    def drained(self):
        # The caller already synchronized its copy stream.
        self.events[:] = [None, None]


def acquire_ring(scratch, width, k, scales):
    from backend import memory_management as mm
    from backend.memory_pressure import windows_commit_headroom
    import psutil

    old = getattr(scratch, "host_ring", None)
    if (not mm.PINNING_ENABLED or mm.PINNING_SUSPENDED or mm.host_pressure_level()
            or mm.MAX_PINNED_MEMORY <= 0):
        scratch.host_ring = None
        return None
    memory = psutil.virtual_memory()
    available = memory.available
    commit = windows_commit_headroom()
    if commit is not None:
        available = min(available, commit)
    reserve = max(2 * 1024**3, memory.total // 20)
    size = 2 * (width * k + 4 * scales)
    retained = retained_host_ring_bytes() - (old.bytes if old is not None else 0)
    if not ring_admitted(size, mm.TOTAL_PINNED_MEMORY, retained, mm.MAX_PINNED_MEMORY,
                         available, reserve, 0):
        scratch.host_ring = None
        return None
    if old is not None:
        return old
    # Optional pinned host allocation, before any new H2D submission.
    try:
        ring = HostTileRing(width, k, scales)
    except (torch.OutOfMemoryError, MemoryError):
        return None
    except RuntimeError as error:
        if not mm.is_oom(error):
            raise
        return None
    scratch.host_ring = ring
    return ring
