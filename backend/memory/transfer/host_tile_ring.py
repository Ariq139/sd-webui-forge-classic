"""One or two reusable pageable-to-pinned INT8 tile sources.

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


def choose_ring_slots(tile_bytes, registered, retained, limit, available, reserve, pressure):
    for slots in (2, 1):
        if ring_admitted(slots * tile_bytes, registered, retained, limit, available, reserve, pressure):
            return slots
    return 0


class HostTileRing:
    def __init__(self, width, k, scales, *, allocate=None, slots=2):
        if slots not in (1, 2):
            raise ValueError("Expected one or two host slots")
        self.geometry = (width, k, scales)
        self.slots = slots
        if allocate is None:
            allocate = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        self.raw = tuple(allocate((width, k), torch.int8) for _ in range(slots))
        self.scales = tuple(allocate((scales,), torch.float32) for _ in range(slots))
        self.bytes = sum(v.untyped_storage().nbytes() for v in (*self.raw, *self.scales))
        self.events = [None] * slots
        _LIVE.add(self)

    def fill(self, slot, raw, scale):
        slot %= self.slots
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
        self.events[slot % self.slots] = event

    def drained(self):
        # The caller already synchronized its copy stream.
        self.events[:] = [None] * self.slots


def acquire_ring(scratch, width, k, scales):
    from backend import memory_management as mm
    # Serialize all optional pinned ring admissions with raw registrations
    # and the host KV tier. Ownership is still retired by the caller.
    with mm._PIN_LOCK:
        return _acquire_ring_locked(scratch, width, k, scales)


def _acquire_ring_locked(scratch, width, k, scales):
    from backend import memory_management as mm
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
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
    tile_bytes = width * k + 4 * scales
    retained = max(0, retained_host_ring_bytes() - (old.bytes if old is not None else 0))
    slots = choose_ring_slots(tile_bytes, mm.TOTAL_PINNED_MEMORY, retained, mm.MAX_PINNED_MEMORY,
                              available, reserve, 0)
    if not slots:
        scratch.host_ring = None
        return None
    if old is not None and old.geometry == (width, k, scales) and old.slots <= slots:
        return old
    # The owning streamed call drained its copies before returning.
    # Drop its old allocation before allocating a different ring.
    scratch.host_ring = None
    del old
    # Optional pinned host allocation, before any new H2D submission.
    # A failed two-slot allocation can still admit one, with exactly the
    # same copy retirement contract. Do not retry non-allocation errors.
    for count in range(slots, 0, -1):
        try:
            ring = HostTileRing(width, k, scales, slots=count)
        except (torch.OutOfMemoryError, MemoryError):
            continue
        except RuntimeError as error:
            if not mm.is_oom(error):
                raise
            continue
        scratch.host_ring = ring
        return ring
    return None
