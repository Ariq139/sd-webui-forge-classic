"""Optional AIMDO VBAR layout and ownership primitives.

This module deliberately does not import torch or comfy_aimdo. The runtime
supplies a VBAR factory and a tensor factory after early AIMDO initialization.
"""
import threading
from dataclasses import dataclass

VBAR_PAGE_SIZE = 32 * 1024**2
VBAR_ALIGNMENT = 512
MIB = 1024**2
GIB = 1024**3


def align_up(value: int, alignment: int = VBAR_ALIGNMENT) -> int:
    value = int(value)
    alignment = int(alignment)
    if value < 0 or alignment <= 0:
        raise ValueError("alignment values must be non-negative")
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class PartSpec:
    name: str
    nbytes: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("part name must be a non-empty string")
        if type(self.nbytes) is not int or self.nbytes <= 0:
            raise ValueError("part size must be a positive integer")


@dataclass(frozen=True)
class PartPlacement:
    name: str
    offset: int
    nbytes: int


@dataclass(frozen=True)
class SlotPlacement:
    key: object
    offset: int
    size: int
    parts: tuple[PartPlacement, ...]

    def part(self, name: str) -> PartPlacement:
        for part in self.parts:
            if part.name == name:
                return part
        raise KeyError(name)


@dataclass(frozen=True)
class RegionPlan:
    total_size: int
    slots: dict

    def slot(self, key) -> SlotPlacement:
        return self.slots[key]


def plan_region(slot_specs) -> RegionPlan:
    """Lay out ordered ``(key, parts)`` slots in a single VBAR allocation.

    Iteration order is load priority order: the first slot receives the lowest
    VBAR address and therefore the highest AIMDO residency priority.
    """
    items = slot_specs.items() if hasattr(slot_specs, "items") else slot_specs
    slots = {}
    cursor = 0
    for key, parts in items:
        slot_offset = align_up(cursor)
        part_cursor = 0
        placements = []
        for part in parts:
            if not isinstance(part, PartSpec):
                part = PartSpec(part[0], part[1])
            part_cursor = align_up(part_cursor)
            placements.append(PartPlacement(part.name, part_cursor, part.nbytes))
            part_cursor += part.nbytes
        if not placements:
            raise ValueError("a VBAR slot must contain at least one part")
        slot_size = align_up(part_cursor)
        slots[key] = SlotPlacement(key, slot_offset, slot_size, tuple(placements))
        cursor = slot_offset + slot_size
    return RegionPlan(align_up(cursor), slots)


class AimdoWeightRegion:
    """One model-owned VBAR allocation with fixed, aligned weight slots.

    The VBAR reserves virtual address space only. Physical residency begins
    with :meth:`fault` and ends through :meth:`unpin` or :meth:`free_memory`.
    Native pageout callbacks are intentionally not used: Neo keeps the CPU
    source weights and repopulates mapped pages when their signature changes.
    """

    def __init__(self, vbar, plan: RegionPlan, tensor_factory, signature_compare=None, *, device=None):
        if plan.total_size <= 0:
            raise ValueError("VBAR region must not be empty")
        self._vbar = vbar
        self.plan = plan
        self._tensor_factory = tensor_factory
        self._signature_compare = signature_compare
        self.device = device
        self._lock = threading.RLock()
        self._closed = False
        self._allocation = None
        self._fault_calls = 0
        self._unpin_calls = 0
        self._prioritize_calls = 0
        self._free_calls = 0
        self._freed_bytes = 0
        self._last_freed = 0
        self._needs_prioritize = False
        if plan.total_size > int(vbar.get_nr_pages()) * VBAR_PAGE_SIZE:
            raise MemoryError("VBAR plan exceeds actual native address range")
        self._allocation = vbar.alloc(plan.total_size)
        if not self._allocation or len(self._allocation) < 3:
            raise MemoryError("VBAR allocation failed")
        self.base_addr = int(self._allocation[1])

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def max_size(self) -> int:
        return self.plan.total_size

    @property
    def vbar(self):
        return self._vbar

    def _check_open(self):
        if self._closed:
            raise RuntimeError("AIMDO VBAR region is closed")

    def _ptr(self, slot: SlotPlacement) -> int:
        return self.base_addr + slot.offset

    def fault(self, slot: SlotPlacement):
        with self._lock:
            self._check_open()
            self._fault_calls += 1
            return self._vbar.fault(self._ptr(slot), slot.size)

    def unpin(self, slot: SlotPlacement):
        with self._lock:
            self._check_open()
            self._unpin_calls += 1
            if self._vbar.unpin(self._ptr(slot), slot.size) is False:
                raise RuntimeError("AIMDO native unpin failed")

    def prioritize(self):
        with self._lock:
            self._check_open()
            self._prioritize_calls += 1
            self._vbar.prioritize()
            self._needs_prioritize = False

    @property
    def needs_prioritize(self) -> bool:
        """True after an explicit reclaim freed pages from this region."""
        return self._needs_prioritize and not self._closed

    def deprioritize(self):
        with self._lock:
            if self._closed:
                return
            self._vbar.deprioritize()

    def free_memory(self, size_bytes: int) -> int:
        with self._lock:
            self._check_open()
            required = max(0, int(size_bytes))
            self._free_calls += 1
            freed = int(self._vbar.free_memory(required))
            if freed < 0:
                raise RuntimeError("AIMDO VBAR free_memory failed")
            self._last_freed = freed
            self._freed_bytes += freed
            if freed > 0:
                self._needs_prioritize = True
            return freed

    @property
    def last_freed(self) -> int:
        return self._last_freed

    def loaded_size(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            return int(self._vbar.loaded_size())

    def get_residency(self):
        with self._lock:
            if self._closed:
                return []
            return list(self._vbar.get_residency())

    def get_nr_pages(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            return int(self._vbar.get_nr_pages())

    def raw_tensor(self, slot: SlotPlacement, part_name: str):
        """Return a writable 1-D uint8 tensor view into a mapped part.

        Callers must have successfully faulted the slot and must not access the
        returned view after the slot is unpinned/evicted or the region closes.
        """
        self._check_open()
        part = slot.part(part_name)
        return self._tensor_factory(self._ptr(slot) + part.offset, part.nbytes)

    def signature_equal(self, left, right) -> bool:
        if left is None or right is None:
            return False
        compare = self._signature_compare
        if compare is not None:
            return bool(compare(left, right))
        if len(left) != len(right):
            return False
        return memoryview(left) == memoryview(right)

    def close(self):
        with self._lock:
            if self._closed:
                return
            # Publish closure only after the native call succeeds. A failed
            # close is retained by the poisoned manager, never retried blindly.
            if self._vbar.close() is False:
                raise RuntimeError("AIMDO native close failed")
            self._closed = True
            self._allocation = None
            self._vbar = None
