"""Exact CPU tier for audited sampling invariants; no allocator hooks."""
import torch
from backend.memory.transfer.transfer_ownership import query_owned, synchronize_owned

MIB = 1024**2
MAX_HOST_BYTES = 128 * MIB
MAX_STAGE_BYTES = 16 * MIB
KINDS = {"anima_cross_kv": (0, 2), "qwen21_prefix_block": (2, 3),
         "wan_text_kv": (0, 2), "wan_i2v_text_kv": (0, 2),
         "wan_vision_kv": (0, 2), "unet_cross_kv": (0, 2)}
# These are existing audited text-only projections, not joint image K/V.
SINGLE = frozenset({"flux_text_projection", "flux_guidance_projection",
                    "flux_pooled_projection", "lumina_text_projection",
                    "lumina_context_refiner", "wan_text_projection", "wan_vision_projection",
                    "qwen21_text_projection", "qwen_text_projection",
                    "chroma_text_projection", "moss_text_features", "krea_text_features",
                    "pid_text_projection", "unet_label_projection"})


def payload(key, value, device):
    if type(key) is not tuple or len(key) != 10 or type(key[3]) is not str:
        return None
    single = key[3] in SINGLE
    if single:
        if type(value) is not torch.Tensor:
            return None
        value = (value,)
    spec = (0, 1) if single else KINDS.get(key[3])
    if spec is None or type(value) is not tuple:
        return None
    offset, count = spec
    if len(value) != offset + count:
        return None
    tensors = value[offset:]
    if any(type(t) is not torch.Tensor or t.device != device or t.requires_grad
           or t.layout != torch.strided or not t.is_contiguous() or t.storage_offset()
           or t.dtype not in (torch.float16, torch.bfloat16, torch.float32)
           or not t.numel() or t.numel() * t.element_size() != t.untyped_storage().nbytes()
           for t in tensors):
        return None
    if len({t.untyped_storage().data_ptr() for t in tensors}) != count:
        return None
    return value[:offset], tensors, single


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def restore_allowed(size, free, capacity, charged, margin):
    return (0 < size <= MAX_STAGE_BYTES and size <= capacity - charged
            and free >= size + max(512 * MIB, margin))


class HostEntry:
    def __init__(self, metadata, tensors, device, single=False):
        self.metadata, self.tensors, self.device = metadata, tensors, device
        self.single = single
        self.bytes = tensor_bytes(tensors)

    def rebuild(self, values):
        return values[0] if self.single else (*self.metadata, *values)


def enabled(device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    return (device.type == "cuda" and single_gpu_flag("experimental_memory_optimizations")
            and not batch_guard_active() and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())


def host_room(size):
    import psutil
    from backend import memory_management as mm
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
    memory = psutil.virtual_memory()
    commit = windows_commit_headroom()
    free = min(memory.available, commit) if commit is not None else memory.available
    reserve = max(3 * 1024**3, memory.total // 5)
    return not mm.host_pressure_level() and free >= size + reserve, free, reserve


class HostInvariantTier:
    def __init__(self, capacity):
        self.capacity = min(MAX_HOST_BYTES, max(0, int(capacity)))
        self.entries = {}
        self.bytes = 0
        self.pending = None
        self.pending_consumed = False
        self.stream = None
        self.failed = set()

    @property
    def staged_bytes(self):
        return self.pending[1].bytes if self.pending is not None else 0

    def _retire_consumed(self):
        if self.pending_consumed and self.pending is not None and query_owned(self.pending[3], self, "Host invariant restore completion"):
            self.pending = None
            self.pending_consumed = False

    def drop_pending(self):
        if self.pending is not None:
            synchronize_owned(self.pending[3], self, "Host invariant restore drain")
            self.pending = None
        self.pending_consumed = False

    def drop(self, key):
        if self.pending is not None and self.pending[0] == key:
            self.drop_pending()
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.bytes -= entry.bytes

    def clear(self):
        self.drop_pending()
        self.entries.clear()
        self.failed.clear()
        self.bytes = 0
        self.stream = None

    def trim_pressure(self):
        if self.bytes:
            from backend import memory_management as mm
            if mm.host_pressure_level():
                self.clear()

    def store(self, key, value, device):
        if not enabled(device) or key in self.entries or key in self.failed:
            return False
        parts = payload(key, value, device)
        if parts is None:
            return False
        metadata, tensors, single = parts
        size = tensor_bytes(tensors)
        if not 0 < size <= min(MAX_STAGE_BYTES, self.capacity - self.bytes):
            return False
        room, free, reserve = host_room(size)
        if not room:
            return False
        from backend import memory_management as mm
        from backend.memory.transfer.host_tile_ring import ring_admitted, retained_host_ring_bytes, track_host_ring
        pin = (mm.PINNING_ENABLED and not mm.PINNING_SUSPENDED
               and ring_admitted(size, mm.TOTAL_PINNED_MEMORY, retained_host_ring_bytes(),
                                 mm.MAX_PINNED_MEMORY, free, reserve, 0))

        def copy(pin_memory):
            values = []
            for tensor in tensors:
                host = torch.empty_like(tensor, device="cpu", pin_memory=pin_memory)
                host.copy_(tensor, non_blocking=False)
                values.append(host)
            return HostEntry(metadata, tuple(values), device, single)

        # Blocking D2H keeps source ownership simple. Retry pageable
        # allocation only on an actual allocation failure.
        entry = None
        for pinned in ((True, False) if pin else (False,)):
            try:
                if pinned:
                    # Share the admission lock with other host registrations.
                    with mm._PIN_LOCK:
                        room, free, reserve = host_room(size)
                        if (not room or not mm.PINNING_ENABLED or mm.PINNING_SUSPENDED
                                or not ring_admitted(size, mm.TOTAL_PINNED_MEMORY, retained_host_ring_bytes(),
                                                     mm.MAX_PINNED_MEMORY, free, reserve, 0)):
                            continue
                        entry = copy(True)
                        track_host_ring(entry)
                else:
                    room, _, _ = host_room(size)
                    if not room:
                        break
                    entry = copy(False)
                break
            except (MemoryError, torch.OutOfMemoryError):
                pass
            except RuntimeError as error:
                if not mm.is_oom(error):
                    raise
        if entry is None:
            self.failed.add(key)
            return False
        self.entries[key] = entry
        self.bytes += entry.bytes
        return True

    def _admitted(self, entry, device, gpu_bytes, margin):
        if entry.device != device or not enabled(device):
            return False
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
        from backend.quantization.layouts.activation_quantization import retained_activation_bytes
        from backend.memory.pressure.physical_vram import cuda_free_bytes
        return restore_allowed(entry.bytes, cuda_free_bytes(device), request_workspace_cap(),
                               retained_transfer_bytes() + retained_activation_bytes() + gpu_bytes, margin)

    def available(self, key, device, gpu_bytes, margin):
        entry = self.entries.get(key)
        if entry is None or entry.device != device or not enabled(device):
            return False
        if self.pending is not None and self.pending[0] == key:
            return not self.pending_consumed
        return self._admitted(entry, device, gpu_bytes + self.staged_bytes, margin)

    def stage(self, key, device, gpu_bytes, margin):
        if not enabled(device):
            return False
        self.trim_pressure()
        self._retire_consumed()
        if self.pending is not None:
            if self.pending[0] == key:
                return self.pending[1].device == device and not self.pending_consumed
            # A changed condition may leave a speculative restore unused.
            # Retire it before admitting a new one; never accumulate copies.
            if not query_owned(self.pending[3], self, "Host invariant restore completion"):
                return False
            self.pending = None
            self.pending_consumed = False
        entry = self.entries.get(key)
        if (entry is None or not all(t.is_pinned() for t in entry.tensors)
                or not self._admitted(entry, device, gpu_bytes, margin)):
            return False
        values = []
        try:
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self.stream):
                for tensor in entry.tensors:
                    values.append(tensor.to(device, non_blocking=True))
                event = torch.cuda.Event()
                event.record(self.stream)
            self.pending = (key, entry, tuple(values), event)
            self.pending_consumed = False
        except (torch.OutOfMemoryError, MemoryError):
            if self.stream is not None:
                synchronize_owned(self.stream, (self, entry, values), "Host invariant failed restore")
            return False
        except BaseException:
            if self.stream is not None:
                synchronize_owned(self.stream, (self, entry, values), "Host invariant failed restore")
            raise
        return True

    def take(self, key, device, gpu_bytes, margin=0):
        if not enabled(device):
            return None
        self.trim_pressure()
        self._retire_consumed()
        entry = self.entries.get(key)
        if entry is None or entry.device != device:
            return None
        if self.pending is not None and self.pending[0] == key:
            if self.pending_consumed:
                return None
            _, owner, values, event = self.pending
            current = torch.cuda.current_stream(device)
            current.wait_event(event)
            for value in values:
                value.record_stream(current)
            # The consumer stream owns the destination. Keep the pinned
            # source and its charge until the H2D event actually completes;
            # do not block the CPU merely to transfer ownership.
            self.pending_consumed = True
            self._retire_consumed()
            return owner.rebuild(values)
        if not self._admitted(entry, device, gpu_bytes + self.staged_bytes, margin):
            return None
        try:
            values = tuple(t.to(device, non_blocking=False) for t in entry.tensors)
        except (torch.OutOfMemoryError, MemoryError):
            return None
        return entry.rebuild(values)
