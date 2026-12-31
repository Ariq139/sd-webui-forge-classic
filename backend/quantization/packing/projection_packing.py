"""Bounded, disjoint output views and CPU-only INT8 projection coalescing."""
import torch

MAX_OUTPUT_BYTES = 32 * 1024**2
MAX_PACK_BYTES = 256 * 1024**2


def joined_rows_many(*parts):
    """Recognize contiguous ordered row slices covering one packed allocation."""
    if len(parts) < 2 or any(type(t) is not torch.Tensor or t.ndim != 2 for t in parts):
        return None
    first = parts[0]
    storage = first.untyped_storage()
    offset = 0
    for t in parts:
        if (t.device != first.device or t.dtype != first.dtype or not t.is_contiguous()
                or t.shape[1] != first.shape[1] or not t.numel() or t.storage_offset() != offset
                or t.untyped_storage().data_ptr() != storage.data_ptr()):
            return None
        offset += t.numel()
    if storage.nbytes() != offset * first.element_size():
        return None
    return first.as_strided((sum(t.shape[0] for t in parts), first.shape[1]), (first.shape[1], 1), 0)


def coalesce_rows_many(*parts, max_bytes=None):
    if joined_rows_many(*parts) is not None:
        return parts
    if len(parts) < 2 or any(type(t) is not torch.Tensor or t.ndim != 2 for t in parts):
        return None
    first = parts[0]
    from backend.execution.workspace.compute_capacity import host_compute_capacity
    budget = host_compute_capacity(MAX_PACK_BYTES) if max_bytes is None else max_bytes
    if (first.device.type != "cpu" or first.dtype != torch.int8
            or any(t.device != first.device or t.dtype != first.dtype or t.shape[1] != first.shape[1]
                   or not t.is_contiguous() or t.storage_offset() != 0 or not t.numel() or t.is_pinned()
                   or t.untyped_storage().nbytes() != t.numel() * t.element_size() for t in parts)
            or len({t.untyped_storage().data_ptr() for t in parts}) != len(parts)
            or sum(t.numel() for t in parts) > budget):
        return None
    try:
        return torch.cat(parts, dim=0).split([t.shape[0] for t in parts], dim=0)
    except (MemoryError, RuntimeError) as error:
        from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
        if not is_cpu_cache_allocation_failure(error):
            raise
        return None


def joined_rows(a, b):
    return joined_rows_many(a, b)


def coalesce_rows(a, b):
    return coalesce_rows_many(a, b)


class ProjectionDestinations:
    """One forward group owns disjoint contiguous [M,N] GEMM destinations."""
    def __init__(self, source, widths, budget=MAX_OUTPUT_BYTES):
        self.source = source
        self.widths = dict(widths)
        self.offsets = {}
        self.used = set()
        self.buffer = None
        self.m = source.numel() // source.shape[-1]
        self.total = 0
        for module, width in widths:
            self.offsets[module] = self.total
            self.total += self.m * width
        self.enabled = (len(self.widths) == len(widths) and self.m > 2
                        and all(type(n) is int and n > 0 and n % 16 == 0 for n in self.widths.values())
                        and self.total * source.element_size() <= budget)

    def take(self, module):
        if not self.enabled or module not in self.widths or module in self.used:
            return None
        if self.buffer is None:
            size = self.total * self.source.element_size()
            if self.source.is_cuda and torch.cuda.mem_get_info(self.source.device)[0] < size + 384 * 1024**2:
                self.enabled = False
                return None
            try:
                self.buffer = self.source.new_empty(self.total)
            except torch.cuda.OutOfMemoryError as error:
                from backend.memory.recovery.memory_errors import is_device_allocation_oom
                if not is_device_allocation_oom(error, self.source.device):
                    raise
                self.enabled = False
                return None
        self.used.add(module)
        n = self.widths[module]
        start = self.offsets[module]
        return self.buffer[start:start + self.m * n].view(self.m, n)
