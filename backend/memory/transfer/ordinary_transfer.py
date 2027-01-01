"""Request-owned ordinary transfer storage with completion-event retirement."""
from contextlib import contextmanager

import torch

from backend.staging_buffer_pool import StagingBufferPool
from backend.transfer_ownership import (
    query_owned, synchronize_owned, record_owned, transfer_scope, active_transfer_owners,
    defer_transfer_owner, forget_transfer_owner,
)
from backend.memory_errors import is_device_allocation_oom


class OrdinaryTransferPool:
    def __init__(self, budget=32 * 1024**2):
        self.pool = StagingBufferPool(budget)
        self.pending = []
        self.borrowed_bytes = 0

    @property
    def charged(self):
        return self.borrowed_bytes + sum(size for _, _, _, size in self.pending)

    def retire(self, values, sources, event):
        from backend.transfer_arena import owned_storage_bytes
        size = owned_storage_bytes(values)
        self.pending.append((values, sources, event, size))
        defer_transfer_owner(self)

    def reap(self, budget, *, reuse=True):
        remaining, completed = [], []
        for item in self.pending:
            (completed if query_owned(item[2], self, "Ordinary transfer completion query") else remaining).append(item)
        self.pending = remaining
        if not remaining:
            forget_transfer_owner(self)
        available = max(0, budget - self.charged)
        self.pool.trim(available)
        if reuse:
            for values, _, _, _ in completed:
                from backend.transfer_arena import arena_enabled
                self.pool.offer(values, available, allow_arena=arena_enabled(values))

    def release_idle(self):
        self.reap(0, reuse=False)
        self.pool.clear()

    def close(self):
        # Do not drop CPU copy owners before their transfer has finished.
        for _, _, event, _ in self.pending:
            synchronize_owned(event, self, "Ordinary transfer drain")
        self.pending.clear()
        forget_transfer_owner(self)
        self.pool.clear()

    @contextmanager
    def borrow(self, parts, device, budget, free):
        # Never lend a second optional allocation through a reentrant
        # caller while the first consumer owns its storage.
        if self.borrowed_bytes:
            yield None
            return
        lease = []

        def cleanup(completed):
            if not lease:
                return
            values, owners, stream = lease
            owner = (self, values, owners, stream)
            try:
                event = record_owned(stream, owner, "Ordinary transfer completion recording")
                try:
                    self.retire(values, owners, event)
                except BaseException:
                    synchronize_owned(event, owner, "Ordinary transfer retirement")
                    raise
            finally:
                self.borrowed_bytes = 0

        with transfer_scope((self, parts, lease), cleanup) as admitted:
            if not admitted:
                yield None
                return
            budget = min(self.pool.budget, budget)
            self.reap(budget)
            if (not parts or len(self.pending) >= 16
                    or any(type(t) is not torch.Tensor or t.device.type != "cpu"
                           or not t.is_contiguous() or not t.numel() for t in parts)):
                yield None
                return
            from backend.transfer_arena import transfer_size, allocate_parts
            size = transfer_size(parts)
            if size + self.charged > budget:
                yield None
                return
            values = self.pool.take(parts, device, max_bytes=size)
            if values is None:
                self.pool.trim(budget - self.charged - size)
                from backend.single_gpu_fastpaths import single_gpu_flag
                if single_gpu_flag("experimental_memory_optimizations"):
                    from backend.physical_vram import cuda_free_bytes
                    free = min(free, cuda_free_bytes(device))
                if free < size + 384 * 1024**2:
                    yield None
                    return
                try:
                    values = allocate_parts(parts, device)
                except torch.OutOfMemoryError as error:
                    if not is_device_allocation_oom(error, device):
                        raise
                    self.pool.clear()
                    values = None
                if values is None:
                    yield None
                    return
            stream = torch.cuda.current_stream(device)
            owners = tuple(t.detach() for t in parts)
            lease.extend((values, owners, stream))
            self.borrowed_bytes = size
            for dst, source in zip(values, owners):
                dst.record_stream(stream)
                dst.copy_(source, non_blocking=True)
            yield values


def ordinary_pool(device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.prefetch_runtime import current_prefetch_session
    from backend.weight_prefetch import prefetch_active
    if (device.type != "cuda" or not single_gpu_flag("remaining_experiments")
            or not single_gpu_flag("reuse_prefetch_buffers") or prefetch_active() or active_transfer_owners()
            or torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling()):
        return None
    session = current_prefetch_session()
    if session is None or session.stage_pools:
        return None
    # Avoid charging an idle prefetch pool and a second transfer pool.
    session.release_weight_idle()
    if session.ordinary is None:
        session.ordinary = OrdinaryTransferPool()
    return session.ordinary


def try_pooled_dense_linear(layer, x, *, allow_lora=False):
    from backend import memory_management
    from backend.operations import ForgeOperations, _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, aimdo_mapping_active, weights_manual_cast
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if type(x) is not torch.Tensor or aimdo_mapping_active(layer, x.device, x.dtype):
        return None
    w, b = layer.weight, layer.bias
    if (type(layer) is not ForgeOperations.Linear
            or getattr(layer.forward, "__func__", None) is not ForgeOperations.Linear._forge_native_forward
            or not layer.parameters_manual_cast or type(x) is not torch.Tensor or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or type(w) is not torch.nn.Parameter or w.device.type != "cpu"
            or w.dtype != x.dtype or w.ndim != 2 or not w.is_contiguous()
            or b is not None and (type(b) is not torch.nn.Parameter or b.dtype != x.dtype
                                 or b.device.type != "cpu" and b.device != x.device or not b.is_contiguous())
            or (layer.weight_function and not allow_lora) or layer.bias_function or getattr(layer, "weight_scale", None) is not None
            or getattr(layer, "forge_force_cast_weights", False)
            or torch.is_grad_enabled() or torch.is_autocast_enabled(x.device.type)
            or torch.nn.functional.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST or not cache_dependencies_safe(layer)):
        return None
    pool = ordinary_pool(x.device)
    if pool is None:
        return None
    offloaded_bias = b is not None and b.device.type == "cpu"
    parts = (w.detach(), b.detach()) if offloaded_bias else (w.detach(),)
    from backend.prefetch_runtime import transfer_budget_with_activations
    budget = transfer_budget_with_activations(pool.pool.budget, consumer="ordinary")
    with pool.borrow(parts, x.device, budget, memory_management.get_free_memory(x.device)) as values:
        if values is None:
            return None
        return _NATIVE_TORCH_LINEAR(x, values[0], values[1] if offloaded_bias else b)
