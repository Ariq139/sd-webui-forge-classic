"""Small exact CPU cache for native text projections across requests.

Request-local invariants remain authoritative. No graph, device tensor,
parameter, or strong model owner survives a job in this cache.
"""
from collections import OrderedDict
from threading import RLock
from weakref import ref

import torch

MIB = 1024**2
MAX_BYTES = 64 * MIB
MAX_ENTRY = 16 * MIB
MAX_SOURCE = 8 * MIB
KINDS = frozenset(("flux_text_projection", "lumina_text_projection",
                   "wan_text_projection", "qwen21_text_projection",
                   "qwen_text_projection", "chroma_text_projection", "unet_label_projection"))


class PersistentProjections:
    def __init__(self, budget=MAX_BYTES, limit=16):
        self.budget, self.limit = budget, limit
        self.entries = OrderedDict()
        self.bytes = 0
        self.lock = RLock()

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0

    def _drop(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.bytes -= entry[2]

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            value, owners, size = entry
            if any(owner() is None for owner in owners):
                self._drop(key)
                return None
            self.entries.move_to_end(key)
            return value

    def put(self, key, value, owners):
        size = value.numel() * value.element_size()
        if not 0 < size <= min(MAX_ENTRY, self.budget) or self.limit < 1:
            return False
        with self.lock:
            self._drop(key)
            while self.entries and (self.bytes + size > self.budget or len(self.entries) >= self.limit):
                self._drop(next(iter(self.entries)))
            self.entries[key] = (value, owners, size)
            self.bytes += size
        return True


_CACHE = PersistentProjections()


def clear_persistent_invariants():
    _CACHE.clear()


def _dependency_stamp(dependencies, device):
    from backend.operations import ForgeOperations
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.memory.residency.resident_denoiser_graph import model_stamp
    allowed = (torch.nn.Sequential, torch.nn.Linear, ForgeOperations.Linear,
        torch.nn.LayerNorm, ForgeOperations.LayerNorm, torch.nn.RMSNorm, ForgeOperations.RMSNorm,
        torch.nn.SiLU, torch.nn.GELU, torch.nn.Identity)
    stamps, owners = [], []
    for root in dependencies:
        if root is None:
            continue
        attrs = []
        for child in root.modules():
            if type(child) not in allowed and not is_native_mixed_linear(child):
                return None
            if (type(child) in (ForgeOperations.Linear, ForgeOperations.LayerNorm, ForgeOperations.RMSNorm)
                    and getattr(child.forward, "__func__", None) is not type(child)._forge_native_forward):
                return None
            if getattr(child, "input_scale", None) is not None:
                return None
            attrs.append((id(child), tuple((name, getattr(child, name, None)) for name in
                ("in_features", "out_features", "eps", "normalized_shape", "approximate",
                 "inplace", "add", "elementwise_affine", "quant_format", "layout_type", "_full_precision_mm", "parameters_manual_cast"))))
        snapshot = model_stamp(root, device, allow_cpu=True)
        if snapshot is None:
            return None
        stamps.append((snapshot[0], tuple(attrs)))
        owners.extend(snapshot[1])
    return (tuple(stamps), tuple(owners)) if stamps else None


def maybe_persistent_projection(cache, key, module, kind, source, dependencies, geometry, compute):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.args import args, dynamic_args
    from backend.execution.workspace.batch_runtime import batch_guard_active
    if (kind not in KINDS or not single_gpu_flag("experimental_memory_optimizations")
            or batch_guard_active() or key in cache.persistent_attempts
            or len(cache.persistent_attempts) >= 16 or not dependencies
            or type(source) is not torch.Tensor or not source.is_cuda or not source.is_contiguous()
            or source.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not 0 < source.numel() * source.element_size() <= MAX_SOURCE
            or dynamic_args.ref_latents or dynamic_args.context_handler is not None
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return compute()
    from modules.shared import opts
    from backend import memory_management as mm
    if not getattr(opts, "persistent_cond_cache", False) or mm.host_pressure_level():
        clear_persistent_invariants()
        return compute()
    cache.persistent_attempts.add(key)
    snapshot = _dependency_stamp(dependencies, source.device)
    if snapshot is None:
        return compute()
    from backend.sampling.cpu_cache import tensor_key
    from backend.performance.performance_profile import _BOOLEAN_FIELDS, feature_value
    from backend.quantization.layouts.kitchen_compat import installed_release
    from backend.sampling.host_invariants import host_room
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.performance import record_region
    from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
    room, _, _ = host_room(source.numel() * source.element_size())
    if not room:
        return compute()
    precision = (torch.get_float32_matmul_precision(),
        tuple(getattr(torch.backends.cuda.matmul, n, None) for n in
              ("allow_tf32", "allow_fp16_accumulation", "allow_fp16_reduced_precision_reduction",
               "allow_bf16_reduced_precision_reduction")),
        installed_release(), tuple(feature_value(args, n) for n in _BOOLEAN_FIELDS))
    try:
        digest = tensor_key(source, MAX_SOURCE)
        persistent_key = (key[0], id(module), type(module), type(module).forward, kind, source.device,
                          digest, geometry, snapshot[0], precision)
        hash(persistent_key)
    except (MemoryError, RuntimeError) as error:
        if not is_cpu_cache_allocation_failure(error):
            raise
        clear_persistent_invariants()
        return compute()
    except TypeError:
        return compute()
    if digest is None:
        return compute()
    previous = _CACHE.get(persistent_key)
    if previous is not None and cuda_free_bytes(source.device) >= previous.numel() * previous.element_size() + 512 * MIB:
        try:
            with record_region("forge::persistent_projection_hit"):
                return previous.to(source.device, copy=True)
        except torch.cuda.OutOfMemoryError:
            pass
    result = compute()
    if (type(result) is not torch.Tensor or result.device != source.device
            or not result.is_contiguous() or result.requires_grad or result.storage_offset()
            or result.untyped_storage().nbytes() != result.numel() * result.element_size()
            or not 0 < result.numel() * result.element_size() <= MAX_ENTRY):
        return result
    room, _, _ = host_room(result.numel() * result.element_size())
    after = _dependency_stamp(dependencies, source.device) if room else None
    if after is not None and after[0] == snapshot[0]:
        try:
            _CACHE.put(persistent_key, result.detach().to("cpu", copy=True), (ref(module), *snapshot[1]))
        except (MemoryError, RuntimeError) as error:
            if not is_cpu_cache_allocation_failure(error):
                raise
            clear_persistent_invariants()
    return result
