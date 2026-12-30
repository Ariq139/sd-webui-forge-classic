"""Bounded CPU persistence for exact, native txt2img denoiser invariants."""
from collections import OrderedDict
from hashlib import sha256
from weakref import WeakKeyDictionary

import torch

MIB = 1024**2


def tensor_key(value, max_bytes=32 * MIB):
    if (type(value) is not torch.Tensor or value.layout != torch.strided
            or value.numel() * value.element_size() > max_bytes):
        return None
    # Include dtype and geometry, not only the payload. BF16 is hashed as bytes.
    raw = value.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
    # hashlib consumes the contiguous buffer directly; avoid a second
    # full host payload allocation while retaining the exact digest.
    return (value.dtype, tuple(value.shape), sha256(raw).digest())


class CpuOutputCache:
    def __init__(self, max_bytes, max_entries):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries = OrderedDict()
        self.used = 0

    def clear(self):
        self.entries.clear()
        self.used = 0

    def get(self, key, device):
        entry = self.entries.get(key)
        if entry is None:
            return None
        self.entries.move_to_end(key)
        return tuple(v.to(device=device, copy=True) for v in entry)

    def put(self, key, values):
        size = sum(v.numel() * v.element_size() for v in values)
        if size <= 0 or size > self.max_bytes or self.max_entries < 1:
            return
        old = self.entries.pop(key, None)
        if old is not None:
            self.used -= sum(v.numel() * v.element_size() for v in old)
        while self.entries and (self.used + size > self.max_bytes or len(self.entries) >= self.max_entries):
            _, old = self.entries.popitem(last=False)
            self.used -= sum(v.numel() * v.element_size() for v in old)
        self.entries[key] = tuple(v.detach().to("cpu", copy=True).contiguous() for v in values)
        self.used += size


_CACHES = WeakKeyDictionary()


def clear_persistent_krea_outputs(model=None):
    if model is None:
        _CACHES.clear()
    else:
        _CACHES.pop(model, None)


def _weight_stamp(dependencies):
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.memory.residency.resident_denoiser_graph import tensor_stamp
    if not cache_dependencies_safe(*dependencies):
        return None
    result = []
    for root in dependencies:
        for module in root.modules():
            if (getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
                    or getattr(module, "forge_force_cast_weights", False)):
                return None
        for name, value in (*root.named_parameters(), *root.named_buffers()):
            if type(value) is QuantizedTensor:
                p = value._params
                if (value._layout_cls != "TensorWiseINT8Layout" or type(p) is not TensorWiseINT8Layout.Params
                        or not p.is_weight or p.transposed or getattr(p, "tiled", False)):
                    return None
                raw, scale = tensor_stamp(value._qdata, storage=True), tensor_stamp(p.scale, storage=True)
                if raw is None or scale is None:
                    return None
                stamp = (raw, scale, p.orig_dtype, tuple(p.orig_shape), p.convrot, p.convrot_groupsize)
            else:
                stamp = tensor_stamp(value, storage=True)
                if stamp is None:
                    return None
            result.append((id(root), name, stamp))
    return tuple(result)


def persistent_outputs(model, kind, source, options, dependencies, compute, *, geometry=()):
    from backend.model_specific.krea.krea_txt2img import current_text_sampling, experiment
    from backend import memory_management as mm
    from backend.performance import record_region
    from backend.args import args
    from modules.shared import opts
    state = current_text_sampling()
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active
    if batch_guard_active() or state is None or state.model is not model or (kind == "modulation" and not experiment("krea_txt2img_modulation_cache")):
        return compute()
    # Modulation inputs generally vary every step. Bound futile D2H hashes
    # per sampler, while allowing the next generation to reuse learned entries.
    if kind == "modulation" and state.modulation_misses >= 4:
        return compute()
    if (not state.immutable()
            or not opts.persistent_cond_cache or mm.host_pressure_level() != 0
            or not source.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(source.device.type)
            or not isinstance(options, dict)
            or options.keys() - {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices", "sampling_sigmas"}):
        if state is not None and (not state.immutable() or not opts.persistent_cond_cache or mm.host_pressure_level() != 0):
            clear_persistent_krea_outputs(model)
        return compute()
    # Stamp exact storage and versions; a placement change may conservatively
    # miss. Never infer identity from a filename or nominal schedule.
    weights = _weight_stamp(dependencies)
    if weights is None:
        clear_persistent_krea_outputs(model)
        return compute()
    from backend.text_processing.krea_text_cache import _cache_allocation_failure
    try:
        key_input = tensor_key(source)
    except (MemoryError, RuntimeError) as error:
        if not _cache_allocation_failure(error):
            raise
        clear_persistent_krea_outputs(model)
        key_input = None
    if key_input is None:
        return compute()
    precision = (torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32),
                 bool(args.experimental_performance), bool(getattr(args, "krea_txt2img_bounded_swiglu", False)),
                 bool(getattr(args, "native_int8_mlp_activation", False)),
                 bool(getattr(args, "shared_activation_quantization", False)),
                 bool(getattr(args, "krea_fit_text_fusion", False)),
                 bool(getattr(args, "krea_comfy_memory", False)))
    namespace = (state.revision, source.device, precision)
    current = _CACHES.get(model)
    if current is None or current[0] != namespace:
        # Global bound, even if extensions retain old model objects.
        _CACHES.clear()
        current = (namespace, CpuOutputCache(48 * MIB, 16), CpuOutputCache(16 * MIB, 128))
        _CACHES[model] = current
    cache = current[1 if kind == "text" else 2]
    key = (weights, key_input, geometry)

    def observe(hit):
        if kind == "text":
            state.fusion_observed = hit if state.fusion_observed is None else state.fusion_observed and hit
        elif kind == "modulation":
            state.modulation_misses = 0 if hit else state.modulation_misses + 1

    if key in cache.entries:
        try:
            with record_region("forge::krea_persistent_" + kind + "_hit"):
                cached = cache.get(key, source.device)
            observe(True)
            return cached
        except (MemoryError, RuntimeError) as error:
            if not _cache_allocation_failure(error):
                raise
            cache.clear()
        mm.soft_empty_cache(force=True)
    observe(False)
    result = compute()
    if (mm.host_pressure_level() == 0 and all(type(v) is torch.Tensor for v in result)
            and _weight_stamp(dependencies) == weights):
        try:
            cache.put(key, result)
        except (MemoryError, RuntimeError) as error:
            if not _cache_allocation_failure(error):
                raise
            cache.clear()
    return result
