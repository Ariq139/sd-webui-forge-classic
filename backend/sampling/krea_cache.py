"""Sampling-scoped cache for Krea's prompt-only text-fusion layers."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from weakref import WeakSet

import torch

from backend.performance import record_region
from backend.sampling.invariant_cache import cache_dependencies_safe


_MAX_CACHE_BYTES = 16 * 1024 * 1024
_CACHE = ContextVar("forge_krea_text_fusion_cache", default=None)
_CONDITION_KEY = ContextVar("forge_krea_text_fusion_condition", default=None)
_MODEL_REVISION = ContextVar("forge_krea_text_fusion_revision", default=None)


class _SamplingCache:
    def __init__(self, namespace, max_bytes):
        self.namespace = namespace
        self.max_bytes = max_bytes
        self.bytes_used = 0
        self.entries = OrderedDict()
        self.position_embedders = WeakSet()

    def get(self, key):
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, value):
        if not isinstance(value, torch.Tensor) or value.device.type == "meta":
            return
        size = value.untyped_storage().nbytes()
        if (size <= 0 or size > self.max_bytes
                or (value.is_cuda and torch.cuda.mem_get_info(value.device)[0] < 256 * 1024**2 + size)):
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.bytes_used -= previous.untyped_storage().nbytes()
        while self.entries and self.bytes_used + size > self.max_bytes:
            _, evicted = self.entries.popitem(last=False)
            self.bytes_used -= evicted.untyped_storage().nbytes()
        self.entries[key] = value
        self.bytes_used += size

    def clear(self):
        self.entries.clear()
        self.bytes_used = 0


@contextmanager
def sampling_krea_cache_scope(namespace, max_bytes=_MAX_CACHE_BYTES, position_embedder=None):
    """Keep cached prompt features alive only for one sampler invocation."""
    current = _CACHE.get()
    if current is not None:
        if position_embedder is not None:
            current.position_embedders.add(position_embedder)
        yield current
        return

    cache = _SamplingCache(namespace, max_bytes)
    if position_embedder is not None:
        cache.position_embedders.add(position_embedder)
    token = _CACHE.set(cache)
    try:
        yield cache
    finally:
        cache.clear()
        try:
            if cache.position_embedders:
                from backend.nn.krea import clear_krea_position_cache

                for embedder in tuple(cache.position_embedders):
                    clear_krea_position_cache(embedder)
        finally:
            _CACHE.reset(token)


@contextmanager
def krea_text_fusion_condition(key):
    token = _CONDITION_KEY.set(key)
    try:
        yield
    finally:
        _CONDITION_KEY.reset(token)


@contextmanager
def krea_text_fusion_revision(revision):
    token = _MODEL_REVISION.set(revision)
    try:
        yield
    finally:
        _MODEL_REVISION.reset(token)


def clear_current_krea_cache():
    cache = _CACHE.get()
    if cache is not None:
        cache.clear()


def persistent_text_candidate():
    return _CACHE.get() is not None and _CONDITION_KEY.get() is not None


def _safe_transformer_options(options):
    if not isinstance(options, dict):
        return False
    # These fields describe the current sampler grouping. Krea's text fusion
    # does not use them. Any other field may carry an extension or attention
    # override that changes the result, so cache conservatively bypasses it.
    allowed = {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices", "sampling_sigmas"}
    return options.keys() <= allowed


def cached_krea_text_features(module, context, transformer_options, compute, *, dependencies=()):
    """Return cached Krea text features when the semantic conditioning key is stable."""
    # Sampling-local hits do not predict a hit on the next fresh load.
    # Persistent text output lookup records cross-sampler feedback instead.

    cache = _CACHE.get()
    condition_key = _CONDITION_KEY.get()
    if cache is not None:
        from modules.generation.conditioning.lora_schedule import blocks_parallel
        if blocks_parallel():
            return compute()
    if (cache is None or condition_key is None or not isinstance(context, torch.Tensor)
            or torch.is_grad_enabled() or module.training or not _safe_transformer_options(transformer_options)):
        return compute()
    if (module._forward_hooks or module._forward_pre_hooks or torch.is_autocast_enabled(context.device.type)
            or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
            or not cache_dependencies_safe(*dependencies)):
        cache.clear()
        return compute()

    try:
        version = context._version
    except RuntimeError:  # inference tensors do not expose a version counter
        version = None

    key = (
        cache.namespace,
        _MODEL_REVISION.get(),
        id(module),
        condition_key,
        context.device.type,
        context.device.index,
        context.dtype,
        tuple(context.shape),
        tuple(context.stride()),
        version,
    )
    try:
        hash(key)
    except TypeError:
        return compute()

    # Only an already admitted immutable native Krea request may use the
    # shared tier. Other callers keep the separate existing text cache.
    from backend.single_gpu_fastpaths import single_gpu_flag
    if single_gpu_flag("experimental_memory_optimizations") and context.is_cuda:
        from backend.model_specific.krea.krea_txt2img import current_text_sampling
        from backend.sampling.invariant_cache import cached_invariant, invariants_enabled
        state = current_text_sampling()
        if (state is not None and state.model is module and state.immutable()
                and invariants_enabled(module, context, transformer_options)):
            return cached_invariant(module, "krea_text_features", context, transformer_options, compute,
                                    bounded = True, geometry=(cache.namespace, _MODEL_REVISION.get()),
                                    dependencies = dependencies)
    cached = cache.get(key)
    if cached is not None:
        with record_region("forge::krea_text_fusion_cache_hit"):
            return cached

    output = compute()
    cache.put(key, output)
    return output
