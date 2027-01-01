"""Opt-in, sampling-scoped storage for immutable single-GPU features."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from backend.performance import record_region

_CACHE = ContextVar("forge_invariant_cache", default=None)
_REVISION = ContextVar("forge_invariant_revision", default=None)
_CONDITION = ContextVar("forge_invariant_condition", default=None)
_SAFE_OPTIONS = frozenset({"cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices", "sampling_sigmas"})


def _bytes(value, seen=None):
    if isinstance(value, torch.Tensor):
        if value.device.type == "meta":
            return 0
        storage = value.untyped_storage()
        size = storage.nbytes()
        if not size:
            return 0
        # Deduplicate only ordinary backing storage within one cache entry.
        # Separate entries and opaque tensor subclasses remain conservative.
        if seen is not None and type(value) in (torch.Tensor, torch.nn.Parameter):
            key = (value.device, storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
        return size
    if isinstance(value, tuple):
        if seen is None:
            seen = set()
        return sum(_bytes(item, seen) for item in value)
    return 0


def _entry_devices(value):
    """Inspect nested tensor payloads, including tuples with leading metadata."""
    if isinstance(value, torch.Tensor):
        return {value.device}
    if type(value) is tuple:
        return set().union(*(_entry_devices(item) for item in value))
    return set()


def _shared_entry_limit(local_limit, capacity, transfer, activation):
    # Staged host restores are counted by put's final admission, not again here.
    return min(local_limit, max(0, capacity - transfer - activation))


class InvariantCache:
    def __init__(self, max_bytes, *, adapter_reserve=0, adaptive_adapters=False):
        self.max_bytes = max(0, int(max_bytes))
        self.adaptive_adapters = bool(adaptive_adapters)
        self.adapter_reserve = min(self.max_bytes, max(0, int(adapter_reserve)))
        self.bytes_used = 0
        self.adapter_bytes = 0
        self.entries = {}
        self.sources = {}
        self.complex_declined = set()
        self.persistent_attempts = set()
        self.revision = None
        self.adapter_hits = self.adapter_misses = self.adapter_bypasses = 0
        self.peak_adapter_bytes = 0
        self.adapter_limit = None
        self.adapter_reclaims = 0
        self.host_tier = None
        self.invariant_limit = None

    def put(self, key, value, *, adapter=False):
        size = _bytes(value)
        # Admission rather than LRU eviction avoids thrashing when all layers
        # are visited in the same order on each denoising evaluation.
        if key in self.entries or not size or (not adapter and self.host_tier is not None and key in self.host_tier.entries):
            return False
        if not adapter and self.bytes_used - self.adapter_bytes + size > min(
                self.max_bytes - self.adapter_reserve,
                self.invariant_limit if self.invariant_limit is not None else self.max_bytes):
            return False
        from backend.single_gpu_fastpaths import single_gpu_flag
        shared = bool(single_gpu_flag("experimental_memory_optimizations"))
        sample = value[0] if isinstance(value, tuple) and value else value
        device = sample.device if isinstance(sample, torch.Tensor) and sample.is_cuda else None
        limit = self.max_bytes
        if shared:
            devices = _entry_devices(value)
            cuda_devices = {d for d in devices if d.type == "cuda"}
            if cuda_devices:
                if len(devices) != 1:
                    return False
                device = next(iter(cuda_devices))
        if device is not None and shared:
            from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
            from backend.quantization.layouts.activation_quantization import retained_activation_bytes
            from backend.execution.workspace.batch_runtime import batch_guard_active, batch_optional_allowance
            from backend.memory.pressure.physical_vram import cuda_free_bytes
            capacity = request_workspace_cap()
            if self.adaptive_adapters:
                limit = capacity if adapter else self.adapter_bytes + self.max_bytes - self.adapter_reserve
            limit = _shared_entry_limit(limit, capacity, retained_transfer_bytes(), retained_activation_bytes())
            if (batch_guard_active() and batch_optional_allowance(device, size) < size
                    or cuda_free_bytes(device) < (384 if adapter else 256) * 1024**2 + size):
                return False
        elif device is not None:
            # A bigger adapter cache borrows from the existing request
            # workspace, not from the model placement/activation reserve.
            if self.adaptive_adapters:
                from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
                from backend.quantization.layouts.activation_quantization import retained_activation_bytes
                from backend.execution.workspace.batch_runtime import batch_guard_active, batch_optional_allowance
                capacity = request_workspace_cap()
                available = max(0, capacity - retained_transfer_bytes() - retained_activation_bytes() - self.staged_bytes)
                limit = min(available, capacity if adapter else self.adapter_bytes + self.max_bytes - self.adapter_reserve)
                if batch_guard_active() and batch_optional_allowance(sample.device, size) < size:
                    return False
            free, _ = torch.cuda.mem_get_info(sample.device)
            if free < (384 if adapter else 256) * 1024 * 1024 + size:
                return False
        if (self.bytes_used + self.staged_bytes + size > limit
                or adapter and self.adapter_limit is not None and self.adapter_bytes + size > self.adapter_limit):
            return False
        self.entries[key] = value
        self.bytes_used += size
        if adapter:
            self.adapter_bytes += size
            self.peak_adapter_bytes = max(self.peak_adapter_bytes, self.adapter_bytes)
        return True

    @property
    def staged_bytes(self):
        return self.host_tier.staged_bytes if self.host_tier is not None else 0

    def store_host(self, key, value, device):
        from backend.sampling.host_invariants import enabled, payload, HostInvariantTier, KINDS, SINGLE
        if (type(key) is not tuple or len(key) != 10 or type(key[3]) is not str
                or key[3] not in KINDS and key[3] not in SINGLE
                or not enabled(device) or payload(key, value, device) is None):
            return False
        if self.host_tier is None:
            self.host_tier = HostInvariantTier(self.max_bytes - self.adapter_reserve)
        return self.host_tier.store(key, value, device)

    def host_margin(self):
        from backend.memory.transfer.weight_prefetch import active_weight_prefetch
        active = active_weight_prefetch()
        return active.activation_memory_margin if active is not None else 0

    def get_tiered(self, key, device):
        value = self.entries.get(key)
        if value is not None or self.host_tier is None:
            return value
        if key not in self.host_tier.entries:
            return None
        with record_region("forge::invariant_host_restore"):
            return self.host_tier.take(key, device, self.bytes_used, self.host_margin())

    def reclaim_invariants(self, required, device, *, demote=True):
        """Yield request-local optional GPU outputs, not canonical weights."""
        from backend.sampling.host_invariants import enabled
        if required <= 0 or not enabled(device):
            return 0

        def tensors(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, tuple):
                for item in value:
                    yield from tensors(item)

        released = 0
        for key in reversed(tuple(self.entries)):
            if type(key) is not tuple or len(key) != 10 or key[0] != self.revision or type(key[3]) is not str:
                continue
            value = self.entries[key]
            parts = tuple(tensors(value))
            if (not parts or key[3] == "assembled_conditioning"
                    or any(t.device != device or t.storage_offset()
                           or t.numel() * t.element_size() != t.untyped_storage().nbytes() for t in parts)
                    or len({t.untyped_storage().data_ptr() for t in parts}) != len(parts)):
                continue
            if demote:
                self.store_host(key, value, device)
            del parts
            self.entries.pop(key)
            size = _bytes(value)
            self.bytes_used -= size
            released += size
            del value
            if released >= required:
                break
        if released:
            self.invariant_limit = self.bytes_used - self.adapter_bytes
        return released

    def reclaim_adapters(self, required):
        """Yield cache storage to an eligible base transfer; do not thrash."""
        if not self.adaptive_adapters or required <= 0 or required > self.adapter_bytes:
            return 0
        released = 0
        # Reverse admission order protects the earliest stable cache entries.
        for key in reversed(tuple(self.entries)):
            if not isinstance(key, tuple) or not key or key[0] != "adapter":
                continue
            value = self.entries.pop(key)
            size = _bytes(value)
            self.adapter_bytes -= size
            self.bytes_used -= size
            released += size
            # Other device/dtype revisions can still refer to this source.
            if not any(isinstance(k, tuple) and len(k) > 1 and k[0] == "adapter" and k[1] == key[1]
                       for k in self.entries):
                self.sources.pop(key[1], None)
            if released >= required:
                break
        if released:
            self.adapter_limit = self.adapter_bytes
            self.adapter_reclaims += 1
        return released

    def clear(self):
        if self.host_tier is not None:
            self.host_tier.clear()
        self.invariant_limit = None
        self.entries.clear()
        self.sources.clear()
        self.complex_declined.clear()
        self.persistent_attempts.clear()
        self.bytes_used = 0
        self.adapter_bytes = 0


@contextmanager
def sampling_invariant_scope(max_bytes, *, adapter_reserve=0, adaptive_adapters=False):
    cache = InvariantCache(max_bytes, adapter_reserve=adapter_reserve,
                           adaptive_adapters = adaptive_adapters) if max_bytes > 0 else None
    token = _CACHE.set(cache)
    try:
        yield cache
    finally:
        try:
            if cache is not None:
                if cache.adaptive_adapters and (cache.adapter_hits or cache.adapter_misses or cache.adapter_bypasses):
                    print(f"LoRA sampling cache: {cache.adapter_hits} hits, {cache.adapter_misses} misses, "
                          f"{cache.adapter_bypasses} unversioned bypasses, "
                          f"{cache.peak_adapter_bytes / 1024**2:.1f} MiB peak retained, "
                          f"{cache.adapter_reclaims} transfer-priority reclaims", flush=True)
                cache.clear()
        finally:
            # A failed event drain is fatal to this call, not ownership of
            # the next generation's request-local cache.
            _CACHE.reset(token)


@contextmanager
def invariant_revision(revision):
    cache = _CACHE.get()
    if cache is not None and cache.revision != revision:
        cache.clear()
        cache.revision = revision
    token = _REVISION.set(revision)
    try:
        yield
    finally:
        _REVISION.reset(token)


@contextmanager
def invariant_condition(key):
    token = _CONDITION.set(key)
    try:
        yield
    finally:
        _CONDITION.reset(token)


def retained_invariant_bytes():
    cache = _CACHE.get()
    return cache.bytes_used + cache.staged_bytes if cache is not None else 0


def reclaim_invariants_for_transfer(required, device, *, demote=True):
    cache = _CACHE.get()
    return cache.reclaim_invariants(required, device, demote=demote) if cache is not None else 0


def reclaimable_invariant_bytes(device):
    from backend.sampling.host_invariants import enabled
    cache = _CACHE.get()
    return max(0, cache.bytes_used - cache.adapter_bytes) if cache is not None and enabled(device) else 0


def trim_host_invariants():
    cache = _CACHE.get()
    if cache is not None and cache.host_tier is not None:
        before = cache.staged_bytes
        cache.host_tier.trim_pressure()
        return before != cache.staged_bytes
    return False


def drain_host_invariant_copy():
    cache = _CACHE.get()
    if cache is not None and cache.host_tier is not None:
        cache.host_tier.drop_pending()


def reclaim_adapters_for_transfer(required):
    cache = _CACHE.get()
    return cache.reclaim_adapters(required) if cache is not None else 0


def reclaimable_adapter_bytes():
    cache = _CACHE.get()
    return cache.adapter_bytes if cache is not None and cache.adaptive_adapters else 0


def retained_adaptive_invariant_bytes():
    cache = _CACHE.get()
    return cache.bytes_used + cache.staged_bytes if cache is not None and cache.adaptive_adapters else 0


def invariant_scope_active():
    return _CACHE.get() is not None and _REVISION.get() is not None


def current_invariant_revision():
    return _REVISION.get() if invariant_scope_active() else None


def stable_vision_source(module, source):
    """One versioned weak vision source per revision, never a cache of images."""
    return stable_reference_source(module, source, "vision_source", max_bytes=16 * 1024**2)


def stable_reference_source(module, source, kind, *, max_bytes=None):
    """Weak, versioned identity for a request-owned immutable input.

    Output storage is admitted separately by the existing invariant budget.
    A replaced, mutated, or unversioned source declines reuse for this
    revision; this registry never retains a strong reference to the input.
    """
    from weakref import ref
    from backend.single_gpu_fastpaths import reference_signature
    cache = _CACHE.get()
    if (cache is None or _REVISION.get() is None or type(source) is not torch.Tensor
            or max_bytes is not None and source.numel() * source.element_size() > max_bytes):
        return None
    stamp = reference_signature((source,))
    if stamp is None:
        return None
    key = (kind, module)
    previous = cache.sources.get(key)
    if previous is None:
        cache.sources[key] = (ref(source), stamp)
    elif previous[0]() is not source or previous[1] != stamp:
        return None
    return stamp


def retain_reference_sources(refs):
    cache = _CACHE.get()
    if cache is None or _REVISION.get() is None:
        return False
    # Keep source identities alive until the revision changes or sampling ends.
    for ref in refs:
        cache.sources[("reference", id(ref))] = ref
    return True


def clear_invariants():
    cache = _CACHE.get()
    if cache is not None:
        cache.clear()


def invariants_enabled(module, tensor, options):
    return (_CACHE.get() is not None and _REVISION.get() is not None
            and _CONDITION.get() is not None and not torch.is_grad_enabled()
            and isinstance(tensor, torch.Tensor) and not module.training
            and not any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
            and not module._forward_hooks and not module._forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and not torch.is_autocast_enabled(tensor.device.type)
            and isinstance(options, dict) and options.keys() <= _SAFE_OPTIONS)


def native_bound_method(method, original):
    """Reject instance replacements and class methods changed since import."""
    return getattr(method, "__func__", None) is original


def call_native_with_options(method, original, *args, transformer_options, **kwargs):
    """Keep the legacy call shape unless the audited sampling path is active."""
    if invariant_scope_active() and native_bound_method(method, original):
        kwargs["transformer_options"] = transformer_options
    return method(*args, **kwargs)


def cache_dependencies_safe(*dependencies):
    """Do not skip a module whose forward may be externally observable."""
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    return all(not child.training and not child._forward_hooks and not child._forward_pre_hooks
               and not any(name in vars(child) for name in ("forward", "_forward", "_call_impl"))
               for dependency in dependencies if dependency is not None
               for child in dependency.modules())


def _invariant_key(module, kind, tensor, geometry, geometry_only):
    try:
        version = tensor._version
    except RuntimeError:
        version = None  # only semantically keyed, native inference calls reach here
    # Position embeddings depend on the audited geometry, not prompt contents
    # or the latent's version. Retain the condition-scope eligibility check.
    key = (_REVISION.get(), None if geometry_only else _CONDITION.get(), module, kind, tensor.device,
           tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()),
           None if geometry_only else version, geometry)
    try:
        hash(key)
    except TypeError:
        return None
    return key


def cached_invariant_kind_available(kind):
    """Cheap once-per-evaluation admission for cache-aware scheduling."""
    cache = _CACHE.get()
    revision, condition = _REVISION.get(), _CONDITION.get()
    if cache is None or revision is None or condition is None:
        return False
    from itertools import chain
    keys = chain(cache.entries, cache.host_tier.entries) if cache.host_tier is not None else cache.entries
    return any(type(key) is tuple and len(key) == 10 and type(key[3]) is str
               and key[3] == kind and key[0] == revision and key[1] == condition
               for key in keys)


def cached_invariant_available(module, kind, tensor, options, *, geometry=(),
                               geometry_only = False, dependencies=()):
    """Read-only scheduling hint: exactly the key the consumer would look up.

    Never compute, clone, admit, evict or return the cached tensor here.
    A later invalidation or cache miss still follows the normal consumer.
    """
    if not invariants_enabled(module, tensor, options):
        return False
    key = _invariant_key(module, kind, tensor, geometry, geometry_only)
    cache = _CACHE.get()
    if key is None:
        return False
    if cache.entries.get(key) is None:
        if cache.host_tier is None or not cache.host_tier.available(
                key, tensor.device, cache.bytes_used, cache.host_margin()):
            return False
    return not dependencies or cache_dependencies_safe(*dependencies)


def stage_cached_invariant(module, kind, tensor, options, *, geometry=(), dependencies=()):
    """One bounded H2D restore ahead of the query projection, never a compute shortcut."""
    cache = _CACHE.get()
    if (cache is None or cache.host_tier is None
            or not invariants_enabled(module, tensor, options)
            or dependencies and not cache_dependencies_safe(*dependencies)):
        return False
    key = _invariant_key(module, kind, tensor, geometry, False)
    if key is None or key not in cache.host_tier.entries:
        return False
    return cache.host_tier.stage(key, tensor.device, cache.bytes_used, cache.host_margin())


def optional_invariant_slot(module, kind, tensor, options, geometry, size):
    """Reserve no new memory; check a bounded optional multi-tensor entry.

    The caller publishes only complete, independent outputs. Existing entries
    can be probed even when there is no room to admit another one.
    """
    if size <= 0 or not invariants_enabled(module, tensor, options):
        return None
    cache = _CACHE.get()
    key = _invariant_key(module, kind, tensor, geometry, False)
    if key is None:
        return None
    if key in cache.entries or (cache.host_tier is not None and key in cache.host_tier.entries):
        return cache, key
    if not optional_invariant_room(cache, tensor.device, size):
        return None
    return cache, key


def optional_invariant_room(cache, device, size):
    from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    if (size > cache.max_bytes - cache.bytes_used - cache.staged_bytes
            or size > min(cache.max_bytes - cache.adapter_reserve,
                          cache.invariant_limit if cache.invariant_limit is not None else cache.max_bytes)
                      - (cache.bytes_used - cache.adapter_bytes)):
        return False
    capacity = request_workspace_cap()
    # Keep most of the shared workspace available to weight transfers.
    if size <= 0 or cache.bytes_used + size > capacity // 4:
        return False
    free_workspace = capacity - retained_transfer_bytes() - retained_activation_bytes() - cache.bytes_used - cache.staged_bytes
    return size <= free_workspace and cuda_free_bytes(device) >= size + 512 * 1024**2


def drop_optional_invariant(cache, key):
    # Only non-adapter entries are passed here. Adapter eviction has its own
    # accounting and source-retirement rules.
    if cache.host_tier is not None:
        cache.host_tier.drop(key)
    value = cache.entries.pop(key, None)
    if value is not None:
        cache.bytes_used -= _bytes(value)


def cached_invariant(module, kind, tensor, options, compute, *, geometry=(), clone=False,
                     geometry_only = False, dependencies=(), bounded=False):
    """Cache only an explicitly proved invariant, never a denoiser output."""
    if not invariants_enabled(module, tensor, options):
        return compute()
    cache = _CACHE.get()
    if dependencies and not cache_dependencies_safe(*dependencies):
        cache.clear()
        return compute()
    key = _invariant_key(module, kind, tensor, geometry, geometry_only)
    if key is None:
        return compute()
    value = cache.get_tiered(key, tensor.device)
    if value is not None:
        with record_region("forge::invariant_cache_hit::" + kind):
            # A host-tier take returns an independently owned device copy.
            # Only resident cache hits need a defensive copy for mutation.
            return value.clone() if clone and key in cache.entries else value
    with record_region("forge::invariant_cache_miss::" + kind):
        if not geometry_only:
            from backend.sampling.persistent_invariants import maybe_persistent_projection
            value = maybe_persistent_projection(cache, key, module, kind, tensor, dependencies, geometry, compute)
        else:
            value = compute()
    admitted = not bounded or (tensor.is_cuda and optional_invariant_room(cache, tensor.device, _bytes(value)))
    if admitted and cache.put(key, value):
        return value.clone() if clone else value
    if tensor.is_cuda:
        cache.store_host(key, value, tensor.device)
    return value


def cached_krea_norm_weight(module, inputs, compute):
    """Reuse the exact native FP32 scale-plus-one, within the existing cache."""
    cache = _CACHE.get()
    if (cache is None or _REVISION.get() is None or cache.revision != _REVISION.get()
            or type(inputs) is not torch.Tensor or not inputs.is_cuda
            or inputs.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(inputs.device.type)):
        return compute()
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    from backend.execution.workspace.batch_runtime import batch_guard_active
    if not single_gpu_flag("krea_norm_weight_cache") or batch_guard_active():
        return compute()
    state = current_text_sampling()
    if state is None or not state.immutable() or not cache_dependencies_safe(module):
        return compute()
    from backend.model_specific.krea.krea_norm_cache import reuse_norm_weight

    def on_hit():
        with record_region("forge::krea_norm_weight_cache_hit"):
            pass

    with torch.cuda.device(inputs.device):
        if torch.cuda.is_current_stream_capturing():
            return compute()
        return reuse_norm_weight(cache, module.scale, inputs.device,
                                 torch.cuda.current_stream(inputs.device).cuda_stream,
                                 compute, on_hit = on_hit)


def _drop_complex_group(cache, owner_key):
    previous = cache.sources.pop(owner_key, None)
    if previous is not None:
        value = cache.entries.pop(previous[0], None)
        if value is not None:
            size = _bytes(value)
            cache.bytes_used -= size
            cache.adapter_bytes -= size


def drop_complex_adapter_group(layer):
    cache = _CACHE.get()
    if cache is not None:
        _drop_complex_group(cache, ("complex_factors", id(layer)))


def cached_complex_adapter_group(layer, inputs, plans, size, prepare):
    """A complete versioned factor group shares the ordinary adapter budget.

    The source owners and prepared tensors have sampling/revision lifetime.
    Standard transfer-priority adapter reclamation can evict the whole group.
    """
    cache = _CACHE.get()
    if (cache is None or _REVISION.get() is None or cache.revision != _REVISION.get()
            or not inputs.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or not 0 < size <= 16 * 1024**2):
        return None
    owner_key = ("complex_factors", id(layer))
    if owner_key in cache.complex_declined:
        return None
    from backend.memory.residency.resident_denoiser_graph import tensor_stamp
    sources = tuple(t for plan in plans for t in plan[1] if t is not None)
    stamps = tuple(tensor_stamp(t, storage=True) for t in sources)
    if any(stamp is None for stamp in stamps):
        _drop_complex_group(cache, owner_key)
        cache.complex_declined.add(owner_key)
        return None
    signature = tuple((plan[0], plan[2], plan[3],
                       tuple(None if t is None else id(t) for t in plan[1])) for plan in plans)
    key = ("adapter", owner_key, stamps, inputs.device, signature,
           torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32)
    previous = cache.sources.get(owner_key)
    if previous is not None:
        if (previous[0] == key and previous[1] is layer
                and len(previous[2]) == len(sources)
                and all(a is b for a, b in zip(previous[2], sources))):
            value = cache.entries.get(key)
            if value is not None:
                from backend.memory.transfer.prefetch_runtime import request_workspace_cap
                if cache.bytes_used <= request_workspace_cap() // 4:
                    cache.adapter_hits += 1
                    return value
                _drop_complex_group(cache, owner_key)
                cache.complex_declined.add(owner_key)
                return None
        _drop_complex_group(cache, owner_key)
    from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    cap = request_workspace_cap()
    if (cache.bytes_used + size > min(cache.max_bytes, cap // 4)
            or size + cache.bytes_used + retained_transfer_bytes() + retained_activation_bytes() > cap
            or cache.adapter_limit is not None and cache.adapter_bytes + size > cache.adapter_limit
            or cuda_free_bytes(inputs.device) < size + 512 * 1024**2):
        return None
    cache.adapter_misses += 1
    value = prepare()
    if (tuple(tensor_stamp(t, storage=True) for t in sources) != stamps
            or _bytes(value) > size or not cache.put(key, value, adapter=True)):
        # Avoid preparing the same unadmittable group every denoising step.
        cache.complex_declined.add(owner_key)
        return None
    cache.sources[owner_key] = (key, layer, sources)
    return value


def cached_adapter_cast(source, inputs, cast):
    """Reuse a converted adapter only while its source/version is unchanged."""
    cache = _CACHE.get()
    if (cache is None or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or (inputs.is_cuda and torch.cuda.is_current_stream_capturing())
            or type(source) not in (torch.Tensor, torch.nn.Parameter)
            or source.layout != torch.strided or not source.is_floating_point()
            or source.device.type == "meta"
            or (source.device == inputs.device and source.dtype == inputs.dtype)):
        return cast(source, inputs.device, inputs.dtype)
    try:
        version = source._version
    except RuntimeError:
        cache.adapter_bypasses += 1
        return cast(source, inputs.device, inputs.dtype)
    key = ("adapter", id(source), version, source.device, source.dtype,
           tuple(source.shape), tuple(source.stride()), source.data_ptr(), inputs.device, inputs.dtype)
    value = cache.entries.get(key)
    if value is not None and cache.sources.get(id(source)) is source:
        cache.adapter_hits += 1
        with record_region("forge::adapter_cache_hit"):
            return value
    cache.adapter_misses += 1
    with record_region("forge::adapter_cache_miss"):
        value = cast(source, inputs.device, inputs.dtype)
    if cache.put(key, value, adapter=True):
        cache.sources[id(source)] = source
    return value
