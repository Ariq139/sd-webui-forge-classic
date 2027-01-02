"""Bounded block look-ahead for immutable pinned CPU weights.

No module parameter is replaced. Copies remain charged until the staging
or compute stream has finished using them. A scope owns its CPU sources
until their asynchronous copies finish, including externally pinned memory.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from backend.transfer_ownership import (
    query_owned, synchronize_owned, record_owned, quarantine, transfer_scope,
    active_transfer_owners, ensure_transfer_healthy,
)
from backend.memory_errors import is_device_allocation_oom

from backend.args import args
from backend.quantization.packing.packed_weight_identity import TransferSource
from backend.performance import record_region, record_module_region
from backend.memory.transfer.staging_buffer_pool import StagingBufferPool
from backend.memory.transfer.prefetch_runtime import current_prefetch_session, transfer_budget_with_activations
from backend.memory.residency.runtime_residency import begin_transfer

from backend.execution.stages.stage_architectures import STAGE_SAFE_OPTIONS as _SAFE_OPTIONS

_ACTIVE = ContextVar("forge_weight_prefetch", default=None)
_MIN_HEADROOM = 384 * 1024 * 1024


@contextmanager
def suspend_weight_prefetch():
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def prefetch_active():
    return _ACTIVE.get() is not None


def active_weight_prefetch():
    return _ACTIVE.get()


@contextmanager
def cached_module_filter_scope(callback):
    """Attach an evaluation-local advisory filter to the existing dispatcher."""
    state = _ACTIVE.get()
    if state is None:
        yield
        return
    previous = state.cached_module_filter
    state.cached_module_filter = callback
    try:
        yield
    finally:
        state.cached_module_filter = previous


def has_prefetched_weights(modules):
    state = _ACTIVE.get()
    return state is not None and any(module in state.pending or module in state.in_use for module in modules)


def current_prefetch_charge():
    state = _ACTIVE.get()
    return (0, None) if state is None else (state.bytes, state.pool)


def _warm_mapping(module, device, dtype):
    # Cold or potentially inadmissible faults must not suppress lookahead.
    if getattr(module, "_aimdo_entry", None) is None:
        return False
    from backend import aimdo_runtime
    return aimdo_runtime.is_managed(module, device, dtype, resident_only=True)


def _gguf_metadata(source):
    return (source.tensor_type, source.gguf_cls, tuple(source.real_shape), source.baked, source.computation_dtype)


class WeightPrefetch:
    def __init__(self, device, budget, *, reuse_buffers=False, pool=None, timing=None, headroom=None):
        self.device = device
        self.budget = budget
        self.stream = None
        self.last_copy = None
        self.copy_owners = None
        self.pending = {}
        self.in_use = {}
        self.retired = []
        self.bytes = 0
        self.pool = pool if pool is not None else StagingBufferPool(budget) if reuse_buffers else None
        self.timing = timing
        self.headroom = headroom
        self._timing_copy = None
        self._reusable = set()
        self._completed_consumers = set()
        self._residency_samples = {}
        # One immutable module walk per block during this forward only. Module
        # graphs can be rebuilt between denoiser calls without stale entries.
        self._module_snapshots = {}
        self.krea_offloaded = None
        self.activation_memory_margin = 0  # live native activation reserve, also used by other denoisers
        self.keep_native_contents = False
        # Only the exact native recurrent VAE dispatch enables this. One
        # staged convolution may consume the same weight for several strips.
        self.reuse_consumed_dense = False
        # A native model may identify weights whose invariant outputs are
        # already cached. This is a look-ahead hint, not a compute shortcut.
        self.cached_module_filter = None

    def reserve_activations(self, rows, width, hidden, element):
        if not self.keep_native_contents:
            return
        from backend.execution.workspace.batch_runtime import workspace_margin
        margin = workspace_margin(rows, width, hidden, element)
        if margin is not None:
            self.activation_memory_margin = max(self.activation_memory_margin, margin)

    def reserve_stage_activations(self, block, activation):
        """Conservative token-workspace estimate for registered nonlegacy stages.

        Only ordinary 3-D token streams and declared linear geometry are
        considered; convolutional and PiD pixel-block workspaces retain their
        original admission. This changes speculative copies, not placement.
        """
        if (not self.keep_native_contents or type(activation) is not torch.Tensor
                or activation.ndim != 3 or activation.shape[-1] <= 0
                or type(block).__module__ not in ("backend.nn.wan", "backend.nn.qwen",
                    "backend.nn.qwen21", "backend.nn.moss_image", "backend.nn.flux",
                    "backend.nn.pixeldit.model")):
            return
        widths = [child.out_features for child in self._modules(block)
                  if isinstance(child, torch.nn.Linear)
                  and type(child.out_features) is int and child.out_features > 0]
        if widths:
            width = activation.shape[-1]
            self.reserve_activations(activation.numel() // width, width, max(width, *widths),
                                     activation.element_size())

    def _modules(self, block):
        cached = self._module_snapshots.get(block)
        if cached is None:
            cached = tuple(block.modules())
            self._module_snapshots[block] = cached
        return cached

    def _retire(self, entry, event, *, reusable=False):
        self.retired.append((entry, event))
        if reusable and self.pool is not None:
            self._reusable.add(id(entry))

    def mark_native_consumer_completed(self, module):
        # Only called by the audited dense Linear after its native operation
        # returns. Packed wrappers handed out to other kernels are not recycled.
        if self.pool is not None and module in self.in_use:
            entry, _ = self.in_use[module]
            if entry[4] is False and type(entry[2]) is torch.Tensor:
                self._completed_consumers.add(module)

    def mark_native_gguf_completed(self, module, weight, stream):
        if not self.keep_native_contents or self.pool is None or module not in self.in_use:
            return False
        entry, consumer = self.in_use[module]
        source, version, raw, _, packed, _ = entry
        if (packed is not True or consumer != stream or weight.baked
                or _gguf_metadata(weight) != _gguf_metadata(source)
                or weight.data.data_ptr() != raw.data_ptr()
                or weight.data.shape != raw.shape or weight.data.dtype != raw.dtype
                or not version.matches(source, source.data, _gguf_metadata(source))):
            return False
        self._completed_consumers.add(module)
        return True

    def mark_native_int8_completed(self, module, weight, scale, stream):
        # The pinned CUTLASS epilogue consumes raw INT8/scale on its explicit
        # CUDA stream. Do not acknowledge other packed dispatches or casts.
        if self.pool is None or module not in self.in_use:
            return False
        entry, consumer_stream = self.in_use[module]
        if (entry[4] != "quantized" or consumer_stream != stream
                or getattr(entry[0], "_layout_cls", None) != "TensorWiseINT8Layout"
                or type(entry[2]) is not tuple or len(entry[2]) != 2):
            return False
        for actual, staged in zip((weight, scale), entry[2]):
            if (type(actual) is not torch.Tensor or actual.device != staged.device
                    or actual.dtype != staged.dtype or actual.data_ptr() != staged.data_ptr()
                    or actual.numel() != staged.numel() or not actual.is_contiguous()):
                return False
        self._completed_consumers.add(module)
        return True

    def _reap(self):
        # Retire successful records immediately. A later failed event or
        # pool offer cannot replay their accounting or recycle them twice.
        completed = {}
        index = 0
        while index < len(self.retired):
            entry, event = self.retired[index]
            if event not in completed:
                completed[event] = query_owned(event, self, "Weight prefetch retirement query")
            if completed[event]:
                self.retired.pop(index)
                self.bytes -= entry[-1]
                if id(entry) in self._reusable:
                    self._reusable.discard(id(entry))
                    values = entry[2] if entry[4] == "quantized" else (entry[2],)
                    from backend import memory_management
                    content = None
                    if self.keep_native_contents:
                        from backend.memory.transfer.transfer_content_identity import TransferContent
                        source, version, _, ready, packed, _ = entry
                        # _reusable is set only for unused copies or explicitly
                        # acknowledged native consumers. Do not add consumer
                        # eligibility merely because a format has an adapter.
                        metadata = _gguf_metadata(source) if packed is True else ()
                        tag = TransferContent(source, version, packed, metadata)
                        if tag.matches(source):
                            content = (tag, ready)
                    from backend.memory.transfer.transfer_arena import arena_enabled
                    self.pool.offer(values, transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes,
                                    content = content, allow_arena=arena_enabled(values))
            else:
                index += 1

    def _potential_cpu_stage(self, block, dtype):
        """Advisory only: stage() remains authoritative for every transfer."""
        from backend.model_specific.anima.anima_schedule import cached_modulation_modules
        cached = cached_modulation_modules(block)
        skip = self.cached_module_filter(block) if self.cached_module_filter is not None else ()
        for module in self._modules(block):
            if (module in cached or module in skip or module in self.pending or module in self.in_use
                    or _warm_mapping(module, self.device, dtype)):
                continue
            source = getattr(module, "weight", None)
            if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                    or getattr(module, "bias_function", None)
                    or getattr(module, "weight_scale", None) is not None
                    or getattr(module, "_forward_hooks", None)
                    or getattr(module, "_forward_pre_hooks", None)
                    or any(key in vars(module) for key in ("forward", "_forward", "_call_impl"))):
                continue
            if (source.dtype == dtype or getattr(args, "pin_quantized_weights", False)
                    or getattr(source, "gguf_cls", None) is not None and not getattr(source, "baked", False)):
                return True
        return False

    def stage_ahead(self, blocks, index, dtype):
        """Stage the next offloaded block, not a resident gap, under the same cap."""
        self._timing_copy = None
        deep = self.timing.poll() if self.timing is not None else True
        if index + 1 >= len(blocks):
            return
        from backend.performance.performance_profile import feature_value, should_stage_second
        adaptive = deep and feature_value(args, "adaptive_prefetch")
        remaining = len(blocks) - index - 1
        distance = min(3, remaining)
        if adaptive and self.timing is not None:
            from backend.memory.transfer.prefetch_lookahead_policy import adaptive_distance
            distance = adaptive_distance(self.timing.copy_ms, self.timing.compute_ms,
                                         self.timing.wait_ms, self.timing.wait_samples,
                                         maximum=remaining)
        if self.keep_native_contents:
            from backend import memory_management
            from backend.memory.transfer.prefetch_lookahead_policy import pressure_lookahead
            distance, adaptive = pressure_lookahead(distance, adaptive, memory_management.host_pressure_level())
            if not distance:
                self._reap()
                if self.pool is not None:
                    self.pool.clear()
                with record_region("forge::weight_prefetch_host_pressure_decline"):
                    pass
                return
        if self.krea_offloaded is not None:
            from backend.model_specific.krea.krea_txt2img import prefetch_targets
            targets = prefetch_targets(self.krea_offloaded, index, adaptive, distance=distance)
        elif feature_value(args, "adaptive_prefetch"):
            from backend.memory.transfer.prefetch_lookahead_policy import eligible_targets
            bitmap = [False] * len(blocks)
            for target in range(index + 1, min(len(blocks), index + 1 + distance)):
                bitmap[target] = self._potential_cpu_stage(blocks[target], dtype)
            targets = eligible_targets(bitmap, index, adaptive, distance=distance)
        else:
            # Preserve the original i+1 policy when adaptive prefetch is off.
            targets = (index + 1,)
        if not targets:
            return
        first = blocks[targets[0]]
        measure = self.timing is not None and index % 4 == 0 and len(self.timing.pending) < 16
        self.stage(first, dtype, measure=measure)
        if len(targets) > 1:
            budget = self.budget
            if self.keep_native_contents:
                # After the first stage, use the live shared workspace rather
                # than a cap captured before pressure/other cache changes.
                if memory_management.host_pressure_level():
                    return
                budget = transfer_budget_with_activations(self.budget, consumer="prefetch")
            if should_stage_second(budget, self.bytes,
                    any(module in self.pending for module in self._modules(first))):
                self.stage(blocks[targets[1]], dtype)

    @contextmanager
    def compute_scope(self):
        copy = self._timing_copy
        if copy is None:
            yield
            return
        current = torch.cuda.current_stream(self.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(current)
        yield
        end.record(current)
        self.timing.submit(copy, (start, end))

    def stage(self, block, dtype, *, measure=False):
        if block is None:
            return
        if getattr(args, "experimental_resident_stage_graphs", False):
            from backend.memory.residency.resident_denoiser_graph import native_graph_block_ready
            # Advisory only: the graph revalidates weights and inputs. If it
            # declines, the ordinary block may cast its canonical weights.
            if native_graph_block_ready(block):
                return
        from backend.execution.workspace.batch_runtime import batch_guard_active, batch_workspace_ready, batch_optional_allowance, decline_batch_acceleration
        guarded = batch_guard_active()
        if guarded and not batch_workspace_ready(self.device):
            return
        self._reap()
        # Permit a single large packed matrix to occupy the remaining budget;
        # in-flight and retired buffers are still charged until completion.
        from backend import memory_management
        allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
        session = current_prefetch_session()
        packed_cache = getattr(session, "packed_projections", None)
        if self.pool is not None:
            # Prefer reusable ordinary staging storage to a combined cache.
            if (not guarded and packed_cache is not None
                    and packed_cache.reclaim_for_transfer(self.pool.bytes - max(0, allowance))):
                allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
            self.pool.trim(max(0, allowance))
        from backend.sampling.invariant_cache import (reclaim_adapters_for_transfer, reclaimable_adapter_bytes,
            reclaim_invariants_for_transfer, reclaimable_invariant_bytes, trim_host_invariants)
        if trim_host_invariants():
            allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
            if self.pool is not None:
                self.pool.trim(max(0, allowance))
        reclaimable = reclaimable_invariant_bytes(self.device) if not guarded else 0
        if allowance <= 0 and not reclaimable and not reclaimable_adapter_bytes() and not (not guarded and packed_cache is not None and packed_cache.bytes):
            return
        from backend.operations_gguf import ParameterGGUF

        checked_memory = False
        copy_start = None
        from backend.model_specific.anima.anima_schedule import cached_modulation_modules
        cached_modules = cached_modulation_modules(block)
        skip = self.cached_module_filter(block) if self.cached_module_filter is not None else ()
        for module in self._modules(block):
            if module in cached_modules or module in skip:
                continue
            if _warm_mapping(module, self.device, dtype):
                continue
            source = getattr(module, "weight", None)
            if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                    or getattr(module, "bias_function", None)
                    or getattr(module, "weight_scale", None) is not None
                    or getattr(module, "_forward_hooks", None)
                    or getattr(module, "_forward_pre_hooks", None)
                    or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
                    or module in self.pending or module in self.in_use):
                continue
            if guarded:
                from backend.operations_mixed_precision import is_native_mixed_linear
                from backend.ops.lora import native_weight_only_int8
                if not is_native_mixed_linear(module) or not native_weight_only_int8(module):
                    continue
            if getattr(module, "weight_function", None):
                from backend.ops.lora import prefetch_lora_eligible
                if not prefetch_lora_eligible(module):
                    continue
            packed = (type(source) is ParameterGGUF
                      and getattr(source, "gguf_cls", None) is not None
                      and not source.baked)
            if packed:
                raw = source.data
                if raw.dtype != torch.uint8:
                    continue
            elif type(source) in (torch.Tensor, torch.nn.Parameter) and source.dtype == dtype:
                raw = source
            elif getattr(args, "pin_quantized_weights", False):
                from backend.quantization.layouts.quantized_storage import packed_storage
                storage = packed_storage(source)
                if storage is None or None in storage.versions or storage.orig_dtype != dtype:
                    continue
                packed = "quantized"
                raw = storage.parts
            else:
                continue
            parts = raw if packed == "quantized" else (raw,)
            if any(not part.is_contiguous() for part in parts):
                continue
            needs_pin = any(not part.is_pinned() for part in parts)
            if needs_pin:
                from backend.memory.transfer.deferred_pins import may_pin_on_demand
                if packed is True or not may_pin_on_demand(module):
                    continue
            try:
                version = storage if packed == "quantized" else TransferSource(
                    source, raw, _gguf_metadata(source) if packed else ())
            except RuntimeError as error:
                from backend.memory_errors import fatal_cuda_error
                if fatal_cuda_error(error):
                    raise
                continue
            parts = storage.transfer_parts if packed == "quantized" else (version.raw,)
            from backend.memory.transfer.transfer_arena import transfer_size, allocate_parts, owned_storage_bytes
            size = transfer_size(parts)
            if not size:
                continue
            if size > allowance:
                # Combined projections are optional. Release their owners
                # before losing a valid native look-ahead transfer. A sticky
                # decline prevents rebuilding the same cache each block.
                if (not guarded and packed_cache is not None
                        and packed_cache.reclaim_for_transfer(size - allowance)):
                    allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
                    if checked_memory:
                        from backend.memory.pressure.physical_vram import cuda_free_bytes
                        margin = self.headroom.margin if self.headroom is not None else _MIN_HEADROOM
                        allowance = min(allowance, max(0, cuda_free_bytes(self.device) - max(margin, self.activation_memory_margin)))
                # Adapter reuse is optional. Do not let it starve a valid
                # native base transfer that otherwise fits the same budget.
                deficit = size - allowance
                if not guarded and 0 < deficit <= reclaimable_adapter_bytes():
                    reclaimed = reclaim_adapters_for_transfer(deficit)
                    if self.keep_native_contents and reclaimed:
                        # Dropped cache ownership is not proof of newly
                        # available physical memory or budget.
                        allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
                        if checked_memory:
                            from backend.memory.pressure.physical_vram import cuda_free_bytes
                            margin = self.headroom.margin if self.headroom is not None else _MIN_HEADROOM
                            allowance = min(allowance, max(0, cuda_free_bytes(self.device) - max(margin, self.activation_memory_margin)))
                    else:
                        allowance += reclaimed
                deficit = size - allowance
                if (not guarded and 0 < deficit <= reclaimable
                        and size + self.bytes <= memory_management.runtime_prefetch_budget(self.budget)):
                    if reclaim_invariants_for_transfer(deficit, self.device):
                        allowance = transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes
                        reclaimable = reclaimable_invariant_bytes(self.device)
                        if checked_memory:
                            from backend.memory.pressure.physical_vram import cuda_free_bytes
                            margin = self.headroom.margin if self.headroom is not None else _MIN_HEADROOM
                            allowance = min(allowance, max(0, cuda_free_bytes(self.device) - max(margin, self.activation_memory_margin)))
                if size > allowance:
                    continue
            # Fully resident blocks should not create a stream or query VRAM.
            if not checked_memory:
                if guarded:
                    allowance = batch_optional_allowance(self.device, allowance)
                else:
                    from backend.memory.pressure.physical_vram import cuda_free_bytes
                    free = cuda_free_bytes(self.device)
                    margin = self.headroom.margin if self.headroom is not None else _MIN_HEADROOM
                    allowance = min(allowance, max(0, free - max(margin, self.activation_memory_margin)))
                checked_memory = True
                if allowance <= 0:
                    if self.pool is not None:
                        self.pool.clear()
                    break
                if size > allowance:
                    continue
            if self.keep_native_contents and self.pool is not None:
                cached = self.pool.take_cached(parts, self.device, source, max_bytes=size)
                if cached is not None:
                    values, ready = cached
                    size = owned_storage_bytes(values)
                    value = values if packed == "quantized" else values[0]
                    self.pending[module] = (source, version, value, ready, packed, size)
                    self.bytes += size
                    allowance -= size
                    with record_region("forge::weight_prefetch_content_hit"):
                        pass
                    if allowance <= 0:
                        break
                    continue
            if needs_pin:
                from backend.memory.transfer.deferred_pins import ensure_demand_pin
                if not ensure_demand_pin(module) or not all(part.is_pinned() for part in parts):
                    continue
            if self.stream is None:
                try:
                    self.stream = torch.cuda.Stream(device=self.device)
                except torch.cuda.OutOfMemoryError as error:
                    if not is_device_allocation_oom(error, self.device):
                        raise
                    # Stream allocation is speculative for every model.
                    # Ordinary transfers can succeed without prefetch.
                    if guarded:
                        decline_batch_acceleration()
                    if self.headroom is not None:
                        self.headroom.failed()
                    if self.pool is not None:
                        self.pool.clear()
                    break
            with torch.cuda.stream(self.stream):
                try:
                    values = self.pool.take(parts, self.device, max_bytes=size) if self.pool is not None else None
                    if values is None:
                        if self.pool is not None:
                            self.pool.trim(transfer_budget_with_activations(self.budget, consumer="prefetch") - self.bytes - size)
                        values = allocate_parts(parts, self.device)
                    else:
                        with record_region("forge::weight_prefetch_buffer_reuse"):
                            pass
                    size = owned_storage_bytes(values)
                    value = values if packed == "quantized" else values[0]
                except torch.cuda.OutOfMemoryError as error:
                    if not is_device_allocation_oom(error, self.device):
                        raise
                    # Only a failed speculative allocation is recoverable here.
                    if self.headroom is not None:
                        self.headroom.failed()
                    if guarded:
                        decline_batch_acceleration()
                    if self.pool is not None:
                        self.pool.clear()
                    break
                ready = torch.cuda.Event()
                self.last_copy = None  # close must synchronize if recording fails
                self.copy_owners = (parts, values)
                if measure and copy_start is None:
                    copy_start = torch.cuda.Event(enable_timing=True)
                    copy_start.record(self.stream)
                with record_module_region("forge::weight_prefetch_copy", module, "packed" if packed else "weight"):
                    ticket = begin_transfer(module, self.device, self.stream)
                    for dst, src in zip(values, parts):
                        dst.copy_(src, non_blocking=True)
                    if ticket is not None:
                        ticket.finish()
                        self._residency_samples[module] = ticket
                    ready.record(self.stream)
                self.last_copy = ready
            self.pending[module] = (source, version, value, ready, packed, size)
            self.copy_owners = None
            self.bytes += size
            if self.headroom is not None:
                self.headroom.succeeded()
            allowance -= size
            if allowance <= 0:
                break
        if copy_start is not None:
            copy_end = torch.cuda.Event(enable_timing=True)
            copy_end.record(self.stream)
            self._timing_copy = (copy_start, copy_end)

    def take(self, module, source, device, dtype):
        if device != self.device:
            return None
        entry = self.pending.get(module)
        ticket = self._residency_samples.pop(module, None)
        if entry is None:
            if self.reuse_consumed_dense:
                used = self.in_use.get(module)
                if used is not None:
                    previous, stream = used
                    original, version, value, _, packed, _ = previous
                    if (packed is False and original is source and dtype in (None, value.dtype)
                            and stream == torch.cuda.current_stream(device)):
                        try:
                            if version.matches(source, source):
                                return value
                        except RuntimeError as error:
                            from backend.memory_errors import fatal_cuda_error
                            if fatal_cuda_error(error):
                                raise
            return None
        original, version, value, ready, packed, _ = entry
        try:
            valid = (version.matches(source) if packed == "quantized"
                     else original is source and version.matches(
                         source, source.data if packed else source, _gguf_metadata(source) if packed else ()))
        except RuntimeError as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            valid = False
        incompatible = (dtype not in (None, version.orig_dtype) if packed == "quantized"
                        else dtype is not None if packed else dtype not in (None, value.dtype))
        if not valid or incompatible:
            self._retire(entry, ready, reusable=True)
            self.pending.pop(module)
            return None
        current = torch.cuda.current_stream(device)
        wait_start = ticket.begin_wait(current) if ticket is not None else None
        try:
            with record_module_region("forge::weight_prefetch_wait", module, "packed" if packed else "weight"):
                current.wait_event(ready)
            for part in value if packed == "quantized" else (value,):
                part.record_stream(current)
        except BaseException as error:
            quarantine((self, entry, current), error, "Weight prefetch consumer handoff failed")
        self.in_use[module] = (entry, current)
        self.pending.pop(module)
        if ticket is not None:
            wait_end = ticket.accept(wait_start, current)
            if self.timing is not None and wait_start is not None and wait_end is not None:
                # Reuse the residency sampler's CUDA events rather than
                # recording additional per-weight timing markers.
                self.timing.submit_wait(wait_start, wait_end)
        if packed == "quantized":
            return version.rebuild(value)
        return source.copy_with_data(value) if packed else value

    def drain_copies_for_capture(self):
        # Do not begin CUDA capture while this runtime owns queued H2D.
        # Completed copies remain charged and available to following stages.
        if self.stream is not None:
            synchronize_owned(self.stream, self, "Weight prefetch capture drain")

    def discard(self, block):
        # One completion event per compute stream, after the block's kernels
        # have been submitted. Do not uncharge consumed or unused copies early.
        consumed = {}
        for module in self._modules(block):
            self._residency_samples.pop(module, None)
            entry = self.pending.get(module)
            if entry is not None:
                self._retire(entry, entry[3], reusable=True)
                self.pending.pop(module)
            used = self.in_use.get(module)
            if used is not None:
                entry, current = used
                reusable = (module in self._completed_consumers
                            or self.reuse_consumed_dense and entry[4] is False)
                consumed.setdefault(current, []).append((module, entry, reusable))
        for current, entries in consumed.items():
            done = record_owned(current, (self, entries), "Weight prefetch consumer retirement")
            for module, entry, reusable in entries:
                self._retire(entry, done, reusable=reusable)
                self.in_use.pop(module)
                self._completed_consumers.discard(module)
        self._reap()

    def close(self, *, preserve_pool=False):
        ensure_transfer_healthy(self)
        # CPU weight owners may be unpinned immediately after a failed or
        # completed forward. Wait only for outstanding H2D work, not compute.
        # record_stream protects consumed GPU storage after this scope exits.
        if self.stream is not None:
            if self.last_copy is None:
                synchronize_owned(self.stream, self, "Weight prefetch copy drain")
            elif not query_owned(self.last_copy, self, "Weight prefetch copy query"):
                synchronize_owned(self.last_copy, self, "Weight prefetch copy drain")
        if preserve_pool:
            # Only already completed, audited allocations enter the shared
            # idle pool; unfinished consumers remain protected by record_stream.
            self._reap()
        self.copy_owners = None
        self.pending.clear()
        self.in_use.clear()
        self.retired.clear()
        self._reusable.clear()
        self._completed_consumers.clear()
        self._residency_samples.clear()
        self._module_snapshots.clear()
        if self.pool is not None and not preserve_pool:
            self.pool.clear()
        self.bytes = 0


@contextmanager
def weight_prefetch_scope(device, options, enabled=True, *, owner=None, signature=None):
    from backend.performance.performance_profile import feature_value, single_component_execution
    from backend import memory_management
    budget = memory_management.runtime_prefetch_budget(feature_value(args, "weight_prefetch_mib", 0) * 1024 * 1024)
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_workspace_ready
    if batch_guard_active() and not batch_workspace_ready(device):
        budget = 0
    enabled = (enabled and budget > 0 and device.type == "cuda"
               and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
               and not torch.is_autocast_enabled(device.type)
               and not torch.nn.modules.module._global_forward_hooks
               and not torch.nn.modules.module._global_forward_pre_hooks
               and isinstance(options, dict) and options.keys() <= _SAFE_OPTIONS
               and single_component_execution(args) and not active_transfer_owners())
    if enabled:
        from backend.execution.stages.stage_architectures import speculative_prefetch_safe
        enabled = speculative_prefetch_safe(owner, device)
    session = current_prefetch_session()
    timing = pool = None
    reuse = feature_value(args, "reuse_prefetch_buffers")
    shared = enabled and owner is not None and session is not None and _ACTIVE.get() is None
    if enabled and session is not None:
        session.close_ordinary()
    if shared:
        timing, pool = session.acquire(owner, device, signature, budget,
                                       bool(reuse and (feature_value(args, "memory_safeguards")
                                                       or getattr(args, "experimental_performance", False))))
        if not feature_value(args, "adaptive_prefetch"):
            timing = None
    elif not enabled and session is not None and not active_transfer_owners():
        session.release_weight_idle()
    headroom = session.headroom if shared else None
    state = WeightPrefetch(device, budget, reuse_buffers=reuse, pool=pool, timing=timing, headroom=headroom) if enabled else None
    if state is not None:
        from backend.single_gpu_fastpaths import single_gpu_flag
        state.keep_native_contents = bool(shared and not batch_guard_active()
                                          and single_gpu_flag("experimental_memory_optimizations"))
    def cleanup(completed):
        if state is None:
            return
        state.close(preserve_pool=completed and pool is not None)
        if shared:
            if completed:
                session.trim_idle(activation_margin=state.activation_memory_margin)
            else:
                session.reset()

    from contextlib import nullcontext
    owner_scope = transfer_scope((state, session), cleanup) if state is not None else nullcontext(False)
    with owner_scope as admitted:
        active = state if admitted else None
        token = _ACTIVE.set(active)
        try:
            yield active
        finally:
            _ACTIVE.reset(token)


def take_prefetched_weight(module, source, device, dtype):
    state = _ACTIVE.get()
    if state is None:
        return None
    # A staged copy already owns memory and should be consumed first.
    # weights_manual_cast can attempt VBAR if this returns None.
    return state.take(module, source, device, dtype)


def mark_native_prefetch_consumed(module):
    state = _ACTIVE.get()
    if state is not None:
        state.mark_native_consumer_completed(module)


def mark_native_int8_prefetch_consumed(module, weight, scale, stream):
    state = _ACTIVE.get()
    if state is None or state.pool is None or module is None:
        return False
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not is_native_mixed_linear(module) or not cache_dependencies_safe(module):
        return False
    return state.mark_native_int8_completed(module, weight, scale, stream)


def mark_native_gguf_prefetch_consumed(module, weight):
    """Publish only a successful audited packed (not dequantized) consumer."""
    import sys
    state = _ACTIVE.get()
    stage = sys.modules.get("backend.multi_gpu.stage_pipeline")
    copy_scope = getattr(stage, "_TEMPORARY_COPY", None)
    if (state is None or not state.keep_native_contents) and (
            copy_scope is None or copy_scope.get() is None):
        return False
    from backend.operations import native_gguf_linear
    from backend.operations_gguf import ParameterGGUF
    if (type(weight) is not ParameterGGUF or not weight.is_cuda
            or weight.baked or not native_gguf_linear(module)):
        return False
    if state is not None and state.mark_native_gguf_completed(
            module, weight, torch.cuda.current_stream(weight.device)):
        return True
    return stage.mark_native_gguf_completed(module, weight) if stage is not None else False
