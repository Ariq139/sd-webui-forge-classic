"""Single-job, single-slot CUDA graph replay for audited resident denoisers."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import weakref

import torch

from backend.memory_errors import fatal_cuda_error
from backend.transfer_ownership import ensure_transfer_healthy, synchronize_owned, poison_transfer

_SLOT = ContextVar("forge_resident_graph_slot", default=None)
_CANDIDATE = ContextVar("forge_resident_graph_candidate", default=False)
_HEADROOM = 512 * 1024**2


def tensor_stamp(value, *, storage=False):
    if type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided:
        return None
    info = (value.device, value.dtype, tuple(value.shape), tuple(value.stride()))
    if not storage:
        return info
    try:
        version = value._version
    except RuntimeError:
        # Versionless inference weights cannot safely survive capture/replay.
        return None
    return (id(value), value.data_ptr(), version, info)


def input_signature(values):
    items = []
    for name, value in sorted(values.items()):
        if value is None:
            items.append((name, None))
        elif type(value) is torch.Tensor:
            stamp = tensor_stamp(value)
            if stamp is None or not value.is_contiguous():
                return None
            items.append((name, stamp))
        elif type(value) in (list, tuple) and all(type(x) in (int, bool, str, float) for x in value):
            items.append((name, type(value), tuple(value)))
        else:
            return None
    return tuple(items)


def static_inputs(values):
    return {k: v.detach().clone() if type(v) is torch.Tensor else list(v) if type(v) is list else v
            for k, v in values.items()}


def update_static(destination, values):
    for k, v in values.items():
        if type(v) is torch.Tensor:
            destination[k].copy_(v)


def graph_output_tensors(value):
    # Only audited independent two-stream blocks return a flat pair.
    if isinstance(value, torch.Tensor):
        return (value,)
    if type(value) is tuple and len(value) == 2 and all(type(t) is torch.Tensor for t in value):
        return value
    raise TypeError("Unsupported native graph output")


def clone_graph_output(value):
    tensors = graph_output_tensors(value)
    return tuple(t.clone() for t in tensors) if type(value) is tuple else tensors[0].clone()


def record_graph_output(value, stream):
    for tensor in graph_output_tensors(value):
        tensor.record_stream(stream)


class ReplaySlot:
    """A single graph, never a shape-indexed collection of graph pools."""
    def __init__(self, budget):
        self.budget = budget
        self.disabled = False
        self.key = self.stream = self.graph = self.inputs = self.output = None
        self.owner_refs = ()
        self.partial_krea = False
        self.partial_native_stage = False
        self.conservative_warmup = False
        self.stage_mirror = None
        self.external_bytes = 0
        self.native_stage_declined = set()
        self.native_stage_block_ref = None
        self.native_stage_span_count = 1
        self.warmup_allocation_bound = None
        self.capture_margin = _HEADROOM

    def clear(self):
        ensure_transfer_healthy(self)
        if self.stream is not None:
            synchronize_owned(self.stream, self, "Resident graph retirement")
        self.key = self.stream = self.graph = self.inputs = self.output = None
        self.owner_refs = ()
        self.stage_mirror = None
        self.external_bytes = 0
        self.native_stage_block_ref = None
        self.native_stage_span_count = 1
        self.warmup_allocation_bound = None

    def disable(self):
        self.disabled = True
        self.clear()

    def run(self, key, device, values, invoke, *, owners=()):
        if self.disabled:
            return None
        if self.key is not None and (key != self.key or any(ref() is None for ref in self.owner_refs)):
            # Do not accumulate graph pools or recapture after a model/shape
            # change. Dead weak owners detect allocator/Python identity reuse
            # without holding offloaded model weights alive.
            self.disable()
            return None
        if self.key is None:
            self.key = key
            self.owner_refs = owners
        from backend.memory.pressure.physical_vram import cuda_free_bytes
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        bound_warmup = self.partial_native_stage or self.conservative_warmup
        static_plan = None
        if self.graph is None:
            from backend.sampling.invariant_cache import drain_host_invariant_copy
            drain_host_invariant_copy()
            static_bytes = sum(v.numel() * v.element_size() for v in values.values() if type(v) is torch.Tensor)
            if self.partial_native_stage:
                from backend.execution.graphs.native_allocation_plan import graph_input_plan
                static_plan = graph_input_plan(values, device)
                if static_plan is not None:
                    static_bytes = static_plan[1]
            if (static_bytes + self.external_bytes >= self.budget
                    or bound_warmup and self.stream is not None
                    and (self.warmup_allocation_bound is None
                         or static_bytes + self.external_bytes + self.warmup_allocation_bound > self.budget)
                    or cuda_free_bytes(device) < self.budget - self.external_bytes + self.capture_margin):
                self.disable()
                return None
        current = torch.cuda.current_stream(device)
        if self.stream is None:
            # Warm up exactly once on the stream that will perform capture.
            try:
                self.stream = torch.cuda.Stream(device=device)
                baseline = torch.cuda.memory_allocated(device)
                reserved_before = torch.cuda.memory_reserved(device)
                prior_peak = torch.cuda.max_memory_allocated(device)
                # For the additional native stages use the cumulative
                # allocated-byte counter as a conservative upper bound even
                # when a previous job has a higher global peak. Do not reset
                # another profiler's process-wide statistics.
                prior_total = (torch.cuda.memory_stats(device).get("allocated_bytes.all.allocated")
                               if bound_warmup else None)
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    for value in values.values():
                        if type(value) is torch.Tensor:
                            value.record_stream(self.stream)
                    result = invoke(values)
            except torch.cuda.OutOfMemoryError as error:
                if not is_device_allocation_oom(error, device):
                    raise
                # No capture has started. The audited warmup owns its
                # residuals; after draining, the ordinary call may retry.
                pass
            else:
                current.wait_stream(self.stream)
                record_graph_output(result, current)
                # A process-wide high-water mark from an earlier job is not
                # the peak of this warmup. Do not reset global profiler stats.
                peak = torch.cuda.max_memory_allocated(device)
                observed = max(0, torch.cuda.memory_allocated(device) - baseline,
                               torch.cuda.memory_reserved(device) - reserved_before,
                               peak - baseline if peak > prior_peak else 0)
                if bound_warmup and prior_total is not None:
                    after_total = torch.cuda.memory_stats(device).get("allocated_bytes.all.allocated")
                    if after_total is not None and after_total >= prior_total:
                        self.warmup_allocation_bound = max(observed, after_total - prior_total)
                if (observed + self.external_bytes > self.budget
                        or bound_warmup and
                        (self.warmup_allocation_bound is None
                         or self.warmup_allocation_bound + self.external_bytes + static_bytes > self.budget)):
                    self.disable()
                return result
            self.disable()
            torch.cuda.empty_cache()
            return None
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            # Input copies on the graph stream can outlive caller references.
            for value in values.values():
                if type(value) is torch.Tensor:
                    value.record_stream(self.stream)
            if self.graph is None:
                baseline = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                try:
                    if static_plan is not None:
                        from backend.execution.graphs.native_allocation_plan import allocate_graph_inputs
                        self.inputs = allocate_graph_inputs(values, device, static_plan)
                    else:
                        self.inputs = static_inputs(values)
                    # Recheck physical headroom after the static copies, before
                    # entering capture (where eager retry is not generally safe).
                    allocated = max(0, torch.cuda.memory_allocated(device) - baseline)
                    if (allocated + self.external_bytes >= self.budget
                            or cuda_free_bytes(device) < self.capture_margin + self.budget - self.external_bytes - allocated):
                        self.disable()
                        return None
                    self.graph = torch.cuda.CUDAGraph()
                except torch.cuda.OutOfMemoryError as error:
                    if not is_device_allocation_oom(error, device):
                        raise
                    # Static copies can fail before graph capture begins.
                    self.disable()
                    torch.cuda.empty_cache()
                    return None
                # Catch only a typed allocation OOM *inside* the capture
                # body for the new explicitly opted-in stages. A successful
                # context exit proves that end_capture returned normally.
                # If CUDA invalidated capture or teardown itself fails, let
                # that error propagate: eager retry is unsafe in that case.
                capture_oom = False
                with torch.cuda.graph(self.graph, stream=self.stream):
                    try:
                        self.output = invoke(self.inputs)
                    except torch.cuda.OutOfMemoryError as error:
                        if not self.partial_native_stage or not is_device_allocation_oom(error, device):
                            raise
                        capture_oom = True
                if capture_oom:
                    self.disable()
                    torch.cuda.empty_cache()
                    return None
                self.graph.replay()
                over_budget = self.external_bytes + max(torch.cuda.memory_allocated(device) - baseline,
                                  torch.cuda.memory_reserved(device) - reserved) > self.budget
            else:
                update_static(self.inputs, values)
                self.graph.replay()
                over_budget = False
            try:
                result = clone_graph_output(self.output)
            except torch.cuda.OutOfMemoryError as error:
                if not is_device_allocation_oom(error, device):
                    raise
                # Replay has already completed its logical work. Transfer
                # ownership of the static result and retire the graph, rather
                # than retrying the model or reusing an aliased output.
                result = self.output
                over_budget = True
        current.wait_stream(self.stream)
        record_graph_output(result, current)
        if over_budget:
            self.disable()
        return result


@contextmanager
def sampling_graph_scope():
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.performance.performance_profile import feature_value
    budget = max(0, feature_value(args, "resident_denoiser_graph_mib", 0)) * 1024**2
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    slot = ReplaySlot(budget) if budget and single_gpu_flag("resident_denoiser_graph_mib") and not blocks_parallel() else None
    from modules.generation.batch.batch_resources import current_bulk, evict_bulk_graph
    bulk = current_bulk()
    if bulk is not None and bulk.graph is not None:
        if slot is not None and bulk.graph.budget == budget:
            slot, bulk.graph = bulk.graph, None
        else:
            evict_bulk_graph()
    token = _SLOT.set(slot)
    try:
        yield
    except BaseException as error:
        if slot is not None:
            if fatal_cuda_error(error):
                poison_transfer(slot, error, "Resident graph after fatal sampling error")
            else:
                try:
                    slot.clear()
                except Exception as cleanup_error:
                    if fatal_cuda_error(cleanup_error):
                        raise
                    logging.getLogger(__name__).exception("Failed to release CUDA graph after sampling error")
        raise
    else:
        if slot is not None:
            if (not blocks_parallel() and bulk is not None and slot.graph is not None and not slot.disabled
                    and not slot.partial_krea and not slot.partial_native_stage):
                # Recheck every weight stamp and input signature before replay.
                # The loader evicts this dormant graph before weight mutation
                # or a competing memory request.
                bulk.graph = slot
            else:
                slot.clear()
    finally:
        _SLOT.reset(token)


def discard_resident_graph(model=None):
    slot = _SLOT.get()
    if slot is not None and slot.key is not None:
        if model is None or slot.key[0] in (id(model), id(getattr(model, "diffusion_model", None))):
            slot.disable()


def graph_scope_active():
    slot = _SLOT.get()
    if slot is None or slot.disabled:
        return False
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    return not blocks_parallel()


def graph_replay_ready():
    slot = _SLOT.get()
    return slot is not None and not slot.disabled and slot.graph is not None


def native_graph_block_ready(block):
    slot = _SLOT.get()
    return (slot is not None and not slot.disabled and slot.partial_native_stage
            and slot.graph is not None and slot.native_stage_block_ref is not None
            and slot.native_stage_block_ref() is block)


def release_graph_for_pressure(device, required, free_memory):
    """Release optional completed graph ownership before model eviction."""
    slot = _SLOT.get()
    if (slot is None or (slot.graph is None and slot.stage_mirror is None) or slot.stream is None
            or slot.stream.device != device or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(device) == slot.stream):
        return False
    if free_memory(device) >= required:
        return False
    slot.disable()
    return True


@contextmanager
def graph_candidate(enabled):
    token = _CANDIDATE.set(enabled)
    try:
        yield
    finally:
        _CANDIDATE.reset(token)


def model_stamp(model, device, *, krea=False, extra_namespaces=(), allow_cpu=False):
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(model):
        return None
    stamps, owners = [], []
    for child in model.modules():
        namespace = type(child).__module__
        if (not (namespace in ("backend.nn.flux", "backend.nn.lumina", "backend.operations", "backend.operations_mixed_precision")
                 or krea and namespace == "backend.nn.krea"
                 or namespace in extra_namespaces or namespace.startswith("torch.nn.modules."))
                or any(name in vars(child) for name in ("forward", "_forward", "forward_orig", "process_img"))
                or getattr(child, "weight_function", None) or getattr(child, "bias_function", None)
                or getattr(child, "forge_force_cast_weights", False) or getattr(child, "weight_scale", None) is not None):
            return None
        stamps.append((id(child), type(child), type(child).forward))
        owners.append(weakref.ref(child))
    for name, value in (*model.named_parameters(), *model.named_buffers()):
        if ((value.device != device and not (allow_cpu and value.device.type == "cpu"
                                                and type(value) is torch.nn.Parameter))
                or value.requires_grad):
            return None
        owners.append(weakref.ref(value))
        if type(value) is QuantizedTensor:
            p = value._params
            if (value._layout_cls != "TensorWiseINT8Layout" or type(p) is not TensorWiseINT8Layout.Params
                    or not p.is_weight or p.transposed or getattr(p,"tiled",False) or p.orig_dtype not in (torch.float16, torch.bfloat16)
                    or value._qdata.device != device or p.scale.device != device):
                return None
            raw, scale = tensor_stamp(value._qdata, storage=True), tensor_stamp(p.scale, storage=True)
            if raw is None or scale is None:
                return None
            owners.extend((weakref.ref(value._qdata), weakref.ref(p.scale)))
            stamp = (id(value), raw, scale, p.orig_dtype, tuple(p.orig_shape), p.convrot, p.convrot_groupsize)
        else:
            stamp = tensor_stamp(value, storage=True)
            if stamp is None:
                return None
        stamps.append((name, stamp))
    return tuple(stamps), tuple(owners)


_SAFE_OPTIONS = {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices", "sampling_sigmas"}
_INCOMPATIBLE_FLAGS = ("invariant_cache_mib", "weight_prefetch_mib", "shared_activation_quantization",
                       "fused_denoiser_pointwise", "native_int8_mlp_activation", "flux_fused_qk_rope",
                       "native_lumina_gqa", "native_krea_gqa", "target_only_output_head",
                       "native_token_assembly", "segmented_int8_linear", "pack_int8_gate_up", "pack_int8_qkv",
                       "fused_flux_residual", "fused_flux_attention_assembly", "fused_flux_rms_rope_assembly", "nunchaku_rope_cache", "assembled_condition_cache", "remaining_experiments")


def try_resident_graph(model, x, t, context, options, extra):
    slot = _SLOT.get()
    if slot is None or slot.disabled:
        return None

    def decline():
        discard_resident_graph()
        return None

    if not _CANDIDATE.get():
        return decline()
    from backend.args import args, dynamic_args
    from backend import attention
    from backend.performance import profiler_enabled, record_region
    from backend.nn.flux import IntegratedFluxTransformer2DModel
    from backend.nn.lumina import NextDiT
    from backend.nn.krea import SingleStreamDiT
    from backend.model_specific.krea.krea_txt2img import experiment
    if type(model) is SingleStreamDiT and experiment("krea_txt2img_partial_graph"):
        # The whole denoiser cannot fit a typical 8 GiB device. The native
        # Krea loop may capture one resident block instead.
        return None
    from backend.execution.stages.native_stage_graph import enabled as stage_graph_enabled, native_stage_graph_inputs
    if stage_graph_enabled() and native_stage_graph_inputs(model, x, options, extra):
        # The normal stage loop owns the individual resident block.
        return None
    if (type(model) not in (IntegratedFluxTransformer2DModel, NextDiT)
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim != 4 or x.shape[0] != 1
            or x.dtype not in (torch.float16, torch.bfloat16) or torch.is_grad_enabled()
            or torch.is_autocast_enabled(x.device.type) or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(x.device) < (8, 0)
            or profiler_enabled() or dynamic_args.ref_latents or dynamic_args.context_handler is not None
            or getattr(model, "_multi_gpu_shard_devices", None) or attention.attention_function is not attention.attention_pytorch
            or type(options) is not dict or options.keys() - _SAFE_OPTIONS or extra.keys() - {"y", "guidance"}):
        return decline()
    values = dict(x=x, t=t, context=context, **extra)
    values.update({"option:" + k: v for k, v in options.items()})
    if any(type(v) is torch.Tensor and v.device != x.device for v in values.values()):
        return decline()
    signature = input_signature(values)
    if signature is None:
        return decline()
    weights = model_stamp(model, x.device)
    if weights is None:
        return decline()
    stamps, owners = weights
    key = (id(model), stamps, signature)

    def invoke(inputs):
        kwargs = {k: inputs[k] for k in extra}
        transformer_options = {k: inputs["option:" + k] for k in options}
        from backend.performance.performance_profile import suppress_features
        from backend.sampling.invariant_cache import sampling_invariant_scope
        # Graph capture must not observe a cached tensor from another step,
        # a prefetch stream or a compiler/quantization experiment. Suppression
        # is local to this invocation, not a mutation of process-wide flags.
        with suppress_features(_INCOMPATIBLE_FLAGS), sampling_invariant_scope(0):
            return model(inputs["x"], inputs["t"], context=inputs["context"], control=None,
                         transformer_options = transformer_options, **kwargs)

    with record_region("forge::resident_denoiser_graph"):
        return slot.run(key, x.device, values, invoke, owners=owners)


def krea_graph_plan(model, x, options):
    from backend.model_specific.krea.krea_txt2img import current_text_sampling, experiment
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.nn.krea import SingleStreamBlock
    from backend.performance import profiler_enabled
    from backend import attention
    slot = _SLOT.get()
    state = current_text_sampling()
    if (slot is None or slot.disabled or not _CANDIDATE.get()
            or state is None or state.model is not model or not state.immutable()
            or not experiment("krea_txt2img_partial_graph") or batch_guard_active()
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim != 3 or x.shape[0] != 1
            or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_contiguous()
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or torch.version.hip or torch.cuda.get_device_capability(x.device) < (8, 0)
            or profiler_enabled() or attention.attention_function is not attention.attention_pytorch
            or type(options) is not dict or options.keys() - _SAFE_OPTIONS):
        if slot is not None and slot.partial_krea and slot.key is not None:
            slot.disable()
        return None
    from backend.args import args
    from backend.performance.performance_profile import feature_value
    from backend.model_specific.krea.krea_transfer_policy import graph_worth_trying
    from backend.memory.transfer.prefetch_runtime import retained_transfer_bytes
    from backend import memory_management
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.execution.graphs.graph_span_policy import choose_span, enough_graph_memory, graph_span_limit
    coexist = experiment("experimental_memory_optimizations")
    budget = memory_management.runtime_prefetch_budget(feature_value(args, "weight_prefetch_mib", 0) * 1024**2)
    free = cuda_free_bytes(x.device)
    if coexist:
        from backend.execution.workspace.batch_runtime import workspace_margin
        margin = workspace_margin(x.numel() // x.shape[-1], x.shape[-1],
                                  max(b.mlp.gate.out_features for b in model.blocks), x.element_size())
        # The graph is optional; preserve native activation and transfer reserves.
        margin = max(_HEADROOM, margin or _HEADROOM)
        slot.capture_margin = margin + budget
        admitted = enough_graph_memory(free, slot.budget, margin, budget, captured=slot.graph is not None)
    else:
        offloaded = any(p.device != x.device for p in model.parameters())
        admitted = graph_worth_trying(offloaded=offloaded, prefetch_budget=budget,
                                     staging_active = retained_transfer_bytes() > 0,
                                     enough_headroom = slot.graph is not None or free >= slot.budget + _HEADROOM)
    if not admitted:
        if slot.partial_krea and slot.key is not None:
            slot.disable()
        return None
    if slot.key is not None:
        if not slot.partial_krea:
            slot.disable()
            return None
        span = slot.key[1]
        if isinstance(span, tuple) and len(span) == 2 and 0 <= span[0] < span[1] <= len(model.blocks):
            return span
        slot.disable()
        return None
    # Exactly one span and one graph pool. Weight pointers must already be
    # stable and resident; no speculative placement to make a graph eligible.
    if coexist:
        eligible = [type(block) is SingleStreamBlock and model_stamp(block, x.device, krea=True) is not None
                    for block in model.blocks]
        return choose_span(eligible, maximum=graph_span_limit(free, slot.budget, margin, budget,
                                                               maximum=len(eligible)-1))
    for index, block in enumerate(model.blocks):
        if type(block) is SingleStreamBlock and model_stamp(block, x.device, krea=True) is not None:
            return index, index + 1
    return None


def try_krea_block_graph(model, block, index, x, tvec, freqs, options):
    return try_krea_span_graph(model, (index, index + 1), x, tvec, freqs, options)


def try_krea_span_graph(model, span, x, tvec, freqs, options):
    from backend.model_specific.krea.krea_txt2img import suspend_text_sampling
    from backend.performance.performance_profile import suppress_features
    from backend.sampling.invariant_cache import sampling_invariant_scope
    from backend.performance import record_region
    slot = _SLOT.get()
    if slot is None or slot.disabled:
        return None
    from backend.nn.krea import SingleStreamBlock
    blocks = tuple(model.blocks[i] for i in range(*span))
    if not blocks or any(type(block) is not SingleStreamBlock for block in blocks):
        slot.disable()
        return None
    stamps = [model_stamp(block, x.device, krea=True) for block in blocks]
    if any(stamp is None for stamp in stamps):
        slot.disable()
        return None
    weights = tuple(stamp[0] for stamp in stamps)
    owners = tuple(owner for stamp in stamps for owner in stamp[1])
    # Krea block consumes only x, modulation, rotary frequencies and no mask.
    # Preserve native options for the already-audited scalar/list/tensor fields.
    values = dict(x=x, tvec=tvec.contiguous(), freqs=freqs.contiguous())
    values.update({"option:" + k: v for k, v in options.items()})
    if any(type(v) is torch.Tensor and v.device != x.device for v in values.values()):
        slot.disable()
        return None
    signature = input_signature(values)
    if signature is None:
        slot.disable()
        return None
    key = (id(model), span, weights, signature)
    slot.partial_krea = True
    slot.conservative_warmup = len(blocks) > 2

    def invoke(inputs):
        transformer_options = {k: inputs["option:" + k] for k in options}
        # SingleStreamBlock mutates its residual. Clone the static input on
        # EVERY execution, so graph replay cannot accumulate old residuals.
        from backend.memory.transfer.weight_prefetch import suspend_weight_prefetch
        with suppress_features((*_INCOMPATIBLE_FLAGS, "memory_safeguards")), sampling_invariant_scope(0), suspend_text_sampling(), suspend_weight_prefetch():
            output = inputs["x"].clone()
            for block in blocks:
                output = block(output, inputs["tvec"], inputs["freqs"], None,
                               transformer_options = transformer_options)
            return output

    with record_region("forge::krea_txt2img_partial_graph"):
        return slot.run(key, x.device, values, invoke, owners=owners)
