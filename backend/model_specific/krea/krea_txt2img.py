"""Request-scoped Krea txt2img memory improvements, never reference editing."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
import torch.nn.functional as F

MIB = 1024**2
_ACTIVE = ContextVar("forge_krea_txt2img", default=None)
_SCRATCH = ContextVar("forge_krea_txt2img_scratch", default=None)


def prompt_token_bound(positive, negative, multicond_type, composition_type, schedule_type):
    """Inspect every scheduled native condition, not prompt characters."""
    if type(positive) is not multicond_type:
        return None
    schedules = []
    for row in positive.batch:
        if not isinstance(row, list) or len(row) != 1 or type(row[0]) is not composition_type or row[0].weight != 1.0:
            return None
        schedules.append(row[0].schedules)
    if negative is not None:
        if not isinstance(negative, list):
            return None
        schedules.extend(negative)
    lengths = []
    for schedule in schedules:
        if not isinstance(schedule, list) or not schedule:
            return None
        for item in schedule:
            if type(item) is not schedule_type:
                return None
            value = item.cond
            if (type(value) is not torch.Tensor or value.ndim != 3
                    or tuple(value.shape[1:]) != (12, 2560)
                    or not 0 < value.shape[0] <= 16384):
                return None
            lengths.append(value.shape[0])
    return max(lengths, default=None)


class TextSampling:
    def __init__(self, patcher, tokens):
        self.patcher = patcher
        self.model = patcher.model.diffusion_model
        self.revision = patcher.patches_uuid
        self.tokens = tokens
        self.fusion_observed = None
        self.modulation_misses = 0
        self.prefetch_offloaded = None
        self.prefetch_placement = None

    def immutable(self):
        p = self.patcher
        return (p.patches_uuid == self.revision and not p.patches and not p.backup
                and not p.weight_wrapper_patches and not p.object_patches
                and not p.object_patches_backup and not p.force_cast_weights)


def current_text_sampling():
    state = _ACTIVE.get()
    if state is not None:
        from backend.args import dynamic_args
        if (dynamic_args.ref_latents or dynamic_args.is_referencing
                or dynamic_args.context_handler is not None
                or state.patcher.patches_uuid != state.revision):
            return None
    return state


def _admit(sampler, p, x, conditioning, uncond):
    from backend.args import args, dynamic_args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.nn.krea import SingleStreamDiT
    from backend.modules.k_model import KModel
    from backend.sampling.invariant_cache import cache_dependencies_safe
    patcher = sampler.model_wrap.inner_model.forge_objects.unet
    if type(patcher.model) is not KModel or type(patcher.model.diffusion_model) is not SingleStreamDiT:
        return None
    from modules import prompt_parser, script_callbacks
    from modules.processing import StableDiffusionProcessingTxt2Img
    from modules.runtime.memory.memory_admission import sampling_callbacks_safe, script_callbacks_safe
    from modules.paths_internal import extensions_builtin_dir

    if (type(p) is not StableDiffusionProcessingTxt2Img or getattr(p, "is_hr_pass", False)
            or getattr(p, "refiner_checkpoint", None)
            or not x.is_cuda or not single_gpu_flag("memory_safeguards")
            or getattr(args, "deterministic", False)
            or any(getattr(args, name, False) for name in ("gpu_only", "highvram", "novram"))
            or dynamic_args.ref_latents or dynamic_args.is_referencing or dynamic_args.context_handler is not None
            or getattr(patcher.model.diffusion_model, "_multi_gpu_shard_devices", None)
            or patcher.controlnet_linked_list is not None or patcher.extra_concat_condition is not None
            or patcher.object_patches or patcher.extra_model_patchers_during_sampling
            or set(patcher.model_options) - {"transformer_options"}
            or set(patcher.model_options.get("transformer_options", {})) - {"sampling_sigmas"}
            or getattr(sampler.func, "__module__", None) not in ("k_diffusion.sampling", "modules.sd_samplers_timesteps_impl")
            or not sampling_callbacks_safe(script_callbacks.callback_map,
                ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg"), extensions_builtin_dir)
            or not script_callbacks_safe(getattr(p, "scripts", None), getattr(p, "script_args", ()),
                ("process_before_every_sampling",), extensions_builtin_dir)
            or not cache_dependencies_safe(patcher.model.diffusion_model)):
        return None
    tokens = prompt_token_bound(conditioning, uncond, prompt_parser.MulticondLearnedConditioning,
                                 prompt_parser.ComposableScheduledPromptConditioning,
                                 prompt_parser.ScheduledPromptConditioning)
    return TextSampling(patcher, tokens) if tokens is not None else None


def krea_txt2img_sampling(fn):
    @wraps(fn)
    def run(self, p, x, conditioning, unconditional_conditioning, *args, **kwargs):
        state = _admit(self, p, x, conditioning, unconditional_conditioning) if x.is_cuda else None
        token = _ACTIVE.set(state)
        try:
            result = fn(self, p, x, conditioning, unconditional_conditioning, *args, **kwargs)
            if state is not None and state.immutable():
                from backend.model_specific.krea.krea_transfer_policy import record_fusion
                # One vote per completed sampler, covering all observed CFG
                # branches. Local per-step reuse must not bias fresh placement.
                record_fusion(state.model, state.revision, state.fusion_observed is True)
            return result
        finally:
            _ACTIVE.reset(token)
    return run


@contextmanager
def suspend_text_sampling():
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def experiment(name):
    from backend.args import args
    from backend.performance.performance_profile import feature_value
    return (current_text_sampling() is not None and getattr(args, "experimental_performance", False)
            and feature_value(args, name))


def live_reserve(shape, patch, width, mlp_width, element, text_tokens):
    """Conservative single-block working-set estimate, independent of weight storage."""
    if len(shape) not in (4, 5) or min(shape) <= 0 or min(patch, width, mlp_width, element, text_tokens) <= 0:
        return 0
    if len(shape) == 5 and shape[2] != 1:
        return 0
    h, w = shape[-2:]
    rows = shape[0] * (((h + patch - 1) // patch) * ((w + patch - 1) // patch) + text_tokens)
    main = rows * (4 * width + 2 * mlp_width) * element
    # Text fusion processes twelve language taps before projecting to main width.
    text = shape[0] * text_tokens * 12 * (4 * 2560 + 2 * 6912) * element
    return max(main, text) + max(width * mlp_width, width * width) + 256 * MIB


def prefetch_targets(offloaded, index, deep, *, distance=3):
    """Skip resident stages while preserving execution order and bounded lookahead."""
    from backend.memory.transfer.prefetch_lookahead_policy import eligible_targets
    return list(eligible_targets(offloaded, index, deep, distance=distance))


from backend.execution.workspace.activation_workspace import ActivationScratch


@contextmanager
def activation_scratch_scope(enabled):
    token = _SCRATCH.set(ActivationScratch() if enabled else None)
    try:
        yield
    finally:
        _SCRATCH.reset(token)


def clear_activation_scratch():
    scratch = _SCRATCH.get()
    if scratch is not None:
        scratch.clear()


def retained_txt2img_scratch_bytes():
    scratch = _SCRATCH.get()
    return scratch.bytes if scratch is not None else 0


def staged_swiglu(x, hidden_width, out_width, rows, project, scratch):
    """Stage each projection once, tile only its token-axis activation work."""
    flat = x.reshape(-1, x.shape[-1])
    count = flat.shape[0]
    if rows < 1 or not count:
        raise ValueError("Invalid SwiGLU tile geometry")
    with scratch.borrow(flat, (count, hidden_width)) as hidden:
        def store_gate(start, stop, part):
            hidden[start:stop].copy_(F.silu(part, inplace=True))

        def multiply_up(start, stop, part):
            hidden[start:stop].mul_(part)

        project("gate", flat, rows, store_gate)
        project("up", flat, rows, multiply_up)
        out = flat.new_empty((count, out_width))
        project("down", hidden, rows, lambda start, stop, part: out[start:stop].copy_(part))
    return out.reshape(*x.shape[:-1], out_width)


def _native_projections(module, x):
    from backend.ops.lora import native_weight_only_int8
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.operations import _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, weights_manual_cast

    layers = (module.gate, module.up, module.down)
    return (cache_dependencies_safe(module) and F.linear is _NATIVE_TORCH_LINEAR
            and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
            and all(is_native_mixed_linear(m) and native_weight_only_int8(m)
                    and not m.weight_function and not m.bias_function
                    and m.bias is None and m.weight.dtype == x.dtype
                    and m.weight.device.type in ("cpu", "cuda")
                    and (m.weight.device.type == "cpu" or m.weight.device == x.device)
                    and m.weight._qdata.dtype == torch.int8 and m.weight._qdata.is_contiguous()
                    and getattr(m.weight._params, "convrot_groupsize", 256) == 256
                    for m in layers))


def owned_swiglu(module, x, gate, up):
    """Avoid the third wide activation only on audited native projection outputs."""
    if (current_text_sampling() is not None and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()
            and not torch.is_autocast_enabled(x.device.type)
            and type(gate) is torch.Tensor and type(up) is torch.Tensor
            and gate.is_contiguous() and up.is_contiguous() and gate.shape == up.shape
            and gate.untyped_storage().data_ptr() != up.untyped_storage().data_ptr()
            and _native_projections(module, x)):
        return F.silu(gate, inplace=True).mul_(up)
    return None


def try_bounded_swiglu(module, x):
    if (not experiment("krea_txt2img_bounded_swiglu") or type(x) is not torch.Tensor
            or not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or not _native_projections(module, x)):
        return None
    from backend import memory_management
    from backend.operations import weights_manual_cast, main_stream_worker
    from backend.quant_ops import QuantizedTensor
    from backend.performance import record_region
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active
    # The constrained batch path has a separate bounded admission policy.
    if batch_guard_active():
        return None
    count = x.numel() // x.shape[-1]
    hidden_width = module.gate.out_features
    row_bytes = hidden_width * x.element_size()
    rows = max(32, (8 * MIB // max(1, row_bytes)) // 32 * 32)
    if count <= rows or count > 32768:
        return None
    # Leave existing staging/activation reservations intact. Never load all
    # three weights simultaneously just to tile the hidden activations.
    transfer = max(m.weight._qdata.numel() + m.weight._params.scale.numel() * 4
                   for m in (module.gate, module.up, module.down))
    need = count * (hidden_width + module.down.out_features) * x.element_size() + transfer + 24 * MIB
    native_need = need + count * hidden_width * x.element_size()
    from backend.memory.pressure.optional_memory_policy import use_bounded_workspace
    if not use_bounded_workspace(x.device, native_need, need, 384 * MIB):
        return None
    scratch = _SCRATCH.get()
    if scratch is None:
        scratch = ActivationScratch(0)
    else:
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes
        from backend.sampling.invariant_cache import retained_invariant_bytes
        from backend.quantization.layouts.activation_quantization import retained_activation_bytes
        other = retained_transfer_bytes() + retained_invariant_bytes() + retained_activation_bytes() - scratch.bytes
        scratch.trim(min(32 * MIB, max(0, request_workspace_cap() - other)))

    def project(name, source, tile, consume):
        layer = getattr(module, name)
        weight, bias, signal = weights_manual_cast(layer, x=None, dtype=layer.weight.dtype,
                                                   device = source.device, bias_dtype=source.dtype)
        weight = weight.to(dtype=source.dtype)
        with main_stream_worker(weight, bias, signal):
            if not isinstance(weight, QuantizedTensor):
                raise RuntimeError("Native Krea INT8 placement changed during tiled execution")
            for start in range(0, source.shape[0], tile):
                stop = min(start + tile, source.shape[0])
                part = F.linear(source[start:stop], weight, bias)
                consume(start, stop, part)
                del part

    try:
        with record_region("forge::krea_txt2img_bounded_swiglu"):
            return staged_swiglu(x, hidden_width, module.down.out_features, rows, project, scratch)
    except torch.OutOfMemoryError:
        pass
    scratch.clear()
    memory_management.soft_empty_cache(force=True)
    return None


def try_bounded_text_fusion(module, x, options):
    """Bound independent layer taps without retransferring offloaded matrices."""
    if (not experiment("krea_fit_text_fusion") or type(x) is not torch.Tensor
            or not x.is_cuda or not x.is_contiguous() or x.ndim != 3
            or x.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active
    from backend.nn.krea import TextFusionTransformer, TextFusionBlock, Attention, SwiGLU, attention_function, attention_pytorch
    from backend.sampling.invariant_cache import cache_dependencies_safe
    state = current_text_sampling()
    if (state is None or not state.immutable() or state.model.txtfusion is not module
            or type(module) is not TextFusionTransformer or not single_gpu_flag("direct_full_area_cfg")
            or batch_guard_active() or attention_function is not attention_pytorch
            or type(options) is not dict or options.keys() - {"cond_or_uncond", "sigmas", "cond_mark",
                                                               "cond_indices", "uncond_indices", "sampling_sigmas"}
            or not module.layerwise_blocks or not cache_dependencies_safe(module)
            or not all(type(b) is TextFusionBlock and type(b.attn) is Attention and type(b.mlp) is SwiGLU
                       for b in module.layerwise_blocks)
            or any(p.device != x.device for p in module.layerwise_blocks.parameters())
            or any(p.device != x.device for p in module.layerwise_blocks.buffers())
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   for m in module.layerwise_blocks.modules())):
        return None
    from backend.memory.placement.model_fit import layerwise_chunks, text_fusion_chunk
    hidden = max(b.mlp.gate.out_features for b in module.layerwise_blocks)
    chunk = text_fusion_chunk(x.shape[0], x.shape[1], x.shape[2], hidden, x.element_size())
    if not 0 < chunk < x.shape[0]:
        return None
    # Keep full native GEMMs when their workspace fits. The clone is
    # charged to the bounded alternative, not hidden in the estimate.
    per_layer = x.shape[1] * (4 * x.shape[2] + 2 * hidden) * x.element_size()
    from backend.memory.pressure.optional_memory_policy import use_bounded_workspace
    if not use_bounded_workspace(x.device, x.shape[0] * per_layer,
                                 x.numel() * x.element_size() + chunk * per_layer, 384 * MIB):
        return None
    from backend.performance import record_region
    from backend import memory_management
    try:
        with record_region("forge::krea_bounded_layerwise_fusion"):
            return layerwise_chunks(x, module.layerwise_blocks, chunk,
                                    lambda block, part: block(part, mask=None, transformer_options=options))
    except torch.OutOfMemoryError:
        pass
    clear_activation_scratch()
    memory_management.soft_empty_cache(force=True)
    return None


def query_tiled_gqa(q, k, v, rows):
    """All keys remain visible; only query rows and KV head groups are tiled."""
    if rows < 1:
        raise ValueError("Invalid attention tile size")
    b, heads, length, width = q.shape
    groups = k.shape[1]
    repeat = heads // groups
    out = q.new_empty((b, length, heads, v.shape[-1]))
    for g in range(groups):
        first, last = g * repeat, (g + 1) * repeat
        keys = k[:, g:g + 1].expand(-1, repeat, -1, -1)
        values = v[:, g:g + 1].expand(-1, repeat, -1, -1)
        for start in range(0, length, rows):
            stop = min(start + rows, length)
            part = F.scaled_dot_product_attention(q[:, first:last, start:stop], keys, values, dropout_p=0.0)
            out[:, start:stop, first:last].copy_(part.transpose(1, 2))
            del part
    return out.reshape(b, length, heads * v.shape[-1])


def bounded_attention_after_oom(q, k, v):
    from backend import memory_management
    from backend.kernels.attention.native_gqa import grouped_attention
    from backend.performance import record_region
    try:
        return grouped_attention(q, k, v)
    except torch.OutOfMemoryError:
        pass
    clear_activation_scratch()
    memory_management.soft_empty_cache(force=True)
    rows = min(256, q.shape[2])
    while True:
        try:
            with record_region("forge::krea_txt2img_tiled_attention"):
                return query_tiled_gqa(q, k, v, rows)
        except torch.OutOfMemoryError:
            if rows <= 1:
                raise
        memory_management.soft_empty_cache(force=True)
        rows = max(1, rows // 2)


def gated_attention_output(out, gate):
    """Reuse owned sigmoid output; never mutate the packed gate or SDPA result."""
    if (type(out) is not torch.Tensor or type(gate) is not torch.Tensor
            or not out.is_cuda or out.shape != gate.shape or out.dtype != gate.dtype
            or out.device != gate.device or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(out.device.type)):
        return None
    from backend.kernels.fusion.fused_pointwise import fusion_enabled, sigmoid_gate
    if fusion_enabled(out):
        return sigmoid_gate(out, gate)
    return torch.sigmoid(gate).mul_(out)


def final_image_queries(model, x, text_tokens, options):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.nn.krea import SingleStreamBlock, Attention, SwiGLU
    from backend.attention import attention_function, attention_pytorch
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active
    state = current_text_sampling()
    if (state is None or state.model is not model or not state.immutable()
            or not single_gpu_flag("krea_final_image_queries") or batch_guard_active()
            or not 0 < text_tokens < x.shape[1] or not x.is_cuda or x.shape[0] != 1
            or x.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or attention_function is not attention_pytorch or not model.blocks
            or type(options) is not dict or options.keys() - {"cond_or_uncond", "sigmas", "cond_mark",
                                                              "cond_indices", "uncond_indices", "sampling_sigmas"}):
        return False
    block = model.blocks[-1]
    return (type(block) is SingleStreamBlock and type(block.attn) is Attention and type(block.mlp) is SwiGLU
            and cache_dependencies_safe(block))
