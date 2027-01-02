"""Load-time CPU INT8 coalescing; combined GPU execution is transient."""
from collections import Counter

import torch

from backend.quantization.packing.projection_packing import coalesce_rows_many, joined_rows_many, MAX_PACK_BYTES


def _operand(layer, *, allow_lora=False):
    from backend.quant_ops import QUANT_ALGOS, QuantizedTensor, TensorWiseINT8Layout
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.operations_mixed_precision import is_native_mixed_linear
    if (not is_native_mixed_linear(layer)
            or getattr(layer, "layout_type", None) != "TensorWiseINT8Layout"
            or not cache_dependencies_safe(layer)
            or layer.bias_function or layer._full_precision_mm
            or getattr(layer, "forge_force_cast_weights", False)
            or getattr(layer, "input_scale", None) is not None
            or QUANT_ALGOS.get(getattr(layer, "quant_format", None), {}).get("quantize_input", True)):
        return None
    if layer.weight_function:
        from backend.ops.lora import mixed_int8_activation_lora
        if not allow_lora or mixed_int8_activation_lora(layer) is None:
            return None
    w = layer.weight
    if (type(w) is not QuantizedTensor or w.device.type != "cpu"
            or w._layout_cls != "TensorWiseINT8Layout" or type(w._params) is not TensorWiseINT8Layout.Params):
        return None
    p = w._params
    q, s = w._qdata, p.scale
    if (not p.is_weight or p.transposed or getattr(p, "tiled", False) or p.convrot_groupsize != 256
            or p.orig_dtype not in (torch.bfloat16, torch.float16)
            or type(q) is not torch.Tensor or q.dtype != torch.int8 or q.device.type != "cpu"
            or not q.is_contiguous() or tuple(q.shape) != (layer.out_features, layer.in_features)
            or not all(n > 0 and n % 16 == 0 for n in q.shape)
            or type(s) is not torch.Tensor or s.device.type != "cpu" or s.dtype != torch.float32
            or not s.is_contiguous() or s.numel() not in (1, q.shape[0])):
        return None
    bias = layer.bias
    if bias is not None and (type(bias) is not torch.nn.Parameter or bias.device.type != "cpu"
                             or bias.dtype != p.orig_dtype or tuple(bias.shape) != (q.shape[0],)):
        return None
    return w, q, s, bias


def _group(layers, *, equal_width=False, allow_lora=False):
    group = tuple(_operand(layer, allow_lora=allow_lora) for layer in layers)
    if len(group) < 2 or any(item is None for item in group):
        return None
    first = group[0]
    params = first[0]._params
    for w, q, _, bias in group[1:]:
        if (q.shape[1] != first[1].shape[1] or (equal_width and q.shape != first[1].shape)
                or w._params.orig_dtype != params.orig_dtype or w._params.convrot != params.convrot
                or (bias is None) != (first[3] is None)):
            return None
    return group


def _pair(first, second):
    return _group((first, second), equal_width=True)


def pack_offloaded_gate_up(patcher, offloaded):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.args import args
    pack_mlp = single_gpu_flag("pack_int8_gate_up")
    pack_attention = single_gpu_flag("pack_int8_qkv")
    if (not offloaded or not (pack_mlp or pack_attention)
            or patcher.force_cast_weights or patcher.object_patches):
        return
    if patcher.weight_wrapper_patches:
        from backend.ops.lora import native_lora_residency_eligible
        if not native_lora_residency_eligible(patcher):
            return
    from backend.nn.lumina import FeedForward, NextDiT
    from backend.nn.flux import YakMLP, IntegratedFluxTransformer2DModel
    from backend.nn.krea import Attention as KreaAttention, SwiGLU, SingleStreamDiT
    from backend.nn.anima import Anima, SelfCrossAttention
    from backend.quantization.layouts.quantized_storage import _layout_types
    from backend.modules.k_model import KModel
    from backend.sampling.invariant_cache import cache_dependencies_safe
    layout_types = _layout_types()
    if layout_types is None:
        return
    from backend.patcher.clip import JointTextEncoder
    from backend.nn.llm.llama import Qwen3_06B, Qwen3_4B, Qwen3_8B, Attention as TextAttention, MLP as TextMLP
    from backend.nn.t5 import IntegratedT5, T5Attention, T5DenseGatedActDense
    text = type(patcher.model) is JointTextEncoder
    from backend.execution.workspace.batch_runtime import batch_guard_active
    if batch_guard_active():
        from backend import memory_management
        if (text or type(patcher.model) is not KModel
                or type(patcher.model.diffusion_model) is not SingleStreamDiT
                or memory_management.host_pressure_level() > 0):
            return
    allowed_parents = None
    if text:
        if not single_gpu_flag("remaining_experiments") or not offloaded:
            return
        root = patcher.model
        if (root._forward_hooks or root._forward_pre_hooks
                or any(name in vars(root) for name in ("forward", "_forward", "_call_impl"))):
            return
        allowed_parents = {id(child) for encoder in root.children()
                           if type(encoder) in (Qwen3_06B, Qwen3_4B, Qwen3_8B, IntegratedT5)
                           and cache_dependencies_safe(encoder)
                           for child in encoder.modules()}
        pairs = {TextMLP: ("gate_proj", "up_proj"),
                 T5DenseGatedActDense: ("wi_0", "wi_1")} if pack_mlp else {}
        if pack_attention:
            pairs.update({TextAttention: ("q_proj", "k_proj", "v_proj"),
                          T5Attention: ("q", "k", "v")})
    else:
        if (type(patcher.model) is not KModel
                or type(patcher.model.diffusion_model) not in (Anima, IntegratedFluxTransformer2DModel, NextDiT, SingleStreamDiT)
                or not cache_dependencies_safe(patcher.model.diffusion_model)):
            return
        pairs = {FeedForward: ("w1", "w3"), YakMLP: ("gate_proj", "up_proj"), SwiGLU: ("gate", "up")} if pack_mlp else {}
        if pack_attention:
            pairs[KreaAttention] = ("wq", "wk", "wv", "gate")
    from backend.memory.placement.cold_placement import candidate_parent_names
    offloaded_names = {entry[1] for entry in offloaded}
    candidate_parents = candidate_parent_names(offloaded_names)
    identities = storage_counts = None
    from backend.memory.placement.resident_placement import native_transfer_request
    from backend.memory.placement.placement_preparation import phase_priority, should_coalesce
    selective = not text and native_transfer_request(patcher)
    budget = None
    parents = patcher.model.named_modules()
    if selective:
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap
        budget = request_workspace_cap()
        parents = sorted(parents, key=lambda item: phase_priority(item[0]))
    for name, parent in parents:
        if name not in candidate_parents:
            continue
        if text and id(parent) not in allowed_parents:
            continue
        is_anima_attention = not text and pack_attention and type(parent) is SelfCrossAttention
        names = (("q_proj", "k_proj", "v_proj") if parent.is_SelfAttn else ("k_proj", "v_proj")) if is_anima_attention else pairs.get(type(parent))
        if names is None:
            continue
        full_names = [f"{name}.{n}" if name else n for n in names]
        keys = [f"{n}.{key}" for n in full_names for key in ("weight", "bias")]
        if (not all(n in offloaded_names for n in full_names)
                or any(key in patcher.pinned or key in patcher.backup for key in keys)):
            continue
        layers = tuple(getattr(parent, n) for n in names)
        allow_lora = (not text and type(parent) in (KreaAttention, SwiGLU, FeedForward, YakMLP, SelfCrossAttention)
                      and not patcher.weight_inplace_update)
        # Coalesce only unchanged offloaded bases with their exact deferred
        # additive callback. Bias, resident and custom patches stay excluded.
        if any(key in patcher.patches for key in keys):
            from backend.patcher.base import LowVramPatch
            if not allow_lora or any(f"{name}.bias" in patcher.patches for name in full_names):
                continue
            if any(f"{name}.weight" in patcher.patches and not any(
                    type(callback) is LowVramPatch and callback.key == f"{name}.weight"
                    and callback.patches is patcher.patches for callback in getattr(layer, "weight_function", ()))
                    for name, layer in zip(full_names, layers)):
                continue
        group = _group(layers, equal_width=not is_anima_attention
                       and type(parent) not in (KreaAttention, TextAttention, T5Attention),
                       allow_lora = allow_lora)
        if group is None:
            continue
        raw_parts = tuple(item[1] for item in group)
        weight_keys = tuple(f"{n}.weight" for n in full_names)
        joined = joined_rows_many(*raw_parts)
        if joined is not None:
            if getattr(args, "pin_quantized_weights", False):
                patcher.pin_projection_group(weight_keys, joined)
            continue
        if budget is not None and not should_coalesce(group, budget):
            continue
        # Build alias evidence only when a group actually needs repacking.
        # Already coalesced groups and ineligible models avoid this scan.
        if identities is None:
            named = list(patcher.model.named_parameters(remove_duplicate=False))
            identities = Counter(id(p) for _, p in named)
            storage_counts = Counter(p._qdata.untyped_storage().data_ptr() for _, p in named
                                     if type(p) is layout_types[0] and p.device.type == "cpu")
            del named
        if any(identities[id(w)] != 1 or storage_counts[q.untyped_storage().data_ptr()] != 1
               for w, q, _, _ in group):
            continue
        import psutil
        if psutil.virtual_memory().available < 1024**3 + sum(q.numel() for q in raw_parts):
            continue
        views = coalesce_rows_many(*raw_parts)
        if views is None:
            continue
        new = [torch.nn.Parameter(type(w)(view, w._layout_cls, w._params), requires_grad=False)
               for (w, _, _, _), view in zip(group, views)]
        if joined_rows_many(*(w._qdata for w in new)) is None:
            continue
        # Native Parameter detach clones scale metadata, not the qdata view.
        # No packed GPU weight is retained, and the named parameter keys remain.
        for layer, weight in zip(layers, new):
            layer.weight = weight
        if getattr(args, "pin_quantized_weights", False):
            patcher.pin_projection_group(weight_keys, joined_rows_many(*(w._qdata for w in new)))


def try_packed_gate_up(source, first, second, *, allow_lora=False):
    from backend.execution.workspace.batch_runtime import try_batch_optional
    return try_batch_optional(lambda: _try_packed(source, (first, second), "pack_int8_gate_up", equal_width=True, allow_lora=allow_lora),
                              feature="pack_int8_gate_up")


def try_packed_projection_group(source, *layers, allow_lora=False):
    from backend.execution.workspace.batch_runtime import try_batch_optional
    return try_batch_optional(lambda: _try_packed(source, layers, "pack_int8_qkv", contiguous_outputs=True, allow_lora=allow_lora),
                              feature="pack_int8_qkv")


def try_packed_rms_projection_group(source, norm, *layers):
    """Fuse an unmodulated norm only into an already coalesced native group."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
            or not source.is_cuda or torch.cuda.is_current_stream_capturing()):
        return None
    state = current_text_sampling()
    if state is None or not state.immutable():
        return None
    from backend.execution.workspace.batch_runtime import try_readonly_optional
    return try_readonly_optional(
        lambda: _try_packed(source, layers, "pack_int8_qkv", contiguous_outputs=True, rms_norm=norm),
        feature="pack_int8_rms_qkv")


def _try_packed(source, layers, flag, *, equal_width=False, contiguous_outputs=False, allow_lora=False, rms_norm=None):
    if (rms_norm is None and layers
            and type(getattr(layers[0], "weight", None)).__name__ == "ParameterGGUF"):
        from backend.operations_gguf import try_gguf_projection_group
        return try_gguf_projection_group(source, layers, equal_width=equal_width,
                                         contiguous_outputs=contiguous_outputs)
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.args import args
    if (not single_gpu_flag(flag)
            or type(source) is not torch.Tensor or not source.is_cuda or not source.is_contiguous()
            or source.ndim < 2 or not source.shape[-1] or source.requires_grad or torch.is_grad_enabled()
            or torch.is_autocast_enabled(source.device.type) or torch.compiler.is_compiling()
            or torch.cuda.get_device_capability(source.device) < (8, 0)):
        return None
    group = _group(layers, equal_width=equal_width, allow_lora=allow_lora)
    if group is None:
        if (rms_norm is None and single_gpu_flag("experimental_memory_optimizations") and layers
                and getattr(layers[0], "layout_type", None) == "AsymW4A8Int8Layout"):
            from backend.quantization.packing.grouped_projection_packing import try_grouped_projections
            return try_grouped_projections(source, layers, equal_width=equal_width,
                                           contiguous_outputs = contiguous_outputs)
        return None
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_optional_allowance
    guarded = batch_guard_active()
    if guarded:
        from backend.memory.transfer.weight_prefetch import has_prefetched_weights
        if not allow_lora or has_prefetched_weights(layers):
            return None
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    if current_text_sampling() is not None:
        from backend.memory.transfer.weight_prefetch import has_prefetched_weights
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
        from backend.quantization.layouts.activation_quantization import retained_activation_bytes
        from backend.sampling.invariant_cache import retained_invariant_bytes
        if has_prefetched_weights(layers):
            return None
        size = sum(q.numel() + s.numel() * s.element_size()
                   + (0 if b is None else b.numel() * b.element_size()) for _, q, s, b in group)
        allowance = remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                               retained_activation_bytes(), retained_invariant_bytes())
        if size > allowance:
            return None
    loras = None
    if any(layer.weight_function for layer in layers):
        from backend.ops.lora import mixed_int8_activation_lora
        from backend.memory.transfer.weight_prefetch import has_prefetched_weights
        # Prefer staged projections to duplicate packed H2D transfers.
        if has_prefetched_weights(layers):
            return None
        loras = [mixed_int8_activation_lora(layer) if layer.weight_function else [] for layer in layers]
        if any(patches is None for patches in loras):
            return None
    first = group[0]
    raw = joined_rows_many(*(item[1] for item in group))
    if rms_norm is not None and (raw is None or loras is not None or guarded):
        return None
    # Optional gathered destination: copy canonical CPU rows directly into
    # the combined GPU matrix. No second CPU coalescing or intermediate GPU
    # matrix is needed, and the original parameter owners remain unchanged.
    direct = raw is None and single_gpu_flag("experimental_memory_optimizations") and not guarded
    if direct:
        from backend.memory.transfer.weight_prefetch import has_prefetched_weights
        direct = (not has_prefetched_weights(layers)
                  and all(q.is_pinned() and s.is_pinned() and s.is_contiguous()
                          and s.numel() == q.shape[0]
                          and (b is None or (b.is_pinned() and b.is_contiguous()))
                          for _, q, s, b in group))
    m = source.numel() // source.shape[-1]
    widths = tuple(item[1].shape[0] for item in group)
    n, k = sum(widths), first[1].shape[1]
    # Charge the combined output and any copies needed to preserve independent
    # contiguous Q/K/V destinations. No permanently duplicated GPU weights.
    output_bytes = m * n * source.element_size() * (2 if contiguous_outputs else 1)
    required = n * k + m * (k + 4) + output_bytes + n * (4 + source.element_size())
    if loras is not None:
        elem = source.element_size()
        # Charge all adapter casts and resulting projection outputs, plus the
        # largest sequential residual scratch. Retain the original headroom.
        required += sum((up.numel() + down.numel()) * elem for patches in loras for up, down, _ in patches)
        required += sum(m * width * elem for width, patches in zip(widths, loras) if patches)
        required += max((m * (3 * up.shape[0] + down.shape[0]) * elem
                         for patches in loras for up, down, _ in patches), default=0)
    if guarded:
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
        from backend.quantization.layouts.activation_quantization import retained_activation_bytes
        from backend.sampling.invariant_cache import retained_invariant_bytes
        # Bound additional transferred/retained operands separately from
        # temporary outputs, which also must fit the actual live headroom.
        operands = n * k + m * (k + 4) + n * (4 + source.element_size())
        if loras is not None:
            operands += sum((up.numel() + down.numel()) * source.element_size()
                            for patches in loras for up, down, _ in patches)
        available = remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                               retained_activation_bytes(), retained_invariant_bytes())
        if operands > available or batch_optional_allowance(source.device, required) < required:
            return None
    reuse = cached = None
    if (not guarded and loras is None and rms_norm is None
            and single_gpu_flag("experimental_memory_optimizations")
            and (raw is not None or direct)):
        from backend.quantization.packing.packed_projection_reuse import reuse_context
        reuse = reuse_context(source, layers, group)
        if reuse is not None:
            cache, key, stamp = reuse
            cached = cache.get(key, stamp)
    if cached is not None:
        required -= n * k + n * 4 + (n * source.element_size() if first[3] is not None else 0)
    from backend.execution.workspace.compute_capacity import device_compute_capacity
    if ((raw is None and not direct) or n * k > device_compute_capacity(source.device, MAX_PACK_BYTES)
            or source.shape[-1] != k or m <= 2
            or source.dtype != first[0]._params.orig_dtype
            or torch.cuda.mem_get_info(source.device)[0] < 512 * 1024**2 + required):
        return None
    from backend.quantization.packing.native_int8_rows import _cuda_backend, cutlass_eligible, try_native_cutlass
    cuda = _cuda_backend()
    if cuda is None or not all(cutlass_eligible(source, m, width, k, cuda) for width in (*widths, n)):
        return None
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError
    convrot = first[0]._params.convrot
    norm_weight = None
    if rms_norm is not None:
        import math
        if (not convrot or k % 256 or k > cuda._CONVROT_FUSED_MAX_K
                or not cuda._convrot_fused_shared_memory_fits(source.reshape(m, k), k, 256)
                or rms_norm.scale.device != source.device
                or rms_norm.scale.shape != (k,)
                or not isinstance(rms_norm.eps, (int, float))
                or not math.isfinite(rms_norm.eps) or rms_norm.eps <= 0):
            return None
        norm_weight = rms_norm.fp32_weight(source).to(source.dtype)
        if not norm_weight.is_contiguous():
            return None
    if cached is not None:
        weight, scale, bias = cached
    elif direct:
        # One destination, filled in row order, instead of separate copies
        # followed by a GPU concat. Retain source owners through one H2D barrier.
        try:
            weight = torch.empty((n, k), dtype=torch.int8, device=source.device)
            scale = torch.empty((n,), dtype=torch.float32, device=source.device)
            bias = None if first[3] is None else torch.empty((n,), dtype=source.dtype, device=source.device)
        except torch.cuda.OutOfMemoryError as error:
            from backend.memory.recovery.memory_errors import is_device_allocation_oom
            if not is_device_allocation_oom(error, source.device):
                raise
            return None
        offset = 0
        try:
            for (_, q, s, b), width in zip(group, widths):
                weight[offset:offset + width].copy_(q, non_blocking=True)
                scale[offset:offset + width].copy_(s.reshape(-1), non_blocking=True)
                if bias is not None:
                    bias[offset:offset + width].copy_(b, non_blocking=True)
                offset += width
        finally:
            torch.cuda.current_stream(source.device).synchronize()
    else:
        weight = raw.to(source.device)
        scale = torch.cat([s.reshape(-1).expand(width) for (_, _, s, _), width in zip(group, widths)]).to(source.device)
        bias = None if first[3] is None else torch.cat([item[3] for item in group]).to(source.device)
    offset = 0
    checks = []
    for width in widths:
        checks.append((weight[offset:offset + width], scale[offset:offset + width],
                       None if bias is None else bias[offset:offset + width]))
        offset += width
    checks.append((weight, scale, bias))
    try:
        for w, s, z in checks:
            kw = dict(x=source, weight=w, weight_scale=s, bias=z, out_dtype=source.dtype,
                      convrot = convrot, convrot_groupsize=256, input_act=None, input_act_weight=None,
                      input_act_eps = 0.0, residual=None, residual_scale=None)
            if registry.get_capable_backend("int8_linear", kw) != "cuda":
                return None
            kw["x"] = source.reshape(m, k)
            if registry.get_capable_backend("int8_linear", kw) != "cuda":
                return None
    except NoCapableBackendError:
        return None
    from backend.performance import record_region
    if norm_weight is not None:
        from backend.quant_ops import ck
        kw = dict(x=source, weight=weight, weight_scale=scale, bias=bias, out_dtype=source.dtype,
                  convrot=True, convrot_groupsize=256, input_act="rms_norm",
                  input_act_weight = norm_weight, input_act_eps=rms_norm.eps,
                  residual = None, residual_scale=None)
        try:
            if registry.get_capable_backend("int8_linear", kw) != "cuda":
                return None
        except NoCapableBackendError:
            return None
        with record_region("forge::packed_rms_qkv"):
            out = ck.int8_linear(**kw)
    else:
        with record_region("forge::packed_qkv" if contiguous_outputs else "forge::packed_gate_up"):
            out = try_native_cutlass(source, weight, scale, bias, convrot, {}, cuda)
    if out is None:
        if reuse is not None:
            reuse[0].clear()
        return None
    if reuse is not None and cached is None:
        from backend.quantization.packing.packed_projection_reuse import remember_projection
        remember_projection(reuse, layers, group, (weight, scale, bias))
    parts = out.split(widths, dim=-1)
    if loras is not None:
        from backend.ops.lora import apply_activation_space_lora
        return tuple(apply_activation_space_lora(part.contiguous(), source, patches) if patches
                     else part.contiguous() if contiguous_outputs else part
                     for part, patches in zip(parts, loras))
    return tuple(part.contiguous() for part in parts) if contiguous_outputs else parts
