"""Additional explicitly opted-in native resident stage CUDA graphs.

At most one graph per sampler; no allocator migration, mutable prefix
cache or graph retention between batches. CPU-offloaded dense blocks
require the separate fixed-address mirror opt-in. Ordinary look-ahead
continues for other stages; drain owned copies before capture.
Recover only allocation failures after a clean capture exit; invalidated
captures and unknown CUDA errors remain authoritative.
"""
import torch


def enabled():
    from backend.single_gpu_fastpaths import single_gpu_flag
    return (single_gpu_flag("experimental_resident_stage_graphs")
            and single_gpu_flag("remaining_experiments"))


def _lumina_partial_candidate(model, x):
    from backend.nn.lumina import NextDiT, _NATIVE_LUMINA_FORWARD, _NATIVE_LUMINA_PATCHIFY
    return (type(model) is NextDiT and x.ndim == 4 and model.clip_text_pooled_proj is None
            and getattr(model.forward, "__func__", None) is _NATIVE_LUMINA_FORWARD
            and getattr(model.patchify_and_embed, "__func__", None) is _NATIVE_LUMINA_PATCHIFY
            and any(p.device.type == "cpu" for p in model.layers.parameters()))


def native_stage_graph_inputs(model, x, options, extra):
    if not enabled() or type(x) is not torch.Tensor:
        return False
    from backend.args import dynamic_args
    from backend.nn.wan import WanModel
    from backend.nn.qwen21 import QwenImage21Transformer2DModel
    from backend.memory.residency.resident_denoiser_graph import _SAFE_OPTIONS
    from backend.execution.stages.extended_stage_graphs import extended_candidate
    concat = dynamic_args.concat_latent
    wan_input = (type(model) is WanModel and model.model_type == "t2v" and x.ndim == 5
                 and (x.shape[1] == model.in_dim or
                      (x.shape[1] == 16 and model.in_dim == 36
                       and type(concat) is torch.Tensor and concat.ndim == 5
                       and concat.shape[:2] == (1, 20) and concat.shape[2:] == x.shape[2:])))
    native = ((not extra and (wan_input
              or type(model) is QwenImage21Transformer2DModel and x.ndim == 4
              or _lumina_partial_candidate(model, x)))
              or extended_candidate(model, x, extra))
    return (native and x.is_cuda and x.shape[0] == 1
            and not getattr(model, "_multi_gpu_shard_devices", None)
            and not dynamic_args.ref_latents and not dynamic_args.image_slots
            and dynamic_args.context_handler is None
            and type(options) is dict and options.keys() <= _SAFE_OPTIONS)


def graph_model_candidate(model, x, model_options):
    if not enabled():
        return False
    from backend.modules.k_model import KModel
    from backend.single_gpu_fastpaths import schedule_options_safe
    from modules import script_callbacks
    options = model_options.get("transformer_options", {})
    return (type(model) is KModel and model_options.keys() <= {"transformer_options"}
            and schedule_options_safe(options)
            and native_stage_graph_inputs(model.diffusion_model, x, options, {})
            and not any(script_callbacks.callback_map.get(key) for key in
                        ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg")))


def _copies_idle(device):
    """Never begin capture while request-owned asynchronous copies are pending."""
    from backend import memory_management as mm
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    session = current_prefetch_session()
    ordinary = session.ordinary if session is not None else None
    if ordinary is not None and any(not item[2].query() for item in ordinary.pending):
        return False
    target = device.index if device.index is not None else torch.cuda.current_device()
    for owner, streams in mm.STREAMS.items():
        if owner.type == "cuda" and (owner.index if owner.index is not None else torch.cuda.current_device()) == target:
            if any(not stream.query() for stream in streams):
                return False
    return True


def resident_span_count(model, blocks, index, x, *, block_type, native_forward):
    """Choose an exact resident span from live graph and stage headroom."""
    from backend.memory.residency.resident_denoiser_graph import _SLOT, _CANDIDATE, _HEADROOM
    from backend.single_gpu_fastpaths import single_gpu_flag
    slot = _SLOT.get()
    if (slot is None or slot.disabled or not _CANDIDATE.get() or not enabled()
            or not single_gpu_flag("experimental_memory_optimizations") or not 0 <= index < len(blocks)
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim != 3
            or x.shape[0] != 1 or not x.is_contiguous()):
        return 1
    if slot.key is not None:
        return slot.native_stage_span_count if slot.partial_native_stage and slot.key[:2] == (id(model), index) else 1
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.memory.transfer.prefetch_runtime import retained_transfer_bytes
    from backend.execution.graphs.graph_span_policy import graph_span_limit
    maximum = graph_span_limit(cuda_free_bytes(x.device), slot.budget, _HEADROOM,
                               retained_transfer_bytes(), maximum=len(blocks)-index-1, baseline=1)
    if maximum < 2:
        return 1
    from backend.execution.workspace.tokenwise_workspace import resident_plain
    count = 0
    for member in blocks[index:index + maximum]:
        if (type(member) is not block_type or getattr(member.forward, "__func__", None) is not native_forward
                or not resident_plain(member, x)):
            break
        count += 1
    while count > 1 and (id(model), index, count) in slot.native_stage_declined:
        count -= 1
    return max(1, count)


def _run(model, block, index, x, options, prepare, invoke, geometry, prefetch=None, *, blocks=None,
         resident_only=False, compute_like=None, activation_rank=3, extra_namespaces=()):
    from backend import attention
    from backend.performance import profiler_enabled, record_region
    from backend.memory.residency.resident_denoiser_graph import (_SLOT, _CANDIDATE, _SAFE_OPTIONS,
        _INCOMPATIBLE_FLAGS, input_signature, model_stamp, _HEADROOM)
    slot = _SLOT.get()
    if slot is None or slot.disabled or not _CANDIDATE.get() or not enabled():
        return None
    blocks = tuple(blocks) if blocks is not None else (block,)
    count = len(blocks)
    if count < 1 or blocks[0] is not block:
        return None
    candidate = (id(model), index) if count == 1 else (id(model), index, count)
    if candidate in slot.native_stage_declined:
        return None

    def decline():
        # Sticky per sampler. Do not repeatedly scan rejected parameter
        # layouts/geometry on every denoising step. Bound the initial scan.
        if slot.key is not None or slot.partial_native_stage:
            slot.disable()
        else:
            slot.native_stage_declined.add(candidate)
            # A rejection is scoped to this exact candidate, not unrelated stages.
        return None

    if slot.key is not None:
        if not slot.partial_native_stage or slot.key[0] != id(model):
            slot.disable()
            return None
        if slot.key[1] != index or slot.native_stage_span_count != count:
            return None
    from backend.memory.transfer.weight_prefetch import active_weight_prefetch, suspend_weight_prefetch
    from backend.execution.workspace.tokenwise_workspace import resident_plain
    compute_like = x if compute_like is None else compute_like
    if (active_weight_prefetch() is not prefetch
            or prefetch is not None and prefetch.device != x.device
            or type(x) is not torch.Tensor or not x.is_cuda
            or x.ndim != activation_rank or x.shape[0] != 1 or not x.is_contiguous()
            or type(compute_like) is not torch.Tensor or compute_like.device != x.device
            or compute_like.dtype not in (torch.float16, torch.bfloat16)
            or (x.dtype != compute_like.dtype and not
                (resident_only and activation_rank == 5 and x.dtype == torch.float32
                 and compute_like.dtype == torch.float16))
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled(x.device.type)
            or torch.cuda.is_current_stream_capturing() or torch.version.hip
            or torch.cuda.get_device_capability(x.device) < (8, 0) or profiler_enabled()
            or attention.attention_function is not attention.attention_pytorch
            or type(options) is not dict or options.keys() - (_SAFE_OPTIONS | {"block_index", "block_type", "total_blocks"})):
        return decline()
    plan = None
    if count > 1:
        if not all(resident_plain(member, compute_like) for member in blocks):
            return decline()
    elif not resident_plain(block, compute_like):
        if resident_only:
            return decline()
        from backend.execution.graphs.staged_weight_graph import stage_plan
        plan = stage_plan(block, x, slot.budget)
        if plan is None:
            return decline()
    snapshots = tuple(model_stamp(member, x.device, allow_cpu=plan is not None,
                          extra_namespaces=("backend.nn.wan", "backend.nn.qwen21", *extra_namespaces)) for member in blocks)
    if any(snapshot is None for snapshot in snapshots):
        return decline()
    weights = snapshots[0] if count == 1 else (tuple(item[0] for item in snapshots),
                                             tuple(owner for item in snapshots for owner in item[1]))
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.memory.transfer.prefetch_runtime import retained_transfer_bytes
    slot.capture_margin = max(_HEADROOM, getattr(prefetch, "activation_memory_margin", 0)) + retained_transfer_bytes()
    if slot.graph is None:
        if cuda_free_bytes(x.device) < slot.budget - slot.external_bytes + slot.capture_margin:
            return decline()
        if prefetch is not None:
            # Only a viable selected candidate waits for H2D before warmup
            # or capture. Pending allocations stay charged to their owner.
            prefetch.drain_copies_for_capture()
        from backend.sampling.invariant_cache import drain_host_invariant_copy
        drain_host_invariant_copy()
        if not _copies_idle(x.device):
            return decline()
    elif cuda_free_bytes(x.device) < slot.capture_margin:
        return decline()
    from backend.execution.workspace.batch_runtime import try_readonly_optional

    def build_inputs():
        values = prepare()
        values["x"] = x
        for name in _SAFE_OPTIONS & options.keys():
            values["option:" + name] = options[name]
        return {name: value.contiguous() if type(value) is torch.Tensor else value
                for name, value in values.items()}
    values = try_readonly_optional(build_inputs, feature="native_stage_graph_inputs")
    if values is None:
        slot.disable()
        return None
    signature = input_signature(values)
    if signature is None or any(type(v) is torch.Tensor and v.device != x.device for v in values.values()):
        slot.disable()
        return None
    stamps, owners = weights
    metadata = {name: options[name] for name in ("block_index", "block_type", "total_blocks") if name in options}
    layout = None if plan is None else (plan[0], plan[2], plan[3])
    key = (id(model), index, geometry if count == 1 else (*geometry, "span", count),
           tuple(sorted(metadata.items())), stamps, signature, layout)
    if slot.key is not None and (key != slot.key or any(ref() is None for ref in slot.owner_refs)):
        slot.disable()
        return None
    if plan is not None and slot.stage_mirror is None:
        from backend.execution.graphs.staged_weight_graph import allocate_mirror
        mirror = try_readonly_optional(lambda: allocate_mirror(plan, x.device),
                                       feature="staged_weight_graph")
        if mirror is None:
            slot.disable()
            return None
        checked = model_stamp(block, x.device, allow_cpu=True,
                              extra_namespaces=("backend.nn.wan", "backend.nn.qwen21"))
        if checked is None or checked[0] != stamps:
            slot.disable()
            return None
        slot.stage_mirror = mirror
        slot.external_bytes = plan[3]
    slot.partial_native_stage = True
    import weakref
    slot.native_stage_block_ref = weakref.ref(block)
    slot.native_stage_span_count = count

    def call(*args, **kwargs):
        if count > 1:
            value, tail = args[0], args[1:]
            current_options = kwargs.get("transformer_options") if "transformer_options" in kwargs else tail[-1]
            for offset, member in enumerate(blocks):
                current_options["block_index"] = index + offset
                value = member(value, *tail, **kwargs)
            return value
        if slot.stage_mirror is None:
            return block(*args, **kwargs)
        return torch.func.functional_call(block, slot.stage_mirror[1], args, kwargs,
                                          tie_weights = False, strict=False)

    def run(inputs):
        from backend.performance.performance_profile import suppress_features
        from backend.sampling.invariant_cache import sampling_invariant_scope
        from backend.execution.stages.cross_model_invariants import wan_context_scope
        current_options = dict(metadata)
        current_options.update({name[7:]: value for name, value in inputs.items() if name.startswith("option:")})
        with (suppress_features((*_INCOMPATIBLE_FLAGS, "memory_safeguards", "experimental_memory_optimizations", "anima_shared_modulation")),
              sampling_invariant_scope(0), suspend_weight_prefetch(), wan_context_scope(None, None)):
            # Qwen's block updates residuals in place. Warmup/capture and
            # recoverable allocation failures must not mutate caller storage.
            return invoke(inputs, current_options, call)

    with record_region("forge::native_resident_stage_graph"):
        return slot.run(key, x.device, values, run, owners=owners)


def try_wan_stage_graph(model, block, index, x, e, freqs, context, options, *, prefetch=None, span_count=1):
    from backend.nn.wan import WanModel, WanAttentionBlock, _NATIVE_WAN_BLOCK_FORWARD
    if (not enabled() or type(model) is not WanModel or model.model_type != "t2v"
            or type(block) is not WanAttentionBlock
            or getattr(block.forward, "__func__", None) is not _NATIVE_WAN_BLOCK_FORWARD):
        return None

    def prepare():
        return {"e": e, "freqs": freqs, "context": context}

    def invoke(inputs, current_options, call):
        return call(inputs["x"].clone(), e=inputs["e"], freqs=inputs["freqs"],
                     context=inputs["context"], context_img_len=None, transformer_options=current_options)
    members = tuple(model.blocks[index:index + span_count])
    if len(members) != span_count or any(type(member) is not WanAttentionBlock
            or getattr(member.forward, "__func__", None) is not _NATIVE_WAN_BLOCK_FORWARD for member in members):
        return None
    return _run(model, block, index, x, options, prepare, invoke, ("wan",), prefetch, blocks=members)


def try_qwen21_stage_graph(model, block, index, x, mod, pe, segments, prefix, options, *, prefetch=None, span_count=1):
    from backend.nn.qwen21 import (QwenImage21Transformer2DModel, QwenImage21TransformerBlock,
                                   _NATIVE_BLOCK_FORWARD, block_causal_attention)
    if (not enabled() or type(model) is not QwenImage21Transformer2DModel
            or type(block) is not QwenImage21TransformerBlock
            or getattr(block.forward, "__func__", None) is not _NATIVE_BLOCK_FORWARD
            or len(segments) != 2 or segments[0][0] != 0 or segments[0][1] != prefix
            or segments[0][2] is None or segments[1] != (prefix, x.shape[1], None)):
        return None

    def prepare():
        values = {"pe": pe, "mask": segments[0][2], "zero": mod[4]}
        for i, pair in enumerate(mod[:4]):
            for j, value in enumerate(pair):
                values[f"mod:{i}:{j}"] = value
        return values

    length = x.shape[1]

    def invoke(inputs, current_options, call):
        current_mod = tuple(tuple(inputs[f"mod:{i}:{j}"] for j in range(2)) for i in range(4)) + (inputs["zero"],)
        current_segments = [(0, prefix, inputs["mask"]), (prefix, length, None)]
        return call(inputs["x"].clone(), current_mod, inputs["pe"],
                     block_causal_attention(current_segments, current_options), prefix, current_options)
    members = tuple(model.transformer_blocks[index:index + span_count])
    if len(members) != span_count or any(type(member) is not QwenImage21TransformerBlock
            or getattr(member.forward, "__func__", None) is not _NATIVE_BLOCK_FORWARD for member in members):
        return None
    return _run(model, block, index, x, options, prepare, invoke, ("qwen21", prefix, x.shape[1]), prefetch, blocks=members)


def lumina_stage_graph_requested(model, x, options, *, mask, num_tokens, extra):
    """Reserve the existing graph slot only for an ordinary partly offloaded NextDiT."""
    if not enabled() or mask is not None or num_tokens is not None or extra.keys() - {"control"} or extra.get("control") is not None:
        return False
    from backend.memory.residency.resident_denoiser_graph import _SLOT, _CANDIDATE
    from backend.nn.lumina import NextDiT
    slot = _SLOT.get()
    return (slot is not None and not slot.disabled and _CANDIDATE.get()
            and type(model) is NextDiT and native_stage_graph_inputs(model, x, options, {}))


def try_lumina_stage_graph(model, block, index, x, mask, freqs, adaln, options, *, prefetch=None):
    """One fully resident dense main block; no weight mirror or final-stage capture."""
    from contextlib import nullcontext
    from backend.memory.residency.resident_denoiser_graph import _SLOT, _CANDIDATE, native_graph_block_ready
    from backend.nn.lumina import (NextDiT, JointTransformerBlock, JointAttention, FeedForward,
        _NATIVE_LUMINA_BLOCK, _NATIVE_LUMINA_ATTENTION, _NATIVE_LUMINA_MLP, _NATIVE_LUMINA_GATING)
    slot = _SLOT.get()
    if slot is None or slot.disabled or not _CANDIDATE.get() or not enabled():
        return None
    if slot.key is not None and (not slot.partial_native_stage or slot.key[:2] != (id(model), index)):
        return None
    if (type(model) is not NextDiT or index >= len(model.layers) - 1
            or mask is not None or type(block) is not JointTransformerBlock
            or getattr(block.forward, "__func__", None) is not _NATIVE_LUMINA_BLOCK
            or type(block.attention) is not JointAttention
            or getattr(block.attention.forward, "__func__", None) is not _NATIVE_LUMINA_ATTENTION
            or type(block.feed_forward) is not FeedForward
            or getattr(block.feed_forward.forward, "__func__", None) is not _NATIVE_LUMINA_MLP
            or getattr(block.feed_forward._forward_silu_gating, "__func__", None) is not _NATIVE_LUMINA_GATING):
        if slot.key is not None:
            slot.disable()
        return None
    # Skip CPU blocks without exhausting the bounded graph-decline scan.
    # Recheck an already selected block in _run even if its placement changed.
    if slot.key is None and any(p.device != x.device for p in block.parameters()):
        return None

    def prepare():
        return {"freqs": freqs, "adaln": adaln}

    def invoke(inputs, current_options, call):
        return call(inputs["x"].clone(), None, inputs["freqs"], inputs["adaln"],
                    transformer_options=current_options)

    ready = native_graph_block_ready(block)
    if ready and prefetch is not None:
        prefetch.stage_ahead(model.layers, index, x.dtype)
    with prefetch.compute_scope() if ready and prefetch is not None else nullcontext():
        result = _run(model, block, index, x, options, prepare, invoke, ("lumina",),
                      prefetch, resident_only=True)
    if result is not None and prefetch is not None:
        prefetch.discard(block)
    return result
