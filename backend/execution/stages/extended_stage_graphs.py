"""Additional audited resident-block graph adapters, sharing the native single slot.

No offloaded-weight mirrors, graph pools, cross-request state or precision
conversion are introduced. All dynamic operands are explicit replay inputs.
"""
from contextlib import nullcontext

import torch


def _bound(method, original):
    return getattr(method, "__func__", None) is original


def extended_candidate(model, x, extra):
    """Model-level dispatch only; _run still proves actual block residency."""
    if type(extra) is not dict or extra.get("control") is not None:
        return False
    name = type(model).__module__
    if name == "backend.nn.flux":
        from backend.nn import flux
        return (type(model) is flux.IntegratedFluxTransformer2DModel and x.ndim == 4
                and extra.keys() <= {"y", "guidance", "attention_mask", "control"}
                and extra.get("attention_mask") is None
                and _bound(model.forward, flux._NATIVE_FLUX_FORWARD)
                and _bound(model.forward_orig, flux._NATIVE_FORWARD_ORIG)
                and _bound(model.process_img, flux._NATIVE_PROCESS_IMG)
                and any(p.device.type == "cpu" for p in model.parameters()))
    if name == "backend.nn.anima":
        from backend.nn import anima
        return (type(model) is anima.Anima and x.ndim == 5 and x.shape[2] == 1
                and extra.keys() <= {"padding_mask", "control"} and extra.get("padding_mask") is None
                and _bound(model.forward, anima._NATIVE_ANIMA_FORWARD)
                and _bound(model.prepare_embedded_sequence, anima._NATIVE_ANIMA_PREPARE))
    if name == "backend.nn.chroma":
        from backend.nn import chroma
        return (type(model) is chroma.IntegratedChromaTransformer2DModel and x.ndim == 4
                and extra.keys() <= {"guidance", "attention_mask", "control"}
                and extra.get("attention_mask") is None and not model.skip_mmdit and not model.skip_dit
                and _bound(model.forward, chroma._NATIVE_CHROMA_FORWARD)
                and _bound(model.forward_orig, chroma._NATIVE_CHROMA_FORWARD_ORIG))
    if name == "backend.nn.qwen":
        from backend.nn import qwen
        return (type(model) is qwen.QwenImageTransformer2DModel and x.ndim == 5 and x.shape[2] == 1
                and extra.keys() <= {"guidance", "attention_mask", "control"}
                and extra.get("attention_mask") is None
                and _bound(model.forward, qwen._NATIVE_QWEN_FORWARD)
                and _bound(model.process_img, qwen._NATIVE_QWEN_PROCESS_IMG))
    if name == "backend.nn.moss_image":
        from backend.nn import moss_image
        return (type(model) is moss_image.MOSSImage and x.ndim == 4
                and extra.keys() <= {"control"}
                and _bound(model.forward, moss_image._NATIVE_MOSS_FORWARD))
    return False


def requested(model, options, safe):
    from backend.execution.stages.native_stage_graph import enabled
    from backend.memory.residency.resident_denoiser_graph import _SLOT, _CANDIDATE, _SAFE_OPTIONS
    from backend.args import dynamic_args
    slot = _SLOT.get()
    return (safe and slot is not None and not slot.disabled and _CANDIDATE.get()
            and enabled() and not model.training and not torch.is_grad_enabled()
            and not getattr(model, "_multi_gpu_shard_devices", None)
            and not dynamic_args.ref_latents and not dynamic_args.image_slots
            and dynamic_args.context_handler is None
            and type(options) is dict and options.keys() <= _SAFE_OPTIONS)


def _selected_slot(model, block, index, blocks, x, safe):
    from backend.execution.stages.native_stage_graph import enabled
    from backend.memory.residency.resident_denoiser_graph import _SLOT, _CANDIDATE
    slot = _SLOT.get()
    if slot is None or slot.disabled or not _CANDIDATE.get() or not enabled():
        return None
    if slot.key is not None:
        if not slot.partial_native_stage:
            return None
        if slot.key[0] != id(model):
            slot.disable()
            return None
        if slot.key[1] != index:
            return None
    if not safe or not blocks or block is blocks[-1]:
        if slot.key is not None:
            slot.disable()
        return None
    # Skip wholly or partly offloaded blocks without spending the bounded
    # native decline scan. A selected block must be rechecked by _run.
    if slot.key is None and any(p.device != x.device for p in block.parameters()):
        return None
    return slot


def run_legacy_graph(block, x, prefetch, blocks, index, dtype, attempt):
    from backend.memory.residency.resident_denoiser_graph import native_graph_block_ready
    ready = native_graph_block_ready(block)
    if ready and prefetch is not None:
        prefetch.stage_ahead(blocks, index, dtype)
    with prefetch.compute_scope() if ready and prefetch is not None else nullcontext():
        result = attempt()
    if result is not None and prefetch is not None:
        prefetch.discard(block)
    return result


def try_flux_single_graph(model, block, index, x, vec, pe, options, *, prefetch=None):
    from backend.execution.stages.native_stage_graph import _run
    from backend.nn import flux
    from backend.nn import chroma
    from backend import attention
    native = (type(model) is flux.IntegratedFluxTransformer2DModel
              and _bound(model.forward, flux._NATIVE_FLUX_FORWARD)
              and _bound(model.forward_orig, flux._NATIVE_FORWARD_ORIG)
              or type(model) is chroma.IntegratedChromaTransformer2DModel
              and _bound(model.forward, chroma._NATIVE_CHROMA_FORWARD)
              and _bound(model.forward_orig, chroma._NATIVE_CHROMA_FORWARD_ORIG)
              and not model.skip_mmdit and not model.skip_dit)
    if not native:
        return None
    safe = (type(block) is flux.SingleStreamBlock
            and _bound(block.forward, flux._NATIVE_FLUX_SINGLE_FORWARD)
            and type(block.norm) is flux.QKNorm
            and _bound(block.norm.forward, flux._NATIVE_QKNORM_FORWARD)
            and _bound(block.norm.try_fused_rope, flux._NATIVE_FLUX_QK_ROPE)
            and flux.attention is flux._NATIVE_FLUX_ATTENTION
            and flux.attention_function is attention.attention_pytorch
            and type(pe) is torch.Tensor)
    global_index = len(model.double_blocks) + index
    if _selected_slot(model, block, global_index, model.single_blocks, x, safe) is None:
        return None
    modulation = block.modulation
    act = block.mlp_act
    valid_act = (type(act) is torch.nn.GELU and _bound(act.forward, flux._NATIVE_GELU_FORWARD)
                 or type(act) is torch.nn.SiLU and _bound(act.forward, flux._NATIVE_SILU_FORWARD)
                 or type(act) is flux.SiLUActivation and _bound(act.forward, flux._NATIVE_SILU_ACTIVATION_FORWARD)
                 and type(act.gate_fn) is torch.nn.SiLU and _bound(act.gate_fn.forward, flux._NATIVE_SILU_FORWARD))
    if not valid_act:
        return None
    if modulation is not None:
        if (type(modulation) is not flux.Modulation or not _bound(modulation.forward, flux._NATIVE_FLUX_MODULATION_FORWARD)
                or type(vec) is not torch.Tensor):
            return None
        values = {"vec": vec, "pe": pe}
        def rebuild(inputs):
            return inputs["vec"]
    else:
        mod_type = type(vec)
        if mod_type not in (flux.ModulationOut, chroma.ChromaModulationOut):
            return None
        values = {"shift": vec.shift, "scale": vec.scale, "gate": vec.gate, "pe": pe}
        def rebuild(inputs):
            return mod_type(inputs["shift"], inputs["scale"], inputs["gate"])
    if any(type(value) is not torch.Tensor for value in values.values()):
        return None

    def invoke(inputs, current_options, call):
        return call(inputs["x"].clone(), rebuild(inputs), inputs["pe"],
                    transformer_options=current_options)

    geometry = ("flux_single", type(vec), block.num_heads, block.hidden_size,
                block.mlp_hidden_dim, block.mlp_hidden_dim_first, block.yak_mlp,
                getattr(act, "approximate", None), getattr(act, "inplace", None))
    return _run(model, block, global_index, x, options, lambda: values, invoke, geometry,
                prefetch, resident_only=True)


def try_anima_graph(model, block, index, x, embedding, context, block_kwargs, *, prefetch=None):
    from backend.execution.stages.native_stage_graph import _run
    from backend.nn import anima
    from backend import attention
    from backend.model_specific.anima.anima_schedule import _MODEL
    if type(model) is not anima.Anima:
        return None
    safe = (_bound(model.forward, anima._NATIVE_ANIMA_FORWARD)
            and _bound(model.prepare_embedded_sequence, anima._NATIVE_ANIMA_PREPARE)
            and type(block) is anima.Block and _bound(block.forward, anima._NATIVE_ANIMA_BLOCK_FORWARD)
            and type(block.mlp) is anima.GPT2FeedForward and _bound(block.mlp.forward, anima._NATIVE_ANIMA_MLP)
            and type(block.mlp.activation) is torch.nn.GELU
            and _bound(block.mlp.activation.forward, anima._NATIVE_ANIMA_GELU)
            and all(type(a) is anima.SelfCrossAttention
                    and _bound(a.forward, anima._NATIVE_ANIMA_CROSS_FORWARD)
                    and _bound(a.compute_qkv, anima._NATIVE_ANIMA_QKV)
                    and _bound(a.compute_attention, anima._NATIVE_ANIMA_ATTENTION)
                    and a.torch_attention_op is anima._NATIVE_ANIMA_ATTENTION_OP
                    for a in (block.self_attn, block.cross_attn))
            and anima.attention_function is attention.attention_pytorch
            and not anima.args.ck_anima and anima._fn is anima._NATIVE_ANIMA_NORMALIZE
            and _MODEL.get() is None and x.ndim == 5 and x.shape[1] == 1
            and type(embedding) is torch.Tensor and type(context) is torch.Tensor)
    if _selected_slot(model, block, index, model.blocks, x, safe) is None:
        return None
    names = ("rope_emb_L_1_1_D", "adaln_lora_B_T_3D", "extra_per_block_pos_emb")
    if block_kwargs.keys() != {*names, "transformer_options"}:
        return None

    def prepare():
        return {"embedding": embedding, "context": context,
                **{name: block_kwargs[name] for name in names}}

    def invoke(inputs, current_options, call):
        return call(inputs["x"].clone(), inputs["embedding"], inputs["context"],
                    **{name: inputs[name] for name in names}, transformer_options=current_options)

    geometry = ("anima", block.x_dim, tuple((a.n_heads, a.head_dim, a.is_SelfAttn)
                for a in (block.self_attn, block.cross_attn)))
    return _run(model, block, index, x, block_kwargs["transformer_options"], prepare, invoke,
                geometry, prefetch, resident_only=True, compute_like=embedding, activation_rank=5,
                extra_namespaces=("backend.nn.anima",))


def try_qwen_graph(model, block, index, x, text, temb, rope, options, *, prefetch=None):
    from backend.execution.stages.native_stage_graph import _run
    from backend.nn import qwen
    from backend import attention
    if type(model) is not qwen.QwenImageTransformer2DModel:
        return None
    safe = (_bound(model.forward, qwen._NATIVE_QWEN_FORWARD)
            and type(block) is qwen.QwenImageTransformerBlock
            and _bound(block.forward, qwen._NATIVE_QWEN_BLOCK)
            and _bound(block._modulate, qwen._NATIVE_QWEN_MODULATE)
            and type(block.attn) is qwen.Attention and _bound(block.attn.forward, qwen._NATIVE_QWEN_ATTENTION)
            and all(type(m) is qwen.FeedForward and _bound(m.forward, qwen._NATIVE_QWEN_MLP)
                    for m in (block.img_mlp, block.txt_mlp))
            and qwen.attention_function is attention.attention_pytorch
            and all(type(t) is torch.Tensor for t in (text, temb, rope)))
    if _selected_slot(model, block, index, model.transformer_blocks, x, safe) is None:
        return None

    def prepare():
        return {"text": text, "temb": temb, "rope": rope}

    def invoke(inputs, current_options, call):
        # The native block returns (text, image), not (image, text).
        return call(inputs["x"].clone(), inputs["text"].clone(), None,
                    inputs["temb"], inputs["rope"])

    return _run(model, block, index, x, options, prepare, invoke,
                ("qwen", block.dim, block.num_attention_heads, block.attention_head_dim), prefetch,
                resident_only=True, extra_namespaces=("backend.nn.qwen",))


def try_moss_graph(model, block, index, x, mod, pe, options, *, prefetch=None):
    from backend.execution.stages.native_stage_graph import _run
    from backend.nn import moss_image
    from backend import attention
    if type(model) is not moss_image.MOSSImage:
        return None
    safe = (_bound(model.forward, moss_image._NATIVE_MOSS_FORWARD)
            and type(block) is moss_image.Block and _bound(block.forward, moss_image._NATIVE_MOSS_BLOCK)
            and moss_image.attention is moss_image._NATIVE_MOSS_ATTENTION
            and moss_image.attention_function is attention.attention_pytorch
            and type(mod) is tuple and len(mod) == 6 and all(type(t) is torch.Tensor for t in mod)
            and type(pe) is torch.Tensor)
    if _selected_slot(model, block, index, model.layers, x, safe) is None:
        return None

    def prepare():
        return {"pe": pe, **{f"mod:{i}": t for i, t in enumerate(mod)}}

    def invoke(inputs, current_options, call):
        return call(inputs["x"].clone(), tuple(inputs[f"mod:{i}"] for i in range(6)),
                    inputs["pe"], current_options, None, None)

    return _run(model, block, index, x, options, prepare, invoke,
                ("moss", block.num_heads, block.fused_qkv), prefetch, resident_only=True,
                extra_namespaces=("backend.nn.moss_image",))
