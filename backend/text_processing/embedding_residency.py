"""Opt-in CPU token tables for native dense Qwen3 text conditioning.

Placement owns the model; the context only binds the exact encoder and its
execution device. No tensor or prompt cache survives the conditioning call.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import numbers

import torch

_ACTIVE = ContextVar("forge_text_embedding_residency", default=None)
MIB = 1024**2
MIN_TABLE_BYTES = 64 * MIB
ROW_WORKSPACE = 8 * MIB
_NATIVE_EMBEDDING = torch.nn.functional.embedding


def dense_table_safe(layer):
    from backend.operations import ForgeOperations
    from backend.sampling.invariant_cache import cache_dependencies_safe
    weight = getattr(layer, "weight", None)
    return (type(layer) is ForgeOperations.Embedding
            and getattr(layer.forward, "__func__", None) is ForgeOperations.Embedding._forge_native_forward
            and torch.nn.functional.embedding is _NATIVE_EMBEDDING
            and type(weight) is torch.nn.Parameter and weight.device.type == "cpu"
            and weight.ndim == 2 and tuple(weight.shape) == (layer.num_embeddings, layer.embedding_dim)
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not weight.requires_grad and weight.grad is None
            and weight.is_contiguous() and weight.storage_offset() == 0
            and not weight.is_conj() and not weight.is_neg()
            and weight.numel() * weight.element_size() == weight.untyped_storage().nbytes()
            and layer.parameters_manual_cast and layer.max_norm is None
            and not layer.scale_grad_by_freq and not layer.sparse
            and not layer.weight_function and not layer.bias_function
            and getattr(layer, "weight_scale", None) is None
            and not getattr(layer, "forge_force_cast_weights", False)
            and not layer._modules and not layer._buffers
            and set(layer._parameters) == {"weight"}
            and cache_dependencies_safe(layer))


def independent_table(root, weight):
    """Reject tied parameters and different tensor views of the CPU table."""
    pointer = weight.untyped_storage().data_ptr()
    count = 0
    for _, tensor in (*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False)):
        if tensor is weight:
            count += 1
        elif tensor.device.type == "cpu":
            if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.layout != torch.strided:
                return False
            if tensor.untyped_storage().data_ptr() == pointer:
                return False
    return count == 1


def gather_rows(weight, rows, device):
    """Exact FP32 result as SDClipModel's ordinary embedding + float cast.

    Deduplicate across the rectangular token rows in each bounded chunk.
    Transfer original values before reconstructing token order on the target.
    Long sequences do not require a full vocabulary transfer.
    """
    ids = torch.tensor(rows, device="cpu", dtype=torch.long)
    flat = ids.reshape(-1)
    width = weight.shape[1]
    # Bound selected storage and the expanded FP32 chunk, not just token count.
    chunk = max(1, min(2048, ROW_WORKSPACE // max(1, width * (weight.element_size() + 8))))
    result = torch.empty((flat.numel(), width), dtype=torch.float32, device=device)
    for offset in range(0, flat.numel(), chunk):
        part = flat[offset:offset + chunk]
        unique, inverse = torch.unique(part, sorted=True, return_inverse=True)
        selected = weight.index_select(0, unique).to(device=device)
        result[offset:offset + part.numel()].copy_(selected.index_select(0, inverse.to(device=device)))
    return result.reshape(*ids.shape, width)


def rectangular_tokens(tokens):
    return (len(tokens) > 1 and bool(tokens[0])
            and all(len(row) == len(tokens[0]) and all(isinstance(t, numbers.Integral) for t in row)
                    for row in tokens))


def plan_scope(patcher, encoder, component):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("krea_comfy_memory"):
        return ()
    from backend import memory_management as mm
    from backend.args import args
    from backend.nn.llm.llama import BaseLlama, Llama2_, Qwen3_06B, Qwen3_4B, Qwen3_8B
    from backend.patcher.base import ModelPatcher
    from backend.patcher.clip import JointTextEncoder
    from backend.placement_scope import applied_scope, build_scope
    from backend.text_processing.prefix_reuse import clip_wrapper_safe, prefix_arithmetic_safe
    from modules.lora_schedule import blocks_parallel

    if (blocks_parallel()
            or getattr(args, "gpu_only", False) or getattr(args, "deterministic", False)
            or type(patcher) is not ModelPatcher or type(patcher.model) is not JointTextEncoder
            or patcher.load_device.type != "cuda" or patcher.load_device.index is None
            or patcher.offload_device.type != "cpu"
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(patcher.load_device.type)
            or mm.host_pressure_level() or patcher.patches or patcher.backup
            or patcher.weight_wrapper_patches or patcher.object_patches or patcher.object_patches_backup
            or patcher.force_cast_weights or patcher.weight_inplace_update
            or patcher.model_options != {"transformer_options": {}}
            or getattr(patcher, "extra_model_patchers_during_sampling", None)):
        return ()
    root, model = patcher.model, encoder.transformer
    if (component not in ("qwen3_06b", "qwen3") or getattr(root, component, None) is not model
            or set(root._modules) != {component}
            or type(model) not in (Qwen3_06B, Qwen3_4B, Qwen3_8B)
            or type(model.model) is not Llama2_
            or getattr(model.get_input_embeddings, "__func__", None) is not BaseLlama.get_input_embeddings
            or "get_input_embeddings" in vars(model)
            or getattr(model.forward, "__func__", None) is not BaseLlama.forward
            or root._forward_hooks or root._forward_pre_hooks
            or any(name in vars(root) for name in ("forward", "_forward", "_call_impl"))
            or not clip_wrapper_safe(encoder) or not prefix_arithmetic_safe(model)):
        return ()
    layer = model.get_input_embeddings()
    if not dense_table_safe(layer) or layer.weight.numel() * layer.weight.element_size() < MIN_TABLE_BYTES:
        return ()
    # Do not evict a warm GPU table or combine with an unrelated placement.
    prefix = component + ".model.embed_tokens"
    previous = applied_scope(root)
    if previous and tuple(name for name, _ in previous) != (prefix,):
        return ()
    if not independent_table(root, layer.weight):
        return ()
    with torch.cuda.device(patcher.load_device):
        if torch.cuda.is_current_stream_capturing():
            return ()
    return build_scope(root, (prefix,), mm.module_size)


@dataclass(frozen=True)
class Binding:
    patcher: object
    encoder: object
    scope: tuple
    revision: object


@contextmanager
def text_encoder_scope(patcher, encoder, component):
    from backend import memory_management as mm
    from backend.placement_scope import placement_scope
    scope = plan_scope(patcher, encoder, component)
    binding = Binding(patcher, encoder, scope, patcher.patches_uuid) if scope else None
    token = _ACTIVE.set(None)
    try:
        if binding is None:
            mm.load_model_gpu(patcher)
            yield
        else:
            with placement_scope(patcher.model, scope):
                mm.load_model_gpu(patcher)
                _ACTIVE.set(binding)
                active_binding(encoder)
                yield
    finally:
        _ACTIVE.reset(token)


def active_binding(encoder):
    binding = _ACTIVE.get()
    if binding is None or binding.encoder is not encoder:
        return None
    from backend.placement_scope import applied_scope
    p = binding.patcher
    layer = encoder.transformer.get_input_embeddings()
    if (applied_scope(p.model) != binding.scope or p.patches_uuid != binding.revision
            or p.model.current_weight_patches_uuid != binding.revision
            or p.current_device != p.load_device
            or p.model.get_submodule(binding.scope[0][0]) is not layer
            or not dense_table_safe(layer)):
        raise RuntimeError("Scoped text embedding placement changed during conditioning")
    return binding


def execution_device(encoder):
    binding = active_binding(encoder)
    return (binding.patcher.load_device if binding is not None
            else encoder.transformer.get_input_embeddings().weight.device)


def lookup_rows(encoder, rows, device):
    binding = active_binding(encoder)
    layer = encoder.transformer.get_input_embeddings()
    if binding is None:
        return layer(torch.tensor(rows, device=device, dtype=torch.long)).float()
    if device != binding.patcher.load_device:
        raise RuntimeError("Scoped text embedding execution device changed")
    from backend.performance import record_region
    with record_region("forge::text_embedding_cpu_rows"):
        return gather_rows(layer.weight, rows, device)


def fully_resident_except_table(encoder, device):
    """The pairing/prefix paths still require every executed layer resident."""
    binding = active_binding(encoder)
    model = encoder.transformer
    table = model.get_input_embeddings().weight if binding is not None else None
    return all(p.device == device or p is table for p in model.parameters())
