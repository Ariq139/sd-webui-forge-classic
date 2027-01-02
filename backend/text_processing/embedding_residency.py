"""Opt-in CPU token tables and unused layer tails for native Qwen3 conditioning.

Placement owns the model; the context only binds the exact encoder and its
execution device. Embedding lookup itself retains no prompt tensors.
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


def cpu_parts(tensor):
    if type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.layout == torch.strided:
        return (tensor,)
    if type(tensor).__name__ == "ParameterGGUF":
        from backend.operations_gguf import ParameterGGUF
        if type(tensor) is ParameterGGUF and tensor.data.is_contiguous():
            return (tensor.data,)
        return None
    from backend.quantization.layouts.quantized_storage import packed_storage
    storage = packed_storage(tensor)
    return storage.parts if storage is not None else None


def gguf_table_safe(layer):
    # Only retained remapper tables have an existing CPU FP16 reference
    # decoder contract independent of the resident CUDA kernel selection.
    weight = getattr(layer, "weight", None)
    if type(weight).__name__ != "ParameterGGUF":
        return False
    from backend.operations import ForgeOperationsGGUF
    from backend.operations_gguf import ParameterGGUF, _checkpoint_packed_rows
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return (type(layer) is ForgeOperationsGGUF.Embedding
            and getattr(layer.forward, "__func__", None) is ForgeOperationsGGUF.Embedding._forge_native_forward
            and type(weight) is ParameterGGUF and weight.device.type == "cpu"
            and getattr(weight, "_forge_preserved_embedding_fp16", False)
            and weight.computation_dtype == torch.float16 and not weight.requires_grad
            and tuple(weight.shape) == (layer.num_embeddings, layer.embedding_dim)
            and layer._dtype in (torch.float16, torch.bfloat16, torch.float32)
            and layer.max_norm is None and not layer.scale_grad_by_freq and not layer.sparse
            and torch.nn.functional.embedding is _NATIVE_EMBEDDING
            and not layer.weight_function and not layer.bias_function and not layer._modules and not layer._buffers
            and set(layer._parameters) == {"weight"}
            and not getattr(layer, "forge_force_cast_weights", False) and cache_dependencies_safe(layer)
            and weight.data.is_contiguous() and _checkpoint_packed_rows(weight) is not None)


def table_kind(layer):
    if dense_table_safe(layer):
        return "dense"
    if gguf_table_safe(layer):
        return "gguf"
    from backend.operations_mixed_precision import is_native_mixed_embedding
    if (not is_native_mixed_embedding(layer) or getattr(layer, "weight", None) is None or layer._modules or layer._buffers
            or set(layer._parameters) != {"weight"} or not layer.parameters_manual_cast
            or layer.num_embeddings < 5 or torch.nn.functional.embedding is not _NATIVE_EMBEDDING
            or layer.weight.requires_grad or layer.weight.grad is not None
            or tuple(layer.weight.shape) != (layer.num_embeddings, layer.embedding_dim)):
        return None
    from backend.quantization.layouts.embedding_rows import mixed_row_source
    return "packed" if mixed_row_source(layer, resident_equivalent=True) is not None else None


def independent_table(root, weight):
    """Reject tied parameters and different tensor views of every CPU table part."""
    from backend.memory.transfer.storage_identity import storage_keys
    keys = storage_keys(weight, resolver=cpu_parts)
    if not keys or len(set(keys)) != len(keys):
        return False
    pointers = set(keys)
    count = 0
    for _, tensor in (*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False)):
        if tensor is weight:
            count += 1
        elif tensor.device.type == "cpu":
            others = storage_keys(tensor, resolver=cpu_parts)
            if others is None or any(key in pointers for key in others):
                return False
    return count == 1


def tail_prefixes(encoder, device, component):
    """Match the existing native early-exit contract, never infer a layer tap."""
    if not getattr(encoder, "intermediate_only", False) or encoder.layer == "last" or encoder.layer_norm_hidden_state:
        return ()
    from backend.single_gpu_fastpaths import device_flag, requested_layer_stop
    from backend.nn.llm.llama import Qwen3_4B, Qwen3_8B, Qwen3_4BConfig, Qwen3_8BConfig
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
    wrapper = encoder.transformer
    if (type(wrapper) not in (Qwen3_4B, Qwen3_8B)
            or type(wrapper.model.config) not in (Qwen3_4BConfig, Qwen3_8BConfig)
            or not device_flag("qwen_intermediate_only", device)
            or not device_flag("qwen_intermediate_only", torch.device("cpu"))
            or not prefix_arithmetic_safe(wrapper)):
        return ()
    model = wrapper.model
    request = encoder.layer if type(encoder.layer) is list else encoder.layer_idx
    stop = requested_layer_stop(request, len(model.layers))
    if stop is None:
        return ()
    first = stop[0] if stop[1] else stop[0] + 1
    names = [f"{component}.model.layers.{i}" for i in range(first, len(model.layers))]
    if model.norm is not None:
        names.append(f"{component}.model.norm")
    return tuple(names)


def dense_scope_storage_safe(root, prefixes):
    """Detect cross-boundary aliases, including distinct dense tensor views."""
    from backend.memory.placement.placement_scope import excluded
    from backend.memory.transfer.storage_identity import storage_keys
    scope = tuple((name, 0) for name in prefixes)
    owners = {}
    for name, tensor in (*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False)):
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.layout != torch.strided:
            return False
        inside = excluded(scope, name)
        if inside and tensor.device.type != "cpu":
            return False
        keys = storage_keys(tensor)
        if keys is None:
            return False
        for key in keys:
            if key in owners and owners[key] != inside:
                return False
            owners[key] = inside
    return True


def gather_rows(weight, rows, device, out_dtype=None):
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
        selected = weight.index_select(0, unique).to(device=device, dtype=out_dtype)
        result[offset:offset + part.numel()].copy_(selected.index_select(0, inverse.to(device=device)))
    return result.reshape(*ids.shape, width)


def gather_packed_rows(layer, rows, device):
    """Use the existing native row decoder; never materialize a whole table."""
    from backend.quantization.layouts.embedding_rows import decode_mixed_embedding_rows
    weight = layer.weight
    ids = torch.tensor(rows, device="cpu", dtype=torch.long)
    flat = ids.reshape(-1)
    width = layer.embedding_dim
    if flat.numel() and (flat.min().item() < 0 or flat.max().item() >= layer.num_embeddings):
        raise IndexError("Embedding token index out of range")
    chunk = max(1, min(2048, (layer.num_embeddings - 1) // 4,
                       ROW_WORKSPACE // max(1, width * 16)))
    result = torch.empty((flat.numel(), width), dtype=torch.float32, device=device)
    for offset in range(0, flat.numel(), chunk):
        part = flat[offset:offset + chunk]
        selected = decode_mixed_embedding_rows(weight, part, device)
        if selected is None:
            raise RuntimeError("Scoped packed embedding row contract changed")
        result[offset:offset + part.numel()].copy_(selected)
        del selected
    return result.reshape(*ids.shape, width)


def gather_gguf_rows(layer, rows, device):
    from backend.operations_gguf import try_preserved_gguf_embedding
    ids = torch.tensor(rows, device="cpu", dtype=torch.long)
    flat = ids.reshape(-1)
    width = layer.embedding_dim
    if flat.numel() and (flat.min().item() < 0 or flat.max().item() >= layer.num_embeddings):
        raise IndexError("Embedding token index out of range")
    chunk = max(1, min(2048, ROW_WORKSPACE // max(1, width * 16)))
    result = torch.empty((flat.numel(), width), dtype=torch.float32, device=device)
    for offset in range(0, flat.numel(), chunk):
        part = flat[offset:offset + chunk]
        unique, inverse = torch.unique(part, sorted=True, return_inverse=True)
        selected = try_preserved_gguf_embedding(layer, unique)
        if selected is None:
            raise RuntimeError("Scoped GGUF embedding row contract changed")
        result[offset:offset + part.numel()].copy_(selected.to(device).index_select(0, inverse.to(device)))
    return result.reshape(*ids.shape, width)


def rectangular_tokens(tokens):
    return (len(tokens) > 1 and bool(tokens[0])
            and all(len(row) == len(tokens[0]) and all(isinstance(t, numbers.Integral) for t in row)
                    for row in tokens))


def patcher_safe(patcher):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("experimental_memory_optimizations"):
        return False
    from backend import memory_management as mm
    from backend.args import args
    from backend.patcher.base import ModelPatcher
    from backend.patcher.clip import JointTextEncoder
    from modules.generation.conditioning.lora_schedule import blocks_parallel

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
        return False
    with torch.cuda.device(patcher.load_device):
        return not torch.cuda.is_current_stream_capturing()


_NATIVE_TEXT_KINDS = {
    ("backend.nn.llm.llama", "Qwen3_06B"): "causal",
    ("backend.nn.llm.llama", "Qwen3_4B"): "causal",
    ("backend.nn.llm.llama", "Qwen3_8B"): "causal",
    ("backend.nn.t5", "IntegratedT5"): "t5_wrapper",
}


def native_text_encoder_kind(model):
    """Exact native encoder contracts shared by batching and placement."""
    import sys
    cls = type(model)
    key = cls.__module__, cls.__name__
    if getattr(sys.modules.get(key[0]), key[1], None) is cls:
        return _NATIVE_TEXT_KINDS.get(key)
    return None


def native_causal_encoder(model, *, require_core=True):
    if native_text_encoder_kind(model) != "causal":
        return False
    if not require_core:
        return True
    from backend.nn.llm.llama import Llama2_
    return type(model.model) is Llama2_


def clean_encoder(encoder):
    from backend.text_processing.prefix_reuse import clip_wrapper_safe
    return (clip_wrapper_safe(encoder)
            and not any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                        or getattr(m, "forge_force_cast_weights", False) for m in encoder.transformer.modules()))


def t5_contract(patcher, encoder, component="t5xxl"):
    from backend.nn.t5 import T5
    from backend.nn.clip import IntegratedCLIP
    root = patcher.model
    wrapper = getattr(root, component, None)
    native_root = (set(root._modules) == {"clip_l", "t5xxl"} and type(root.clip_l) is IntegratedCLIP
                   if component == "t5xxl" else set(root._modules) == {"umt5xxl"})
    return (native_root and native_text_encoder_kind(wrapper) == "t5_wrapper"
            and wrapper.transformer is encoder.transformer and type(wrapper.transformer) is T5
            and getattr(wrapper.transformer.get_input_embeddings, "__func__", None) is T5.get_input_embeddings
            and getattr(wrapper.transformer.forward, "__func__", None) is T5.forward
            and set(wrapper._parameters) == {"logit_scale"} and not wrapper._buffers
            and not root._forward_hooks and not root._forward_pre_hooks
            and not any(n in vars(root) for n in ("forward", "_forward", "_call_impl"))
            and not wrapper._forward_hooks and not wrapper._forward_pre_hooks
            and not any(n in vars(wrapper) for n in ("forward", "_forward", "_call_impl"))
            and encoder.layer == "last" and not hasattr(encoder, "gen_empty_tokens") and clean_encoder(encoder))


def plan_scope(patcher, encoder, component):
    if not patcher_safe(patcher):
        return ()
    from backend import memory_management as mm
    from backend.nn.llm.llama import BaseLlama
    from backend.memory.placement.placement_scope import applied_scope, build_scope
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
    root, model = patcher.model, encoder.transformer
    if component in ("t5xxl", "umt5xxl"):
        if not t5_contract(patcher, encoder, component):
            return ()
        layer = model.get_input_embeddings()
        kind = table_kind(layer)
        if (kind is None or kind == "dense" and not prefix_arithmetic_safe(model)
                or mm.module_size(layer) < MIN_TABLE_BYTES or not independent_table(root, layer.weight)):
            return ()
        prefix = component + ".transformer.shared"
        scale = component + ".logit_scale"
        previous = applied_scope(root)
        if previous and tuple(name for name, _ in previous) != (prefix, scale):
            return ()
        return build_scope(root, (prefix,), mm.module_size, cpu_ancestor_parameters=(scale,), storage_parts=cpu_parts)
    if (component not in ("qwen3_06b", "qwen3") or getattr(root, component, None) is not model
            or set(root._modules) != {component}
            or not native_causal_encoder(model)
            or getattr(model.get_input_embeddings, "__func__", None) is not BaseLlama.get_input_embeddings
            or "get_input_embeddings" in vars(model)
            or getattr(model.forward, "__func__", None) is not BaseLlama.forward
            or root._forward_hooks or root._forward_pre_hooks
            or any(name in vars(root) for name in ("forward", "_forward", "_call_impl"))
            or not clean_encoder(encoder)):
        return ()
    layer = model.get_input_embeddings()
    kind = table_kind(layer)
    if kind is None:
        return ()
    if kind == "dense" and not prefix_arithmetic_safe(model):
        return ()
    if mm.module_size(layer) < MIN_TABLE_BYTES:
        return ()
    # Do not evict a warm GPU table or combine with an unrelated placement.
    prefix = component + ".model.embed_tokens"
    previous = applied_scope(root)
    tail = tail_prefixes(encoder, patcher.load_device, component) if kind == "dense" else ()
    previous_names = tuple(name for name, _ in previous)
    # Do not tear down a warm table-only placement just to add an unused tail.
    if previous_names == (prefix,):
        tail = ()
    if previous_names and previous_names[0] != prefix:
        return ()
    if tail and not dense_scope_storage_safe(root, (prefix, *tail)):
        tail = ()
    if not independent_table(root, layer.weight):
        return ()
    scope = build_scope(root, (prefix, *tail), mm.module_size)
    return scope or (build_scope(root, (prefix,), mm.module_size) if tail else ())


def extend_krea_scope(engine, patcher, scope, *, conservative=False):
    from backend import memory_management as mm
    from backend.memory.placement.placement_scope import applied_scope, build_scope
    from backend.text_processing.krea_text_cache import native_text_path
    if conservative or not scope or not patcher_safe(patcher) or not native_text_path(engine, patcher):
        return scope
    root, encoder = patcher.model, engine.text_encoder
    layer = encoder.transformer.get_input_embeddings()
    prefix = "qwen3vl_4b.model.embed_tokens"
    previous = applied_scope(root)
    if previous and prefix not in dict(previous):
        return scope  # do not disrupt a warm vision-only scope
    if (table_kind(layer) is None or mm.module_size(layer) < MIN_TABLE_BYTES
            or not independent_table(root, layer.weight)):
        return scope
    return build_scope(root, (prefix, *(name for name, _ in scope)), mm.module_size) or scope


def extra_scope_valid(binding):
    p, encoder = binding.patcher, binding.encoder
    first = binding.scope[0][0]
    extras = tuple(name for name, _ in binding.scope[1:])
    if first in ("t5xxl.transformer.shared", "umt5xxl.transformer.shared"):
        component = first.split(".")[0]
        scalar = getattr(p.model, component).logit_scale
        return (extras == (component + ".logit_scale",) and t5_contract(p, encoder, component)
                and type(scalar) is torch.nn.Parameter and scalar.ndim == 0 and scalar.device.type == "cpu")
    if first == "qwen3vl_4b.model.embed_tokens":
        from backend.single_gpu_fastpaths import device_flag
        from backend.nn.llm.llama import Qwen3VL, Qwen3VL_4BConfig
        model = encoder.transformer
        if (type(model) is not Qwen3VL or type(model.model.config) is not Qwen3VL_4BConfig
                or encoder.layer != list(range(2, 36, 3)) or not encoder.intermediate_only
                or encoder.layer_norm_hidden_state or not clean_encoder(encoder)):
            return False
        if extras == ("qwen3vl_4b.visual",):
            return True
        return (extras == ("qwen3vl_4b.visual", "qwen3vl_4b.model.layers.35", "qwen3vl_4b.model.norm")
                and device_flag("qwen_intermediate_only", p.load_device)
                and device_flag("qwen_intermediate_only", torch.device("cpu")))
    return not extras or extras == tail_prefixes(encoder, p.load_device, first.split(".")[0])


@dataclass(frozen=True)
class Binding:
    patcher: object
    encoder: object
    scope: tuple
    revision: object


@contextmanager
def bind_loaded_scope(patcher, encoder, scope):
    binding = Binding(patcher, encoder, scope, patcher.patches_uuid) if scope else None
    token = _ACTIVE.set(binding)
    try:
        active_binding(encoder)
        yield
    finally:
        _ACTIVE.reset(token)


@contextmanager
def text_encoder_scope(patcher, encoder, component):
    from backend import memory_management as mm
    from backend.memory.placement.placement_scope import placement_scope
    from backend.text_processing.token_cache import token_cache_scope
    scope = plan_scope(patcher, encoder, component)
    token = _ACTIVE.set(None)
    try:
        with placement_scope(patcher.model, scope):
            mm.load_model_gpu(patcher)
            with bind_loaded_scope(patcher, encoder, scope), token_cache_scope(patcher, encoder, component):
                yield
    finally:
        _ACTIVE.reset(token)


def active_binding(encoder):
    binding = _ACTIVE.get()
    if binding is None or binding.encoder is not encoder:
        return None
    from backend.memory.placement.placement_scope import applied_scope
    p = binding.patcher
    layer = encoder.transformer.get_input_embeddings()
    if (applied_scope(p.model) != binding.scope or p.patches_uuid != binding.revision
            or p.model.current_weight_patches_uuid != binding.revision
            or p.current_device != p.load_device
            or p.model.get_submodule(binding.scope[0][0]) is not layer
            or table_kind(layer) is None
            or not extra_scope_valid(binding)):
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
        if table_kind(layer) == "gguf":
            return gather_gguf_rows(layer, rows, device)
        if table_kind(layer) == "packed":
            with torch.cuda.device(device):
                return gather_packed_rows(layer, rows, device)
        return gather_rows(layer.weight, rows, device, getattr(layer, "out_dtype", None))


def fully_resident_except_table(encoder, device, *, batching=False):
    """Require resident executed layers; prefix replay remains dense-only."""
    binding = active_binding(encoder)
    model = encoder.transformer
    if binding is None:
        return all(p.device == device for p in model.parameters())
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe, batch_arithmetic_safe
    if not (batch_arithmetic_safe(model, device) if batching else prefix_arithmetic_safe(model)):
        return False
    table = model.get_input_embeddings().weight
    if len(binding.scope) == 1:
        return all(p.device == device or p is table for p in model.parameters())
    from backend.memory.placement.placement_scope import excluded
    component = binding.scope[0][0].split(".")[0]
    return all(p.device == device or excluded(binding.scope, component + "." + name)
               for name, p in model.named_parameters())
