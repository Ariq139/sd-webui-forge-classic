"""Request-local causal prefix reuse; retain only one layer of shared KV."""
import torch


def common_prefix_pairs(rows, *, forbidden=(), minimum=64):
    """Greedy disjoint pairs, longest useful divergent prefix first."""
    # Lexicographic neighbors provide a bounded set of longest-prefix
    # candidates, rather than comparing every possible prompt pair. A missed
    # match is only a lost optimization; ordinary encoding remains available.
    valid = sorted(((name, tuple(row)) for name, row in rows.items()
                    if row and not any(token in forbidden for token in row)),
                   key=lambda item: item[1])
    candidates = []
    for (a, left), (b, right) in zip(valid, valid[1:]):
        size = 0
        for l, r in zip(left, right):
            if l != r:
                break
            size += 1
        if minimum <= size < min(len(left), len(right)) and size * 2 >= min(len(left), len(right)):
            candidates.append((a, b, size))
    candidates.sort(key=lambda item: -item[2])
    used = set()
    for a, b, size in candidates:
        if a not in used and b not in used:
            used.update((a, b))
            yield a, b, size


def offset_causal_mask(length, prefix_length, *, dtype, device):
    """Suffix query i can see keys through prefix_length+i, never future keys."""
    return torch.full((length, prefix_length + length), torch.finfo(dtype).min / 4,
                      dtype = dtype, device=device).triu_(prefix_length + 1)


def run_shared_prefix(layers, prefix, suffixes, prefix_rope, suffix_ropes,
                      attention, requested, norm, *, reuse_workspace=False, direct_snapshots=False):
    """Run native decoder blocks with one prefix KV per layer.

    requested=None returns normalized last states; an int selects an
    after-layer state; a tuple selects before-layer states in layer order.
    """
    prefix_length = prefix.shape[1]
    suffixes = list(suffixes)
    pmask = offset_causal_mask(prefix_length, 0, dtype=prefix.dtype, device=prefix.device)
    masks = [offset_causal_mask(s.shape[1], prefix_length, dtype=s.dtype, device=s.device)
             for s in suffixes]
    snapshots = ([PrefixStateAssembly(len(requested)) for _ in suffixes]
                 if direct_snapshots and isinstance(requested, tuple) and not torch.is_grad_enabled()
                 else [[] for _ in suffixes])

    def joined():
        return tuple(torch.cat((prefix, suffix), dim=1) for suffix in suffixes)

    for i, layer in enumerate(layers):
        if isinstance(requested, tuple) and i in requested:
            for parts, suffix in zip(snapshots, suffixes):
                if isinstance(parts, PrefixStateAssembly):
                    parts.append(prefix, suffix)
                else:
                    parts.append(torch.cat((prefix, suffix), dim=1))
            if i == requested[-1]:
                return tuple(parts.finish() if isinstance(parts, PrefixStateAssembly)
                             else torch.stack(parts, dim=1) for parts in snapshots)
        prefix, kv = layer(x=prefix, attention_mask=pmask, freqs_cis=prefix_rope,
                           optimized_attention = attention, past_key_value=())
        if (kv is None or kv[2] != prefix_length or kv[0].shape[2] != prefix_length
                or kv[1].shape[2] != prefix_length):
            raise RuntimeError("Shared prefix requires exact-length immutable KV")
        # Native Attention supports an exact prefix index in a larger
        # workspace. Every suffix overwrites only its own tail; no previous
        # suffix tokens become visible. Unknown callers retain concatenation.
        if reuse_workspace:
            capacity = prefix_length + max(s.shape[1] for s in suffixes)
            buffers = tuple(t.new_empty((*t.shape[:2], capacity, t.shape[3])) for t in kv[:2])
            for dst, src in zip(buffers, kv[:2]):
                dst[:, :, :prefix_length].copy_(src)
            del dst, src
            kv = (*buffers, prefix_length)
        for j, suffix in enumerate(suffixes):
            suffixes[j], suffix_kv = layer(
                x = suffix, attention_mask=masks[j], freqs_cis=suffix_ropes[j],
                optimized_attention = attention, past_key_value=kv)
            del suffix_kv
        del kv
        if reuse_workspace:
            del buffers
        if type(requested) is int and i == requested:
            return joined()
    if requested is not None:
        raise ValueError("Invalid intermediate-layer request")
    if norm is not None:
        prefix = norm(prefix)
        suffixes = [norm(suffix) for suffix in suffixes]
    return joined()


def clip_wrapper_safe(encoder):
    from backend.text_processing._comfy import SDClipModel, ClipTokenWeightEncoder
    from backend.sampling.invariant_cache import cache_dependencies_safe
    # SDClipModel freezes its transformer, not its own training flag.
    return (type(encoder) is SDClipModel
            and getattr(encoder.forward, "__func__", None) is SDClipModel.forward
            and getattr(encoder.process_tokens, "__func__", None) is SDClipModel.process_tokens
            and getattr(encoder.encode_token_weights, "__func__", None) is ClipTokenWeightEncoder.encode_token_weights
            and not any(name in vars(encoder) for name in ("forward", "_forward", "_call_impl", "process_tokens", "encode_token_weights"))
            and not encoder._forward_hooks and not encoder._forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and cache_dependencies_safe(encoder.transformer))


def prefix_arithmetic_safe(model):
    """Splitting token rows must not alter tensor-wide quantization statistics.

    Start with native dense weights only. Quantized formats, including dense
    float8 storage, require a separate row-invariance proof before admission.
    """
    return (all(type(p) is torch.nn.Parameter and p.dtype in
                (torch.float16, torch.bfloat16, torch.float32)
                for p in model.parameters())
            and not any(getattr(m, "layout_type", None) is not None
                        or getattr(m, "weight_scale", None) is not None
                        or getattr(m, "input_scale", None) is not None
                        or getattr(m, "weight_function", None)
                        or getattr(m, "bias_function", None)
                        or getattr(m, "forge_force_cast_weights", False)
                        for m in model.modules()))


def batch_arithmetic_safe(model, device):
    """Equal-length batching is less restrictive than prefix replay.

    GGUF weights decoded independently of activations are eligible. Do not
    assume that an optional llama.cpp activation-quantizing kernel has the
    same numerical contract for a larger prompt batch.
    """
    if prefix_arithmetic_safe(model):
        return True
    from backend.operations import ForgeOperationsGGUF, native_gguf_linear
    from backend.operations_gguf import (
        ParameterGGUF, QUANTS_MAPPING, gguf_cuda_qtype_supported,
        gguf_cuda_linear_layout_compatible,
    )
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from modules_forge.packages.gguf import quants
    if not cache_dependencies_safe(model):
        return False
    packed = False
    for module in model.modules():
        if (any(getattr(module, name, None) is not None for name in
                ("layout_type", "weight_scale", "input_scale"))
                or getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
                or getattr(module, "forge_force_cast_weights", False)):
            return False
        for name, value in module.named_parameters(recurse=False):
            if type(value) is torch.nn.Parameter and value.dtype in (
                    torch.float16, torch.bfloat16, torch.float32):
                continue
            if type(value) is not ParameterGGUF or not value.data.is_contiguous():
                return False
            if value.gguf_cls is None:
                if (value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                        or tuple(value.data.shape) != tuple(value.real_shape)):
                    return False
                continue
            if (name != "weight" or value.gguf_cls not in QUANTS_MAPPING.values()
                    or value.gguf_cls in (quants.BF16, quants.NVFP4)
                    or value.computation_dtype not in (torch.float16, torch.bfloat16)):
                return False
            if type(module) is ForgeOperationsGGUF.Linear:
                if not native_gguf_linear(module):
                    return False
                if (gguf_cuda_linear_layout_compatible(value)
                        and gguf_cuda_qtype_supported(value.tensor_type.name, device)):
                    return False
            elif type(module) is ForgeOperationsGGUF.Embedding:
                if (getattr(module.forward, "__func__", None) is not ForgeOperationsGGUF.Embedding._forge_native_forward
                        or module.max_norm is not None or module.scale_grad_by_freq or module.sparse):
                    return False
            else:
                return False
            packed = True
    return packed


def try_shared_prefix_pair(encoder, left, right, prefix_length, device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.device_capability import cuda_inference_context
    if (not single_gpu_flag("remaining_experiments") or device.type != "cuda"
            or torch.version.cuda is None or torch.version.hip
            or torch.cuda.get_device_capability(device) < (8, 0)
            or not cuda_inference_context(device)
            or not clip_wrapper_safe(encoder) or not encoder.enable_attention_masks
            or encoder.zero_out_masked or encoder.layer_norm_hidden_state):
        return None
    from backend.nn.llm.llama import (Qwen3_06B, Qwen3_4B, Qwen3_8B, Llama2_,
                                      Qwen3_06BConfig, Qwen3_4BConfig, Qwen3_8BConfig,
                                      BaseLlama, TransformerBlock, Attention, MLP,
                                      precompute_freqs_cis, attention_function)
    from backend.attention import attention_pytorch
    wrapper = encoder.transformer
    if (type(wrapper) not in (Qwen3_06B, Qwen3_4B, Qwen3_8B)
            or type(wrapper.model) is not Llama2_ or attention_function is not attention_pytorch
            or getattr(wrapper.forward, "__func__", None) is not BaseLlama.forward
            or getattr(wrapper.get_input_embeddings, "__func__", None) is not BaseLlama.get_input_embeddings
            or "get_input_embeddings" in vars(wrapper)):
        return None
    from backend.text_processing.embedding_residency import fully_resident_except_table, lookup_rows
    model = wrapper.model
    cfg = model.config
    if (type(cfg) not in (Qwen3_06BConfig, Qwen3_4BConfig, Qwen3_8BConfig)
            or model.normalize_in or cfg.rope_dims is not None or isinstance(cfg.rope_theta, list)
            or not all(type(layer) is TransformerBlock and type(layer.self_attn) is Attention
                       and type(layer.mlp) is MLP for layer in model.layers)
            or not fully_resident_except_table(encoder, device)
            or not prefix_arithmetic_safe(wrapper)):
        return None
    forbidden = tuple(v for k, v in encoder.special_tokens.items() if k in ("pad", "end"))
    from backend.text_processing.native_prompt_batch import context_length_ok
    if (not 64 <= prefix_length < min(len(left), len(right))
            or not context_length_ok(cfg, max(len(left), len(right)))
            or left[:prefix_length] != right[:prefix_length]
            or any(token in forbidden or not 0 <= token < cfg.vocab_size for row in (left, right) for token in row)):
        return None
    if encoder.layer == "last":
        requested, outputs = None, 1
    elif type(encoder.layer) is list and encoder.layer and all(
            type(i) is int and 0 <= i < len(model.layers) for i in encoder.layer):
        requested = tuple(sorted(set(encoder.layer)))
        outputs = len(requested)
    elif encoder.layer == "hidden" and type(encoder.layer_idx) is int:
        requested = encoder.layer_idx
        if requested < 0:
            requested += len(model.layers)
        if not 0 <= requested < len(model.layers):
            return None
        outputs = 1
    else:
        return None
    length = max(len(left), len(right))
    # FP32 embeddings and retained snapshots; reserve for an unfused GQA
    # backend as well. No model loading/eviction to admit this experiment.
    required = (512 * 1024**2 + 4 * (length * (cfg.hidden_size * (16 + 4 * outputs)
                + cfg.intermediate_size * 8 + cfg.num_attention_heads * cfg.head_dim * 8)
                + 2 * cfg.num_attention_heads * length * length))
    from backend.physical_vram import cuda_free_bytes
    if cuda_free_bytes(device) < required:
        return None

    def embed(row):
        return lookup_rows(encoder, [row], device)

    def rope(start, end):
        pos = torch.arange(start, end, device=device).unsqueeze(0)
        return precompute_freqs_cis(cfg.head_dim, pos, cfg.rope_theta, cfg.rope_scale,
                                   cfg.rope_dims, device = device)

    from backend.performance import record_region

    def run():
        with record_region("forge::qwen_layerwise_prefix"):
            prefix = embed(left[:prefix_length])
            suffixes = [embed(row[prefix_length:]) for row in (left, right)]
            return run_shared_prefix(model.layers, prefix, suffixes, rope(0, prefix_length),
                                     [rope(prefix_length, len(row)) for row in (left, right)],
                                     attention_pytorch, requested, model.norm, reuse_workspace=True, direct_snapshots=True)

    try:
        results = run()
    except torch.OutOfMemoryError as error:
        from backend.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, device):
            raise
        # The failed run owns all partial tensors; unwind it before fallback.
        results = None
    if results is None:
        from backend import memory_management
        memory_management.soft_empty_cache(force=True)
    return results


class PrefixStateAssembly:
    """Fill each owned layer slot from prefix and suffix without a joined clone."""
    def __init__(self, count):
        self.count = count
        self.buffer = None
        self.written = 0
        self.fallback = None

    def append(self, prefix, suffix):
        same = (prefix.dtype == suffix.dtype and prefix.device == suffix.device
                and prefix.shape[:1] == suffix.shape[:1] and prefix.shape[2:] == suffix.shape[2:])
        shape = (prefix.shape[0], prefix.shape[1] + suffix.shape[1], *prefix.shape[2:])
        if self.buffer is None and self.fallback is None and same:
            self.buffer = prefix.new_empty((shape[0], self.count, *shape[1:]))
        if (self.fallback is not None or not same or self.buffer is None
                or self.written >= self.count or self.buffer[:, 0].shape != shape
                or self.buffer.dtype != prefix.dtype or self.buffer.device != prefix.device):
            if self.fallback is None:
                self.fallback = [] if self.buffer is None else list(self.buffer[:, :self.written].unbind(1))
                self.buffer = None
            self.fallback.append(torch.cat((prefix, suffix), dim=1))
            return
        slot = self.buffer[:, self.written]
        slot[:, :prefix.shape[1]].copy_(prefix)
        slot[:, prefix.shape[1]:].copy_(suffix)
        self.written += 1

    def finish(self):
        if self.fallback is not None:
            return torch.stack(self.fallback, dim=1)
        if self.written != self.count:
            return self.buffer[:, :self.written].contiguous()
        return self.buffer


def complete_prefix_sources(rows, *, special_tokens=()):
    """Map a complete unpadded token prefix to its longest available extension.

    This intentionally does not infer shared KV state for divergent suffixes.
    """
    # Sorted distinct rows form a prefix forest. Finalize each subtree
    # once and propagate its longest descendant; ties keep input order.
    groups = {}
    for ordinal, (name, row) in enumerate(rows.items()):
        if row and not any(token in special_tokens for token in row):
            groups.setdefault(tuple(row), []).append((ordinal, name))
    sources, stack = {}, []

    def finish():
        row, names, best_child = stack.pop()
        own = (len(row), -names[0][0], names[0][1])
        if best_child is not None:
            for _, name in names:
                sources[name] = best_child[2]
        best = best_child if best_child is not None else own
        if stack and (stack[-1][2] is None or best[:2] > stack[-1][2][:2]):
            stack[-1][2] = best

    for row in sorted(groups):
        while stack and row[:len(stack[-1][0])] != stack[-1][0]:
            finish()
        stack.append([row, groups[row], None])
    while stack:
        finish()
    return sources
