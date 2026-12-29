"""Opt-in two-prompt Krea encoding with text-only, bounded admission."""
import numbers

import torch

from backend import memory_management


def _tokens(chunks):
    if len(chunks) != 1 or not chunks[0]:
        return None
    if any(not isinstance(t, numbers.Integral) or w != 1.0 for t, w in chunks[0]):
        return None
    row = [int(t) for t, _ in chunks[0]]
    # No padding, visual tokens, or external embeddings on this path.
    if len(row) > 512 or any(t in (151643, 151652, 151653, 151655, 151656) for t in row):
        return None
    return row


def _row_invariant(model, rows):
    from backend.quant_ops import QuantizedTensor
    from backend.operations_mixed_precision import is_native_mixed_linear
    for name, layer in model.named_modules():
        if (name == "norm" or name.startswith("norm.") or name == "layers.35"
                or name.startswith("layers.35.")):
            continue
        if (getattr(layer, "weight_function", None) or getattr(layer, "bias_function", None)
                or getattr(layer, "forge_force_cast_weights", False)):
            return False
        for p in layer.parameters(recurse=False):
            if isinstance(p, QuantizedTensor):
                if (p._layout_cls != "TensorWiseINT8Layout"
                        or getattr(p._params, "transposed", False)):
                    return False
                if name == "embed_tokens":
                    continue
                if (not is_native_mixed_linear(layer) or not layer._full_precision_mm
                        or rows >= layer.out_features):
                    return False
            elif type(p) is not torch.nn.Parameter or p.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                return False
    return True


def _required(cfg, length, pair_count=2):
    # FP32 snapshots, Q/K/V, dense fallback GEMM scratch and unfused mask.
    return (512 * 1024**2 + 4 * pair_count *
            (length * (cfg.hidden_size * 32 + cfg.intermediate_size * 8
                       + cfg.num_attention_heads * cfg.head_dim * 8)
             + cfg.num_attention_heads * length * length))


def try_krea_pairs(encoder, chunks):
    from backend.text_processing.krea_text_experiments import pairs_enabled
    from backend.text_processing.prefix_reuse import clip_wrapper_safe, common_prefix_pairs, run_shared_prefix
    from backend.nn.llm.llama import (Qwen3VL, Qwen3VL_4BConfig, Llama2_, TransformerBlock,
                                      Attention, MLP, precompute_freqs_cis, attention_function)
    from backend.attention import attention_pytorch
    from backend.performance import record_region
    if not pairs_enabled() or not 2 <= len(chunks) <= 8 or not clip_wrapper_safe(encoder):
        return {}
    wrapper = encoder.transformer
    if type(wrapper) is not Qwen3VL or type(wrapper.model) is not Llama2_:
        return {}
    model, cfg = wrapper.model, wrapper.model.config
    from backend.text_processing.embedding_residency import active_binding, execution_device, lookup_rows
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
    binding = active_binding(encoder)
    device = execution_device(encoder)
    if (type(cfg) is not Qwen3VL_4BConfig or model.normalize_in
            or encoder.layer != list(range(2, 36, 3)) or encoder.layer_norm_hidden_state
            or encoder.zero_out_masked or not encoder.enable_attention_masks
            or device.type != "cuda" or not torch.version.cuda or torch.version.hip
            or torch.cuda.get_device_capability(device) < (8, 0)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(device.type)
            or not all(type(l) is TransformerBlock and type(l.self_attn) is Attention and type(l.mlp) is MLP
                       for l in model.layers[:35])):
        return {}
    tokens = {name: row for name, value in chunks.items() if (row := _tokens(value)) is not None}
    if len(tokens) < 2 or not _row_invariant(model, 2 * max(map(len, tokens.values()))):
        return {}
    output = {}

    def fits(length):
        return torch.cuda.mem_get_info(device)[0] >= _required(cfg, length)

    def store(names, values):
        for name, value in zip(names, values):
            if tuple(value.shape) != (1, 12, len(tokens[name]), 2560):
                raise RuntimeError("Unexpected Krea prompt-pair conditioning shape")
            output[name] = value.float().to(device=memory_management.intermediate_device())

    def prefix_run(a, b, count):
        def embed(row):
            return lookup_rows(encoder, [row], device)

        def rope(start, end):
            return precompute_freqs_cis(cfg.head_dim, torch.arange(start, end, device=device).unsqueeze(0),
                                        cfg.rope_theta, cfg.rope_scale, cfg.rope_dims, device=device,
                                        interleaved_mrope = cfg.interleaved_mrope)

        left, right = tokens[a], tokens[b]
        with record_region("forge::krea_text_shared_prefix"):
            return run_shared_prefix(model.layers, embed(left[:count]), [embed(left[count:]), embed(right[count:])],
                                     rope(0, count), [rope(count, len(left)), rope(count, len(right))],
                                     attention_pytorch, tuple(encoder.layer), model.norm,
                                     reuse_workspace = True, direct_snapshots=True)

    # Shared-prefix execution makes several calls per block. Only use it
    # when all *executed* language weights are resident; vision and the
    # unused last layer do not need to be on the GPU.
    table_resident = all(p.device == device for p in model.embed_tokens.parameters())
    if binding is not None:
        # Only the dense arithmetic contract may extend divergent replay
        # to a scoped CPU table. Ordinary pairs still use native forward.
        table_resident = prefix_arithmetic_safe(wrapper)
    resident = table_resident and all(
        p.device == device for layer in model.layers[:35] for p in layer.parameters())
    if resident and attention_function is attention_pytorch:
        for a, b, count in common_prefix_pairs(tokens):
            if not fits(max(len(tokens[a]), len(tokens[b]))):
                continue
            try:
                values = prefix_run(a, b, count)
            except torch.OutOfMemoryError:
                values = None
            if values is None:
                memory_management.soft_empty_cache(force=True)
                continue
            store((a, b), values)
            del values

    # Equal-length rows require no padding or changed causal positions.
    # With partially offloaded layers this also amortizes weight transfer.
    groups = {}
    for name, row in tokens.items():
        if name not in output:
            groups.setdefault(len(row), []).append(name)
    for length, names in groups.items():
        for i in range(0, len(names) - 1, 2):
            a, b = names[i:i + 2]
            if not fits(length):
                continue
            try:
                with record_region("forge::krea_text_prompt_pair"):
                    values = encoder.forward([tokens[a], tokens[b]])[0]
            except torch.OutOfMemoryError:
                values = None
            if values is None:
                memory_management.soft_empty_cache(force=True)
                continue
            if values.shape[0] != 2:
                raise RuntimeError("Unexpected Krea prompt batch dimension")
            store((a, b), (values[0:1], values[1:2]))
            del values
    return output
