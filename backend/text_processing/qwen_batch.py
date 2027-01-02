"""Memory-admitted equal-length grouping for audited unweighted Qwen engines."""
import numbers

import torch

from backend import memory_management
from backend.single_gpu_fastpaths import single_gpu_flag
from backend.sampling.invariant_cache import cache_dependencies_safe


def _resident_encoder(encoder):
    from backend.nn.llm.llama import Qwen3_06B, Qwen3_4B, Qwen3_8B
    model = encoder.transformer
    if (type(model) not in (Qwen3_06B, Qwen3_4B, Qwen3_8B) or torch.is_grad_enabled()
            or not cache_dependencies_safe(model)
            or encoder._forward_hooks or encoder._forward_pre_hooks):
        return None
    from backend.text_processing.embedding_residency import execution_device, fully_resident_except_table
    device = execution_device(encoder)
    if device.type != "cuda" or not fully_resident_except_table(encoder, device, batching=True):
        return None
    return device


def _offloaded_pair_device(encoder, count):
    # Equal-length batching amortizes ordinary per-layer transfers. Do not
    # run divergent-prefix replay across offloaded blocks (extra transfers).
    from backend.nn.llm.llama import Qwen3_06B, Qwen3_4B, Qwen3_8B, Llama2_
    if (count < 2 or not single_gpu_flag("experimental_memory_optimizations")
            or type(encoder.transformer) not in (Qwen3_06B, Qwen3_4B, Qwen3_8B)
            or type(encoder.transformer.model) is not Llama2_):
        return None
    from backend.text_processing.embedding_residency import active_binding, patcher_safe, clean_encoder
    from backend.text_processing.prefix_reuse import batch_arithmetic_safe
    binding = active_binding(encoder)
    if (binding is None or not patcher_safe(binding.patcher) or not clean_encoder(encoder)
            or not batch_arithmetic_safe(encoder.transformer, binding.patcher.load_device)):
        return None
    return binding.patcher.load_device


def _single_unweighted_section(chunks):
    if len(chunks) != 1 or not chunks[0]:
        return None
    if any(not isinstance(token, numbers.Integral) or weight != 1.0 for token, weight in chunks[0]):
        return None
    return [int(token) for token, _ in chunks[0]]


def encode_prompt_pairs(encoder, tokenizer, formatted_lines, format_condition, *, chunks=None):
    """Return per-prompt outputs; None means retain the ordinary sequential path."""
    if not single_gpu_flag("qwen_batched_prompts"):
        return None
    unique = list(dict.fromkeys(formatted_lines))
    if len(unique) < 2:
        return None
    device = _resident_encoder(encoder)
    offloaded = device is None
    if offloaded:
        device = _offloaded_pair_device(encoder, len(unique))
    if device is None or device.type != "cuda":
        return None
    from backend.text_processing.prefix_reuse import clip_wrapper_safe
    if (not clip_wrapper_safe(encoder) or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(device.type)):
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
    if chunks is None:
        chunks = {line: tokenizer.tokenize_with_weights(line, disable_weights=True) for line in unique}
    cache = {}
    if single_gpu_flag("experimental_memory_optimizations"):
        from backend.text_processing.token_cache import lookup
        for line in unique:
            _, cached = lookup(encoder, chunks[line])
            if cached is not None:
                cache[line] = format_condition(cached[0])
    tokens = {line: _single_unweighted_section(chunks[line]) for line in unique if line not in cache}
    aliases = {}
    # A complete token prefix can be recovered from the longer causal output
    # without a KV cache. A separate layerwise path handles divergent suffixes.
    prefix_sources = {}
    if single_gpu_flag("remaining_experiments"):
        from backend.performance.remaining_performance import complete_prefix_sources
        from backend.text_processing.prefix_reuse import clip_wrapper_safe, prefix_arithmetic_safe
        if (clip_wrapper_safe(encoder) and prefix_arithmetic_safe(encoder.transformer)
                and encoder.enable_attention_masks and not getattr(encoder, "zero_out_masked", False)
                and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()
                and not torch.is_autocast_enabled(device.type)
                and not any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                            or getattr(m, "forge_force_cast_weights", False)
                            for m in encoder.transformer.modules())):
            if single_gpu_flag("experimental_memory_optimizations"):
                owners = {}
                for line, row in tuple(tokens.items()):
                    if row is not None:
                        key = tuple(row)
                        if key in owners:
                            aliases[line] = owners[key]
                            del tokens[line]
                        else:
                            owners[key] = line
            prefix_sources = complete_prefix_sources(tokens, special_tokens=tuple(
                value for key, value in encoder.special_tokens.items() if key in ("pad", "end")))
    if prefix_sources:
        by_source = {}
        for line, source in prefix_sources.items():
            by_source.setdefault(source, []).append(line)
        for source, lines in by_source.items():
            result = encoder.encode_token_weights(chunks[source])[0]
            if result.shape[-2] != len(tokens[source]):
                continue
            # Format slices first: format_condition may be a view or rearrangement.
            for line in lines:
                cache[line] = format_condition(result[..., :len(tokens[line]), :].clone())
            cache[source] = format_condition(result)
    if not offloaded and single_gpu_flag("remaining_experiments"):
        from backend.text_processing.prefix_reuse import common_prefix_pairs, try_shared_prefix_pair, clip_wrapper_safe
        if clip_wrapper_safe(encoder):
            candidates = {name: row for name, row in tokens.items() if name not in cache}
            forbidden = tuple(v for k, v in encoder.special_tokens.items() if k in ("pad", "end"))
            for a, b, prefix in common_prefix_pairs(candidates, forbidden=forbidden):
                result = try_shared_prefix_pair(encoder, tokens[a], tokens[b], prefix, device)
                if result is not None:
                    for line, row in zip((a, b), result):
                        cache[line] = format_condition(row.float().to(device=memory_management.intermediate_device()))
                del result
    groups = {}
    for line, row in tokens.items():
        if row is not None:
            groups.setdefault(len(row), []).append(line)
    from backend.native_prompt_batch import encode_equal_length, qwen_workspace, context_length_ok
    from backend.text_processing.prefix_reuse import batch_arithmetic_safe
    from backend.physical_vram import cuda_free_bytes
    from backend.nn.llm import llama
    from backend import attention as attention_backend
    if (llama.attention_function in (attention_backend.attention_pytorch, attention_backend.attention_basic)
            and batch_arithmetic_safe(encoder.transformer, device)):
        cfg = encoder.transformer.model.config
        outputs = (len(encoder.layer) if type(encoder.layer) is list else
                   len(encoder.transformer.model.layers) + 1 if encoder.layer == "all" else 1)
        for length, group in groups.items():
            if not context_length_ok(cfg, length):
                continue
            group = [line for line in group if line not in cache]
            def fits(count, available):
                return qwen_workspace(cfg, length, count, outputs) <= available

            def run(names):
                return encoder([tokens[name] for name in names])[0]

            def commit(names, result):
                for line, row in zip(names, result):
                    # Avoid retaining a view of the entire GPU batch.
                    cache[line] = format_condition(row.unsqueeze(0).to(
                        device=memory_management.intermediate_device(), copy=True))

            encode_equal_length(group, fits=fits, run=run, commit=commit, device=device,
                                cleanup=lambda: memory_management.soft_empty_cache(force=True),
                                snapshot=lambda: cuda_free_bytes(device))
    for line in unique:
        if line not in cache and line not in aliases:
            cache[line] = format_condition(encoder.encode_token_weights(chunks[line])[0])
    for line, owner in aliases.items():
        # Different resolved strings may still tokenize identically. Preserve
        # independent output ownership for those distinct strings.
        value = cache[owner]
        cache[line] = value.clone() if type(value) is torch.Tensor else format_condition(
            encoder.encode_token_weights(chunks[line])[0])
    return [row for line in formatted_lines for row in cache[line]]
