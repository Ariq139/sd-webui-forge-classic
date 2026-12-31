"""Exact prompt grouping for the two audited, unweighted Qwen engines."""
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
    if device.type != "cuda" or not fully_resident_except_table(encoder, device):
        return None
    return device


def _offloaded_pair_device(encoder, count):
    # Equal-length batching amortizes ordinary per-layer transfers. Do not
    # run divergent-prefix replay across offloaded blocks (extra transfers).
    if not 2 <= count <= 8 or not single_gpu_flag("experimental_memory_optimizations"):
        return None
    from backend.text_processing.embedding_residency import active_binding, patcher_safe, clean_encoder
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
    binding = active_binding(encoder)
    if (binding is None or not patcher_safe(binding.patcher) or not clean_encoder(encoder)
            or not prefix_arithmetic_safe(encoder.transformer)):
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
    if device is None:
        return None
    if chunks is None:
        chunks = {line: tokenizer.tokenize_with_weights(line, disable_weights=True) for line in unique}
    cache = {}
    if single_gpu_flag("experimental_memory_optimizations") and len(unique) <= 8:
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
                            for m in encoder.transformer.modules())
                and len(unique) <= 8):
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
        for source in dict.fromkeys(prefix_sources.values()):
            result = encoder.encode_token_weights(chunks[source])[0]
            if result.shape[-2] != len(tokens[source]):
                continue
            # Format slices first: format_condition may be a view or rearrangement.
            for line, owner in prefix_sources.items():
                if owner == source:
                    cache[line] = format_condition(result[..., :len(tokens[line]), :].clone())
            cache[source] = format_condition(result)
    if not offloaded and single_gpu_flag("remaining_experiments") and len(unique) <= 8:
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
    for length, group in groups.items():
        group = [line for line in group if line not in cache]
        from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
        if not prefix_arithmetic_safe(encoder.transformer):
            continue
        for i in range(0, len(group) - 1, 2):
            a, b = group[i:i + 2]
            # Conservative scratch allowance; never evict weights to batch.
            hidden = encoder.transformer.model.config.hidden_size
            intermediate = encoder.transformer.model.config.intermediate_size
            required = 512 * 1024**2 + 2 * length * (hidden * 12 + intermediate * 4) * 4 + 2 * length * length * 4
            if torch.cuda.mem_get_info(device)[0] < required:
                continue
            try:
                result = encoder([tokens[a], tokens[b]])[0]
            except torch.OutOfMemoryError:
                if not offloaded:
                    raise
                result = None
            if result is None:
                memory_management.soft_empty_cache(force=True)
                continue
            if result.shape[0] != 2:
                raise RuntimeError("Unexpected native Qwen prompt batch output")
            for line, row in zip((a, b), result):
                cache[line] = format_condition(row.unsqueeze(0).to(device=memory_management.intermediate_device()))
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
