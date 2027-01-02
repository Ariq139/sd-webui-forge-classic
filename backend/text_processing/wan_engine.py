# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/wan.py

import numbers

import torch

from backend.args import dynamic_args
from backend.text_processing import emphasis
from modules.shared import opts

from ._comfy import EMBEDDINGS, INF, SDClipModel, SDTokenizer


class UMT5XXLEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder.transformer, layer="last", layer_idx=None, special_tokens={"end": 1, "pad": 0}, enable_attention_masks=True, zero_out_masked=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, pad_to_max_length=False, max_length=INF, min_length=512, pad_token=0)

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.get_current_option(opts.emphasis)()

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        return self.tokenizer.tokenizer(texts)["input_ids"]

    def _conditioning_chunks(self, line):
        chunk = self.tokenizer.tokenize_with_weights(line, disable_weights=self.emphasis.name == "None")
        if self.emphasis.name == "Ignore":
            chunk = [[(x[0], 1.0) for x in inner] for inner in chunk]
        return chunk

    def __call__(self, texts: list[str], *, patcher=None) -> list[torch.Tensor]:
        if any(emphasis.uses_emphasis(text) for text in texts) and self.emphasis.name in ("None", "Ignore"):
            dynamic_args.last_extra_generation_params["Emphasis"] = self.emphasis.name

        zs: list[torch.Tensor] = []
        cache: dict[str, torch.Tensor] = {}
        chunks = {}
        device = _batch_device(self.text_encoder, patcher, texts)
        if device is not None:
            chunks = {line: self._conditioning_chunks(line) for line in dict.fromkeys(texts)}
            cache = _batch_conditioning(self.text_encoder, chunks, device)

        for line in texts:
            if line not in cache:
                chunk = chunks[line] if line in chunks else self._conditioning_chunks(line)
                cache[line] = self.text_encoder.encode_token_weights(chunk)[0]
            zs.extend(cache[line])
        return zs


_NATIVE_UMT5_CALL = UMT5XXLEngine.__call__


def _batch_device(encoder, patcher, texts):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (patcher is None or len(set(texts)) < 2
            or not single_gpu_flag("experimental_memory_optimizations")):
        return None
    from backend.device_capability import cuda_inference_context
    from backend.text_processing.embedding_residency import patcher_safe, t5_contract, execution_device
    from backend.text_processing.prefix_reuse import batch_arithmetic_safe
    from backend.nn import t5
    from backend import attention as attention_backend
    # Do not assume row independence for a quantizing or custom attention
    # backend. Keep those encoders on their ordinary per-prompt route.
    if t5.attention_function not in (attention_backend.attention_pytorch, attention_backend.attention_basic):
        return None
    if (not patcher_safe(patcher) or not t5_contract(patcher, encoder, "umt5xxl")
            or not encoder.enable_attention_masks or not encoder.zero_out_masked
            or encoder.return_attention_masks
            or encoder.transformer.config.get("model_type") != "umt5"):
        return None
    device = execution_device(encoder)
    if (device != patcher.load_device or not cuda_inference_context(device)
            or not batch_arithmetic_safe(encoder.transformer, device)):
        return None
    return device


def _batch_conditioning(encoder, chunks, device):
    """Group only unweighted integer-token prompts with identical lengths."""
    from backend import memory_management as mm
    from backend.physical_vram import cuda_free_bytes
    from backend.native_prompt_batch import encode_equal_length, umt5_workspace
    from backend.text_processing.token_cache import lookup, remember

    cache, tokens, tickets, groups = {}, {}, {}, {}
    for line, sections in chunks.items():
        if len(sections) != 1 or not sections[0] or any(
                not isinstance(token, numbers.Integral) or weight != 1.0
                for token, weight in sections[0]):
            continue
        ticket, cached = lookup(encoder, sections)
        if cached is not None:
            cache[line] = cached[0]
            continue
        row = [int(token) for token, _ in sections[0]]
        tokens[line], tickets[line] = row, ticket
        groups.setdefault(len(row), []).append(line)

    cfg = encoder.transformer.config
    for length, group in groups.items():
        if len(group) < 2:
            continue

        def fits(count, free):
            return count <= 8 and umt5_workspace(cfg, length, count) <= free

        def run(names):
            # SDClipModel preserves per-row EOS/padding masks and zeroing.
            return encoder.forward([tokens[name] for name in names])[0]

        def commit(names, result):
            for line, row in zip(names, result):
                # Do not leave one prompt holding the complete batch owner.
                value = row.unsqueeze(0).to(device=mm.intermediate_device(), copy=True)
                cache[line] = value
                remember(encoder, tickets[line], (value, None))

        encode_equal_length(group, fits=fits, run=run, commit=commit, device=device,
                            cleanup=lambda: mm.soft_empty_cache(force=True),
                            snapshot=lambda: cuda_free_bytes(device))
    # Weighted/embedded/multi-section or allocation-declined prompts retain
    # their original encode_token_weights path and output ordering.
    return cache
