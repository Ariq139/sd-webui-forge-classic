"""Bounded, CPU-only cache of raw Krea prompt states (not scheduled CFG)."""
from collections import OrderedDict
from weakref import WeakSet

import torch

from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
from backend.text_processing.cache_budget import live_cache_capacity, key_bytes

# Preserve the historical helper import without duplicating classification.
_cache_allocation_failure = is_cpu_cache_allocation_failure


_PROMPT_CACHES = WeakSet()


def reclaim_prompt_caches():
    from backend.text_processing.token_cache import clear_raw_token_cache
    clear_raw_token_cache()
    for cache in list(_PROMPT_CACHES):
        cache.clear()


class KreaPromptCache:
    def __init__(self, max_bytes=None, max_entries=None):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.used = 0
        self.signature = None
        _PROMPT_CACHES.add(self)

    def clear(self):
        self.entries.clear()
        self.used = 0
        self.signature = None

    def capacity(self):
        return live_cache_capacity() if self.max_bytes is None else max(0, self.max_bytes)

    @staticmethod
    def cost(key, value):
        return value.numel() * value.element_size() + key_bytes(key)

    def trim(self, capacity):
        while self.entries and (self.used > capacity or
                self.max_entries is not None and len(self.entries) > self.max_entries):
            key, old = self.entries.popitem(last=False)
            self.used -= self.cost(key, old)

    def prepare(self, signature, prompts, *, keys=None):
        self.trim(self.capacity())
        if signature is None or signature != self.signature:
            self.clear()
            self.signature = signature
        hits, missing = {}, []
        for line in dict.fromkeys(prompts):
            key = line if keys is None else keys.get(line)
            value = self.entries.get(key) if key is not None else None
            if value is None:
                missing.append(line)
            else:
                self.entries.move_to_end(key)
                try:
                    hits[line] = value.clone()
                except (MemoryError, RuntimeError) as error:
                    if not is_cpu_cache_allocation_failure(error):
                        raise
                    # Free retained prompt storage and encode a normal miss.
                    self.clear()
                    self.signature = signature
                    missing.append(line)
        return hits, missing

    def remember(self, line, value):
        if (self.signature is None or type(value) is not torch.Tensor
                or value.layout != torch.strided or value.device.type != "cpu"
                or value.ndim != 3 or tuple(value.shape[1:]) != (12, 2560)
                or not value.is_floating_point()):
            return
        capacity = self.capacity()
        self.trim(capacity)
        size = self.cost(line, value)
        if not value.numel() or size > capacity or (self.max_entries is not None and self.max_entries < 1):
            return
        old = self.entries.pop(line, None)
        if old is not None:
            self.used -= self.cost(line, old)
        while self.entries and (self.used + size > capacity or
                self.max_entries is not None and len(self.entries) >= self.max_entries):
            key, old = self.entries.popitem(last=False)
            self.used -= self.cost(key, old)
        # Independent storage; downstream prompt assembly may mutate outputs.
        try:
            copy = value.detach().clone(memory_format=torch.contiguous_format)
        except (MemoryError, RuntimeError) as error:
            if not is_cpu_cache_allocation_failure(error):
                raise
            self.clear()
            return
        self.entries[line] = copy
        self.used += size


def native_text_path(engine, patcher):
    from backend.nn.llm.llama import Qwen3VL, Qwen3VL_4BConfig, Llama2_
    from backend.patcher.base import ModelPatcher
    from backend.patcher.clip import JointTextEncoder
    from backend.text_processing.prefix_reuse import clip_wrapper_safe
    from backend.single_gpu_fastpaths import single_gpu_flag

    encoder = engine.text_encoder
    model = encoder.transformer
    root = patcher.model
    return (single_gpu_flag("memory_safeguards")
            and type(patcher) is ModelPatcher and type(root) is JointTextEncoder
            and type(model) is Qwen3VL and getattr(root, "qwen3vl_4b", None) is model
            and type(model.model) is Llama2_ and type(model.model.config) is Qwen3VL_4BConfig
            and encoder.layer == list(range(2, 36, 3)) and encoder.intermediate_only
            and not encoder.layer_norm_hidden_state and clip_wrapper_safe(encoder)
            and not root._forward_hooks and not root._forward_pre_hooks
            and not any(n in vars(root) for n in ("forward", "_forward", "_call_impl"))
            and not patcher.patches and not patcher.weight_wrapper_patches
            and not patcher.backup and not patcher.object_patches and not patcher.object_patches_backup
            and not patcher.force_cast_weights
            and patcher.model_options == {"transformer_options": {}}
            and not any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                        or getattr(m, "forge_force_cast_weights", False) for m in model.modules()))


def text_placement(engine, patcher, *, prompts=None, conservative=False):
    from backend import memory_management as mm
    from backend.single_gpu_fastpaths import device_flag
    from backend.memory.placement.placement_scope import applied_scope, build_scope
    from backend.args import args

    if (patcher.load_device.type != "cuda" or patcher.offload_device.type != "cpu"
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            or getattr(args, "gpu_only", False) or not native_text_path(engine, patcher)):
        return ()
    # A fully resident unscoped encoder already satisfies a narrower text
    # contract. Do not tear it down merely to exclude unused subtrees when
    # the next encode's original reserve is available without eviction.
    if (not applied_scope(patcher.model) and patcher.current_device == patcher.load_device
            and patcher.loaded_size() >= patcher.model_size() and mm.host_pressure_level() == 0):
        from backend.model_specific.krea.krea_batch_policy import conditioning_reserve
        reserve = None if conservative else conditioning_reserve(
            prompts, max(0, mm.minimum_inference_memory(patcher.load_device) - mm.extra_reserved_memory()))
        from backend.memory.recovery.adaptive_oom_budget import text_workspace
        required = text_workspace(patcher, prompts, memory=reserve or 0)
        if torch.cuda.mem_get_info(patcher.load_device)[0] >= required:
            return ()
    prefixes = ["qwen3vl_4b.visual"]
    # Krea takes pre-layer states; the last requested tap is before block 35.
    # Only omit that block/norm when the exact early-exit path is admitted.
    if (device_flag("qwen_intermediate_only", patcher.load_device)
            and device_flag("qwen_intermediate_only", torch.device("cpu"))):
        prefixes.extend(("qwen3vl_4b.model.layers.35", "qwen3vl_4b.model.norm"))
    scope = build_scope(patcher.model, prefixes, mm.module_size)
    return scope or (build_scope(patcher.model, prefixes[:1], mm.module_size) if len(prefixes) > 1 else ())


def cache_signature(engine, patcher, *, image_conditioning=False, conservative=False, scope=None):
    from backend import memory_management as mm
    from backend.args import args
    from modules.shared import opts
    from backend.single_gpu_fastpaths import single_gpu_flag, device_flag
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    if (blocks_parallel() or not opts.persistent_cond_cache or image_conditioning or conservative or patcher.load_device.type != "cuda"
            or getattr(args, "deterministic", False)
            or single_gpu_flag("krea_text_int8_activations")
            or mm.host_pressure_level() != 0 or not native_text_path(engine, patcher)
            or mm.intermediate_device().type != "cpu"):
        return None
    # Standard model swaps construct a new engine; patcher revisions identify
    # the immutable native encoder state. Never reuse through a text LoRA/hook.
    signature = (patcher.patches_uuid, patcher.load_device, id(engine.text_encoder.transformer),
            repr(engine.text_encoder.transformer.model.config), id(engine.tokenizer.tokenizer), engine.llama_template,
            tuple(engine.text_encoder.layer), torch.get_float32_matmul_precision(),
            single_gpu_flag("experimental_memory_optimizations"), device_flag("qwen_intermediate_only", patcher.load_device),
            bool(getattr(opts, "forge_auto_quantized_embedding_rows", True)),
            mm.nvfp4_embedding_rowwise_enabled(), mm.w4a8_embedding_rowwise_enabled(), mm.w4a16_embedding_rowwise_enabled(),
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(getattr(args, "experimental_performance", False)),
            bool(single_gpu_flag("krea_text_weight_only_triton")),
            bool(single_gpu_flag("krea_text_pairs")))
    if scope is None:
        return signature
    # Distinguish the experimental table/vision/ordinary placement paths
    # while retaining the original immutable native patch-revision contract.
    if patcher.weight_inplace_update:
        return None
    return signature + (id(patcher.model), tuple(scope),
                        device_flag("qwen_intermediate_only", torch.device("cpu")),
                        torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled(),
                        tuple(f() for f in (torch.backends.cuda.flash_sdp_enabled,
                            torch.backends.cuda.math_sdp_enabled, torch.backends.cuda.mem_efficient_sdp_enabled)))
