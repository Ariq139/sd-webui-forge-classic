"""Bounded CPU-only conditioning LRU for native text-only bulk requests."""
import copy
import torch


def snapshot_condition(value, max_bytes=64 * 1024**2):
    """Validate known containers and clone CPU tensors without GPU retention."""
    from modules import prompt_parser
    allowed = (prompt_parser.MulticondLearnedConditioning,
               prompt_parser.ComposableScheduledPromptConditioning)
    memo = {}
    seen = set()
    total = 0

    def visit(item):
        nonlocal total
        if id(item) in seen:
            return True
        seen.add(id(item))
        if type(item) is torch.Tensor:
            if item.device.type != "cpu" or item.layout != torch.strided:
                return False
            total += item.numel() * item.element_size()
            if total > max_bytes:
                return False
            memo[id(item)] = item.detach().clone(memory_format=torch.contiguous_format)
            return True
        if type(item) in (str, int, float, bool, type(None)):
            return True
        if type(item) in (list, tuple, prompt_parser.ScheduledPromptConditioning):
            return all(visit(part) for part in item)
        if type(item) is dict:
            return all(type(key) is str and visit(part) for key, part in item.items())
        if type(item) in allowed:
            return all(visit(part) for part in vars(item).values())
        return False

    if not visit(value) or not total:
        return None
    return copy.deepcopy(value, memo), total


def condition_key(p, function, prompts, params, extra_network_data):
    from modules.generation.batch.batch_resources import current_bulk
    from modules import prompt_parser
    if current_bulk() is None or extra_network_data or getattr(p, "enable_hr", False):
        return None
    if (type(prompts) is not prompt_parser.SdConditioning or any(type(s) is not str for s in prompts)
            or len(prompts) > 4096 or sum(len(s) for s in prompts) > 256 * 1024
            or function not in (prompt_parser.get_learned_conditioning, prompt_parser.get_multicond_learned_conditioning)):
        return None
    from backend.nn.llm.llama import Qwen3_06B, Qwen3_4B, Qwen3_8B
    from backend.nn.t5 import IntegratedT5
    from backend.patcher.clip import JointTextEncoder
    from backend.sampling.invariant_cache import cache_dependencies_safe
    clip = getattr(p.sd_model.forge_objects, "clip", None)
    if clip is None:
        return None
    patcher = clip.patcher
    root = patcher.model
    if (type(root) is not JointTextEncoder or patcher.patches or patcher.object_patches
            or patcher.weight_wrapper_patches or patcher.force_cast_weights
            or not all(type(child) in (Qwen3_06B, Qwen3_4B, Qwen3_8B, IntegratedT5)
                       and cache_dependencies_safe(child) for child in root.children())
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   for m in root.modules())):
        return None
    from weakref import ref
    key = (ref(root), patcher.patches_uuid, getattr(p.sd_model, "current_lora_hash", None),
           function, tuple(prompts), prompts.is_negative_prompt, prompts.width, prompts.height,
           prompts.distilled_cfg_scale, params[1:3], params[4:])
    try:
        hash(key)
    except TypeError:
        return None
    return key


def recall_condition(key):
    from modules.generation.batch.batch_resources import current_bulk
    bulk = current_bulk()
    if bulk is None or key is None:
        return None
    from backend.text_processing.cache_budget import live_cache_capacity
    from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
    bulk.conditions.trim(live_cache_capacity())
    entry = bulk.conditions.get(key)
    if entry is None:
        return None
    try:
        snapshot = snapshot_condition(entry[0], max_bytes=bulk.conditions.budget)
    except (MemoryError, RuntimeError) as error:
        if not is_cpu_cache_allocation_failure(error):
            raise
        bulk.conditions.clear()
        return None
    return None if snapshot is None else (snapshot[0], dict(entry[1]))


def remember_condition(key, condition, metadata):
    from modules.generation.batch.batch_resources import current_bulk
    bulk = current_bulk()
    if bulk is None or key is None:
        return
    if (type(metadata) is not dict or len(metadata) > 128
            or any(type(k) is not str or type(v) not in (str, int, float, bool, type(None))
                   for k, v in metadata.items())):
        return
    metadata_size = sum(len(k.encode("utf-8")) + len(str(v).encode("utf-8")) for k, v in metadata.items())
    if metadata_size > 256 * 1024:
        return
    from backend.text_processing.cache_budget import live_cache_capacity, key_bytes
    from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
    bulk.conditions.trim(live_cache_capacity())
    overhead = metadata_size + key_bytes(key)
    if overhead >= bulk.conditions.budget:
        return
    try:
        snapshot = snapshot_condition(condition, max_bytes=bulk.conditions.budget - overhead)
    except (MemoryError, RuntimeError) as error:
        if not is_cpu_cache_allocation_failure(error):
            raise
        bulk.conditions.clear()
        return
    if snapshot is not None:
        value, size = snapshot
        bulk.conditions.put(key, (value, dict(metadata)), size + overhead)
