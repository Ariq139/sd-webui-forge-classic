"""Bounded CPU cache of exact, ordinary native token-weight encoder outputs.

No paired/prefix-sliced outputs are recorded under the ordinary encode key.
"""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
import numbers
import struct
from weakref import ref

import torch

from backend.text_processing.cache_budget import live_cache_capacity, key_fits, key_bytes

_ACTIVE = ContextVar("forge_raw_token_cache", default=None)

# Compatibility constant only; admission is byte-budgeted.
MAX_TOKENS = 4096


def token_key(chunks, *, max_bytes=None):
    """Use exact effective IDs and finite weights within a host key budget."""
    try:
        return _token_key(chunks, max_bytes=max_bytes)
    except MemoryError:
        return None


def _token_key(chunks, *, max_bytes=None):
    budget = live_cache_capacity() // 16 if max_bytes is None else max_bytes
    if not key_fits(chunks, budget):
        return None
    out = []
    for row in chunks:
        entries = []
        for entry in row:
            if type(entry) not in (tuple, list) or len(entry) != 2:
                return None
            token, weight = entry
            if not isinstance(token, numbers.Integral) or type(weight) not in (int, float):
                return None
            try:
                weight64 = float(weight)
            except OverflowError:
                return None
            if not isfinite(weight64):
                return None
            entries.append((int(token), struct.pack(">d", weight64)))
        out.append(tuple(entries))
    key = tuple(out)
    return key if key_bytes(key) <= budget else None


def copy_result(value, *, clone=True):
    if type(value) is not tuple or len(value) not in (2, 3):
        return None, 0
    tensors = list(value[:2])
    if len(value) == 3:
        if type(value[2]) is not dict or set(value[2]) != {"attention_mask"}:
            return None, 0
        tensors.append(value[2]["attention_mask"])
    if tensors[0] is None or any(t is not None and (type(t) is not torch.Tensor
            or t.device.type != "cpu" or t.layout != torch.strided) for t in tensors):
        return None, 0
    size = sum(t.numel() * t.element_size() for t in tensors if t is not None)
    if clone:
        tensors = [None if t is None else t.detach().clone(memory_format=torch.contiguous_format) for t in tensors]
    result = tuple(tensors[:2])
    if len(value) == 3:
        result += ({"attention_mask": tensors[2]},)
    return result, size


class RawTokenCache:
    def __init__(self, max_bytes=None, max_entries=None):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.clear()

    def capacity(self):
        return live_cache_capacity() if self.max_bytes is None else max(0, self.max_bytes)

    def trim(self, capacity):
        while self.entries and (self.used > capacity or
                self.max_entries is not None and len(self.entries) > self.max_entries):
            self.used -= self.entries.popitem(last=False)[1][1]

    def clear(self):
        self.signature, self.entries, self.used = None, OrderedDict(), 0

    def select(self, signature):
        if signature != self.signature:
            self.clear()
            self.signature = signature

    def get(self, key):
        self.trim(self.capacity())
        entry = self.entries.get(key)
        if entry is None:
            return None
        self.entries.move_to_end(key)
        from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
        try:
            return copy_result(entry[0])[0]
        except (MemoryError, RuntimeError) as error:
            if not is_cpu_cache_allocation_failure(error):
                raise
            self.clear()
            return None

    def put(self, key, value):
        capacity = self.capacity()
        self.trim(capacity)
        _, payload = copy_result(value, clone=False)
        size = payload + key_bytes(key)
        if payload <= 0 or size > capacity or (self.max_entries is not None and self.max_entries < 1):
            return
        if key in self.entries:
            self.used -= self.entries.pop(key)[1]
        while self.entries and (self.used + size > capacity or
                self.max_entries is not None and len(self.entries) >= self.max_entries):
            self.used -= self.entries.popitem(last=False)[1][1]
        from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
        try:
            copy, _ = copy_result(value)
        except (MemoryError, RuntimeError) as error:
            if not is_cpu_cache_allocation_failure(error):
                raise
            self.clear()
            return
        self.entries[key] = copy, size
        self.used += size


_CACHE = RawTokenCache()


def clear_raw_token_cache():
    _CACHE.clear()


def _owner_gone(owner):
    if _CACHE.signature is not None and _CACHE.signature[0] is owner:
        _CACHE.clear()


def tensor_stamp(t):
    if type(t) not in (torch.Tensor, torch.nn.Parameter) or t.layout != torch.strided:
        return None
    try:
        return (id(t), t._version, t.data_ptr(), t.device, t.dtype, tuple(t.shape), tuple(t.stride()))
    except RuntimeError:
        return None


def signature(patcher, encoder, component):
    from backend import memory_management as mm
    from backend.args import args
    from backend.text_processing.embedding_residency import patcher_safe, clean_encoder, t5_contract, execution_device
    from backend.memory.placement.placement_scope import applied_scope
    from backend.text_processing.prefix_reuse import prefix_arithmetic_safe
    from backend.single_gpu_fastpaths import single_gpu_flag, device_flag
    from modules.shared import opts
    if (not getattr(opts, "persistent_cond_cache", False) or not patcher_safe(patcher)
            or mm.intermediate_device().type != "cpu" or torch.is_autocast_enabled("cpu") or not clean_encoder(encoder)
            or not prefix_arithmetic_safe(encoder.transformer)
            or patcher.current_device != patcher.load_device
            or patcher.model.current_weight_patches_uuid != patcher.patches_uuid
            or hasattr(encoder, "gen_empty_tokens")):
        return None
    model = encoder.transformer
    if component in ("t5xxl", "umt5xxl"):
        if not t5_contract(patcher, encoder, component):
            return None
        from backend.nn import t5 as native
        cfg = model.config
    else:
        from backend.nn.llm import llama as native
        if (component not in ("qwen3_06b", "qwen3") or getattr(patcher.model, component, None) is not model
                or type(model) not in (native.Qwen3_06B, native.Qwen3_4B, native.Qwen3_8B)
                or type(model.model) is not native.Llama2_
                or set(patcher.model._modules) != {component}
                or getattr(model.get_input_embeddings, "__func__", None) is not native.BaseLlama.get_input_embeddings
                or "get_input_embeddings" in vars(model)
                or getattr(model.forward, "__func__", None) is not native.BaseLlama.forward):
            return None
        cfg = model.model.config
    stamps = tuple(tensor_stamp(t) for t in (*model.parameters(), *model.buffers()))
    if None in stamps:
        return None
    layer = tuple(encoder.layer) if type(encoder.layer) is list else encoder.layer
    return (ref(encoder, _owner_gone), id(model), patcher.patches_uuid, patcher.load_device,
            execution_device(encoder), applied_scope(patcher.model), stamps, repr(cfg),
            id(native.attention_function), layer, encoder.layer_idx, tuple(sorted(encoder.special_tokens.items())),
            encoder.layer_norm_hidden_state, encoder.enable_attention_masks, encoder.zero_out_masked,
            encoder.return_projected_pooled, encoder.return_attention_masks, getattr(encoder, "intermediate_only", False),
            torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32),
            torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled(),
            getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
            getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None),
            tuple(f() for f in (torch.backends.cuda.flash_sdp_enabled,
                torch.backends.cuda.math_sdp_enabled, torch.backends.cuda.mem_efficient_sdp_enabled)),
            tuple(single_gpu_flag(n) for n in
                ("remaining_experiments", "memory_safeguards", "experimental_memory_optimizations", "activation_space_lora")),
            device_flag("qwen_intermediate_only", patcher.load_device), bool(getattr(args, "deterministic", False)))


@contextmanager
def token_cache_scope(patcher, encoder, component):
    from modules.shared import opts
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not getattr(opts, "persistent_cond_cache", False) or not single_gpu_flag("experimental_memory_optimizations"):
        clear_raw_token_cache()
        state = None
    else:
        state = (patcher, encoder, component)
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def lookup(encoder, chunks):
    state = _ACTIVE.get()
    if state is None or state[1] is not encoder:
        return None, None
    capacity = _CACHE.capacity()
    _CACHE.trim(capacity)
    if capacity <= 0:
        return None, None
    stamp = signature(*state)
    _CACHE.select(stamp)
    key = token_key(chunks, max_bytes=capacity // 16) if stamp is not None else None
    if key is None:
        return None, None
    value = _CACHE.get(key)
    return (stamp, key), value


def remember(encoder, ticket, value):
    state = _ACTIVE.get()
    if ticket is None or state is None or state[1] is not encoder:
        return
    stamp, key = ticket
    current = signature(*state)
    _CACHE.select(current)
    if current == stamp:
        _CACHE.put(key, value)
