"""Experimental read-only CPU backing for audited native sharded stages.

Temporary GPU replacements are used only inside functional_call. Original
parameters never undergo a GPU-to-CPU copy. A per-device staging ceiling
includes pending and compute-retired copies, not just the next block.
"""
from contextvars import ContextVar
from dataclasses import dataclass, field
import sys

import torch

from backend.packed_weight_identity import TransferSource
from backend.memory_errors import fatal_cuda_error, is_device_allocation_oom
from backend.transfer_ownership import (
    ensure_transfer_healthy, query_owned, synchronize_owned, record_owned, quarantine,
)

_TEMPORARY = ContextVar("forge_temporary_stage", default=None)
_TEMPORARY_COPY = ContextVar("forge_temporary_stage_copy", default=None)
_MIN_HEADROOM = 384 * 1024**2


@dataclass(frozen=True)
class StageSpec:
    device: torch.device
    budget: int
    pre_hook: int
    post_hook: int


def is_temporary_stage(block):
    return _TEMPORARY.get() is block


def invoke_temporary(block, values, args, kwargs, *, copy=None):
    token = _TEMPORARY.set(block)
    copy_token = _TEMPORARY_COPY.set(copy)
    try:
        return torch.func.functional_call(block, values, args, kwargs, strict=True)
    finally:
        _TEMPORARY_COPY.reset(copy_token)
        _TEMPORARY.reset(token)


def mark_native_gguf_completed(module, weight):
    copy = _TEMPORARY_COPY.get()
    return copy.mark_gguf(module, weight) if copy is not None else False


def model_hooks_safe(model, specs, blocks=None):
    """Do not prefetch across external hooks, even on resident stages."""
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    blocks = model.blocks if blocks is None else blocks
    own = {id(blocks[index]): spec for index, spec in specs.items()}
    for module in model.modules():
        spec = own.get(id(module))
        if (module.training or set(module._forward_pre_hooks) != ({spec.pre_hook} if spec else set())
                or set(module._forward_hooks) != ({spec.post_hook} if spec else set())
                or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))):
            return False
    return True


# Exact classes whose native stage calls are routed through the dispatcher.
_NATIVE_CHILDREN = {
    "backend.nn.krea": "SingleStreamBlock Attention SwiGLU QKNorm RMSNorm DoubleSharedModulation",
    "backend.nn.flux": "DoubleStreamBlock SingleStreamBlock SelfAttention QKNorm Modulation SiLUActivation YakMLP",
    "backend.nn.lumina": "JointTransformerBlock JointAttention FeedForward",
    "backend.nn.anima": "Block SelfCrossAttention GPT2FeedForward",
    "backend.nn.qwen": "QwenImageTransformerBlock Attention FeedForward GELU",
    "backend.nn.qwen21": "QwenImage21TransformerBlock Attention SwiGLUFeedForward ZeroCenteredRMSNorm",
    "backend.nn.moss_image": "Block",
    "backend.nn.wan": "WanAttentionBlock WanSelfAttention WanT2VCrossAttention WanI2VCrossAttention",
    "backend.nn.unet": "TimestepEmbedSequential ResBlock SpatialTransformer BasicTransformerBlock CrossAttention FeedForward GEGLU Upsample Downsample",
    "backend.nn.pixeldit.model": "MMDiTBlockT2I MMDiTJointAttention",
    "backend.nn.pixeldit.modules": "PiTBlock RotaryAttention",
    "backend.nn.pixeldit.mmdit": "Mlp FeedForwardSwiGLU",
}
_TORCH_CHILDREN = (torch.nn.Sequential, torch.nn.ModuleList, torch.nn.ModuleDict,
                   torch.nn.Identity, torch.nn.GELU, torch.nn.SiLU, torch.nn.Dropout,
                   torch.nn.ReLU, torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d,
                   torch.nn.Conv3d, torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm,
                   torch.nn.AvgPool2d, torch.nn.AvgPool3d)


def native_child_safe(module):
    from backend.operations import ForgeOperations, ForgeOperationsFP8, ForgeOperationsGGUF
    from backend.operations_mixed_precision import is_native_mixed_linear

    cls = type(module)
    if cls in _TORCH_CHILDREN:
        return True
    if cls.__name__ in _NATIVE_CHILDREN.get(cls.__module__, "").split():
        return getattr(sys.modules.get(cls.__module__), cls.__name__, None) is cls
    if cls is ForgeOperations.Linear:
        return getattr(module.forward, "__func__", None) is ForgeOperations.Linear._forge_native_forward
    if cls is ForgeOperationsGGUF.Linear:
        from backend.operations import native_gguf_linear
        return native_gguf_linear(module)
    if cls in (ForgeOperations.Conv1d, ForgeOperations.Conv2d, ForgeOperations.Conv3d,
               ForgeOperations.LayerNorm, ForgeOperations.RMSNorm, ForgeOperations.GroupNorm,
               ForgeOperationsFP8.Linear,
               ForgeOperationsGGUF.Conv2d, ForgeOperationsGGUF.Embedding):
        return True
    return is_native_mixed_linear(module)


def native_stage_safe(block, spec):
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    for module in block.modules():
        root = module is block
        if (module.training or set(module._forward_pre_hooks) != ({spec.pre_hook} if root else set())
                or set(module._forward_hooks) != ({spec.post_hook} if root else set())
                or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
                or getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
                or getattr(module, "forge_force_cast_weights", False)
                or not native_child_safe(module)):
            return False
    return True


def named_tensors(block):
    return dict((*block.named_parameters(remove_duplicate=False), *block.named_buffers(remove_duplicate=False)))


@dataclass
class Source:
    name: str
    stamp: object
    parts: tuple
    packed: bool = False

    def matches(self, value):
        return self.stamp.matches(value) if self.packed else self.stamp.matches(value, value)

    def rebuild(self, parts):
        return self.stamp.rebuild(parts) if self.packed else parts[0]


def snapshot_sources(block):
    sources = []
    addresses = set()
    owners = set()
    for name, value in named_tensors(block).items():
        if value.device.type != "cpu" or id(value) in owners:
            return None
        owners.add(id(value))
        try:
            if type(value) in (torch.Tensor, torch.nn.Parameter):
                stamp = TransferSource(value, value)
                source = Source(name, stamp, (stamp.raw,))
            else:
                if type(value).__name__ == "ParameterGGUF":
                    from backend.loading.gguf.gguf_stage_storage import gguf_stage_storage
                    stamp = gguf_stage_storage(value)
                else:
                    from backend.quantization.layouts.quantized_storage import packed_storage
                    stamp = packed_storage(value)
                if stamp is None or None in stamp.versions:
                    return None
                source = Source(name, stamp, stamp.transfer_parts, True)
            for part in source.parts:
                if (type(part) is not torch.Tensor or part.device.type != "cpu" or not part.is_contiguous()
                        or not part.numel() or part.storage_offset() != 0
                        or part.untyped_storage().nbytes() != part.numel() * part.element_size()):
                    return None
                pointer = part.untyped_storage().data_ptr()
                if pointer in addresses:
                    return None
                addresses.add(pointer)
            sources.append(source)
        except (RuntimeError, TypeError, ValueError, AttributeError) as error:
            if fatal_cuda_error(error):
                raise
            return None
    return tuple(sources) if sources else None


@dataclass
class StageCopy:
    device: torch.device
    size: int
    sources: tuple
    values: dict
    raw: tuple
    ready: object
    reusable: bool = False
    readonly_gguf: set = field(default_factory=set, init=False)
    gguf_values: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        from backend.gguf_stage_storage import GGUFStageStorage
        offset = 0
        for source in self.sources:
            if type(source.stamp) is GGUFStageStorage and source.stamp.source.gguf_cls is not None:
                self.gguf_values[id(self.values[source.name])] = (source, self.raw[offset])
            offset += len(source.parts)

    def mark_gguf(self, module, weight):
        from backend.gguf_stage_storage import _metadata
        item = self.gguf_values.get(id(module.weight))
        if item is None or weight.device != self.device:
            return False
        source, raw = item
        if (weight.baked or _metadata(weight) != source.stamp.metadata
                or weight.data.data_ptr() != raw.data_ptr()
                or weight.data.shape != raw.shape or weight.data.dtype != raw.dtype):
            return False
        self.readonly_gguf.add(source.name)
        return True

    def valid(self, block):
        current = named_tensors(block)
        return len(current) == len(self.sources) and all(
            source.name in current and source.matches(current[source.name]) for source in self.sources)


def output_storage_disjoint(output, raw):
    """Reject returned aliases and unknown result containers before recycling."""
    try:
        pointers = {(part.device, part.untyped_storage().data_ptr()) for part in raw}
        def check(value):
            if type(value) is torch.Tensor:
                return (value.device, value.untyped_storage().data_ptr()) not in pointers
            if type(value) in (tuple, list):
                return all(check(item) for item in value)
            if type(value) is dict:
                return all(check(item) for item in value.values())
            return value is None or type(value) in (bool, int, float)
        return check(output)
    except (AttributeError, TypeError, RuntimeError) as error:
        if fatal_cuda_error(error):
            raise
        return False


class StagePipeline:
    def __init__(self, blocks, specs, *, pools=None, headrooms=None):
        self.blocks, self.specs = blocks, specs
        self.pools = pools if pools is not None else {}
        self.headrooms = headrooms if headrooms is not None else {}
        self.streams = {}
        self.pending = {}
        self.retired = []

    def _offer(self, copy, *, unused=False, done=None):
        pool = self.pools.get(copy.device)
        if pool is None or not (unused or getattr(copy, "reusable", False)):
            return
        offset = 0
        for source in copy.sources:
            count = len(source.parts)
            # Only exact read-only native GGUF consumers (or unused copies)
            # may publish packed content after the completion event.
            from backend.gguf_stage_storage import GGUFStageStorage, _metadata
            gguf = type(source.stamp) is GGUFStageStorage
            readonly = gguf and source.name in copy.readonly_gguf
            if readonly:
                value = copy.values[source.name]
                readonly = (not value.baked and _metadata(value) == source.stamp.metadata
                            and value.data.data_ptr() == copy.raw[offset].data_ptr())
            if unused or not source.packed or readonly:
                tag = None
                if gguf and source.stamp.matches(source.stamp.source):
                    tag = (source.stamp, copy.ready if unused else done)
                pool.offer(copy.raw[offset:offset + count], pool.budget - self.charged(copy.device),
                           content=tag)
            offset += count

    def reap(self):
        remaining, completed = [], []
        for copy, done in self.retired:
            if query_owned(done, self, "Sharded stage retirement query"):
                completed.append((copy, done))
            else:
                remaining.append((copy, done))
        self.retired = remaining
        for copy, done in completed:
            self._offer(copy, done=done)

    def charged(self, device):
        return (sum(copy.size for copy in self.pending.values() if copy.device == device)
                + sum(copy.size for copy, _ in self.retired if copy.device == device))

    def stage(self, index):
        ensure_transfer_healthy(self)
        if index in self.pending:
            return True
        spec = self.specs.get(index)
        if spec is None or not native_stage_safe(self.blocks[index], spec):
            return False
        self.reap()
        sources = snapshot_sources(self.blocks[index])
        if sources is None:
            return False
        size = sum(part.numel() * part.element_size() for source in sources for part in source.parts)
        charged = self.charged(spec.device)
        if size + charged > spec.budget:
            return False
        from backend import memory_management as mm
        pool = self.pools.get(spec.device)
        headroom = self.headrooms.get(spec.device)
        margin = headroom.margin if headroom is not None else _MIN_HEADROOM
        if mm.get_free_memory(spec.device) < size + margin:
            if pool is not None:
                pool.clear()
            if mm.get_free_memory(spec.device) < size + margin:
                return False
        stream = self.streams.get(spec.device)
        if stream is None:
            stream = self.streams[spec.device] = torch.cuda.Stream(device=spec.device)
        values, raw = {}, []
        allocated = 0
        # Register all destinations before the first asynchronous copy. A
        # partial submission must not lose an earlier destination or source.
        owners = (self, sources, raw, values, stream)
        with torch.cuda.device(spec.device), torch.cuda.stream(stream):
            try:
                for source in sources:
                    required = sum(part.numel() * part.element_size() for part in source.parts)
                    from backend.gguf_stage_storage import GGUFStageStorage
                    cached = (pool.take_cached(source.parts, spec.device, source.stamp.source, max_bytes=required)
                              if pool is not None and type(source.stamp) is GGUFStageStorage else None)
                    if cached is not None:
                        parts, ready = cached
                        raw.extend(parts)
                        stream.wait_event(ready)
                    else:
                        parts = pool.take(source.parts, spec.device) if pool is not None else None
                        if parts is None:
                            if pool is not None:
                                pool.trim(spec.budget - charged - allocated - required)
                            parts = tuple(torch.empty_like(part, device=spec.device) for part in source.parts)
                        raw.extend(parts)
                        for dst, src in zip(parts, source.parts):
                            dst.copy_(src, non_blocking=True)
                    allocated += required
                    values[source.name] = source.rebuild(parts)
                ready = torch.cuda.Event()
                ready.record(stream)
                self.pending[index] = StageCopy(spec.device, size, sources, values, tuple(raw), ready)
            except BaseException as error:
                if fatal_cuda_error(error):
                    quarantine(owners, error, "Sharded stage copy submission")
                synchronize_owned(stream, owners, "Sharded stage copy recovery")
                if not is_device_allocation_oom(error, spec.device):
                    raise
                if headroom is not None:
                    headroom.failed()
                if pool is not None:
                    pool.clear()
                return False
        if headroom is not None:
            headroom.succeeded()
        return True

    def drain(self, device):
        # Before the original whole-block hook runs, release the staging
        # budget on that device. Do not synchronize unrelated devices.
        for index, copy in list(self.pending.items()):
            if copy.device == device:
                synchronize_owned(copy.ready, self, "Sharded stage pending copy drain")
                del self.pending[index]
        remaining = []
        for copy, done in self.retired:
            if copy.device == device:
                synchronize_owned(done, self, "Sharded stage consumer drain")
            else:
                remaining.append((copy, done))
        self.retired = remaining
        pool = self.pools.get(device)
        if pool is not None:
            pool.clear()

    def run(self, index, *args, **kwargs):
        return self.run_on(index, args[0].device, *args, **kwargs)

    def run_on(self, index, device, *args, **kwargs):
        block = self.blocks[index]
        spec = self.specs.get(index)
        if spec is None:
            self.stage(index + 1)
            return block(*args, **kwargs)
        if not self.stage(index):
            self.drain(spec.device)
            if not self.stage(index):
                return block(*args, **kwargs)
        copy = self.pending[index]
        if (device != spec.device or not native_stage_safe(block, spec) or not copy.valid(block)):
            del copy  # Do not retain a stale GPU allocation during fallback.
            self.drain(spec.device)
            return block(*args, **kwargs)
        # Current copy is still charged while trying the next one. Consecutive
        # large blocks on the same GPU therefore never overcommit staging.
        self.stage(index + 1)
        current = torch.cuda.current_stream(spec.device)
        try:
            current.wait_event(copy.ready)
            for part in copy.raw:
                part.record_stream(current)
        except BaseException as error:
            quarantine((self, copy, current), error, "Sharded stage consumer handoff")
        fatal = False
        try:
            output = invoke_temporary(block, copy.values, args, kwargs, copy=copy)
            if self.pools.get(spec.device) is not None:
                copy.reusable = output_storage_disjoint(output, copy.raw)
            return output
        except BaseException as error:
            fatal = fatal_cuda_error(error)
            if fatal:
                quarantine((self, copy, current), error, "Sharded stage compute")
            raise
        finally:
            if not fatal:
                done = record_owned(current, (self, copy), "Sharded stage consumer retirement")
                try:
                    self.retired.append((copy, done))
                except BaseException:
                    synchronize_owned(done, (self, copy), "Sharded stage retirement recovery")
                    raise
                self.pending.pop(index)


    def close(self, *, preserve_pool=False):
        # Never discard copy owners after an unproven synchronization.
        # Consumer allocations already have record_stream ownership.
        ensure_transfer_healthy(self)
        for stream in self.streams.values():
            synchronize_owned(stream, self, "Sharded stage copy drain")
        if preserve_pool:
            self.reap()
            unused = tuple(self.pending.values())
            self.pending.clear()
            for copy in unused:
                self._offer(copy, unused=True)
        else:
            for pool in self.pools.values():
                pool.clear()
        self.pending.clear()
        self.retired.clear()
        self.streams.clear()
