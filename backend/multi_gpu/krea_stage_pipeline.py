"""Experimental read-only CPU backing for audited sharded Krea stages.

Temporary GPU replacements are used only inside functional_call. Original
parameters never undergo a GPU-to-CPU copy. A per-device staging ceiling
includes pending and compute-retired copies, not just the next block.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from backend.packed_weight_identity import TransferSource

_TEMPORARY = ContextVar("forge_temporary_krea_stage", default=None)
_SAFE_OPTIONS = frozenset({"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                           "uncond_indices", "sampling_sigmas", "total_blocks",
                           "block_type", "block_index"})
_MIN_HEADROOM = 384 * 1024**2


@dataclass(frozen=True)
class StageSpec:
    device: torch.device
    budget: int
    pre_hook: int
    post_hook: int


def is_temporary_stage(block):
    return _TEMPORARY.get() is block


def invoke_temporary(block, values, args, kwargs):
    token = _TEMPORARY.set(block)
    try:
        return torch.func.functional_call(block, values, args, kwargs, strict=True)
    finally:
        _TEMPORARY.reset(token)


def model_hooks_safe(model, specs):
    """Do not prefetch across external hooks, even on resident stages."""
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    own = {id(model.blocks[index]): spec for index, spec in specs.items()}
    for module in model.modules():
        spec = own.get(id(module))
        if (module.training or set(module._forward_pre_hooks) != ({spec.pre_hook} if spec else set())
                or set(module._forward_hooks) != ({spec.post_hook} if spec else set())
                or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))):
            return False
    return True


def native_stage_safe(block, spec):
    from backend.nn.krea import SingleStreamBlock, Attention, SwiGLU, QKNorm, RMSNorm, DoubleSharedModulation
    from backend.operations import ForgeOperations
    from backend.operations_mixed_precision import is_native_mixed_linear

    if (type(block) is not SingleStreamBlock or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks):
        return False
    for module in block.modules():
        root = module is block
        if (module.training or set(module._forward_pre_hooks) != ({spec.pre_hook} if root else set())
                or set(module._forward_hooks) != ({spec.post_hook} if root else set())
                or any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
                or getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
                or getattr(module, "forge_force_cast_weights", False)):
            return False
        if type(module) in (SingleStreamBlock, Attention, SwiGLU, QKNorm, RMSNorm, DoubleSharedModulation):
            continue
        if (type(module) is ForgeOperations.Linear
                and getattr(module.forward, "__func__", None) is ForgeOperations.Linear._forge_native_forward):
            continue
        if is_native_mixed_linear(module):
            continue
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
                from backend.quantized_storage import int8_storage
                stamp = int8_storage(value)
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
        except (RuntimeError, TypeError, ValueError, AttributeError):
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

    def valid(self, block):
        current = named_tensors(block)
        return len(current) == len(self.sources) and all(
            source.name in current and source.matches(current[source.name]) for source in self.sources)


class StagePipeline:
    def __init__(self, blocks, specs):
        self.blocks, self.specs = blocks, specs
        self.streams = {}
        self.pending = {}
        self.retired = []

    def reap(self):
        self.retired = [(copy, done) for copy, done in self.retired if not done.query()]

    def charged(self, device):
        return (sum(copy.size for copy in self.pending.values() if copy.device == device)
                + sum(copy.size for copy, _ in self.retired if copy.device == device))

    def stage(self, index):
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
        if size + self.charged(spec.device) > spec.budget:
            return False
        from backend import memory_management as mm
        if mm.get_free_memory(spec.device) < size + _MIN_HEADROOM:
            return False
        stream = self.streams.get(spec.device)
        if stream is None:
            stream = self.streams[spec.device] = torch.cuda.Stream(device=spec.device)
        values, raw = {}, []
        with torch.cuda.device(spec.device), torch.cuda.stream(stream):
            try:
                for source in sources:
                    parts = tuple(part.to(device=spec.device, non_blocking=True) for part in source.parts)
                    raw.extend(parts)
                    values[source.name] = source.rebuild(parts)
                ready = torch.cuda.Event()
                ready.record(stream)
            except torch.cuda.OutOfMemoryError:
                stream.synchronize()
                return False
            except BaseException:
                stream.synchronize()
                raise
        self.pending[index] = StageCopy(spec.device, size, sources, values, tuple(raw), ready)
        return True

    def drain(self, device):
        # Before the original whole-block hook runs, release the staging
        # budget on that device. Do not synchronize unrelated devices.
        for index, copy in list(self.pending.items()):
            if copy.device == device:
                copy.ready.synchronize()
                del self.pending[index]
        remaining = []
        for copy, done in self.retired:
            if copy.device == device:
                done.synchronize()
            else:
                remaining.append((copy, done))
        self.retired = remaining

    def run(self, index, *args, **kwargs):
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
        if (args[0].device != spec.device or not native_stage_safe(block, spec) or not copy.valid(block)):
            del copy  # Do not retain a stale GPU allocation during fallback.
            self.drain(spec.device)
            return block(*args, **kwargs)
        # Current copy is still charged while trying the next one. Consecutive
        # large blocks on the same GPU therefore never overcommit staging.
        self.stage(index + 1)
        current = torch.cuda.current_stream(spec.device)
        current.wait_event(copy.ready)
        for part in copy.raw:
            part.record_stream(current)
        del self.pending[index]
        try:
            return invoke_temporary(block, copy.values, args, kwargs)
        finally:
            done = torch.cuda.Event()
            done.record(current)
            self.retired.append((copy, done))

    def close(self):
        # Copies may read pageable or pinned CPU storage. Keep all sources
        # alive until the copy streams finish. record_stream protects GPU
        # allocations used by in-flight native compute after this scope exits.
        error = None
        for stream in self.streams.values():
            try:
                stream.synchronize()
            except BaseException as failure:
                if error is None:
                    error = failure
        self.pending.clear()
        self.retired.clear()
        self.streams.clear()
        if error is not None:
            raise error


@contextmanager
def krea_stage_scope(model, options, enabled):
    from backend.args import args
    specs = getattr(model, "_forge_krea_stage_specs", None)
    state = None
    if (enabled and specs and getattr(args, "experimental_performance", False)
            and not getattr(args, "disable_auto_performance", False) and not getattr(args, "deterministic", False)
            and not model.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and type(options) is dict and options.keys() <= _SAFE_OPTIONS
            and model_hooks_safe(model, specs)):
        state = StagePipeline(model.blocks, specs)
    try:
        yield state
    finally:
        if state is not None:
            state.close()
