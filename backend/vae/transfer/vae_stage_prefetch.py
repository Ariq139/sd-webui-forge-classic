"""One-stage lookahead for exact native VAE execution boundaries.

Reuse the ordinary weight-prefetch owner and its budget. No forward hooks,
weight mirrors, graph captures, temporal-state rewriting, or persistent pool.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_ACTIVE = ContextVar("forge_vae_prefetch_stage", default=None)


def native_stages(owner, kind, encode):
    if kind == "image":
        stages = [owner.conv_in]
        if encode:
            for index, level in enumerate(owner.down):
                for i, block in enumerate(level.block):
                    stages.append(block)
                    if len(level.attn):
                        stages.append(level.attn[i])
                if index != owner.num_resolutions - 1:
                    stages.append(level.downsample)
        stages.extend((owner.mid.block_1, owner.mid.attn_1, owner.mid.block_2))
        if not encode:
            for index in reversed(range(owner.num_resolutions)):
                level = owner.up[index]
                for i, block in enumerate(level.block):
                    stages.append(block)
                    if len(level.attn):
                        stages.append(level.attn[i])
                if index:
                    stages.append(level.upsample)
            if owner.give_pre_end:
                return tuple(stages)
        return (*stages, owner.norm_out, owner.conv_out)
    if kind == "qwen2d":
        stages = ((owner.conv_in, *owner.down_blocks, owner.mid_block) if encode
                  else (owner.conv_in, owner.mid_block, *owner.up_blocks))
        return (*stages, owner.norm_out, owner.conv_out)
    if kind in ("wan", "wan22"):
        # Single-frame only. The recurrent video path and striped head
        # remain ordinary; their execution counts can depend on feature state.
        return ((owner.conv1, *owner.downsamples, *owner.middle) if encode
                else (owner.conv1, *owner.middle, *owner.upsamples))
    return ()


class VAEStageDispatch:
    def __init__(self, stages, prefetch, dtype):
        self.stages = stages
        self.prefetch = prefetch
        self.dtype = dtype
        self.index = 0
        self.disabled = False

    def close(self):
        if not self.disabled:
            self.prefetch.close()
            self.disabled = True

    def run(self, block, x, args, kwargs):
        if self.disabled:
            return block(x, *args, **kwargs)
        if (self.index >= len(self.stages) or block is not self.stages[self.index]
                or x.device != self.prefetch.device or x.dtype != self.dtype):
            self.close()
            return block(x, *args, **kwargs)
        self.index += 1
        if self.index < len(self.stages):
            self.prefetch.stage(self.stages[self.index], self.dtype)
        result = block(x, *args, **kwargs)
        self.prefetch.discard(block)
        return result


def run_vae_stage(block, x, *args, **kwargs):
    dispatch = _ACTIVE.get()
    if dispatch is None:
        return block(x, *args, **kwargs)
    return dispatch.run(block, x, args, kwargs)


@contextmanager
def vae_prefetch_scope(vae, samples, owner, kind, encode):
    from backend import memory_management as mm
    from backend.args import args
    from backend.performance.performance_profile import feature_value
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.weight_prefetch import WeightPrefetch, _ACTIVE as _WEIGHTS, prefetch_active
    from backend.transfer_ownership import transfer_scope, active_transfer_owners
    from backend.operations import ForgeOperations, native_aimdo_consumer
    from backend.sampling.invariant_cache import cache_dependencies_safe
    configured_mib = feature_value(args, "weight_prefetch_mib", 0)
    if (not single_gpu_flag("experimental_memory_optimizations") or not configured_mib
            or _ACTIVE.get() is not None or prefetch_active() or active_transfer_owners()
            or samples.ndim not in (4, 5) or samples.ndim == 5 and samples.shape[2] != 1
            or vae.vae_dtype != vae.vae_storage_dtype or mm.host_pressure_level()
            or not cache_dependencies_safe(owner)
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   for m in owner.modules())):
        yield
        return
    stages = native_stages(owner, kind, encode)
    if len(stages) < 2 or len({id(b) for b in stages}) != len(stages):
        yield
        return
    # The existing VAE estimate is the full-image/frame workspace floor,
    # not a token-width estimate. Decline when the spare capacity is small.
    estimate = vae.memory_used_encode if encode else vae.memory_used_decode
    workspace = int(estimate(samples.shape, vae.vae_dtype) * samples.shape[0])
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    budget = min(mm.runtime_prefetch_budget(configured_mib * 1024**2),
                 max(0, cuda_free_bytes(vae.device) - workspace))
    if budget < 8 * 1024**2:
        yield
        return
    eligible = {m for m in owner.modules()
                if type(m) in (ForgeOperations.Conv2d, ForgeOperations.Conv3d)
                and native_aimdo_consumer(m) and m.parameters_manual_cast
                and type(getattr(m, "weight", None)) is torch.nn.Parameter
                and m.weight.device.type == "cpu" and m.weight.dtype == vae.vae_dtype
                and not m.weight.is_inference()}
    if not eligible:
        yield
        return
    state = WeightPrefetch(vae.device, budget)
    state.activation_memory_margin = workspace
    state.cached_module_filter = lambda block: tuple(m for m in block.modules() if m not in eligible)
    dispatch = VAEStageDispatch(stages, state, vae.vae_dtype)
    with transfer_scope(state, lambda completed: dispatch.close()) as admitted:
        if not admitted:
            yield
            return
        token = _WEIGHTS.set(state)
        dispatch_token = _ACTIVE.set(dispatch)
        try:
            yield
        finally:
            _ACTIVE.reset(dispatch_token)
            _WEIGHTS.reset(token)
