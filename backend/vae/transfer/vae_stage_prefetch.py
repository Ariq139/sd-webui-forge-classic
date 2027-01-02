"""One-stage lookahead for exact native VAE execution boundaries.

Reuse the ordinary weight-prefetch owner and its budget. No forward hooks,
weight mirrors, graph captures, temporal-state rewriting, or cross-job pool.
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
        # The striped head remains ordinary. Recurrent Wan passes can
        # revisit this stage order or skip its tail after causal deferral.
        return ((owner.conv1, *owner.downsamples, *owner.middle) if encode
                else (owner.conv1, *owner.middle, *owner.upsamples))
    return ()


class VAEStageDispatch:
    def __init__(self, stages, prefetch, dtype, *, recurrent=False):
        self.stages = stages
        self.prefetch = prefetch
        self.dtype = dtype
        self.index = 0
        self.disabled = False
        self.positions = {block: i for i, block in enumerate(stages)} if recurrent else None
        self.speculative = None

    def close(self):
        if not self.disabled:
            self.prefetch.close()
            self.disabled = True

    def run(self, block, x, args, kwargs):
        if self.disabled:
            return block(x, *args, **kwargs)
        if x.device != self.prefetch.device or x.dtype != self.dtype:
            self.close()
            return block(x, *args, **kwargs)
        if self.index >= len(self.stages) or block is not self.stages[self.index]:
            position = self.positions.get(block) if self.positions is not None else None
            if position is None:
                self.close()
                return block(x, *args, **kwargs)
            # A new causal window or recursive upsample branch may start
            # before the predicted next stage. Retire the unused lookahead.
            if self.speculative is not None and self.speculative is not block:
                self.prefetch.discard(self.speculative)
            self.index = position
        self.index += 1
        self.speculative = self.stages[self.index] if self.index < len(self.stages) else None
        if self.speculative is not None:
            self.prefetch.stage(self.speculative, self.dtype)
        result = block(x, *args, **kwargs)
        self.prefetch.discard(block)
        return result


def run_vae_stage(block, x, *args, **kwargs):
    dispatch = _ACTIVE.get()
    if dispatch is None:
        return block(x, *args, **kwargs)
    return dispatch.run(block, x, args, kwargs)


@contextmanager
def vae_prefetch_scope(vae, samples, owner, kind, encode, *, streaming=False):
    from backend import memory_management as mm
    from backend.args import args
    from backend.performance_profile import feature_value
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.weight_prefetch import WeightPrefetch, _ACTIVE as _WEIGHTS, prefetch_active
    from backend.transfer_ownership import transfer_scope, active_transfer_owners
    from backend.operations import ForgeOperations, native_aimdo_consumer
    from backend.sampling.invariant_cache import cache_dependencies_safe
    configured_mib = feature_value(args, "weight_prefetch_mib", 0)
    recurrent = kind == "wan" and samples.ndim == 5 and samples.shape[2] > 1
    if (not single_gpu_flag("experimental_memory_optimizations") or not configured_mib
            or _ACTIVE.get() is not None or prefetch_active() or active_transfer_owners()
            or samples.ndim not in (4, 5)
            or samples.ndim == 5 and samples.shape[2] != 1 and not recurrent
            or vae.vae_dtype != vae.vae_storage_dtype or mm.host_pressure_level()
            or not cache_dependencies_safe(owner)
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   for m in owner.modules())):
        yield
        return
    if recurrent:
        from backend.nn.wan_vae import native_history_owner
        if not native_history_owner(owner):
            yield
            return
    stages = native_stages(owner, kind, encode)
    if len(stages) < 2 or len({id(b) for b in stages}) != len(stages):
        yield
        return
    # The existing VAE estimate is the full-image/frame workspace floor,
    # not a token-width estimate. Decline when the spare capacity is small.
    estimate = vae.memory_used_encode if encode else vae.memory_used_decode
    shape = tuple(samples.shape)
    if recurrent and streaming:
        if encode:
            shape = (*shape[:2], min(shape[2], 4), *shape[3:])
            workspace = int(estimate(shape, vae.vae_dtype) * shape[0])
        else:
            from backend.video_budget import vae_stream_workspace
            workspace = vae_stream_workspace(shape, estimate, vae.vae_dtype, channels=vae.output_channels)
    else:
        workspace = int(estimate(shape, vae.vae_dtype) * shape[0])
    if recurrent:
        # FeatureHistory's optional spares share the available activation
        # margin, never the asynchronous weight pool's budget.
        workspace += 32 * 1024**2
    from backend.physical_vram import cuda_free_bytes
    budget = min(mm.runtime_prefetch_budget(configured_mib * 1024**2),
                 max(0, cuda_free_bytes(vae.device) - workspace))
    if budget < 8 * 1024**2:
        yield
        return
    types = (ForgeOperations.Conv2d, ForgeOperations.Conv3d)
    if recurrent:
        from backend.nn._wan_cache import CausalConv3d
        types = (*types, CausalConv3d)
    eligible = {m for m in owner.modules()
                if type(m) in types
                and (native_aimdo_consumer(m, allow_wan_causal=True)
                     if recurrent and type(m) is CausalConv3d else native_aimdo_consumer(m))
                and m.parameters_manual_cast
                and type(getattr(m, "weight", None)) is torch.nn.Parameter
                and m.weight.device.type == "cpu" and m.weight.dtype == vae.vae_dtype
                and not m.weight.is_inference()}
    if not eligible:
        yield
        return
    state = WeightPrefetch(vae.device, budget, reuse_buffers=recurrent)
    state.activation_memory_margin = workspace
    state.reuse_consumed_dense = recurrent
    state.keep_native_contents = recurrent
    state.cached_module_filter = lambda block: tuple(m for m in block.modules() if m not in eligible)
    dispatch = VAEStageDispatch(stages, state, vae.vae_dtype, recurrent=recurrent)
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
