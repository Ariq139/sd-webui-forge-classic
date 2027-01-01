"""One native-stage dispatcher; model adapters retain activation/device routing."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch

from backend.stage_architectures import has_legacy_prefetch, ordered_stages, STAGE_SAFE_OPTIONS as _SAFE_OPTIONS
from backend.transfer_ownership import active_transfer_owners, transfer_scope

_ACTIVE = ContextVar("forge_native_stages", default=None)
_TRANSFER_ACTIVE = ContextVar("forge_native_stage_transfer_active", default=False)


def native_stage_transfer_active():
    """Keep transition guards active even when nested dispatch is suppressed."""
    return _TRANSFER_ACTIVE.get()


class StageDispatch:
    def __init__(self, stages, *, prefetch=None, pipeline=None):
        self.blocks = tuple(block for _, block in stages)
        self.indices = {id(block): i for i, block in enumerate(self.blocks)}
        self.prefetch, self.pipeline = prefetch, pipeline
        self.next_index = 0
        self.disabled = False

    def disable(self):
        self.disabled = True
        if self.pipeline is not None:
            for device in {spec.device for spec in self.pipeline.specs.values()}:
                self.pipeline.drain(device)
        if self.prefetch is not None:
            self.prefetch.close()

    def try_graph(self, block, activation, attempt, *, count=1):
        """A successful graph consumes exactly its contiguous ordinary stages.

        Declining leaves the stage index and fallback ownership untouched.
        Preserve prefetch for every other block, including overlap on replay.
        """
        index = self.indices.get(id(block))
        if (self.disabled or self.pipeline is not None or index != self.next_index
                or count < 1 or index + count > len(self.blocks)
                or self.prefetch is not None and activation.device != self.prefetch.device):
            return None
        ready = False
        if self.prefetch is not None:
            self.prefetch.reserve_stage_activations(block, activation)
            from backend.memory.residency.resident_denoiser_graph import native_graph_block_ready
            ready = native_graph_block_ready(block)
            if ready:
                self.prefetch.stage_ahead(self.blocks, index + count - 1, activation.dtype)
        if ready:
            with self.prefetch.compute_scope():
                result = attempt(self.prefetch)
        else:
            result = attempt(self.prefetch)
        if result is None:
            return None
        self.next_index += count
        if self.prefetch is not None:
            for consumed in self.blocks[index:index + count]:
                self.prefetch.discard(consumed)
            if not ready:
                self.prefetch.stage_ahead(self.blocks, index + count - 1, activation.dtype)
        return result

    def run(self, block, activation, *args, **kwargs):
        index = self.indices.get(id(block))
        if self.disabled or index is None:
            return block(*args, **kwargs)
        if (index != self.next_index or (self.prefetch is not None and activation.device != self.prefetch.device)):
            self.disable()
            return block(*args, **kwargs)
        self.next_index += 1
        if self.pipeline is not None:
            return self.pipeline.run_on(index, activation.device, *args, **kwargs)
        if self.prefetch is None:
            return block(*args, **kwargs)
        self.prefetch.reserve_stage_activations(block, activation)
        self.prefetch.stage_ahead(self.blocks, index, activation.dtype)
        with self.prefetch.compute_scope():
            result = block(*args, **kwargs)
        self.prefetch.discard(block)
        return result


def run_stage(block, activation, *args, **kwargs):
    if torch.compiler.is_compiling():
        return block(*args, **kwargs)
    runtime = _ACTIVE.get()
    if runtime is None:
        return block(*args, **kwargs)
    return runtime.run(block, activation, *args, **kwargs)


def try_stage_graph(block, activation, attempt, *, count=1):
    runtime = _ACTIVE.get()
    if runtime is None:
        return attempt(None)
    return runtime.try_graph(block, activation, attempt, count=count)


@contextmanager
def native_stage_scope(model, x, options, *, enabled):
    from backend.args import args, dynamic_args
    from backend.execution.stages.cross_model_invariants import inactive_native_context
    from backend.single_gpu_fastpaths import single_gpu_flag
    runtime = None
    stage_session = None
    scope = nullcontext(None)
    if (enabled and (getattr(args, "experimental_performance", False)
                     or single_gpu_flag("memory_safeguards"))
            and not getattr(args, "disable_auto_performance", False) and not getattr(args, "deterministic", False)
            and x.device.type == "cuda" and not model.training and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled(x.device.type) and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing() and _ACTIVE.get() is None
            and not active_transfer_owners()
            and not dynamic_args.ref_latents and inactive_native_context(model, x)
            and type(options) is dict and options.keys() <= _SAFE_OPTIONS):
        from backend.multi_gpu.stage_pipeline import StagePipeline, model_hooks_safe
        shard = getattr(model, "_multi_gpu_shard_devices", None)
        stages = ordered_stages(model, include_fixed=not shard)
        blocks = tuple(block for _, block in stages)
        if stages:
            if shard and getattr(args, "experimental_performance", False):
                specs = getattr(model, "_forge_stage_specs", None)
                if specs and all(0 <= index < len(blocks) for index in specs) and model_hooks_safe(model, specs, blocks):
                    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
                    stage_session = current_prefetch_session()
                    pools = headrooms = None
                    if stage_session is not None:
                        budgets = {spec.device: spec.budget for spec in specs.values()}
                        pools, headrooms = stage_session.acquire_stage_pools(model, (tuple(x.shape), x.dtype), budgets)
                    runtime = StageDispatch(stages, pipeline=StagePipeline(blocks, specs, pools=pools, headrooms=headrooms))
            elif not shard and not has_legacy_prefetch(model) and model_hooks_safe(model, {}, blocks):
                from backend.memory.transfer.weight_prefetch import weight_prefetch_scope
                # Graph selection happens with the actual block activation,
                # not the pre-patch latent. Never disable whole-model look-ahead.
                scope = weight_prefetch_scope(x.device, options, owner=model, signature=(tuple(x.shape), x.dtype))
    with scope as prefetch:
        if prefetch is not None:
            runtime = StageDispatch(stages, prefetch=prefetch)
        def cleanup(completed):
            preserve = completed and not runtime.disabled and stage_session is not None
            runtime.pipeline.close(preserve_pool=preserve)
            if stage_session is not None:
                if preserve:
                    stage_session.trim_stage_idle()
                else:
                    stage_session.reset_stages()

        owner_scope = (transfer_scope((runtime.pipeline, stage_session), cleanup)
                       if runtime is not None and runtime.pipeline is not None else nullcontext(True))
        with owner_scope as admitted:
            active = runtime if admitted else None
            token = _ACTIVE.set(active)
            transfer_token = _TRANSFER_ACTIVE.set(True) if active is not None else None
            try:
                yield
            finally:
                if transfer_token is not None:
                    _TRANSFER_ACTIVE.reset(transfer_token)
                _ACTIVE.reset(token)
