"""Native execution boundaries for the component-local performance policy."""
from contextlib import contextmanager, nullcontext
from functools import wraps

from backend.performance.performance_profile import (
    component_scope, current_component, execution_component_scope,
    feature_value, patcher_execution_mode,
)


@contextmanager
def sampling_request_scope(patcher):
    """Own model-revision-dependent caches for one processing sample pass."""
    from backend.args import args
    from backend.sampling.krea_cache import sampling_krea_cache_scope
    from backend.sampling.invariant_cache import sampling_invariant_scope

    model = getattr(patcher, "model", None)
    namespace = (id(model), id(patcher), getattr(patcher, "patches_uuid", None))
    position_embedder = getattr(getattr(model, "diffusion_model", None), "pe_embedder", None)
    mode = patcher_execution_mode(patcher, preparing=True)
    with component_scope(getattr(patcher, "load_device", None), "denoiser", mode):
        invariant_bytes = feature_value(args, "invariant_cache_mib", 0) * 1024 * 1024
        adaptive_adapters = bool(invariant_bytes and feature_value(args, "activation_space_lora")
                                 and (getattr(patcher, "patches", None) or getattr(patcher, "weight_wrapper_patches", None)))
        adapter_reserve = invariant_bytes // 2 if adaptive_adapters else 0
        with sampling_krea_cache_scope(namespace, position_embedder=position_embedder), sampling_invariant_scope(
                invariant_bytes, adapter_reserve=adapter_reserve, adaptive_adapters=adaptive_adapters):
            yield


@contextmanager
def sampling_execution_scope(patcher):
    """Own graph, transfer and residency scopes for one sampler invocation."""
    from backend.memory.residency.resident_denoiser_graph import sampling_graph_scope
    from backend.memory.residency.runtime_residency import sampling_residency_scope
    from backend.memory.transfer.prefetch_runtime import sampling_prefetch_scope

    scope = (execution_component_scope(patcher.load_device, "denoiser", patcher_execution_mode(patcher))
             if patcher is not None else nullcontext())
    with scope, sampling_graph_scope(), sampling_prefetch_scope(), sampling_residency_scope():
        yield


def denoiser_forward_scope(function):
    @wraps(function)
    def run(self, x, *args, **kwargs):
        outer = current_component()
        mode = ("sharded" if getattr(self.diffusion_model, "_multi_gpu_shard_devices", None) else
                "replica" if outer is not None and outer[2] == "replica" else "single")
        with execution_component_scope(x.device, "denoiser", mode):
            from backend.execution.workspace.batch_admission import native_forward_batch_guard
            with native_forward_batch_guard(self, x, mode=mode):
                return function(self, x, *args, **kwargs)
    return run


def sampling_prepare_scope(function):
    @wraps(function)
    def run(unet, x, *args, **kwargs):
        with execution_component_scope(unet.load_device, "denoiser", patcher_execution_mode(unet, preparing=True)):
            return function(unet, x, *args, **kwargs)
    return run


def sampling_step_scope(function):
    @wraps(function)
    def run(self, denoiser_params, *args, **kwargs):
        patcher = self.inner_model.inner_model.forge_objects.unet
        with execution_component_scope(denoiser_params.x.device, "denoiser", patcher_execution_mode(patcher)):
            return function(self, denoiser_params, *args, **kwargs)
    return run


def placement_component_scope(function):
    @wraps(function)
    def run(loaded, *args, **kwargs):
        from backend.vae.vae_phase_policy import phase_kind
        patcher = loaded.model
        root = patcher.model
        kind = phase_kind(root)
        if kind == "denoiser":
            component = "denoiser"
            outer = current_component()
            mode = ("replica" if outer is not None and outer[2] == "replica"
                    else patcher_execution_mode(patcher, preparing=True))
        elif kind == "auxiliary":
            component = "text" if type(root).__name__ == "JointTextEncoder" else "vae"
            mode = "single"
        else:
            from backend.args import args as forge_args
            from backend.performance.performance_profile import distributed_execution
            if not distributed_execution(forge_args):
                return function(loaded, *args, **kwargs)
            component, mode = "unknown", "unknown"
        with execution_component_scope(loaded.device, component, mode):
            return function(loaded, *args, **kwargs)
    return run
