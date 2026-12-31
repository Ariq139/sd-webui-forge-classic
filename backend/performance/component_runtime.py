"""Native execution boundaries for the component-local performance policy."""
from functools import wraps

from backend.performance.performance_profile import execution_component_scope, current_component, patcher_execution_mode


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
