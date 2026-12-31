"""Shared CUDA OOM recovery for native single-device Forge execution.

Only typed CUDA allocation failures may trigger a retry. A failed generation
is never replayed. Native loader and text-only retry ownership are separate.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from traceback import clear_frames
import gc

from backend.memory.recovery.adaptive_oom_budget import RetryBudget, failure_memory, observe_text, output_count
from backend.memory.recovery.memory_errors import is_cuda_allocation_oom

_CONSERVATIVE = ContextVar("forge_conservative_cuda_placement", default=(None, None))
_CONDITIONING = ContextVar("forge_conditioning_owns_retry", default=False)
_JOB = ContextVar("forge_cuda_recovery_job", default=False)


@contextmanager
def conservative_placement(kind, *, failure=None):
    token = _CONSERVATIVE.set((kind, RetryBudget(failure)))
    try:
        yield
    finally:
        _CONSERVATIVE.reset(token)


def conservative_kind():
    return _CONSERVATIVE.get()[0]


def conservative_text_reserve(patcher, memory, minimum):
    return _CONSERVATIVE.get()[1].text_reserve(patcher, memory, minimum)


def conditioning_owns_retry():
    return _CONDITIONING.get()


def managed_conditioning(function):
    """Compatibility wrapper for callers managing a native conditioning attempt."""
    @wraps(function)
    def run(*args, **kwargs):
        token = _CONDITIONING.set(True)
        try:
            observation = nullcontext()
            if args and hasattr(args[0], "forge_objects"):
                from backend.args import dynamic_args
                if _reference_free(args[0], dynamic_args):
                    patcher = args[0].forge_objects.clip.patcher
                    observation = observe_text(patcher, args[1] if len(args) > 1 else kwargs.get("prompt"),
                                               output_count(args[0]))
            with observation:
                return function(*args, **kwargs)
        finally:
            _CONDITIONING.reset(token)
    return run


def retry_once(run, eligible, cleanup, retry):
    """Leave the first failed allocation frame before reclaiming storage."""
    try:
        return run()
    except Exception as error:
        if not is_cuda_allocation_oom(error) or not eligible(error):
            raise
    cleanup()
    return retry()


def native_placement_owner(patcher):
    from backend.patcher.base import ModelPatcher
    from backend.patcher.unet import UnetPatcher
    from backend.vae.vae_phase_policy import phase_kind
    kind = phase_kind(patcher.model)
    return ((type(patcher) is ModelPatcher and kind == "auxiliary")
            or (type(patcher) is UnetPatcher and kind == "denoiser"))


def plain_placement(patcher):
    # Do not replay callbacks or mutable LoRA/extension patch application.
    return (native_placement_owner(patcher) and not patcher.patches
            and not patcher.weight_wrapper_patches and not patcher.backup
            and not patcher.object_patches and not patcher.object_patches_backup
            and not patcher.force_cast_weights and not patcher.weight_inplace_update
            and patcher.model_options == {"transformer_options": {}}
            and not getattr(patcher, "extra_model_patchers_during_sampling", None)
            and getattr(patcher, "controlnet_linked_list", None) is None
            and not any(name in vars(patcher) for name in (
                "load", "partially_load", "unpatch_model", "detach", "model_patches_to")))


def cleanup_environment(device):
    """Failed-job cleanup is independent of the optional retry profile."""
    import torch
    from backend import memory_management as mm
    from backend.args import args, dynamic_args
    from backend.performance.performance_profile import denoiser_distribution_requested
    from backend.memory.transfer.weight_prefetch import prefetch_active
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from modules.generation.conditioning.lora_schedule import blocks_parallel

    from backend.memory.transfer.transfer_ownership import ensure_transfer_healthy
    ensure_transfer_healthy()
    # Separately placed native text/VAE components still have independent,
    # device-local ownership. Actual denoiser distribution retains its guard.
    if (device.type != "cuda" or denoiser_distribution_requested(args)
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM, mm.VRAMState.NO_VRAM)
            or getattr(args, "gpu_only", False) or dynamic_args.loading_refiner
            or blocks_parallel() or prefetch_active() or torch.compiler.is_compiling()):
        return False
    session = current_prefetch_session()
    if session is not None and session.ordinary is not None and session.ordinary.borrowed_bytes:
        return False
    try:
        with torch.cuda.device(device):
            return not torch.cuda.is_current_stream_capturing()
    except RuntimeError as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        return False


def retry_environment(device):
    from backend import memory_management as mm
    from backend.args import args, dynamic_args
    # Recovery is a safety policy, not a speculative performance option.
    # Keep the runtime, offload, deterministic and mutable-owner guards.
    return (mm.vram_state in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            and not getattr(args, "highvram", False)
            and not getattr(args, "deterministic", False)
            and not dynamic_args.nunchaku and cleanup_environment(device))

def text_encoder_owner(patcher):
    from backend.patcher.clip import JointTextEncoder
    return type(patcher.model) is JointTextEncoder


def placement_retry_eligible(models, error, *, strict, forced):
    if (strict or forced or conservative_kind() is not None or conditioning_owns_retry()
            or not getattr(error, "_forge_placement_rolled_back", False)
            or not models or len({id(p) for p in models}) != len(models)):
        return False
    # Replay placement (never forward/sampling) for a group of independent
    # plain native components on one device. Expansion through additional
    # patcher owners remains an extension contract and is not replayed.
    device = models[0].load_device
    return (retry_environment(device)
            and len({id(p.model) for p in models}) == len(models)
            and all(p.load_device == device and p.offload_device.type == "cpu"
                    and plain_placement(p) and not p.model_patches_models()
                    for p in models))


def release_retry_memory(device):
    """Release idle allocations without unpatching the model being retried.

    Used by bounded device-local recovery (e.g. VAE chunks/tiles). Never
    reset the live request's adapter, reference or conditioning state here.
    """
    import torch
    from backend import memory_management as mm
    device = torch.device(device)
    mm.soft_empty_cache(force=True)
    if device.type == "cuda":
        from backend import aimdo_runtime
        if aimdo_runtime.enabled(device):
            aimdo_runtime.reclaim(device, 1 << 62)


def reclaim_cuda(device, *, engine=None):
    """At a quiescent boundary, use ordinary unload and owned-cache drains."""
    from backend import memory_management as mm
    from backend.memory.placement.pipeline_transition import clear_model_transition
    from modules.model_management.switching.model_reload_lifecycle import clear_conditioning_lists
    import sys
    # Cache eviction may release the last strong reference to a patcher.
    owners = [p for p in (record.model for record in mm.current_loaded_models) if p is not None]
    processing = sys.modules.get("modules.processing")
    clear_conditioning_lists(getattr(processing, "StableDiffusionProcessing", None),
                             getattr(processing, "StableDiffusionProcessingTxt2Img", None))
    clear_model_transition(engine)
    mm.unload_models_except([], device=device)
    owners.clear()
    gc.collect()
    release_retry_memory(device)


def cleanup_terminal_oom(device, error, *, engine=None):
    """Preserve the original failure even when cleanup itself cannot finish."""
    from backend import memory_management as mm
    if getattr(error, "_forge_oom_cleanup_attempted", False):
        return
    try:
        if not cleanup_environment(device):
            return
        error._forge_oom_cleanup_attempted = True
        clear_frames(error.__traceback__)
        reclaim_cuda(device, engine=engine)
    except Exception as cleanup_error:
        mm.logger.exception("CUDA OOM cleanup failed")
        if hasattr(error, "add_note"):
            error.add_note("Forge CUDA OOM cleanup failed: " + str(cleanup_error))


def _reference_free(engine, dynamic):
    return (getattr(engine, "ini_latent", None) is None
            and not getattr(engine, "ref_latents", None)
            and not dynamic.ref_latents and dynamic.image_slots is None
            and dynamic.moss_ref_kv is None and dynamic.context_handler is None
            and dynamic.concat_latent is None
            and (not dynamic.lq_latent or all(value is None for value in dynamic.lq_latent))
            and not dynamic.is_referencing)


def _native_text_safe(engine, patcher):
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.text_processing._comfy import SDClipModel
    from backend.text_processing.prefix_reuse import clip_wrapper_safe
    root = patcher.model
    # An engine may declare delegated native execution methods. This is an
    # execution contract only; retry admission and budgeting stay shared.
    if any(getattr(getattr(engine, name, None), "__func__", None) is not original
           for name, original in getattr(type(engine), "_forge_conditioning_replay_methods", ())):
        return False
    if (not text_encoder_owner(patcher) or not plain_placement(patcher)
            or root._forward_hooks or root._forward_pre_hooks
            or any(name in vars(root) for name in ("forward", "_forward", "_call_impl"))
            or not cache_dependencies_safe(*root.children())
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   or getattr(m, "forge_force_cast_weights", False) for m in root.modules())):
        return False
    processors = [value for name, value in vars(engine).items()
                  if name.startswith("text_processing_engine")]
    if not processors:
        return False
    members = {id(m) for m in root.modules()}
    for processor in processors:
        if (not type(processor).__module__.startswith("backend.text_processing.")
                or any(name in vars(processor) for name in ("__call__", "tokenize", "process_texts"))):
            return False
        encoder = getattr(processor, "text_encoder", None)
        if type(encoder) is SDClipModel:
            if not clip_wrapper_safe(encoder) or id(encoder.transformer) not in members:
                return False
        elif id(encoder) not in members:
            return False
    return True


def native_text_oom_retry(function):
    """One strict-placement retry for explicitly decorated native text calls.

    Reference/extension paths and mutable adapters are not replayed.
    The ordinary method remains responsible for its normal conditioning state.
    """
    @wraps(function)
    def run(engine, prompt, *args, **kwargs):
        from backend.performance.performance_profile import execution_component_scope
        patcher = getattr(getattr(getattr(engine, "forge_objects", None), "clip", None), "patcher", None)
        exact = (type(engine).__module__ == function.__module__
                 and type(engine).__qualname__ == function.__qualname__.rsplit(".", 1)[0]
                 and getattr(engine.get_learned_conditioning, "__func__", None) is run)
        if patcher is None or not exact:
            return invoke(engine, prompt, *args, **kwargs)
        with execution_component_scope(patcher.load_device, "text"):
            return invoke(engine, prompt, *args, **kwargs)

    def invoke(engine, prompt, *args, **kwargs):
        from backend.args import dynamic_args
        from backend import memory_management as mm

        exact = (type(engine).__module__ == function.__module__
                 and type(engine).__qualname__ == function.__qualname__.rsplit(".", 1)[0]
                 and getattr(engine.get_learned_conditioning, "__func__", None) is run)
        if (not exact or conditioning_owns_retry() or conservative_kind() is not None
                or not _reference_free(engine, dynamic_args)):
            return function(engine, prompt, *args, **kwargs)
        patcher = engine.forge_objects.clip.patcher
        if patcher.load_device.type != "cuda" or patcher.offload_device.type != "cpu":
            return function(engine, prompt, *args, **kwargs)
        metadata = dict(dynamic_args.last_extra_generation_params)
        with observe_text(patcher, prompt, output_count(engine)):
            token = _CONDITIONING.set(True)
            try:
                try:
                    return function(engine, prompt, *args, **kwargs)
                except Exception as error:
                    if (not is_cuda_allocation_oom(error) or patcher.offload_device.type != "cpu"
                            or not retry_environment(patcher.load_device)
                            or not _reference_free(engine, dynamic_args)
                            or not _native_text_safe(engine, patcher)):
                        raise
                    failure = failure_memory(error)
                # No reference inputs or mutable patches were consumed. Restore
                # metadata before replaying only this native conditioning call.
                dynamic_args.last_extra_generation_params.clear()
                dynamic_args.last_extra_generation_params.update(metadata)
                mm.logger.warning("CUDA OOM in %s conditioning; retrying once with an adaptive text workspace reserve",
                                  type(engine).__name__)
                reclaim_cuda(patcher.load_device, engine=engine)
                with conservative_placement("text", failure=failure):
                    try:
                        return function(engine, prompt, *args, **kwargs)
                    except Exception as error:
                        dynamic_args.last_extra_generation_params.clear()
                        dynamic_args.last_extra_generation_params.update(metadata)
                        if is_cuda_allocation_oom(error):
                            cleanup_terminal_oom(patcher.load_device, error, engine=engine)
                        raise
            finally:
                _CONDITIONING.reset(token)
    return run


def recover_failed_generation(function):
    """Outermost job boundary: release failed-job owners, never replay a job."""
    @wraps(function)
    def run(*args, **kwargs):
        if _JOB.get():
            return function(*args, **kwargs)
        token = _JOB.set(True)
        try:
            try:
                return function(*args, **kwargs)
            except Exception as error:
                if is_cuda_allocation_oom(error):
                    from backend import memory_management as mm
                    try:
                        device = mm.get_torch_device()
                        if cleanup_environment(device):
                            from modules import sd_models
                            cleanup_terminal_oom(device, error, engine=sd_models.model_data.sd_model)
                    except Exception as cleanup_error:
                        mm.logger.exception("Failed-job CUDA OOM cleanup could not start")
                        if hasattr(error, "add_note"):
                            error.add_note("Forge CUDA OOM cleanup failed: " + str(cleanup_error))
                raise
        finally:
            _JOB.reset(token)
    return run
