"""Pressure-based native batch admission without changing requested geometry."""
from contextlib import contextmanager
from backend.batch_runtime import batch_guard
from backend.memory.pressure.adaptive_policy import batch_pressure

_BATCH_FEATURES = (
    "remaining_experiments", "shared_activation_quantization", "native_int8_mlp_activation",
    "pack_int8_gate_up", "pack_int8_qkv", "weight_prefetch_mib", "adaptive_prefetch",
    "reuse_prefetch_buffers", "resident_denoiser_graph_mib", "adaptive_weight_residency",
    "cuda_stream", "shared_qkv_output", "experimental_memory_optimizations",
    "resident_weight_transfers", "stage_fit_packing", "flux_reference_cache",
    "assembled_condition_cache", "conditioning_reconstruction_cache", "invariant_cache_mib",
    "flux_fused_qk_rope", "fused_flux_attention_assembly", "fused_flux_rms_rope_assembly",
)


def uses_specialized_batch_policy(model):
    from backend.stage_architectures import execution_capability
    return execution_capability(model, "specialized_batch_workspace")


def is_krea(model):
    """Legacy identity helper; internal admission uses the audited policy."""
    cls = type(model)
    return (cls.__module__, cls.__name__) == ("backend.nn.krea", "SingleStreamDiT")


def native_batch_guarded(model, shape, device, workspace, *, missing_weights=0):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.stages.stage_architectures import stage_roots
    if (device.type != "cuda" or not shape or shape[0] <= 1 or not stage_roots(model)
            or not single_gpu_flag("memory_safeguards")
            or any(getattr(args, k, False) for k in ("gpu_only", "highvram", "novram"))):
        return False
    from backend import memory_management as mm
    return batch_pressure(shape[0], mm.get_free_memory(device), workspace + mm.extra_reserved_memory(),
                          missing_weights=max(0, missing_weights), reserve=mm.minimum_inference_memory(device))


@contextmanager
def request_batch_guard(model, enabled, *, placement=False):
    if uses_specialized_batch_policy(model):
        from backend.model_specific.krea.krea_batch_policy import batch_guard as architecture_guard
        with architecture_guard(enabled, mode="placement" if placement else "strict"):
            yield
    else:
        with batch_guard(enabled, features=_BATCH_FEATURES, mode="strict"):
            yield


@contextmanager
def native_forward_batch_guard(model, x, *, mode):
    import torch
    if mode != "single" or not x.is_cuda or x.shape[0] <= 1 or uses_specialized_batch_policy(model.diffusion_model):
        yield
        return
    from backend.modules.k_model import KModel
    from backend.execution.stages.stage_architectures import stage_roots
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (type(model) is not KModel or not single_gpu_flag("memory_safeguards")
            or not stage_roots(model.diffusion_model) or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or torch.is_autocast_enabled(x.device.type)):
        yield
        return
    guarded = native_batch_guarded(model.diffusion_model, x.shape, x.device,
                                    model.memory_required(list(x.shape)))
    with request_batch_guard(model.diffusion_model, guarded):
        yield
