"""Keep committed CPU image chunks after a later native VAE allocation OOM."""
import torch


def eligible(vae, samples, output_device, *, encode=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("experimental_memory_optimizations") or type(samples) is not torch.Tensor
            or samples.ndim != vae.latent_dim + 2 or samples.shape[0] < 2
            or torch.device(output_device).type != "cpu"):
        return False
    from backend.vae.placement.vae_phase_placement import native_vae_kind
    kind = native_vae_kind(vae, samples, "experimental_memory_optimizations")
    # The Integrated/Flux2 posterior draws random noise. Replaying just a
    # suffix with smaller batches/tiles does not preserve its RNG contract.
    # Deterministic causal and Qwen2D encoders can resume whole batch rows.
    from backend.vae.vae_phase_policy import native_vae_phase_layout
    layout = native_vae_phase_layout(vae.first_stage_model)
    return kind is not None and layout is not None and (not encode or layout[2])


def can_resume(output, completed, total):
    return (type(output) is torch.Tensor and output.device.type == "cpu"
            and output.ndim > 0 and 0 < completed < total and output.shape[0] == total)


def finish_remaining(output, completed, source, run, batch):
    """Only publish complete native/tiled chunks; never redo committed rows."""
    if not can_resume(output, completed, source.shape[0]) or batch < 1:
        raise ValueError("Invalid VAE recovery boundary")
    for start in range(completed, source.shape[0], batch):
        stop = min(start + batch, source.shape[0])
        part = run(source[start:stop])
        if (type(part) is not torch.Tensor or part.shape != output[start:stop].shape
                or part.dtype != output.dtype or part.device != output.device):
            return None  # the caller can still take the ordinary full tiled fallback
        output[start:stop].copy_(part)
        del part
    return output
