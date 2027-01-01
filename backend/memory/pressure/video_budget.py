"""Video workspace estimates and admission; never reduce requested geometry."""
from math import prod
from contextvars import ContextVar

# The serialized worker owns replay; never persist a failed request's policy.
video_retry = ContextVar("video_memory_retry", default=False)

MIB = 1024**2
GIB = 1024**3


def latent_extent(frames, ratio):
    if type(frames) is not int or type(ratio) is not int or min(frames, ratio) <= 0:
        raise ValueError("Invalid temporal geometry")
    return (frames - 1) // ratio + 1


def pixel_bytes(width, height, frames, channels=3, element=4):
    if min(width, height, frames, channels, element) <= 0:
        raise ValueError("Invalid video geometry")
    return int(width) * int(height) * int(frames) * int(channels) * int(element)


def transformer_workspace(shape, patch, width, ffn, element, *, extra_channels=0):
    """Linear-sized live activations, not the whole sequence's weights.

    Full attention implementations retain their existing memory estimator;
    this floor covers tokens, Q/K/V, MLP and concatenated latent inputs.
    """
    if len(shape) != 5 or len(patch) != 3 or min(*shape, *patch, width, ffn, element) <= 0:
        return 0
    batch, channels, *extent = shape
    tokens = batch * prod((n + p - 1) // p for n, p in zip(extent, patch))
    latent = batch * prod(extent) * (channels + max(0, extra_channels)) * element
    return latent + tokens * (8 * width + 2 * ffn) * element


def available_host_bytes():
    """Live physical and Windows commit headroom; no optional cache is charged."""
    import psutil
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
    memory = psutil.virtual_memory()
    commit = windows_commit_headroom()
    return min(memory.available, commit) if commit is not None else memory.available, memory.total


def host_room(required, *, optional=False):
    free, total = available_host_bytes()
    # Do not turn the optional cache reserve into a hard requirement for
    # mandatory frame buffers. Preserve a small OS margin for those.
    margin = max(3*GIB, total // 5) if optional else min(GIB, max(64*MIB, total // 32))
    return required <= max(0, free - margin)


def require_host_room(required, label):
    if not host_room(required):
        raise MemoryError(f"Host memory exhausted: {label} needs approximately {required / MIB:.0f} MiB; reduce video geometry or release other host allocations.")


def vae_stream_workspace(shape, estimate, dtype, *, spatial_ratio=8, channels=3):
    """One causal slice + a bounded decoded chunk; full host output is separate."""
    b, c, t, h, w = shape
    window = min(t, 2)
    return estimate((b, c, window, h, w), dtype) + pixel_bytes(
        w*spatial_ratio, h*spatial_ratio, window*4, channels, 4) * b


def video_tiling_needed(width, height, frames, available, *, element=4):
    # Decode output plus transient float and conversion buffers. This is an
    # admission heuristic, not a guarantee of the model's internal peak.
    return pixel_bytes(width, height, frames, element=element) * 3 > max(0, available * 3 // 4)


def offload_plan(requested, *, available, total, largest_component, workspace,
                 host_pressure=0, retry=False, quantized=False, two_stage=False):
    """Resolve automatic LTX offload without changing model dtype or geometry.

    Explicit choices remain authoritative on the first attempt. A confirmed
    CUDA allocation failure may select a stricter existing hook policy.
    Two-stage and quantized contracts cannot be migrated to arbitrary hooks.
    """
    if requested not in ("automatic", "none", "model", "group", "sequential"):
        raise ValueError("Unknown offload policy")
    if two_stage:
        return "model" if requested == "automatic" else requested
    if quantized:
        return "model" if requested == "automatic" or (retry and requested == "none") else requested
    if requested != "automatic" and not retry:
        return requested
    if retry:
        # Automatic may already have selected group on its first attempt.
        return "sequential" if requested in ("automatic", "group", "sequential") or host_pressure else "group"
    margin = max(256*MIB, total // 16)
    if largest_component > 0 and largest_component + workspace + margin <= available:
        return "model"
    return "sequential" if host_pressure >= 2 else "group"
