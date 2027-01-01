"""Host admission shared by the separate native Diffusers runtime."""
import sys
import torch

MIB = 1024**2


def experimental_host_memory():
    # Do not initialize Forge in standalone pipeline tests.
    if "backend.memory_management" not in sys.modules:
        return False
    from backend.single_gpu_fastpaths import single_gpu_flag
    return single_gpu_flag("experimental_memory_optimizations")


def host_cache_room(size):
    if not experimental_host_memory():
        return True
    from backend.sampling.host_invariants import host_room
    return host_room(size)[0]


def retain_upsampler(model):
    if not experimental_host_memory():
        return True
    size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
    from backend.memory.pressure.video_budget import available_host_bytes
    free, total = available_host_bytes()
    return 0 < size <= min(total//16, free//4) and host_cache_room(size)


def park_audio(audio, *, workspace=0):
    if (not experimental_host_memory() or type(audio) is not torch.Tensor
            or not audio.is_cuda or audio.requires_grad or audio.ndim != 4
            or not audio.numel()):
        return audio, None
    size = audio.numel() * audio.element_size()
    if not host_cache_room(size):
        return audio, None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    if cuda_free_bytes(audio.device) >= max(workspace, size):
        return audio, None
    try:
        return audio.detach().to("cpu", non_blocking=False), audio.device
    except (MemoryError, RuntimeError) as error:
        from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
        if not is_cpu_cache_allocation_failure(error):
            raise
        return audio, None
