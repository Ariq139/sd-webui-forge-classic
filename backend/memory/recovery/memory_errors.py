"""Shared memory-error classification. Classification never allocates or synchronizes."""
from backend.memory.transfer.transfer_ownership import TransferOwnershipError


def fatal_cuda_error(error):
    """Follow both explicit and implicit chains; never retry a poisoned owner."""
    pending = [error]
    seen = set()
    while pending and len(seen) < 16:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, TransferOwnershipError):
            return True
        message = str(error).lower()
        if any(marker in message for marker in (
                "illegal memory", "device-side assert", "device side assert",
                "context is destroyed", "context destroyed", "context lost",
                "device lost", "invalid device pointer", "invalid device ordinal",
                "misaligned address", "unspecified launch failure",
                "launch timed out", "unmapped", "allocation not found")):
            return True
        pending.extend((error.__context__, error.__cause__))
    return False


def memory_error_kind(error):
    """Distinguish device allocation failures from host and context errors.

    Unknown/legacy allocation errors remain recognizable to existing
    backend-specific algorithms, but cannot authorize a global CUDA replay.
    """
    import torch
    if fatal_cuda_error(error):
        return "fatal"
    message = str(error).lower()
    typed = isinstance(error, torch.OutOfMemoryError)
    if isinstance(error, MemoryError) or any(marker in message for marker in (
            "defaultcpuallocator", "cpu allocator", "cpu out of memory",
            "not enough memory: you tried to allocate", "cannot allocate memory",
            "host out of memory", "host memory exhaustion", "std::bad_alloc")):
        return "host"
    if not typed and "out of memory" not in message:
        return None
    if "cuda" in message or "cublas" in message or "cudnn" in message:
        return "cuda"
    if "mps" in message or "xpu" in message or "hip" in message or "rocm" in message:
        return "accelerator"
    if "cpu" in message or "host memory" in message:
        return "host"
    return "unknown"


def is_cuda_allocation_oom(error):
    import torch
    return isinstance(error, torch.cuda.OutOfMemoryError) and memory_error_kind(error) == "cuda"


def is_allocation_oom(error):
    return memory_error_kind(error) in ("cuda", "accelerator", "host", "unknown")


def is_device_allocation_oom(error, device):
    """Existing device-local fallbacks may handle legacy allocator messages.

    Host exhaustion and fatal CUDA failures do not authorize GPU tiling or
    retries. Do not infer a CUDA OOM from an unqualified error on another backend.
    """
    kind = memory_error_kind(error)
    if device.type == "cuda":
        import torch
        # ROCm shares torch.cuda APIs. A device-local fallback may also
        # accept a typed, unqualified allocation error at its known device.
        return (kind == "cuda" or kind == "accelerator" and bool(torch.version.hip)
                or kind == "unknown" and isinstance(error, torch.OutOfMemoryError))
    if device.type == "cpu":
        return kind in ("host", "unknown")
    return kind in ("accelerator", "unknown")


def is_cpu_cache_allocation_failure(error):
    """Recognize failure at an optional, known CPU-cache allocation site."""
    import torch
    if fatal_cuda_error(error) or memory_error_kind(error) in ("cuda", "accelerator"):
        return False
    # CPU torch.empty/clone may report a narrowly identified allocator error
    # as RuntimeError rather than torch.OutOfMemoryError.
    return (isinstance(error, (MemoryError, torch.OutOfMemoryError))
            or isinstance(error, RuntimeError)
            and "DefaultCPUAllocator" in str(error)
            and ("can't allocate memory" in str(error) or "not enough memory" in str(error)))


def native_first(run, fallback, is_allocation_oom, cleanup):
    """Use a slow memory fallback only after a real allocation failure."""
    try:
        return run()
    except RuntimeError as error:
        if fatal_cuda_error(error) or not is_allocation_oom(error):
            raise
    # The failed native allocation frame is now unwound.
    cleanup()
    return fallback()
