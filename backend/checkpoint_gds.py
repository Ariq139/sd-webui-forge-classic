"""Optional cold-load cuFile path. No driver/configuration changes.

KvikIO returns the byte count; PyTorch's 2.9 GdsFile wrapper does not
validate a short successful cuFileRead. Never publish a partial tensor.
"""
import os
import sys


def enabled():
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    return (sys.platform.startswith("linux")
            and getattr(args, "experimental_gds_checkpoint", False)
            and single_gpu_flag("remaining_experiments"))


def available(path):
    if not enabled():
        return False
    # Require explicit deployment configuration, not an accidental POSIX
    # compatibility path presented to the user as direct storage I/O.
    if os.environ.get("KVIKIO_COMPAT_MODE", "").lower() not in ("off", "false", "0", "no"):
        return False
    if os.environ.get("CUFILE_FORCE_COMPAT_MODE", "").lower() in ("true", "1", "yes", "on"):
        return False
    from backend.checkpoint_storage import local_nonrotational
    if not local_nonrotational(path):
        return False
    try:
        from kvikio import CuFile
        return callable(getattr(CuFile, "read", None)) and callable(getattr(CuFile, "fileno", None))
    except (ImportError, OSError, RuntimeError):
        return False


def read_exact(handle, buffer, offset, size, key):
    count = handle.read(buffer, size=size, file_offset=offset)
    if count != size:
        raise OSError(f"Short cuFile checkpoint read: {key}: {count}/{size}")


def read_destination(source, key, shape, size, target, dtype):
    """Write only a native, already allocated, exact-size GPU destination.

    Open/register failure declines before writing. Read failures propagate:
    a partial read or unknown CUDA failure must not become a valid weight.
    """
    import torch
    from backend.checkpoint_destination import identity
    if not enabled() or size < 4 * 1024**2 or getattr(source, "gds_declined", False):
        return False
    if not getattr(source, "gds_eligible", False):
        if not available(source.path):
            source.gds_declined = True
            return False
        source.gds_eligible = True
    offset = source.byte_span(key, shape, size, dtype=dtype)
    if offset is None:
        return False
    source.check()
    handle = getattr(source, "gds_handle", None)
    if handle is None:
        from kvikio import CuFile
        try:
            # Reopen the exact validated inode, not a replaceable pathname.
            handle = CuFile("/proc/self/fd/" + str(source.handle.fileno()), "r")
        except (OSError, RuntimeError, ValueError):
            source.gds_declined = True
            return False
        try:
            if identity(os.fstat(handle.fileno())) != source.signature:
                raise RuntimeError("Checkpoint GDS handle identity changed")
        except BaseException:
            handle.close()
            raise
        source.gds_handle = handle
    with torch.cuda.device(target.device), torch.no_grad():
        # CUDA allocator initialization/reuse must finish before external DMA.
        # This is a cold load only. Never run during graph capture.
        if torch.cuda.is_current_stream_capturing():
            return False
        torch.cuda.current_stream(target.device).synchronize()
        raw = target.detach().view(torch.uint8)
        read_exact(handle, raw, offset, size, key)
    source.check()
    if identity(os.fstat(handle.fileno())) != source.signature:
        raise RuntimeError("Checkpoint GDS handle identity changed")
    return True
