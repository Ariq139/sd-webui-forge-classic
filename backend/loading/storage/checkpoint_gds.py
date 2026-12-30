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
    from backend.loading.storage.checkpoint_storage import local_nonrotational
    from backend.loading.storage.gds_admission import local_filesystem_supported
    if not local_nonrotational(path):
        return False
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as mounts:
            if not local_filesystem_supported(path, mounts.read()):
                return False
        from kvikio import CuFile, cufile_driver
        return (callable(getattr(CuFile, "read", None))
                and callable(getattr(CuFile, "fileno", None))
                and bool(cufile_driver.get("is_gds_available"))
                and not bool(cufile_driver.get("allow_compat_mode")))
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError, KeyError):
        return False


def read_exact(handle, buffer, offset, size, key):
    count = handle.read(buffer, size=size, file_offset=offset)
    if count != size:
        raise OSError(f"Short cuFile checkpoint read: {key}: {count}/{size}")


def read_destination(source, key, shape, size, target, dtype):
    """Write only a native, already allocated, exact-size GPU destination.

    Unsupported hardware, filesystem and alignment decline before writing.
    A known unsupported-I/O error may retry through the normal full-tensor
    loader after the synchronous read and handle cleanup. Partial reads and
    unknown CUDA failures remain fatal.
    """
    import torch
    from backend.loading.storage.checkpoint_destination import identity
    from backend.loading.storage.gds_admission import gpu_supported, unsupported_io
    if not enabled() or size < 4 * 1024**2 or getattr(source, "gds_declined", False):
        return False
    with torch.cuda.device(target.device):
        if torch.cuda.is_current_stream_capturing():
            return False
        if not gpu_supported(torch.cuda.get_device_name(target.device),
                             torch.cuda.get_device_capability(target.device)):
            source.gds_declined = True
            return False
    if not getattr(source, "gds_eligible", False):
        if not available(source.path):
            source.gds_declined = True
            return False
        source.gds_eligible = True
    offset = source.byte_span(key, shape, size, dtype=dtype)
    # Avoid cuFile bounce-buffer/compatibility reads for unaligned
    # safetensors spans. Ordinary checkpoint loading handles those cases.
    if offset is None or offset % 4096 or size % 4096 or target.data_ptr() % 4096:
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
        try:
            read_exact(handle, raw, offset, size, key)
        except OSError as error:
            if not unsupported_io(error):
                raise
            # CuFile.read is blocking. Do not publish any of this destination;
            # require completed cleanup and intact source identity before the
            # caller materializes and copies the entire ordinary tensor.
            torch.cuda.synchronize(target.device)
            source.check()
            source.close_gds()
            source.gds_declined = True
            return False
    source.check()
    if identity(os.fstat(handle.fileno())) != source.signature:
        raise RuntimeError("Checkpoint GDS handle identity changed")
    return True
