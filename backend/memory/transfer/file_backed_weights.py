"""Private, pageable file backing for idle immutable CPU weights.

No checkpoint file is modified. The mapping remains usable as an ordinary
CPU tensor; its private temporary file follows the tensor storage lifetime.
"""
import mmap
import os
import shutil
import sys
import tempfile
import weakref
from threading import Lock

import torch

_MIB = 1024**2
_LOCK = Lock()
_LIVE_BYTES = 0
_MAX_BYTES = 12 * 1024**3


def disk_backed_directory(directory):
    if sys.platform.startswith("linux"):
        try:
            path = os.path.realpath(directory)
            mounts = []
            with open("/proc/self/mountinfo", encoding="utf-8") as source:
                for line in source:
                    left, right = line.rstrip().split(" - ", 1)
                    mount = left.split()[4].replace("\\040", " ")
                    if path == mount or path.startswith(mount.rstrip("/") + "/"):
                        mounts.append((len(mount), right.split()[0]))
            if not mounts or max(mounts)[1] in ("tmpfs", "ramfs"):
                return False
        except (OSError, ValueError, IndexError):
            return False
    return True


def eligible_raw(tensor):
    return (type(tensor) in (torch.Tensor, torch.nn.Parameter)
            and tensor.device.type == "cpu" and tensor.is_contiguous()
            and tensor.storage_offset() == 0 and tensor.numel() > 0
            and tensor.numel() * tensor.element_size() == tensor.untyped_storage().nbytes())


def is_file_backed(tensor):
    return bool(getattr(tensor.untyped_storage(), "_forge_file_backed", False))


def _release(file, size):
    global _LIVE_BYTES
    try:
        if file is not None:
            file.close()
    finally:
        with _LOCK:
            _LIVE_BYTES -= size


def map_tensor(tensor, directory=None, *, minimum_bytes=8 * _MIB):
    """Return an exact byte-preserving CPU view or None if spilling is declined."""
    global _LIVE_BYTES
    if not eligible_raw(tensor) or is_file_backed(tensor) or tensor.is_pinned():
        return None
    size = tensor.numel() * tensor.element_size()
    if size < minimum_bytes:
        return None
    directory = directory or tempfile.gettempdir()
    try:
        if not disk_backed_directory(directory) or shutil.disk_usage(directory).free < size + 2 * 1024**3:
            return None
    except OSError:
        return None
    with _LOCK:
        if _LIVE_BYTES + size > _MAX_BYTES:
            return None
        _LIVE_BYTES += size
    file = None
    try:
        file = tempfile.TemporaryFile(mode="w+b", dir=directory)
        # Write the existing storage directly, without a full bytes() copy.
        raw = memoryview(tensor.detach().view(torch.uint8).numpy()).cast("B")
        if file.write(raw) != size:
            raise OSError("Incomplete private weight spill")
        del raw
        file.flush()
        os.fsync(file.fileno())
        mapping = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
    except (OSError, RuntimeError, ValueError, TypeError, MemoryError):
        _release(file, size)
        return None
    finalizer = weakref.finalize(mapping, _release, file, size)
    finalizer.atexit = False
    try:
        with torch.inference_mode(False):
            result = torch.frombuffer(mapping, dtype=torch.uint8).view(tensor.dtype).reshape(tensor.shape)
            result.untyped_storage()._forge_file_backed = True
        return result
    except (RuntimeError, ValueError, TypeError, MemoryError):
        return None


def plain_description(parameter):
    if type(parameter) is torch.nn.Parameter and parameter.grad is None and eligible_raw(parameter):
        return parameter, lambda data: torch.nn.Parameter(data, requires_grad=parameter.requires_grad)
    return None


def spill_weights(model, directory=None, *, describe=plain_description, minimum_bytes=8 * _MIB):
    """Spill only independently owned full storages, retaining all aliases."""
    counts = {}
    for _, parameter in model.named_parameters(remove_duplicate=False):
        spec = describe(parameter)
        raw = spec[0] if spec is not None else getattr(parameter, "_qdata", parameter)
        try:
            ptr = raw.untyped_storage().data_ptr()
        except (RuntimeError, AttributeError, NotImplementedError):
            continue
        counts[ptr] = counts.get(ptr, 0) + 1
    for buffer in model.buffers():
        try:
            ptr = buffer.untyped_storage().data_ptr()
        except (RuntimeError, AttributeError, NotImplementedError):
            continue
        counts[ptr] = counts.get(ptr, 0) + 1
    spec = parameter = raw = buffer = None
    total = 0
    for name, parameter in model.named_parameters(remove_duplicate=False):
        spec = describe(parameter)
        if spec is None:
            continue
        raw, rebuild = spec
        if counts.get(raw.untyped_storage().data_ptr()) != 1:
            continue
        mapped = map_tensor(raw, directory, minimum_bytes=minimum_bytes)
        if mapped is None:
            continue
        prefix, _, leaf = name.rpartition(".")
        with torch.inference_mode(False):
            try:
                replacement = rebuild(mapped)
            except (RuntimeError, ValueError, TypeError):
                continue
        setattr(model.get_submodule(prefix), leaf, replacement)
        total += raw.numel() * raw.element_size()
        del raw, rebuild, spec, parameter, replacement, mapped
    return total
