"""Cold-load exact reads into native CPU or opt-in CUDA destination storage.

No file mapping, persistent checkpoint ownership or repeated disk reads during
sampling. The caller must have validated the same file with safetensors.
"""
import json
import os
import struct
import sys

MAX_HEADER = 16 * 1024**2


def identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class CheckpointDestination:
    def __init__(self, path, handle, signature):
        self.path, self.handle, self.signature = path, handle, signature
        # A filesystem may expose different path/handle identifiers. Decline
        # this optional direct reader instead of failing an otherwise valid load.
        if identity(os.stat(path)) != signature:
            raise RuntimeError(f"Checkpoint changed during load: {path}")
        if identity(os.fstat(handle.fileno())) != signature:
            raise ValueError("Direct checkpoint handle identity unavailable")
        self.check()
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Incomplete safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if not 0 < length <= min(MAX_HEADER, signature[2] - 8):
            raise ValueError("Unsupported direct-read header size")
        header = handle.read(length)
        if len(header) != length:
            raise ValueError("Incomplete safetensors header")
        self.header = json.loads(header)
        if type(self.header) is not dict:
            raise ValueError("Invalid safetensors header")
        self.data_start = 8 + length
        self.check()

    def check(self):
        if (identity(os.stat(self.path)) != self.signature
                or identity(os.fstat(self.handle.fileno())) != self.signature):
            raise RuntimeError(f"Checkpoint changed during load: {self.path}")

    def close_gds(self):
        handle = getattr(self, "gds_handle", None)
        self.gds_handle = None
        if handle is not None:
            handle.close()

    def byte_span(self, key, shape, size, *, dtype=None):
        # The native reader already validated offsets, dtype and tensor sizes.
        # Independently check the exact requested byte span before writing.
        spec = self.header.get(key)
        if (type(size) is not int or size <= 0 or not isinstance(spec, dict) or spec.get("shape") != list(shape)
                or dtype is not None and spec.get("dtype") != dtype):
            return None
        offsets = spec.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(v) is not int for v in offsets)
                or offsets[0] < 0 or offsets[1] - offsets[0] != size
                or self.data_start + offsets[1] > self.signature[2]):
            return None
        return self.data_start + offsets[0]

    def read_into(self, key, shape, size, destination, *, dtype=None):
        offset = self.byte_span(key, shape, size, dtype=dtype)
        if offset is None or len(destination) != size or destination.readonly:
            return False
        self.check()
        self.handle.seek(offset)
        remaining = destination
        while remaining:
            count = self.handle.readinto(remaining)
            if not count:
                raise OSError(f"Incomplete checkpoint tensor: {key}")
            remaining = remaining[count:]
        self.check()
        return True


def read_native_destination(value, target):
    """Opt-in standard dense load, with no dtype/layout conversion."""
    import torch
    if (sys.byteorder != "little" or type(target) is not torch.nn.Parameter
            or target.device.type not in ("cpu", "cuda") or target.grad is not None
            or target.layout != torch.strided or target.dtype != value.dtype
            or target.shape != value.shape or not target.is_contiguous()
            or target.storage_offset() != 0 or target.is_conj() or target.is_neg()
            or target.ndim != 2 or target.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or target.numel() * target.element_size() < 1024**2
            or target.numel() * target.element_size() != target.untyped_storage().nbytes()):
        return None
    if target.is_cuda:
        from backend.loading.storage.checkpoint_gds import enabled
        if not enabled():
            return None
    source = (value.source.direct_destination(cuda=True) if target.is_cuda
              else value.source.direct_destination())
    if source is None:
        return None
    dtype = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32"}[target.dtype]
    if target.is_cuda:
        from backend.loading.storage.checkpoint_gds import read_destination
        if read_destination(source, value.key, value.shape, target.numel() * target.element_size(), target, dtype):
            return target.detach()
        return None
    with torch.no_grad():
        raw = memoryview(target.detach().view(torch.uint8).numpy()).cast("B")
        if not source.read_into(value.key, value.shape, target.numel() * target.element_size(), raw, dtype=dtype):
            return None
        # The standard loader still performs its ordinary copy_ (including
        # version bookkeeping). The source already shares the destination.
        return target.detach()
