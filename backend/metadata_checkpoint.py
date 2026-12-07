"""Header-first safetensors planning without fabricated tensor values.

Only the native loader can opt in. Large tensors are descriptors during
architecture detection and key routing; each component is materialized
only when requested. Transformations that need unavailable tensor values
decline before any model is constructed, using the normal eager loader.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from math import prod
import os
import sys

import safetensors
import torch

_SMALL_BYTES = 64 * 1024
_SMALL_TOTAL = 32 * 1024**2
_DTYPES = {name: getattr(torch, attr) for name, attr in (
    ("BOOL", "bool"), ("U8", "uint8"), ("I8", "int8"), ("I16", "int16"),
    ("I32", "int32"), ("I64", "int64"), ("F16", "float16"),
    ("BF16", "bfloat16"), ("F32", "float32"), ("F64", "float64"),
    ("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"), ("U16", "uint16"), ("U32", "uint32"), ("U64", "uint64")
) if hasattr(torch, attr)}


class MetadataPlanUnsupported(Exception):
    """Planning requires eager tensor operations or an unsupported format."""


def _signature(path):
    stat = os.stat(path)
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@dataclass(frozen=True)
class DeferredTensor:
    source: object
    key: str
    shape: torch.Size
    dtype: torch.dtype

    @property
    def ndim(self):
        return len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def numel(self):
        return prod(self.shape)

    nelement = numel

    def element_size(self):
        return torch.empty((), device="meta", dtype=self.dtype).element_size()

    def materialize(self):
        return self.source.read(self.key, self.shape, self.dtype)

    def __bool__(self):
        raise MetadataPlanUnsupported("Data-dependent tensor truth test")


class _Source:
    def __init__(self, path, reader, signature):
        self.path, self.reader, self.signature = path, reader, signature

    def read(self, key, shape, dtype):
        if _signature(self.path) != self.signature:
            raise RuntimeError(f"Checkpoint changed during load: {self.path}")
        tensor = self.reader.get_tensor(key)
        if tensor.shape != shape or tensor.dtype != dtype:
            raise RuntimeError(f"Checkpoint tensor metadata changed: {key}")
        return tensor


class MetadataCheckpoint:
    def __init__(self, *, disable_mmap=False, opener=None, small_bytes=_SMALL_BYTES):
        self.stack = ExitStack()
        self.disable_mmap = disable_mmap
        self.opener = opener or safetensors.safe_open
        self.small_bytes = small_bytes
        self.small_total = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def load_file(self, path, *, return_metadata=False):
        path = os.path.abspath(os.fspath(path))
        if not path.lower().endswith((".safetensors", ".sft")):
            raise MetadataPlanUnsupported("Unsupported lazy source format")
        signature = _signature(path)
        backend = "pread" if self.disable_mmap or sys.platform == "win32" else "mmap"
        try:
            context = self.opener(path, framework="pt", device="cpu", backend=backend)
        except TypeError as error:
            # Older safetensors versions lack backend=. Never fall back to
            # a Windows copy-on-write mapping or ignore explicit no-mmap.
            if backend != "mmap":
                raise MetadataPlanUnsupported("pread backend unavailable") from error
            context = self.opener(path, framework="pt", device="cpu")
        reader = self.stack.enter_context(context)
        source = _Source(path, reader, signature)
        result = {}
        for key in reader.keys():
            info = reader.get_slice(key)
            dtype = _DTYPES.get(info.get_dtype())
            if dtype is None:
                raise MetadataPlanUnsupported("Unknown tensor dtype")
            value = DeferredTensor(source, key, torch.Size(info.get_shape()), dtype)
            size = value.numel() * value.element_size()
            # Small real scalars/norm vectors are needed for native model
            # detection and quantization metadata. Bound their total memory.
            if size <= self.small_bytes and self.small_total + size <= _SMALL_TOTAL:
                result[key] = value.materialize()
                self.small_total += size
            else:
                result[key] = value
        return (result, reader.metadata()) if return_metadata else result


def component_metadata_supported(components):
    return all(type(state) is dict and all(isinstance(value, (DeferredTensor, torch.Tensor))
                                           for value in state.values())
               for state in components.values())


def materialize_component(state):
    if state is None:
        return None
    # Preserve dictionary identity and key order; replace descriptors only.
    for key in state:
        value = state[key]
        if type(value) is DeferredTensor:
            state[key] = value.materialize()
    return state


def dense_component_streaming_supported(state):
    """Only plain dense sources; quantization detection must not need values."""
    if type(state) is not dict or not any(type(v) is DeferredTensor for v in state.values()):
        return False
    floats = (torch.float16, torch.bfloat16, torch.float32)
    return all(type(v) in (DeferredTensor, torch.Tensor, torch.nn.Parameter)
               and not hasattr(v, "gguf_cls")
               and v.dtype in (*floats, torch.float64, torch.int64, torch.int32, torch.bool)
               and (not k.endswith(".weight") or v.dtype in floats)
               and not k.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2",
                                   ".weight_zero", ".weight_zeros", ".weight_s_rel",
                                   ".weight_s_channel", ".input_scale"))
               for k, v in state.items())


def materialize_entry(value):
    return value.materialize() if type(value) is DeferredTensor else value
