"""Header-first safetensors planning without fabricated tensor values.

Only the native loader can opt in. Large tensors are descriptors during
architecture detection and key routing; each component is materialized
only when requested. Transformations that need unavailable tensor values
decline before any model is constructed, using the normal eager loader.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from math import prod
import os
import sys

import safetensors
import torch
from backend.performance.preparation_timing import timed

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


@lru_cache(maxsize=32)
def _element_size(dtype):
    return torch.empty((), device="meta", dtype=dtype).element_size()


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
        return _element_size(self.dtype)

    def materialize(self):
        return self.source.read(self.key, self.shape, self.dtype)

    def __bool__(self):
        raise MetadataPlanUnsupported("Data-dependent tensor truth test")


class _Source:
    def __init__(self, path, reader, signature, direct_stack=None, gds_stack=None):
        self.path, self.reader, self.signature = path, reader, signature
        self.direct_stack = direct_stack
        self.gds_stack = gds_stack
        self.destination = None
        self.direct_declined = False

    def direct_destination(self, *, cuda=False):
        stack = self.gds_stack if cuda else self.direct_stack
        if stack is None or self.direct_declined:
            return None
        if self.destination is None:
            from backend.loading.storage.checkpoint_destination import CheckpointDestination
            # Keep one read handle per source, only for the planning lifetime.
            try:
                handle = open(self.path, "rb", buffering=0)
            except OSError:
                self.direct_declined = True
                return None
            try:
                self.destination = CheckpointDestination(self.path, handle, self.signature)
            except (ValueError, UnicodeError):
                handle.close()
                self.direct_declined = True
                return None
            except BaseException:
                handle.close()
                raise
            stack.callback(handle.close)
            stack.callback(self.destination.close_gds)
        return self.destination

    def read(self, key, shape, dtype):
        if _signature(self.path) != self.signature:
            raise RuntimeError(f"Checkpoint changed during load: {self.path}")
        tensor = self.reader.get_tensor(key)
        if _signature(self.path) != self.signature:
            raise RuntimeError(f"Checkpoint changed during load: {self.path}")
        if tensor.shape != shape or tensor.dtype != dtype:
            raise RuntimeError(f"Checkpoint tensor metadata changed: {key}")
        return tensor


class MetadataCheckpoint:
    def __init__(self, *, disable_mmap=False, opener=None, small_bytes=_SMALL_BYTES):
        self.stack = ExitStack()
        self.disable_mmap = disable_mmap
        self.opener = opener or safetensors.safe_open
        self.native_opener = opener is None
        self.small_bytes = small_bytes
        self.small_total = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    @timed("checkpoint/header plan")
    def load_file(self, path, *, return_metadata=False):
        path = os.path.abspath(os.fspath(path))
        if not path.lower().endswith((".safetensors", ".sft")):
            raise MetadataPlanUnsupported("Unsupported lazy source format")
        signature = _signature(path)
        from backend.loading.storage.checkpoint_gds import available as gds_available
        gds = self.native_opener and gds_available(path)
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
        source = _Source(path, reader, signature,
                         self.stack if backend == "pread" and self.native_opener else None,
                         self.stack if gds else None)
        result = {}
        small_keys = []
        for key in reader.keys():
            info = reader.get_slice(key)
            dtype = _DTYPES.get(info.get_dtype())
            if dtype is None:
                raise MetadataPlanUnsupported("Unknown tensor dtype")
            value = DeferredTensor(source, key, torch.Size(info.get_shape()), dtype)
            size = value.numel() * value.element_size()
            # Small real scalars/norm vectors are needed for native model
            # detection and quantization metadata. Bound their total memory.
            result[key] = value
            if size <= self.small_bytes and self.small_total + size <= _SMALL_TOTAL:
                small_keys.append(key)
                self.small_total += size
        # The selection and returned key order stay unchanged. Only the
        # physical order of these bounded small reads changes on pread.
        if backend == "pread":
            from backend.loading.storage.checkpoint_read_order import storage_order
            small_keys = storage_order(reader, small_keys)
        for key in small_keys:
            result[key] = result[key].materialize()
        return (result, reader.metadata()) if return_metadata else result


def component_metadata_supported(components):
    return all(type(state) is dict and all(isinstance(value, (DeferredTensor, torch.Tensor))
                                           for value in state.values())
               for state in components.values())


def materialize_ordered_entries(source, entries):
    """Read only selected descriptors in physical order; preserve mapping order.

    Keep per-entry materialization on the serial path, including repeated
    source keys. Do not introduce new shared tensor storage between aliases.
    """
    from backend.loading.storage.checkpoint_read_order import storage_order
    by_key = {}
    for name, value in entries:
        by_key.setdefault(value.key, []).append((name, value))
    for key in storage_order(source.reader, by_key):
        for name, value in by_key[key]:
            yield name, value.materialize()


def materialize_component(state):
    if state is None:
        return None
    # Materialize only already-selected, eager components in parallel.
    # Streaming leaf consumption remains bounded and serial.
    from backend.loading.storage.checkpoint_read_order import read_parallel, parallel_pread_admitted
    from backend.single_gpu_fastpaths import single_gpu_flag
    groups = {}
    if single_gpu_flag("remaining_experiments"):
        for key, value in state.items():
            if type(value) is DeferredTensor and getattr(value.source, "direct_stack", None) is not None:
                groups.setdefault(value.source, []).append((key, value))
    for source, entries in groups.items():
        if len(entries) < 2:
            continue
        if not parallel_pread_admitted(source.path):
            for key, tensor in materialize_ordered_entries(source, entries):
                state[key] = tensor
            continue
        if _signature(source.path) != source.signature:
            raise RuntimeError(f"Checkpoint changed during load: {source.path}")
        values = read_parallel(source.path, source.reader, lambda path: safetensors.safe_open(
            path, framework="pt", device="cpu", backend="pread"),
            keys = dict.fromkeys(value.key for _, value in entries),
            expected_signature = source.signature)
        if _signature(source.path) != source.signature:
            raise RuntimeError(f"Checkpoint changed during load: {source.path}")
        for key, value in entries:
            tensor = values[value.key]
            if tensor.shape != value.shape or tensor.dtype != value.dtype:
                raise RuntimeError(f"Checkpoint tensor metadata changed: {value.key}")
            state[key] = tensor
        del values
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


def mapped_gguf_component_supported(state):
    """Keep the GGUF component's original mapped/quantized load contract.

    The surrounding metadata plan can defer dense auxiliary components;
    it must not invent descriptors or materialize the GGUF payload itself.
    """
    if type(state) is not dict or not state:
        return False
    from backend.operations_gguf import ParameterGGUF, QUANTS_MAPPING
    packed = False
    for value in state.values():
        if type(value) in (torch.Tensor, torch.nn.Parameter):
            if value.device.type != "cpu":
                return False
            continue
        if type(value) is not ParameterGGUF or value.device.type != "cpu":
            return False
        raw = value.data
        if value.gguf_cls is None:
            if tuple(raw.shape) != tuple(value.real_shape):
                return False
        elif (value.baked or value.gguf_cls not in QUANTS_MAPPING.values()
              or raw.dtype != torch.uint8 or not raw.is_contiguous()):
            return False
        else:
            packed = True
    return packed


def dense_t5_streaming_supported(component_name, lib_name, cls_name, state):
    """Native dense T5 has no value-dependent pre-load tensor transforms."""
    return (component_name.startswith("text_encoder") and lib_name == "transformers"
            and cls_name in ("T5EncoderModel", "UMT5EncoderModel")
            and type(state) is dict and "transformer.filename" not in state
            and dense_component_streaming_supported(state)
            and not any(k.rpartition(".")[2] in _QUANT_FIELDS for k in state))


def materialize_entry(value):
    return value.materialize() if type(value) is DeferredTensor else value


# Canonical formats consumed by the existing mixed-precision leaf loaders.
# Do not infer formats from guessed dimensions or change quantization data.
_MARKED_FORMATS = {
    "int8_tensorwise": (torch.int8, ("weight_scale",), ()),
    "float8_e4m3fn": (torch.float8_e4m3fn, (), ("weight_scale", "input_scale")),
    "float8_e5m2": (torch.float8_e5m2, (), ("weight_scale", "input_scale")),
    "nvfp4": (torch.uint8, ("weight_scale", "weight_scale_2"), ("input_scale", "pre_quant_scale")),
    "awq_w4a16": (torch.int8, ("weight_scale",), ("weight_zero", "weight_zeros")),
    "asym_w4a8_int8": (torch.int8, ("weight_s_rel", "weight_s_channel"), ("weight_correction", "weight_codebook")),
}
_QUANT_FIELDS = {"comfy_quant", "weight_scale", "weight_scale_2", "input_scale",
                 "pre_quant_scale", "weight_zero", "weight_zeros", "weight_s_rel",
                 "weight_s_channel", "weight_correction", "weight_codebook"}


def marked_component_streaming_supported(state, *, marker_budget=8 * 1024**2):
    """Keep explicit, recognized mixed-precision leaf weights deferred.

    The existing mixed loader still owns layout construction, device copies,
    dtype conversion and validation. Unknown markers, implicit formats and
    ambiguous companion keys retain eager behavior. Only small real marker
    payloads are read before module construction.
    """
    import json
    if (type(state) is not dict or not any(type(v) is DeferredTensor for v in state.values())
            or not all(type(v) in (DeferredTensor, torch.Tensor, torch.nn.Parameter)
                       and not hasattr(v, "gguf_cls") for v in state.values())):
        return False
    markers = {}
    owners = {}
    charged = 0
    for name, value in state.items():
        if not name.endswith(".comfy_quant"):
            continue
        if value.dtype != torch.uint8 or not 0 < value.numel() <= _SMALL_BYTES:
            return False
        charged += value.numel()
        if charged > marker_budget:
            return False
        marker = materialize_entry(value)
        try:
            conf = json.loads(marker.detach().cpu().reshape(-1).numpy().tobytes())
        except (UnicodeError, ValueError, TypeError):
            return False
        if not isinstance(conf, dict) or not isinstance(conf.get("format"), str):
            return False
        fmt = conf["format"]
        spec = _MARKED_FORMATS.get(fmt)
        if spec is None:
            return False
        prefix = name[:-len("comfy_quant")]
        storage_dtype, required, optional = spec
        weight = state.get(prefix + "weight")
        if weight is None or weight.ndim != 2 or weight.dtype != storage_dtype:
            return False
        if not all(prefix + field in state for field in required):
            return False
        if fmt == "awq_w4a16" and not any(prefix + z in state for z in ("weight_zero", "weight_zeros")):
            return False
        owners[prefix] = set(required) | set(optional) | {"weight", "comfy_quant"}
        markers[name] = marker
    if not markers:
        return False
    floats = (torch.float16, torch.bfloat16, torch.float32)
    ordinary = (*floats, torch.float64, torch.int64, torch.int32, torch.bool)
    # All non-dense weights must have explicit audited metadata, and every
    # quantization companion must belong to one of those marked modules.
    for name, value in state.items():
        prefix, sep, field = name.rpartition(".")
        prefix += sep
        if prefix in owners and field in owners[prefix]:
            continue
        if (field in _QUANT_FIELDS or value.dtype not in ordinary
                or field == "weight" and value.dtype not in floats):
            return False
    state.update(markers)
    return True
