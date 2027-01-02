"""CPU source snapshots for AIMDO VBAR residency (torch-only write side)."""
import logging
from dataclasses import dataclass

from backend.memory.aimdo import policy
from backend.memory.aimdo.allocator import PartSpec

logger = logging.getLogger("aimdo")
MIB = 1024**2



def _version(tensor):
    try:
        value = tensor._version
    except RuntimeError:
        return None
    return value if type(value) is int else None


def _nbytes(tensor):
    return int(tensor.numel()) * int(tensor.element_size())


class DenseSnapshot:
    __slots__ = ("source", "version", "dtype", "shape", "nbytes", "layout_key", "pointer", "stride", "owner_stamp")

    def __init__(self, source, owner_stamp=None):
        self.source = source
        self.owner_stamp = owner_stamp
        self.version = _version(source)
        self.dtype = source.dtype
        self.shape = tuple(source.shape)
        self.nbytes = _nbytes(source)
        self.pointer = source.data_ptr()
        self.stride = tuple(source.stride())
        self.layout_key = (self.dtype, self.shape, self.nbytes, self.stride)

    @classmethod
    def capture(cls, source):
        if type(source).__name__ == "ParameterGGUF" and getattr(source, "gguf_cls", None) is None:
            from backend.loading.gguf.gguf_stage_storage import gguf_stage_storage
            storage = gguf_stage_storage(source)
            if storage is not None:
                return cls(storage.parts[0], owner_stamp=storage)
        if policy._dense_decline(source, "tensor") is not None:
            return None
        try:
            return cls(source)
        except (RuntimeError, TypeError, AttributeError):
            return None

    def matches(self, source):
        if self.owner_stamp is not None:
            return self.owner_stamp.matches(source)
        return (source is self.source and _version(source) == self.version
                and source.dtype == self.dtype and tuple(source.shape) == self.shape
                and source.device.type == "cpu" and source.is_contiguous()
                and source.data_ptr() == self.pointer and tuple(source.stride()) == self.stride)


class PackedSnapshot:
    __slots__ = ("storage", "layout_key")

    def __init__(self, storage):
        self.storage = storage
        self.layout_key = (
            type(storage).__name__,
            getattr(storage, "layout", "TensorWiseINT8Layout"),
            tuple((part.dtype, tuple(part.shape), _nbytes(part)) for part in storage.parts),
            getattr(storage, "metadata", None),
            getattr(storage, "params_type", None), getattr(storage, "field_names", None),
        )

    @classmethod
    def capture(cls, source):
        if policy.quantized_decline(source) is not None:
            return None
        try:
            if type(source).__name__ == "ParameterGGUF":
                from backend.loading.gguf.gguf_stage_storage import gguf_stage_storage
                storage = gguf_stage_storage(source)
            else:
                from backend.quantization.layouts.quantized_storage import packed_storage
                storage = packed_storage(source)
        except Exception as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            return None
        return None if storage is None else cls(storage)

    def matches(self, source):
        try:
            return bool(self.storage.matches(source))
        except Exception as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            return False


@dataclass(frozen=True)
class PartInfo:
    name: str
    dtype: object
    shape: tuple
    nbytes: int

    def spec(self):
        return PartSpec(self.name, self.nbytes)


@dataclass(frozen=True)
class EntryPlan:
    module: object
    name: object
    kind: str
    weight_snapshot: object
    bias_snapshot: object
    parts: tuple

    @property
    def has_bias(self):
        return self.bias_snapshot is not None


def _capture_entry_plan(module, name):
    source = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if type(source).__name__ in ("QuantizedTensor", "ParameterGGUF") and getattr(source, "gguf_cls", True) is not None:
        weight = PackedSnapshot.capture(source)
        if weight is None:
            return None
        kind = "packed"
        parts = [PartInfo(f"packed{i}", part.dtype, tuple(part.shape), _nbytes(part))
                 for i, part in enumerate(weight.storage.parts)]
    else:
        weight = DenseSnapshot.capture(source)
        if weight is None:
            return None
        kind = "dense"
        parts = [PartInfo("weight", weight.dtype, weight.shape, weight.nbytes)]
    bias_snapshot = None
    if bias is not None:
        bias_snapshot = DenseSnapshot.capture(bias)
        if bias_snapshot is None:
            return None
        parts.append(PartInfo("bias", bias_snapshot.dtype, bias_snapshot.shape, bias_snapshot.nbytes))
    if not parts:
        return None
    return EntryPlan(module, name, kind, weight, bias_snapshot, tuple(parts))


def _view_raw(raw, info):
    viewed = raw.view(info.dtype)
    if info.shape == ():
        if viewed.numel() != 1:
            raise RuntimeError("scalar VBAR tensor size mismatch")
        return viewed[0]
    return viewed.view(info.shape)
