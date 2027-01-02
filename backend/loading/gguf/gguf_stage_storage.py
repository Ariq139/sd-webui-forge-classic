"""Retain byte-exact unbaked GGUF weights for temporary stage copies."""
from dataclasses import dataclass

import torch

from backend.quantization.packing.packed_weight_identity import TransferSource


def _metadata(value):
    return (value.tensor_type, value.gguf_cls, tuple(value.real_shape),
            value.computation_dtype, value.baked, getattr(value, "is_largest_weight", False),
            getattr(value, "_forge_preserved_embedding_fp16", False))


@dataclass(frozen=True)
class GGUFStageStorage:
    stamp: TransferSource

    @property
    def source(self):
        return self.stamp.owner

    @property
    def metadata(self):
        return self.stamp.metadata

    @property
    def parts(self):
        return self.transfer_parts

    @property
    def versions(self):
        return (self.stamp.version,)

    @property
    def transfer_parts(self):
        return (self.stamp.raw,)

    def matches(self, value):
        try:
            return self.stamp.matches(value, value.data, _metadata(value))
        except (AttributeError, TypeError, RuntimeError) as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            return False

    def rebuild(self, parts):
        return self.stamp.owner.copy_with_data(parts[0])


def gguf_stage_storage(value):
    if type(value).__name__ != "ParameterGGUF":
        return None
    from backend.operations_gguf import ParameterGGUF

    if type(value) is not ParameterGGUF:
        return None
    try:
        raw = value.data
        if (value.baked or type(raw) is not torch.Tensor or raw.device.type != "cpu"
                or not raw.is_contiguous() or not raw.numel() or raw.storage_offset() != 0
                or raw.untyped_storage().nbytes() != raw.numel() * raw.element_size()):
            return None
        if value.gguf_cls is not None:
            if raw.dtype != torch.uint8:
                return None
        elif (raw.dtype not in (torch.float16, torch.bfloat16, torch.float32)
              or tuple(raw.shape) != tuple(value.real_shape)):
            return None
        return GGUFStageStorage(TransferSource(value, raw, _metadata(value)))
    except (AttributeError, TypeError, ValueError, RuntimeError) as error:
        from backend.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        return None
