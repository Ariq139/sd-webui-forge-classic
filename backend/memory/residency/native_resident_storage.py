"""Versioned full-storage adapters for native resident weight movement."""
from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True, eq=False)
class DenseStorage:
    parts: tuple
    versions: tuple
    source_stamp: object

    def matches(self, source):
        return self.source_stamp.matches(source, source)


def dense_storage(weight):
    if (type(weight) is not torch.nn.Parameter or weight.device.type != "cpu"
            or weight.requires_grad or weight.grad is not None
            or weight.layout != torch.strided or weight.ndim != 2
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not weight.is_contiguous() or weight.storage_offset() != 0
            or not weight.numel() or weight.numel() * weight.element_size() != weight.untyped_storage().nbytes()):
        return None
    try:
        from backend.quantization.packing.packed_weight_identity import TransferSource
        stamp = TransferSource(weight, weight)
        return DenseStorage((weight,), (stamp.version,), stamp)
    except RuntimeError:
        return None


def resident_storage(weight, *, generalized=False):
    if generalized:
        dense = dense_storage(weight)
        if dense is not None:
            return dense
        from backend.quantization.layouts.quantized_storage import packed_storage
        storage = packed_storage(weight)
    else:
        from backend.quantization.layouts.quantized_storage import int8_storage
        storage = int8_storage(weight)
    return storage if storage is not None and None not in storage.versions else None


def metadata_value(value):
    if type(value) in (int, str, float, bool, torch.dtype) or value is None:
        return value
    if type(value) in (tuple, torch.Size) and all(type(item) is int for item in value):
        return tuple(value)
    raise TypeError("Unknown packed metadata")


def packed_stamp(weight, tensor_stamp):
    # Source admission has already used the version-pinned packed_storage
    # adapter. Stamp every tensor field and reject unrecognized metadata;
    # never infer a packed format from the logical matrix dimensions.
    p = weight._params
    parts, metadata, geometry = [], [], []
    for name, value in (("_qdata", weight._qdata),
                        *((f.name, getattr(p, f.name)) for f in fields(p))):
        if type(value) is torch.Tensor:
            stamp = tensor_stamp(value)
            if stamp is None:
                return None
            parts.append((name, stamp))
            geometry.append((name, value.dtype, tuple(value.shape), tuple(value.stride())))
        else:
            metadata.append((name, metadata_value(value)))
    return ((id(weight), weight._version, tuple(parts)), type(weight),
            weight._layout_cls, type(p), tuple(metadata), tuple(geometry))


def native_linear_leaf(module, *, generalized=False):
    from backend.operations import ForgeOperations
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.quant_ops import QuantizedTensor

    weight = getattr(module, "weight", None)
    dense = (generalized and type(module) is ForgeOperations.Linear
             and type(weight) is torch.nn.Parameter
             and getattr(module.forward, "__func__", None) is ForgeOperations.Linear._forge_native_forward
             and getattr(module._apply, "__func__", None) is torch.nn.Module._apply)
    packed = (is_native_mixed_linear(module) and type(weight) is QuantizedTensor
              and (generalized or weight._layout_cls == "TensorWiseINT8Layout")
              and getattr(module._apply, "__func__", None) is type(module).__dict__.get("_forge_native_apply"))
    return ((dense or packed) and not weight.requires_grad and weight.grad is None
            and not module.training and not module._modules and not module._buffers
            and set(module._parameters) <= {"weight", "bias"} and module.bias is None
            and not module.weight_function and not module.bias_function
            and getattr(module, "weight_scale", None) is None
            and not getattr(module, "forge_force_cast_weights", False)
            and not module._forward_hooks and not module._forward_pre_hooks
            and getattr(module.to, "__func__", None) is torch.nn.Module.to
            and getattr(module.register_parameter, "__func__", None) is torch.nn.Module.register_parameter
            and not any(name in vars(module) for name in
                        ("to", "_apply", "register_parameter", "forward", "_forward", "_call_impl")))
