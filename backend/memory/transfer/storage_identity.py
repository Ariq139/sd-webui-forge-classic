"""Physical storage identities shared by placement and native source admission."""
from collections import Counter
from dataclasses import fields
import torch


def storage_parts(tensor):
    if type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.layout == torch.strided:
        return (tensor,)
    if type(tensor).__name__ == "ParameterGGUF":
        from backend.operations_gguf import ParameterGGUF
        if type(tensor) is ParameterGGUF:
            return (tensor.data,)
    if type(tensor).__name__ == "QuantizedTensor":
        from backend.quant_ops import QuantizedTensor
        if type(tensor) is QuantizedTensor:
            try:
                parts = [tensor._qdata]
                for field in fields(tensor._params):
                    value = getattr(tensor._params, field.name)
                    if isinstance(value, torch.Tensor):
                        parts.append(value)
                    elif not (value is None or isinstance(value, (str, int, float, bool, torch.dtype))
                              or isinstance(value, (tuple, torch.Size))
                              and all(type(n) is int for n in value)):
                        return None
                return tuple(parts)
            except (AttributeError, TypeError, RuntimeError):
                return None
    return None


def storage_keys(tensor, *, resolver=storage_parts):
    """Include whole backing storage, not the address of the first view element."""
    try:
        parts = resolver(tensor)
        if parts is None:
            return None
        keys = []
        for part in parts:
            if (type(part) not in (torch.Tensor, torch.nn.Parameter)
                    or part.layout != torch.strided or part.device.type == "meta"):
                return None
            if part.numel():
                pointer = part.untyped_storage().data_ptr()
                if not pointer:
                    return None
                keys.append((part.device, pointer))
        return tuple(keys)
    except (AttributeError, TypeError, RuntimeError, NotImplementedError):
        return None


def root_storage_inventory(root):
    """Count both backing allocations and repeated parameter identities."""
    counts, identities = Counter(), Counter()
    for _, tensor in (*root.named_parameters(remove_duplicate=False),
                      *root.named_buffers(remove_duplicate=False)):
        keys = storage_keys(tensor)
        if keys is None:
            return None
        counts.update(keys)
        identities[id(tensor)] += 1
    return counts, identities


def root_storage_counts(root):
    inventory = root_storage_inventory(root)
    return inventory[0] if inventory is not None else None


class TransferContent:
    def __init__(self, source, version, packed, metadata=()):
        self.source, self.version = source, version
        self.packed, self.metadata = packed, metadata

    def matches(self, source):
        if source is not self.source:
            return False
        try:
            if self.packed == "quantized":
                return self.version.matches(source)
            if self.packed:
                if (source.tensor_type, source.gguf_cls, tuple(source.real_shape),
                        source.baked, source.computation_dtype) != self.metadata:
                    return False
                return self.version.matches(source, source.data, self.metadata)
            return self.version.matches(source, source)
        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
            return False
