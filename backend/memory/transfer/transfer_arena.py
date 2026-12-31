"""One exact-capacity byte allocation for a native transfer's typed parts.

Views are never resized or individually recycled. Existing transfer events
own the entire allocation; padding is included in the live budget.
"""
from functools import lru_cache

ALIGNMENT = 256


def arena_offsets(sizes):
    sizes = tuple(sizes)
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Invalid transfer part size")
    return _compiled_offsets(sizes)


@lru_cache(maxsize=256)
def _compiled_offsets(sizes):
    offsets = []
    end = 0
    for size in sizes:
        end = (end + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        offsets.append(end)
        end += size
    return tuple(offsets), end


def part_sizes(parts):
    return tuple(t.numel() * t.element_size() for t in parts)


def arena_enabled(parts):
    if len(parts) < 2 or any(not t.numel() for t in parts):
        return False
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    return single_gpu_flag("experimental_memory_optimizations") and not batch_guard_active()


def transfer_size(parts):
    sizes = part_sizes(parts)
    return arena_offsets(sizes)[1] if arena_enabled(parts) else sum(sizes)


def allocate_parts(parts, device):
    import torch
    if not arena_enabled(parts):
        return tuple(torch.empty_like(part, device=device) for part in parts)
    return allocate_arena(parts, device)[1]


def allocate_arena(parts, device):
    import torch
    sizes = part_sizes(parts)
    offsets, size = arena_offsets(sizes)
    owner = torch.empty(size, dtype=torch.uint8, device=device)
    return owner, tuple(owner[offset:offset + length].view(part.dtype).view(part.shape)
                        for part, offset, length in zip(parts, offsets, sizes))


def owned_storage_bytes(values):
    storage = {}
    for value in values:
        item = value.untyped_storage()
        storage[(value.device, item.data_ptr())] = item.nbytes()
    return sum(storage.values())


def exact_arena(values):
    """Require complete, disjoint views of the original aligned arena."""
    if len(values) < 2:
        return False
    sizes = part_sizes(values)
    offsets, length = arena_offsets(sizes)
    storage = values[0].untyped_storage()
    return (storage.nbytes() == length
            and all(v.untyped_storage().data_ptr() == storage.data_ptr()
                    and v.storage_offset() * v.element_size() == offset
                    for v, offset in zip(values, offsets)))


# region Static CUDA graph input storage


def plan_inputs(values, device):
    import torch

    names, sizes = [], []
    for name, value in values.items():
        if type(value) is not torch.Tensor:
            continue
        if (value.device != device or value.layout != torch.strided or not value.numel()
                or not value.is_contiguous() or value.requires_grad
                or value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64,
                                       torch.int32, torch.int64, torch.bool)):
            return None
        stride, expected = [], 1
        for dim in reversed(value.shape):
            stride.append(expected)
            expected *= dim
        if value.stride() != tuple(reversed(stride)):
            return None
        names.append(name)
        sizes.append(value.numel() * value.element_size())
    if len(names) < 2:
        return None
    return tuple(names), arena_offsets(sizes)[1]


def graph_input_plan(values, device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("experimental_memory_optimizations"):
        return None
    return plan_inputs(values, device)


def allocate_graph_inputs(values, device, plan):
    names, size = plan
    if plan_inputs(values, device) != plan:
        raise ValueError("Static input allocation plan changed")
    owner, views = allocate_arena(tuple(values[name] for name in names), device)
    if owner.numel() != size:
        raise RuntimeError("Static arena size does not match its plan")
    result = {k: list(v) if type(v) is list else v for k, v in values.items() if k not in names}
    for name, view in zip(names, views):
        view.copy_(values[name])
        result[name] = view
    return result
