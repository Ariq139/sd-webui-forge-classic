"""Allocator-independent fixed-address stage mirror, not virtual remapping.

Only one exact native dense block may borrow a graph-owned CUDA arena.
Canonical CPU weights remain authoritative; a revision/identity change
retires the graph. No allocator replacement or global model placement.
"""
import torch

MIB = 1024**2


def enabled():
    from backend.args import args
    from backend.execution.stages.native_stage_graph import enabled as graph_enabled
    return bool(getattr(args, "experimental_staged_weight_graphs", False) and graph_enabled())


def stage_plan(block, x, budget):
    """Compile immutable source names, typed views and aligned capacity."""
    if not enabled():
        return None
    from backend.execution.workspace.tokenwise_workspace import resident_plain
    from backend.multi_gpu.krea_stage_pipeline import native_child_safe
    from backend.memory.transfer.transfer_arena import arena_offsets
    if (not resident_plain(block, x, allow_cpu=True)
            or not all(native_child_safe(child) for child in block.modules())):
        return None
    seen, names, sources = set(), [], []
    for name, p in block.named_parameters(remove_duplicate=False):
        if (not p.is_contiguous() or p.storage_offset() != 0 or p.numel() <= 0
                or p.untyped_storage().nbytes() != p.numel() * p.element_size()):
            return None
        stamp = (p.device, p.untyped_storage().data_ptr())
        if stamp in seen:
            return None
        seen.add(stamp)
        if p.device.type == "cpu":
            try:
                p._version
            except RuntimeError:
                return None
            names.append(name)
            sources.append(p)
    if not sources:
        return None
    offsets, size = arena_offsets(tuple(p.numel() * p.element_size() for p in sources))
    if size > min(budget // 4, 128 * MIB):
        return None
    return tuple(names), tuple(sources), offsets, size


def allocate_mirror(plan, device):
    names, sources, offsets, size = plan
    owner = torch.empty(size, dtype=torch.uint8, device=device)
    values = {}
    for name, source, offset in zip(names, sources, offsets):
        count = source.numel() * source.element_size()
        target = owner[offset:offset + count].view(source.dtype).view(source.shape)
        target.copy_(source, non_blocking=False)
        values[name] = target
    return owner, values


