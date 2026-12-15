"""Allocator-independent fixed-address stage mirror, not virtual remapping.

Only one exact native dense block may borrow a graph-owned CUDA arena.
Canonical CPU weights remain authoritative; a revision/identity change
retires the graph. No allocator replacement or global model placement.
"""
import torch

MIB = 1024**2


def enabled():
    from backend.args import args
    from backend.native_stage_graph import enabled as graph_enabled
    return bool(getattr(args, "experimental_staged_weight_graphs", False) and graph_enabled())


def stage_plan(block, x, budget):
    """Compile immutable source names, typed views and aligned capacity."""
    if not enabled():
        return None
    from backend.tokenwise_workspace import resident_plain
    from backend.multi_gpu.krea_stage_pipeline import native_child_safe
    from backend.transfer_arena import arena_offsets
    if (not resident_plain(block,x,allow_cpu=True)
            or not all(native_child_safe(child) for child in block.modules())):
        return None
    seen, names, sources = set(), [], []
    for name,p in block.named_parameters(remove_duplicate=False):
        if (not p.is_contiguous() or p.storage_offset() != 0 or p.numel() <= 0
                or p.untyped_storage().nbytes() != p.numel()*p.element_size()):
            return None
        stamp = (p.device,p.untyped_storage().data_ptr())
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
    offsets,size = arena_offsets(tuple(p.numel()*p.element_size() for p in sources))
    if size > min(budget//4,128*MIB):
        return None
    return tuple(names),tuple(sources),offsets,size


def allocate_mirror(plan,device):
    names,sources,offsets,size = plan
    owner = torch.empty(size,dtype=torch.uint8,device=device)
    values = {}
    for name,source,offset in zip(names,sources,offsets):
        count = source.numel()*source.element_size()
        target = owner[offset:offset+count].view(source.dtype).view(source.shape)
        target.copy_(source,non_blocking=False)
        values[name] = target
    return owner,values


def prefer_staged_graph(model,x,options,blocks):
    """Explicit A/B mode only; do not suspend normal prefetch by default."""
    if not enabled():
        return False
    from backend.native_stage_graph import native_stage_graph_inputs, _copies_idle
    from backend.resident_denoiser_graph import _SLOT, _CANDIDATE, _HEADROOM
    from backend.physical_vram import cuda_free_bytes
    slot = _SLOT.get()
    if (slot is None or slot.disabled or not _CANDIDATE.get()
            or not native_stage_graph_inputs(model,x,options,{})):
        return False
    if slot.partial_native_stage:
        return slot.stage_mirror is not None
    slot.preferred_native_stage = None
    from backend import attention
    if (attention.attention_function is not attention.attention_pytorch
            or torch.cuda.get_device_capability(x.device) < (8,0)
            or not _copies_idle(x.device)
            or cuda_free_bytes(x.device) < slot.budget + _HEADROOM):
        return False
    from backend.resident_denoiser_graph import model_stamp
    for index,block in enumerate(blocks):
        plan = stage_plan(block,x,slot.budget)
        if plan is not None and model_stamp(block,x.device,allow_cpu=True,
                    extra_namespaces=("backend.nn.wan","backend.nn.qwen21")) is not None:
            slot.preferred_native_stage = index
            return True
    return False
