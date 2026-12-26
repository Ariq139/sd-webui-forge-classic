"""Aligned static-input plan for the explicitly opted-in native stage graphs.

All inputs are live together. Their byte intervals never overlap and the
ordinary allocator owns the whole arena until the replay slot is retired.
This is not virtual-address remapping or a general malloc graph.
"""
import torch
from backend.transfer_arena import arena_offsets,allocate_arena


def plan_inputs(values,device):
    names, sizes = [],[]
    for name,value in values.items():
        if type(value) is not torch.Tensor:
            continue
        if (value.device != device or value.layout != torch.strided or not value.numel()
                or not value.is_contiguous() or value.requires_grad
                or value.dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64,
                                       torch.int32,torch.int64,torch.bool)):
            return None
        stride,expected = [],1
        for dim in reversed(value.shape):
            stride.append(expected)
            expected *= dim
        if value.stride() != tuple(reversed(stride)):
            return None
        names.append(name)
        sizes.append(value.numel()*value.element_size())
    if len(names)<2:
        return None
    return tuple(names),arena_offsets(sizes)[1]


def graph_input_plan(values,device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("krea_comfy_memory"):
        return None
    return plan_inputs(values,device)


def allocate_graph_inputs(values,device,plan):
    names, size = plan
    if plan_inputs(values,device) != plan:
        raise ValueError("Static input allocation plan changed")
    owner,views = allocate_arena(tuple(values[name] for name in names),device)
    if owner.numel()!=size:
        raise RuntimeError("Static arena size does not match its plan")
    result = {k:list(v) if type(v) is list else v for k,v in values.items() if k not in names}
    for name,view in zip(names,views):
        view.copy_(values[name])
        result[name] = view
    return result
