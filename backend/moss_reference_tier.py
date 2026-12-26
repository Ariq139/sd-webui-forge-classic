"""Pressure-only CPU ownership for MOSS's existing isolated reference KV."""
import torch
MIB = 1024**2
MAX_REFERENCE_BYTES = 256*MIB


def host_reference_admitted(size, free, room, margin):
    return 32*MIB <= size <= MAX_REFERENCE_BYTES and room and free < size + margin


def reference_stamp(model, x, refs, method, options, extra):
    from backend.single_gpu_fastpaths import single_gpu_flag, reference_signature
    from backend.sampling.invariant_cache import (current_invariant_revision,
        cache_dependencies_safe, retain_reference_sources, native_bound_method)
    from backend.nn.moss_image import (MOSSImage, Block, _NATIVE_MOSS_FORWARD,
        _NATIVE_MOSS_ROPE, _NATIVE_MOSS_PREPROCESS, _NATIVE_MOSS_BLOCK)
    from backend.krea_batch_policy import batch_guard_active
    if (not single_gpu_flag("krea_comfy_memory") or batch_guard_active()
            or type(model) is not MOSSImage or not refs
            or not x.is_cuda or not isinstance(method,str)
            or not native_bound_method(model.forward,_NATIVE_MOSS_FORWARD)
            or not native_bound_method(model.rope,_NATIVE_MOSS_ROPE)
            or not native_bound_method(model.preprocess_refs,_NATIVE_MOSS_PREPROCESS)
            or not all(type(b) is Block and native_bound_method(b.forward,_NATIVE_MOSS_BLOCK)
                       for b in model.layers)
            or getattr(model,"_anima_shard_devices",None) or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or torch.is_autocast_enabled(x.device.type)
            or type(options) is not dict or options.keys()-{"cond_or_uncond","sigmas","cond_mark",
                 "cond_indices","uncond_indices","sampling_sigmas"}
            or set(extra)-{"control"} or extra.get("control") is not None):
        return None
    revision = current_invariant_revision()
    stamp = reference_signature(refs)
    if (revision is None or stamp is None or any(ref.ndim != 4 or ref.shape[0] != 1 for ref in refs)
            or not cache_dependencies_safe(model)):
        return None
    if any(getattr(m,"weight_function",None) or getattr(m,"bias_function",None)
           or getattr(m,"forge_force_cast_weights",False) for m in model.modules()):
        return None
    if not retain_reference_sources(refs):
        return None
    return revision,stamp,method,x.device,x.dtype


def allocate_host_reference(x, layers):
    from backend.sampling.host_invariants import host_room
    from backend.physical_vram import cuda_free_bytes
    from backend import memory_management as mm
    shape = (x.shape[0],layers,2,*x.shape[1:])
    size = 2*layers*x.numel()*x.element_size()
    if size < 32*MIB or size > MAX_REFERENCE_BYTES:
        return None
    room,_,_ = host_room(size)
    # Preserve at least one block's reference K/V and activation margin.
    if not host_reference_admitted(size,cuda_free_bytes(x.device),room,512*MIB+2*x.numel()*x.element_size()):
        return None
    try:
        return torch.empty(shape,device="cpu",dtype=x.dtype)
    except (MemoryError,torch.OutOfMemoryError):
        return None
    except RuntimeError as error:
        if not mm.is_oom(error):
            raise
        return None


def reference_block(kv,index,batch,device):
    from backend.utils import resize_to_batch_size
    part = kv[:,index].to(device=device,non_blocking=False)
    if part.shape[0] == 1 and batch>1:
        return part.expand(batch,-1,-1,-1)
    return resize_to_batch_size(part,batch)
