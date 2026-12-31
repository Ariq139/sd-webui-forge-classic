"""Request-local packed GEMV reuse without rewriting canonical model weights."""
from weakref import WeakKeyDictionary, ref

MIB = 1024**2
MAX_BYTES = 32 * MIB


def layout_candidate(rows, n, k, bits, group, rotation, levels):
    return (1 <= rows <= 2 and n > 0 and k > 0 and n % 16 == 0 and k % 256 == 0
            and bits in (4, 6) and group == 16 and rotation == 256
            and levels == (16 if bits == 4 else None))


class ReuseCandidates:
    def __init__(self):
        self.seen = WeakKeyDictionary()

    def admit(self, module, source):
        old = self.seen.get(module)
        if old is None or old[0]() is not source:
            # Weak live native module identities bound this request metadata.
            self.seen[module] = (ref(source), False)
            return False
        if old[1]:
            return False
        self.seen[module] = (old[0], True)
        return True


def _dispatch(weight, x):
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError
    from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear
    p = weight._params
    kwargs = dict(x=x, qdata=weight._qdata, s_rel=p.scale, s_channel=p.s_channel,
                  codebook = p.codebook, correction=p.correction, bias=None,
                  group_size = p.group_size, convrot_groupsize=p.convrot_groupsize,
                  out_dtype = x.dtype, input_act=None, input_act_weight=None,
                  input_act_eps = 0.0, residual=None, residual_scale=None,
                  decode_lut = p.decode_lut)
    try:
        if registry.get_capable_backend("w4a8_packed_linear", kwargs) != "cuda":
            return None
    except NoCapableBackendError:
        return None
    try:
        return w4a8_int8_linear(mma_packed=True, **kwargs)
    except NoCapableBackendError:
        return None


def try_small_m_linear(layer, x):
    import torch
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from backend.memory.transfer.weight_prefetch import prefetch_active
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active() or prefetch_active()
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2
            or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_contiguous()
            or not x.shape[-1] or x.numel() // x.shape[-1] not in (1, 2)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    source = layer.weight
    if (getattr(source, "_layout_cls", None) != "AsymW4A8Int8Layout"
            or source.device.type != "cpu" or source.dtype != x.dtype
            or layer._full_precision_mm or layer.bias is not None
            or getattr(layer, "input_scale", None) is not None):
        return None
    from backend.memory.residency.native_resident_storage import native_linear_leaf
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.operations import _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, weights_manual_cast
    if (not native_linear_leaf(layer, generalized=True) or not cache_dependencies_safe(layer)
            or torch.nn.functional.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST):
        return None
    from backend.quantization.layouts.kitchen_compat import installed_release, native_abi_enabled
    if installed_release() not in ("0.2.43", "0.2.44") or not native_abi_enabled():
        return None
    from comfy_kitchen import registry
    if (not registry.is_available("cuda")
            or getattr(getattr(registry, "_thread_local", None), "backend_override", None) is not None):
        return None
    session = current_prefetch_session()
    if session is None:
        return None
    stream = torch.cuda.current_stream(x.device)
    cached = session.small_m_layout
    if cached is not None:
        owner, storage, optimized, device, stream_id, _ = cached
        if owner() is not layer:
            return None
        if (device != x.device or stream_id != stream.cuda_stream
                or x.shape[-1] != optimized.shape[-1] or not storage.matches(source)):
            session.small_m_layout = None
            return None
        try:
            output = _dispatch(optimized, x)
        except torch.cuda.OutOfMemoryError as error:
            from backend.memory.recovery.memory_errors import is_device_allocation_oom
            if not is_device_allocation_oom(error, x.device):
                raise
            output = None
        if output is None:
            session.small_m_layout = None
        return output
    from backend.quantization.layouts.quantized_storage import packed_storage, PackedStorage
    storage = packed_storage(source)
    if type(storage) is not PackedStorage:
        return None
    p, q = source._params, source._qdata
    n, k = p.orig_shape
    if (k != x.shape[-1] or p.correction is not None or p.scale.dtype != torch.float8_e4m3fn
            or not layout_candidate(x.numel() // k, n, k, q.shape[1] * 8 // k, p.group_size,
                                    p.convrot_groupsize, None if p.codebook is None else p.codebook.numel())
            or torch.version.hip is not None or torch.cuda.get_device_capability(x.device) < (8, 0)):
        return None
    from backend.memory.transfer.transfer_arena import arena_offsets, allocate_arena, owned_storage_bytes, part_sizes
    _, size = arena_offsets(part_sizes(storage.parts))
    from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.sampling.invariant_cache import retained_invariant_bytes
    allowance = remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                           retained_activation_bytes(), retained_invariant_bytes())
    from backend.execution.workspace.compute_capacity import device_compute_capacity
    capacity = device_compute_capacity(x.device, MAX_BYTES)
    if size + MIB > min(capacity, allowance // 2):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    if cuda_free_bytes(x.device) < 512 * MIB + 2 * size + MIB:
        return None
    if session.small_m_candidates is None:
        session.small_m_candidates = ReuseCandidates()
    if not session.small_m_candidates.admit(layer, source):
        return None
    try:
        arena, parts = allocate_arena(storage.parts, x.device)
        for dst, src in zip(parts, storage.transfer_parts):
            dst.copy_(src)
        weight = storage.rebuild(parts)
        optimized = weight.optimize_for_gemv(arena)
        if optimized is weight or not optimized._params.mma_packed:
            return None
        p = optimized._params
        actual = owned_storage_bytes(tuple(t for t in (optimized._qdata, p.scale, p.s_channel, p.codebook, p.decode_lut)
                                          if t is not None))
        if actual > min(capacity, allowance) or not storage.matches(source):
            return None
        output = _dispatch(optimized, x)
        if output is None:
            return None
        session.small_m_layout = (ref(layer), storage, optimized, x.device, stream.cuda_stream, actual)
        return output
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
        return None
