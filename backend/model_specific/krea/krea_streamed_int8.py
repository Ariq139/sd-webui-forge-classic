"""Experimental output-row streaming of pinned native INT8 projections.

Only ordinary, unpatched txt2img linear calls can enter. All activation
rows and complete K dimensions are preserved. Native CUTLASS row scales
are reused across output tiles. Two bounded buffers are synchronized
with explicit copy/compute events, not a process-wide GPU synchronize.
"""
import torch


class StreamedScratch:
    """One double-buffer set, owned by a sampler session and one compute stream."""
    def __init__(self, device, compute, width, k, scale_count):
        self.key = (device, compute.cuda_stream, width, k, scale_count)
        self.copies = torch.cuda.Stream(device=device)
        self.buffers = [torch.empty((width, k), device=device, dtype=torch.int8) for _ in range(2)]
        self.scales = [torch.empty((scale_count,), device=device, dtype=torch.float32) for _ in range(2)]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.done = [torch.cuda.Event() for _ in range(2)]
        self.host_ring = None
        self.bytes = sum(t.untyped_storage().nbytes() for t in (*self.buffers, *self.scales))
        for value in (*self.buffers, *self.scales):
            value.record_stream(self.copies)

    def matches(self, device, compute, width, k, scale_count):
        return self.key == (device, compute.cuda_stream, width, k, scale_count)


def acquire_streamed_scratch(session, device, compute, width, k, scale_count, budget):
    old = session.streamed_scratch if session is not None else None
    keep = 2 * (width * k + scale_count * 4) <= min(32 * 1024**2, budget // 2)
    if keep and old is not None and old.matches(device, compute, width, k, scale_count):
        return old
    if session is not None:
        session.streamed_scratch = None
    # Release the old owners before allocating a different geometry.
    del old
    value = StreamedScratch(device, compute, width, k, scale_count)
    if session is not None and keep:
        session.streamed_scratch = value
    return value


def try_streamed_int8(layer, x):
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    from backend.single_gpu_fastpaths import single_gpu_flag
    state = current_text_sampling()
    if (state is None or not state.immutable() or not single_gpu_flag("krea_streamed_int8")
            or type(x) is not torch.Tensor or not x.is_cuda or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16) or x.ndim < 2
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active
    from backend.ops.lora import native_weight_only_int8
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.memory.transfer.weight_prefetch import has_prefetched_weights
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    if (batch_guard_active() or not is_native_mixed_linear(layer) or not native_weight_only_int8(layer)
            or not cache_dependencies_safe(layer) or layer.weight_function or layer.bias_function
            or layer.bias is not None or has_prefetched_weights((layer,))):
        return None
    w = layer.weight
    if (type(w) is not QuantizedTensor or type(w._params) is not TensorWiseINT8Layout.Params
            or w.device.type != "cpu" or w.dtype != x.dtype or w._params.convrot_groupsize != 256
            or not w._params.is_weight or w._params.transposed or getattr(w._params, "tiled", False)):
        return None
    q, scale = w._qdata, w._params.scale
    if (type(q) is not torch.Tensor or q.dtype != torch.int8 or q.ndim != 2
            or type(scale) is not torch.Tensor or scale.dtype != torch.float32
            or q.device.type != "cpu" or scale.device.type != "cpu"
            or not q.is_contiguous() or not scale.is_contiguous()
            or q.shape != (layer.out_features, layer.in_features)
            or scale.numel() not in (1, q.shape[0]) or x.shape[-1] != q.shape[1]):
        return None
    needs_pin = not q.is_pinned() or not scale.is_pinned()
    if needs_pin:
        from backend.memory.transfer.deferred_pins import may_pin_on_demand
        if not may_pin_on_demand(layer):
            return None
    from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, current_prefetch_session
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes, streamed_native_rows, clear_streamed_native_rows
    from backend.sampling.invariant_cache import retained_invariant_bytes
    from backend.model_specific.krea.krea_transfer_policy import segment_width, MIB
    from backend.memory.transfer.streamed_prefix import StreamedPrefix, can_keep_prefix, prefix_bytes, source_stamp
    from backend.args import args
    from backend.performance.performance_profile import feature_value
    from backend import memory_management as mm
    session = current_prefetch_session()
    if not feature_value(args, "weight_prefetch_mib") or mm.host_pressure_level() != 0:
        if session is not None:
            session.streamed_scratch = session.streamed_prefix = None
        return None
    n, k = q.shape
    m = x.numel() // k
    budget = request_workspace_cap()
    compute = torch.cuda.current_stream(x.device)
    prefix_enabled = (session is not None and session.owner is state.model
                      and single_gpu_flag("krea_fit_packing"))
    prefix = getattr(session, "streamed_prefix", None)
    if prefix is not None and (not prefix_enabled or
            (prefix.source is q and not prefix.matches(q, scale,
             source_stamp(q, scale, x.device, compute.cuda_stream, prefix.stamp[-1])))):
        session.streamed_prefix = prefix = None
    old_bytes = (session.streamed_scratch.bytes if session is not None
                 and session.streamed_scratch is not None else 0)
    # Our old buffer is replaceable, not a second new allocation. Other
    # prefetch/activation/invariant storage remains fully charged.
    retained = retained_transfer_bytes() + retained_activation_bytes() + retained_invariant_bytes() - old_bytes
    # Do not trade a full-matrix admission or a larger native tile for the
    # optional cached rows of a different projection.
    def choose_width(charged):
        return segment_width(n, k, m, x.element_size(), budget, charged,
                             row_scale = scale.numel() != 1)
    if prefix is not None:
        without = retained - prefix.bytes
        if (q.numel() <= max(0, budget - without) and q.numel() > max(0, budget - retained)
                or choose_width(without) != choose_width(retained)):
            retained = without
            session.streamed_prefix = prefix = None
    if q.numel() <= max(0, budget - retained):
        if session is not None:
            session.streamed_scratch = None
        return None
    # The prefetch cap is not the maximum size of a normal one-shot weight
    # transfer. Do not split a native GEMM solely because its matrix exceeds
    # the speculative staging budget. Use allocator-aware headroom first.
    full_bytes = q.numel() + scale.numel() * scale.element_size()
    full_bytes += m * (k + 4) + m * n * x.element_size()
    if mm.get_free_memory(x.device) >= full_bytes + 512 * MIB:
        if session is not None:
            session.streamed_scratch = session.streamed_prefix = None
        return None
    width = choose_width(retained)
    if not width or n % 16 or m <= 2:
        if session is not None:
            session.streamed_scratch = None
            if not width:
                session.streamed_prefix = None
        return None
    from backend.quantization.packing.native_int8_rows import _cuda_backend, cutlass_eligible, cutlass_rows
    cuda = _cuda_backend()
    flat = x.reshape(m, k)
    # Full tiles share geometry; only the tail can differ.
    tile_widths = {width, n % width or width}
    if (cuda is None or not cutlass_eligible(x, m, n, k, cuda)
            or not all(cutlass_eligible(x, m, count, k, cuda) for count in tile_widths)
            or w._params.convrot and (k < 256 or k % 256 or k > cuda._CONVROT_FUSED_MAX_K
                                     or not cuda._convrot_fused_shared_memory_fits(flat, k, 256))):
        if session is not None:
            session.streamed_scratch = None
        return None
    required = 2 * width * (k + 4) + m * (k + 4) + m * (n + width) * x.element_size()
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    free = cuda_free_bytes(x.device)
    if free < required + 512 * MIB:
        if session is not None:
            session.streamed_scratch = session.streamed_prefix = None
        return None
    stamp = source_stamp(q, scale, x.device, compute.cuda_stream, width) if prefix_enabled else None
    cached = prefix if prefix is not None and prefix.matches(q, scale, stamp) else None
    size = prefix_bytes(width, k, width if scale.numel() != 1 else 1)
    working = (2 * size + m * (k + 4) + m * width * x.element_size()
               + (4 * width if scale.numel() == 1 else 0))
    may_keep = (prefix_enabled and prefix is None and stamp is not None
                and choose_width(retained + size) == width
                and can_keep_prefix(size, budget, retained, working, free, required))
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError
    from backend.performance import record_region

    def run():
        scratch = acquire_streamed_scratch(session, x.device, compute, width, k,
                                           width if scale.numel() != 1 else 1, budget)
        copies, buffers, scales, ready, done = (scratch.copies, scratch.buffers,
                                                 scratch.scales, scratch.ready, scratch.done)
        used = [False, False]
        ring = None
        if needs_pin:
            # Prefer a successful one-time registration over repeated CPU
            # tile memcpy on every diffusion step. The ring is a bounded
            # fallback for weights that cannot be registered in full.
            from backend.memory.transfer.deferred_pins import ensure_demand_pin
            if not ensure_demand_pin(layer):
                from backend.memory.transfer.host_tile_ring import acquire_ring
                ring = acquire_ring(scratch, width, k, width if scale.numel() != 1 else 1)
                if ring is None:
                    return None
            elif not q.is_pinned() or not scale.is_pinned():
                return None
        convrot = w._params.convrot
        # The pinned registry dispatch must select the same CUDA backend for
        # the original geometry and each output tile. A proxy avoids a full
        # allocation; unsupported dispatch conservatively declines.
        def supported(raw, s):
            for inp in (x, flat):
                kw = dict(x=inp, weight=raw, weight_scale=s, bias=None, out_dtype=x.dtype,
                          convrot = convrot, convrot_groupsize=256, input_act=None,
                          input_act_weight = None, input_act_eps=0.0, residual=None, residual_scale=None)
                if registry.get_capable_backend("int8_linear", kw) != "cuda":
                    return False
            return True
        try:
            try:
                if not supported(buffers[0][:1].expand(n, k), scales[0][:1].expand(n) if scale.numel() != 1 else scales[0]):
                    return None
                if not all(supported(buffers[0][:count], scales[0][:count] if scale.numel() != 1 else scales[0])
                           for count in tile_widths):
                    return None
            except NoCapableBackendError:
                return None
            result = x.new_empty((m, n))
            # Order reusable destinations after the preceding projection.
            # CPU weight copies do not depend on activation quantization.
            copies.wait_stream(compute)

            def stage(i):
                start = i * width
                count = min(width, n - start)
                slot = i % 2
                raw = q[start:start + count]
                src = scale.reshape(-1) if scale.numel() == 1 else scale.reshape(-1)[start:start + count]
                if ring is not None:
                    raw, src = ring.fill(slot, raw, src)
                with torch.cuda.stream(copies):
                    if used[slot]:
                        copies.wait_event(done[slot])
                    buffers[slot][:count].copy_(raw, non_blocking=True)
                    scales[slot][:src.numel()].copy_(src, non_blocking=True)
                    ready[slot].record(copies)
                if ring is not None:
                    ring.submitted(slot, ready[slot])

            tiles = (n + width - 1) // width
            new_prefix = None
            if cached is None:
                stage(0)
            charged = session is not None and session.streamed_scratch is scratch
            rows = streamed_native_rows(x, convrot, cuda, compute.cuda_stream,
                                        reserved = (0 if charged else scratch.bytes) + m * width * x.element_size()
                                        + (size if may_keep else 0))
            for i in range(tiles):
                if i + 1 < tiles:
                    stage(i + 1)
                slot, start = i % 2, i * width
                count = min(width, n - start)
                if i == 0 and cached is not None:
                    raw, s = cached.raw, cached.scales
                    with record_region("forge::krea_streamed_prefix_hit"):
                        pass
                else:
                    compute.wait_event(ready[slot])
                    raw = buffers[slot][:count]
                    s = scales[slot] if scale.numel() == 1 else scales[slot][:count]
                part = cutlass_rows(x, raw, s, None, rows, cuda)
                if part is None:
                    return None
                result[:, start:start + count].copy_(part.reshape(m, count))
                del part
                if i == 0 and may_keep:
                    try:
                        # Clone only after the producer event; the normal slot
                        # cannot be reused until this compute event completes.
                        new_prefix = StreamedPrefix(q, scale, stamp, raw.clone(), s.clone())
                    except torch.OutOfMemoryError:
                        new_prefix = None
                done[slot].record(compute)
                used[slot] = True
            if (new_prefix is not None
                    and new_prefix.matches(q, scale, source_stamp(q, scale, x.device, compute.cuda_stream, width))):
                session.streamed_prefix = new_prefix
            return result.reshape(*x.shape[:-1], n)
        finally:
            # CPU source weights may be unpinned as soon as we return. Keep
            # both source and destination owners alive until copies complete.
            try:
                copies.synchronize()
                if ring is not None:
                    ring.drained()
            finally:
                for value in (*buffers, *scales):
                    value.record_stream(compute)

    result = None
    oom = False
    try:
        with record_region("forge::krea_streamed_int8"):
            result = run()
    except torch.OutOfMemoryError:
        oom = True
    finally:
        # An unsupported registry/geometry can decline after allocation.
        # Do not hold that workspace while the ordinary linear retries.
        if result is None and session is not None:
            session.streamed_scratch = session.streamed_prefix = None
    if oom:
        clear_streamed_native_rows(x)
        mm.soft_empty_cache(force=True)
    return result
