"""Hardware-adaptive single-device performance policy; no CUDA imports at parse time."""

_GIB = 1024 ** 3

_BOOLEAN_FIELDS = (
    "activation_space_lora", "shared_activation_quantization", "native_shared_int8_rows",
    "shared_qkv_output", "pack_int8_gate_up", "pack_int8_qkv", "segmented_int8_linear",
    "reuse_prefetch_buffers", "fused_denoiser_pointwise", "native_lumina_gqa",
    "native_krea_gqa", "krea_reference_cache", "direct_full_area_cfg", "vae_direct_pixels",
    "fast_image_postprocess", "native_token_assembly", "static_sigma_control",
    "qwen_intermediate_only", "qwen_batched_prompts", "flux_fused_qk_rope",
    "native_int8_mlp_activation", "flux_reference_cache", "target_only_output_head",
    "assembled_condition_cache", "conditioning_reconstruction_cache", "pin_quantized_weights",
    "nunchaku_rope_cache", "fused_flux_residual", "fused_flux_attention_assembly",
    "fused_flux_rms_rope_assembly", "pin_shared_memory", "adaptive_prefetch",
    "krea_hot_residency", "krea_edit_prefetch",
)
_COMMON_EXPERIMENTS = (
    "activation_space_lora", "krea_reference_cache", "flux_reference_cache",
    "assembled_condition_cache", "conditioning_reconstruction_cache",
    "qwen_batched_prompts", "target_only_output_head", "vae_direct_pixels",
    "fast_image_postprocess",
)


def initialize_performance_fields(args):
    for name in _BOOLEAN_FIELDS:
        setattr(args, name, False)
    args.invariant_cache_mib = args.weight_prefetch_mib = args.resident_denoiser_graph_mib = 0
    args.pin_memory_limit_bytes = 0
    args.cuda_stream = None
    args.cuda_malloc = args.cuda_allocator == "async"
    args.expandable_segments = args.cuda_allocator == "expandable"
    return args


def _probe(fn, default):
    try:
        return fn()
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError, ImportError, KeyError):
        return default


def detect_hardware(torch, ck, device, *, vram_bytes, ram_bytes):
    """Report optional facilities independently; a failed probe only disables its feature."""
    backend = device.type
    if backend == "cuda":
        backend = "rocm" if getattr(torch.version, "hip", None) else (
            "cuda" if getattr(torch.version, "cuda", None) else "unknown")
    api = torch.cuda if backend in ("cuda", "rocm") else getattr(torch, "xpu", None) if backend == "xpu" else None
    count = _probe(lambda: int(api.device_count()), 0) if api is not None else int(backend == "mps")
    cap = _probe(lambda: tuple(api.get_device_capability(device)), None) if backend == "cuda" else None
    if cap is not None and (len(cap) != 2 or not all(type(n) is int and n >= 0 for n in cap)):
        cap = None
    streams = api is not None and all(callable(getattr(api, name, None)) for name in ("Stream", "Event", "current_stream"))
    # cudaHostRegister is the existing Forge implementation; do not assume HIP/XPU offers it.
    cudart = _probe(lambda: api.cudart(), None) if backend == "cuda" else None
    pin = cudart is not None and all(callable(getattr(cudart, name, None)) for name in ("cudaHostRegister", "cudaHostUnregister"))
    flash = (backend == "rocm" or backend == "cuda" and cap is not None and cap >= (8, 0)) and bool(
        _probe(lambda: torch.backends.cuda.is_flash_attention_available(), False))
    backends = _probe(lambda: ck.list_backends(), {})
    native_cuda = backend == "cuda" and bool(_probe(lambda: backends["cuda"]["available"] and not backends["cuda"]["disabled"], False))
    from importlib.util import find_spec
    triton = backend in ("cuda", "rocm") and bool(_probe(lambda: find_spec("triton") is not None, False))
    graph = backend == "cuda" and callable(getattr(api, "CUDAGraph", None)) and callable(getattr(api, "graph", None))
    return dict(backend=backend, capability=cap, vram_bytes=vram_bytes, ram_bytes=ram_bytes,
                gpu_count=count, stream_supported=streams, pin_supported=pin,
                flash_supported=flash, cuda_kernels=native_cuda, triton_supported=triton,
                graph_supported=graph)


def prefetch_budget_mib(vram_bytes):
    # Allow for driver-reserved memory; these are ceilings, not allocations.
    gib = vram_bytes / _GIB
    if gib < 2:
        return 0
    if gib < 3.5:
        return 16
    if gib < 5.5:
        return 32
    if gib < 7.5:
        return 64
    if gib < 11.5:
        return 128
    if gib < 15.5:
        return 256
    return 512


def configure_performance(args, *, backend, capability, vram_bytes, ram_bytes, gpu_count,
                          stream_supported=False, pin_supported=False, flash_supported=False,
                          cuda_kernels=False, triton_supported=False, graph_supported=False):
    """Select features independently, before streams and pin globals initialize."""
    initialize_performance_fields(args)
    if (args.disable_auto_performance or backend not in ("cuda", "rocm", "xpu", "mps")
            or gpu_count != 1 or getattr(args, "cpu", False) or getattr(args, "deterministic", False)
            or any(getattr(args, key, None) is not None for key in
                   ("multi_gpu_anima", "parallel_cfg", "parallel_batch", "text_enc_device", "vae_device"))):
        return None
    experiment = args.experimental_performance
    fp32 = getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
    ampere_plus = backend == "cuda" and capability is not None and capability >= (8, 0)
    tensor_int8 = backend == "cuda" and capability is not None and capability >= (7, 5)
    if experiment == "graph" and ampere_plus and graph_supported and not fp32:
        args.direct_full_area_cfg = True
        args.resident_denoiser_graph_mib = 512
        return "graph"
    if experiment == "graph":
        experiment = None  # Unsupported graph request falls back to the ordinary automatic profile.

    # Pure model shortcuts do not require Tensor Cores or any vendor-specific kernel.
    args.direct_full_area_cfg = args.qwen_intermediate_only = args.native_token_assembly = True
    args.native_krea_gqa = args.native_lumina_gqa = bool(flash_supported and not fp32)
    transfer_mode = not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram"))
    if transfer_mode and backend in ("cuda", "rocm", "xpu"):
        args.krea_hot_residency = backend in ("cuda", "rocm")
        budget = prefetch_budget_mib(vram_bytes)
        if stream_supported and budget and ram_bytes >= 8 * _GIB:
            args.cuda_stream = 1 if budget <= 32 or ram_bytes < 12 * _GIB else 2
            if backend == "cuda" and pin_supported and ram_bytes >= 12 * _GIB:
                args.pin_shared_memory = args.pin_quantized_weights = True
                args.pin_memory_limit_bytes = ram_bytes * (25 if ram_bytes < 24 * _GIB else 45) // 100
                args.weight_prefetch_mib = min(budget, 64) if ram_bytes < 24 * _GIB else budget
                args.reuse_prefetch_buffers = args.adaptive_prefetch = True

    if experiment in ("balanced", "packed", "compiled"):
        args.invariant_cache_mib = 16 if vram_bytes < 6 * _GIB else 32
        for name in _COMMON_EXPERIMENTS:
            setattr(args, name, True)
        args.krea_edit_prefetch = bool(args.weight_prefetch_mib)
        args.static_sigma_control = backend in ("cuda", "rocm")
        # Preserve the ordinary eager backend's dispatch, and do not select native INT8 on Pascal.
        args.shared_activation_quantization = bool(tensor_int8 and not fp32)
        args.native_shared_int8_rows = args.shared_qkv_output = bool(ampere_plus and cuda_kernels and not fp32)
        args.nunchaku_rope_cache = bool(ampere_plus and not fp32)
    if experiment == "packed":
        args.pack_int8_gate_up = args.pack_int8_qkv = bool(ampere_plus and cuda_kernels and transfer_mode and not fp32)
    if experiment == "compiled":
        args.fused_flux_residual = True
        args.fused_denoiser_pointwise = bool(triton_supported and (ampere_plus or backend == "rocm") and not fp32)
        args.native_int8_mlp_activation = bool(tensor_int8 and cuda_kernels and not fp32)
        args.fused_flux_rms_rope_assembly = args.fused_flux_attention_assembly = bool(ampere_plus and triton_supported and not fp32)
        args.segmented_int8_linear = bool(ampere_plus and cuda_kernels and triton_supported and not fp32)
    return experiment or f"auto-{backend}"


def should_stage_second(budget, charged, first_pending):
    """Never let deeper look-ahead consume the last half of the staging budget."""
    return first_pending and budget > 0 and 0 < charged <= budget // 2
