"""Hardware-adaptive performance policy; no CUDA imports at parse time."""
from contextlib import contextmanager
from contextvars import ContextVar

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
    "adaptive_weight_residency", "krea_edit_prefetch", "remaining_experiments", "memory_safeguards",
    "krea_text_pairs", "krea_text_weight_only_triton", "krea_text_int8_activations",
    "krea_txt2img_bounded_swiglu", "krea_txt2img_partial_graph", "krea_txt2img_modulation_cache",
    "krea_reference_preparation", "krea_streamed_int8", "krea_final_image_queries",
    "wan_decoder_residency", "wan_single_frame_conv2d", "vae_host_tile_transfer",
    "krea_norm_weight_cache", "krea_fit_packing", "krea_fit_text_fusion", "vae_phase_residency",
    "resident_weight_transfers", "experimental_memory_optimizations", "anima_shared_modulation",
)
# Established non-JIT shortcuts. Promote on the NVIDIA Ampere+ class
# used for the Krea/Anima stability report; retain native workload guards.
_GUARDED_SHORTCUTS = (
    "activation_space_lora", "krea_reference_cache",
    "assembled_condition_cache", "conditioning_reconstruction_cache",
    "qwen_batched_prompts", "target_only_output_head", "vae_direct_pixels",
)
_COMMON_EXPERIMENTS = (
    "flux_reference_cache", "fast_image_postprocess", "remaining_experiments",
)


def initialize_performance_fields(args):
    for name in _BOOLEAN_FIELDS:
        setattr(args, name, False)
    args.invariant_cache_mib = args.weight_prefetch_mib = args.resident_denoiser_graph_mib = 0
    args.pin_memory_limit_bytes = 0
    args.performance_devices = {}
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
                gpu_count = count, stream_supported=streams, pin_supported=pin,
                flash_supported = flash, cuda_kernels=native_cuda, triton_supported=triton,
                graph_supported = graph)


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


_DEVICE_LOCAL = frozenset(("native_krea_gqa", "native_lumina_gqa", "qwen_intermediate_only"))
_SUPPRESSED = ContextVar("forge_suppressed_features", default=frozenset())


@contextmanager
def suppress_features(names):
    token = _SUPPRESSED.set(_SUPPRESSED.get() | frozenset(names))
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


def feature_value(args, name, default=False):
    return default if name in _SUPPRESSED.get() else getattr(args, name, default)


def distributed_execution(args):
    return any(getattr(args, key, None) is not None for key in
               ("multi_gpu_devices", "parallel_cfg", "parallel_batch", "text_enc_device", "vae_device"))


def device_feature_enabled(args, name, device):
    if name not in _DEVICE_LOCAL or name in _SUPPRESSED.get():
        return False
    policies = getattr(args, "performance_devices", {})
    policy = policies.get(str(device))
    if policy is not None:
        return policy.get(name, False)
    # Preserve CPU text-encoder shortcuts for an ordinary single-device job.
    return not distributed_execution(args) and (not policies or name == "qwen_intermediate_only" and str(device) == "cpu") and feature_value(args, name)


def device_stream_count(args, device, default=0):
    if "cuda_stream" in _SUPPRESSED.get():
        return 0
    policies = getattr(args, "performance_devices", {})
    return policies.get(str(device), {}).get("streams", 0) if policies else default


def _local_policy(args, hw):
    backend = hw["backend"]
    supported = backend in ("cuda", "rocm", "xpu", "mps") and hw["gpu_count"] > 0
    fp32 = getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
    flash = supported and hw.get("flash_supported", False) and not fp32
    budget = prefetch_budget_mib(hw["vram_bytes"])
    transfer = not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram"))
    streams = 0
    if (supported and transfer and backend in ("cuda", "rocm", "xpu")
            and hw.get("stream_supported", False) and budget and hw["ram_bytes"] >= 8 * _GIB):
        streams = 1 if budget <= 32 or hw["ram_bytes"] < 12 * _GIB else 2
    return {"backend": backend, "capability": hw["capability"], "streams": streams,
            "native_krea_gqa": bool(flash), "native_lumina_gqa": bool(flash),
            "qwen_intermediate_only": supported}


def configure_performance(args, *, backend, capability, vram_bytes, ram_bytes, gpu_count,
                          stream_supported = False, pin_supported=False, flash_supported=False,
                          cuda_kernels = False, triton_supported=False, graph_supported=False,
                          device_key = None, additional_devices=None):
    """Select one automatic or experimental policy, with local device capabilities."""
    initialize_performance_fields(args)
    if (args.disable_auto_performance or backend not in ("cuda", "rocm", "xpu", "mps")
            or gpu_count < 1 or getattr(args, "cpu", False) or getattr(args, "deterministic", False)):
        return None
    experimental = bool(args.experimental_performance)
    fp32 = getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
    ampere_plus = backend == "cuda" and capability is not None and capability >= (8, 0)
    tensor_int8 = backend == "cuda" and capability is not None and capability >= (7, 5)
    hw = dict(backend=backend, capability=capability, vram_bytes=vram_bytes, ram_bytes=ram_bytes,
              gpu_count = gpu_count, stream_supported=stream_supported, flash_supported=flash_supported)
    local = _local_policy(args, hw)
    if device_key is not None:
        args.performance_devices[device_key] = local
    for key, device_hw in (additional_devices or {}).items():
        args.performance_devices[key] = _local_policy(args, device_hw)
    # Keep a conservative maximum for existing scratch-buffer accounting.
    args.cuda_stream = max([local["streams"], *(p["streams"] for p in args.performance_devices.values())]) or None
    for name in _DEVICE_LOCAL:
        setattr(args, name, local[name])
    if distributed_execution(args):
        # Model-wide caches, packing, prefetch and graph ownership are not yet
        # validated across shards/replicas. Only device-local paths are admitted.
        return "experimental-distributed" if experimental else "auto-distributed"

    # Memory safeguards are independent of speculative acceleration.
    args.memory_safeguards = backend == "cuda" and not fp32
    args.direct_full_area_cfg = args.native_token_assembly = True
    # NumPy's output-directed conversion preserves the existing multiply
    # and truncate semantics without a full float32 image scratch array.
    args.fast_image_postprocess = args.memory_safeguards
    transfer_mode = not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram"))
    if transfer_mode and backend in ("cuda", "rocm", "xpu"):
        args.adaptive_weight_residency = backend in ("cuda", "rocm")
        budget = prefetch_budget_mib(vram_bytes)
        if local["streams"] and backend == "cuda" and pin_supported and ram_bytes >= 12 * _GIB:
            args.pin_shared_memory = args.pin_quantized_weights = True
            args.pin_memory_limit_bytes = ram_bytes * (25 if ram_bytes < 24 * _GIB else 45) // 100
            args.weight_prefetch_mib = min(budget, 64) if ram_bytes < 24 * _GIB else budget
            args.reuse_prefetch_buffers = args.adaptive_prefetch = True

    # Do not automatically promote to other device classes based on a
    # stability report for native Krea/Anima on Ampere. Compilation and
    # broad umbrella experiments remain separate from the default policy.
    established = ampere_plus and not fp32
    if established or experimental:
        args.invariant_cache_mib = 16 if vram_bytes < 6 * _GIB else 32
        for name in _GUARDED_SHORTCUTS:
            setattr(args, name, True)
        args.krea_edit_prefetch = bool(args.weight_prefetch_mib)
        args.static_sigma_control = backend in ("cuda", "rocm")
        args.shared_activation_quantization = bool(tensor_int8 and not fp32)
        args.native_shared_int8_rows = args.shared_qkv_output = bool(ampere_plus and cuda_kernels and not fp32)
        args.pack_int8_gate_up = args.pack_int8_qkv = bool(ampere_plus and cuda_kernels and transfer_mode and not fp32)
        args.native_int8_mlp_activation = bool(tensor_int8 and cuda_kernels and not fp32)
        args.anima_shared_modulation = bool(ampere_plus and not fp32)

    if experimental:
        for name in _COMMON_EXPERIMENTS:
            setattr(args, name, True)
        # One experimental switch. Prefer quality-preserving text paths;
        # do not automatically quantize encoder activations.
        args.krea_text_pairs = args.krea_txt2img_modulation_cache = bool(ampere_plus and not fp32)
        args.krea_text_weight_only_triton = bool(ampere_plus and triton_supported and not fp32)
        args.krea_txt2img_bounded_swiglu = bool(ampere_plus and cuda_kernels and not fp32)
        args.krea_txt2img_partial_graph = bool(ampere_plus and graph_supported and not fp32)
        args.krea_reference_preparation = bool(ampere_plus and transfer_mode and not fp32)
        args.krea_streamed_int8 = bool(ampere_plus and cuda_kernels and transfer_mode and not fp32)
        args.krea_final_image_queries = bool(ampere_plus and not fp32)
        args.wan_decoder_residency = args.wan_single_frame_conv2d = bool(ampere_plus and transfer_mode and not fp32)
        args.vae_host_tile_transfer = bool(ampere_plus and transfer_mode and not fp32)
        args.krea_norm_weight_cache = bool(ampere_plus and transfer_mode and not fp32)
        args.krea_fit_packing = args.krea_fit_text_fusion = bool(ampere_plus and transfer_mode and not fp32)
        args.vae_phase_residency = bool(ampere_plus and transfer_mode and not fp32)
        args.resident_weight_transfers = bool(ampere_plus and transfer_mode and not fp32)
        # Comfy-inspired memory and graph work uses the same opt-in as the
        # other new experiments; no second launch switch is required.
        args.experimental_memory_optimizations = args.resident_weight_transfers
        args.nunchaku_rope_cache = bool(ampere_plus and not fp32)
        args.fused_flux_residual = True
        args.fused_denoiser_pointwise = bool(triton_supported and (ampere_plus or backend == "rocm") and not fp32)
        args.fused_flux_rms_rope_assembly = args.fused_flux_attention_assembly = bool(ampere_plus and triton_supported and not fp32)
        args.flux_fused_qk_rope = bool((cuda_kernels or triton_supported) and backend in ("cuda", "rocm") and not fp32)
        args.segmented_int8_linear = bool(ampere_plus and cuda_kernels and triton_supported and not fp32)
        # Actual graph admission requires a resident native CFG1 model. Its
        # forward temporarily suppresses incompatible paths without mutating args.
        args.resident_denoiser_graph_mib = 512 if ampere_plus and graph_supported and not fp32 else 0
    return "experimental" if experimental else f"auto-{backend}"


def should_stage_second(budget, charged, first_pending):
    """Never let deeper look-ahead consume the last half of the staging budget."""
    return first_pending and budget > 0 and 0 < charged <= budget // 2
