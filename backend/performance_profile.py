"""Consolidated single-GPU performance policy; no CUDA imports at parse time."""

_GIB = 1024 ** 3

# Keep backend field names stable, but do not expose a flag for every fast path.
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
_EXPERIMENTS = (
    "shared_activation_quantization", "native_shared_int8_rows", "shared_qkv_output",
    "activation_space_lora", "krea_reference_cache", "flux_reference_cache",
    "nunchaku_rope_cache", "assembled_condition_cache", "conditioning_reconstruction_cache",
    "static_sigma_control", "qwen_batched_prompts", "target_only_output_head",
    "vae_direct_pixels", "fast_image_postprocess", "krea_edit_prefetch",
)


def initialize_performance_fields(args):
    for name in _BOOLEAN_FIELDS:
        setattr(args, name, False)
    args.invariant_cache_mib = args.weight_prefetch_mib = args.resident_denoiser_graph_mib = 0
    args.cuda_stream = None
    args.cuda_malloc = args.cuda_allocator == "async"
    args.expandable_segments = args.cuda_allocator == "expandable"
    return args


def configure_performance(args, *, capability, vram_bytes, ram_bytes, gpu_count, nvidia):
    """Select a narrow hardware profile before stream and pin globals initialize."""
    initialize_performance_fields(args)
    if (args.disable_auto_performance or not nvidia or gpu_count != 1
            or capability != (8, 6) or getattr(args, "cpu", False)
            or getattr(args, "gpu_only", False) or getattr(args, "highvram", False)
            or getattr(args, "novram", False) or getattr(args, "deterministic", False)
            or getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
            or any(getattr(args, key, None) is not None
                   for key in ("multi_gpu_anima", "parallel_cfg", "parallel_batch"))):
        return None
    experiment = args.experimental_performance
    if experiment is None and not (6 * _GIB <= vram_bytes <= 12 * _GIB and ram_bytes >= 24 * _GIB):
        return None
    if experiment == "graph":
        args.direct_full_area_cfg = True
        args.resident_denoiser_graph_mib = 512
        return "graph"
    # Pinned transfers need enough physical host RAM. Runtime pin limits still apply.
    if ram_bytes >= 24 * _GIB:
        args.cuda_stream = 2
        args.pin_shared_memory = True
        args.pin_quantized_weights = True
        args.weight_prefetch_mib = 128
        args.reuse_prefetch_buffers = True
        args.adaptive_prefetch = True
        args.krea_hot_residency = True
    args.native_krea_gqa = args.native_lumina_gqa = True
    args.direct_full_area_cfg = args.qwen_intermediate_only = True
    args.native_token_assembly = True
    if experiment in ("balanced", "compiled", "packed"):
        args.invariant_cache_mib = 32
        for name in _EXPERIMENTS:
            setattr(args, name, True)
    if experiment == "packed":
        # Coalesced groups register their entire backing storage once.
        args.pack_int8_gate_up = args.pack_int8_qkv = True
    if experiment == "compiled":
        args.fused_denoiser_pointwise = args.native_int8_mlp_activation = True
        args.fused_flux_rms_rope_assembly = args.fused_flux_residual = True
        args.fused_flux_attention_assembly = args.segmented_int8_linear = True
    return experiment or "auto-sm86"


def should_stage_second(budget, charged, first_pending):
    """Never let deeper look-ahead consume the last half of the staging budget."""
    return first_pending and budget > 0 and 0 < charged <= budget // 2
