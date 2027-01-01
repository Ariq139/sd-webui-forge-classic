"""Hardware-adaptive performance policy; no CUDA imports at parse time."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy
from functools import wraps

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
    "krea_norm_weight_cache", "krea_fit_packing", "stage_fit_packing", "krea_fit_text_fusion", "vae_phase_residency",
    "resident_weight_transfers", "experimental_memory_optimizations", "anima_shared_modulation",
    "experimental_resident_stage_graphs", "experimental_staged_weight_graphs",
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
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError, ImportError, KeyError) as error:
        from backend.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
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
    properties = _probe(lambda: api.get_device_properties(device), None) if backend == "cuda" else None
    engines = getattr(properties, "async_engine_count", getattr(properties, "asyncEngineCount", None))
    copy_engines = engines if type(engines) is int and engines >= 0 else None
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
                graph_supported = graph, copy_engines=copy_engines)


def prefetch_budget_mib(vram_bytes, ram_bytes=None):
    from backend.memory.pressure.adaptive_policy import optional_transfer_capacity
    gib = vram_bytes / _GIB
    legacy = (0 if gib < 2 else 16 if gib < 3.5 else 32 if gib < 5.5 else
              64 if gib < 7.5 else 128 if gib < 11.5 else 256 if gib < 15.5 else 512)
    budget = optional_transfer_capacity(vram_bytes, legacy, host_total=ram_bytes)
    if ram_bytes is not None and ram_bytes < 24 * _GIB:
        budget = min(budget, 64 + max(0, int((ram_bytes - 12 * _GIB) // (32 * 1024**2))))
    return budget



_DEVICE_LOCAL = frozenset(("native_krea_gqa", "native_lumina_gqa", "qwen_intermediate_only"))
_SUPPRESSED = ContextVar("forge_suppressed_features", default=frozenset())
_COMPONENT = ContextVar("forge_component_performance", default=None)
_EXECUTION_DEVICE = ContextVar("forge_execution_device", default=None)
# Host registration is a process-owned resource, not a device-local flag.
_GLOBAL_FIELDS = frozenset(("pin_shared_memory", "pin_quantized_weights", "pin_memory_limit_bytes", "cuda_stream"))
_PROFILE_FIELDS = frozenset((*_BOOLEAN_FIELDS, "invariant_cache_mib", "weight_prefetch_mib",
                            "resident_denoiser_graph_mib", "pin_memory_limit_bytes", "cuda_stream"))


def _device_key(device):
    key = str(device)
    if key in ("cuda", "xpu"):
        try:
            import torch
            return f"{key}:{getattr(torch, key).current_device()}"
        except (AttributeError, RuntimeError, AssertionError) as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
    return key


@contextmanager
def component_scope(device, component, mode="single"):
    """Scope independent owners; never mutate process-wide CLI or device state."""
    if component not in ("denoiser", "text", "vae", "unknown"):
        raise ValueError("Unknown component performance scope")
    if mode not in ("single", "replica", "sharded", "unknown"):
        raise ValueError("Unknown execution mode")
    token = _COMPONENT.set((_device_key(device), component, mode))
    try:
        yield
    finally:
        _COMPONENT.reset(token)


@contextmanager
def execution_component_scope(device, component, mode="single"):
    """Select the execution device as well as its logical performance profile."""
    from contextlib import nullcontext
    import torch
    target = torch.device(device) if device is not None else None
    cuda_scope = torch.cuda.device(target) if target is not None and target.type == "cuda" else nullcontext()
    with cuda_scope, component_scope(target, component, mode):
        # Single-device native callers already established the CUDA device.
        # Distributed and sharded consumers still check their actual device.
        from backend.args import args
        local = (target if target is not None and target.type == "cuda"
                 and mode == "single" and not distributed_execution(args) else None)
        token = _EXECUTION_DEVICE.set(local)
        try:
            yield
        finally:
            _EXECUTION_DEVICE.reset(token)


def current_execution_device():
    return _EXECUTION_DEVICE.get()


def current_component():
    return _COMPONENT.get()


def denoiser_distribution_requested(args):
    return any(getattr(args, key, None) is not None for key in
               ("multi_gpu_devices", "parallel_cfg", "parallel_batch"))


def single_component_execution(args):
    scope = current_component()
    return scope[2] == "single" if scope is not None else not distributed_execution(args)


def component_profile(args, device, component):
    policy = getattr(args, "performance_devices", {}).get(_device_key(device), {})
    return policy.get("components", {}).get(component, {})


def patcher_execution_mode(patcher, *, preparing=False):
    root = getattr(patcher, "model", None)
    diffusion = getattr(root, "diffusion_model", None)
    if getattr(diffusion, "_multi_gpu_shard_devices", None) or getattr(root, "_multi_gpu_shard", None):
        return "sharded"
    if getattr(patcher, "_experimental_cfg_replica", None):
        return "replica"
    if hasattr(patcher, "shard_devices") and not getattr(root, "_forge_auto_single_fallback", None):
        return "sharded"
    if preparing:
        from backend.args import args
        if (denoiser_distribution_requested(args)
                and getattr(diffusion, "_forge_auto_multi_gpu_mode", None) != "single"):
            return "unknown"
    return "single"



@contextmanager
def suppress_features(names):
    token = _SUPPRESSED.set(_SUPPRESSED.get() | frozenset(names))
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


def feature_value(args, name, default=False):
    if name in _SUPPRESSED.get():
        return default
    scope = current_component()
    if scope is None or name not in _PROFILE_FIELDS or name in _GLOBAL_FIELDS:
        return getattr(args, name, default)
    device, component, mode = scope
    if mode != "single":
        return device_feature_enabled(args, name, device) if name in _DEVICE_LOCAL else default
    policy = component_profile(args, device, component)
    if not distributed_execution(args) and (component == "denoiser" or
            (not policy and device != "cpu")):
        # Preserve normal single-device callers that temporarily adjust flags.
        return getattr(args, name, default)
    return policy.get(name, default)


def distributed_execution(args):
    return any(getattr(args, key, None) is not None for key in
               ("multi_gpu_devices", "parallel_cfg", "parallel_batch", "text_enc_device", "vae_device"))


def device_feature_enabled(args, name, device):
    if name not in _DEVICE_LOCAL or name in _SUPPRESSED.get():
        return False
    policies = getattr(args, "performance_devices", {})
    key = _device_key(device)
    policy = policies.get(key)
    if policy is not None:
        scope = current_component()
        if scope is not None:
            return policy.get("components", {}).get(scope[1], {}).get(name, policy.get(name, False))
        return policy.get(name, False)
    # The CPU intermediate-layer shortcut owns no CUDA buffers.
    scope = current_component()
    if key == "cpu" and name == "qwen_intermediate_only" and scope is not None and scope[1:] == ("text", "single"):
        return bool(getattr(args, name, False))
    if scope is not None and scope[2] != "single":
        return False
    return (not distributed_execution(args)
            and (not policies or name == "qwen_intermediate_only" and key == "cpu")
            and bool(getattr(args, name, False)))


def device_stream_count(args, device, default=0):
    if "cuda_stream" in _SUPPRESSED.get():
        return 0
    policies = getattr(args, "performance_devices", {})
    return policies.get(_device_key(device), {}).get("streams", 0) if policies else default


def _local_policy(args, hw):
    backend = hw["backend"]
    supported = backend in ("cuda", "rocm", "xpu", "mps") and hw["gpu_count"] > 0
    fp32 = getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
    flash = supported and hw.get("flash_supported", False) and not fp32
    budget = prefetch_budget_mib(hw["vram_bytes"], hw["ram_bytes"])
    transfer = not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram"))
    streams = 0
    if (supported and transfer and backend in ("cuda", "rocm", "xpu")
            and hw.get("stream_supported", False) and budget and hw["ram_bytes"] >= 8 * _GIB):
        from backend.memory.transfer.prefetch_lookahead_policy import configured_stream_count
        streams = configured_stream_count(budget, hw["ram_bytes"], hw.get("copy_engines"))
    return {"backend": backend, "capability": hw["capability"], "streams": streams,
            "native_krea_gqa": bool(flash), "native_lumina_gqa": bool(flash),
            "qwen_intermediate_only": supported}


def _configure_device(args, *, backend, capability, vram_bytes, ram_bytes, gpu_count,
                      stream_supported=False, pin_supported=False, flash_supported=False,
                      cuda_kernels=False, triton_supported=False, graph_supported=False,
                      copy_engines=None):
    """Build a complete single-owner policy without publishing global state."""
    initialize_performance_fields(args)
    if (args.disable_auto_performance or backend not in ("cuda", "rocm", "xpu", "mps")
            or gpu_count < 1 or getattr(args, "cpu", False) or getattr(args, "deterministic", False)):
        return None
    experimental = bool(args.experimental_performance)
    fp32 = getattr(args, "force_fp32", False) or getattr(args, "fp32_unet", False)
    ampere_plus = backend == "cuda" and capability is not None and capability >= (8, 0)
    tensor_int8 = backend == "cuda" and capability is not None and capability >= (7, 5)
    hw = dict(backend=backend, capability=capability, vram_bytes=vram_bytes, ram_bytes=ram_bytes,
              gpu_count=gpu_count, stream_supported=stream_supported, flash_supported=flash_supported,
              copy_engines=copy_engines)
    local = _local_policy(args, hw)
    args.cuda_stream = local["streams"] or None
    for name in _DEVICE_LOCAL:
        setattr(args, name, local[name])

    # Memory safeguards are independent of speculative acceleration.
    args.memory_safeguards = backend == "cuda" and not fp32
    args.direct_full_area_cfg = args.native_token_assembly = True
    # NumPy's output-directed conversion preserves the existing multiply
    # and truncate semantics without a full float32 image scratch array.
    args.fast_image_postprocess = args.memory_safeguards
    transfer_mode = not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram"))
    if transfer_mode and backend in ("cuda", "rocm", "xpu"):
        args.adaptive_weight_residency = backend in ("cuda", "rocm")
        budget = prefetch_budget_mib(vram_bytes, ram_bytes)
        if local["streams"] and backend == "cuda" and pin_supported and ram_bytes >= 12 * _GIB:
            args.pin_shared_memory = args.pin_quantized_weights = True
            args.pin_memory_limit_bytes = ram_bytes * (25 if ram_bytes < 24 * _GIB else 45) // 100
            args.weight_prefetch_mib = budget
            args.reuse_prefetch_buffers = args.adaptive_prefetch = True

    # Do not automatically promote to other device classes based on a
    # stability report for native Krea/Anima on Ampere. Compilation and
    # broad umbrella experiments remain separate from the default policy.
    established = ampere_plus and not fp32
    from backend.compute_capacity import scaled_compute_capacity
    if established or experimental:
        baseline = 16 if vram_bytes < 6 * _GIB else 32
        args.invariant_cache_mib = scaled_compute_capacity(vram_bytes, baseline * 1024**2) // 1024**2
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
        args.experimental_resident_stage_graphs = args.krea_txt2img_partial_graph
        args.experimental_staged_weight_graphs = bool(args.experimental_resident_stage_graphs and transfer_mode)
        args.krea_reference_preparation = bool(ampere_plus and transfer_mode and not fp32)
        args.krea_streamed_int8 = bool(ampere_plus and cuda_kernels and transfer_mode and not fp32)
        args.krea_final_image_queries = bool(ampere_plus and not fp32)
        args.wan_decoder_residency = args.wan_single_frame_conv2d = bool(ampere_plus and transfer_mode and not fp32)
        args.vae_host_tile_transfer = bool(ampere_plus and transfer_mode and not fp32)
        args.krea_norm_weight_cache = bool(ampere_plus and transfer_mode and not fp32)
        args.stage_fit_packing = args.krea_fit_packing = args.krea_fit_text_fusion = bool(ampere_plus and transfer_mode and not fp32)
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
        args.resident_denoiser_graph_mib = (scaled_compute_capacity(vram_bytes, 512 * 1024**2) // 1024**2
                                            if ampere_plus and graph_supported and not fp32 else 0)
    return "experimental" if experimental else f"auto-{backend}"



def configure_performance(args, *, backend, capability, vram_bytes, ram_bytes, gpu_count,
                          stream_supported=False, pin_supported=False, flash_supported=False,
                          cuda_kernels=False, triton_supported=False, graph_supported=False,
                          device_key=None, additional_devices=None, copy_engines=None):
    """Publish independent component/device profiles; keep legacy global flags safe."""
    initialize_performance_fields(args)
    primary_hw = dict(backend=backend, capability=capability, vram_bytes=vram_bytes,
                      ram_bytes=ram_bytes, gpu_count=gpu_count, stream_supported=stream_supported,
                      pin_supported=pin_supported, flash_supported=flash_supported,
                      cuda_kernels=cuda_kernels, triton_supported=triton_supported,
                      graph_supported=graph_supported, copy_engines=copy_engines)
    primary = copy(args)
    mode = _configure_device(primary, **primary_hw)
    if mode is None:
        return None

    def policy(hw):
        profiles = {}
        for component, fp32_flag in (("denoiser", "fp32_unet"), ("text", "fp32_text_enc"), ("vae", "fp32_vae")):
            candidate = copy(args)
            candidate.fp32_unet = bool(getattr(args, fp32_flag, False))
            _configure_device(candidate, **hw)
            profiles[component] = {name: getattr(candidate, name, False) for name in _PROFILE_FIELDS}
        local = _local_policy(args, hw)
        return dict(local, components=profiles)

    if device_key is not None:
        args.performance_devices[device_key] = policy(primary_hw)
    for key, device_hw in (additional_devices or {}).items():
        args.performance_devices[key] = policy(device_hw)
    args.cuda_stream = max([primary.cuda_stream or 0,
                           *(p["streams"] for p in args.performance_devices.values())]) or None
    for name in _DEVICE_LOCAL:
        setattr(args, name, getattr(primary, name))
    if distributed_execution(args):
        # Legacy/unscoped paths and process-owned pins remain conservative.
        # Audited independent calls consume their complete local profile.
        if denoiser_distribution_requested(args):
            return "experimental-distributed" if args.experimental_performance else "auto-distributed"
        return "experimental-component" if args.experimental_performance else "auto-component"
    for name in _PROFILE_FIELDS - {"cuda_stream"}:
        setattr(args, name, getattr(primary, name))
    return mode


def should_stage_second(budget, charged, first_pending):
    """Never let deeper look-ahead consume the last half of the staging budget."""
    return first_pending and budget > 0 and 0 < charged <= budget // 2


# Native execution boundaries


@contextmanager
def sampling_request_scope(patcher):
    """Own model-revision-dependent caches for one processing sample pass."""
    from backend.args import args
    from backend.sampling.krea_cache import sampling_krea_cache_scope
    from backend.sampling.invariant_cache import sampling_invariant_scope

    model = getattr(patcher, "model", None)
    namespace = (id(model), id(patcher), getattr(patcher, "patches_uuid", None))
    position_embedder = getattr(getattr(model, "diffusion_model", None), "pe_embedder", None)
    mode = patcher_execution_mode(patcher, preparing=True)
    with component_scope(getattr(patcher, "load_device", None), "denoiser", mode):
        invariant_bytes = feature_value(args, "invariant_cache_mib", 0) * 1024 * 1024
        adaptive_adapters = bool(invariant_bytes and feature_value(args, "activation_space_lora")
                                 and (getattr(patcher, "patches", None) or getattr(patcher, "weight_wrapper_patches", None)))
        adapter_reserve = invariant_bytes // 2 if adaptive_adapters else 0
        with sampling_krea_cache_scope(namespace, position_embedder=position_embedder), sampling_invariant_scope(
                invariant_bytes, adapter_reserve=adapter_reserve, adaptive_adapters=adaptive_adapters):
            yield


@contextmanager
def sampling_execution_scope(patcher):
    """Own graph, transfer and residency scopes for one sampler invocation."""
    from backend.resident_denoiser_graph import sampling_graph_scope
    from backend.runtime_residency import sampling_residency_scope
    from backend.prefetch_runtime import sampling_prefetch_scope

    scope = (execution_component_scope(patcher.load_device, "denoiser", patcher_execution_mode(patcher))
             if patcher is not None else nullcontext())
    with scope, sampling_graph_scope(), sampling_prefetch_scope(), sampling_residency_scope():
        yield


def denoiser_forward_scope(function):
    @wraps(function)
    def run(self, x, *args, **kwargs):
        outer = current_component()
        mode = ("sharded" if getattr(self.diffusion_model, "_multi_gpu_shard_devices", None) else
                "replica" if outer is not None and outer[2] == "replica" else "single")
        with execution_component_scope(x.device, "denoiser", mode):
            from backend.batch_admission import native_forward_batch_guard
            with native_forward_batch_guard(self, x, mode=mode):
                return function(self, x, *args, **kwargs)
    return run


def sampling_prepare_scope(function):
    @wraps(function)
    def run(unet, x, *args, **kwargs):
        with execution_component_scope(unet.load_device, "denoiser", patcher_execution_mode(unet, preparing=True)):
            return function(unet, x, *args, **kwargs)
    return run


def sampling_step_scope(function):
    @wraps(function)
    def run(self, denoiser_params, *args, **kwargs):
        patcher = self.inner_model.inner_model.forge_objects.unet
        with execution_component_scope(denoiser_params.x.device, "denoiser", patcher_execution_mode(patcher)):
            return function(self, denoiser_params, *args, **kwargs)
    return run


def placement_component_scope(function):
    @wraps(function)
    def run(loaded, *args, **kwargs):
        from backend.vae_phase_policy import phase_kind
        patcher = loaded.model
        root = patcher.model
        kind = phase_kind(root)
        if kind == "denoiser":
            component = "denoiser"
            outer = current_component()
            mode = ("replica" if outer is not None and outer[2] == "replica"
                    else patcher_execution_mode(patcher, preparing=True))
        elif kind == "auxiliary":
            component = "text" if type(root).__name__ == "JointTextEncoder" else "vae"
            mode = "single"
        else:
            from backend.args import args as forge_args
            if not distributed_execution(forge_args):
                return function(loaded, *args, **kwargs)
            component, mode = "unknown", "unknown"
        with execution_component_scope(loaded.device, component, mode):
            return function(loaded, *args, **kwargs)
    return run
