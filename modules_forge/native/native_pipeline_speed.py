import importlib.util
import json
import logging
import os
import threading
from collections import OrderedDict
from functools import wraps

import torch

from modules_forge import native_runtime


ATTENTION_BACKEND_CHOICES = ("automatic", "native", "sage", "flash")
OFFLOAD_CHOICES = ("none", "model", "group", "sequential")


def require_dependency(name, feature):
    if importlib.util.find_spec(name) is None:
        raise RuntimeError(f"{feature} requires optional dependency '{name}' in the WebUI environment.")


def native_quantization_kwargs(model_path, mode, dtype, device, offload, denoisers):
    """Apply only explicit quantization; do not silently dequantize or download weights."""
    from modules_forge.native.native_recipes import QUANTIZATION_MODES

    if mode not in QUANTIZATION_MODES:
        raise ValueError("Unknown native quantization mode.")
    prequantized = []
    for name in (*denoisers, "text_encoder"):
        path = os.path.join(model_path, name, "config.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as file:
                quant = json.load(file).get("quantization_config") or {}
            if quant:
                prequantized.append(name)
                method = str(quant.get("quant_method", "")).lower()
                if "bitsandbytes" in method or quant.get("load_in_4bit") or quant.get("load_in_8bit"):
                    require_dependency("bitsandbytes", "Prequantized native checkpoint")
    if mode == "Checkpoint":
        return {"device_map": "cpu"} if prequantized and (device.type != "cuda" or offload != "none") else {}
    if prequantized:
        raise ValueError("Checkpoint already contains quantized components; select Checkpoint mode.")
    if device.type != "cuda" or offload not in ("model", "none"):
        raise ValueError("Experimental on-load NF4 requires CUDA and model or none offload. Prefer a prequantized checkpoint on low VRAM.")
    require_dependency("bitsandbytes", "NF4 quantization")
    require_dependency("accelerate", "NF4 quantization")
    from diffusers import BitsAndBytesConfig, PipelineQuantizationConfig

    options = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    mapping = {name: BitsAndBytesConfig(**options) for name in denoisers}
    if mode.endswith("text encoder"):
        from transformers import BitsAndBytesConfig as TextBitsAndBytesConfig
        mapping["text_encoder"] = TextBitsAndBytesConfig(**options)
    kwargs = {"quantization_config": PipelineQuantizationConfig(quant_mapping=mapping)}
    if offload != "none":
        kwargs["device_map"] = "cpu"
    return kwargs


def load_native_pipeline(pipeline_class, model_path: str, pipeline_kwargs: dict, dtype: torch.dtype, logger: logging.Logger, label: str):
    # The model selector accepts complete local pipeline directories only.
    # Missing weights must never trigger an implicit Hub download.
    pipe = pipeline_class.from_pretrained(model_path, **dict(pipeline_kwargs, local_files_only=True))
    if pipeline_kwargs.get("device_map") == "cpu":
        native_runtime.verify_cpu_loading(pipe)
        # 0.39.0 uses a device-type string for explicit CPU placement.
        # Remove that marker only after verifying no weights are on CUDA/meta.
        if pipe.hf_device_map == "cpu":
            pipe.hf_device_map = None
        elif pipe.hf_device_map is not None:
            raise RuntimeError("Unexpected native CPU device map; refusing to stack offload hooks.")
    return pipe


def resolve_vae_tiling_mode(auto: bool, force: bool) -> str:
    return "automatic" if auto else "enabled" if force else "disabled"


def _auto_tile_vae(device: torch.device, width: int, height: int, frames: int) -> bool:
    width, height, frames = int(width or 0), int(height or 0), int(frames or 1)
    if frames > 1:
        from backend.memory.pressure.video_budget import GIB, available_host_bytes, video_tiling_needed, video_retry
        if video_retry.get():
            return True
        if device.type == "cuda":
            from backend.memory.pressure.physical_vram import sample_cuda_memory
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            try:
                free = sample_cuda_memory(device).available
            except (RuntimeError, AttributeError, KeyError) as error:
                if fatal_cuda_error(error):
                    raise
                return True
            # Preserve the established conservative low-VRAM admission until
            # an audited LTX decoder activation estimator is available.
            if free < 8 * GIB or ((width > 768 or height > 512) and free < 12 * GIB):
                return True
        else:
            free, _ = available_host_bytes()
        return video_tiling_needed(width, height, frames, free)
    if device.type != "cuda":
        return width > 1024 or height > 1024

    try:
        free_memory, _ = torch.cuda.mem_get_info(device)
    except (RuntimeError, AttributeError):
        return True

    eight_gb = 8 * 1024**3
    twelve_gb = 12 * 1024**3
    if free_memory < eight_gb:
        return True
    return (width > 1024 or height > 1024) and free_memory < twelve_gb


def configure_vae_tiling(vae, mode: str, device: torch.device, width: int, height: int, frames: int = 1) -> bool:
    if not vae or not hasattr(vae, "enable_tiling"):
        return False

    enabled = mode == "enabled" or (mode == "automatic" and _auto_tile_vae(device, width, height, frames))
    method = "enable_tiling" if enabled else "disable_tiling"
    getattr(vae, method)()
    return enabled


def _attention_components(pipe):
    return [
        component
        for component in (getattr(pipe, "transformer", None), getattr(pipe, "unconditional_transformer", None))
        if component is not None and hasattr(component, "set_attention_backend")
    ]


def configure_attention(pipe, requested: str, device: torch.device, logger: logging.Logger) -> str:
    requested = str(requested or "automatic").strip().lower()
    candidates = ("sage", "flash", "native") if requested == "automatic" and device.type == "cuda" else ("native",) if requested == "automatic" else (requested,)
    if requested not in ATTENTION_BACKEND_CHOICES:
        candidates = ("native",)

    components = _attention_components(pipe)
    for backend in candidates:
        try:
            for component in components:
                component.set_attention_backend(backend)
            if components:
                logger.info("Native pipeline attention backend: %s", backend)
            return backend
        except Exception:
            logger.debug("Attention backend %s is unavailable", backend, exc_info=True)

    if requested != "native":
        for component in components:
            component.set_attention_backend("native")
    return "native"


def _enable_group_offload(pipe, device: torch.device):
    # Diffusers 0.39.0 requires a single block when transfer streams are enabled.
    extra = {}
    use_stream = True
    # Diffusers 0.39.0 supports demand-pinned group sources rather than
    # retaining pinned copies of every model tensor on a pressured host.
    from modules_forge.native.native_host_memory import experimental_host_memory
    if experimental_host_memory():
        import diffusers
        from backend import memory_management as mm
        pressure = mm.host_pressure_level(force=True)
        if pressure >= 2:
            # Critical pressure: no speculative pinned copy or transfer stream.
            use_stream = False
        elif diffusers.__version__ == "0.39.0" and pressure:
            extra["low_cpu_mem_usage"] = True
    pipe.enable_group_offload(
        onload_device = device,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group = 1,
        non_blocking = use_stream,
        use_stream = use_stream,
        **extra,
    )


def configure_offload(pipe, device: torch.device, offload: str, logger: logging.Logger) -> str:
    if device.type != "cuda" or offload == "none":
        pipe.to(device)
        return "none"

    if offload == "group":
        if not hasattr(pipe, "enable_group_offload"):
            logger.warning("Group offload is unavailable; falling back to sequential offload")
            offload = "sequential"
        else:
            # Failed setup can leave partially installed hooks. Do not stack
            # another offload policy or silently load the pipeline to CUDA.
            _enable_group_offload(pipe, device)
            return "group"

    if offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
        return "sequential"
    if offload == "model":
        pipe.enable_model_cpu_offload(device=device)
        return "model"

    raise ValueError(f"Unsupported native offload mode: {offload}")


def _static_graph_eligible(module, device):
    # Inductor, not Forge's ModelPatcher graph owner, captures this native
    # resident module. Never capture Accelerate hooks or quantized wrappers.
    if (not type(module).__module__.startswith("diffusers.models.transformers.")
            or module.training or getattr(module, "is_quantized", False)
            or getattr(module, "hf_quantizer", None) is not None
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(device) < (7, 0)):
        return False
    return (all(type(p) is torch.nn.Parameter and p.device == device and p.is_floating_point()
                for p in module.parameters())
            and all(not getattr(m, "_hf_hook", None) and not m._forward_hooks
                    and not m._forward_pre_hooks for m in module.modules()))


def compile_denoisers(pipe, enabled: bool, device: torch.device, offload: str, logger: logging.Logger, *, graph_geometry=None) -> bool:
    if not enabled:
        return False
    if device.type != "cuda" or offload != "none" or not hasattr(torch, "compile"):
        logger.warning("Denoiser compilation requires CUDA and CPU offload set to none; disabled for this run")
        return False

    for name in ("transformer", "unconditional_transformer"):
        module = getattr(pipe, name, None)
        if module is None or getattr(module, "_forge_native_compiled", False):
            continue
        static = graph_geometry is not None and _static_graph_eligible(module, device)
        mode = "reduce-overhead" if static else "max-autotune"
        # This opt-in path allows Inductor to decline unsupported CUDA graphs;
        # it does not replace or bypass the existing eager/offload owner.
        compiled = torch.compile(module, mode=mode, dynamic=not static)
        pipe._forge_compile_mode = mode
        compiled._forge_native_compiled = True
        setattr(pipe, name, compiled)
    logger.info("Native pipeline denoiser compilation enabled; the first generation will compile the graph")
    return True


def configure_pipeline(pipe, device: torch.device, offload: str, attention: str, compile_enabled: bool, logger: logging.Logger, *, graph_geometry=None):
    backend = configure_attention(pipe, attention, device, logger)
    actual_offload = configure_offload(pipe, device, offload, logger)
    if getattr(pipe, "unconditional_transformer", None) is not None:
        # Ideogram alternates denoisers and accesses encoder submodules
        # directly; the generic linear/sequential hooks are insufficient.
        import diffusers
        if actual_offload in ("model", "sequential") and diffusers.__version__ != "0.39.0":
            raise RuntimeError("Ideogram offload adapters require Diffusers 0.39.0.")
        if actual_offload == "model":
            native_runtime.install_alternating_offload(pipe)
        elif actual_offload == "sequential":
            from accelerate.hooks import remove_hook_from_module
            native_runtime.keep_sequential_prompt_on_cpu(pipe, remove_hook_from_module, device)
    compiled = compile_denoisers(pipe, compile_enabled, device, actual_offload, logger,
                                 graph_geometry=graph_geometry if backend == "native" else None)
    pipe._forge_runtime = dict(attention_backend=backend, offload=actual_offload, compiled=compiled,
                               compile_mode=getattr(pipe, "_forge_compile_mode", None))
    return backend, actual_offload, compiled


def _contains_tensor(value) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tensor(item) for item in value)
    return False


def _freeze(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), str(value.device))
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    return value


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, copy=True)
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


class PromptEmbeddingCache:
    def __init__(self, max_entries: int = 4, max_bytes: int = 128 * 1024**2):
        self.max_entries = None if max_entries is None else max(1, int(max_entries))
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self.bytes_used = 0
        self._values = OrderedDict()
        self._lock = threading.RLock()

    def clear(self):
        with self._lock:
            self._values.clear()
            self.bytes_used = 0

    def _capacity(self):
        if self.max_bytes is not None:
            return self.max_bytes
        from backend.text_processing.cache_budget import live_cache_capacity
        return live_cache_capacity()

    def _cost(self, key, value):
        if self.max_bytes is None:
            from backend.text_processing.cache_budget import key_bytes
            return _tensor_bytes(value) + key_bytes(key)
        return _tensor_bytes(value)

    def _trim(self, capacity):
        while self._values and self.bytes_used > capacity:
            key, value = self._values.popitem(last=False)
            self.bytes_used -= self._cost(key, value)

    def get_or_compute(self, key, device, factory):
        from modules_forge.native.native_host_memory import host_cache_room
        if not host_cache_room(0):
            self.clear()
            with torch.no_grad():
                return factory()
        with self._lock:
            self._trim(self._capacity())
            if key in self._values:
                value = self._values.pop(key)
                self._values[key] = value
                try:
                    return _to_device(value, device)
                except torch.OutOfMemoryError as error:
                    from backend.memory.recovery.memory_errors import is_device_allocation_oom
                    if not is_device_allocation_oom(error, torch.device(device)):
                        raise
                    self.clear()

        with torch.no_grad():
            computed = factory()
        size = self._cost(key, computed)
        if size > self._capacity() or not _tensor_bytes(computed) or not host_cache_room(size):
            return computed
        try:
            value = _to_cpu(computed)
        except (MemoryError, RuntimeError) as error:
            from backend.memory.recovery.memory_errors import is_cpu_cache_allocation_failure
            if not is_cpu_cache_allocation_failure(error):
                raise
            self.clear()
            return computed

        with self._lock:
            capacity = self._capacity()
            self._trim(capacity)
            if size > capacity:
                return computed
            previous = self._values.pop(key, None)
            if previous is not None:
                self.bytes_used -= self._cost(key, previous)
            while self._values and ((self.max_entries is not None and len(self._values) >= self.max_entries)
                                    or self.bytes_used + size > capacity):
                evicted_key, evicted = self._values.popitem(last=False)
                self.bytes_used -= self._cost(evicted_key, evicted)
            self._values[key] = value
            self.bytes_used += size
        return computed


def configure_prompt_cache(pipe, enabled: bool, logger: logging.Logger, *, adaptive=False) -> bool:
    current = getattr(pipe, "_forge_prompt_cache_state", None)
    if not enabled:
        if current is not None:
            pipe.encode_prompt = current["original"]
            delattr(pipe, "_forge_prompt_cache_state")
        return False
    if current is not None:
        return True

    original = pipe.encode_prompt
    cache = PromptEmbeddingCache(max_entries=None, max_bytes=None) if adaptive else PromptEmbeddingCache()

    @wraps(original)
    def cached_encode_prompt(*args, **kwargs):
        if _contains_tensor(args) or _contains_tensor(kwargs):
            return original(*args, **kwargs)

        prompt = kwargs.get("prompt", args[0] if args else None)
        device = kwargs.get("device")
        if prompt is None or device is None:
            return original(*args, **kwargs)

        key = _freeze((args, kwargs))
        return cache.get_or_compute(key, device, lambda: original(*args, **kwargs))

    pipe.encode_prompt = cached_encode_prompt
    pipe._forge_prompt_cache_state = {"original": original, "cache": cache}
    logger.info("Native pipeline prompt embedding cache enabled (%s)",
                "live host/commit budget" if adaptive else "maximum 4 entries / 128 MiB of tensor payload")
    return True
