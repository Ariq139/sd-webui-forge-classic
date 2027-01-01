# https://github.com/comfyanonymous/ComfyUI/blob/v0.7.0/comfy/model_management.py
# Cherry-picked some good parts from ComfyUI with some bad parts fixed

"""
This file is part of ComfyUI.
Copyright (C) 2024 Comfy

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import gc
import logging
import os
import platform
import sys
import time
import weakref
from contextlib import nullcontext
from contextvars import ContextVar
from enum import Enum
from typing import TYPE_CHECKING

import psutil
import torch

from backend.args import args, resolve_all_cuda_devices, disable_unavailable_auto_multi_gpu
from backend.multi_gpu.devices import secondary_indices
from backend.logging import setup_logger
from backend.performance.preparation_timing import timed
from backend.memory.placement.placement_scope import applied_scope, requested_scope, placement_size
from backend.quant_ops import QuantizedTensor, ck
from backend.transfer_ownership import ensure_transfer_healthy, quarantine, placement_boundary

if TYPE_CHECKING:
    from backend.patcher.base import ModelPatcher

logger = logging.getLogger("memory_management")
setup_logger(logger)

cpu = torch.device("cpu")


class VRAMState(Enum):
    DISABLED = 0  # No vram present: no need to move models to vram
    NO_VRAM = 1  # Very low vram: enable all the options to save vram
    LOW_VRAM = 2
    NORMAL_VRAM = 3
    HIGH_VRAM = 4
    SHARED = 5  # No dedicated vram: memory shared between CPU and GPU but models still need to be moved between both.


class CPUState(Enum):
    GPU = 0
    CPU = 1
    MPS = 2


VRAM_MODE_CHOICES = ("Automatic", "High VRAM", "Normal VRAM", "Low VRAM", "No VRAM")
_VRAM_MODE_STATES = {
    "Automatic": VRAMState.NORMAL_VRAM,
    "High VRAM": VRAMState.HIGH_VRAM,
    "Normal VRAM": VRAMState.NORMAL_VRAM,
    "Low VRAM": VRAMState.LOW_VRAM,
    "No VRAM": VRAMState.NO_VRAM,
}


def commandline_vram_mode() -> str | None:
    """Return the immutable VRAM mode selected by an explicit startup flag."""
    if args.cpu:
        return "CPU"
    if args.gpu_only:
        return "GPU Only"
    if args.highvram:
        return "High VRAM"
    if args.lowvram:
        return "Low VRAM"
    if args.novram:
        return "No VRAM"
    return None


def vram_mode_choices() -> list[str]:
    locked_mode = commandline_vram_mode()
    return [locked_mode] if locked_mode is not None else list(VRAM_MODE_CHOICES)


def normalize_vram_mode(mode: str | None) -> str:
    if mode in _VRAM_MODE_STATES:
        return mode
    return "Automatic"


def vram_mode_state(mode: str | None) -> VRAMState:
    return _VRAM_MODE_STATES[normalize_vram_mode(mode)]


def set_vram_mode(mode: str | None) -> bool:
    """Apply a UI VRAM mode; explicit startup flags remain authoritative."""
    global vram_state

    locked_mode = commandline_vram_mode()
    mode = locked_mode or normalize_vram_mode(mode)
    if locked_mode is not None:
        return False

    new_state = vram_mode_state(mode)
    if vram_state is new_state:
        return False

    old_state = vram_state
    vram_state = new_state
    logger.info("VRAM mode changed: %s -> %s", old_state.name, new_state.name)
    return True


# Determine VRAM State
lowvram_available = True
vram_state = VRAMState.NORMAL_VRAM
set_vram_to = VRAMState.NORMAL_VRAM
cpu_state = CPUState.GPU

VAE_ALWAYS_TILED: bool = False
UNET_ALWAYS_OFFLOAD: bool = False

FLOAT8_TYPES: list[torch.dtype] = []

for dtype in ("e4m3fn", "e4m3fnuz", "e5m2", "e5m2fnuz", "e8m0fnu"):
    try:
        FLOAT8_TYPES.append(getattr(torch, f"float8_{dtype}"))
    except Exception:
        pass

try:
    torch_version: str = torch.__version__
    _ver: list[str] = torch_version.split(".", 2)
    torch_version_numeric: tuple[int, int] = (int(_ver[0]), int(_ver[1]))
except Exception:
    logger.warning("Could not determine PyTorch version...")
    torch_version = ""
    torch_version_numeric = None


def mac_version():
    try:
        return tuple(int(n) for n in platform.mac_ver()[0].split("."))
    except Exception:
        return None


if args.deterministic:
    logger.info("Using deterministic algorithms for PyTorch")
    torch.use_deterministic_algorithms(True, warn_only=True)


try:
    _ = torch.xpu.device_count()
    xpu_available = torch.xpu.is_available()
except Exception:
    xpu_available = False

try:
    if torch.backends.mps.is_available():
        cpu_state = CPUState.MPS
        import torch.mps
except Exception:
    pass


if args.cpu:
    cpu_state = CPUState.CPU


def is_intel_xpu() -> bool:
    return cpu_state is CPUState.GPU and xpu_available


def is_nvidia() -> bool:
    return cpu_state is CPUState.GPU and torch.version.cuda


def is_amd() -> bool:
    return cpu_state is CPUState.GPU and torch.version.hip


def get_torch_device() -> torch.device:
    if cpu_state is CPUState.MPS:
        return torch.device("mps")
    if cpu_state is CPUState.CPU:
        return torch.device("cpu")
    else:
        if is_intel_xpu():
            return torch.device("xpu", torch.xpu.current_device())
        else:
            return torch.device(torch.cuda.current_device())


def get_all_torch_devices(exclude_current=False) -> list[torch.device]:
    devices = []

    if cpu_state is CPUState.GPU:
        if is_nvidia() or is_amd():
            for i in range(torch.cuda.device_count()):
                devices.append(torch.device("cuda", i))
        elif is_intel_xpu():
            for i in range(torch.xpu.device_count()):
                devices.append(torch.device("xpu", i))
        else:
            devices.append(get_torch_device())
    else:
        devices.append(get_torch_device())

    if exclude_current:
        current = get_torch_device()
        if current in devices:
            devices.remove(current)

    return devices


def get_total_memory(dev: torch.device = None, torch_total_too: bool = False):
    dev = dev or get_torch_device()

    if hasattr(dev, "type") and (dev.type == "cpu" or dev.type == "mps"):
        mem_total = psutil.virtual_memory().total
        mem_total_torch = mem_total
    else:
        if is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_reserved = stats["reserved_bytes.all.current"]
            mem_total_xpu = torch.xpu.get_device_properties(dev).total_memory
            mem_total_torch = mem_reserved
            mem_total = mem_total_xpu
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_reserved = stats["reserved_bytes.all.current"]
            _, mem_total_cuda = torch.cuda.mem_get_info(dev)
            mem_total_torch = mem_reserved
            mem_total = mem_total_cuda

    if torch_total_too:
        return (mem_total, mem_total_torch)
    else:
        return mem_total


_primary_device = get_torch_device()
if any(value is not None for value in (args.multi_gpu_devices, args.parallel_cfg, args.parallel_batch)):
    primary_index = _primary_device.index if _primary_device.type == "cuda" else None
    cuda_devices = torch.cuda.device_count() if primary_index is not None else 0
    if resolve_all_cuda_devices(args, primary_index, cuda_devices):
        logger.info("Multi-GPU found no additional visible CUDA device. Using one device.")
    elif args.multi_gpu_auto and disable_unavailable_auto_multi_gpu(args, primary_index, cuda_devices):
        logger.info("Automatic multi-GPU found an unavailable or conflicting CUDA device. Using one device.")
    if args.multi_gpu_devices is not None:
        logger.info("Multi-GPU selected primary %s and additional CUDA indexes %s",
                    _primary_device, secondary_indices(args.multi_gpu_devices))
total_vram = get_total_memory(_primary_device) / (1024 * 1024)
total_ram = psutil.virtual_memory().total / (1024 * 1024)
logger.info("Total VRAM {:0.0f} MB, total RAM {:0.0f} MB".format(total_vram, total_ram))

# Device visibility is settled and CUDA allocator selection has already happened.
# Resolve internal defaults before stream count and pinning globals are initialized.
from backend.performance.performance_profile import configure_performance, detect_hardware, device_stream_count

primary_device = get_torch_device()
hardware = detect_hardware(torch, ck, primary_device,
                           vram_bytes = int(total_vram * 1024**2), ram_bytes=int(total_ram * 1024**2))
additional_devices = {}
if not args.disable_auto_performance and not args.deterministic and primary_device.type in ("cuda", "xpu"):
    # Probe the resolved selection; without multi-GPU options, unused GPUs stay idle.
    requested = [("cuda", index) for selection in (args.multi_gpu_devices, args.parallel_cfg, args.parallel_batch)
                 for index in secondary_indices(selection)]
    requested.extend(value for value in (args.text_enc_device, args.vae_device) if value is not None)
    for value in requested:
        try:
            device = torch.device(*value) if isinstance(value, tuple) else torch.device(value)
            if device.type not in ("cuda", "xpu"):
                continue
            api = torch.cuda if device.type == "cuda" else torch.xpu
            if device.index is None:
                device = torch.device(device.type, api.current_device())
            if device == primary_device or str(device) in additional_devices or not 0 <= device.index < api.device_count():
                continue
            additional_devices[str(device)] = detect_hardware(
                torch, ck, device, vram_bytes = get_total_memory(device), ram_bytes=int(total_ram * 1024**2))
        except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError) as error:
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            logger.warning("Performance capability probe unavailable for %s; retaining baseline on that device", value)
profile = configure_performance(args, **hardware, device_key=str(primary_device), additional_devices=additional_devices)
if profile is not None:
    logger.info("Automatic performance: %s (pin limit=%d MiB, prefetch=%d MiB)",
                profile, args.pin_memory_limit_bytes // 1024**2, args.weight_prefetch_mib)
    for key, device_policy in args.performance_devices.items():
        logger.info("Performance device %s: backend=%s, capability=%s, streams=%d, Flash GQA=%s",
                    key, device_policy["backend"], device_policy["capability"],
                    device_policy["streams"], device_policy["native_krea_gqa"])
elif args.experimental_performance:
    logger.warning("Experimental performance not admitted by hardware or execution mode")

try:
    logger.info("PyTorch Version: {}".format(torch_version))
    if (mac_ver := mac_version()) is not None:
        logger.info("Mac Version {}".format(mac_ver))
except Exception:
    pass

OOM_EXCEPTION = getattr(torch, "OutOfMemoryError", None)
ACCELERATOR_ERROR = getattr(torch, "AcceleratorError", None)


def is_oom(e: Exception) -> bool:
    from backend.memory.recovery.memory_errors import is_allocation_oom
    # Keep the generic compatibility predicate, without allocating a CUDA
    # tensor to classify an error. Replay uses the stricter shared predicate.
    return is_allocation_oom(e)


if args.disable_xformers:
    XFORMERS_IS_AVAILABLE = False
else:
    try:
        import mslk  # noqa: F401
        import mslk.attention.fmha  # noqa: F401
    except Exception:
        try:
            import xformers  # noqa: F401
            import xformers.ops  # noqa: F401
        except Exception:
            XFORMERS_IS_AVAILABLE = False
        else:
            XFORMERS_IS_AVAILABLE = xformers._has_cpp_library
    else:
        XFORMERS_IS_AVAILABLE = True

XFORMERS_ENABLED_VAE = XFORMERS_IS_AVAILABLE or args.force_xformers_vae

if args.disable_sage:
    SAGE_IS_AVAILABLE = False
else:
    try:
        from sageattention import sageattn  # noqa: F401
    except Exception:
        SAGE_IS_AVAILABLE = False
    else:
        SAGE_IS_AVAILABLE = True

if args.disable_flash:
    FLASH_IS_AVAILABLE = False
else:
    try:
        from flash_attn import flash_attn_func  # noqa: F401
    except Exception:
        FLASH_IS_AVAILABLE = False
    else:
        FLASH_IS_AVAILABLE = True


if not args.pynvml:
    PYNVML_IS_AVAILABLE = False
else:
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        PYNVML_IS_AVAILABLE = False
    else:
        PYNVML_IS_AVAILABLE = True


def amd_min_version(device: torch.device = None, min_rdna_version: int = 0) -> bool:
    if not is_amd():
        return False

    if is_device_cpu(device):
        return False

    arch = torch.cuda.get_device_properties(device).gcnArchName
    if arch.startswith("gfx") and len(arch) == 7:
        try:
            cmp_rdna_version = int(arch[4]) + 2
        except Exception:
            cmp_rdna_version = 0
        if cmp_rdna_version >= min_rdna_version:
            return True

    return False


MIN_WEIGHT_MEMORY_RATIO = 0.4
if is_nvidia():
    MIN_WEIGHT_MEMORY_RATIO = 0.0

ENABLE_PYTORCH_ATTENTION = False
if args.use_pytorch_cross_attention:
    ENABLE_PYTORCH_ATTENTION = True
    XFORMERS_IS_AVAILABLE = False
    SAGE_IS_AVAILABLE = False
    FLASH_IS_AVAILABLE = False


if is_nvidia() and torch_version_numeric[0] >= 2:
    ENABLE_PYTORCH_ATTENTION = True
elif is_intel_xpu():
    ENABLE_PYTORCH_ATTENTION = True


SUPPORT_FP8_OPS: bool = None

if is_amd():
    AMD_RDNA2_AND_OLDER_ARCH = ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1010", "gfx1011", "gfx1012", "gfx906", "gfx900", "gfx803")

    try:
        arch = torch.cuda.get_device_properties(get_torch_device()).gcnArchName
        if not (any((a in arch) for a in AMD_RDNA2_AND_OLDER_ARCH)):
            if os.getenv("ENABLE_MIOPEN") != "1":
                torch.backends.cudnn.enabled = False

        try:
            rocm_version = tuple(map(int, str(torch.version.hip).split(".")[:2]))
        except Exception:
            rocm_version = (6, -1)

        def aotriton_supported() -> bool:
            try:
                if not torch.backends.cuda.is_flash_attention_available():
                    return False
                q = torch.empty((1, 1, 8, 64), dtype=torch.float16, device=get_torch_device())
                params = torch.backends.cuda.SDPAParams(q, q, q, None, 0.0, False, False)
                return torch.backends.cuda.can_use_flash_attention(params, False)
            except Exception:
                return False

        logger.info("AMD Arch: {}".format(arch))
        logger.info("ROCm Version: {}".format(rocm_version))
        if aotriton_supported():
            if torch_version_numeric >= (2, 7):
                if any((a in arch) for a in ["gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1170", "gfx1171"]):
                    ENABLE_PYTORCH_ATTENTION = True
            if rocm_version >= (7, 0):
                if any((a in arch) for a in ["gfx1200", "gfx1201"]):
                    ENABLE_PYTORCH_ATTENTION = True
        if torch_version_numeric >= (2, 7) and rocm_version >= (6, 4):
            if any((a in arch) for a in ["gfx1200", "gfx1201", "gfx950", "gfx1170"]):
                SUPPORT_FP8_OPS = True

    except Exception:
        pass


if ENABLE_PYTORCH_ATTENTION:
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)


PRIORITIZE_FP16 = False

try:
    if (args.fast_fp16 or args.fast_fp16_excl_bf16) and (is_nvidia() or is_amd()):
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        logger.info("allow_fp16_accumulation: {}".format(torch.backends.cuda.matmul.allow_fp16_accumulation))
        PRIORITIZE_FP16 = True
except Exception:
    pass

if args.autotune and torch.cuda.is_available() and torch.backends.cudnn.is_available():
    torch.backends.cudnn.benchmark = True
    logger.info("benchmark: {}".format(torch.backends.cudnn.benchmark))

try:
    if torch_version_numeric >= (2, 5):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
except Exception:
    pass

if args.lowvram:
    set_vram_to = VRAMState.LOW_VRAM
elif args.novram:
    set_vram_to = VRAMState.NO_VRAM
elif args.highvram or args.gpu_only:
    vram_state = VRAMState.HIGH_VRAM

if args.force_fp32:
    logger.info("Forcing fp32")
    FORCE_FP32 = True
else:
    FORCE_FP32 = False

if set_vram_to in (VRAMState.LOW_VRAM, VRAMState.NO_VRAM):
    vram_state = set_vram_to

if cpu_state is not CPUState.GPU:
    vram_state = VRAMState.DISABLED

if cpu_state is CPUState.MPS:
    vram_state = VRAMState.SHARED

logger.info(f"VRAM State: {vram_state.name}")

DISABLE_SMART_MEMORY = args.disable_smart_memory
if DISABLE_SMART_MEMORY:
    logger.info("Disabled Smart Memory Management")


def get_torch_device_name(device: torch.device) -> str:
    if hasattr(device, "type"):
        if device.type == "cuda":
            try:
                allocator_backend = f"- {torch.cuda.get_allocator_backend()}"
            except Exception:
                allocator_backend = ""
            return "{} ({}) {}".format(torch.cuda.get_device_name(device), device, allocator_backend)
        elif device.type == "xpu":
            return "{} ({})".format(torch.xpu.get_device_name(device), device)
        else:
            return "{}".format(device.type)
    elif is_intel_xpu():
        return "{} ({})".format(torch.xpu.get_device_name(device), device)
    else:
        return "{} (CUDA {})".format(torch.cuda.get_device_name(device), device)


try:
    torch_device_name: str = get_torch_device_name(get_torch_device())
    logger.info("Device: {}".format(torch_device_name))
except Exception:
    torch_device_name = ""
    logger.warning("Could not determine default device...")

if "rtx" in torch_device_name.lower() and not args.cuda_malloc:
    logger.warning("Hint: your device supports --cuda-allocator async for potential speed improvements")


def bake_gguf_model(model, *, defer_cpu=False):
    if getattr(model, "gguf_baked", False) and not getattr(model, "_forge_deferred_gguf_bake", False):
        return

    deferred = False
    if defer_cpu:
        from backend.operations import ForgeOperationsGGUF
        # These forward paths dequantize/bake a temporary transferred copy
        # or use native kernels on original packed bytes. Other parameters
        # retain their existing eager-bake behavior.
        lazy = {id(module.weight) for module in model.modules()
                if type(module) in (ForgeOperationsGGUF.Linear, ForgeOperationsGGUF.Embedding)
                and getattr(module, "weight", None) is not None
                and not getattr(module, "weight_function", None)
                and not getattr(module, "bias_function", None)}
    else:
        lazy = set()
    # A scoped, preserved GGUF token table is decoded from selected CPU
    # rows. Do not bake the complete table after its storage was budgeted.
    for name, _ in applied_scope(model):
        if name.endswith((".model.embed_tokens", ".transformer.shared")):
            layer = model.get_submodule(name)
            weight = getattr(layer, "weight", None)
            if weight is not None and getattr(weight, "_forge_preserved_embedding_fp16", False):
                lazy.add(id(weight))
    for p in model.parameters():
        gguf_cls = getattr(p, "gguf_cls", None)
        if gguf_cls is not None:
            if id(p) in lazy and p.device.type == "cpu" and not p.baked:
                deferred = True
                continue
            from backend.operations_gguf import bake_gguf_parameter
            bake_gguf_parameter(p)
    model._forge_deferred_gguf_bake = deferred

    global signal_empty_cache
    signal_empty_cache = True

    model.gguf_baked = True
    return model


current_loaded_models: list["LoadedModel"] = []


def module_size(module: torch.nn.Module) -> int:
    module_mem = 0
    sd = module.state_dict()
    for k in sd:
        t = sd[k]
        module_mem += t.nelement() * t.element_size()
    return module_mem


from backend.performance.component_runtime import placement_component_scope
from backend.memory.placement.loaded_owner import bind_patcher, find_loaded_record


class LoadedModel:
    def __init__(self, model: "ModelPatcher"):
        self.device = model.load_device
        self.real_model = None
        self.currently_used = True
        self.model_finalizer = None
        self._patcher_finalizer = None
        self._resident_state = None
        self._set_model(model)

    def _set_model(self, model):
        bind_patcher(self, model)

    @property
    def model(self) -> "ModelPatcher":
        return self._model()

    def model_memory(self):
        return placement_size(self.model)

    def model_loaded_memory(self):
        return self.model.loaded_size()

    def model_offloaded_memory(self):
        return max(0, self.model_memory() - self.model.loaded_size())

    def model_memory_required(self, device):
        if device == self.model.current_device:
            return self.model_offloaded_memory()
        else:
            return self.model_memory()

    def uses_device(self, device):
        return device in self.model.resident_devices() if hasattr(self.model, "resident_devices") else self.device == device

    def resident_unchanged(self):
        model = self.model
        resident_state = (self.device, model.current_device, model.model_dtype(), model.loaded_size(), model.patches_uuid, model.force_cast_weights, vram_state)
        return (
            vram_state is not VRAMState.NO_VRAM
            and self.real_model is not None and self.real_model() is model.model
            and self._resident_state == resident_state
            and model.current_device == self.device
            and model.loaded_size() >= placement_size(model)
            and not model.model.model_lowvram
            and not getattr(model.model, "_forge_placement_incomplete", False)
            and model.model.current_weight_patches_uuid == model.patches_uuid
            and not model.object_patches and not model.weight_wrapper_patches
            and model.model_options == {"transformer_options": {}}
        )

    @placement_component_scope
    def model_load(self, lowvram_model_memory=0, force_patch_weights=False, force_full_load=False):
        model = self.model
        if not force_patch_weights and not force_full_load and lowvram_model_memory >= 0 and self.resident_unchanged():
            return model.model

        self._resident_state = None
        with torch.cuda.device(self.device) if is_device_cuda(self.device) else nullcontext():
            self.model.model_patches_to(self.device)
            self.model.model_patches_to(self.model.model_dtype())

            # if self.model.loaded_size() > 0:
            use_more_vram = lowvram_model_memory
            if use_more_vram == 0:
                use_more_vram = 1e32
            self.model_use_more_vram(use_more_vram, force_patch_weights=force_patch_weights)

            real_model = self.model.model

            from backend.single_gpu_fastpaths import single_gpu_flag
            defer_bake = (single_gpu_flag("memory_safeguards") and not model.patches
                          and not model.weight_wrapper_patches and not model.backup
                          and not model.object_patches
                          and (total_ram < 24 * 1024 or host_pressure_level() > 0))
            if defer_bake or getattr(real_model, "_forge_deferred_gguf_bake", False):
                bake_gguf_model(real_model, defer_cpu=defer_bake)
            else:
                bake_gguf_model(real_model)

        self.real_model = weakref.ref(real_model)
        if self.model_finalizer is not None:
            self.model_finalizer.detach()
        self.model_finalizer = weakref.finalize(real_model, cleanup_models)
        self.model_finalizer.atexit = False
        self._resident_state = (self.device, model.current_device, model.model_dtype(), model.loaded_size(), model.patches_uuid, model.force_cast_weights, vram_state)
        return real_model

    def should_reload_model(self, force_patch_weights=False):
        if force_patch_weights and self.model.lowvram_patch_counter() > 0:
            return True
        return False

    def model_unload(self, memory_to_free=None, unpatch_weights=True):
        self._resident_state = None
        # At severe host pressure, inactive auxiliary weights may become
        # pageable file-backed storage rather than anonymous RAM. Only the
        # existing text-encoder policy may force a full unload.
        spill_idle = unpatch_weights and host_pressure_level() >= 2 and idle_spill_eligible(self.model)
        if spill_idle and encoder_spill_eligible(self.model):
            memory_to_free = None
        if hasattr(self.model, "resident_devices") or getattr(self.model.model, "_forge_placement_incomplete", False):
            memory_to_free = None
        if memory_to_free is not None:
            if memory_to_free < self.model.loaded_size():
                freed = self.model.partially_unload(self.model.offload_device, memory_to_free)
                if freed >= memory_to_free:
                    return False
        self.model.detach(unpatch_weights)
        if spill_idle:
            spill_idle_weights(self.model)
        if self.model_finalizer is not None:
            self.model_finalizer.detach()
        self.model_finalizer = None
        self.real_model = None
        return True

    def model_use_more_vram(self, extra_memory, force_patch_weights=False):
        with torch.cuda.device(self.device) if is_device_cuda(self.device) else nullcontext():
            return self.model.partially_load(self.device, extra_memory, force_patch_weights=force_patch_weights)

    def __eq__(self, other):
        return self.model is other.model

    def __del__(self):
        if self._patcher_finalizer is not None:
            self._patcher_finalizer.detach()

    def is_dead(self):
        return self.real_model is not None and self.real_model() is not None and self.model is None


def use_more_memory(extra_memory, loaded_models, device):
    for m in loaded_models:
        if m.device == device:
            extra_memory -= m.model_use_more_vram(extra_memory)
            if extra_memory <= 0:
                break


def offloaded_memory(loaded_models, device):
    offloaded_mem = 0
    for m in loaded_models:
        if m.device == device:
            offloaded_mem += m.model_offloaded_memory()
    return offloaded_mem


WINDOWS: bool = any(platform.win32_ver())

if args.reserve_vram is not None:
    EXTRA_RESERVED_VRAM = args.reserve_vram * 1024 * 1024 * 1024
    logger.info("Reserving {:0.0f} MB VRAM".format(EXTRA_RESERVED_VRAM / (1024 * 1024)))
else:
    EXTRA_RESERVED_VRAM = 400 * 1024 * 1024
    if WINDOWS:
        EXTRA_RESERVED_VRAM = 600 * 1024 * 1024
        if total_vram > (15 * 1024):
            EXTRA_RESERVED_VRAM += 100 * 1024 * 1024

SETTING_RESERVED_VRAM = -1


def set_reserved_memory(val: float):
    global SETTING_RESERVED_VRAM
    SETTING_RESERVED_VRAM = (1.0 - val) * total_vram * 1024 * 1024
    if SETTING_RESERVED_VRAM == 0.0:
        return
    logger.info("Manually Reserving {:0.0f} MB VRAM".format(SETTING_RESERVED_VRAM / (1024 * 1024)))


def extra_reserved_memory() -> float:
    return max(SETTING_RESERVED_VRAM, EXTRA_RESERVED_VRAM)


def minimum_inference_memory(device=None) -> float:
    from backend.memory.pressure.adaptive_policy import inference_floor
    device = get_torch_device() if device is None else torch.device(device)
    total = 0
    if device.type == "cuda":
        try:
            total = torch.cuda.get_device_properties(device).total_memory
        except (RuntimeError, AttributeError, AssertionError, ValueError) as error:
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
    return inference_floor(total) + extra_reserved_memory()


def reconcile_placement_scope(patcher, *, force_full_load=False):
    root = patcher.model
    desired = () if force_full_load else requested_scope(root)
    previous = applied_scope(root)
    if desired == previous:
        return
    # Drain only the model whose placement contract changed. Do not evict
    # the denoiser, nor leave a stale LoadedModel pointing at old accounting.
    for loaded in list(current_loaded_models):
        owner = loaded.model
        if owner is not None and owner.model is root:
            if not loaded.model_unload():
                raise RuntimeError("Could not release previous scoped model placement")
            current_loaded_models.remove(loaded)
    if getattr(root, "model_loaded_weight_memory", 0) or getattr(root, "_forge_placement_incomplete", False):
        patcher.detach()
    root._forge_placement_scope = desired
    if desired:
        logger.info("Scoped placement: %.0f MiB of weights excluded from GPU placement remain on CPU",
                    sum(size for _, size in desired) / 1024**2)


@timed("placement/reclaim VRAM")
@placement_boundary(on_active=lambda *args, **kwargs: [])
def free_memory(memory_required: float, device: torch.device, keep_loaded: list["LoadedModel"] = []):
    ensure_transfer_healthy()
    from backend.memory.transfer.prefetch_runtime import release_idle_prefetch
    from modules.generation.batch.batch_resources import current_bulk, evict_bulk_graph
    release_idle_prefetch()
    if device.type == "cuda":
        from backend import aimdo_runtime
        if aimdo_runtime.enabled(device):
            deficit = memory_required - get_free_memory(device)
            if deficit > 0:
                aimdo_runtime.reclaim(device, deficit, keep=tuple(keep_loaded or ()))
    reclaim_host_pins()
    bulk = current_bulk()
    if device.type == "cuda":
        from backend.single_gpu_fastpaths import single_gpu_flag
        if single_gpu_flag("experimental_memory_optimizations"):
            from backend.memory.residency.resident_denoiser_graph import release_graph_for_pressure
            release_graph_for_pressure(device, memory_required, get_free_memory)
    if bulk is not None and bulk.graph is not None and device.type == "cuda":
        if DISABLE_SMART_MEMORY or get_free_memory(device) < memory_required + 512 * 1024**2:
            evict_bulk_graph()
    cleanup_models_gc()
    can_unload = []
    unloaded_models = []
    from backend.memory.placement.placement_recovery import remove_record
    synchronized = False
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.vae.vae_phase_policy import phase_kind, phase_eviction_rank
    phase_priority = (device.type == "cuda" and single_gpu_flag("vae_phase_residency")
                      and bool(keep_loaded)
                      and all(m.model is not None and phase_kind(m.model.model) is not None
                              for m in keep_loaded))

    for i in range(len(current_loaded_models) - 1, -1, -1):
        shift_model = current_loaded_models[i]
        owner = shift_model.model
        # A dead weak patcher cannot be asked to unpatch or move its model.
        # cleanup_models_gc reports surviving real-model owners.
        if owner is not None and shift_model.uses_device(device):
            if shift_model not in keep_loaded:
                rank = phase_eviction_rank(owner.model, phase_priority) if phase_priority else 0
                can_unload.append((rank, -shift_model.model_offloaded_memory(), sys.getrefcount(owner),
                                   shift_model.model_memory(), i, shift_model, owner))
                shift_model.currently_used = False

    for *_, record, owner in sorted(can_unload, key=lambda row: row[:5]):
        # Finalizers may change registry indices during detach; snapshots
        # keep the actual patcher alive until this eviction pass finishes.
        if not any(item is record for item in current_loaded_models):
            continue
        memory_to_free = None
        if not DISABLE_SMART_MEMORY:
            free_mem = get_free_memory(device)
            if free_mem > memory_required:
                break
            memory_to_free = memory_required - free_mem
        if not synchronized:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "xpu":
                torch.xpu.synchronize(device)
            synchronized = True
        logger.debug(f"Unloading {owner.model.__class__.__name__}")
        if record.model_unload(memory_to_free):
            remove_record(current_loaded_models, record)
            unloaded_models.append(record)

    if unloaded_models:
        soft_empty_cache(force=True)
    else:
        if vram_state is not VRAMState.HIGH_VRAM:
            mem_free_total, mem_free_torch = get_free_memory(device, torch_free_too=True)
            if mem_free_torch > mem_free_total * 0.25:
                from modules.generation.batch.batch_resources import keep_idle_allocator
                if not (bulk is not None and device.type == "cuda"
                        and keep_idle_allocator(torch.cuda.mem_get_info(device)[0], memory_required, mem_free_torch)):
                    soft_empty_cache(force=True)
    return unloaded_models


@timed("placement/models")
@placement_boundary()
def load_models_gpu(models: list["ModelPatcher"], memory_required: float = 0, force_patch_weights: bool = False, minimum_memory_required: float = None, force_full_load: bool = False, *, strict_minimum_memory=False, memory_required_by_device=None):
    ensure_transfer_healthy()
    from backend.memory.recovery.cuda_oom_recovery import (conservative_kind, conservative_text_reserve, conservative_placement,
        placement_retry_eligible, reclaim_cuda, retry_once, text_encoder_owner)
    from backend.memory.recovery.adaptive_oom_budget import adaptive_reserve, failure_memory, record_text_request, record_text_load

    models = list(models)
    if memory_required_by_device is not None:
        from math import isfinite
        # This contract is intentionally limited to independent full replicas.
        # Ordinary component/shard placement retains its existing scalar API.
        devices = [p.load_device for p in models]
        if (not force_full_load or strict_minimum_memory or minimum_memory_required is not None
                or len(set(devices)) != len(models)
                or len({id(p.model) for p in models}) != len(models)
                or any(d.type != "cuda" for d in devices)
                or any(hasattr(p, "device_memory_requirements") or p.model_patches_models() for p in models)
                or set(devices) != set(memory_required_by_device)
                or any(not isfinite(v) or v < 0 for v in memory_required_by_device.values())):
            raise ValueError("Per-device reserves require independent full CUDA replicas")
    for patcher in models:
        record_text_request(patcher, memory_required, minimum_memory_required)

    def load(memory, minimum, strict):
        options = {"strict_minimum_memory": strict}
        if memory_required_by_device is not None:
            options["memory_required_by_device"] = memory_required_by_device
        result = _load_models_gpu_once(models, memory, force_patch_weights, minimum, force_full_load, **options)
        for patcher in models:
            record_text_load(patcher, memory_required, minimum_memory_required)
        return result

    # A text-forward retry requests the same reserve through every native
    # encoder load entry point (including embedding-residency scopes).
    if conservative_kind() == "text" and len(models) == 1 and text_encoder_owner(models[0]):
        reserve = conservative_text_reserve(models[0], memory_required, minimum_memory_required)
        return load(reserve, reserve, True)

    failure = None

    def eligible(error):
        nonlocal failure
        if placement_retry_eligible(models, error, strict=strict_minimum_memory,
                                    forced=force_patch_weights or force_full_load):
            failure = failure_memory(error)
            return True
        return False

    def cleanup():
        logger.warning("CUDA OOM during native model placement; reclaiming models before one conservative retry")
        reclaim_cuda(models[0].load_device)

    def retry():
        # Native components share one execution device. Keep the largest
        # individual staging estimate and the caller's complete floor.
        reserve = max(adaptive_reserve(patcher, memory_required, minimum_memory_required,
                                      text=text_encoder_owner(patcher), failure=failure)
                      for patcher in models)
        with conservative_placement("placement"):
            return load(reserve, reserve, True)

    return retry_once(lambda: load(memory_required, minimum_memory_required, strict_minimum_memory),
                      eligible, cleanup, retry)


def _load_models_gpu_once(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None,
                          force_full_load=False, *, strict_minimum_memory=False, memory_required_by_device=None):
    execution_start_time = time.perf_counter()
    reclaim_host_pins()
    cleanup_models_gc(target=models)

    inference_memory = max((minimum_inference_memory(d) for model in models
                            for d in getattr(model, "shard_devices", (model.load_device,))),
                           default=minimum_inference_memory())
    extra_mem = max(inference_memory, memory_required + extra_reserved_memory())
    if minimum_memory_required is None:
        minimum_memory_required = extra_mem
    else:
        minimum_memory_required = max(inference_memory, minimum_memory_required + extra_reserved_memory())

    models_temp = set()
    for m in models:
        models_temp.add(m)
        for mm in m.model_patches_models():
            models_temp.add(mm)

    models = models_temp
    from backend.single_gpu_fastpaths import single_gpu_flag
    if single_gpu_flag("experimental_memory_optimizations") and models:
        from backend.vae.vae_phase_policy import phase_kind
        if all(phase_kind(m.model) == "auxiliary" and m.load_device.type == "cuda" for m in models):
            from backend.memory.placement.pipeline_transition import drain_auxiliary_transfers
            drain_auxiliary_transfers()

    for model in models:
        reconcile_placement_scope(model, force_full_load=force_full_load or force_patch_weights)

    if host_pressure_level() >= 2:
        target_models = {id(patcher.model) for patcher in models}
        for loaded in list(current_loaded_models):
            patcher = loaded.model
            if (patcher is not None and id(patcher.model) not in target_models
                    and idle_spill_eligible(patcher)
                    and all(p.device.type == "cpu" for p in patcher.model.parameters())):
                if loaded.model_unload():
                    current_loaded_models.remove(loaded)

    models_to_load: list["LoadedModel"] = []

    for x in models:
        loaded = find_loaded_record(current_loaded_models, x)
        if loaded is not None:
            loaded.currently_used = True
            models_to_load.append(loaded)
        else:
            if hasattr(x, "model"):
                logger.info(f"Requested to load {x.model.__class__.__name__}")
            models_to_load.append(LoadedModel(x))

    from backend.memory.placement.placement_recovery import remove_record
    for loaded_model in models_to_load:
        to_unload = []
        for candidate in reversed(current_loaded_models):
            owner = candidate.model
            if owner is not None and loaded_model.model is not owner and loaded_model.model.is_clone(owner):
                to_unload.append((candidate, owner))
        for model_to_unload, old_owner in to_unload:
            if not any(item is model_to_unload for item in current_loaded_models):
                continue
            if hasattr(loaded_model.model, "resident_devices") and hasattr(model_to_unload.model, "resident_devices"):
                # The clone shares the still-resident model. Keep it tracked
                # even if planning or patching the replacement later fails.
                model_to_unload.model.detach(unpatch_all=False)
                loaded_model.real_model = model_to_unload.real_model
                loaded_model.model_finalizer = model_to_unload.model_finalizer
                model_to_unload.model_finalizer = None
                i = next(i for i, item in enumerate(current_loaded_models) if item is model_to_unload)
                current_loaded_models[i] = loaded_model
            else:
                # Do not remove the old owner if moving extension callbacks
                # to its offload device fails during clone replacement.
                old_owner.detach(unpatch_all=False)
                if model_to_unload.model_finalizer is not None:
                    model_to_unload.model_finalizer.detach()
                remove_record(current_loaded_models, model_to_unload)

    # Repeated conditioning or native VAE phase calls may request an already
    # fully resident active scope. Skip redundant eviction/allocator passes
    # only when driver-free memory alone meets the complete original reserve.
    if (len(models_to_load) == 1 and not force_patch_weights and not force_full_load
            and not DISABLE_SMART_MEMORY and not signal_empty_cache):
        loaded = models_to_load[0]
        if loaded in current_loaded_models and is_device_cuda(loaded.device):
            from backend.patcher.clip import JointTextEncoder
            from backend.patcher.base import ModelPatcher
            from modules.generation.batch.batch_resources import current_bulk
            from backend.vae.placement.vae_phase_placement import vae_placement_plan
            if (type(loaded.model) is ModelPatcher
                    and (type(loaded.model.model) is JointTextEncoder or vae_placement_plan(loaded.model) is not None)
                    and current_bulk() is None and not loaded.model.patches
                    and not loaded.model.force_cast_weights and loaded.resident_unchanged()
                    and loaded.model_memory_required(loaded.device) == 0
                    and host_pressure_level() == 0):
                from backend.memory.transfer.prefetch_runtime import release_idle_prefetch
                release_idle_prefetch()
                if torch.cuda.mem_get_info(loaded.device)[0] > max(extra_mem, minimum_memory_required):
                    from backend import aimdo_runtime
                    if aimdo_runtime.enabled(loaded.device):
                        aimdo_runtime.activate_patcher(loaded.model, loaded.device,
                                                       reserve=max(extra_mem, minimum_memory_required))
                    current_loaded_models.remove(loaded)
                    current_loaded_models.insert(0, loaded)
                    return

    total_memory_required = {}
    sharded_devices = set()
    for loaded_model in models_to_load:
        if hasattr(loaded_model.model, "prepare_sharded_load"):
            loaded_model.model.prepare_sharded_load(models_to_load, force_patch_weights=force_patch_weights, reserve=extra_mem)
        if hasattr(loaded_model.model, "device_memory_requirements"):
            from backend.multi_gpu.planner import InsufficientDeviceMemory
            try:
                requirements = loaded_model.model.device_memory_requirements(extra_mem)
            except InsufficientDeviceMemory:
                cleanup_errors = []
                for device in loaded_model.model.shard_devices:
                    try:
                        free_memory(float("inf"), device, keep_loaded=models_to_load)
                    except Exception as error:
                        cleanup_errors.append(error)
                        logger.exception("Failed to reclaim %s before retrying multi-GPU placement", device)
                if cleanup_errors:
                    raise RuntimeError("Multi-GPU placement retry aborted because memory cleanup failed") from cleanup_errors[0]
                try:
                    requirements = loaded_model.model.device_memory_requirements(extra_mem)
                except InsufficientDeviceMemory as error:
                    if not hasattr(loaded_model.model, "enable_cpu_offload_retry"):
                        raise torch.OutOfMemoryError("Multi-GPU model placement cannot fit within the available device memory") from error
                    try:
                        requirements = loaded_model.model.device_memory_requirements(extra_mem, allow_offload=True)
                    except InsufficientDeviceMemory as offload_error:
                        raise torch.OutOfMemoryError("Multi-GPU model placement cannot fit even with CPU offloading") from offload_error
            sharded_devices.update(requirements)
        else:
            requirements = {loaded_model.device: loaded_model.model_memory_required(loaded_model.device)}
        for device, required in requirements.items():
            total_memory_required[device] = total_memory_required.get(device, 0) + required

    def device_reserve(device):
        if memory_required_by_device is None:
            return extra_mem
        return max(minimum_inference_memory(device), memory_required_by_device[device] + extra_reserved_memory())

    for device in total_memory_required:
        if device != torch.device("cpu"):
            free_memory(total_memory_required[device] * 1.1 + device_reserve(device), device, keep_loaded=models_to_load)

    for device in total_memory_required:
        if device != torch.device("cpu"):
            minimum = minimum_memory_required if memory_required_by_device is None else device_reserve(device)
            free_mem = get_free_memory(device)
            if free_mem < minimum:
                protected = (models_to_load if memory_required_by_device is not None else
                             [loaded for loaded in models_to_load if hasattr(loaded.model, "resident_devices")])
                models_l = free_memory(minimum, device, keep_loaded=protected)
                logger.debug("{} models unloaded.".format(len(models_l)))

    if memory_required_by_device is not None:
        for device, missing in total_memory_required.items():
            required = missing + device_reserve(device)
            if get_free_memory(device) < required:
                raise torch.OutOfMemoryError(f"CUDA replica placement needs {required / 1024**2:.0f} MiB free on {device}")

    for device in sharded_devices:
        required = total_memory_required[device] + extra_mem
        available = get_free_memory(device)
        if available < required:
            raise torch.OutOfMemoryError(f"Multi-GPU placement needs {required / 1024**2:.0f} MiB free on {device}, but only {available / 1024**2:.0f} MiB is available")

    for loaded_model in models_to_load:
        model = loaded_model.model
        torch_dev = model.load_device
        if is_device_cpu(torch_dev):
            vram_set_state = VRAMState.DISABLED
        else:
            vram_set_state = vram_state
        lowvram_model_memory = 0
        if vram_set_state in (VRAMState.LOW_VRAM, VRAMState.NORMAL_VRAM) and not force_full_load:
            loaded_memory = loaded_model.model_loaded_memory()
            current_free_mem = get_free_memory(torch_dev) + loaded_memory

            from backend.execution.workspace.batch_runtime import batch_guard_active
            if strict_minimum_memory:
                from backend.memory.placement.placement_recovery import strict_resident_delta
                lowvram_model_memory = strict_resident_delta(current_free_mem - loaded_memory, loaded_memory,
                                                            max(extra_mem, minimum_memory_required)) + loaded_memory
            elif batch_guard_active():
                # The legacy minimum resident-weight ratio must not consume
                # the incremental activation headroom reserved for this native batch.
                lowvram_model_memory = max(0, current_free_mem - minimum_memory_required)
            else:
                lowvram_model_memory = max(0, (current_free_mem - minimum_memory_required), min(current_free_mem * MIN_WEIGHT_MEMORY_RATIO, current_free_mem - minimum_inference_memory(torch_dev)))
            lowvram_model_memory = lowvram_model_memory - loaded_memory

            if lowvram_model_memory == 0:
                lowvram_model_memory = 0.1

        if vram_set_state is VRAMState.NO_VRAM or (UNET_ALWAYS_OFFLOAD and type(loaded_model.model).__name__.startswith("Unet")):
            lowvram_model_memory = 0.1

        try:
            loaded_model.model_load(lowvram_model_memory, force_patch_weights=force_patch_weights, force_full_load=force_full_load)
        except BaseException as error:
            from backend.memory.recovery.cuda_oom_recovery import native_placement_owner, is_cuda_allocation_oom
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            if (native_placement_owner(model)
                    and torch_dev.type == "cuda" and model.offload_device.type == "cpu"
                    and isinstance(error, Exception)
                    and (getattr(model.model, "_forge_placement_incomplete", False)
                         or is_cuda_allocation_oom(error))):
                from traceback import clear_frames
                from backend.memory.placement.placement_recovery import rollback_placement
                clear_frames(error.__traceback__)

                def track():
                    # Fresh load failures were not previously registered.
                    # A failed cleanup must remain visible to explicit unload.
                    loaded_model._resident_state = None
                    model.model._forge_placement_incomplete = True
                    loaded_model.real_model = weakref.ref(model.model)
                    if loaded_model.model_finalizer is None:
                        loaded_model.model_finalizer = weakref.finalize(model.model, cleanup_models)
                        loaded_model.model_finalizer.atexit = False
                    if not any(item is loaded_model for item in current_loaded_models):
                        current_loaded_models.insert(0, loaded_model)

                if fatal_cuda_error(error):
                    # An incomplete owner still needs a registry record, but
                    # a lost context or uncertain native pin cannot be moved.
                    track()
                    raise
                try:
                    rollback_placement(loaded_model, current_loaded_models, track,
                                       lambda: soft_empty_cache(force=True))
                except Exception as cleanup_error:
                    logger.exception("Failed to roll back native model placement")
                    raise RuntimeError("Native model placement rollback failed; retry aborted") from cleanup_error
                # Only a successfully rolled-back native placement failure
                # may authorize the outer loader to make another attempt.
                error._forge_placement_rolled_back = True
                raise
            if fatal_cuda_error(error):
                raise
            if hasattr(model, "resident_devices") and isinstance(error, Exception) and is_oom(error) and getattr(model.model, "_multi_gpu_shard", None):
                try:
                    model.detach()
                except Exception:
                    logger.exception("Failed to release a multi-GPU model after loading OOM")
                else:
                    if loaded_model in current_loaded_models:
                        current_loaded_models.remove(loaded_model)
                    if loaded_model.model_finalizer is not None:
                        loaded_model.model_finalizer.detach()
                        loaded_model.model_finalizer = None
            if hasattr(model, "resident_devices") and not getattr(model.model, "_multi_gpu_shard", None):
                try:
                    # Extension callbacks may have moved before loading
                    # failed, even when no model weights were placed yet.
                    model.model_patches_to(model.offload_device)
                except Exception:
                    logger.exception("Failed to release multi-GPU extension callbacks after loading error")
            if hasattr(model, "resident_devices") and getattr(model.model, "_multi_gpu_shard", None) and loaded_model not in current_loaded_models:
                # A failed rollback may have left weights on either device.
                # Retain the record so later memory reclamation can retry.
                loaded_model.real_model = weakref.ref(model.model)
                loaded_model.model_finalizer = weakref.finalize(model.model, cleanup_models)
                loaded_model.model_finalizer.atexit = False
                current_loaded_models.insert(0, loaded_model)
            raise
        if loaded_model in current_loaded_models:
            current_loaded_models.remove(loaded_model)
        current_loaded_models.insert(0, loaded_model)

    # Establish the baseline only after ALL requested models have been
    # placed: another model's resident weights must not spend workspace.
    from backend import aimdo_runtime
    for loaded in models_to_load:
        patcher = loaded.model
        if patcher is not None and aimdo_runtime.enabled(patcher.load_device):
            reserve = (device_reserve(patcher.load_device) if memory_required_by_device is not None
                       else max(extra_mem, minimum_memory_required))
            aimdo_runtime.activate_patcher(patcher, patcher.load_device, reserve=reserve)

    if (moving_time := time.perf_counter() - execution_start_time) > 0.1:
        logger.info(f"Moving model(s) has taken {moving_time:.2f} seconds")


def load_model_gpu(model: "ModelPatcher"):
    return load_models_gpu([model])


def loaded_models(only_currently_used: bool = False) -> list["LoadedModel"]:
    output = []
    for m in current_loaded_models:
        if only_currently_used and not m.currently_used:
            continue
        output.append(m.model)
    return output


def cleanup_models_gc(*, target: list["ModelPatcher"] = []):
    _gc: bool = False
    _del: list[int] = []

    for i in range(len(current_loaded_models)):
        cur = current_loaded_models[i]
        if not cur.is_dead():
            continue
        if any(mdl.model is cur.real_model() for mdl in target):
            _del.append(i)
            continue

        logger.info("Potential memory leak detected with model {}...".format(cur.real_model().__class__.__name__))
        _gc = True

    if not _gc and len(_del) == 0:
        return

    for i in reversed(_del):
        m = current_loaded_models.pop(i)
        del m

    gc.collect()
    soft_empty_cache(force=True)

    for mdl in current_loaded_models:
        if mdl.is_dead():
            logger.warning("Memory Leak with model {} !".format(mdl.real_model().__class__.__name__))


def cleanup_models():
    to_delete = []
    for i in range(len(current_loaded_models)):
        real_model = current_loaded_models[i].real_model
        if real_model is not None and real_model() is None:
            to_delete = [i] + to_delete

    for i in to_delete:
        x = current_loaded_models.pop(i)
        del x


def dtype_size(dtype: torch.dtype) -> int:
    return getattr(dtype, "itemsize", 4)


def unet_offload_device():
    if vram_state is VRAMState.HIGH_VRAM:
        return get_torch_device()
    else:
        return cpu


def unet_initial_load_device(parameters: int, dtype: torch.dtype) -> torch.device:
    torch_dev = get_torch_device()
    if vram_state in (VRAMState.HIGH_VRAM, VRAMState.SHARED):
        return torch_dev

    cpu_dev = torch.device("cpu")
    from modules.model_management.switching.model_reload_lifecycle import cpu_initial_reload_requested
    if (DISABLE_SMART_MEMORY or vram_state is VRAMState.NO_VRAM
            or cpu_initial_reload_requested() and vram_state in (VRAMState.NORMAL_VRAM, VRAMState.LOW_VRAM)):
        return cpu_dev

    model_size = dtype_size(dtype) * parameters
    mem_dev = get_free_memory(torch_dev)
    mem_cpu = get_free_memory(cpu_dev)

    if mem_dev > mem_cpu and model_size < mem_dev:
        return torch_dev
    else:
        return cpu_dev


def maximum_vram_for_weights(device: torch.device = None) -> float:
    return get_total_memory(device) * 0.88 - minimum_inference_memory(device)


def unet_dtype(device: torch.device = None, model_params: int = 0, supported_dtypes: list[torch.dtype] = [torch.float16, torch.bfloat16, torch.float32], weight_dtype: torch.dtype = None) -> torch.dtype:
    if model_params < 0:
        model_params = 1e32
    if args.fp32_unet:
        return torch.float32
    if args.bf16_unet:
        return torch.bfloat16
    if args.fp16_unet:
        return torch.float16
    if args.fp8_e4m3fn_unet:
        return torch.float8_e4m3fn
    if args.fp8_e5m2_unet:
        return torch.float8_e5m2
    if args.fp8_e8m0fnu_unet:
        return torch.float8_e8m0fnu

    if weight_dtype in FLOAT8_TYPES:
        if supports_fp8_compute(device):
            return weight_dtype

        free_model_memory = maximum_vram_for_weights(device)
        if model_params * 2 > free_model_memory:
            return weight_dtype

    if torch.float16 in supported_dtypes and should_use_fp16(device=device, model_params=model_params):
        if weight_dtype is torch.float16:
            return torch.float16
        elif PRIORITIZE_FP16 and not (args.fast_fp16_excl_bf16 and weight_dtype is torch.bfloat16):
            return torch.float16

    for dt in supported_dtypes:
        if dt == torch.float16 and should_use_fp16(device=device, model_params=model_params):
            if torch.float16 in supported_dtypes:
                return torch.float16
        if dt == torch.bfloat16 and should_use_bf16(device, model_params=model_params):
            if torch.bfloat16 in supported_dtypes:
                return torch.bfloat16

    for dt in supported_dtypes:
        if dt == torch.float16 and should_use_fp16(device=device, model_params=model_params, manual_cast=True):
            if torch.float16 in supported_dtypes:
                return torch.float16
        if dt == torch.bfloat16 and should_use_bf16(device, model_params=model_params, manual_cast=True):
            if torch.bfloat16 in supported_dtypes:
                return torch.bfloat16

    return torch.float32


def inference_cast(weight_dtype: torch.dtype, inference_device: torch.device, supported_dtypes: list[torch.dtype] = [torch.float16, torch.bfloat16, torch.float32]) -> torch.dtype:
    if weight_dtype == torch.float32:
        return weight_dtype

    fp16_supported = should_use_fp16(inference_device, prioritize_performance=False)
    if fp16_supported and weight_dtype == torch.float16:
        return weight_dtype

    bf16_supported = should_use_bf16(inference_device)
    if bf16_supported and weight_dtype == torch.bfloat16:
        return weight_dtype

    fp16_supported = should_use_fp16(inference_device, prioritize_performance=True)
    if PRIORITIZE_FP16 and fp16_supported and torch.float16 in supported_dtypes:
        return torch.float16

    for dt in supported_dtypes:
        if dt == torch.float16 and fp16_supported:
            return torch.float16
        if dt == torch.bfloat16 and bf16_supported:
            return torch.bfloat16

    return torch.float32


def text_encoder_offload_device() -> torch.device:
    return get_torch_device() if args.gpu_only else cpu


def text_encoder_device() -> torch.device:
    if args.text_enc_device is not None:
        return torch.device(args.text_enc_device)
    if args.gpu_only:
        return get_torch_device()
    if args.cpu_text_enc:
        return cpu
    elif vram_state in (VRAMState.HIGH_VRAM, VRAMState.NORMAL_VRAM):
        if should_use_fp16(prioritize_performance=False):
            return get_torch_device()
        else:
            return cpu
    else:
        return cpu


def text_encoder_initial_device(load_device: torch.device, offload_device: torch.device, model_size: int = 0) -> torch.device:
    if load_device == offload_device or model_size <= 1024 * 1024 * 1024:
        return offload_device

    if is_device_mps(load_device):
        return load_device

    mem_l = get_free_memory(load_device)
    mem_o = get_free_memory(offload_device)
    if mem_l > (mem_o * 0.5) and model_size * 1.2 < mem_l:
        return load_device
    else:
        return offload_device


def text_encoder_dtype(device: torch.device = None, weight_dtype: torch.dtype = None) -> torch.dtype:
    if args.fp8_e4m3fn_text_enc:
        return torch.float8_e4m3fn
    if args.fp8_e5m2_text_enc:
        return torch.float8_e5m2
    if args.fp16_text_enc:
        return torch.float16
    if args.bf16_text_enc:
        return torch.bfloat16
    if args.fp32_text_enc:
        return torch.float32

    if device is None:
        device = text_encoder_device()
    if weight_dtype is torch.bfloat16 and should_use_bf16(device):
        return torch.bfloat16

    return torch.float16


def intermediate_device() -> torch.device:
    return get_torch_device() if args.gpu_only else cpu


def vae_device() -> torch.device:
    if args.vae_device is not None:
        return torch.device(args.vae_device)
    return cpu if args.cpu_vae else get_torch_device()


def vae_offload_device() -> torch.device:
    return get_torch_device() if args.gpu_only else cpu


def vae_dtype(device: torch.device = None, allowed_dtypes: list[torch.dtype] = [torch.bfloat16, torch.float32]) -> torch.dtype:
    if args.fp16_vae:
        return torch.float16
    if args.bf16_vae:
        return torch.bfloat16
    if args.fp32_vae:
        return torch.float32

    for d in allowed_dtypes:
        if d is torch.float16 and should_use_fp16(device or vae_device()):
            return d
        if d is torch.bfloat16 and should_use_bf16(device or vae_device()):
            return d

    return torch.float32


def vae_storage_dtype(device=None) -> torch.dtype:
    """Return the optional FP8 VAE storage dtype."""
    if args.fp8_e4m3fn_vae and torch.float8_e4m3fn in FLOAT8_TYPES:
        return torch.float8_e4m3fn
    if args.fp8_e5m2_vae and torch.float8_e5m2 in FLOAT8_TYPES:
        return torch.float8_e5m2

    try:
        from modules import shared

        ui_choice = getattr(shared.opts, "forge_vae_storage_precision", "Automatic")
    except Exception:
        ui_choice = "Automatic"

    if ui_choice == "FP8 E4M3FN" and torch.float8_e4m3fn in FLOAT8_TYPES:
        return torch.float8_e4m3fn
    if ui_choice == "FP8 E5M2" and torch.float8_e5m2 in FLOAT8_TYPES:
        return torch.float8_e5m2
    return vae_dtype(device)


def get_autocast_device(dev: torch.device) -> str:
    return getattr(dev, "type", "cuda")


def supports_dtype(device: torch.device, dtype: torch.dtype) -> bool:
    if dtype == torch.float32:
        return True
    if is_device_cpu(device):
        return False
    if dtype == torch.float16:
        return True
    if dtype == torch.bfloat16:
        return True
    return False


def supports_cast(device: torch.device, dtype: torch.dtype) -> bool:
    if dtype == torch.float32:
        return True
    if dtype == torch.float16:
        return True
    if dtype == torch.bfloat16:
        return True
    if is_device_mps(device):
        return False
    if dtype == torch.float8_e4m3fn:
        return True
    if dtype == torch.float8_e5m2:
        return True
    return False


def pick_weight_dtype(dtype: torch.dtype, fallback_dtype: torch.dtype, device: torch.device = None) -> torch.dtype:
    if dtype is None:
        dtype = fallback_dtype
    elif dtype_size(dtype) > dtype_size(fallback_dtype):
        dtype = fallback_dtype

    if not supports_cast(device, dtype):
        dtype = fallback_dtype

    return dtype


def device_supports_non_blocking(device: torch.device) -> bool:
    if args.force_non_blocking:
        return True
    if is_device_mps(device):
        return False
    if is_intel_xpu():
        return False
    if args.deterministic:
        return False
    return True


def cast_to(weight: torch.nn.Parameter, dtype: torch.dtype = None, device: torch.device = None, non_blocking: bool = False, copy: bool = False, *, context=None):
    if device is None or weight.device == device:
        if not copy and (dtype is None or weight.dtype == dtype):
            return weight
        with context or nullcontext():
            return weight.to(dtype=dtype, copy=copy)

    if type(weight) not in (torch.Tensor, torch.nn.Parameter, QuantizedTensor):  # GGUF
        with context or nullcontext():
            return weight.to(dtype=dtype, device=device, non_blocking=non_blocking, copy=copy)

    with context or nullcontext():
        r = torch.empty_like(weight, dtype=dtype, device=device)
        r.copy_(weight, non_blocking=non_blocking)
        return r


def cast_to_device(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype, copy: bool = False):
    non_blocking = device_supports_non_blocking(device)
    return cast_to(tensor, dtype=dtype, device=device, non_blocking=non_blocking, copy=copy)


def xformers_enabled() -> bool:
    if cpu_state is not CPUState.GPU:
        return False
    if is_intel_xpu():
        return False
    return XFORMERS_IS_AVAILABLE


def xformers_enabled_vae() -> bool:
    if cpu_state is not CPUState.GPU:
        return False
    if is_intel_xpu():
        return False
    return XFORMERS_ENABLED_VAE


def sage_enabled() -> bool:
    if cpu_state is not CPUState.GPU:
        return False
    if not is_nvidia():
        return False
    return SAGE_IS_AVAILABLE


def flash_enabled() -> bool:
    if cpu_state is not CPUState.GPU:
        return False
    if not is_nvidia():
        return False
    return FLASH_IS_AVAILABLE


def ck_enabled() -> bool:
    if cpu_state is not CPUState.GPU:
        return False
    try:
        CK_IS_AVAILABLE = ck.int8_attention_is_available()
    except Exception:
        return False
    else:
        return CK_IS_AVAILABLE and args.use_ck_attention


def pytorch_attention_enabled() -> bool:
    return ENABLE_PYTORCH_ATTENTION


def pytorch_attention_enabled_vae() -> bool:
    if is_amd():
        arch = torch.cuda.get_device_properties(get_torch_device()).gcnArchName
        if arch.startswith("gfx11"):
            return False
    return ENABLE_PYTORCH_ATTENTION


def pytorch_attention_flash_attention() -> bool:
    if ENABLE_PYTORCH_ATTENTION:
        if is_nvidia():
            return True
        if is_intel_xpu():
            return True
        if is_amd():
            return True
    return False


def force_upcast_attention_dtype() -> dict[torch.dtype, torch.dtype]:
    upcast: bool = args.force_upcast_attention

    macos_version = mac_version()
    if macos_version is not None and macos_version >= (14, 5):
        upcast = True

    return {torch.float16: torch.float32} if upcast else {}


def get_free_memory(dev: torch.device = None, torch_free_too: bool = False) -> int | tuple[int, int]:
    dev = dev or get_torch_device()

    if hasattr(dev, "type") and (dev.type == "cpu" or dev.type == "mps"):
        mem_free_total = psutil.virtual_memory().available
        mem_free_torch = mem_free_total
    else:
        if is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_active = stats["active_bytes.all.current"]
            mem_reserved = stats["reserved_bytes.all.current"]
            mem_free_xpu = torch.xpu.get_device_properties(dev).total_memory - mem_reserved
            mem_free_torch = mem_reserved - mem_active
            mem_free_total = mem_free_xpu + mem_free_torch
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_active = stats["active_bytes.all.current"]
            mem_reserved = stats["reserved_bytes.all.current"]
            mem_free_cuda, _ = torch.cuda.mem_get_info(dev)
            mem_free_torch = mem_reserved - mem_active
            mem_free_total = mem_free_cuda + mem_free_torch

            if PYNVML_IS_AVAILABLE:
                from backend.memory.pressure.physical_vram import clamp_physical_free
                mem_free_total = clamp_physical_free(mem_free_cuda, dev) + mem_free_torch

    if torch_free_too:
        return (mem_free_total, mem_free_torch)
    else:
        return mem_free_total


def cpu_mode() -> bool:
    return cpu_state is CPUState.CPU


def mps_mode() -> bool:
    return cpu_state is CPUState.MPS


def is_device_type(device: torch.device, type: str) -> bool:
    return getattr(device, "type", False) == type


def is_device_cpu(device: torch.device) -> bool:
    return is_device_type(device, "cpu")


def is_device_mps(device: torch.device) -> bool:
    return is_device_type(device, "mps")


def is_device_xpu(device: torch.device) -> bool:
    return is_device_type(device, "xpu")


def is_device_cuda(device: torch.device) -> bool:
    return is_device_type(device, "cuda")


def should_use_fp16(device: torch.device = None, model_params: int = 0, prioritize_performance: bool = True, manual_cast: bool = False) -> bool:
    if device is not None and is_device_cpu(device):
        return False

    if args.force_fp16:
        return True

    if FORCE_FP32:
        return False

    if (device is not None and is_device_mps(device)) or mps_mode():
        return True

    if cpu_mode():
        return False

    if is_intel_xpu():
        return torch.xpu.get_device_properties(device).has_fp16

    if torch.version.hip:
        return True

    props = torch.cuda.get_device_properties(device)
    if props.major >= 8:
        return True

    if props.major < 6:
        return False

    nvidia_10_series = ("1080", "1070", "titan x", "p3000", "p3200", "p4000", "p4200", "p5000", "p5200", "p6000", "1060", "1050", "p40", "p100", "p6", "p4")
    for x in nvidia_10_series:
        if x in props.name.lower():
            if WINDOWS or manual_cast:
                return True
            else:
                return False

    if manual_cast:
        free_model_memory = maximum_vram_for_weights(device)
        if (not prioritize_performance) or model_params * 4 > free_model_memory:
            return True

    if props.major < 7:
        return False

    nvidia_16_series = ("1660", "1650", "1630", "T500", "T550", "T600", "MX550", "MX450", "CMP 30HX", "T2000", "T1000", "T1200")
    for x in nvidia_16_series:
        if x in props.name:
            return False

    return True


def should_use_bf16(device: torch.device = None, model_params: int = 0, prioritize_performance: bool = True, manual_cast: bool = False) -> bool:
    if device is not None and is_device_cpu(device):
        return False

    if FORCE_FP32:
        return False

    if (device is not None and is_device_mps(device)) or mps_mode():
        if mac_version() < (14,):
            return False
        return True

    if cpu_mode():
        return False

    if is_intel_xpu():
        return torch.xpu.is_bf16_supported()

    if is_amd():
        arch = torch.cuda.get_device_properties(device).gcnArchName
        if any((a in arch) for a in AMD_RDNA2_AND_OLDER_ARCH):
            if manual_cast:
                return True
            return False

    props = torch.cuda.get_device_properties(device)

    if props.major >= 8:
        return True

    bf16_works = torch.cuda.is_bf16_supported()

    if bf16_works and manual_cast:
        free_model_memory = maximum_vram_for_weights(device)
        if (not prioritize_performance) or model_params * 4 > free_model_memory:
            return True

    return False


def supports_fp8_compute(device: torch.device = None) -> bool:
    if is_device_cpu(device):
        return False

    if SUPPORT_FP8_OPS is True:
        return True

    if not is_nvidia():
        return False

    props = torch.cuda.get_device_properties(device)
    if props.major >= 9:
        return True
    if props.major < 8:
        return False
    if props.minor < 9:
        return False

    if torch_version_numeric < (2, 3):
        return False

    if WINDOWS:
        if torch_version_numeric < (2, 4):
            return False

    return True


def supports_nvfp4_compute(device: torch.device = None) -> bool:
    if is_device_cpu(device):
        return False

    if not is_nvidia():
        return False

    props = torch.cuda.get_device_properties(device)
    if props.major < 10:
        return False

    return True


def supports_mxfp8_compute(device: torch.device = None) -> bool:
    if is_device_cpu(device):
        return False

    if not is_nvidia():
        return False

    if torch_version_numeric < (2, 10):
        return False

    props = torch.cuda.get_device_properties(device)
    if props.major < 10:
        return False

    return True


def supports_int8_compute(device: torch.device = None) -> bool:
    if is_device_cpu(device):
        return False

    if (device is not None and is_device_mps(device)) or mps_mode():
        return False

    if is_intel_xpu():
        return False

    return True


def supports_fp64(device: torch.device = None) -> bool:
    if is_device_mps(device):
        return False

    if is_intel_xpu():
        return False

    return True


def extended_fp16_support() -> bool:
    return torch_version_numeric >= (2, 7)


LORA_COMPUTE_DTYPES: dict[torch.device, torch.dtype] = {}


def lora_compute_dtype(device: torch.device) -> torch.dtype:
    if device in LORA_COMPUTE_DTYPES:
        return LORA_COMPUTE_DTYPES[device]

    if should_use_fp16(device):
        dtype = torch.float16
    else:
        dtype = torch.float32

    LORA_COMPUTE_DTYPES[device] = dtype
    return dtype


def synchronize():
    if cpu_mode():
        return
    if is_intel_xpu():
        torch.xpu.synchronize()
    elif mps_mode():
        torch.mps.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


signal_empty_cache = False


def _defer_allocator_cleanup(force=True):
    global signal_empty_cache
    if force or signal_empty_cache:
        signal_empty_cache = True
        # Allocator-only trimming cannot retire live model/transfer owners.
        # Leave the full placement cleanup pending for the next safe boundary.
        if torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()


@timed("placement/allocator cleanup")
def soft_empty_cache(force=True):
    ensure_transfer_healthy()
    if force or signal_empty_cache:
        _soft_empty_cache()


@placement_boundary(on_active=_defer_allocator_cleanup)
def _soft_empty_cache():
    global signal_empty_cache
    signal_empty_cache = False
    from backend.prefetch_runtime import release_idle_prefetch
    from modules.generation.batch.batch_resources import evict_bulk_graph
    release_idle_prefetch()
    evict_bulk_graph()
    if cpu_state is CPUState.MPS:
        torch.mps.empty_cache()
    elif is_intel_xpu():
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
    elif torch.cuda.is_initialized():
        # No PyTorch CUDA cache or pending transfer exists before initialization.
        torch.cuda.synchronize()
        # Transfers still pending at the first trim are complete now.
        release_idle_prefetch()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@placement_boundary()
def unload_model(model: "ModelPatcher") -> bool:
    index = None
    for i, p in enumerate(current_loaded_models):
        if p.model == model:
            index = i
            break

    if index is not None:
        mdl = current_loaded_models.pop(index)
        del mdl
        return True

    return False


def unload_all_models():
    for device in get_all_torch_devices():
        free_memory(1e30, device)


@placement_boundary()
def unload_models_except(models: list["ModelPatcher"], device: torch.device = None):
    """Unload every tracked model on the target device except the requested models."""
    cleanup_models_gc(target=models)
    if device is None:
        device = get_torch_device()

    keep_loaded = [loaded for loaded in current_loaded_models if loaded.model in models]
    free_memory(1e30, device, keep_loaded=keep_loaded)


# region Streams


STREAMS = {}

if args.cuda_stream is None:
    NUM_STREAMS = 0
else:
    NUM_STREAMS = int(args.cuda_stream)

if NUM_STREAMS > 0:
    logger.info("Using async weight offloading with {} streams".format(NUM_STREAMS))


def current_stream(device: torch.device):
    if device is None:
        return None
    if is_device_cuda(device):
        return torch.cuda.current_stream(device)
    elif is_device_xpu(device):
        return torch.xpu.current_stream(device)
    else:
        return None


stream_counters: dict[torch.device, int] = {}

from backend.memory.pressure.memory_pressure import PressureMonitor, transfer_limits
_HOST_PRESSURE = PressureMonitor(psutil.virtual_memory)


def host_pressure_level(force=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("memory_safeguards"):
        return 0
    try:
        level = _HOST_PRESSURE.sample(force)
    except (OSError, RuntimeError, ValueError):
        # A failed optional probe must not make generation unusable.
        return 0
    if level:
        # Shadow sources are ordinary pageable owners. The placement batch
        # independently retains in-flight copy sources until its barrier.
        from backend.memory.residency.resident_shadows import reclaim_shadows
        reclaim_shadows()
    return level


def runtime_prefetch_budget(budget):
    return transfer_limits(host_pressure_level(), NUM_STREAMS, budget)[1]


def encoder_spill_eligible(patcher):
    from backend.patcher.clip import JointTextEncoder
    if (patcher is None or type(patcher.model) is not JointTextEncoder
            or patcher.offload_device.type != "cpu" or patcher.patches
            or patcher.weight_wrapper_patches or patcher.backup
            or patcher.object_patches or patcher.object_patches_backup
            or patcher.model_options != {"transformer_options": {}}
            or getattr(patcher, "extra_model_patchers_during_sampling", None)):
        return False
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    return not any(m._forward_hooks or m._forward_pre_hooks
                   or any(name in vars(m) for name in ("forward", "_forward", "_call_impl"))
                   for m in patcher.model.modules())


def idle_denoiser_spill_eligible(patcher):
    """Only inactive exact native denoisers, never force a full unload."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("experimental_memory_optimizations"):
        return False
    from backend.patcher.base import ModelPatcher
    from backend.patcher.unet import UnetPatcher
    from backend.modules.k_model import KModel
    from backend.execution.stages.stage_architectures import stage_roots
    from backend.args import dynamic_args
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if (type(patcher) not in (ModelPatcher, UnetPatcher) or type(patcher.model) is not KModel
            or not stage_roots(patcher.model.diffusion_model)
            or patcher.offload_device.type != "cpu" or patcher.patches or patcher.backup
            or patcher.weight_wrapper_patches or patcher.object_patches or patcher.object_patches_backup
            or patcher.force_cast_weights or patcher.weight_inplace_update
            or patcher.model_options != {"transformer_options": {}}
            or getattr(patcher, "extra_model_patchers_during_sampling", None)
            or getattr(patcher, "controlnet_linked_list", None)
            or getattr(patcher, "extra_concat_condition", None) is not None
            or getattr(patcher.model.diffusion_model, "_multi_gpu_shard_devices", None)
            or dynamic_args.ref_latents or dynamic_args.is_referencing or dynamic_args.context_handler is not None
            or any(getattr(torch.nn.modules.module, name, {}) for name in
                   ("_global_parameter_registration_hooks", "_global_module_registration_hooks",
                    "_global_buffer_registration_hooks"))):
        return False
    return cache_dependencies_safe(patcher.model) and not any(
        getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
        or getattr(m, "forge_force_cast_weights", False) for m in patcher.model.modules())


def idle_spill_eligible(patcher):
    if encoder_spill_eligible(patcher) or idle_denoiser_spill_eligible(patcher):
        return True
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.patcher.base import ModelPatcher
    from backend.vae.vae_phase_policy import phase_kind
    if (not single_gpu_flag("experimental_memory_optimizations") or type(patcher) is not ModelPatcher
            or phase_kind(patcher.model) != "auxiliary" or patcher.offload_device.type != "cpu"
            or patcher.model.training or patcher.patches or patcher.weight_wrapper_patches
            or patcher.backup or patcher.object_patches or patcher.object_patches_backup
            or patcher.force_cast_weights or patcher.weight_inplace_update
            or patcher.model_options != {"transformer_options": {}}
            or getattr(patcher, "extra_model_patchers_during_sampling", None)):
        return False
    from backend.patcher.clip import JointTextEncoder
    if type(patcher.model) is JointTextEncoder:
        return False  # preserve the original encoder admission contract
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return cache_dependencies_safe(patcher.model) and not any(
        getattr(torch.nn.modules.module, name, {}) for name in
        ("_global_parameter_registration_hooks", "_global_module_registration_hooks",
         "_global_buffer_registration_hooks"))


def spill_idle_weights(patcher):
    from backend.memory.transfer.file_backed_weights import eligible_raw, plain_description, spill_weights
    from backend.operations_gguf import ParameterGGUF
    from backend.quantization.layouts.quantized_storage import packed_storage
    encoder = encoder_spill_eligible(patcher)
    denoiser = not encoder and idle_denoiser_spill_eligible(patcher)
    if not idle_spill_eligible(patcher) or patcher.pinned:
        return
    device = get_torch_device()
    if is_device_cuda(device):
        if torch.cuda.is_current_stream_capturing():
            return
        torch.cuda.synchronize(device)

    def describe(parameter):
        if not encoder and not denoiser:
            # Only exact dense VAE parameters; no packed wrapper rebuilds.
            return plain_description(parameter)
        if type(parameter) is ParameterGGUF:
            # Keep original GGUF mmap-backed weights rather than copying them.
            if parameter.baked and eligible_raw(parameter.data):
                return parameter.data, parameter.copy_with_data
            return None
        storage = packed_storage(parameter)
        if storage is not None:
            return storage.parts[0], lambda raw: torch.nn.Parameter(
                storage.rebuild((raw, *storage.parts[1:])), requires_grad=False)
        return plain_description(parameter)

    size = spill_weights(patcher.model, describe=describe)
    if size:
        logger.info("Host memory pressure: file-backed %.0f MiB of inactive %s weights",
                    size / 1024**2, "text encoder" if encoder else "denoiser" if denoiser else "VAE")


def spill_text_encoder(patcher):
    # Preserve the existing encoder-only entrypoint for external callers.
    if encoder_spill_eligible(patcher):
        spill_idle_weights(patcher)


_PIN_DRAINED_DEVICES = ContextVar("forge_pin_drained_devices", default=frozenset())


def _pin_cuda_devices(device):
    devices = {d for d in STREAMS if is_device_cuda(d)}
    if is_device_cuda(device):
        devices.add(device)
    return {torch.device("cuda", d.index if d.index is not None else torch.cuda.current_device())
            for d in devices}


def drain_pin_transfers(device):
    """Drain outstanding H2D users once before releasing registrations."""
    ensure_transfer_healthy()
    if not torch.cuda.is_initialized():
        return
    from backend.memory.transfer.weight_prefetch import prefetch_active
    for target in _pin_cuda_devices(device) - _PIN_DRAINED_DEVICES.get():
        with torch.cuda.device(target):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot release pinned weights during CUDA graph capture")
            try:
                if prefetch_active():
                    torch.cuda.synchronize(target)
                else:
                    streams = {torch.cuda.current_stream(target)}
                    for owner, owned_streams in STREAMS.items():
                        if is_device_cuda(owner) and torch.device("cuda", owner.index if owner.index is not None else torch.cuda.current_device()) == target:
                            streams.update(owned_streams)
                    for stream in streams:
                        if not stream.query():
                            stream.synchronize()
            except BaseException as error:
                quarantine((_PIN_OWNERS, STREAMS), error, "Pinned weight transfer drain")


def reclaim_host_pins():
    """Release owned registrations only at model-placement boundaries."""
    global PINNING_SUSPENDED
    from backend.memory.residency.resident_shadows import has_shadows
    from backend.single_gpu_fastpaths import single_gpu_flag
    trim_optional = single_gpu_flag("remaining_experiments")
    if not TOTAL_PINNED_MEMORY and not has_shadows() and not trim_optional:
        return 0
    pressure = host_pressure_level(force=True)
    device = get_torch_device()
    if not is_device_cuda(device) or torch.cuda.is_current_stream_capturing():
        return 0
    from backend.memory.transfer.weight_prefetch import prefetch_active
    if prefetch_active():
        return 0
    if trim_optional and pressure:
        from backend.text_processing.krea_text_cache import reclaim_prompt_caches
        from backend.model_specific.krea.krea_txt2img_cache import clear_persistent_krea_outputs
        from backend.sampling.persistent_invariants import clear_persistent_invariants
        from modules.generation.batch.batch_resources import current_bulk, evict_bulk_graph
        reclaim_prompt_caches()
        clear_persistent_krea_outputs()
        clear_persistent_invariants()
        bulk = current_bulk()
        if bulk is not None:
            bulk.conditions.clear()
            bulk.modulations.clear()
        if pressure >= 2:
            from backend.memory.transfer.prefetch_runtime import release_idle_prefetch
            release_idle_prefetch()
            evict_bulk_graph()
    if not TOTAL_PINNED_MEMORY or pressure < 2:
        return 0
    # Collect owners before the barrier. Reclaiming registrations is a
    # single placement transaction; do not query/synchronize every stream
    # again for each patcher that shares this already-drained device.
    patchers = []
    seen = set()
    devices = _pin_cuda_devices(device)
    for loaded in list(current_loaded_models):
        patcher = loaded.model
        if patcher is not None and getattr(patcher, "pinned", None) and id(patcher.pinned) not in seen:
            seen.add(id(patcher.pinned))
            patchers.append(patcher)
            devices.update(_pin_cuda_devices(getattr(patcher, "load_device", None)))
    for target in devices:
        with torch.cuda.device(target):
            if torch.cuda.is_current_stream_capturing():
                return 0
    for target in devices:
        torch.cuda.synchronize(target)
    before = TOTAL_PINNED_MEMORY
    failures = []
    token = _PIN_DRAINED_DEVICES.set(frozenset(devices))
    try:
        for patcher in patchers:
            failures.extend(patcher.unpin_all_weights(best_effort=True))
    finally:
        _PIN_DRAINED_DEVICES.reset(token)
    if failures:
        PINNING_SUSPENDED = True
        logger.warning("Host pin reclamation could not release %d registrations; new registrations suspended. Owners retained: %s",
                       len(failures), ", ".join(key for key, _ in failures[:8]))
    freed = before - TOTAL_PINNED_MEMORY
    if freed > 0:
        logger.info("Host memory pressure: made %.0f MiB of pinned weights pageable", freed / 1024**2)
    return freed


def async_transfers_enabled() -> bool:
    return args.cuda_stream is not None


ATTENTION_DTYPE_ALIGNMENT_ENABLED = False
NVFP4_EMBEDDING_ROWWISE_ENABLED = False
W4A8_EMBEDDING_ROWWISE_ENABLED = False
W4A16_EMBEDDING_ROWWISE_ENABLED = False


def set_attention_dtype_alignment():
    global ATTENTION_DTYPE_ALIGNMENT_ENABLED

    try:
        from modules import shared

        ATTENTION_DTYPE_ALIGNMENT_ENABLED = bool(getattr(shared.opts, "forge_attention_dtype_alignment_enabled", False))
    except Exception:
        ATTENTION_DTYPE_ALIGNMENT_ENABLED = False


def attention_dtype_alignment_enabled() -> bool:
    return ATTENTION_DTYPE_ALIGNMENT_ENABLED


def set_nvfp4_embedding_rowwise_enabled():
    global NVFP4_EMBEDDING_ROWWISE_ENABLED

    try:
        from modules import shared

        NVFP4_EMBEDDING_ROWWISE_ENABLED = bool(getattr(shared.opts, "forge_nvfp4_embedding_rowwise_enabled", False))
    except Exception:
        NVFP4_EMBEDDING_ROWWISE_ENABLED = False


def nvfp4_embedding_rowwise_enabled() -> bool:
    return NVFP4_EMBEDDING_ROWWISE_ENABLED


def set_w4a8_embedding_rowwise_enabled():
    global W4A8_EMBEDDING_ROWWISE_ENABLED

    try:
        from modules import shared

        W4A8_EMBEDDING_ROWWISE_ENABLED = bool(getattr(shared.opts, "forge_w4a8_embedding_rowwise_enabled", False))
    except Exception:
        W4A8_EMBEDDING_ROWWISE_ENABLED = False


def w4a8_embedding_rowwise_enabled() -> bool:
    return W4A8_EMBEDDING_ROWWISE_ENABLED


def set_w4a16_embedding_rowwise_enabled():
    global W4A16_EMBEDDING_ROWWISE_ENABLED

    try:
        from modules import shared

        W4A16_EMBEDDING_ROWWISE_ENABLED = bool(getattr(shared.opts, "forge_w4a16_embedding_rowwise_enabled", False))
    except Exception:
        W4A16_EMBEDDING_ROWWISE_ENABLED = False


def w4a16_embedding_rowwise_enabled() -> bool:
    return W4A16_EMBEDDING_ROWWISE_ENABLED


def get_offload_stream(device: torch.device):
    if device is None or not (is_device_cuda(device) or is_device_xpu(device)):
        return None
    configured = min(NUM_STREAMS, device_stream_count(args, device, NUM_STREAMS))
    count = transfer_limits(host_pressure_level(), configured, 0)[0]
    if count > 2:
        from backend.memory.transfer.prefetch_runtime import current_prefetch_session
        from backend.memory.transfer.prefetch_lookahead_policy import active_stream_count
        session = current_prefetch_session()
        timing = session.timing if session is not None and session.key is not None and session.key[1] == device else None
        count = (min(count, 2) if timing is None else
                 active_stream_count(count, timing.copy_ms, timing.compute_ms, timing.wait_ms,
                                     timing.samples, timing.wait_samples))
    if count == 0:
        return None
    if torch.compiler.is_compiling():
        return None

    stream_counter = stream_counters.get(device, 0)

    streams = STREAMS.get(device)
    if streams is not None and len(streams) != configured:
        # Static device configuration changed. Drain old streams before
        # replacing them. Live pressure only changes the active subset.
        for old in streams:
            old.synchronize()
        del STREAMS[device]
        stream_counters.pop(device, None)
        streams = None
        stream_counter = 0

    if streams is not None:
        active_stream = current_stream(device)
        selected = streams[stream_counter % count]
        selected.wait_stream(active_stream)
        stream_counters[device] = (stream_counter + 1) % count
        return selected
    if is_device_cuda(device):
        ss = []
        for _ in range(configured):
            s1 = torch.cuda.Stream(device=device, priority=0)
            ss.append(s1)
        STREAMS[device] = ss
        s = ss[stream_counter]
        s.wait_stream(current_stream(device))
        stream_counters[device] = (stream_counter + 1) % count
        return s
    elif is_device_xpu(device):
        ss = []
        for _ in range(configured):
            s1 = torch.xpu.Stream(device=device, priority=0)
            ss.append(s1)
        STREAMS[device] = ss
        s = ss[stream_counter]
        s.wait_stream(current_stream(device))
        stream_counters[device] = (stream_counter + 1) % count
        return s

    return None


def sync_stream(device: torch.device, stream):
    if stream is None:
        return
    active_stream = current_stream(device)
    if active_stream is not None:
        active_stream.wait_stream(stream)


# region Pin


from threading import RLock as _PinLock
from backend.memory.transfer.pin_ranges import PinnedRanges, pin_ranges_overlap

_PIN_LOCK = _PinLock()
PINNED_MEMORY = PinnedRanges()
# Keep the allocation itself alive even if a failed mandatory unregister
# outlives its patcher. References are removed only on successful release.
_PIN_OWNERS = {}
PINNING_ALLOWED_TYPES = "Parameter"

TOTAL_PINNED_MEMORY = 0
MAX_PINNED_MEMORY = -1
PINNING_ENABLED = bool(args.pin_shared_memory)
# Failed unregisters retain storage ownership. Do not grow the registered
# set again until all outstanding owned registrations have been released.
PINNING_SUSPENDED = False

if args.pin_shared_memory:
    if is_nvidia() or is_amd():
        # Conservative profile cap, with the existing platform limits as an upper bound.
        platform_limit = get_total_memory(torch.device("cpu")) * (0.45 if WINDOWS else 0.95)
        MAX_PINNED_MEMORY = min(platform_limit, args.pin_memory_limit_bytes)
        logger.info("Pinned Memory: {} MB".format(round(MAX_PINNED_MEMORY / (1024 * 1024))))


def discard_cuda_async_error():
    try:
        if not torch.cuda.is_available():
            return
        device = get_torch_device()
        if not is_device_cuda(device):
            return
        a = torch.tensor([1], dtype=torch.uint8, device=device)
        b = torch.tensor([1], dtype=torch.uint8, device=device)
        _ = a + b
        torch.cuda.synchronize(device)
    except Exception:
        # Clearing a pending CUDA error must not hide the original OOM.
        pass


def packed_gguf_pin_storage(tensor):
    # GGUF exposes a logical matrix shape; only register the actual original
    # packed storage, never the logical/dequantized size or a baked buffer.
    if (not getattr(args, "pin_quantized_weights", False)
            or type(tensor).__name__ != "ParameterGGUF"
            or any(getattr(args, key, None) is not None
                   for key in ("multi_gpu_devices", "parallel_cfg", "parallel_batch"))):
        return None
    from backend.operations_gguf import ParameterGGUF
    if (type(tensor) is not ParameterGGUF or tensor.device.type != "cpu"
            or tensor.gguf_cls is None or tensor.baked):
        return None
    raw = tensor.data
    if (type(raw) is not torch.Tensor or raw.dtype != torch.uint8
            or not raw.is_contiguous() or raw.storage_offset() != 0
            or raw.numel() != raw.untyped_storage().nbytes()):
        return None
    return raw


def pin_memory(tensor):
    global TOTAL_PINNED_MEMORY
    if not PINNING_ENABLED or MAX_PINNED_MEMORY <= 0:
        return False

    if type(tensor).__name__ != PINNING_ALLOWED_TYPES:
        raw = packed_gguf_pin_storage(tensor)
        if raw is None:
            return False
        tensor = raw
    return pin_raw_memory(tensor)


def pin_raw_memory(tensor):
    with _PIN_LOCK:
        return _pin_raw_memory_locked(tensor)


def _pin_raw_memory_locked(tensor):
    global TOTAL_PINNED_MEMORY
    if (not PINNING_ENABLED or PINNING_SUSPENDED or MAX_PINNED_MEMORY <= 0
            or type(tensor) not in (torch.Tensor, torch.nn.Parameter)):
        return False
    if not is_device_cpu(tensor.device):
        return False

    if tensor.is_pinned():
        return False

    from backend.memory.transfer.file_backed_weights import is_file_backed
    if is_file_backed(tensor):
        # Keep private mapped pages pageable; pinning the entire file
        # defeats its purpose and competes with bounded transfer staging.
        return False

    if not tensor.is_contiguous():
        return False

    size = tensor.numel() * tensor.element_size()
    level = host_pressure_level()
    limit = 0 if level >= 2 else MAX_PINNED_MEMORY // 2 if level == 1 else MAX_PINNED_MEMORY
    # Request-owned Torch pinned tile sources also consume physical RAM.
    from backend.memory.transfer.host_tile_ring import retained_host_ring_bytes
    if (TOTAL_PINNED_MEMORY + retained_host_ring_bytes() + size) > limit:
        return False

    # Skip pinning when host memory is low.
    virtual_memory = psutil.virtual_memory()
    ram_headroom = max(2 * 1024 * 1024 * 1024, int(virtual_memory.total * 0.05))
    available = virtual_memory.available
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
    commit = windows_commit_headroom()
    if commit is not None:
        available = min(available, commit)
    if available - size < ram_headroom:
        logger.debug("Skipping pinned-memory registration because host RAM/commit is under pressure")
        return False

    ptr = tensor.data_ptr()
    if ptr == 0 or ptr in PINNED_MEMORY or size == 0:
        return False
    # Reject overlapping registrations, including distinct views of storage.
    if pin_ranges_overlap(PINNED_MEMORY, ptr, size):
        return False

    owner = tensor.detach()
    if torch.cuda.cudart().cudaHostRegister(ptr, size, 1) == 0:
        _PIN_OWNERS[ptr] = owner
        PINNED_MEMORY[ptr] = size
        TOTAL_PINNED_MEMORY += size
        return True
    else:
        discard_cuda_async_error()

    return False


def unpin_memory(tensor):
    ensure_transfer_healthy()
    with _PIN_LOCK:
        return _unpin_memory_locked(tensor)


def _unpin_memory_locked(tensor):
    global TOTAL_PINNED_MEMORY, PINNING_SUSPENDED
    if not is_device_cpu(tensor.device):
        return False

    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()

    size_stored = PINNED_MEMORY.get(ptr, None)
    if size_stored is None:
        return False

    if size != size_stored:
        return False

    status = torch.cuda.cudart().cudaHostUnregister(ptr)
    if status == 0:
        TOTAL_PINNED_MEMORY -= PINNED_MEMORY.pop(ptr)
        _PIN_OWNERS.pop(ptr, None)
        if len(PINNED_MEMORY) == 0:
            TOTAL_PINNED_MEMORY = 0
            PINNING_SUSPENDED = False
        return True
    PINNING_SUSPENDED = True
    # Invalid argument, not registered, or unsupported operation can
    # decline optional reclamation. Never suppress a device/launch fault.
    if int(status) not in (1, 713, 801):
        raise RuntimeError(f"cudaHostUnregister failed with CUDA status {status}")
    return False


# region Conv3d


NVIDIA_CONV3D_WORKAROUND = False
try:
    if is_nvidia():
        cudnn_version = torch.backends.cudnn.version()
        if (91002 <= cudnn_version < 91500) and ((2, 9) <= torch_version_numeric <= (2, 10)):
            NVIDIA_CONV3D_WORKAROUND = True
except Exception:
    pass


# region cu130


if is_nvidia():
    device = get_torch_device()
    cuda_version = torch.version.cuda
    if device.type == "cuda" and int(cuda_version.split(".")[0]) < 13:
        capability = torch.cuda.get_device_capability(device)
        if capability >= (7, 5):
            logger.warning(f"""Warning\n
========================================================================
Your GPU has compute capability {capability} but PyTorch is using CUDA {cuda_version}
Performance might be degraded...
Please upgrade PyTorch to cu130 or newer (update your NVIDIA driver if needed)
========================================================================
            """)
