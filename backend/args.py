# https://github.com/comfyanonymous/ComfyUI/blob/v0.7.0/comfy/cli_args.py

import argparse
import enum
import warnings

from backend.multi_gpu.devices import ALL_CUDA_DEVICES, parse_cuda_indices, resolve_cuda_selection, valid_indices

parser = argparse.ArgumentParser(add_help=False)

parser.add_argument("--loglevel", type=str, default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], help="Set the logging level")
parser.add_argument("--gpu-device-id", type=int, default=None, metavar="DEVICE_ID", help="Set the id of device to use (all other devices will not be visible)")
parser.add_argument("--disable-gpu-warning", action="store_true", help="Disable the low VRAM warnings")
performance_group = parser.add_mutually_exclusive_group()
performance_group.add_argument("--disable-auto-performance", action="store_true", help="Disable automatic performance optimizations for troubleshooting")
performance_group.add_argument("--experimental", "--experimental-performance", "--experimental-comfy-memory",
                               dest = "experimental_performance", action="store_true",
                               help = "Enable newer memory, transfer, graph and compiler experiments; established guarded optimizations are automatic. --experimental-performance and --experimental-comfy-memory are compatibility aliases")
parser.add_argument("--experimental-resident-stage-graphs", action="store_true", help="With --experimental, test one dense resident Wan or Qwen21 CUDA block graph; requires target-device validation")
parser.add_argument("--experimental-staged-weight-graphs", action="store_true", help="With --experimental and --experimental-resident-stage-graphs, test a bounded fixed-address mirror of one CPU-offloaded native block")
parser.add_argument("--experimental-gds-checkpoint", action="store_true", help="With --experimental, use optional KvikIO/cuFile for eligible Linux CUDA checkpoint destinations")
parser.add_argument("--experimental-complex-adapter-bypass", action="store_true", help="With --experimental, test factorized additive LoHa/LoKr linear execution instead of dense weight merging")
parser.add_argument("--residency-plan", type=str, default=None, metavar="JSON", help="Optional trace-guided residency plan for the same checkpoint")
parser.add_argument("--aimdo", action="store_true", help="Use optional comfy-aimdo VBAR weight residency for CPU-offloaded native weights. Requires comfy-aimdo 0.6.x, PyTorch 2.8+, CUDA 12.8+ and a single CUDA device; falls back to the existing backend if unavailable or if the device feasibility test fails")

parser.add_argument("--text-enc-device", type=str, default=None, metavar="DEVICE", help='Set the device to load text encoder (e.g. "cuda:1")')
parser.add_argument("--vae-device", type=str, default=None, metavar="DEVICE", help='Set the device to load VAE (e.g. "cuda:1")')
parser.add_argument("--multi-gpu", dest="multi_gpu_devices", type=parse_cuda_indices, nargs="?", const=ALL_CUDA_DEVICES, default=None, metavar="CUDA_IDS", help="Use all visible CUDA devices by default, or a comma-separated list of additional indexes")
parser.add_argument("--multi-gpu-auto", action="store_true", help="Choose replicas or model sharding when the model loads")
parser.add_argument("--multi-gpu-sharding", action="store_true", help="Use model sharding instead of automatic multi-GPU selection")
parser.add_argument("--multi-gpu-split", choices=("balanced_memory", "prefer_primary"), default="balanced_memory", help="Choose a memory-balanced or primary-biased multi-GPU split")
parser.add_argument("--parallel-cfg", type=parse_cuda_indices, nargs="?", const=ALL_CUDA_DEVICES, default=None, metavar="CUDA_IDS", help="Evaluate CFG branches on independent GPU replicas (default: all visible CUDA devices)")
parser.add_argument("--parallel-batch", type=parse_cuda_indices, nargs="?", const=ALL_CUDA_DEVICES, default=None, metavar="CUDA_IDS", help="Split eligible CFG 1 batches across independent GPU replicas (default: all visible CUDA devices)")
parser.add_argument("--parallel-batch-adaptive", action="store_true", help="Experimentally measure and adjust the parallel batch split during sampling")
parser.add_argument("--parallel-cfg-keep-resident", action="store_true", help="Keep an idle parallel CFG replica on its GPU when possible; it remains eligible for memory eviction")

fp_group = parser.add_mutually_exclusive_group()
fp_group.add_argument("--force-fp32", action="store_true", help="Force fp32")
fp_group.add_argument("--force-fp16", action="store_true", help="Force fp16")

fpunet_group = parser.add_mutually_exclusive_group()
fpunet_group.add_argument("--fp32-unet", action="store_true", help="Store the diffusion model in fp32")
fpunet_group.add_argument("--bf16-unet", action="store_true", help="Store the diffusion model in bf16")
fpunet_group.add_argument("--fp16-unet", action="store_true", help="Store the diffusion model in fp16")
fpunet_group.add_argument("--fp8_e4m3fn-unet", action="store_true", help="Store the diffusion model in fp8_e4m3fn")
fpunet_group.add_argument("--fp8_e5m2-unet", action="store_true", help="Store the diffusion model in fp8_e5m2")
fpunet_group.add_argument("--fp8_e8m0fnu-unet", action="store_true", help="Store the diffusion model in fp8_e8m0fnu")

fpvae_group = parser.add_mutually_exclusive_group()
fpvae_group.add_argument("--fp32-vae", action="store_true", help="Store the VAE in full precision fp32")
fpvae_group.add_argument("--bf16-vae", action="store_true", help="Store the VAE in bf16")
fpvae_group.add_argument("--fp16-vae", action="store_true", help="Store the VAE in fp16 (might cause black images)")
fpvae_group.add_argument("--fp8_e4m3fn-vae", action="store_true", help="Store VAE Conv/Linear weights in fp8_e4m3fn (compute stays in the selected VAE dtype)")
fpvae_group.add_argument("--fp8_e5m2-vae", action="store_true", help="Store VAE Conv/Linear weights in fp8_e5m2 (compute stays in the selected VAE dtype)")

parser.add_argument("--cpu-vae", action="store_true", help="Run the VAE on the CPU")

fpte_group = parser.add_mutually_exclusive_group()
fpte_group.add_argument("--fp32-text-enc", action="store_true", help="Store the text encoder in fp32")
fpte_group.add_argument("--bf16-text-enc", action="store_true", help="Store the text encoder in bf16")
fpte_group.add_argument("--fp16-text-enc", action="store_true", help="Store the text encoder in fp16")
fpte_group.add_argument("--fp8_e4m3fn-text-enc", action="store_true", help="Store the text encoder in fp8_e4m3fn")
fpte_group.add_argument("--fp8_e5m2-text-enc", action="store_true", help="Store the text encoder in fp8_e5m2")

parser.add_argument("--cpu-text-enc", action="store_true", help="Run the text encoder on the CPU")

parser.add_argument("--use-ck-attention", action="store_true", help="use Comfy-Kitchen attention")
parser.add_argument("--use-pytorch-cross-attention", action=argparse.BooleanOptionalAction, default=None, help="Use the PyTorch cross attention (override sageattention/flash_attn/xformers)")
parser.add_argument("--force-xformers-vae", action="store_true", help="Force VAE to use xformers attention (meant to be used with --use-pytorch-cross-attention)")
parser.add_argument("--force-upcast-attention", action="store_true", help="Always upcast to fp32 during attention")
parser.add_argument("--force-w4a8", action="store_true", help="Always use w4a8 when loading convrot_w4a4 models")

parser.add_argument("--sage", action="store_true", help="install sageattention")
parser.add_argument("--flash", action="store_true", help="install flash_attn")
parser.add_argument("--xformers", action="store_true", help="install xformers")
parser.add_argument("--nunchaku", action="store_true", help="install nunchaku for SVDQ inference")
parser.add_argument("--pynvml", action="store_true", help="install pyNVML for accurate VRAM tracking")

parser.add_argument("--disable-sage", action="store_true", help="disable sageattention")
parser.add_argument("--disable-flash", action="store_true", help="disable flash_attn")
parser.add_argument("--disable-xformers", action="store_true", help="disable xformers")

parser.add_argument("--deterministic", action="store_true", help="Use slower deterministic algorithms when possible")

vram_group = parser.add_mutually_exclusive_group()
vram_group.add_argument("--gpu-only", action="store_true", help="Store and run everything on the GPU")
vram_group.add_argument("--highvram", action="store_true", help="Keeps models in VRAM after usage")
vram_group.add_argument("--lowvram", action="store_true", help="Split the diffusion model in parts to use less VRAM")
vram_group.add_argument("--novram", action="store_true", help="When even LOW_VRAM is still not enough")
vram_group.add_argument("--cpu", action="store_true", help="Use the CPU for everything (slow)")

parser.add_argument("--reserve-vram", type=float, default=None, metavar="GB", help="Set the amount of VRAM you want to reserve for other software (by default some amount is reserved)")
parser.add_argument("--disable-smart-memory", action="store_true", help="Aggressively offload to RAM instead of keeping models in VRAM when possible")
parser.add_argument("--force-non-blocking", action="store_true", help="Use non-blocking operations for all applicable tensors")

class _ExplicitAllocator(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.cuda_allocator = values
        namespace._explicit_cuda_allocator = True


parser.add_argument("--cuda-allocator", choices=("native", "async", "expandable"), default="native", action=_ExplicitAllocator, help="Select a CUDA allocator override (default: no override)")

# Accept old launch scripts during migration without reviving the many
# unsafe per-feature overrides or enabling unrelated experiments implicitly.
_LEGACY_SWITCHES = (
    "activation-space-lora",
    "shared-activation-quantization",
    "native-shared-int8-rows",
    "shared-qkv-output",
    "pack-int8-gate-up",
    "pack-int8-qkv",
    "segmented-int8-linear",
    "reuse-prefetch-buffers",
    "fused-denoiser-pointwise",
    "native-lumina-gqa",
    "native-krea-gqa",
    "krea-reference-cache",
    "direct-full-area-cfg",
    "vae-direct-pixels",
    "fast-image-postprocess",
    "native-token-assembly",
    "static-sigma-control",
    "qwen-intermediate-only",
    "qwen-batched-prompts",
    "flux-fused-qk-rope",
    "native-int8-mlp-activation",
    "flux-reference-cache",
    "target-only-output-head",
    "assembled-condition-cache",
    "conditioning-reconstruction-cache",
    "pin-quantized-weights",
    "nunchaku-rope-cache",
    "fused-flux-residual",
    "fused-flux-attention-assembly",
    "fused-flux-rms-rope-assembly",
    "pin-shared-memory",
)
_LEGACY_BUDGETS = (
    "invariant-cache-mib",
    "resident-denoiser-graph-mib",
    "weight-prefetch-mib",
)
for _name in _LEGACY_SWITCHES + ("cuda-malloc", "expandable-segments"):
    parser.add_argument("--" + _name, dest="_legacy_" + _name.replace("-", "_"),
                        action = "store_true", help=argparse.SUPPRESS)
for _name in _LEGACY_BUDGETS:
    parser.add_argument("--" + _name, dest="_legacy_" + _name.replace("-", "_"),
                        type = int, default=None, help=argparse.SUPPRESS)
parser.add_argument("--cuda-stream", dest="_legacy_cuda_stream", type=int, nargs="?", const=2,
                    default = None, help=argparse.SUPPRESS)


def configure_legacy_performance(parsed):
    """Translate allocator aliases; hardware policy owns retired feature controls."""
    malloc = getattr(parsed, "_legacy_cuda_malloc", False)
    expandable = getattr(parsed, "_legacy_expandable_segments", False)
    if not getattr(parsed, "_explicit_cuda_allocator", False):
        if malloc:
            parsed.cuda_allocator = "async"
        elif expandable:
            parsed.cuda_allocator = "expandable"
    legacy = [name for name in _LEGACY_SWITCHES
              if getattr(parsed, "_legacy_" + name.replace("-", "_"), False)]
    legacy += [name for name in _LEGACY_BUDGETS + ("cuda-stream",)
               if getattr(parsed, "_legacy_" + name.replace("-", "_"), None) is not None]
    if malloc or expandable:
        warnings.warn("Deprecated allocator flags: use --cuda-allocator " + parsed.cuda_allocator +
                      " (explicit --cuda-allocator wins; async wins over expandable if both old flags are present).",
                      FutureWarning, stacklevel = 1)
    if legacy:
        warnings.warn("Retired performance flags accepted but ignored: " +
                      ", ".join("--" + name for name in legacy) +
                      ". Hardware policy selects compatible paths; use --experimental only if desired.",
                      FutureWarning, stacklevel = 1)
    return parsed

parser.add_argument("--fast-fp8", action="store_true", help="torch._scaled_mm")
parser.add_argument("--fast-fp16", action="store_true", help="torch.backends.cuda.matmul.allow_fp16_accumulation")
parser.add_argument("--fast-fp16-excl-bf16", action="store_true", help="allow_fp16_accumulation (prevent RAM spike by not casting bf16 models)")
parser.add_argument("--autotune", action="store_true", help="torch.backends.cudnn.benchmark")

parser.add_argument("--mmap-torch-files", action="store_true", help="Use mmap when loading ckpt/pt files")
parser.add_argument("--disable-mmap", action="store_true", help="Don't use mmap when loading safetensors")

parser.add_argument("--ck-anima", action="store_true", help="Use ck.adaln in Anima (speed up ; change result)")
parser.add_argument("--tiled-conv2d", type=int, default=0, metavar="TILE_SIZE", choices=[0, 64, 128, 256, 512], help="reduce VAE memory usage ; increase processing time")
parser.add_argument("--enable-triton-backend", action="store_true", help="Enable the use of Triton backend in comfy-kitchen and supported GGUF K-quant layers")


class SageAttentionFuncs(enum.Enum):
    auto = "auto"
    fp16_triton = "fp16_triton"
    fp16_cuda = "fp16_cuda"
    fp8_cuda = "fp8_cuda"
    fp8_cuda_pp = "fp8_cuda++"
    sageattn3 = "sageattn3"


sage = parser.add_argument_group(description="SageAttention")
sage.add_argument("--sage-function", type=SageAttentionFuncs, default=SageAttentionFuncs.auto)


def configure_multi_gpu(parsed):
    """Expand the automatic multi-GPU option into the existing execution flags."""
    if parsed.multi_gpu_devices is None and (parsed.multi_gpu_auto or parsed.multi_gpu_sharding):
        parsed.multi_gpu_devices = ALL_CUDA_DEVICES
    if parsed.multi_gpu_devices is not None and not parsed.multi_gpu_sharding:
        parsed.multi_gpu_auto = True
        if parsed.parallel_cfg is None:
            parsed.parallel_cfg = parsed.multi_gpu_devices
        if parsed.parallel_batch is None:
            parsed.parallel_batch = parsed.multi_gpu_devices
        parsed.parallel_batch_adaptive = True
        parsed.parallel_cfg_keep_resident = True
    elif parsed.multi_gpu_sharding:
        parsed.multi_gpu_auto = False
    return parsed


def resolve_all_cuda_devices(parsed, primary, device_count):
    """Resolve all requested device sets without probing CUDA during parsing."""
    requested_all = parsed.multi_gpu_devices == ALL_CUDA_DEVICES
    for name in ("multi_gpu_devices", "parallel_cfg", "parallel_batch"):
        setattr(parsed, name, resolve_cuda_selection(getattr(parsed, name), primary, device_count))
    if requested_all and parsed.multi_gpu_devices is None:
        parsed.multi_gpu_auto = False
        if parsed.parallel_cfg is None and parsed.parallel_batch is None:
            parsed.parallel_batch_adaptive = False
            parsed.parallel_cfg_keep_resident = False
        return True
    return False


def disable_unavailable_auto_multi_gpu(parsed, primary, device_count):
    """Drop automatic multi-GPU when a requested device cannot be used."""
    selection = parsed.multi_gpu_devices
    if not parsed.multi_gpu_auto or selection is None:
        return False
    if valid_indices(selection, primary, device_count):
        return False
    parsed.multi_gpu_auto = False
    parsed.multi_gpu_devices = None
    for name in ("parallel_cfg", "parallel_batch"):
        if getattr(parsed, name) == selection:
            setattr(parsed, name, None)
    if parsed.parallel_cfg is None and parsed.parallel_batch is None:
        parsed.parallel_batch_adaptive = False
        parsed.parallel_cfg_keep_resident = False
    return True


# Legacy Python helper name; all internal callers use the N-device helper.
use_single_gpu_if_secondary_unavailable = disable_unavailable_auto_multi_gpu


args, _ = parser.parse_known_args()
configure_legacy_performance(args)
configure_multi_gpu(args)

from backend.performance.performance_profile import initialize_performance_fields

initialize_performance_fields(args)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

    import torch

    from backend.misc.context_windows import IndexListContextHandler


class _DynamicArgsMeta(type):
    def get(cls, key, default=None):
        return getattr(cls, key, default)

    def __getitem__(cls, key, default=None):
        return getattr(cls, key, default)

    def __setitem__(cls, key, value):
        setattr(cls, key, value)

    def __contains__(cls, key):
        return hasattr(cls, key)


class dynamic_args(metaclass=_DynamicArgsMeta):
    """Some parameters that are used throughout the Webui"""

    embedding_dir: "os.PathLike" = None
    """set in modules/sd_models/forge_model_reload"""
    forge_unet_storage_dtype: "torch.dtype" = None
    """set in modules/sd_models/forge_model_reload"""
    online_lora: bool = False
    """patch LoRAs on-the-fly"""
    kontext: bool = False
    """Flux Kontext"""
    edit: bool = False
    """Qwen-Image-Edit"""
    qwen21: bool = False
    """Qwen-Image-2.1"""
    nunchaku: bool = False
    """Nunchaku (SVDQ) Models"""
    klein: bool = False
    """Flux.2 Klein"""
    wan: bool = False
    """Wan 2.2"""
    pid: bool = False
    """PiD"""
    anima: bool = False
    """Anima"""
    krea2: bool = False
    """Krea 2"""
    moss: bool = False
    """Moss-Image"""
    ref_latents: list["torch.Tensor"] = []
    """Reference Latent(s) for Edit Models"""
    moss_reference_method: str = None
    """reference_latents_method for Moss-Image"""
    moss_ref_kv: "torch.Tensor" = None
    """Cached per-block reference K/V for Moss-Image isolated reference methods"""
    concat_latent: "torch.Tensor" = None
    """Input Latent for Wan 2.2 I2V"""
    lq_latent: list["torch.Tensor", "torch.Tensor"] = [None, None]
    """lq_latent & degrade_sigma for PiD"""
    context_handler: "IndexListContextHandler" = None
    """Context Handler for PiD"""
    image_slots: list[int] = None
    """Image Slots for Qwen-Image-2.1"""
    is_referencing: bool = False
    """Appending Reference Latent(s) (by. ImageStitch)"""
    ops: str = None
    """Operations for the Diffusion Model"""
    last_extra_generation_params: dict[str, str] = {}
    """Infotext captured during `get_learned_conditioning`"""
    loading_refiner: bool = False
    """Do not reset when loading Refiner"""

    @classmethod
    def reset(cls):
        if cls.loading_refiner:
            return

        cls.ref_latents.clear()
        cls.moss_reference_method = None
        cls.moss_ref_kv = None
        cls.concat_latent = None
        cls.lq_latent = [None, None]
        cls.context_handler = None
        cls.image_slots = None

    @classmethod
    def can_reference(cls) -> bool:
        return any(getattr(cls, key) for key in ("kontext", "edit", "qwen21", "klein", "wan", "anima", "krea2", "moss"))
