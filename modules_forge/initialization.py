import os
import sys

from modules.timer import startup_timer

INITIALIZED = False


def initialize_forge():
    global INITIALIZED
    if INITIALIZED:
        return

    INITIALIZED = True

    # region Comfy
    # https://github.com/Comfy-Org/ComfyUI/blob/v0.10.0/main.py

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"

    if os.name == "nt":
        os.environ["MIMALLOC_PURGE_DELAY"] = "0"

    # endregion

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "modules_forge", "packages"))

    from backend.args import args

    if args.gpu_device_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_device_id)
        print("Set device to:", args.gpu_device_id)

    from modules_forge.cuda_malloc import configure_cuda_allocator, get_torch_version

    # Idempotent for launch.py; also covers direct initialization callers.
    configure_cuda_allocator(args)
    startup_timer.record("cuda allocator configuration")

    if "rocm" in get_torch_version():
        # https://github.com/Comfy-Org/ComfyUI/blob/v0.10.0/main.py
        os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        os.environ["OCL_SET_SVM_SIZE"] = "262144"

    from backend import aimdo_runtime

    if args.aimdo:
        aimdo_runtime.initialize_early(args)
        startup_timer.record("aimdo early init")

    from backend import memory_management

    startup_timer.record("memory_management")

    import torch
    import torchvision  # noqa: F401

    startup_timer.record("import torch")

    device = memory_management.get_torch_device()
    torch.zeros((1, 1)).to(device, torch.float32)
    memory_management.soft_empty_cache(force=True)

    if args.aimdo:
        aimdo_runtime.initialize_device(device)
        startup_timer.record("aimdo device init")

    startup_timer.record("warmup")

    from modules_forge.shared import diffusers_dir

    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = diffusers_dir

    if "HF_DATASETS_CACHE" not in os.environ:
        os.environ["HF_DATASETS_CACHE"] = diffusers_dir

    if "HUGGINGFACE_HUB_CACHE" not in os.environ:
        os.environ["HUGGINGFACE_HUB_CACHE"] = diffusers_dir

    if "HUGGINGFACE_ASSETS_CACHE" not in os.environ:
        os.environ["HUGGINGFACE_ASSETS_CACHE"] = diffusers_dir

    if "HF_HUB_CACHE" not in os.environ:
        os.environ["HF_HUB_CACHE"] = diffusers_dir

    startup_timer.record("diffusers_dir")

    from modules_forge import patch_basic

    patch_basic.patch_all_basics()

    startup_timer.record("patch basics")

    from backend.huggingface import process

    process()

    startup_timer.record("decompress tokenizers")
