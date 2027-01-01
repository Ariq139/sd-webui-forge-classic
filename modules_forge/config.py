from typing import Final

always_disabled_extensions: Final[list[str]] = [
    "sd-webui-controlnet",
    "multidiffusion-upscaler-for-automatic1111",
    # Legacy integrated scripts bypass Neo's placement/graph ownership:
    # compile mutates global Dynamo policy and the live denoiser,
    # NeverOOM bypasses the model registry's unload transaction,
    # RadialAttention replaces the process-global Wan attention function.
    "sd_forge_compile",
    "sd_forge_neveroom",
    "sd_forge_radial",
]
