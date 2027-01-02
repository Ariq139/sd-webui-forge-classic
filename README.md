<h1 align="center">Stable Diffusion WebUI Forge - Neo</h1>

<p align="center"><sup>
[ <a href="https://github.com/Ariq139/sd-webui-forge-classic/tree/neo"><b>Neo</b></a> | <a href="docs/guides/instructions.md">Instructions</a> | <a href="https://github.com/Haoming02/sd-webui-forge-classic/tree/classic#stable-diffusion-webui-forge---classic">Upstream Classic</a> ]
</sup></p>

<p align="center"><img src="html/ui.webp" width=768 alt="UI"></p>

<blockquote><i>
<b>Stable Diffusion WebUI Forge</b> is a platform on top of the original <a href="https://github.com/AUTOMATIC1111/stable-diffusion-webui">Stable Diffusion WebUI</a> by <ins>AUTOMATIC1111</ins>, to make development easier, optimize resource management, speed up inference, and study experimental features.<br>
The name "Forge" is inspired by "Minecraft Forge". This project aims to become the Forge of Stable Diffusion WebUI.<br>
<p align="right">- <b>lllyasviel</b><br>
<sup>(paraphrased)</sup></p>
</i></blockquote>

"**Neo**" mainly serves as a continuation for the "`latest`" version of Forge, which was built on [Gradio](https://github.com/gradio-app/gradio) `4.40.0` before lllyasviel became too busy... Additionally, this fork is focused on optimization and usability, with the main goal of being able to run the latest popular models via an easy-to-use GUI.

This repository extends [Haoming02's Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic) with additional models, memory and inference improvements, and generation workflow features while retaining the upstream foundation.

[Installation](#installation) · [Features](#features) · [Optimizations](#optimizations) · [Commandline](#commandline) · [Attention functions](#attention-functions) · [Removed features](#removed-features) · [Issues & requests](#issues--requests)

> [!Note]
> ### Neo additions created by Codex
> These additions were created by Codex at the maintainer's request. They are Neo-specific and may change:
>
> - **Gradio UI migration:** Migrated to Gradio 5.29, while keeping the UI's functionality and behaviour.

> - **Settings navigation:** searchable and clickable settings panels, collapsible category groups, open/close-all controls, restored option descriptions, and safer handling of inactive controls.
> - **LTX-2.3 Video:** `ltx2` UI preset integration for text-to-video and image-to-video generation, optional audio, CPU offload, VAE tiling, and PrunaVAED decoder support. See the [LTX Video guide](docs/guides/ltx-video.md).
> - **Ideogram 4:** native Diffusers text-to-image page and `ideogram` UI preset with flow scheduling, prompt upsampling, offload, and VAE tiling. See the [Ideogram 4 guide](docs/guides/ideogram4.md).
> - **Extra Networks:** simple-list mode, optional cards and grouping, preset-aware group priority/open state, automatic search, improved LoRA metadata/category detection, metadata view/edit handling, and safer default LoRA insertion weights.
> - **Backend improvements:** additional GGUF dequantization coverage and Comfy-inspired VAE/offload handling.
>
> For baseline model downloads and parameters, use the upstream [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) and [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References) pages. For the basic role of text encoders and VAEs, see the [Transformers Qwen3 documentation](https://huggingface.co/docs/transformers/main/en/model_doc/qwen3) and [Diffusers VAE documentation](https://huggingface.co/docs/diffusers/main/en/api/models/autoencoderkl).

## Installation

0. Install **[git](https://git-scm.com/downloads)**
1. Clone the Repo
    ```bash
    git clone https://github.com/Ariq139/sd-webui-forge-classic sd-webui-forge-neo --branch neo
    ```

2. Setup Python

<details>
<summary>Recommended Method</summary>

- Install **[uv](https://github.com/astral-sh/uv#installation)**
- Set up **venv**
    ```bash
    cd sd-webui-forge-neo
    uv venv venv --python 3.13 --seed
    ```
- Add the `--uv` flag to `webui-user.bat`

</details>

<details>
<summary>Deprecated Method</summary>

- Install **[Python 3.13.12](https://www.python.org/downloads/release/python-31312/)**
    - Remember to enable `Add Python to PATH`

</details>

3. **(Optional)** Configure [Commandline](#commandline)
4. Launch the WebUI via `webui-user.bat`
5. During the first launch, it will automatically install all the requirements
6. Once the installation is finished, the WebUI will start in a browser automatically

The bundled Windows and Linux user launch scripts opt into the experimental memory profile and optional AIMDO support. See [Commandline](#commandline) for how to change these settings or use the automatic profile instead.

> [!Tip]
> - For **AMD**, refer to <a href="https://github.com/CS1o/Stable-Diffusion-Info/wiki/Webui-Installation-Guides#amd-forge-neo-with-rocm"><ins>CS1o</ins> 's Guide</a>
> - For **Linux** and **macOS**, refer to the [upstream Unix guide](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix)
> - For **Docker** (`Nvidia` / `AMD`), refer to [Docker](docker/)

> [!Tip]
> Check out [upstream Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations) for how to install `git`, `uv`, and `FFmpeg`

## Features

> Most base features of the original [Automatic1111 Webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) should still function

### Supported models and formats

- [X] Support [Moss-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
- [X] JSON Builder (for `Moss-Image`)
- [X] Support **Moss-Image-Edit**
    - require specific [LoRA](https://huggingface.co/chinoll/Moss-Image-Edit)
- [X] Support [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [X] Support [Krea 2](https://huggingface.co/krea/Krea-2-Turbo)
- [X] Support **Krea 2 Identity Edit**
    - require specific [LoRA](https://civitai.com/models/2761113/krea-2-identity-edit)
- [X] Support [Anima 2B](https://huggingface.co/circlestone-labs/Anima) / [Anima 2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) / [Anima 3.8B](https://huggingface.co/lylogummy/Anima-3.8B)
    - automatically map LoRA / Controllllite for 2.9B & 3.8B
    - `qwen35_4b` adapter requires [Extension](https://github.com/GumGum10/forge-anima-3.8B)
- [X] Support **Anima Edit**
    - require specific [LoRA](https://civitai.com/models/2650553/anima-edit)

- [X] Support [Flux.2-Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
    - `4B` / `9B` (**not** `FLUX.2-Dev`)

> [!Note]
> To toggle between `img2img` and `reference` for Models with Edit capability, refer to **Settings/Stable Diffusion**

- [X] Support **Anima RGBA**
    - require specific [LoRA & VAE](https://huggingface.co/localai0301/Anima-RGBA)

> [!Tip]
> Set `img2img_background_color` to `(255, 255, 255)` to support `img2img` for transparent image

- [X] Support [PiD 1.5](https://huggingface.co/nvidia/PiD)
    - `sdxl` / `qwen` / `flux1` / `flux2` (**not** `PixelDiT`)
    - use `PiD Integrated` to automatically upscale after generation
- [X] Support [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)

- [X] Support [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
    - `14B` (**not** `5B`)
    - use `Refiner` to achieve **High Noise** / **Low Noise** switching

> [!Important]
> To export a video, you need to have **[FFmpeg](https://ffmpeg.org/)** installed

- [X] Support [Mugen](https://huggingface.co/CabalResearch/Mugen)
    - display the `Shift` slider for `xl` preset in **Settings/Preset Editor**

- [X] Support advanced **SDXL** models

> [!Note]
> - **v-prediction:** `state_dict` must include "`v_pred`"
> - **Zero Terminal SNR:** `state_dict` must include "`ztsnr`"
> - **Rectified Flow:** the model must include "`rectified`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) / [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)

> [!Note]
> To be detected as an **Edit** model, the model must include both "`qwen`" and "`edit`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Flux Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)

> [!Note]
> To be detected as a **Kontext** model, the model must include "`kontext`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Nunchaku](https://github.com/nunchaku-tech/nunchaku) (`SVDQ`) Models (**Deprecated**)
    - `flux-dev`, `flux-krea`, `flux-kontext`, `qwen-image`, `qwen-image-edit`, `z-image-turbo`
    - only `Flux` and `Qwen` support LoRA currently
    - see [Commandline](#by-neo)
- [X] Support [Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)
- [X] Support [Chroma1-HD](https://huggingface.co/lodestones/Chroma1-HD)
- [X] Support **MixedPrecision** Models
    - `fp4mixed` / `fp8mixed` / `mxfp8` / `nvfp4` / `fp8_scaled` / `int8_convrot` / `convrot_w4a4` / `asym_w4a8_int8` / `w6a8_int8`

- [X] Support [Flux.2-Small-Decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/blob/main/full_encoder_small_decoder.safetensors) & [Qwen2D VAE](https://huggingface.co/Anzhc/Qwen2D-VAE/blob/main/Qwen2D_VAE.safetensors)

- [X] Support **Ideogram 4** through its native Diffusers pipeline
    - text-to-image, prompt upsampling, sampler recipes and custom guidance schedules
    - shared UI preset, dedicated page and [model instructions](docs/guides/ideogram4.md)
- [X] Support **LTX-2.3** through its native Diffusers pipeline
    - text-to-video, image-to-video, audio generation and optional PrunaVAED decoder
    - full and distilled sampling, with optional two-stage latent upscaling/refinement using compatible local components
    - shared UI preset, dedicated page and [video instructions](docs/guides/ltx-video.md)
- [X] Extend supported quantized model loading
    - native `awq_w4a16` layouts, additional packed INT8 execution and GGUF paths
    - support compatible prequantized native Diffusers checkpoints and optional experimental NF4 quantization for the Ideogram/LTX pipelines

> [!Note]
> Ideogram and LTX use complete Diffusers model directories and their own pipeline options. Standard Forge checkpoint, sampler, module and extension controls do not all apply. Experimental on-load NF4 requires additional packages and compatible CUDA/offload settings.

> [!Tip]
> See upstream [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) for where to get each model and the accompanying modules

> [!Tip]
> See upstream [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References) for how to use each model and the recommended parameters

### Reference editing and video inputs

- [X] Implement `ImageStitch Integrated`
    - support multi-image inputs for **Edit** models
    - support FirstLastFrameToVideo for `Wan 2.2`
- [X] Enforce Reference Resize
    - **Edit** models resize image inputs to 1 megapixel by default
    - adjust in **Settings/Stable Diffusion**

- [X] Improve reference/edit workflows and model-aware controls
    - selectable reference behavior, reference resize options and architecture-aware model detection
    - include an in-app guide and [combined reference and video instructions](docs/guides/instructions.md)
- [X] Streamline img2img, inpainting and video workflows
    - direct edit-strength and inpaint starting points, effective mask previews and validated source/mask handling
    - source replacement clears old masks; visible eraser and normal gallery-to-editor actions
    - dedicated [Video generation page](docs/guides/instructions.md#video-generation) for Wan and LTX, with integrated first/last-frame conditioning where supported, editable duration/frames/FPS, native advanced controls and session clip history

### Presets and interface

- [X] **[New]** Rewrite Preset System
    - now save the checkpoint/module selection and parameters for each Preset
    - support multiple Presets per architecture
        - **e.g.** `Turbo` vs `Base`
    - modify with **Settings/Preset Editor**

> [!Note]
> This overrides the `UI Defaults` for the controlled parameters

- [X] Enforce Resolution Steps
    - dimensions must be multiples of `64` by default
    - adjust in **Settings/System**
- [X] Implement alternative Prompt Box layouts
- [X] Support TAESD / TAEHV live preview for all models
- [X] Support video previews for ExtraNetworks
- [X] Checkpoint cards now also apply preferred Text Encoder & VAE
- [X] Automatically determine the optimal row count for `X/Y/Z Plot`

- [X] Add a **VRAM Mode** selector in the main model controls
    - Automatic / High VRAM / Normal VRAM / Low VRAM / No VRAM
    - explicit launch overrides remain authoritative
- [X] Improve model and preset management
    - model-aware control visibility and synchronized native-pipeline settings
    - remember checkpoint, external modules, weight-storage dtype and generation parameters
- [X] Revamp Extra Networks
    - compact list or thumbnail-card views, model-family categories and preset-aware ordering
    - configurable Tree/Dirs browser, related-category auto-opening and filtering
- [X] Improve Settings navigation and prompt-style editing
    - searchable, collapsible settings pages and revised style dialogs
- [X] Implement **workspace and generation result recovery**
    - optional per-browser prompt, control and view persistence
    - task-specific recovery after refresh or reconnect without automatically submitting a new job
    - configurable result lifetime; recovery data remains bounded and server restart clears it
- [X] Implement improved live results and mobile galleries
    - selectable Haoming-style or Forge-style live results, with a separate completed-images gallery
    - browse, inspect, save or send completed images; paginated result recovery for large galleries
    - overall/current-batch progress, mobile-friendly controls and video playback

### Runtime and performance

- [X] Support [uv](https://github.com/astral-sh/uv) package manager
    - drastically speed up installation
    - require **manually** installing [uv](https://github.com/astral-sh/uv/releases)
    - see [Commandline](#by-neo)
- [X] Support [SageAttention](https://github.com/thu-ml/SageAttention), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [ComfyKitchenAttention](https://github.com/Comfy-Org/comfy-kitchen), `fp16_accumulation`
    - see [Commandline](#by-neo)
- [X] Implement [Radial Attention](https://github.com/mit-han-lab/radial-attention)
    - speed up `Wan 2.2`
    - require **manually** installing [SpargeAttn](https://github.com/thu-ml/SpargeAttn)
- [X] Implement [Sol-Attn](https://arxiv.org/abs/2607.24027), [Spark-Attn](https://arxiv.org/abs/2611.24256)
    - speed up `Wan 2.2`
- [X] Implement fast `state_dict` switching for Refiner
    - enable in **Settings/Refiner**
- [X] Implement [Spectrum](https://github.com/hanjq17/Spectrum) and [ForecastCache](https://github.com/Comfy-Org/ComfyUI/pull/18626)
    - speed up inference
- [X] Implement `torch.compile`
    - speed up inference after compilation
    - require `triton`
- [X] Implement tiled `Conv2d` for VAE
    - reduce memory usage; reduce speed
    - see [Commandline](#by-neo)

- [X] Implement **automatic performance profiles**
    - select eligible optimizations according to device, model format, VRAM, host RAM and runtime capabilities
    - optional experimental profile and automatic-performance opt-out; see [performance settings](docs/performance/single-gpu-performance.md)
- [X] Implement unified adaptive CUDA OOM recovery
    - shared checkpoint, placement and conditioning recovery with request-aware workspace budgeting
    - bounded retries, VAE recovery and failed-job cleanup; no universal fixed reserve or silent precision reduction
- [X] Support **AIMDO / Dynamic VRAM** (Experimental)
    - native VBAR mapping for eligible CPU-offloaded weights, shared workspace admission and pressure-based reclamation
    - optional package with real device feasibility checks and ordinary backend fallback when unsupported
    - see the [CLI arguments guide](docs/guides/arguments.md)
- [X] Support optional multi-GPU execution
    - separate text encoder and VAE devices, memory-aware replicas or model sharding
    - experimental parallel CFG, adaptive parallel batch splitting and configurable placement
- [X] Support FP8 VAE weight storage
    - configurable E4M3FN or E5M2 storage while retaining the selected compute dtype
- [X] Add native Diffusers pipeline memory and compute options
    - model/group/sequential CPU offload, automatic VAE tiling, prompt embedding cache, selectable attention and optional denoiser compilation

> [!Note]
> These optimizations are individually guarded. Some are experimental, single-device only or limited to specific layouts and execution modes. Unsupported paths retain their existing fallbacks. Full hardware, numerical parity and performance validation is still in progress.

### Generation and image processing

- [X] Implement RescaleCFG
    - reduce burnt colors; mainly for `v-pred` checkpoints
    - enable in **Settings/UI Alternatives**
- [X] Implement MaHiRo
    - alternative CFG calculation; improve prompt adherence
    - enable in **Settings/UI Alternatives**
- [X] Implement DeGrid
    - remove VAE artifacts
- [X] Implement [Epsilon Scaling](https://github.com/comfyanonymous/ComfyUI/pull/10132)
    - enable in **Settings/Stable Diffusion**
- [X] Implement full precision calculation for `Mask blur` blending
    - enable in **Settings/img2img**
- [X] Support loading upscalers in `half` precision
    - speed up; reduce quality
    - enable in **Settings/Upscaling**
- [X] Support running tile composition on GPU
    - enable in **Settings/Upscaling**
- [X] Support (short) videos in **Extras** tab
- [X] Add support for `.avif`, `.heif`, and `.jxl` image formats

- [X] Implement **[Prompt Randomizer Integrated](extensions-builtin/sd_forge_prompt_randomizer/README.md)**
    - nested/weighted/numbered choices, local wildcards, dynamic wildcard paths and balanced, seeded or true-random distributions
    - configurable positive/negative prompt prefixes and suffixes, plus an in-UI wildcard browser and full file management (view, copy, create, edit, remove)
    - support per-image prompt variations, style insertion with `{preset}`, and independent positive/negative/Hires prompts
    - preserve resolved prompts and randomizer metadata for PNG Info and selected-image Hires/upscale reuse
- [X] Implement **Generate forever**
    - set Batch Count to `0` or use the Generate context menu
    - stop after the current batch, keep bounded results and display generation progress
- [X] Improve large-batch generation and output management
    - memory-aware microbatching for eligible native workloads, compatible adapter grouping and aligned image/seed/source ordering
    - configurable grid skipping, bounded/paginated grids and completed-image retention
    - retain ordinary batch and callback behavior for unsupported scripts
- [X] Extend native pipeline API support
    - dedicated Ideogram and LTX generation, task interruption and native video result endpoints
    - generation metadata, saved image/video outputs and preset integration
- [X] Improve video export
    - stream frames through FFmpeg instead of accumulating a second full frame buffer; support native video/audio workflows

- [X] Implement **Batched Conditioning**
    - encode multiple prompts before offloading the text encoder
    - support `X/Y/Z Plot`, `Prompt Matrix`, `Prompts from File or Textbox`
    - enable in **Settings/Optimizations**

### ControlNet and LoRA

- [X] Update **LLLite** Controlnet
    - [SDXL](https://huggingface.co/kohya-ss/controlnet-lllite/tree/main) / [Anima](https://huggingface.co/kohya-ss/Anima-LLLite/tree/main)
    - support `MultiDiffusion`
- [X] Support **Union** Controlnet
    - [SDXL](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) / [Chenkin](https://civitai.com/models/2527960/chenkin-unicontrol-xl)
- [X] Support **Region** Controlnet
    - [Anima](https://huggingface.co/Sen-sou/Anima-LLLite-Regional-Controlnet)
    - use the **Region** mode to create color masks
- [X] Implement **LoRA Control**
    - require **on-the-fly** LoRA
    - require syntax `<lora:name:[w1@t1, w2@t2, ...]>`
    - see [comment](https://github.com/Haoming02/sd-webui-forge-classic/issues/1439#issuecomment-5539099537) for example

- [X] Extend LoRA Control and prompt-randomizer integration
    - randomized adapter names, strengths and complete schedules from choices or wildcards
    - split incompatible per-image adapter configurations into compatible batches
    - restore scheduled strengths between passes, model changes, interruption and request exit
- [X] Improve adapter compatibility and metadata
    - model-aware key mapping, LoRA category detection and revision-aware activation reuse
    - bounded native LoRA merging and optional additive LoHa/LoKr bypass for supported layouts

## Optimizations

### Backend, loading and inference

- [X] **[Comfy]** Rewrite the Backend *(`memory_management.py`, `ModelPatcher`, `attention.py`, etc.)*
- [X] Fix memory leak when switching checkpoints
- [X] Speed up model loading
- [X] Improve timer logs
- [X] Fix automatic `Tiled VAE` fallback
- [X] Fix `Tiling` for SD1 and SDXL
- [X] Pad conditioning for SDXL
- [X] Optimize certain operations for `VAE`
- [X] Improve memory management
- [X] Unload all models on `OutOfMemory`
- [X] Update the implementation of LoRAs
- [X] Improve inference speed
- [X] Improve non-Nvidia support

- [X] Improve automatic hardware and memory admission
    - per-device capability checks, physical VRAM/host RAM and Windows commit accounting, adaptive transfer limits and optional allocator selection
    - bounded host pinning, idle resource reclamation and memory-pressure-aware CPU/file-backed weight retention
- [X] Reduce checkpoint loading memory and preparation overhead
    - metadata-first safetensors planning, deferred/consuming component loading, read-once detection, ordered and bounded parallel reads
    - preserve eligible packed GGUF storage, tile conversion/remapping and optionally read supported Linux checkpoints directly into GPU storage
    - cache model-fit plans, file identities, hashes and LoRA key maps
- [X] Improve model residency and transfer execution
    - measured placement priorities, trace-guided plans, adaptive prefetch/lookahead, deferred demand pinning, reusable staging arenas and transfer-buffer pools
    - retain audited CPU originals, reuse compatible packed projections and release cold weights/caches under pressure
    - share transfer ownership, backing-storage alias checks and safe retirement across ordinary transfers and AIMDO
- [X] Optimize text encoder memory and conditioning
    - gather only requested dense and supported quantized/GGUF embedding rows, preserve storage/output dtype and skip unused encoder tails where eligible
    - reuse tokenization, prompt prefixes, hidden states, conditioning and compatible projected features
    - improve warm encoder placement, text batching and model-revision invalidation
- [X] Optimize denoiser memory and inference
    - share immutable conditioning, modulation, RoPE and eligible text/reference KV across denoising steps; use bounded host tiers where appropriate
    - adaptive stage residency, bounded token/activation workspaces and earlier release of intermediate tensors
    - optional native resident-block and fixed-address staged-weight CUDA graphs
- [X] Improve attention and native compute
    - native grouped-query attention, implicit causal masks, mixed-dtype alignment option and shape/device-aware attention selection
    - packed QKV/MLP projections, shared activation quantization, native INT8 and GGUF kernels, bounded dequantization and tiled GEMM fallback
    - optional fused normalization, rotary, pointwise and projection paths; preserve ordinary paths for unsupported layouts
- [X] Improve native VAE memory and execution
    - phase-selective encoder/decoder residency, guarded stage prefetch and temporal feature-cache lifetimes
    - adaptive chunk/tile recovery, bounded overlap-stripe blending, asynchronous output transfer and direct CPU pixel conversion
- [X] Improve adapter memory and execution
    - tile dense/packed merge workspaces, reuse eligible merged weights, and evaluate compatible additive adapters in activation space
    - keep scheduled/online adapter lifetimes and cache invalidation consistent
- [X] Improve model and pipeline transitions
    - coordinated cache cleanup and offload, strong ownership during retirement, safe incomplete-placement rollback and conservative CPU-initial checkpoint retry
    - shared adaptive workspace accounting and allocation-error classification; distinguish host exhaustion and fatal device/context failures
- [X] Improve native Ideogram/LTX execution
    - bounded prompt caching, low-host-memory offload paths, model lifecycle cleanup and refinement workspace management

> [!Tip]
> For performance profiles and public controls, see [Single-GPU performance](docs/performance/single-gpu-performance.md). Performance depends on the workload and hardware; no universal speedup or OOM-free guarantee is claimed.

### Image processing and generation

- [X] Remove duplicated upscaler codes

- [X] Update [spandrel](https://github.com/chaiNNer-org/spandrel)
    - support new upscaler architectures

> [!Note]
> Put every upscaler (`.pth` / `.safetensors`) inside the `ESRGAN` folder

> [!Tip]
> Check out [OpenModelDB](https://openmodeldb.info/) for where to get upscalers

- [X] Optimize upscaler logics
- [X] Optimize certain operations in `Spandrel`
- [X] Improve color correction
- [X] Update the implementation for `X/Y/Z Plot`
- [X] Update the implementation for `Soft Inpainting`
- [X] Update the implementation for `MultiDiffusion`
- [X] Update the implementation for `uni_pc` and `LCM` samplers

- [X] Reduce large-batch host memory usage
    - bounded latent/pixel retention, saved-image references instead of retaining decoded copies, and optional native denoiser/VAE co-residency when both fit
    - bounded asynchronous PNG saving for eligible jobs and atomic file publication
- [X] Reduce image and video output overhead
    - reuse output buffers, stream video frames, cache bounded thumbnails and avoid redundant image copies

### Interface and workflow

- [X] No longer create the UI twice when using `--api`
- [X] Restore the ability to drag-and-drop images onto `gr.Image` that already contains image
- [X] Improve `ForgeCanvas`
    - brush adjustments
    - customization
    - deobfuscate
    - eraser
    - hotkeys
    - mobile friendly
- [X] Streamline model sorting
- [X] Streamline Model Refresh
    - clicking refresh in Quicksettings will now also update `Hires. fix`, `Refiner`, and `X/Y/Z Plot` dropdowns
- [X] Revamp settings
    - improve formatting
    - update descriptions
- [X] Revamp extensions
    - improve formatting
    - now pull from 3rd-party index
- [X] Check for Extension updates in parallel
- [X] Move `embeddings` folder into `models` folder
- [X] Infotext Rewrite
    - allow switching Models and Modules
    - save `emphasis` properly
    - correct default values
- [X] ControlNet Rewrite
    - change Units to `gr.Tab`
    - improve `masks` & `buttons`
    - remove multi-inputs, as they are "[misleading](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/932)"
- [X] Checkpoint Merger Rewrite
    - update ui
    - support modern models
- [X] Refiner Rewrite
    - update ui
    - improve tooltips
    - implement `Refiner CFG Scale`

- [X] Optimize UI responsiveness and result delivery
    - binary private previews, adaptive/background polling, optional CPU RGB preview decoding and bounded thumbnail caches
    - avoid redundant DOM work, metadata parsing, token-counter requests and preview encoding
    - shared Extra Networks indexes, cached file metadata and optional lazy loading of built-in pages
- [X] Improve application scheduling and configuration
    - fairer queue handoff, event-driven worker wakeup and fewer redundant allocator trims
    - reduce repeated preset updates and identical configuration writes while preserving extension callbacks

### Installation and maintenance

- [X] No longer `git` `clone` any repository on fresh install
- [X] No longer install `open-clip`
- [X] No longer reinstall `onnxruntime`
- [X] Speed up launch time
- [X] Remove unused `cmd_args`
- [X] Remove unused `args_parser`
- [X] Remove unused `shared_options`
- [X] Remove legacy codes
- [X] Fix some typos
- [X] Lint & Format
- [X] Update `Pillow`
    - faster image processing
- [X] Update `protobuf`
    - faster `insightface` loading
- [X] Update `gguf`
    - support new quant types

- [X] Update to latest PyTorch
    - `torch==2.15.0+cu134`

> [!Note]
> If your GPU does not support the latest PyTorch, manually [install](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations#older-pytorch) older version of PyTorch

- [X] Update some packages to newer versions
- [X] Update recommended Python to `3.13.15`
- [X] many more... :tm:

- [X] Update native pipeline dependencies and UI components
    - Gradio 5.29, Diffusers 0.39, Transformers 5.14 and compatible supporting packages
- [X] Restructure fork-specific implementations into subsystem packages
    - preserve Haoming's original file locations and legacy imports for future upstream synchronization
    - keep guides and benchmark/diagnostic tools organized

## Commandline

> These flags can be added after the `set COMMANDLINE_ARGS=` line in the `webui-user.bat` *(in the same line ; separate each flag with space)*

> [!Tip]
> Use `python launch.py --help` to see all available flags

- `--xformers`: Install the `xformers` package to speed up generation

> [!Warning]
> `xformers` does **not** support `RTX 50s`

- `--port`: Specify a server port to use
    - defaults to `7860`
- `--api`: Enable [API](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API) access

### By Neo

#### Memory and allocation

- Automatic optimizations are selected independently by backend, compute capability, runtime facilities, VRAM and RAM (including older CUDA GPUs). Multiple visible GPUs do not disable single-device optimizations; selected multi-GPU jobs use device-local policies and existing placement planning.

- `--experimental`: Enable additional guarded memory, transfer, graph and compute experiments
    - `--experimental-performance` and `--experimental-comfy-memory` are compatibility aliases
- `--disable-auto-performance`: Disable automatic performance admission for troubleshooting; remove `--experimental` when using this flag
- `--cuda-allocator native|async|expandable`: Select an explicit CUDA allocator override
- `--residency-plan PATH`: Use an optional trace-guided placement plan for the matching checkpoint
- `--aimdo`: Enable optional AIMDO/VBAR weight residency
    - requires an audited `comfy-aimdo` 0.6.x version (documented: 0.6.2), PyTorch 2.8+, CUDA 12.8+ and compatible single-device execution
    - install the optional package in the Forge Python environment, for example `venv\Scripts\python.exe -m pip install comfy-aimdo==0.6.2` on Windows
- `--cuda-malloc` and `--expandable-segments`: Legacy aliases for the async and expandable allocator choices
- `--cuda-stream` and `--pin-shared-memory`: Legacy compatibility flags; automatic performance policy now manages streams and pinning

The checked-in user launch scripts include `--experimental --aimdo --pynvml --cuda-allocator native` (plus `--uv` on Linux). Remove the two experimental opt-ins to use the established automatic profile without AIMDO. The optional package is not required for ordinary execution.

- `--multi-gpu [CUDA_IDS]`: Use all visible CUDA GPUs by default, or specify additional indexes (e.g. `1,2,3`); automatically choose replicas or model sharding
- `--multi-gpu-auto` / `--multi-gpu-sharding`: Select automatic planning or explicit model sharding
- `--multi-gpu-split balanced_memory|prefer_primary`: Choose a split policy
- `--parallel-cfg [CUDA_IDS]` / `--parallel-batch [CUDA_IDS]`: Independent replica execution across all visible or explicitly selected GPUs
- `--parallel-batch-adaptive` / `--parallel-cfg-keep-resident`: Adaptive split and optional replica retention
- `--text-enc-device DEVICE` / `--vae-device DEVICE`: Explicit component placement
- See the [Multi-GPU guide](docs/guides/multi-gpu.md) and [Neo CLI arguments guide](docs/guides/arguments.md) for the full fork-specific argument reference.

> [!Note]
> Distributed execution is optional. Not every native optimization, quantization layout or model is compatible with multiple devices.

#### Package installation

- `--uv`: Replace the `python -m pip` calls with `uv pip` to massively speed up package installation
    - require **uv** to be installed first *(see [upstream Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations))*
- `--uv-symlink`: Same as above; but additionally pass `--link-mode symlink` to the commands
    - significantly reduce installation size (`~7 GB` to `~100 MB`)
- `--uv-local-cache`: Same as above; but additionally set `UV_CACHE_DIR` to a `.uv-cache` folder within WebUI directory
    - speed up installation on non-default drive *(**i.e.** not `C:` on Windows)*
    - allow clean uninstallation by simply deleting the WebUI directory

> [!Important]
> `symlink` means it will directly access the packages from the cache folder instead of copying the packages over ; refrain from clearing the cache when using this option

#### Model library paths

- `--model-ref`: Points to a central `models` folder that contains all your models
    - said folder should contain subfolders like `Stable-diffusion`, `Lora`, `VAE`, `ESRGAN`, etc.

> [!Important]
> This simply **replaces** the `models` folder rather than adding on top of it

- `--forge-ref-a1111-home`: Point to an Automatic1111 installation to load its `models` folders
    - **i.e.** `Stable-diffusion`, `text_encoder`, etc.

- `--forge-ref-comfy-home`: Point to a ComfyUI installation to load its `models` folders
    - **i.e.** `diffusion_models`, `clip`, etc.
- `--forge-ref-comfy-yaml`: Point to the ComfyUI `extra_model_paths.yaml` to load its configurations
    - **i.e.** `base_path`, `checkpoints`, etc.

#### Optional backends

- `--sage`: Install the `sageattention` package to speed up generation
    - will also attempt to install `triton` automatically
- `--flash`: Install the `flash_attn` package to speed up generation
- `--nunchaku`: Install the `nunchaku` package to inference SVDQ models

#### Compute and precision

- `--fast-fp8`: Use the `torch._scaled_mm` function when the model type is `float8_e4m3fn`
- `--fast-fp16`: Enable the `allow_fp16_accumulation` option
- `--fast-fp16-excl-bf16`: Same as above; Does not cast `bf16` models into `fp16`
- `--autotune`: Enable the `torch.backends.cudnn.benchmark` option
    - this is slower in my experience...
- `--tiled-conv2d`: Replace `Conv2d` ops with tiled variants
    - has greater reduction for **SD1** and **SDXL** VAE; less for **Wan** VAE
    - `64` / `128` / `256` / `512`
- `--force-w4a8`: Always load `convrot_w4a4` models in `w4a8` format instead
    - improve quality

- `--fp8_e4m3fn-vae` / `--fp8_e5m2-vae`: Select FP8 VAE weight storage without forcing FP8 compute
- `--experimental-resident-stage-graphs`: Opt into additional resident-block CUDA graphs with `--experimental`
- `--experimental-staged-weight-graphs`: Opt into bounded staged-weight graphs; requires both experimental and resident-stage-graph flags
- `--experimental-complex-adapter-bypass`: Test factorized additive LoHa/LoKr execution with `--experimental`
- `--experimental-gds-checkpoint`: Test optional direct Linux CUDA checkpoint reads with `--experimental` and compatible KvikIO/cuFile support

#### Presets

- `--disable-preset`: Remove the specified Preset(s) from the dropdown and editor
- `--sort-preset`: Sort the Preset dropdown alphabetically

#### Attention and VRAM telemetry

- `--use-ck-attention`: Use the Comfy-Kitchen attention to speed up generation
    - override other attention packages
- `--ck-anima`: Speed up inference for Anima (change result)
- `--enable-triton-backend`: Enable the use of Triton backend in `comfy-kitchen` and `gguf`
    - *might* speed up inference
- `--pynvml`: Use the NVIDIA Management Library to determine the actual amount of free VRAM
    - prevent system freeze when running other programs

- `--use-pytorch-cross-attention`: Explicitly prefer PyTorch attention instead of the optional attention packages

## Attention Functions

> [!Note]
> The `--xformers`, `--flash`, and `--sage` args are only responsible for installing the packages, **not** whether its respective attention is used *(this also means you can remove them once the packages are successfully installed)*

> [!Caution]
> Do **not** just blindly install all of them <br>
> Nowadays the native PyTorch `scaled_dot_product_attention` is usually as fast, and also more stable

**Forge Neo** tries to import the packages and automatically choose the first available attention function in the following order:

1. `SageAttention`
2. `FlashAttention`
3. `xformers`
4. `PyTorch`
5. `Basic`

Explicit attention selections and compatible hardware/model-specific paths can override this order. Ideogram and LTX expose their own native attention selector.

> [!Tip]
> To skip a specific attention, add the respective disable arg such as `--disable-sage`

## Removed Features

- [X] SD2
- [X] SD3
- [X] Forge Spaces
- [X] Hypernetworks
- [X] CLIP Interrogator
- [X] Deepbooru Interrogator
- [X] Textual Inversion Training
- [X] Some built-in Extensions
- [X] Some built-in Scripts
- [X] Some Samplers & Schedulers
- [X] Some Compatibility Settings
- [X] Stealth Infotext
- [X] `spandrel-extra-arches` Support
    - manually install the package to use `CodeFormer`
- [X] General Forge `bitsandbytes` Support
    - optional NF4 support is limited to the separate native Diffusers pipelines
- [X] `DirectML` Support
- [ ] `Nunchaku` Support

## Issues & Requests

- **Issues** about removed features will simply be ignored
- **Issues** that is obviously user-error will simply be ignored
- **Issues** regarding **AMD** GPU will simply be ignored
- **Issues** running non-official models will simply be ignored
    - do not just randomly download every single finetune/quant you find
- **Issues** about 3rd-party Extensions will simply be ignored
    - extension should support the UI, not the other way around
- **Issues** caused by [StabilityMatrix](https://github.com/LykosAI/StabilityMatrix) will simply be ignored
    - only open an Issue if you can reproduce it on a clean install following the official [Installation](#installation) instruction

> [!Caution]
> - If you post **NSFW** images/videos, you will immediately be banned
>     - the sole discretion is on me ; if you are unsure, just generate `cats` and `dogs`...

## Credits

> [!Tip]
> Project: [Forge Neo](https://github.com/Ariq139/sd-webui-forge-classic/tree/neo) · [Neo instructions](docs/guides/instructions.md) · [Upstream wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki) · [Upstream FAQ](https://github.com/Haoming02/sd-webui-forge-classic/issues/414)

<p align="center">
Special thanks to <b>AUTOMATIC1111</b>, <b>lllyasviel</b>, and <b>comfyanonymous</b>, <b>kijai</b>, <b>city96</b>, <br>
along with the rest of the contributors, <br>
for their invaluable efforts in the open-source image generation community
</p>

<p align="right">
<sub><i>
Support Haoming with a <a href="https://ko-fi.com/Haoming">Coffee</a> ☕~
</i></sub>

<sub><i>
Support Haoming via <a href="https://paypal.me/hmgamingdonation">PayPal</a> 💳~
</i></sub>
</p>

## Agent access (MCP)

Forge Neo includes an optional, dependency-free MCP adapter for trusted
local agents and authenticated remote clients. It is disabled by default.
Enable it only on an installation whose models, extensions and generation
settings you trust.

1. Generate a random secret (for example, `python -c "import secrets; print(secrets.token_hex(32))"`).
2. Set the environment variable `FORGE_MCP_TOKEN` to that secret before
   starting Forge. Keep it out of prompts, URLs, committed config and logs.
3. Add `--api --forge-mcp` to your normal launch arguments, or use
   `--nowebui --forge-mcp` for API-only operation. The API and MCP run on
   the same configured host/port (normally 7860 with WebUI, 7861 API-only).
4. Connect an MCP client to `http://127.0.0.1:7860/mcp` using
   `Authorization: Bearer <your token>`.

For stdio-only clients, run the following from the Forge repository root
using the client's subprocess configuration (with the same environment
secret). This is a lightweight proxy to the running Forge instance, not a
second inference process:

```sh
python -m modules.api.mcp --url http://127.0.0.1:7860/mcp
```

For remote use, keep Forge on a private/loopback interface and put an
authenticated TLS reverse proxy or private tunnel in front of the MCP
endpoint. Explicitly set `FORGE_MCP_HOSTS` to the allowed external hostnames
(without paths; optional ports) and, only for browser clients, set
`FORGE_MCP_ORIGINS` to exact allowed origins. The default accepts loopback
hosts and rejects browser origins. The bearer token is a single trusted
operator credential, not OAuth or a multi-tenant permission system.
Do not expose an unauthenticated ordinary Forge API or WebUI publicly.
The MCP endpoint does not change existing REST authentication.

Tools: `list_models`, `list_loras`, `get_memory`, `generate_image`,
`edit_image`, `generate_video`, `upscale_image`, `get_progress`,
`cancel_job`, `get_result`. Select the model and preset in Forge first;
agents cannot install models, change global settings, run scripts, or
choose arbitrary filesystem destinations. Prompt LoRA tags use the normal
installed LoRA system. The video tool uses the dedicated Wan and LTX-2
workflows; Wan supports optional first/last image conditioning and an
installed refiner. Agent video requests have conservative frame and
dimension limits independent of the unrestricted UI.

Generation submissions return a private job handle immediately. Poll
`get_progress` until complete, then call `get_result`. Images can be
returned as MCP image content; large media uses the authenticated
`/mcp/media/<job_id>/<index>` download route. Result references
(`forge://media/...`) can be reused as image inputs. No arbitrary file
paths or input URLs are accepted. Jobs share the existing Forge queue;
cancellation is scoped to the submitted task. The adapter has a bounded
queue and retains completed result handles for up to one hour, subject
to its result budget. Handles disappear on restart; existing Forge
output files follow normal Forge retention. A disconnected client does
not automatically cancel an already submitted job.

The JSON-response MCP transport supports the 2025-03-26, 2025-06-18,
2025-11-25 and 2026-07-28 protocol revisions with static tool discovery.
It does not implement OAuth discovery, SSE subscriptions, or the MCP
Tasks extension; job handles are ordinary Forge tool results.
