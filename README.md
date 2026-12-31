# Stable Diffusion WebUI Forge — Neo

An optimization-focused fork of [Haoming02's Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), built on the familiar AUTOMATIC1111 interface. Run modern image, reference-editing and video models with a shared UI, hardware-aware inference, and memory management designed for constrained GPUs as well as larger systems.

<p align="center">
  <img src="html/ui.webp" width="900" alt="Forge Neo WebUI preview">
</p>

[Installation](#installation) · [Supported models](#supported-models) · [Performance](#performance-and-memory) · [Launch arguments](#launch-arguments) · [Workflows](#generation-and-interface) · [Documentation](#documentation)

## Highlights

- **Modern models:** SD 1.x, SDXL, FLUX, Z-Image, Anima, Krea 2, Qwen-Image, MOSS-Image, Wan, and more, plus native Diffusers pages for Ideogram 4 and LTX-2.3.
- **Unified memory:** shared model placement, offloading, prefetch, adaptive CUDA OOM recovery, and phase-aware text encoder, denoiser and VAE execution.
- **Dynamic VRAM:** optional AIMDO/VBAR residency for eligible offloaded native weights, coordinated with the existing PyTorch allocator.
- **Quantized inference:** native mixed-precision and GGUF loading, packed-weight kernels and bounded low-memory fallback paths.
- **Generation workflow:** per-model presets, reference editing, prompt randomization, scheduled LoRA, infinite generation, resumable result delivery and mobile-friendly galleries.
- **Upstream-friendly development:** Haoming's original file locations are retained; fork-specific implementations live in dedicated subsystem packages.

## Supported models

| Family | Available workflows / variants |
| --- | --- |
| Stable Diffusion | SD 1.x, SDXL, SDXL refiner; advanced SDXL prediction and noise schedules |
| FLUX | FLUX.1, including Kontext; FLUX.2-Klein 4B and 9B, including reference editing (not FLUX.2-Dev) |
| Z-Image | Z-Image family |
| Anima | 2B, 2.9B and 3.8B; compatible edit/RGBA adapters and LLLite ControlNet |
| Krea 2 | Image generation and Identity Edit with the required adapter |
| Qwen-Image | Qwen-Image, Qwen-Image-Edit and Qwen-Image-2.1 |
| MOSS-Image | MOSS-Image, JSON builder and adapter-based editing |
| Lumina / Chroma / Mugen | Lumina-Image-2.0, Chroma1-HD and Mugen |
| PiD 1.5 | Image upscaling for supported SDXL, Qwen, FLUX.1 and FLUX.2 variants; integrated post-generation upscale (not PixelDiT) |
| Wan 2.2 | 14B text-to-video and image-to-video, first/last-frame input and high/low-noise refiner switching (not 5B) |
| Ideogram 4 | Native Diffusers text-to-image; optional prompt upsampling |
| LTX-2.3 | Native Diffusers text-to-video and image-to-video; optional audio and PrunaVAED decoder |

Use the matching checkpoint, text encoder and VAE for each architecture. Edit variants may require specific LoRAs or model-path naming conventions. Some Anima 3.8B adapters require an additional extension.

- [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) — model files and matching components
- [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References) — example parameters and workflows
- [Reference editing and video instructions](docs/guides/INSTRUCTIONS.md) — Neo-specific usage

Ideogram and LTX use separate native Diffusers pipelines, not Forge's standard checkpoint execution path. Their generic VAE, text-encoder, quantization and sampler controls are restricted accordingly. Model support does not imply that every model, resolution, frame count or checkpoint format fits in 8 GB VRAM.

## Installation

### Windows

Install [Git](https://git-scm.com/downloads), a compatible GPU driver and Python 3.13 (or use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install Python and create the virtual environment).

```bash
git clone --branch neo https://github.com/Ariq139/sd-webui-forge-classic.git sd-webui-forge-neo
cd sd-webui-forge-neo
```

Optional uv environment setup:

```bash
uv venv venv --python 3.13 --seed
```

Run `webui-user.bat`. The launcher prepares the environment and installs the required packages. Open the local URL printed in the console (normally `http://127.0.0.1:7860`).

To use uv for dependency installation on Windows, add `--uv` to the launch arguments.

### Linux

Install Git, uv and the appropriate GPU runtime/driver, then:

```bash
git clone --branch neo https://github.com/Ariq139/sd-webui-forge-classic.git sd-webui-forge-neo
cd sd-webui-forge-neo
uv venv venv --python 3.13 --seed
./webui-user.sh
```

The Linux user script includes `--uv`. If using pip instead, remove that flag and configure a compatible Python environment.

**Platform notes:** the current launcher targets Python 3.13 and defaults to a CUDA 13.4 PyTorch build. Older NVIDIA GPUs and non-CUDA platforms may require a different PyTorch installation. See the upstream [Unix guide](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix), [Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations), and [Docker instructions](docker/README.md). Install [FFmpeg](https://ffmpeg.org/) for video export.

### Models and updates

| Folder | Files |
| --- | --- |
| `models/Stable-diffusion/` | Checkpoints, UNets, DiTs, complete native Diffusers model directories |
| `models/text_encoder/` | External text encoders |
| `models/VAE/` | VAEs and compatible optional decoders |
| `models/Lora/` | LoRA adapters |
| `models/ESRGAN/` | Upscalers |

Existing A1111 and ComfyUI model libraries can also be referenced through the supported model-path arguments. See the [workflow guide](docs/guides/INSTRUCTIONS.md) before mixing components.

Update a clean checkout with `git pull --ff-only` and restart the launcher. Preserve your custom launch arguments and settings when updating.

## Performance and memory

Neo selects compatible paths using the active device, GPU capability, VRAM, host RAM, runtime features, model layout and workload. The main development target is single-GPU inference, especially GPUs in the 8 GB class such as the RTX 3060 Ti.

### Native memory and execution

| Subsystem | Implemented features |
| --- | --- |
| Checkpoint loading | Metadata-first safetensors planning, consuming component loading, bounded direct reads, ordered/parallel pread, native quantization recognition and lower-peak GGUF conversion |
| Text encoders | Selective CPU embedding rows for dense and supported packed tables, preserved embedding storage dtype, scoped placement, prefix reuse and guarded intermediate-layer shortcuts |
| Denoisers | Adaptive group residency, bounded lookahead and reusable staging buffers, shared invariants, projection packing, eligible fused kernels and model-specific attention/MLP paths |
| VAEs | Encode/decode phase placement, bounded batch retry, tiled execution, stripe-based blending, optional stage prefetch and direct CPU pixel output |
| LoRA | Bounded merge workspaces, activation-space execution for eligible adapters, request-scoped caching, scheduled/randomized adapter support and revision-aware invalidation |
| Model transitions | Shared cache invalidation, transfer ownership, safe teardown, CPU-initial checkpoint retry and adaptive placement recovery |

The automatic profile includes established guarded optimizations. Newer paths such as stage prefetch, expanded residency, tiled workspaces, graph capture and optional kernels are admitted individually by the experimental profile. Unsupported layouts and execution modes retain ordinary implementations.

### Adaptive CUDA OOM recovery

Recovery is shared across eligible native model loading and conditioning paths rather than tied to one architecture. The retry budget considers model/request geometry, observed workspace usage, failed allocation size and live memory accounting, including reclaimable AIMDO pages. It preserves required reserve floors rather than imposing a universal 4 GiB workspace.

Eligible allocation failures receive bounded cleanup and a conservative retry. Failed sampling is **not** automatically restarted; unsafe extension, mutable-adapter and distributed paths retain their existing restrictions. Fatal CUDA context or uncertain transfer-ownership errors are surfaced rather than treated as ordinary recoverable OOMs.

### AIMDO / Dynamic VRAM

`--aimdo` enables an optional VBAR residency manager for eligible CPU-offloaded native weights. It maps and reuses resident pages on demand, reclaims idle mappings under pressure, and retires mappings safely on model changes. Fully resident weights and unsupported layouts continue through the normal backend.

Requirements: a compatible single NVIDIA CUDA device, PyTorch 2.8+, CUDA 12.8+, and an audited `comfy-aimdo` 0.6.x release. The documented version is 0.6.2.

Install into the existing Forge virtual environment:

**Windows**

```bat
venv\Scripts\python.exe -m pip install comfy-aimdo==0.6.2
```

**Linux**

```bash
venv/bin/python -m pip install comfy-aimdo==0.6.2
```

AIMDO is not a mandatory dependency. Startup performs a real device feasibility probe; if the package or supported runtime is unavailable, Forge falls back to its native memory path. Successful admission does not guarantee a performance improvement. VBAR pages still use physical VRAM, and CPU source weights still consume host memory.

[Detailed AIMDO implementation and limitations](docs/architecture/BATCH_E_AIMDO.md)

### Quantization and compute

- GGUF and native mixed precision, including supported FP8, MXFP8, NVFP4, INT8, ConvRot, AWQ W4A16 and asymmetric W4A8 layouts. Supported kernels and fallbacks depend on the exact format and GPU.
- Bounded packed-weight decoding and linear fallbacks reduce large intermediate allocations without requiring a checkpoint conversion.
- Native PyTorch SDPA and optional SageAttention, FlashAttention, xformers, Comfy-Kitchen and Triton paths.
- Optional FP8 VAE **weight storage** precision, with computation in the selected VAE compute dtype.
- Optional multi-GPU replication/sharding, separate text encoder/VAE devices, and experimental parallel CFG/batch execution. Single-device optimizations are not universally available in distributed mode.
- Legacy Nunchaku/SVDQ support is deprecated; it is not the focus of the new native memory paths.

Precision selection remains explicit. Optimizations that change kernel or batch shapes may change floating-point rounding. No universal speedup, VRAM saving, or bitwise parity is claimed.

## Launch arguments

The repository's user launch scripts enable the recommended experimental configuration:

**Windows — `webui-user.bat`**

```bat
set COMMANDLINE_ARGS=--experimental --aimdo --pynvml --cuda-allocator native
```

**Linux — `webui-user.sh`**

```bash
export COMMANDLINE_ARGS="--uv --experimental --aimdo --pynvml --cuda-allocator native"
```

| Argument | Purpose |
| --- | --- |
| `--experimental` | Admit compatible newer memory and execution optimizations |
| `--aimdo` | Opt in to optional VBAR weight residency |
| `--pynvml` | NVIDIA physical VRAM telemetry |
| `--cuda-allocator native` | Explicit native PyTorch CUDA allocator |
| `--disable-auto-performance` | Disable automatic performance optimizations for troubleshooting |
| `--residency-plan PATH` | Optional checkpoint-specific trace-guided residency |
| `--cuda-allocator async` / `expandable` | Alternative allocator overrides; choose only one |
| `--multi-gpu [CUDA_ID]` | Request a second CUDA device |
| `--text-enc-device DEVICE` / `--vae-device DEVICE` | Explicit component placement |

For troubleshooting, first remove `--experimental` and `--aimdo`. Leaving performance flags unset uses the automatic profile. For a baseline comparison, also add `--disable-auto-performance`. Keep only the installer and platform-specific arguments you need.

Additional **opt-in experiments** (not enabled by the bundled user scripts):

- `--experimental-resident-stage-graphs` — additional supported resident block graphs.
- `--experimental-staged-weight-graphs` — bounded fixed-address staged graphs; requires the resident stage graph option and experimental profile.
- `--experimental-complex-adapter-bypass` — alternative factorized LoHa/LoKr execution.
- `--enable-triton-backend` — supported Comfy-Kitchen and GGUF kernels.
- `--experimental-gds-checkpoint` — optional Linux GPU-direct checkpoint reads with KvikIO/cuFile.

Do not enable every experimental backend indiscriminately. Use `python launch.py --help` in the Forge environment for the complete current argument list. Legacy performance switches may be accepted as compatibility aliases; the automatic policy now manages most per-feature budgets.

[Performance profiles and hardware admission](docs/performance/single_gpu_performance.md)

## Generation and interface

- **Presets:** save checkpoint, modules and generation parameters per architecture, with multiple custom presets for a model family.
- **Reference/edit workflows:** ImageStitch Integrated, multiple image inputs, reference resize controls and model-specific edit adapters.
- **Prompt Randomizer:** nested choices, weighted/numbered selection, local wildcards, preset insertion and per-image LoRA randomization. [Syntax and examples](extensions-builtin/sd_forge_prompt_randomizer/README.md).
- **LoRA Control:** scheduled strengths using `<lora:name:[w1@t1,w2@t2]>` with on-the-fly LoRA.
- **Batch and infinite generation:** memory-aware batch planning, bounded gallery/grid handling, optional prompt lookahead, and stop-after-current-batch controls where supported.
- **Workspace recovery:** browser-local workspace persistence, private task recovery, completed-image delivery, and paged or full galleries. Recovery data is bounded, expires, and does not survive a server restart.
- **Live previews:** normal Haoming-style results or a separate completed-images gallery, overall/current-batch progress and reduced redundant polling.
- **Settings and Extra Networks:** Gradio 5.29, searchable collapsible settings, model/LoRA list and card views, filtering, metadata editing and preset-aware model grouping.
- **Integrated tools:** ControlNet/LLLite, region and union variants, Spectrum with Forecast Cache, PiD upscale, MultiDiffusion, Hires fix, refiner, inpainting, Extras and checkpoint merging.

The native Ideogram and LTX workflows have their own limits; not every standard generation control or extension applies. Neo retains upstream API/import compatibility where supported, but third-party extension compatibility is not guaranteed. Inherited removals such as SD2/SD3, Forge Spaces, Hypernetworks, textual-inversion training, bitsandbytes and DirectML remain outside the supported scope.

## Documentation

| Guide | Description |
| --- | --- |
| [General instructions](docs/guides/INSTRUCTIONS.md) | Model folders, editing and video workflows |
| [Edit models](docs/guides/EDIT_MODELS.md) | Reference-based image generation |
| [Ideogram 4](docs/guides/IDEOGRAM4.md) | Native image pipeline |
| [LTX-2.3 video](docs/guides/LTX_VIDEO.md) | Native video pipeline and optional decoder |
| [Automatic memory safeguards](docs/performance/automatic_memory_safeguards.md) | Guarded memory behavior |
| [Single-GPU performance](docs/performance/single_gpu_performance.md) | Profiles, flags and validation |
| [AIMDO / VBAR](docs/architecture/BATCH_E_AIMDO.md) | Runtime integration and ownership |
| [Unified memory roadmap](docs/development/unified_memory_roadmap_progress.md) | Batch A–E implementation history |
| [Architecture and relocation map](docs/architecture/module_map.md) | Upstream-compatible package layout |
| [Upstream synchronization](docs/development/upstream_merge_2026_12_30.md) | Most recent merged Haoming changes and conflict resolutions |

### Project structure

```text
backend/            Inference, model loading, kernels, memory and execution
modules/            Generation, application, UI and API integration
modules_forge/      Forge initialization and native pipeline integrations
extensions-builtin/ Bundled generation and postprocessing extensions
javascript/         Browser UI and workspace logic
docs/               Guides, architecture, performance and validation
tools/              Benchmarks, diagnostics and maintenance
tests/              Regression fixtures
```

Fork-specific code is grouped under subsystem packages while upstream-owned paths remain intact. Legacy moved-module imports resolve to canonical implementations rather than separate copies of runtime state.

## Development status and reporting issues

This fork contains active experimental work. Batch A–E and AIMDO implementations are present, but full RTX 3060 Ti acceptance, cross-model numerical parity, extension coverage and performance benchmarks remain outstanding. Earlier AIMDO GPU feasibility checks were reported on an RTX 4050 Laptop GPU; they do not establish target-GPU or full-pipeline performance. The recent upstream merge was source-reviewed, not runtime-validated.

When reporting a problem, include the commit, GPU/VRAM, driver, PyTorch version, model and component formats, launch arguments, generation settings and complete traceback. Compare against the automatic profile with AIMDO disabled when investigating experimental-path failures. Use this fork's [issue tracker](https://github.com/Ariq139/sd-webui-forge-classic/issues) for fork-specific regressions.

## Credits and license

Based on [Haoming02's Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic), [lllyasviel's Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge), and [AUTOMATIC1111's Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui). Thanks to ComfyUI, Comfy-Org, kijai, city96, and the open-source model, kernel and extension contributors whose work powers these integrations.

See [LICENSE](LICENSE) for repository licensing. Models, optional native packages and extensions may have their own licenses.
