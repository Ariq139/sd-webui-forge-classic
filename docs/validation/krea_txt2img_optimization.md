# Krea 2 txt2img: bounded single-GPU denoiser execution

## Scope

This follow-up targets ordinary native Krea txt2img on a single GPU.
The sampler entry point establishes a request-local admission scope using
actual scheduled conditioning tensors, native model/processing types,
callback and patch constraints. It does not enable these paths in
`sample_img2img`, reference conditioning, high-resolution second passes,
sharded/replica execution, or custom sampling paths. Existing fallback
behavior remains authoritative.

## Automatic paths

- Native INT8 SwiGLU can reuse an exclusively owned gate activation instead
  of creating another full-width intermediate; release gate/up owners before
  the down projection. Packed aliases and patched/custom projections retain
  the ordinary path.
- Persistent denoiser-side text-fusion cache: CPU only, 48 MiB / 16 entries.
  Reuse is keyed by actual tensor bytes, model revision, exact dependency
  weight identities/versions, precision and geometry, rather than nominal
  prompt or sampler names. Scope/weight changes can conservatively miss.
- Sampling reservations inspect the maximum actual scheduled token count,
  include main-block and twelve-tap text-fusion working sets, and never
  lower the previous reserve. The constrained batch estimate keeps its
  prior 1024-token floor.
- Prefetch can look past resident blocks to the next offloaded block within
  three stages. Original timing hysteresis, byte caps and actual live
  activation headroom remain authoritative.
- Single-image compact GQA allocation failures can use the existing grouped
  attention, then smaller query tiles, preserving all keys and head groups.

## Explicit experiments

All three require `--experimental-performance`; hardware admission selects compatible paths.

| Flag | Implementation |
| --- | --- |
| Bounded SwiGLU | Stage each native INT8 gate/up/down projection once; tile token-axis computation. One request-forward reusable hidden buffer is capped at 32 MiB. Native INT8 storage/math is retained, but changing GEMM row shapes can change kernel rounding or performance. |
| Partial graph | CFG1 batch-one partial CUDA graph of a single fully GPU-resident versioned native block, using the existing budgeted replay slot. No offloaded weights are moved just to capture. The opt-in graph disables block prefetch for that forward and suppresses incompatible local features; capture errors propagate rather than silently retry an invalid CUDA stream. |
| Modulation cache | CPU LRU (16 MiB / 128 entries) for the global timestep embedding and projection, keyed by exact timestep values, output geometry, precision and dependency stamps. Per-block modulation additions remain native. |

The persistent caches share a 64 MiB global output cap, respect Persistent
Cond Cache and explicit cache clearing, and decline under host pressure.
They do not cache approximate timesteps, denoiser outputs, or modified
conditioning. Optional tiled and cached execution declines on unsupported
layouts or typed allocation failures. The new graph is released when its
sampler finishes; it is not persisted across generations.

## Verification required on the actual RTX 3060 Ti

Run a baseline vs each experiment separately, with the same model, prompt,
seed, CFG, scheduler, resolution, batch count and batch size. Record total
generation time, per-step sampling time, peak allocated/reserved VRAM,
CPU RAM, PCIe transfer time, output error and image-quality differences.
Cover 768/1024/high resolution, short/long and scheduled prompts, warm
repeated generations, changed checkpoint/LoRA, interruption, OOM recovery,
and switching to/from img2img. The CPU tests exercise the helper arithmetic,
memory bounds and scheduling rules, not the CUDA kernels or live server.
No performance improvement or CUDA compatibility is claimed before this
paired validation.

## Unified experimental profile

The Krea experiments are controlled by `--experimental-performance`.
Hardware and request admission choose compatible implementations. Encoder activation
quantization remains disabled to preserve conditioning precision. The hybrid tool
remains a separate offline operation. Multimodal preparation now encodes reference
VAE latents before loading the full text/vision encoder when admitted. Persistent
reference latent caching remains disabled until deterministic VAE behavior is verified.
