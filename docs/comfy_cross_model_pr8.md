# PR #8: cross-model ComfyUI adaptations

This is an additive follow-up to 54ccc405. It does not change
backend/performance_profile.py, automatic performance flags, checkpoint
formats or the public generation interface.

## Implementation

| Change | Forge scope | Admission / fallback |
| --- | --- | --- |
| Lazy CFG accumulation and broadcast uniform weights | Shared native 4D sampler, including SD 1.5 / SDXL and applicable DiT image models | remaining_experiments; no graph or model wrapper; preserve regional masks, dtype and original accumulation for other paths |
| Bounded asynchronous decoded-image D2H | Native split-batch 2D VAE decode to CPU | vae_host_tile_transfer; at most one 16 MiB pinned destination, shared host-ring accounting, original FP32 output arithmetic; ordinary copy when inadmissible |
| Parallel checkpoint pread | Eager CPU safetensors and eager deferred components | remaining_experiments; two independent handles, file identity and RAM/commit headroom, original key order; ordinary leaf/destination streaming unchanged |
| Pin-owner barriers | Weight placement and registered-owner release | Drain pending transfers before unregistering; no new mandatory synchronization per denoiser layer |
| Host-pressure eviction | Prompt cache, persistent Krea outputs and bulk optional caches | Experimental placement boundaries; severe pressure releases idle staging and dormant graphs |
| Chunked token projections | Flux family (including Chroma when using the shared blocks), Lumina/Z-Image, Qwen Image and applicable Wan MLPs | remaining_experiments; dense resident native leaves only, 16 MiB tile target, pressure-based admission, no attention truncation or repeated weight transfers |
| GELU-tanh projection fusion | Wan and Qwen Image | Existing guarded native activation/GEMM capability and ordinary fallback |
| Fused norm/activation spatial strips | Eligible resident channels-last native 2D VAE ResnetBlock | remaining_experiments; exact halo geometry and full-frame group statistics; preserve original full-block memory estimate |
| Combined INT8 operand residency | Existing native combined QKV and gate/up paths | krea_comfy_memory; up to two groups and 32 MiB per sampling scope, versioned CPU sources, same CUDA stream, charged to shared workspace; no adapter, capture or guarded-batch reuse |
| Shorter attention tensor lifetimes | Wan, Qwen Image 2.1 and earlier existing MOSS paths | Release owned intermediate tensors before the next operation; Wan image/text projection reordering is gated |

Relevant upstream ideas: ComfyUI #17971 (conditioning), #13802 / #14116
(checkpoint reads and memory pressure), #17297 / #17837 (pin ownership),
#17688 (token chunking), #17196 (VAE normalization and spatial strips),
#15138 (GELU/MLP fusion), #16418 / #16488 / #16515 (attention lifetimes
and modulation). The Forge implementation is not a verbatim upstream port.
It reuses the current staging, optional workspace and OOM policies.

## Deliberately incomplete

- ComfyUI #17964-style Qwen Image 2.1 block graphs and prefix KV caches
  are not introduced here. Forge does not currently have the equivalent
  prefix-cache owner; capture requires validating native kernels,
  in-place residuals, per-step modulation, causal mask inputs, staging
  coordination and failed-capture recovery on CUDA. Existing Krea,
  Flux and Lumina graph paths are retained.
- Full AIMDO/virtual-memory allocator migration, direct SSD-to-GPU
  transfers, generic attention-consumption wrappers, approximate sparse
  attention and Blackwell-only FP4 paths are not introduced.
- Offloaded or quantized token chunking is deliberately excluded because
  repeating a weight cast/transfer per tile can reduce throughput and
  change workspace assumptions. The VAE fused path is for compatible 2D
  convolutions; it does not replace Wan's temporal VAE.
- New fused-kernel and chunked GEMM arithmetic need tolerance-based
  comparison; bit-for-bit parity must not be assumed.

## Validation

Four standard-library unit tests passed locally using exact Git-blob
copies from 3a78c73f. They check independent checkpoint readers, original
order, read-error propagation, cache invalidation, byte/group limits and
cleanup. Syntax parsing also passed for those four copied source/test
files. PyTorch was not imported. Full checkout was blocked by network/DNS
access. No CUDA hardware was available, and CPU-only PyTorch tests were
intentionally not run. The new GPU code and the final follow-up cleanup
changes have not been executed.

Before merging, test the base neo branch and this PR with identical
checkpoint, seed, prompts, sampler, dimensions, VAE, quantization,
extensions and flags. Compare default and --experimental separately:

- SD 1.5/SDXL, Flux1/2, Chroma, Lumina/Z-Image, Qwen Image/2.1, Krea,
  Anima, MOSS and applicable Wan image/video workloads.
- Batch size x count: 1x1, 4x1, 1x128, 4x128 where supported; include
  high-resolution, masked/region conditions, hires, references and LoRA.
- First load/reload time, per-step and per-image time, total wall time,
  peak allocated/reserved/free VRAM, host RSS/commit and pin usage.
- Check image count, order, seed correspondence, decoded pixel range
  and numerical error; verify no NaN/Inf, OOM retry loops, corruption or
  stuck output/transfer owners after cancellation or injected failures.
- Check successful fallback when feature admission fails and ensure
  cache/graph/staging ownership is released before switching models.

No measured GPU speedup, peak-VRAM reduction or regression-free claim
is made.
