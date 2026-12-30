# Comfy-inspired memory adaptation for PR 8

This is a native Forge adaptation, not a dependency on the ComfyUI runtime or
an allocator replacement. Reviewed upstream ComfyUI
52f7559d9315cc19fd6958941667ccc18bfae92e and comfy-aimdo
8d6077b58333d651ea46cef4ab880a8adb7ac9ce. The upstream VBAR and malloc graph
APIs require careful initialization and ownership of virtual pages; the
upstream example initializes AIMDO before importing torch. Forge's existing
allocator, quantized wrappers, patcher and staging ownership stay in charge.

## Enablement

Use `--experimental` for the added native immutable Krea paths.
`--experimental-performance` and `--experimental-comfy-memory` are compatibility aliases for the same profile. Hardware and existing native sampling,
single-device, precision, memory-pressure and hook guards must still admit
them. `--pynvml` enables Forge's existing optional physical-memory telemetry;
the staging, graph and placement checks share its cached UUID handles.
No new mandatory packages, quantization or lower inference VRAM reserve.
These experiments remain disabled by the automatic default profile.

## What is adapted

- Deferred native INT8 pinning. Independent versioned weights in main
  blocks can skip eager registration. Prefetch requests registration only
  after size and device-headroom admission. Streamed large projections can
  use a two-slot pinned CPU ring instead of registering the whole matrix.
  Deferred ordinary fallbacks request pinning on first actual transfer.
  Existing patcher ownership and registration limits are preserved.
- Shared pinned host tile buffers. At most 32 MiB of live optional ring
  storage globally, also checked against existing registered bytes, available
  physical RAM, Windows commit and host-pressure limits. A previous H2D
  event must complete before CPU overwrite; GPU destination reuse has its
  independent compute event. Copy streams are drained before owners are
  released. PyTorch's host caching allocator may retain released allocations;
  the limit is on live ring storage, not all process pinned memory.
- Demand-driven reusable GPU contents. The existing staging pool can retain
  the exact raw INT8 and scale bytes of a completed audited transfer. A later
  matching native source reuses the completed allocation without copying.
  Source versions and identity are rechecked, and ordinary buffer reuse,
  shape changes, budget trimming, replacement and cleanup discard the tag.
  This uses the same staging bytes and cap, not a new weight-cache budget.
- Physical memory admission. NVML, when already initialized, can only
  tighten CUDA-reported driver free memory. UUID lookup avoids treating
  CUDA_VISIBLE_DEVICES indices as physical GPU indices. Failed optional
  telemetry falls back to the ordinary CUDA query.
- Resident graph spans. One graph slot can capture up to two consecutive
  resident Krea blocks in one private pool, excluding the optimized final
  block. Native offloaded blocks retain ordinary prefetch and execution.
  New prefetch overlaps replay, not warmup/capture; previously submitted
  copies drain before capture. Native graph replay requires stable inputs,
  weights and versions, and the current graph/activation/transfer reserves.
  The existing 512 MiB graph ceiling is unchanged. Admission is conservative
  and may decline on an 8 GiB GPU. No graph records a movable offloaded
  weight pointer.

## Deliberate boundaries

AIMDO's actual VBAR page faulting, virtual-to-physical remapping, allocator
hooks and malloc graph compiler are not ported. The content-aware staging
pool and graph span are bounded approximations, not equivalent capabilities.
The full native Krea model is not captured, and streamed/offloaded CUTLASS
GEMMs are not captured. Native kernel fusion and the previously implemented
fixed staging buffers remain separate. Forge already has deferred checkpoint
components, Windows pread and pressure-driven file backing for inactive text
encoders. Streaming every denoiser matrix repeatedly from SSD, replacing
Windows pread with copy-on-write mmap, and introducing additional deferred
LoRA machinery are not implemented here; the existing activation-space
LoRA/patcher semantics are preserved. Do not change or bypass these limits
until real-device traces establish benefit.

## Verification

Twelve focused CPU helper tests passed; one CUDA pinned-ring test was skipped
on CPU-only torch. Local helper and test blob hashes were checked against
the branch. No end-to-end GPU, image-equivalence, NVML-on-Windows, or
performance test was run. A full repository checkout was not available.
The demand pin, prefetch, graph and native INT8 integration paths remain
experimental and need target-device testing.

Compare on RTX 3060 Ti / Ryzen 3900X using identical checkpoint, seed,
resolution, sampler and prompt with the added flag disabled and enabled.
Capture cold start and subsequent generation timings, H2D bytes, host
registration/commit, GPU memory, CUDA graph capture cost and per-step
dispatch gaps. Look for forge::weight_prefetch_content_hit and
forge::krea_txt2img_partial_graph in traces. Confirm outputs, repeat
generation, LoRA changes, host pressure, low headroom and error cleanup.
Do not infer speedup merely from graph eligibility or lower pin counts.
