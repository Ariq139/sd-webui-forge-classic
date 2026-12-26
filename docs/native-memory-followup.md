# Native memory follow-up

These changes continue the native Forge adaptation. They do not install AIMDO,
replace PyTorch's allocator, modify CUDA virtual memory, or require a new driver.
The experimental feature gates and existing fallbacks remain in place.

## Packed projections and LoRA

- Bound eligible nonrotated canonical CPU INT8 dequantization and additive LoRA
  merge intermediates by output-row tiles. Preserve the original whole-matrix
  seeded setter/requantizer. Its full merged matrix and quantizer workspace
  remain necessary; splitting seeded quantization would change the RNG contract.
- FLUX can retain independent packed QKV/MLP output regions for admitted native
  INT8 linear layers, using one prepared packed weight per tiled projection.
- ConvRot, reordered layouts, unsupported patch types, hooks, and unadmitted
  geometries use their previous paths. Changed kernel shapes may change floating
  point rounding; exact end-to-end output equivalence is not yet established.

## Persistent projections and LTX

- Reuse six admitted native text projection kinds across requests with the
  existing persistent conditioning option and experimental memory feature.
  CPU-only payloads: 64 MiB total, 16 entries, 16 MiB per entry, 8 MiB maximum
  source. Keys include exact source bytes, dependency identity/version, geometry,
  precision, and revision. Weak references avoid retaining model owners.
  Unsupported dependencies, patcher identity changes and parameter movement
  can cause misses. Host pressure clears the cache.
- Diffusers 0.39.0 group offload can use its upstream low-CPU-memory mode when
  host pressure is detected. Admission also checks prompt-cache host room and
  limits retained upsamplers to 512 MiB. LTX refinement may park sufficiently
  large audio latents on CPU during video upsampling, then restore their
  original device before refinement; temporary stage-one references are
  released after use.

## Cooperative residency and allocation planning

- Record unresolved transfer headroom deficits of at least 64 MiB. At the next
  eligible single-device denoising boundary, allow up to two eviction attempts
  per sampler, at most 256 MiB per attempt. Only existing, exact, versioned CPU
  shadows of native resident leaves are eligible. CPU-shadow admission already
  requires at least 24 GiB host RAM and sufficient available memory/commit.
  Synchronize before rebinding; retain ordinary patcher accounting and offload
  reserve updates. Never allocate a D2H copy for this eviction path. This is
  proactive boundary relocation, not an allocator callback or OOM retry.
- MOSS host-reference processing can reuse a single writable GPU reference slot
  (up to 16 MiB), with blocking host copies and same-stream ordering. The
  ordinary per-layer transfer path remains available.
- Explicit native Wan/Qwen stage CUDA graphs can plan simultaneous static
  inputs in one aligned, disjoint byte arena. Charge alignment padding before
  capture. Unsupported input layouts retain separate allocations. Existing graph
  capture/warmup limits and retirement remain authoritative.

Real virtual-page mapping, arbitrary allocator-driven eviction and general
malloc-graph lifetime scheduling are intentionally not implemented. The
page-like slot and graph input plan above are native tensor-storage adaptations,
not equivalents of the full AIMDO mechanism.

## Validation status

Regression files and the manual workflow have since been removed at the user's
request. Local tests are excluded from source control. CPU tests were not run. No CUDA benchmark, numerical parity run or end-to-end LTX video
test was performed. Validate with the experimental settings both on and off,
including 8 GiB workloads, host pressure, repeated model/LoRA switches, changing
conditioning, reference images, and graph capture/replay. Compare peak allocated
and reserved VRAM, host RSS/commit, latency, and outputs before enabling these
paths by default.
