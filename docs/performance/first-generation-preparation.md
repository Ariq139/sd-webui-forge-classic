# First-generation preparation diagnostics

The shared preparation report is emitted once per generation request at the
first successful denoiser evaluation submission, or at request exit if no
evaluation was submitted. Set FORGE_PREP_TIMINGS=0 before launching Forge to
disable the report. Durations are inclusive host wall times; nested phases
overlap, and asynchronous CUDA work is not necessarily finished when the
report prints. Do not add the individual durations together or interpret them
as measured GPU kernel time.

The report distinguishes checkpoint file reads, format detection, quantization
metadata, component construction, SHA-256, LoRA mapping/activation, conditioning,
VRAM reclamation, weight placement/pinning, and first native/compiled kernel
entry. These diagnostics are architecture-independent. They do not change
resolution, batch size, sampler settings, model precision, or encoder precision.

## Changes and compatibility

* Exact SHA-256 uses a bounded 4 MiB read buffer and deduplicates same-file
  cache misses within the process. Cache identity includes canonical path, size,
  device/inode and nanosecond modification/change timestamps. Replacing a
  file or rolling its timestamp backward cannot reuse its old record under
  ordinary file identity semantics. Old title/mtime-only cache entries are not
  trusted; the first access after upgrade may require one full rehash and
  metadata reread. The existing full-file versus addnet cache namespaces and
  existing hash algorithms are retained.
* The native eager safetensors architecture-detection fallback reuses its
  already-read converted state instead of reopening the checkpoint. GGUF,
  custom readers, lazy metadata plans and their existing fallbacks remain
  unchanged.
* LoRA schema maps are shared only within one activation and for the same
  underlying model/encoder identity. A changed adapter file invalidates the
  reusable activation signature; incomplete activations are not published
  as successful cache entries.
* An already fully resident, unchanged native CUDA text encoder can skip
  repeated allocator and eviction passes only when driver-reported free VRAM
  covers the full existing reserve, no patches are applied and no conflicting
  bulk/forced-load/host-pressure state exists. Cold or partially resident
  encoders retain normal placement logic.
* Cache cleanup no longer initializes CUDA solely to empty a nonexistent
  PyTorch cache. Existing compiled-kernel caches and native quantization
  dispatch remain unchanged. There is no speculative warm-up, fake hash,
  reduced precision, or relaxed memory reserve.

## Runtime validation

Compare a fresh process and a subsequent request using the same prompt, seed,
checkpoint, encoder, VAE, sampler, and generation parameters. Include first
access after cache migration, a process restart with verified hash cache, and
a warm request. Repeat with and without adapters, representative resolutions
and batch sizes. Include SD 1.x/SDXL, FLUX, Anima, Krea, Z-Image/Qwen, and supported
video models as available, with native dense and supported quantized formats.
Record preparation lines, actual time to first completed image, sampling
throughput, peak VRAM and output parity. Kernel specialization and full GPU
transfer costs remain machine/workload dependent and need profiling before
changing compilation or placement policy. No model inference is required
for the isolated file identity, timing and key-map unit tests.
