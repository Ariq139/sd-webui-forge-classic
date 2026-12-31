# Cold-start follow-up

Target: first generation after launching Forge, not merely warm throughput.

- Reuse the native read-once safetensors detection path for the audited
  header-first reader, so format fallback need not reopen the same checkpoint
  and reread its metadata/small tensors. Arbitrary custom readers and GGUF
  preserve their existing fallback.
- Avoid duplicate recursive parameter traversal for standard leaf modules.
  Custom iterators and non-leaves keep the original scan. Skip projection
  packing entirely when no modules are offloaded, restrict candidate parents
  to those with offloaded children, and defer the model-wide alias census
  until a group actually needs new coalesced storage. Existing alias safety,
  pinning and placement policy remain intact.
- Make prompt/token row count a runtime parameter in the experimental Krea
  Triton weight-only kernel. This reduces prompt-length-specific compilation
  variants and may improve reuse of Triton's existing persistent cache.
  N/K, tile geometry, bias and scale specialization remain unchanged.
  Keep numerical validation for each actual geometry.
- Fix sampled validation of column-shaped [N,1] weight scales, and combine
  the two existing sampled-column checks into one host scalar read. Log
  weight-only dispatch and validation separately through preparation timing.

## Local verification

11 focused CPU tests passed; two CUDA tests were skipped. The helper and
test blobs match locally tested files. The placement shortcut was simplified
after a microbenchmark of the initial guard showed avoidable overhead.
These tests do not establish end-to-end cold-start speed or CUDA equivalence.
The full checkout and GPU runs were unavailable (GitHub DNS and CPU-only
PyTorch). No checkpoint, quantization, minimum VRAM reserve or kernel-cache
directory is changed.

Persistent packed-weight sidecars, automatic startup preloading, parallel
checkpoint I/O and automatic disk-backed residency plans are not implemented.
They may increase disk traffic, RAM pressure or initialization time and need
separate evidence before enabling.

## Measure on the target machine

Keep FORGE_PREP_TIMINGS enabled (default). Restart WebUI and use an identical
checkpoint, prompt, resolution, CFG, sampler, seed and batch size. Compare the
first image and subsequent image against the prior PR head; distinguish
cold filesystem cache from process-only restart and first-ever SHA-256 cache
miss. Record total startup-to-image wall time, the Preparation line, model
load timing, placement, kernel validation, sampling and VAE times. Do not
delete valid compiler caches just to measure a normal restart. Report any
actual regression before recommending more aggressive cold-start changes.
