# Tiled VAE host-transfer follow-up

Baseline: `cd93bd18143aef756b30bc684a90ca87b9e0f9f3`.

The tiled encode/decode callbacks previously promoted native FP16/BF16 tiles to FP32 on the GPU, before tiled_scale_multidim moved them to the CPU. With the experimental single-GPU profile, native half-width results are copied as-is, then promoted to FP32 on the CPU. All existing masks, accumulation, output conversions and blending operate in FP32. No lower precision is introduced into the model.

For an eligible half-width tile this changes its D2H payload from 4 to 2 bytes per element. A 1024 x 1024 RGB result corresponds to 12 MiB versus 6 MiB, excluding tile overlap and the additional orientation passes. This is arithmetic, not a measured throughput result.

A second bounded path stages small CPU decode latents once across repeated/overlapping tiles, including the three existing 2D tile orientations. It retains at most 8 MiB of native FP16/BF16 latent storage, requires the largest estimated tile working set plus 512 MiB driver-free headroom, uses independently owned contiguous input tiles, and does not stage video, noncontiguous sources, GPU output, or single-tile single-pass input. The existing per-tile transfer path remains available when admission or optional allocation fails. No staging survives the invocation or its OOM retry.

The experimental flag is off by default; distributed, unsupported-device and FP32 profiles decline. GPU output and non-half output keep the original promotion path. Untiled output was intentionally not changed because its combined blocking device/dtype copy may already avoid transmitting widened storage.

Also restore the ordinary non-Wan/CPU loader call in _load_for_decode; the previous change unnecessarily accessed patcher.model on these paths, including existing CPU test doubles.

## Validation

Six CPU helper cases passed and three CUDA cases were skipped using PyTorch 2.10.0+cpu. Tests cover FP32 output, fallback identity, tile orientation reserve, staged input ownership, and optional CUDA exact-value transfer and staging. Full checkout is unavailable due to GitHub DNS resolution; the full VAE integration suite and actual RTX 3060 Ti benchmarks remain unrun.

Benchmark paired experimental-profile runs with this feature independently suppressed, at identical seed/model/precision: tiled 1024 and 1536 outputs, batch 1 and 2, native 2D and Wan paths, FP16/BF16, and CPU versus GPU output. Inspect H2D/D2H bytes and transfer counts, peak allocated VRAM, decode time, final pixel differences, and OOM recovery. CPU promotion cost and staged GPU tile copies may offset PCIe savings; no overall speedup is claimed.
