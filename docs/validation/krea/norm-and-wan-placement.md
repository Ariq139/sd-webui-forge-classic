# Krea norm transfers and one-frame Wan placement

Baseline: `96c958696874bbc41056e5b0d82f4569f6f7fd29`.

## Krea RMSNorm transfer reuse

Native Krea RMSNorm computes the FP32 scale plus one for each denoiser evaluation. When a norm's scale remains offloaded, its original CPU-to-GPU copy and addition can be reused after the first successful cache admission. The cache stores the exact result of the existing conversion, not a differently rounded or quantized weight.

The new path is restricted to the experimental single-GPU native immutable txt2img sampling and existing invariant-cache scope, with no batch guard, hooks, autocast, compilation or graph capture. Only versioned plain CPU parameters of at most 64 KiB in FP32 representation are eligible. Keys include source identity, pointer, version, geometry, dtype, destination device and consuming stream. The original owner is retained to prevent identity reuse, and the existing cache budget, reserve, revision changes and request cleanup remain authoritative. Already resident weights use the original path. No new persistent GPU cache or budget is introduced.

For each admitted weight reused on the same stream, subsequent hits avoid its offloaded copy and FP32 adjustment. The savings are conditional on actual placement and cache capacity; individual vectors are small, and this does not eliminate the dominant matrix transfers. Use the forge::krea_norm_weight_cache_hit profiler region to count hits and compare transfer counts, elapsed time and peak memory.

## Wan decoder temporal residency

For one latent frame, native WanVAE.decode uses no temporal feature cache. The original Resample.forward uses its spatial resampling path without executing the temporal upsampling convolution. The decoder scope now also omits those unused time_conv submodules, provided the original native decoder, recursion and resampling methods are intact and the existing placement alias/accounting checks pass. Ambiguous layouts fall back to the previous decoder-only scope. Externally placed models are checked for CPU storage across every excluded subtree. The original compute path is unchanged; a subsequent unscoped load, including encoding or multi-frame decoding, restores normal placement.

The exact extra bytes depend on checkpoint geometry and dtype. Measure the loader's existing Scoped placement log, peak VRAM and subsequent denoiser H2D bytes rather than assuming a speedup.

## Validation and limitations

Six focused CPU helper tests passed with PyTorch 2.10.0+cpu. They exercise exact version/stream cache reuse across FP16/BF16/FP32 sources, budget rejection and unversioned source rejection, and synthetic temporal-placement accounting, alias rejection and method override fallback. The helpers, tests and unchanged placement_scope.py match Git blob hashes. The actual CUDA wrapper, live Krea/Wan integration, numerical comparisons and throughput on the RTX 3060 Ti remain untested. GitHub DNS resolution prevents a full local checkout; this is not a full suite result.

Both optimizations are selected through the existing --experimental-performance policy. No branch merge or additional quantization is required.
