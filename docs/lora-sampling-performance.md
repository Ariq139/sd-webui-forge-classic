# LoRA sampling overhead

This follow-up preserves the experimental activation-space option and the
legacy route for incompatible adapters. The cache is request-scoped: built-in
adapter reads produce versioned tensors even when generation runs in inference
mode. Arbitrary unversioned extension tensors still bypass caching. Converted
adapter weights are admitted only under the existing request workspace ceiling,
charging retained transfer buffers and shared activations. A constrained batch
also requires its geometry-aware live reserve. No extra fixed VRAM reservation
or indefinite GPU adapter residency is introduced.

## Execution changes

* Standard additive low-VRAM linear adapters can use activation-space execution
  on audited native dense, mixed FP8/INT8 and GGUF paths. Bias patches, DoRA,
  convolutional adapters, offsets, custom weight functions, unsupported layouts
  and forced casts retain their original fallbacks. Existing experimental
  performance configuration controls activation-space arithmetic.
* Fresh native outputs can be updated in place, reducing full-sized residual
  allocation. Constrained Krea batches regain bounded residual tiling; larger
  tiles and fused residual GEMMs require live headroom. Packed views keep the
  out-of-place contract. Fused GEMMs and different quantized base dispatch may
  change rounding versus dense merging and need device-specific parity checks.
* Audited Krea, FLUX YakMLP, Lumina and Anima projection groups reuse validated
  plans and, only for identical versioned down factors on the same read-only
  input, a bounded shared hidden activation. Compatible base prefetch and
  projection packing are enabled where existing native consumers are known.
* Small compatible resident native ConvRot INT8 activation-fusion cases can
  apply an additive residual after the fused base. Large duplicate activations,
  constrained batch guards and unsupported kernels retain the ordinary path.
* Fresh, single-device placement and runtime transfer evidence can include
  standard native additive INT8 patches, keyed by the patch revision. Static
  unpatched profiling plans are not reused for patched models. The original
  dense-merge placement reserve remains a safety floor: runtime geometry and
  fallback kernel scratch are not yet GPU-validated. Residual tile sizing now
  uses actual geometry and free-memory admission; lowering the model placement
  reserve requires runtime measurements.
* Base transfer staging can reclaim adapter-cast storage rather than let the
  adapter cache consume the entire shared budget. Reclaimed capacity is not
  immediately readmitted. The console reports cache hits, misses, unversioned
  bypasses, peak retained MiB and transfer-priority reclaims.

## Validation

Run the invariant-cache and performance-optimization tests with the actual
Forge dependencies, then compare fresh and warm requests with identical seeds,
conditioning, model, sampler and settings, with and without LoRA. Measure
per-step wall time, H2D copy bytes/time, peak allocated/reserved VRAM, merge
counts, and image/latent parity. The profiler ranges include forge::lora_down,
forge::lora_residual, forge::lora_shared_down_hit, forge::adapter_cache_hit,
forge::adapter_cache_miss, and the existing forge::lora_merge ranges. Test
standard rank/strength combinations, multiple LoRAs, reference conditioning,
nonadditive adapters and mixed quantization. GPU performance and numerical
parity are not inferred from isolated CPU tests.
