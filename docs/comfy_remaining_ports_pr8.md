# Remaining cross-model adaptations

Base: 08c8b464. Keep the automatic performance profile and canonical weights.
All new speculative admission uses existing experimental flags.

- Native Wan T2V: sampling-scoped text embedding, RoPE and cross-attention K/V reuse. Exact condition/revision keys, no latent-dependent cache values. Excludes I2V, concat inputs, references, controls, online weight callbacks and modified model execution. The scheduler may skip K/V look-ahead only for an existing cache hit. Normal projection remains authoritative on a miss.
- Native Qwen Image 2.1 txt2img: text projection, RoPE table and causal text mask reuse; no reuse of denoiser outputs. Image projection still runs per evaluation. Reference-image streams retain their original geometry and projection order.
- Native Wan temporal VAE: allow the existing bounded 16 MiB pinned output transfer for an exact unpatched native temporal decoder with fresh per-call output. Existing batch split, headroom check, local allocation-OOM retry and full temporal decoding remain authoritative. Large video outputs that exceed the cap decline overlap.

CUDA-only regression tests are provided. No GPU performance or numerical equivalence claim is made until executed on the target device. Full checkout is unavailable here (DNS); no CPU-only PyTorch tests are run.


## Bounded follow-up

- Qwen Image 2.1 prefix K/V plus post-block residual reuse: native FP16
  txt2img, batch one, sufficiently large text prefixes, existing invariant
  cache and workspace cap, resident versioned native blocks only. Cache
  misses execute the complete ordinary block. Hits compute target rows and
  restore the exact cached prefix for uncached later blocks. Prefix reference
  images, BF16, quantized cache storage and all-layer allocator-owned prefix
  storage remain excluded. Changes in GEMM shape require GPU tolerance tests.
- Native INT8 token chunks after the ordinary single weight cast: canonical
  TensorWiseINT8 weight-only projections and compatible fused SwiGLU/GELU
  epilogues, pinned Kitchen CUDA ABI, full and tile backend eligibility, large
  aligned tiles and material estimated memory benefit. No transfer per tile.
  Adapter, grouped W4/W6, guarded Krea batch, residual/RMSNorm and other
  formats retain the existing dispatch. This bounds projection workspace,
  not all simultaneous MLP or attention intermediates.

These two paths use the existing experimental profile. No CUDA tests have
been executed here. Cache admission may decline on the 8 GiB target.


## Additional high-risk work, isolated

- Resident-block CUDA graphs for native Wan T2V and Qwen Image 2.1.
  Requires BOTH --experimental and --experimental-resident-stage-graphs.
  The new flag is deliberately off by default. One dense resident block,
  CFG1 batch one, native PyTorch attention, no active prefetch, references,
  controls, hooks or quantized weights. Current modulation, mask, RoPE,
  conditioning and residual inputs are explicit graph inputs. The existing
  ReplaySlot owns warmup, capture, graph output and recovery; graph pools
  are not retained across batches. Actual capture-time failure handling
  still requires CUDA validation; errors during capture must propagate.
- Bounded complex additive LoHa/LoKr merges: factored Kronecker and CP
  tensor reconstructions, using the existing FP32 intermediate, alpha
  and delta-cast rules. Build a private result and commit only after a
  complete successful reconstruction. Preserve the existing simple fused
  merge first, and ordinary adapter merge for unsupported/ample-memory
  cases. This reduces the size of temporary delta reconstruction; it is
  not a full activation-space bypass for complex adapters. DoRA, custom
  functions, offsets, non-additive and unsupported shapes remain ordinary.

## Deferred architecture-level work

AIMDO virtual-address remapping, its allocation-graph compiler, graphs with
dynamically remapped offloaded weights and direct SSD-to-GPU execution are
not implemented. These require a separate allocator/loader ownership design,
compatible native dependencies, platform-specific integration and measured
CUDA/Windows failure recovery. Do not infer support from the bounded
adaptations in this PR. The extra graph flag is an intentional isolation
decision because capture-time safety has not been tested on the target GPU.

## Additional admission safeguards and validation

New Wan/Qwen conditioning and prefix-cache entries use at most one quarter
of the live request workspace, in addition to the existing cache limits and
physical free-memory checks. If admission fails, the ordinary result is
returned without retaining another entry. New stage-graph warmup/capture
declines while ordinary transfer events or device offload streams are pending;
other blocks do not invalidate the selected block solely because they have
different shapes. Complex Kronecker reconstruction also caps the actual tile
count, not just a nominal row estimate.

The two standard-library adapter tile geometry tests passed on exact local
copies of the source and test file (Git blob hashes verified); syntax checks
and 13,824 additional integer partition cases passed. No CPU-only PyTorch
tests were executed. Full checkout was blocked by DNS resolution, and CUDA
equivalence, OOM recovery, speed and 512-image stability remain unverified.
These safeguards are not proof of regression-free operation.
