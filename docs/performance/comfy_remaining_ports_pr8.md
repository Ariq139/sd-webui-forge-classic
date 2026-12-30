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


## Follow-up without AIMDO

The allocator, checkpoint formats, weight placement policy and automatic
performance profile remain unchanged. The following are independent
adaptations, not an AIMDO replacement:

- **Fixed-address staged graphs:** with `--experimental`,
  `--experimental-resident-stage-graphs`, and
  `--experimental-staged-weight-graphs`, the native Wan/Qwen21 stage graph
  can mirror one eligible CPU-offloaded dense block in a single aligned
  arena. Original weights stay on their original device. Compile and
  cache the transfer byte layout, validate parameter versions and aliases,
  account the mirror against the existing graph budget, and retire on
  pressure or model/shape/weight changes. The mirror is limited to 128 MiB
  and one quarter of the graph budget; versionless inference weights,
  patched/quantized blocks and active transfers decline. The explicit
  staged-graph experiment may suspend ordinary prefetch for that evaluation
  if a candidate exists; benchmark against the ordinary transfer path.
  This is a stable mirror of one block, not live virtual remapping across
  arbitrary blocks or a general allocation-graph compiler.
- **Direct checkpoint I/O:** with `--experimental` and
  `--experimental-gds-checkpoint`, Linux installations with optional KvikIO,
  local non-rotational storage and explicitly configured cuFile can read
  eligible dense safetensors directly into already allocated CUDA weight
  storage. The native header, dtype, exact byte count and file identity
  remain authoritative. Require KVIKIO_COMPAT_MODE=OFF; do not alter
  driver/configuration settings. Missing dependencies, unsupported storage,
  handle-open failure or non-CUDA destinations retain the normal path.
  Read failures and short reads abort the load rather than expose partial
  weights. KvikIO/cuFile may internally use host staging for unaligned
  requests or compatibility mode; verify the actual GDS route using the
  deployment's GDS diagnostics. No Windows DirectStorage implementation,
  no persistent disk-backed model execution, no forced GPU placement.
  PyTorch 2.9's GdsFile wrapper was not used because its C++ read wrapper
  checks only ret >= 0, not the complete requested byte count.
- **Complex adapter bypass:** with `--experimental` and
  `--experimental-complex-adapter-bypass`, additive linear LoHa/LoKr
  (including factored Kronecker), optionally with standard LoRA, can run
  as bounded FP32 factorized activation contractions over dense and
  compatible weight-only INT8/AWQ/W4/W6 bases. No dense adapter delta is
  formed. Non-additive patches, DoRA, CP/convolutional bypass, custom
  callbacks, oversized rank/workspace, and unsupported layouts use the
  original merge. The changed contraction/rounding order is not bit-exact
  to a merged quantized weight; verify output tolerance and performance.
- **Additional packed fallback formats:** existing pressure-only dense
  projection row tiling now accepts audited E4M3/E5M2 FP8, row-aligned
  ConvRot W4A4, canonical grouped W6A8, and unpadded 128-row/128-column
  MXFP8 geometry. Original packed bytes/scales are preserved. This extends
  dense fallback under memory pressure, not every native quantized kernel
  or repeated native token chunking. Native W4/W6 already uses chunked
  decode in the pinned Kitchen CUDA implementation; repeated decode per
  token tile was not forced without evidence that it improves memory/time.
  Unsupported W3/W5, packed/mutable variants and other unverified layouts
  stay on the existing path.

The AIMDO-dependent allocation-graph compiler and true dynamic virtual
address remapping remain explicitly excluded. No new dependency is
installed automatically. No GPU timings or correctness are claimed. CUDA
tests cover factorized algebra, mirror ownership and row subsets; GDS
byte-span/short-read and transfer layout tests do not import PyTorch.
Sources inspected: PyTorch v2.9.0 torch/cuda/gds.py and
torch/csrc/cuda/GdsFile.cpp; RAPIDS KvikIO API (CuFile.read byte-count
contract); Comfy-Kitchen v0.2.40 tensor layout and CUDA grouped linear code.


## Regression hardening after 07db0ffc

- Quantized complex adapter bypass is withdrawn: the legacy quantized
  dequantize/merge route remains authoritative, including zero strength.
  The separately opted-in dense-only factorized path uses a complete
  versioned FP32 factor group in the existing sampler/revision adapter cache.
  A cache miss that cannot be admitted returns to the legacy merge rather
  than rebuilding factors each evaluation. Groups are limited to 16 MiB
  and a quarter of the shared request workspace; ordinary transfer-priority
  reclamation applies. Native dense prefetched base GEMMs acknowledge
  their actual consumer, without expanding speculative adapter staging.
  Dense factorization is not bit-exact to low-precision merging; CUDA
  reference tests compare against the original adapter calculation.
- GDS admission requires a recognized eligible workstation/data-center
  GPU, a local non-rotational ext4/XFS volume, cuFile driver capability,
  compatibility disabled, and aligned input/destination spans. GeForce,
  Windows, unknown layouts and unavailable capabilities use ordinary
  loading. A known unsupported synchronous I/O error may fall back only
  after synchronization, source verification and successful handle close;
  short reads, changed files and unknown CUDA/I/O failures propagate.
- Native Wan/Qwen21 graph attempts run inside the existing stage dispatcher.
  No whole-model prefetch suppression or pre-patch-latent selection.
  Successful replay advances the stage index; declined attempts use the
  normal stage. Look-ahead skips only a block with a completed graph and
  overlaps replay with transfers of other stages. Admission uses actual
  activation geometry and remembers rejected candidates for the sampler
  (at most eight initial rejected blocks). Before warmup/capture drain
  owned copies; never capture during pending unrelated offload work.
  A conservative cumulative warmup allocation bound, static input bytes
  and mirror budget must all fit. A typed OOM in a new stage capture body
  can fall back only if capture teardown completes normally; invalidated
  captures, teardown failures and other CUDA errors still propagate.
- Optional packed dense row fallback selects an affordable tile up to
  128 MiB, requires a material workspace reduction, limits each attempt
  to sixteen tiles, preserves MXFP8 block alignment and permits at most
  three attempts. After exhausted optional allocation retries new formats
  return to the original dispatch. For INT8, AWQ, NVFP4 and canonical W4A8
  that already had the old row fallback, preserve that emergency path if
  the capped plan declines/fails; it can use more tiles to prevent an
  otherwise unavoidable dense OOM. Forced ConvRot safety stays unchanged.

All new flags remain opt-in and backend/performance_profile.py is unchanged.
No AIMDO or virtual-memory allocator integration. New CUDA tests are not
hardware validation; real capture, numerical fidelity, throughput, OOM
recovery, Windows operation and sustained 512-image jobs require execution
on the target machine.


Validation for this follow-up: six standard-library GDS admission and
packed-row policy tests passed on four exact Git-blob copies, with syntax
checks and 6,720 additional integer policy combinations (4,487 admitted).
PyTorch was not imported. Full checkout remains blocked by GitHub DNS;
the complete modified GPU paths and new CUDA regression tests were not
executed. Hardware-specific capture failures cannot be declared fixed.
