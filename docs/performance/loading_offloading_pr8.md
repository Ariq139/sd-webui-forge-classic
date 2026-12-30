# Native Krea loading and offloading follow-up

## Implemented

- Adaptive, global-bounded CPU originals for native versioned TensorWiseINT8
  weights. Keep the original pageable CPU allocation, not an extra GPU copy
  or a second newly allocated CPU matrix. The budget is zero below 24 GiB
  physical RAM; otherwise it is the minimum of 6 GiB, one eighth of total RAM,
  and available RAM/Windows commit headroom after a reserve of the larger
  of 4 GiB and one fifth of physical RAM. Restrained/critical host pressure
  drops optional owners. At 32/48 GiB the nominal caps are 4/6 GiB, respectively.
- Only the native immutable Krea sampling contract can admit a shadow.
  Versionless/aliased/patched/unsupported weights decline. Deferred INT8
  matrices can be materialized with versions; small inference-mode scales
  can be cloned under a normal no-grad context. No full matrix clone is
  introduced simply to obtain versions. Exact revision, source/destination
  identity, raw/scale version, layout and geometry must match on restoration.
  External writes that bypass PyTorch version tracking are not supported by
  the native read-only contract.
- Submit eligible whole-matrix H2D transfers non-blocking on the caller's
  stream in bounded owner batches (16 weights or 256 MiB, with an individual
  larger matrix treated as a whole transfer). Retain sources through the
  completion barrier, including exceptions; overlap the remaining queued
  work with disjoint CPU preparation when the runtime permits. No additional
  pinned staging allocation or VRAM reserve is introduced.
- Skip redundant same-device reconstruction for admitted native INT8
  leaves. Use CPU originals during eligible partial and full eviction;
  unmatched weights follow the original transfer path.
- Order main-block pinning ahead of colder text fusion. Avoid tiny cold
  registrations and skip new coalescing whose packed payload exceeds the
  current native staging cap. Preserve already coalesced groups and
  ordinary pin limits. These are selective placement-time decisions, not a
  general forward-time lazy packing system.
- Persist geometry-only native fresh fit plans using the existing local
  diskcache (30-day expiry). Cache records contain names, not weight bytes;
  replay against the actual current budget and scratch limit before use.
  Explicit measured and phase-selected plans remain authoritative.
- When pread is active, use physical safetensors offset order for eager CPU
  reads and the bounded header-plan small reads, without changing original
  dictionary order or the metadata selection budget. Older readers lacking
  offset order retain the original behavior.

## Validation

19 focused CPU tests passed; one real native INT8 CUDA shadow test skipped.
The test/helper blob hashes used for the commits were checked against local
files. CPU test fixtures exercise accounting, version/revision invalidation,
optional cache failures, and storage-order geometry; they are not real
CUDA transfer tests. A real safetensors file passed the storage-order
read/equality check using the local default reader. The installed
safetensors version lacks the backend=pread argument, so Windows pread
integration remains unverified. The full checkout, Forge integration,
actual memory use, first-generation speed, numerical equivalence and
GPU regression suite remain unverified (CPU-only local PyTorch and no
full repository checkout). No minimum VRAM safety reserve or checkpoint
precision has been reduced.

## Scope still open

The existing loader already consumes deferred weights component-by-component
and selects an initial CPU/GPU device; forward-time transfer overlap and
compiler caching already exist. These changes do not implement direct
disk-to-VRAM DMA, general cross-architecture CPU shadow storage, simultaneous
checkpoint-file reads, general asynchronous transfer fusion, startup
preloading, or persistent copies of packed weight payloads on SSD. Those
can add RAM, disk traffic, startup time or correctness risk and need
target-device measurements before broad deployment.

## Acceptance on RTX 3060 Ti

Use identical checkpoint, prompts, resolution, seed and sampler. Compare
cold launch, first generation, second generation, img2img, LoRA changes and
VAE phase transitions with the experimental profile disabled/enabled and
with the prior PR head. Save the Preparation line, Moving model(s) time,
loaded/unloaded weight sizes and native CPU-original retention/restore logs.
Measure peak process RAM/commit, GPU memory, first-image time, and H2D/D2H
bytes. Include a constrained-RAM run and verify that shadow reclamation,
a failed allocation, and the following generation remain correct. Do not
interpret the nominal shadow cap as a measured RAM increase or speedup.
