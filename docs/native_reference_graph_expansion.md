# Native reference tier and resident graph expansion

This experimental continuation uses the existing Forge request-scoped cache,
placement, prefetch, and graph machinery. No allocator replacement, AIMDO,
persistent cache, or default profile change is introduced.

- Wan I2V: text and vision KV are independent exact cache entries only when
  the sampler's condition/revision contract is valid and the original vision
  source has a stable tensor identity, version, layout, and dtype. Rebuilt or
  mutated sources and unsupported callbacks use ordinary projection. Host
  restore uses the existing bounded invariant tier.
- MOSS isolated reference methods: versioned single-item references may keep
  the existing required reference KV slab in pageable CPU storage under GPU
  pressure (32–256 MiB, subject to RAM and commit headroom). Preprocessing
  writes one block's exact output at a time, and inference restores only the
  current block. A changed request/reference stamp invalidates that slab.
  Unsupported reference modes and batch layouts retain the original path.
- Wan T2V and Qwen Image 2.1: explicit resident-stage-graph opt-in may
  capture two consecutive fully resident dense blocks with additional
  headroom; the final block remains ordinary. The existing single graph
  budget, revision stamps, copy drain, and ordinary fallback are retained.
  Both warmup and capture suppress incompatible memory shortcuts.
- Demand pin registration extends to exact registered native stage
  architectures using the existing generalized storage/placement contract.
  The ModelPatcher remains the owner; unsupported layouts and patches use
  the ordinary path.

CPU regression contracts are added to the manual workflow, but CPU tests
were skipped on request. GPU correctness, memory peaks, and throughput have
not been measured. In particular, do not infer a speedup from fewer
allocations or a larger graph span; benchmark first.

Remaining independent work: seeded packed-weight requantization, additional
packed FLUX projection decomposition, cross-request cache ownership,
allocator-driven page eviction, writable virtual pages, and allocation
graph planning. These require additional contracts, rather than assuming
that tile-local rounding or tensor identity alone is sufficient.
