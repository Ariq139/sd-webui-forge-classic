# Additional Krea txt2img transfer and final-block experiments

The consolidated `--experimental-performance` policy selects hardware-compatible
experiments. Encoder activation quantization is intentionally disabled. No new
individual switches are required.

- Text-fusion hit/miss feedback uses a revision-scoped EWMA. Only after a
  demonstrated high hit rate may **fresh** placement swap cold text weights
  for repeated main-block weights within the original resident and scratch
  budgets. A miss always computes the original features. Low hit rates restore
  ordinary placement on the next fresh load. No live mid-sampling migration.
- Large pinned INT8 projections can stream output-row segments using two
  bounded copy buffers and the same full-width activation quantization. This
  is only for native, unpatched, compatible CUTLASS execution, with real free
  memory and retained-workspace checks. Unsupported dispatch or OOM declines.
- Projection packing avoids duplicate prefetched transfers and combined
  operands exceeding remaining staging capacity.
- The final native txt2img block can omit text query attention outputs,
  output projection and MLP rows. It still projects and rotates all Q/K/V
  and gates before taking image queries, and all keys/values remain visible.
  Different kernel shapes can change rounding. Reference, masks, extensions,
  CFG/batch variations and active partial graphs use the ordinary path.
- Attention sigmoid gating uses a compiled expression when compatible,
  otherwise an owned temporary in-place multiply.
- Up to eight scalar PCIe timing/headroom profiles persist across ordinary
  jobs with matching model revision, placement, input geometry and budget.
  No GPU staging storage or CUDA events are held by those profiles.
- Partial graphs decline when offloading has a nonzero prefetch budget or
  transfer buffers are retained, to avoid sacrificing overlap. This is a
  conservative resource-based policy, not a measured graph-vs-prefetch speedup.

The previous pending unified-profile and reference VAE-first preparation
changes are included. Reference latent caching is still deferred. No
CUDA benchmark, native INT8 equivalence or image-quality measurement is
claimed. Compare all experimental paths against the original baseline on
the RTX 3060 Ti; record cache admission, hit/miss, placement, transfer
overlap, peak VRAM, and sampler output differences.
