# Haoming neo synchronization

Fork parent: `151a395cc624dd828de8c6996715e8c28ffa6bb9`
Upstream parent: `f8fb54273a50e328c92b93cf3e62aa5c7e2b9f71`
Common ancestor: `8b582a826d7e8e8f44b668c76305222a9268abf8`

Integrates the 26 upstream commits affecting 35 paths. Uses a real two-parent
merge; no path relocations, new branches, history rewriting or force push.
Upstream-only files are retained exactly except the two newly imported batching
components that require integration. All overlapping paths were reconciled
against the common ancestor, not copied wholesale over Neo.

## Resolution decisions

- Preserve the consuming/deferred checkpoint loader, pread/parallel reads,
  native packed layouts, adaptive workspace policy, AIMDO leases, scoped
  placement and source ownership. Apply upstream embedding-storage dtype
  selection before deferred materialization, preserve the requested output
  dtype on both normal and selective row execution, and respect explicit
  FP32 text encoding. Select the actual encoder execution CUDA device,
  including CPU-resident token tables.
- Integrate upstream device enumeration/unload, ROCm attention architecture
  additions, single-frame causal convolution, Qwen3.5 positional embedding
  dtype and mmap tagging. Mark only genuine mmap loads, not pread buffers.
  Keep upstream mmap CPU backup retention on ordinary placement, with
  backing-storage alias checks; Neo shadow/AIMDO admission is not disabled
  by a redundant mmap backup. Existing model-reload teardown remains
  authoritative. Keep checkpoint_tiles as an alias to checkpoint_titles.
- Merge upstream PiD, Spectrum and Forecast Cache extension changes;
  propagate post-composite suffix/infotext overrides through Neo save paths,
  and restore the exact predictor sigma schedule in a finally block.
- Add upstream prompt lookahead as a separate bounded optional owner
  (deferred_sampling_group_size defaults to 1). Do not combine it with
  Neo bulk/reordered/grouped/infinite jobs, scheduled adapters, reference
  conditioning, mutable encoder/extension paths or incompatible settings.
  Include model generation in admission, isolate speculative cache writes,
  and do not swallow fatal CUDA ownership/context failures. Keep legacy
  process_images calls when there is no conditioning group. Retain Neo's
  grouped image initialization, bounded gallery, prompt metadata, and
  private recovery callback paths. PNG metadata is read before resize,
  with finite/range-checked numeric values.
- Adopt paced background animation and explicit output counts for built-in
  legacy submit handlers, retain Neo's negative callback IDs and legacy
  one-argument helper. Preserve the architecture metadata-based modelHelp
  predicate rather than reverting to upstream preset-display-string matching.
  Keep private result restoration; apply upstream legacy result-copy fix.
  Include upstream gallery sizing, data-dir resource paths, script changes,
  checkpoint UI updates and comfy-kitchen 0.2.45 requirement.
- Enable --experimental --aimdo --pynvml --cuda-allocator native in the
  user launch scripts by explicit request; keep --uv on Linux. Document
  additional graph, adapter and Triton experiments without enabling them.
  AIMDO remains an optional dependency with runtime feasibility fallback.

## Validation limits

Source-level three-way reconciliation through GitHub's repository connector.
Direct checkout is blocked by DNS; full local git merge/compile, CPU regression
tests (skipped by request), application startup, GPU/driver tests, numerical
parity and performance acceptance are not claimed. The upstream dependency
bump and new script/extension paths require runtime regression checks. The
conservative overlapping-path resolutions intentionally favor existing Neo
ownership and compatibility guarantees over unrestricted speculative reuse.
