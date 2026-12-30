# Additional Comfy-inspired ports in PR 8

## Scope and enablement

Reviewed ComfyUI d165b10a4d38dd71a2e3202429fe8ce187b2cfb5 and
Comfy-Kitchen releases 0.2.40, 0.2.43 (a08f42362f390a959470e601d461adadadddb29e)
and 0.2.44 (ab8e3cb3656344814806ef58622389ffbe0dbedf).
These are bounded native Forge adaptations. Use `--experimental` to opt in.
The established automatic profile remains the default, with
`--disable-auto-performance` available as a baseline. The existing dependency
pin is retained; audited newer APIs do not imply support for arbitrary versions.

## Implemented

- Exact native storage/ABI admission for the audited Kitchen versions, including
  explicit rejection of incompatible tiled or resident-only metadata in
  canonical transfer adapters. Experimental deferred packed payloads preserve
  version identity when the reader can do so without duplicating large CPU
  matrices; only small versionless companions are cloned.
- A gathered byte arena for typed transfer parts, with alignment padding and
  underlying storage capacity charged exactly. Reuse is allowed only after
  transfer and audited consumer completion. Canonical model data is untouched.
- Direct combined projection population for eligible native INT8 and grouped
  W4A8/W6A8. Grouped packing requires compatible pinned CPU operands, low token
  count, native backend selection, sufficient workspace and no active prefetch
  pipeline; existing LoRA/extension or unsupported geometry falls back.
- Bounded public LoRA bypass for small admitted additive projections, and
  simple FP32 LoHa/LoKr weight merge with a complete, out-of-place result before
  committing the original weight update. Complex CP/factored, offset, DoRA,
  OFT and custom-function cases use the existing patcher. No additional
  quantization or changes to checkpoint bytes.
- Native compound INT8 activation/residual dispatch, including gated Krea
  MLP residuals, unmodulated Krea text-head RMSNorm and an already coalesced
  text-fusion projection group. Do not reinterpret Krea's attention sigmoid
  gate as MOSS SiTU; these are different mathematical operations. MOSS retains
  its existing SiTU input-act path. New fusion is subject to model, batch,
  backend, precision, shape, and headroom guards.
- Optional cold-load direct reads into independently allocated dense CPU
  destinations in the existing consuming safetensors loader, only when the
  native pread reader validated the file. Check identity, exact dtype, shape,
  byte span and file size before writing; ordinary loader still performs its
  standard version bookkeeping. No repeated SSD reads during sampling and no
  bypass of an explicit no-mmap policy.
- One private request-scoped small-M W4A8/W6A8 packed GEMV layout, selected
  only after repeated use of a versioned CPU source with one or two rows,
  compatible metadata, no active prefetch, and live headroom. Charge the entire
  arena and decode lookup to the existing workspace (at most 32 MiB, and
  initially at most half the remaining allowance). Do not repack canonical
  model storage. This is aimed at repeated tiny projections, not large image
  batches; it may never be admitted in typical Krea/Anima denoising.
- Avoid optional dense MLP and owned normalization tiling when the normal
  operation has sufficient allocator-aware headroom; keep batch suppression.
  New graph/preparation/transfer cleanup respects request ownership, and
  graph output-copy OOM retires the slot rather than replaying the work.

## Remaining boundaries

These ports do not provide AIMDO virtual-address reservation/page remapping,
its allocator/malloc-graph compiler, or capture of a graph whose offloaded
weights are physically remapped. No direct SSD-to-GPU execution pipeline,
unrestricted permanent resident repacking, or complex adapter bypass is
implemented. The audited upstream INT8 large-M tiled GEMM optimization is
HIP-specific; it is not an NVIDIA Ampere improvement. The bounded native
approximations above are not equivalent to the full upstream allocator.
Do not force a new fast path if its kernel, metadata, source lifetime,
precision, or memory budget is not established.

## Verification and regression acceptance

Five focused tests passed without importing PyTorch: two standard-library
checkpoint-destination tests, two Kitchen ABI/layout-policy tests, and the
arena alignment/padding test. All six mirrored source and test files matched
their exact Git blob hashes and passed Python compilation. The checkpoint
tests cover exact bytes, dtype/shape/span rejection and changed-file detection.
No PyTorch CPU tests or CPU CI workflows were run. The local environment has
no CUDA device or full Forge checkout. New CUDA-specific tests, including
graph result-copy allocation failure and transfer-arena ownership, have not
been executed. There is no measured GPU speedup or stability claim.

Compare the base branch, default PR profile and `--experimental` on RTX
3060 Ti / Ryzen 3900X. For Krea and Anima use identical checkpoints, seed,
sampler, steps, dimensions, CFG, attention settings and adapters. Record:

- Cold launch and first generation, separating checkpoint/hash, text encoding,
  placement, kernel compilation, graph warmup, denoising and VAE decode.
- At least five warm single-image runs, batch size 2 and 4 where supported,
  batch count greater than one, and repeated requests with changing prompts.
  Compare denoise time per step, images/minute and end-to-end latency.
- Peak and post-phase allocated/reserved VRAM, driver-free memory, shared
  GPU memory, process RAM and commit. Confirm phase cleanup before decode,
  model switches, resolution changes and subsequent runs.
- Native path hits, H2D bytes, waits and graph capture/replay time; if the
  new path is slower, record the actual dispatch rather than treating
  eligibility as benefit.
- Same-seed numerical/output comparisons, LoRA/LoHa/LoKr changes, cancellation,
  deliberate low headroom and OOM recovery. A CUDA error or output mismatch
  is not resolved merely by a successful policy test.

Use the existing baseline opt-out to isolate regressions. Keep newly enabled
paths experimental until target-device measurements establish benefit.
