# Automatic memory safeguards

The automatic single-CUDA profile now includes bounded memory paths independently of the experimental performance toggle. The existing disable-auto-performance switch disables the automatic admission policy. No model quantization, precision, image size, or requested image count is silently reduced.

- Supported packed embedding formats gather the required rows. Eligible GGUF linear layers can use bounded dequantization and retry allocation OOMs with smaller tiles.
- On constrained hosts, available physical RAM and Windows commit headroom govern transfer concurrency, prefetch budgets and new pinned-memory registrations. At safe model placement boundaries, critical pressure can release idle registrations after synchronizing outstanding transfers. Re-registration occurs on subsequent eligible placement.
- Owned checkpoint dictionaries are consumed by subtree where the loader contract permits it. This reduces concurrent source and destination tensor lifetime; it is not a fully lazy safetensors file loader. Original offloaded GGUF data can remain packed until required.
- Inactive eligible text encoder storage can become file-backed under critical host pressure. Temporary backing is private, bounded to 12 GiB with at least 2 GiB of free disk headroom, and preserves tied storage. File backing makes pages reclaimable; it does not guarantee an immediate reduction in resident RAM. Disk latency can increase.
- Standard eligible 2D LoRA merges can bound their dense intermediate tiles. Unsupported adapter layouts, callbacks and mutation-sensitive cases keep their original paths.
- Adaptive VAE OOM retries shrink legal tiles and reuse output accumulation buffers; the output dimensions are unchanged.
- Eligible finite native txt2img jobs keep already-saved PNGs as file references rather than decoded images. Unsaved and auxiliary images remain intact. Admission excludes overwrite settings, explicit grid requirements, extension callbacks and custom gallery truncation. Missing or changed files produce a partial-result warning.
- Eligible native txt2img batches on small CUDA GPUs may split into smaller batches when the existing memory estimate requires it. Selected scripts, batch-observing hooks, retained latent/pixel requirements and unsupported models keep their original batch contract. Batch shape and tiled arithmetic can alter floating-point rounding.

These are guarded optimizations, not an OOM-free guarantee. Test cold model loading, sustained generation, model changes, VAE retries, host commit pressure, and result recovery on real 6 GiB VRAM / 16 GiB RAM hardware before merging. The full application and Windows/CUDA integration are not established by CPU helper tests.


## Re-audit corrections

- Q8_0 fallback decodes signed bytes; the new tests use known negative codes rather than comparing a decoder with itself.
- GGUF bounded execution can stage CPU packed row slices directly. Transfer and dense/native GEMM failures share an OOM boundary; a failed initial tile attempt retries fewer rows. The packed fast path is preferred where it fits.
- Automatic CPU embedding gathering includes the validated INT4 metadata layouts without requiring the three resident/experimental switches. The single automatic embedding setting can disable this policy; existing explicit experimental switches retain their previous meaning.
- VAE retry records the fitted geometry before execution and also adapts forced tiled decode/encode under automatic policy.
- Inactive audited bundled callbacks (including ControlNet and LoRA scheduling) no longer block ordinary native jobs. Unknown and active extensions remain conservative.
- Numbered RGB PNG saves can compact on successful atomic no-clobber publication. Unsupported filesystems and collisions keep decoded pixels; earlier retained samples are materialized before an in-job overwrite. A retained-gallery job uses synchronous saving. Recovery still reports missing or externally changed files.
- Optional pin reclamation continues after recoverable unregister refusals, retaining the original owners and suspending further registrations until all outstanding pins are released. Device errors still propagate.

The eager checkpoint-file materialization limit on Windows is unchanged; the incremental consumer does not solve OOM before loading starts. The above changes do not constitute a measured CUDA or Windows memory guarantee.
