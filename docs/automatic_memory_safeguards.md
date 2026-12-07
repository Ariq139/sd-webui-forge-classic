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
