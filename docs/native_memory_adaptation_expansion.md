# Native memory adaptation expansion

This extends the existing experimental Forge adaptation, not AIMDO or the ComfyUI allocator. The base is neo at 2ff869fb564ec8beccf6a7e7ce1761cb9d7658f7. No new dependency, precision change, global allocator hook, or increase to configured memory limits.

- Demand pinning can also defer independent, audited native stage weights in Flux, Lumina/ZIT and Anima. A weak placement-owner binding, exact module identity and revision are checked in the active prefetch session. Incompatible or patched layers retain ordinary transfer semantics; registration ownership stays with ModelPatcher.
- A pinned tile ring admits one host slot when two cannot fit. A one-slot ring waits for its previous H2D event before overwrite; GPU destination events remain independent. The global 32 MiB host ring limit, RAM/commit reserve and pressure declines remain.
- The opt-in shared staging pool retains at most two distinct source identities per geometry, with the same byte cap. Content is version-checked; ordinary copies and trimming prefer untagged storage. Idle capacity is further restricted by physical and activation headroom.
- Flux, Lumina/ZIT and Anima reserve native block activation memory before speculative lookahead. The estimate is conservative; normal weight transfers remain available. Anima releases obsolete norm/attention temporaries sooner.
- Krea may try a third contiguous resident block only with an additional graph-budget-sized free-memory cushion. The existing graph pool budget and final-block exclusion remain. The new span requires a conservative cumulative warmup allocation bound before capture; no new CUDA graph pool.
- Exact dense native inactive VAE parameters may use the existing private file backing at critical host pressure after ordinary full unload. Partial VAE unload is not converted into full unload solely for spill. Existing encoder behavior is preserved.

## Regression validation

The existing manually dispatched regression workflow includes the new CPU contracts and the prior pin, content, graph, and file-backed tests. CUDA tests skip on CPU runners. No automatic workflow trigger is added.

On the target RTX 3060 Ti 8 GiB, compare baseline vs --experimental using identical seeds, sampler, resolution and checkpoint. Test Anima INT8 both without and with Turbo LoRA, Flux/Krea, and ZIT. Check images/latents, first and repeated generation, H2D bytes, step latency, peak allocated/reserved and physical VRAM, pinned bytes, host commit, and encoder/VAE phase changes. Exercise patch revision changes, pressure recovery, failed optional admissions, cancellation, and repeat requests. Record any failed output comparison, increasing memory, or slower cold/repeated generation separately. Revert this commit if the target GPU regresses; do not promote the experimental paths without those measurements.

Actual AIMDO virtual page faulting, malloc graph compiler, direct SSD denoiser streaming, and generalized quantized/LoRA backup spill are deliberately out of scope.
