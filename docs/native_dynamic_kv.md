# Native dynamic invariant storage

Extends Forge's existing --experimental Comfy-memory adaptation; no AIMDO or allocator replacement.

## Model contracts
- Anima: exact invariant cross-attention K/V. Restore pinned pairs ahead of the query projection; advisory weight lookahead recognizes eligible host entries.
- Wan T2V: existing text cross-attention K/V and prompt projection; same exact restore and lookahead contract. I2V vision K/V not assumed invariant.
- SD1/SDXL: existing native UNet cross-attention K/V; exact on-demand host restore, no reordering of the query call.
- Qwen Image 2.1: exact resident prefix K/V plus prefix residual, with existing weight stamps and native FP16/batch/shape restrictions. Demote already-admitted prefix entries, restore on demand.
- Flux and Lumina/ZIT: existing audited text-only projection/refiner outputs use the same tier when eligible.
- Krea: immutable native text-fusion features can share the tier when the existing invariant scope is active.
- Chroma, Qwen Image 1.x and MOSS: add guarded native text-only features in non-reference requests. Do not cache their evolving joint image/text attention K/V. MOSS's isolated reference KV, Wan I2V vision, unproved extension paths and distributed execution remain ordinary.

## Limits and fallback
Host capacity <=128 MiB and <= existing invariant budget less adapter reserve. Each entry <=16 MiB. Optional pinned allocations share the existing 32 MiB live host ring cap and registered-memory limit. Preserve RAM/Windows commit reserves. D2H demotion is synchronous; H2D prefetch uses one explicit copy event and holds the source until completion. No quantization or cross-request retention. Staged GPU bytes charge the shared request workspace; restore requires physical free VRAM above the existing activation margin and at least 512 MiB. Evict ordinary optional invariant entries only when competing with a valid bounded base transfer, and cap re-admission to avoid per-step churn. Under host pressure clear the host tier and recompute. Recheck source revision/condition and dependencies through the existing sampler contracts; drain copies before graph capture. No additional cache for changing image self-attention.

## Validation
Regression tests are present in the manually dispatched workflow. CPU tests intentionally not executed per user direction; CUDA execution unavailable in the editing environment. Compare seeded outputs and peak allocated/reserved/physical VRAM, H2D/D2H traffic, host commit and step time with the flag on/off. Include Anima INT8 with Turbo LoRA, Wan T2V, SDXL, Qwen 2.1, Flux/Krea/ZIT and the newly guarded text-only models. Exercise condition/revision changes, low host/VRAM, cancellation and repeated jobs. A cache hit does not establish a speedup: transfers may cost more than recomputing small entries.
