# Forge Neo documentation

This directory contains current architecture/guides, performance and validation records, and development history. Start with the sections below; `docs/architecture/module-map.md` owns the current directory structure and relocation map.

## Architecture

Current structure, relocation map, AIMDO/VBAR design and cleanup notes.

| Document | Description |
| --- | --- |
| [architecture/architecture-cleanup.md](architecture/architecture-cleanup.md) | Architecture cleanup and style review |
| [architecture/batch-e-aimdo.md](architecture/batch-e-aimdo.md) | Batch E — optional AIMDO / VBAR weight residency |
| [architecture/module-map.md](architecture/module-map.md) | Upstream-compatible hybrid layout and relocation map |

## Guides

User- and contributor-facing instructions for models and video.

| Document | Description |
| --- | --- |
| [guides/editing-and-reference-models.md](guides/editing-and-reference-models.md) | Edit and reference model instructions |
| [guides/ideogram4.md](guides/ideogram4.md) | Ideogram 4 |
| [guides/instructions.md](guides/instructions.md) | Neo Instructions |
| [guides/ltx-video.md](guides/ltx-video.md) | LTX-2.3 video |

## Performance

Single-GPU profiles, memory safeguards and historical optimization records.

| Document | Description |
| --- | --- |
| [performance/anima-cache-aware-prefetch.md](performance/anima-cache-aware-prefetch.md) | Anima: cache-aware weight look-ahead |
| [performance/automatic-memory-safeguards.md](performance/automatic-memory-safeguards.md) | Automatic memory safeguards |
| [performance/cold-start-followup.md](performance/cold-start-followup.md) | Cold-start follow-up |
| [performance/comfy-advanced-ports.md](performance/comfy-advanced-ports.md) | Additional Comfy-inspired ports in PR 8 |
| [performance/comfy-cross-model-adaptations.md](performance/comfy-cross-model-adaptations.md) | PR #8: cross-model ComfyUI adaptations |
| [performance/comfy-memory-adaptation.md](performance/comfy-memory-adaptation.md) | Comfy-inspired memory adaptation for PR 8 |
| [performance/comfy-remaining-ports.md](performance/comfy-remaining-ports.md) | Remaining cross-model adaptations |
| [performance/first-generation-preparation.md](performance/first-generation-preparation.md) | First-generation preparation diagnostics |
| [performance/krea-loading-and-offloading.md](performance/krea-loading-and-offloading.md) | Native Krea loading and offloading follow-up |
| [performance/model-fitting-followup.md](performance/model-fitting-followup.md) | PR 8: single-GPU model-fitting follow-up |
| [performance/native-bounded-workspace-expansion.md](performance/native-bounded-workspace-expansion.md) | Native bounded workspace expansion |
| [performance/native-cooperative-pressure.md](performance/native-cooperative-pressure.md) | Native cooperative allocation pressure |
| [performance/native-dynamic-kv.md](performance/native-dynamic-kv.md) | Native dynamic invariant storage |
| [performance/native-memory-adaptation-expansion.md](performance/native-memory-adaptation-expansion.md) | Native memory adaptation expansion |
| [performance/native-memory-followup.md](performance/native-memory-followup.md) | Native memory follow-up |
| [performance/native-reference-graph-expansion.md](performance/native-reference-graph-expansion.md) | Native reference tier and resident graph expansion |
| [performance/qwen21-owned-residual.md](performance/qwen21-owned-residual.md) | Qwen Image 2.1: owned FP16 residual cleanup |
| [performance/single-gpu-performance.md](performance/single-gpu-performance.md) | Single-GPU performance profiles |
| [performance/ui-performance-followup.md](performance/ui-performance-followup.md) | UI performance and execution flow |

## Validation

Workload-specific validation reports and measurements.

| Document | Description |
| --- | --- |
| [validation/krea/batch-and-recovery-validation.md](validation/krea/batch-and-recovery-validation.md) | Krea batch and workspace recovery validation |
| [validation/krea/norm-and-wan-placement.md](validation/krea/norm-and-wan-placement.md) | Krea norm transfers and one-frame Wan placement |
| [validation/krea/text-encoder-optimization.md](validation/krea/text-encoder-optimization.md) | Krea 2 text encoder on a single 8 GiB GPU |
| [validation/krea/transfer-policy.md](validation/krea/transfer-policy.md) | Additional Krea txt2img transfer and final-block experiments |
| [validation/krea/txt2img-optimization.md](validation/krea/txt2img-optimization.md) | Krea 2 txt2img: bounded single-GPU denoiser execution |
| [validation/lora-sampling-performance.md](validation/lora-sampling-performance.md) | LoRA sampling overhead |
| [validation/prompt-randomizer-validation.md](validation/prompt-randomizer-validation.md) | Prompt Randomizer Integrated: validation |
| [validation/vae-tile-transfer.md](validation/vae-tile-transfer.md) | Tiled VAE host-transfer follow-up |

## Development history

Memory/execution roadmap checkpoints and restructuring records.

| Document | Description |
| --- | --- |
| [development/memory-roadmap/batch-a.md](development/memory-roadmap/batch-a.md) | Batch A — baseline and native residency/transfer infrastructure |
| [development/memory-roadmap/batch-b.md](development/memory-roadmap/batch-b.md) | Batch B — text encoder and conditioning residency |
| [development/memory-roadmap/batch-c.md](development/memory-roadmap/batch-c.md) | Batch C — denoiser residency and execution |
| [development/memory-roadmap/batch-d.md](development/memory-roadmap/batch-d.md) | Batch D — VAE phase residency, recovery and lifecycle |
| [development/memory-roadmap/batch-e.md](development/memory-roadmap/batch-e.md) | Batch E — AIMDO/VBAR weight residency and integrated recovery |
| [development/memory-roadmap/hardening-and-restructuring.md](development/memory-roadmap/hardening-and-restructuring.md) | Cross-pipeline hardening and restructuring records |
| [development/memory-roadmap/README.md](development/memory-roadmap/README.md) | Memory and execution roadmap history |

