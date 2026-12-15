# Remaining cross-model adaptations

Base: 08c8b464. Keep the automatic performance profile and canonical weights.
All new speculative admission uses existing experimental flags.

- Native Wan T2V: sampling-scoped text embedding, RoPE and cross-attention K/V reuse. Exact condition/revision keys, no latent-dependent cache values. Excludes I2V, concat inputs, references, controls, online weight callbacks and modified model execution. The scheduler may skip K/V look-ahead only for an existing cache hit. Normal projection remains authoritative on a miss.
- Native Qwen Image 2.1 txt2img: text projection, RoPE table and causal text mask reuse; no reuse of denoiser outputs. Image projection still runs per evaluation. Reference-image streams retain their original geometry and projection order.
- Native Wan temporal VAE: allow the existing bounded 16 MiB pinned output transfer for an exact unpatched native temporal decoder with fresh per-call output. Existing batch split, headroom check, local allocation-OOM retry and full temporal decoding remain authoritative. Large video outputs that exceed the cap decline overlap.

CUDA-only regression tests are provided. No GPU performance or numerical equivalence claim is made until executed on the target device. Full checkout is unavailable here (DNS); no CPU-only PyTorch tests are run.
