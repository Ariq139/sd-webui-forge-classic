# Krea 2 text encoder on a single 8 GiB GPU

These paths preserve the 12 pre-layer conditioning taps (2, 5, ..., 35), the
Qwen prompt template and the checkpoint's original weight precision by default.

## Automatic memory safeguards

- Native, unpatched text-only Qwen3-VL-4B placement leaves the vision branch
  on the CPU. When the existing intermediate-only shortcut is available, it
  also excludes the unused final language block and final normalization.
  Accounting uses the active size; reference-image conditioning and external
  unscoped loads restore full placement. A scope transition releases only the
  affected encoder before recomputing placement.
- The raw text-conditioning LRU retains at most 64 MiB / 16 entries on CPU.
  Unchanged prompts can bypass encoder placement, even if the outer scheduled
  conditioning cache was invalidated by resolution or steps. Model revision,
  precision settings, hooks, patches, reference images, the existing
  Persistent Cond Cache option, and host pressure gate reuse. Explicit cache
  clearing also clears this LRU. Returned tensors never alias the persistent cache.
- Native text ConvRot dense fallback uses bounded output-row tiles when
  memory is tight, and retries a failed read-only linear with smaller tiles
  after releasing the failed allocation. It does not quantize activations.
- The smaller active encoder and cache misses feed the existing smart memory
  manager, allowing it to preserve more denoiser residency. No reservation is
  reduced merely because the weights are INT8.

## Explicit experiments (off by default)

Use with `--experimental-performance`. Hardware admission selects compatible paths:

| Flag | Purpose |
| --- | --- |
| Prompt pairs | Equal-length pairs and layerwise divergent-prefix reuse; limited to native text-only dense or full-precision INT8 linear math. Prefix reuse requires executed weights already resident. |
| Weight-only Triton | Optional FP32-activation fused INT8-weight ConvRot GEMM. No additional activation quantization. Requires compatible Triton and Ampere or newer. A sampled-column check gates each geometry. |
| Encoder activation quantization (disabled) | Changes numerical precision: uses pinned CUTLASS INT8 activation math for late language MLP down projections (layers 27–34), with BF16 input/output. Do not enable for quality-sensitive production without paired tests. |

Optional paths fall back if unsupported or on allocation failure. Pair reuse can coexist with weight-only Triton; the raw cache is keyed by the selected policy. These flags do not change img2img reference
conditioning. The fused kernel is not a proven speedup on the 3060 Ti.

## Hybrid checkpoint tool (optional)

Only use two safetensors variants of the **same original Qwen3-VL-4B model**.
The tool copies complete projection groups and quantization metadata, rather
than trying to recover lost precision from INT4 weights. Select the layers
explicitly; there is no measured optimal layer allocation.

```sh
python tools/krea_hybrid_encoder.py int4.safetensors int8.safetensors hybrid.safetensors --int8-layers 0-7,27-34 --confirm-same-source --dry-run
```

Remove `--dry-run` to write a new checkpoint. The input files remain untouched.
The example layer split is a candidate, not a quality recommendation.
Architecture/geometry checks cannot establish common model provenance.

## Required validation on RTX 3060 Ti

Compare the same checkpoint, prompt, seed, resolution, CFG and sampler using
Automatic VRAM, with batch 1/2 and 2–4 distinct prompts. Measure cold/warm
conditioning, sampling, peak CUDA allocation/reservation and host memory.
Cover cache hits/misses, changing sampling parameters, switching encoder
checkpoints, text LoRAs, txt2img → reference img2img → txt2img, and OOM retry.
Use the original INT8 weight-only conditioning as the baseline for numerical
and visual comparisons. Compare all 12 hidden-state taps, not only a final
image. Do not enable an experimental path by default before these checks.

No single-GPU CUDA benchmark or image-quality result is claimed by this patch.

## Unified experimental profile

The Krea experiments are controlled by `--experimental-performance`.
Hardware and request admission choose compatible implementations. Encoder activation
quantization remains disabled to preserve conditioning precision. The hybrid tool
remains a separate offline operation. Multimodal preparation now encodes reference
VAE latents before loading the full text/vision encoder when admitted. Persistent
reference latent caching remains disabled until deterministic VAE behavior is verified.
