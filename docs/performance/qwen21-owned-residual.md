# Qwen Image 2.1: owned FP16 residual cleanup

Upstream inspiration: ComfyUI #16608
(47e63a20a4cbff2ede31f3b4f3dddf562dd8e6b4), which changes the
post-block FP16 activation clamp from out-of-place to in-place.

## Forge adaptation

At d20c18d5, Qwen Image 2.1 already updates its attention and MLP
residual in place, but then calls fp16_fix, which allocates another
full-sized FP16 residual at the end of every transformer block.
Forge's original helper additionally replaces NaN with zero. Simply
porting the upstream clamp would leave NaNs and change behavior.

The native text-to-image sequence builder concatenates the text and
image streams into owned storage. Under the existing experimental flag,
pass an explicit ownership token only down this audited block chain.
Use nan_to_num_ with the same constants as the ordinary helper. Do not
change public fp16_fix, checkpoint weights, compute dtype, attention
backend or any automatic performance profile. Non-native, referenced,
patched, sharded, autocast, graph capture and observable module-hook
paths retain the original allocation and call contract. The ordinary
stage dispatcher and prefetch policy remain authoritative.

The avoided allocation per admitted FP16 block is
batch * (text_tokens + image_tokens) * hidden_width * 2 bytes.
For example, 4096 image tokens, 512 text tokens and width 4096 at
batch 1 represent 36 MiB of residual storage; batch 4 represents
144 MiB. These are tensor-size calculations, not measured VRAM savings
or speedups. The optimization does not reduce attention or MLP weights
or guarantee that a larger batch fits. BF16 receives no benefit.

## Validation

Added CUDA-only tests for exact NaN/Inf replacement, storage identity,
legacy out-of-place semantics, BF16 bypass and native ownership
admission including hooks, references, controls and flag disabling.
No CPU-only PyTorch tests are requested or executed. Compare default
and --experimental separately against d20c18d5 on the actual GPU:
Qwen Image 2.1 FP16 native txt2img, CFG1/2, short/long prompts,
batch 1 and 4 where supported, 1024 square and larger resolutions,
and 128 sequential batches. Measure total and per-step timing,
peak allocated/reserved/free VRAM, image count/order, numerical
fidelity and OOM/cancellation recovery. Test reference edits and
extensions for unchanged fallback. No hardware results are claimed.
The previous graph and prefix-cache deferrals remain unchanged.
