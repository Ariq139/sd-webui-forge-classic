# Anima: cache-aware weight look-ahead

## Identified redundant work

At 38023cff, Anima SelfCrossAttention.forward already caches text cross-attention
K/V after the first admitted evaluation. However, WeightPrefetch.stage scans the
next block's CPU weights without consulting that invariant. It can therefore stage
K and V projection weights (and K normalization weights) that the next block
never reads. These transfers occupy the same bounded workspace as useful
self-attention, query/output and MLP transfers. Repeated steps can waste PCIe
bandwidth on low-VRAM partial residency, including CFG1 and CFG2.

The earlier modulation-cache exclusion in the scheduler does not cover these
cross-attention projections. This change extends the same scheduling concept
to exact already-admitted cross-attention invariants, not to speculative
invariants or denoiser outputs.

## Implementation and scope

- Factor the invariant-key construction so the read-only probe and consumer
  cannot accidentally differ on revision, condition, geometry, dtype, stride
  or tensor version.
- Native Anima installs an evaluation-local prefetch filter under the existing
  remaining_experiments flag. Native Block and SelfCrossAttention forward
  identities and ordinary invariant eligibility must match.
- Exclude only K/V and their normalization modules on an exact cache hit, and
  only when at least one of those weights is actually on CPU. Do not skip the
  query, output projection, self-attention, or MLP.
- Preserve the original consumer/cache lookup and all ordinary weight casting.
  A false or stale scheduling hint cannot replace a computation or change the
  output; a late cache miss performs its normal transfer. No additional GPU
  allocation, retained tensor, cross-request state or automatic flag change.
- Other architectures keep their existing prefetch behavior.

## Validation

Two regression tests cover probe/consumer agreement, dependency hooks, changed
tensor versions, condition/revision/geometry isolation, no-cache admission and
absence of cache side effects. These tests were added but not executed here.
The repository checkout is unavailable in this environment (GitHub DNS failure);
no CUDA benchmark or full model execution is available.

Benchmark on the RTX 3060 Ti with identical Anima INT8 + Turbo LoRA checkpoint,
prompt, seed, sampler and flags against 38023cff. Test --experimental, CFG1/2,
8 and 21 steps, 1024-square, batch size/count 1x1, 4x1 and 4x128 where supported.
Measure useful vs unused prefetched bytes, total H2D time, per-step throughput,
end-to-end wall time, minimum free VRAM, cache hit rate and output fidelity.
Also test long/scheduled prompts and a cache budget too small for cross-K/V.
No improvement is expected for fully resident or invariant-cache-miss workloads.
No measured speedup or memory reduction is claimed.
