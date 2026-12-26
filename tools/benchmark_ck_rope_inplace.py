"""Offline CUDA comparison of CK out-of-place and in-place RMSNorm+RoPE.

Use the same Forge Python environment, for example:
    python tools/benchmark_ck_rope_inplace.py --mode anima --tokens 4096
    python tools/benchmark_ck_rope_inplace.py --mode lumina-gqa --tokens 2048
    python tools/benchmark_ck_rope_inplace.py --mode qwen21 --tokens 2048
Never executed inside the denoising loop.
"""
import argparse
import json
import statistics

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("anima", "lumina-gqa", "qwen21"),
                        default="anima")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=24)
    a = parser.parse_args()
    if (not torch.cuda.is_available() or a.tokens <= 0 or a.heads <= 0
            or not 1 <= a.dim <= 256 or a.dim % 2 or a.kv_heads <= 0
            or a.repeats < 1 or a.warmup < 0):
        parser.error("requires CUDA and positive, supported tensor dimensions")
    if a.mode != "lumina-gqa":
        a.kv_heads = a.heads
    from backend.quant_ops import ck
    cuda = ck.list_backends().get("cuda", {})
    if not cuda.get("available") or cuda.get("disabled"):
        parser.error("native Comfy-Kitchen CUDA kernels unavailable")
    device = torch.device(a.device)
    dtype = torch.float16
    torch.manual_seed(100)
    # Deliberately use views of one packed projection, as in native models.
    packed = torch.randn(1, a.tokens, (a.heads + 2 * a.kv_heads) * a.dim,
                         device = device, dtype=dtype)
    q, k, v = torch.split(packed, [a.heads * a.dim,
                                    a.kv_heads * a.dim,
                                    a.kv_heads * a.dim], dim=-1)
    q = q.view(1, a.tokens, a.heads, a.dim)
    k = k.view(1, a.tokens, a.kv_heads, a.dim)
    q_original, k_original = q.clone(), k.clone()
    freqs = torch.randn(1, a.tokens, 1, a.dim // 2, 2, 2,
                        device = device, dtype=torch.float32)
    qw = torch.rand(a.dim, device=device)
    kw = torch.rand(a.dim, device=device)

    if a.mode == "lumina-gqa":
        def regular():
            return (ck.rms_rope1(q, freqs, qw),
                    ck.rms_rope1(k, freqs, kw))

        def inplace():
            return (ck.rms_rope1_(q, freqs, qw),
                    ck.rms_rope1_(k, freqs, kw))
    else:
        op = "rms_rope_split_half" if a.mode == "anima" else "rms_rope"
        def regular():
            return getattr(ck, op)(q, k, freqs, qw, kw)

        def inplace():
            return getattr(ck, op + "_")(q, k, freqs, qw, kw)

    def reset():
        q.copy_(q_original)
        k.copy_(k_original)

    def measure(fn):
        for _ in range(a.warmup):
            reset()
            result = fn()
            del result
        torch.cuda.synchronize(device)
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        samples = []
        for _ in range(a.repeats):
            reset()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
            del result
        return (statistics.median(samples),
                max(0, torch.cuda.max_memory_allocated(device) - initial))

    with torch.inference_mode():
        reset()
        expected = tuple(t.clone() for t in regular())
        reset()
        got = inplace()
        torch.cuda.synchronize(device)
        err = max(float((lhs.float() - rhs.float()).abs().max())
                  for lhs, rhs in zip(expected, got))
        baseline_ms, baseline_peak = measure(regular)
        inplace_ms, inplace_peak = measure(inplace)

    print(json.dumps({
        "gpu": torch.cuda.get_device_name(device),
        "mode": a.mode, "tokens": a.tokens,
        "heads": a.heads, "kv_heads": a.kv_heads,
        "head_dim": a.dim, "dtype": str(dtype),
        "baseline_ms": round(baseline_ms, 5),
        "inplace_ms": round(inplace_ms, 5),
        "speedup_ratio": round(baseline_ms / inplace_ms, 4) if inplace_ms else None,
        "baseline_extra_peak_mib": round(baseline_peak / 1048576, 2),
        "inplace_extra_peak_mib": round(inplace_peak / 1048576, 2),
        "max_abs_error": round(err, 6),
    }, indent=2))


if __name__ == "__main__":
    main()
