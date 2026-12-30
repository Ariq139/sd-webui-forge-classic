"""Paired CUDA benchmark of native Comfy-Kitchen GQA versus K/V replication.

This is a standalone opt-in measurement, never run during generation.
Example:
  python tools/benchmark_ck_attention_gqa.py --heads 24 --kv-heads 8 --q 2048 --k 2048 --dim 128
  python tools/benchmark_ck_attention_gqa.py --heads 24 --kv-heads 8 --q 1024 --k 2048 --dim 128 --dtype bfloat16
"""
import argparse
import json
import statistics

import torch


def timed(fn, warmup, repetitions, device):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
        del value
    peak_bytes = max(0, torch.cuda.max_memory_allocated(device) - start_bytes)
    return statistics.median(samples), peak_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--heads", type=int, default=24)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--q", type=int, default=2048)
    p.add_argument("--k", type=int, default=2048)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--repeats", type=int, default=32)
    opts = p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA device not available")
    device = torch.device(opts.device)
    if (opts.batch < 1 or opts.heads < 1 or opts.kv_heads < 1
            or opts.heads % opts.kv_heads or not 1 <= opts.dim <= 256
            or opts.q < 1 or opts.k < 1 or opts.warmup < 0 or opts.repeats < 1):
        p.error("invalid GQA geometry")
    from backend.quant_ops import ck
    if not ck.int8_attention_is_available(device):
        p.error("Comfy-Kitchen native INT8 attention is unavailable")
    dtype = getattr(torch, opts.dtype)
    torch.manual_seed(45)
    with torch.inference_mode():
        q = torch.randn(opts.batch, opts.heads, opts.q, opts.dim, device=device, dtype=dtype)
        k = torch.randn(opts.batch, opts.kv_heads, opts.k, opts.dim, device=device, dtype=dtype)
        v = torch.randn_like(k)
        repeat = opts.heads // opts.kv_heads

        def native():
            return ck.int8_attention(q, k, v)

        def legacy():
            return ck.int8_attention(
                q, k.repeat_interleave(repeat, dim=1),
                v.repeat_interleave(repeat, dim=1))

        compact = native()
        reference = legacy()
        abs_error = (compact.float() - reference.float()).abs()
        torch.cuda.synchronize(device)
        native_ms, native_peak = timed(native, opts.warmup, opts.repeats, device)
        legacy_ms, legacy_peak = timed(legacy, opts.warmup, opts.repeats, device)
        report = {
            "device": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "shape": {"batch": opts.batch, "query_heads": opts.heads,
                      "kv_heads": opts.kv_heads, "queries": opts.q,
                      "keys": opts.k, "head_dim": opts.dim, "dtype": opts.dtype},
            "native_ms": round(native_ms, 4),
            "replicated_ms": round(legacy_ms, 4),
            "speedup_ratio": round(legacy_ms / native_ms, 4) if native_ms else None,
            "native_extra_peak_mib": round(native_peak / 1048576, 2),
            "replicated_extra_peak_mib": round(legacy_peak / 1048576, 2),
            "max_abs_error_vs_replicated_ck": round(abs_error.max().item(), 6),
            "mean_abs_error_vs_replicated_ck": round(abs_error.mean().item(), 6),
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
