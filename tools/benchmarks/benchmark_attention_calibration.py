"""Offline CK-vs-SDPA shape measurement. Never runs during generation.

Example: python tools/benchmark_attention_calibration.py --output attention_sm86.json
Enable only after reviewing the output: FORGE_ATTENTION_CALIBRATION=<path>
Only exact-shape rules that reject the default SDPA route are emitted.
"""
import argparse
import json
import statistics
from pathlib import Path

import torch


def elapsed_ms(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        timings.append(begin.elapsed_time(end))
    return statistics.median(timings)


def run(shapes, warmup, repeats):
    from backend.quant_ops import ck
    from backend.kernels.attention.attention_calibration import shape_key
    from backend.attention import _should_use_pytorch_for_ck_int8_attention

    device = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(device)
    policy = {"torch": str(torch.__version__),
              "device": f"sm{cc[0]}{cc[1]}", "rules": {}}
    observations = []
    with torch.inference_mode():
        for shape in shapes:
            batch, heads, queries, keys, dim, precision = shape
            dtype = getattr(torch, precision)
            try:
                q = torch.randn(batch, heads, queries, dim, device=device, dtype=dtype)
                k = torch.randn(batch, heads, keys, dim, device=device, dtype=dtype)
                v = torch.randn_like(k)
                if not _should_use_pytorch_for_ck_int8_attention(
                        q, k, v, heads, None, True, {}):
                    observations.append({"shape": shape, "skip": "outside default safety cap"})
                    continue
                def sdpa():
                    return torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, dropout_p = 0.0)
                def kitchen():
                    return ck.int8_attention(q, k, v, scale=None, attn_mask=None)
                p = sdpa()
                c = kitchen()
                max_abs = float((p - c).abs().max())
                mean_abs = float((p - c).abs().mean())
                sdpa_ms = elapsed_ms(sdpa, warmup, repeats)
                ck_ms = elapsed_ms(kitchen, warmup, repeats)
                # A rule only rejects the existing SDPA route when the measured
                # native CK kernel is reliably faster and its outputs are close.
                prefer_ck = ck_ms < sdpa_ms * 0.98 and max_abs <= 0.1 and mean_abs <= 0.005
                if prefer_ck:
                    key = shape_key(batch, heads, queries, keys, dim, precision, True)
                    policy["rules"][key] = False
                observations.append(dict(shape=shape, sdpa_ms=sdpa_ms, ck_ms=ck_ms,
                                         max_abs = max_abs, mean_abs=mean_abs,
                                         prefer_ck = prefer_ck))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                observations.append({"shape": shape, "skip": "OOM"})
    return policy, observations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", action="append", default=[],
                        help="B:H:Q:K:D[:float16|bfloat16]; repeat for many shapes")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=24)
    options = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("requires NVIDIA Ampere or newer")
    shapes = options.shape or [
        "1:16:512:77:64:float16",
        "1:16:1024:77:64:float16",
        "1:16:2048:77:64:float16",
        "1:16:512:512:64:float16",
        "1:16:1024:1024:64:float16",
        "1:16:2048:2048:64:float16",
    ]
    parsed = []
    for item in shapes:
        fields = item.split(":")
        if len(fields) not in (5, 6):
            parser.error(f"invalid shape: {item}")
        *dims, precision = fields if len(fields) == 6 else [*fields, "float16"]
        if precision not in ("float16", "bfloat16"):
            parser.error("precision must be float16 or bfloat16")
        try:
            b, h, q, k, d = (int(value) for value in dims)
        except ValueError:
            parser.error(f"invalid integers in shape: {item}")
        if not all(0 < v <= 32768 for v in (b, h, q, k, d)):
            parser.error(f"invalid dimension: {item}")
        parsed.append((b, h, q, k, d, precision))
    policy, results = run(parsed, options.warmup, options.repeats)
    options.output.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
