"""Offline GPU-copy evidence and conservative fresh-load residency ordering."""
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path


_SIGNATURE = "forge::residency_model::"
_PREFIXES = ("forge::weight_transfer::", "forge::weight_prefetch_copy::")
_MAX_PLAN_BYTES = 2 * 1024**2


def model_signature(model):
    """Structural identity only; the user must profile the same checkpoint."""
    rows = [(type(model).__module__, type(model).__qualname__)]
    for name, param in model.named_parameters(remove_duplicate=False):
        rows.append((name, tuple(param.shape), str(param.dtype),
                     type(param).__module__, type(param).__qualname__,
                     str(getattr(param, "_layout_cls", ""))))
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _correlation(event):
    value = event.get("args", {}).get("correlation")
    return value if type(value) is int and value > 0 else None


def trace_plan(trace):
    """Join GPU H2D events to unique CPU runtime calls inside named ranges.

    Durations are GPU copy-engine service time, not exposed stall time.
    Ambiguous correlations and overlapping ranges are discarded, not guessed.
    """
    events = trace.get("traceEvents", ())
    signatures = set()
    ranges = defaultdict(list)
    runtimes = defaultdict(list)
    copies = defaultdict(list)
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if not isinstance(name, str):
            continue
        if name.startswith(_SIGNATURE):
            signatures.add(name[len(_SIGNATURE):])
        start, duration = event.get("ts"), event.get("dur")
        if not _number(start) or not _number(duration) or duration <= 0:
            continue
        category = event.get("cat")
        for prefix in _PREFIXES:
            if name.startswith(prefix) and "::" in name[len(prefix):]:
                module, part = name[len(prefix):].rsplit("::", 1)
                if module and part in ("weight", "bias", "packed"):
                    ranges[(event.get("pid"), event.get("tid"))].append((start, start + duration, module))
                break
        correlation = _correlation(event)
        if correlation is None:
            continue
        if category == "cuda_runtime" and name.startswith("cudaMemcpy"):
            runtimes[correlation].append((event.get("pid"), event.get("tid"), start, start + duration))
        elif category == "gpu_memcpy" and "htod" in name.lower():
            size = event.get("args", {}).get("bytes")
            if type(size) is int and size > 0:
                copies[correlation].append((duration, size))
    if len(signatures) != 1:
        raise ValueError("capture exactly one denoiser structure with the Forge profiler")
    signature, = signatures
    if len(signature) != 64 or any(ch not in "0123456789abcdef" for ch in signature):
        raise ValueError("invalid denoiser signature")
    # Reject overlap on a thread, so binary lookup never attributes a nested
    # or duplicated annotation to an arbitrary parent.
    indexes = {}
    for thread, spans in ranges.items():
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            continue
        indexes[thread] = ([span[0] for span in spans], spans)
    totals = defaultdict(lambda: {"copies": 0, "bytes": 0, "gpu_us": 0.0})
    for correlation, gpu in copies.items():
        cpu = runtimes.get(correlation, ())
        if len(gpu) != 1 or len(cpu) != 1:
            continue
        pid, tid, start, end = cpu[0]
        index = indexes.get((pid, tid))
        if index is None:
            continue
        starts, spans = index
        i = bisect_right(starts, start) - 1
        if i < 0 or end > spans[i][1]:
            continue
        total = totals[spans[i][2]]
        duration, size = gpu[0]
        total["copies"] += 1
        total["bytes"] += size
        total["gpu_us"] += duration
    return {"schema": 1, "model_signature": signature, "modules": dict(totals)}


def load_plan(path, model):
    try:
        with Path(path).open("rb") as file:
            raw = file.read(_MAX_PLAN_BYTES + 1)
        if len(raw) > _MAX_PLAN_BYTES:
            return None
        plan = json.loads(raw)
        if (type(plan) is not dict or plan.get("schema") != 1
                or plan.get("model_signature") != model_signature(model)
                or type(plan.get("modules")) is not dict):
            return None
        return plan["modules"]
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError, AttributeError):
        return None


def _score(evidence):
    if type(evidence) is not dict:
        return None
    copies, size, duration = (evidence.get(k) for k in ("copies", "bytes", "gpu_us"))
    if type(copies) is int and copies >= 2 and type(size) is int and size > 0 and _number(duration) and duration > 0:
        return duration
    return None


def fresh_load_order(loading, evidence):
    """Reorder only fully measured equal-(offload,resident)-size tie groups.

    Input is the original descending-size order. The sequence of sizes and
    the scratch reserve formula remain identical; no live model is migrated.
    """
    if not evidence or any(getattr(item[3], "forge_patched_weights", False)
                           or any(p.device.type != "cpu" for p in item[4].values()) for item in loading):
        return loading
    result = []
    for _, entries in groupby(loading, key=lambda item: item[:2]):
        group = list(entries)
        scores = [_score(evidence.get(item[2].removeprefix("diffusion_model.")))
                  if item[2].startswith("diffusion_model.") and hasattr(item[3], "parameters_manual_cast") else None
                  for item in group]
        if len(group) > 1 and all(score is not None for score in scores):
            group = [entry for _, entry in sorted(zip(scores, group), key=lambda pair: pair[0], reverse=True)]
        result.extend(group)
    return result


def hot_krea_load_order(loading):
    """Prefer repeatedly executed main blocks over cached text fusion in size ties.

    This is a frequency heuristic, not measured transfer latency. Keep size
    ordering and the original scratch reserve identical; never migrate live weights.
    """
    if any(getattr(item[3], "forge_patched_weights", False)
           or any(param.device.type != "cpu" for param in item[4].values()) for item in loading):
        return loading

    def priority(item):
        name = item[2]
        if not hasattr(item[3], "parameters_manual_cast"):
            return 1
        if name.startswith("diffusion_model.blocks."):
            return 2
        if name.startswith(("diffusion_model.txtfusion.", "diffusion_model.txtmlp.")):
            return 0
        return 1

    result = []
    for _, entries in groupby(loading, key=lambda item: item[:2]):
        result.extend(sorted(entries, key=priority, reverse=True))
    return result


def main():
    import argparse
    import gzip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt", encoding="utf-8") as file:
        plan = trace_plan(json.load(file))
    if not plan["modules"]:
        parser.error("no uniquely correlated GPU H2D transfers found; no plan written")
    with args.plan.open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Recorded {len(plan['modules'])} measured modules; equal-size groups only.")


if __name__ == "__main__":
    main()
