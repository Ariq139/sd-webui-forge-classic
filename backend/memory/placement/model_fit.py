"""Conservative fresh placement packing and bounded text-fusion geometry."""
from math import isfinite

import torch

MIB = 1024**2
DEFAULT_STAGE_PREFIXES = ("diffusion_model.blocks.",)


def fit_candidate(row, stage_prefixes=DEFAULT_STAGE_PREFIXES):
    """Restrict optional exchanges to caller-admitted native stage modules."""
    _, size, name, module, _ = row
    return (size > 0 and name.startswith(stage_prefixes)
            and hasattr(module, "parameters_manual_cast")
            and not getattr(module, "weight_function", None)
            and not getattr(module, "bias_function", None))


def fit_rows(loading, budget, streams, selected=None, *, minimum_gain=MIB,
             stage_prefixes=DEFAULT_STAGE_PREFIXES):
    """Improve whole-module packing without changing the loader's fit checks.

    Preserve an explicit measured plan; otherwise try a bounded single swap
    among native manual-cast modules in explicitly admitted stage prefixes.
    Never increase scratch. The default preserves the original block contract.
    """
    if not loading or not isfinite(budget) or budget <= 0 or streams < 0:
        return None
    names = [r[2] for r in loading]
    if len(set(names)) != len(names) or any(
            r[0] < 0 or r[1] < 0 or getattr(r[3], "forge_patched_weights", False)
            or any(p.device.type != "cpu" for p in r[4].values()) for r in loading):
        return None
    ids = [id(p) for r in loading for p in r[4].values()]
    if len(ids) != len(set(ids)):
        return None
    scratch = [r[0] + sum(t[1] for t in loading[i + 1:i + 1 + streams]) for i, r in enumerate(loading)]

    def replay(wanted=None):
        used = reserve = 0
        actual = set()
        for i, row in enumerate(loading):
            potential = max(reserve, scratch[i])
            fits = used + row[1] + potential < budget
            admit = fits if wanted is None else i in wanted
            if admit:
                if not fits:
                    return None
                actual.add(i)
                used += row[1]
            else:
                reserve = potential
        return actual, used, reserve

    if selected is not None and not set(selected) <= set(names):
        return None
    baseline = replay(None if selected is None else {i for i, name in enumerate(names) if name in selected})
    if baseline is None:
        return None
    original, used, reserve = baseline
    if used + reserve >= budget:
        return None
    candidates = [i for i, row in enumerate(loading) if fit_candidate(row, stage_prefixes)]
    incoming = sorted((i for i in candidates if i not in original), key=lambda i: (-loading[i][1], i))[:32]

    def fill(seed):
        current = replay(seed)
        if current is None or current[2] > reserve:
            return None
        for dst in incoming:
            if dst in current[0]:
                continue
            trial = replay(current[0] | {dst})
            if trial is not None and trial[2] <= reserve and trial[1] + trial[2] < budget:
                current = trial
        return current

    best = fill(original)
    if best is None:
        return None
    if selected is None:
        # At most eight bounded exchanges, without touching the original
        # measured plan or non-main-block modules.
        outgoing = sorted((i for i in candidates if i in original), key=lambda i: (loading[i][1], i))[:8]
        for src in outgoing:
            trial = fill(original - {src})
            if (trial is not None and len(trial[0]) > len(original)
                    and trial[1] >= best[1] + minimum_gain):
                best = trial
    if best[1] < used + minimum_gain or best[2] > reserve:
        return None
    return frozenset(names[i] for i in best[0])


def text_fusion_chunk(batch_layers, tokens, width, hidden, element, *, cap=64 * MIB):
    """Bound the layerwise temporary estimate, not the full input tensor."""
    if min(batch_layers, tokens, width, hidden, element, cap) <= 0:
        return 0
    per_layer = tokens * (4 * width + 2 * hidden) * element
    return min(batch_layers, max(1, cap // per_layer))


def layerwise_chunks(x, blocks, chunk, invoke):
    """Layer taps are independent batch rows; own a retry-safe destination."""
    if chunk < 1 or x.ndim != 3:
        raise ValueError("Invalid layerwise tile")
    out = x.clone(memory_format=torch.contiguous_format)
    for block in blocks:
        for start in range(0, out.shape[0], chunk):
            part = out[start:start + chunk]
            value = invoke(block, part)
            if value is not part:
                part.copy_(value)
    return out


def optional_budget(capacity, retained, free, margin):
    """New optional allocations may not consume protected driver headroom."""
    return max(0, min(max(0, capacity - retained), max(0, free - margin)))
