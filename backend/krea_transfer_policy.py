"""Small CPU-only feedback policies for native Krea txt2img.

Placement decisions are made on fresh loads, never by moving live weights
while a sampler or captured graph owns them. Cache availability affects only
placement, not which outputs are computed.
"""
from collections import OrderedDict
from weakref import ref, WeakKeyDictionary
from math import isfinite

MIB = 1024**2
_FUSION = WeakKeyDictionary()
_TIMING = OrderedDict()


def record_fusion(model, revision, hit):
    old = _FUSION.get(model)
    samples, rate = old[1:] if old is not None and old[0] == revision else (0, 0.0)
    rate = float(hit) if not samples else 0.75 * rate + 0.25 * float(hit)
    _FUSION[model] = (revision, min(32, samples + 1), rate)


def fusion_is_cold(model, revision):
    old = _FUSION.get(model)
    return old is not None and old[0] == revision and old[1] >= 4 and old[2] >= 0.75


def phase_resident_set(loading, budget, streams, *, cold, selected=None):
    """Swap cold text-fusion residents for hot blocks within original ceilings.

    Rows match ModelPatcher._load_list. Unknown/aliased/patched states decline.
    The ordinary fit guard remains authoritative when applying the plan.
    """
    if not cold or not loading or streams < 0 or not isfinite(budget) or budget <= 0:
        return None
    if (len({r[2] for r in loading}) != len(loading)
            or any(r[0] < 0 or r[1] <= 0 or getattr(r[3], "forge_patched_weights", False)
                   or any(p.device.type != "cpu" for p in r[4].values()) for r in loading)):
        return None
    identities = [id(p) for r in loading for p in r[4].values()]
    if len(set(identities)) != len(identities):
        return None
    scratch = [r[0] + sum(x[1] for x in loading[i + 1:i + 1 + streams]) for i, r in enumerate(loading)]

    def replay(forced=None):
        used = reserve = 0
        actual = set()
        for i, row in enumerate(loading):
            potential = max(reserve, scratch[i])
            fits = used + row[1] + potential < budget
            admit = fits if forced is None else i in forced
            if admit:
                if not fits:
                    return None
                used += row[1]
                actual.add(i)
            else:
                reserve = potential
        return actual, used, reserve

    baseline = replay(None if selected is None else {i for i, r in enumerate(loading) if r[2] in selected})
    if baseline is None:
        return None
    current, used, reserve = baseline
    original = current.copy()

    def eligible(i, prefixes):
        r = loading[i]
        return hasattr(r[3], "parameters_manual_cast") and r[2].startswith(prefixes)

    # Search a bounded number of one-for-one swaps. Never increase the
    # loader's original resident bytes or offload scratch reservation.
    # Bound full-list replays, not just successful swaps.
    attempts = 0
    for _ in range(8):
        cold_rows = sorted((i for i in current if eligible(i, ("diffusion_model.txtfusion.", "diffusion_model.txtmlp."))),
                           key = lambda i: loading[i][1], reverse=True)[:24]
        hot_rows = sorted((i for i in range(len(loading)) if i not in current
                           and eligible(i, ("diffusion_model.blocks.",))),
                          key = lambda i: loading[i][1], reverse=True)[:48]
        best = None
        for src in cold_rows:
            for dst in hot_rows:
                if loading[dst][1] > loading[src][1]:
                    continue
                if attempts >= 128:
                    break
                attempts += 1
                proposal = (current - {src}) | {dst}
                result = replay(proposal)
                if result is not None and result[1] <= used and result[2] <= reserve and result[1] + result[2] < budget:
                    best = proposal
                    break
            if best is not None or attempts >= 128:
                break
        if best is None:
            break
        current = best
    return frozenset(loading[i][2] for i in current) if current != original else None


def timing_key(owner, revision, device, signature, budget, persistent):
    # No GPU tensors, streams or events retained across requests.
    layout = tuple((name, str(p.device), str(p.dtype), tuple(p.shape))
                   for name, p in owner.named_parameters())
    return (id(owner), revision, str(device), signature, budget, persistent, layout)


def restore_timing(owner, key, timing, headroom):
    value = _TIMING.get(key)
    if value is None or value[0]() is not owner:
        return False
    _, copy, compute, samples, deep, margin = value
    timing.copy_ms, timing.compute_ms, timing.samples, timing.deep = copy, compute, samples, deep
    headroom.margin = min(headroom.ceiling, max(headroom.floor, margin))
    _TIMING.move_to_end(key)
    return True


def remember_timing(owner, key, timing, headroom):
    if timing.samples < 3 or not all(isfinite(v) and v > 0 for v in (timing.copy_ms, timing.compute_ms)):
        return
    _TIMING[key] = (ref(owner), timing.copy_ms, timing.compute_ms, timing.samples, timing.deep, headroom.margin)
    _TIMING.move_to_end(key)
    while len(_TIMING) > 8:
        _TIMING.popitem(last=False)


def segment_width(n, k, m, element, budget, retained, *, row_scale=True):
    # Double-buffered packed tiles plus activation quantization and one
    # tile's output. A scalar weight scale is expanded by CUTLASS to N rows.
    remaining = min(64 * MIB, budget - retained) - m * (k + 4) - (0 if row_scale else 8)
    per_row = 2 * k + (8 if row_scale else 4) + m * element
    rows = min(n, remaining // max(1, per_row)) // 128 * 128
    return rows if 128 <= rows < n else 0


def graph_worth_trying(*, offloaded, prefetch_budget, staging_active, enough_headroom):
    # The graph path currently suppresses prefetch for the entire forward.
    # Do not gamble on a small launch saving when that would remove useful H2D overlap.
    return enough_headroom and not staging_active and not (offloaded and prefetch_budget > 0)
