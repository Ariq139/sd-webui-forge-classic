"""Persist geometry-only packing choices; replay all admission arithmetic."""
from hashlib import sha256
import json
from math import isfinite

MIB = 1024**2
_SCHEMA = "stage-fit-v2"


def geometry(loading, budget, streams, *, stage_prefixes=None):
    from backend.memory.placement.model_fit import DEFAULT_STAGE_PREFIXES, fit_candidate
    stage_prefixes = DEFAULT_STAGE_PREFIXES if stage_prefixes is None else stage_prefixes
    if not loading or len(loading) > 4096 or not isfinite(budget) or budget <= 0 or streams < 0:
        return None
    names = [r[2] for r in loading]
    if len(set(names)) != len(names) or any(
            r[0] < 0 or r[1] < 0 or getattr(r[3], "forge_patched_weights", False)
            or any(p.device.type != "cpu" for p in r[4].values()) for r in loading):
        return None
    ids = [id(p) for r in loading for p in r[4].values()]
    if len(ids) != len(set(ids)):
        return None
    return tuple((r[0], r[1], r[2], bool(fit_candidate(r, stage_prefixes))) for r in loading)


def plan_key(rows, budget, streams):
    # Nearby driver headroom observations can reuse a valid plan, but the
    # actual (unrounded) live budget is used for every acceptance decision.
    payload = json.dumps((rows, int(budget // (32*MIB)), streams), separators=(",", ":"))
    return (_SCHEMA, sha256(payload.encode()).hexdigest())


def replay(rows, budget, streams, wanted=None):
    used = reserve = 0
    actual = set()
    for i, (offload, size, name, _) in enumerate(rows):
        potential = max(reserve, offload + sum(row[1] for row in rows[i + 1:i + 1 + streams]))
        fits = used + size + potential < budget
        admit = fits if wanted is None else name in wanted
        if admit:
            if not fits:
                return None
            actual.add(name)
            used += size
        else:
            reserve = potential
    return actual, used, reserve


def admit_cached_plan(rows, budget, streams, value, *, minimum_gain=MIB):
    if type(value) not in (tuple, list) or not 0 < len(value) <= len(rows) or not all(type(n) is str for n in value):
        return None
    wanted = set(value)
    if len(wanted) != len(value) or not wanted <= {r[2] for r in rows}:
        return None
    original, used, reserve = replay(rows, budget, streams)
    trial = replay(rows, budget, streams, wanted)
    if trial is None or used + reserve >= budget:
        return None
    changed = original ^ wanted
    eligible = {r[2] for r in rows if r[3]}
    if (not changed <= eligible or len(original - wanted) > 1
            or (original - wanted and len(wanted) <= len(original))
            or trial[1] < used + minimum_gain or trial[2] > reserve
            or trial[1] + trial[2] >= budget):
        return None
    return frozenset(wanted)


def cached_fit_rows(loading, budget, streams, selected=None, *, records=None, planner=None,
                    stage_prefixes=None):
    if planner is None:
        from backend.memory.placement.model_fit import fit_rows as planner
    # Never replace a runtime-measured or phase-selected plan with disk data.
    planner_options = {"selected": selected}
    if stage_prefixes is not None:
        planner_options["stage_prefixes"] = stage_prefixes
    rows = geometry(loading, budget, streams, stage_prefixes=stage_prefixes) if selected is None else None
    if rows is None:
        return planner(loading, budget, streams, **planner_options)
    key = plan_key(rows, budget, streams)
    try:
        if records is None:
            from modules.cache import cache
            records = cache("stage-placement-v2")
        result = admit_cached_plan(rows, budget, streams, records.get(key))
    except Exception:
        # Optional local cache failures must not change the native planner.
        records = result = None
    if result is not None:
        return result
    result = planner(loading, budget, streams, **planner_options)
    if result is not None and records is not None:
        try:
            records.set(key, sorted(result), expire=30 * 86400)
        except Exception:
            pass
    return result
