"""Bounded, replica-local cache of measured batch split decisions."""
from collections import OrderedDict
from math import isfinite
from statistics import median


def workload_key(x, cond):
    if cond is None or len(cond) != 1:
        return None
    item = cond[0]
    def signature(tensor):
        return None if tensor is None else (tuple(tensor.shape), str(tensor.dtype))
    try:
        model_conds = tuple(sorted((key, type(value).__name__, signature(value.cond)) for key, value in item["model_conds"].items()))
        return (tuple(x.shape), str(x.dtype), model_conds, signature(item.get("cross_attn")), signature(item.get("pooled_output")))
    except (AttributeError, KeyError, TypeError):
        return None


class BatchSplitCache:
    def __init__(self, limit=8):
        self.limit = limit
        self.entries = OrderedDict()

    def discard(self, key):
        self.entries.pop(key, None)

    def lookup(self, key, fits):
        split = self.entries.pop(key, None)
        if split is None or not fits(split):
            return None
        self.entries[key] = split
        return split

    def remember(self, key, profile):
        if key is None or profile.candidate is None or profile.selected is None:
            return False
        def cost(split):
            values = profile.measurements.get(split, [])[-profile.samples:]
            if len(values) < profile.samples or not all(isfinite(t) and t > 0 for pair in values for t in pair):
                return None
            return median(max(pair) for pair in values)
        baseline, trial = cost(profile.balanced), cost(profile.candidate)
        if baseline is None or trial is None:
            return False
        selected = profile.candidate if trial < 0.97 * baseline else profile.balanced
        if selected != profile.selected:
            return False
        self.discard(key)
        self.entries[key] = selected
        while len(self.entries) > self.limit:
            self.entries.popitem(last=False)
        return True
