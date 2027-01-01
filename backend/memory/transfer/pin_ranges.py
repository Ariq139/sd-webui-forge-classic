"""Non-overlapping host registrations with logarithmic overlap queries."""
from bisect import bisect_left
from collections.abc import MutableMapping


class HostUnregisterError(RuntimeError):
    """An owned registration could not be released; its owner stays live."""


def reclaim_registered_keys(pinned, release, groups=None):
    """Try independent registrations, preserving failed owners and aliases."""
    failures = []
    skipped = set()
    for key in list(pinned):
        if key not in pinned or key in skipped:
            continue
        try:
            release(key)
        except HostUnregisterError as error:
            failures.append((key, str(error)))
            if groups is not None and key in groups:
                skipped.update(groups[key][0])
    return failures


class PinnedRanges(MutableMapping):
    def __init__(self):
        self._sizes = {}
        self._starts = []

    def __getitem__(self, start):
        return self._sizes[start]

    def __iter__(self):
        return iter(self._sizes)

    def __len__(self):
        return len(self._sizes)

    def overlaps(self, start, size):
        if size <= 0:
            return False
        i = bisect_left(self._starts, start)
        return ((i > 0 and self._starts[i - 1] + self._sizes[self._starts[i - 1]] > start)
                or (i < len(self._starts) and self._starts[i] < start + size))

    def __setitem__(self, start, size):
        if start in self._sizes and self._sizes[start] == size:
            return
        if start <= 0 or size <= 0 or self.overlaps(start, size):
            raise ValueError("invalid or overlapping host registration")
        self._starts.insert(bisect_left(self._starts, start), start)
        self._sizes[start] = size

    def __delitem__(self, start):
        del self._sizes[start]
        self._starts.pop(bisect_left(self._starts, start))

    def clear(self):
        self._sizes.clear()
        self._starts.clear()


def pin_ranges_overlap(ranges, start, size):
    # Preserve compatibility with tests/extensions supplying a plain mapping.
    if type(ranges) is PinnedRanges:
        return ranges.overlaps(start, size)
    return any(start < other + length and other < start + size
               for other, length in ranges.items())


class ProjectionPins:
    def __init__(self):
        self.groups = {}

    def register(self, keys, owner, pinned, pin):
        keys = tuple(keys)
        if len(keys) < 2 or len(set(keys)) != len(keys) or any(k in pinned for k in keys):
            return False
        if not pin(owner):
            return False
        group = (keys, owner)
        for key in keys:
            self.groups[key] = group
            pinned.add(key)
        return True

    def release(self, key, pinned, unpin):
        group = self.groups.get(key)
        if group is None:
            return False
        keys, owner = group
        if not unpin(owner):
            # Preserve registration owner and all keys until cleanup can succeed.
            raise HostUnregisterError(f"Unable to unregister coalesced weight storage: {key}")
        for member in keys:
            del self.groups[member]
            pinned.remove(member)
        return True
