"""Bounded native denoiser transfer evidence and conservative fresh-load placement."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from statistics import median
from threading import RLock
from weakref import WeakKeyDictionary, ref

_STORE = WeakKeyDictionary()
_PLACEMENT_STORE = WeakKeyDictionary()
_LOCK = RLock()
_SESSION = ContextVar("forge_residency_session", default=None)
_ACTIVE = ContextVar("forge_residency_capture", default=None)
_MAX_PENDING = 128
_MAX_MODULES = 2048
_SAMPLES = 3


def transfer_cost(service_ms, exposed_ms=None):
    """Use exposed compute-stream stall; service time is the legacy fallback."""
    if not isfinite(service_ms) or service_ms <= 0:
        return None
    if exposed_ms is None:
        return service_ms
    if not isfinite(exposed_ms) or exposed_ms < 0:
        return None
    # Small service term breaks ties for entirely hidden copies. Do not
    # assume a fast copy is necessarily the transfer that stalls compute.
    return min(service_ms, exposed_ms) + 0.05 * service_ms


def runtime_evidence(model, device, revision):
    with _LOCK:
        entry = _STORE.get(model)
        if entry is None or entry[0] != (str(device), revision):
            return {}
        return {name: median(values) for name, values in entry[1].items() if len(values) >= 2}


class Capture:
    def __init__(self):
        self.owner = self.key = self.entry = None
        self.names = {}
        self.pending = {}
        self.accepted = []
        self.seen = set()

    def enter(self, model, device, revision, prefixes=("blocks.",)):
        key = (str(device), revision)
        if self.owner is None or self.owner() is not model or self.key != key:
            self.pending.clear()
            self.owner, self.key = ref(model), key
            self.names = {id(module): name for name, module in model.named_modules() if name.startswith(prefixes) and getattr(module, "weight", None) is not None}
            # The exact owner tree bounds names and each module has a
            # bounded history. Keep the pending-event cap independent.
            with _LOCK:
                entry = _STORE.get(model)
                if entry is None or entry[0] != key:
                    entry = (key, {})
                    _STORE[model] = entry
                self.entry = entry
        self.poll()
        self.accepted.clear()
        self.seen.clear()

    def reserve(self, module, device):
        if self.key is None or str(device) != self.key[0]:
            return None
        name = self.names.get(id(module))
        if (name is None or name in self.seen or len(self.pending) + len(self.seen) >= _MAX_PENDING
                or name in self.pending):
            return None
        with _LOCK:
            if len(self.entry[1].get(name, ())) >= _SAMPLES:
                return None
        self.seen.add(name)
        return name

    def poll(self):
        remaining = {}
        for name, events in self.pending.items():
            start, end, wait_start, wait_end = events
            if not end.query() or wait_end is not None and not wait_end.query():
                remaining[name] = events
                continue
            service = start.elapsed_time(end)
            exposed = wait_start.elapsed_time(wait_end) if wait_end is not None else None
            elapsed = transfer_cost(service, exposed)
            if elapsed is not None:
                with _LOCK:
                    owner = self.owner()
                    if owner is not None and _STORE.get(owner) is self.entry:
                        self.entry[1].setdefault(name, deque(maxlen=_SAMPLES)).append(elapsed)
        self.pending = remaining

    def finish(self, success):
        if success:
            self.pending.update((name, (start, end, wait_start, wait_end))
                                for name, start, end, wait_start, wait_end in self.accepted)
            self.poll()
        self.accepted.clear()
        self.seen.clear()

    def close(self):
        self.pending.clear()
        self.accepted.clear()
        self.names.clear()
        self.owner = self.entry = self.key = None


@contextmanager
def sampling_residency_scope():
    session = Capture()
    token = _SESSION.set(session)
    try:
        yield session
        # Do not poll after a failed generation/device error.
        session.poll()
    finally:
        try:
            session.close()
        finally:
            _SESSION.reset(token)


@contextmanager
def capture_residency(model, device, revision, prefixes=("blocks.",)):
    session = _SESSION.get()
    if session is None or _ACTIVE.get() is not None:
        token = _ACTIVE.set(None)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
        return
    session.enter(model, device, revision, prefixes)
    token = _ACTIVE.set(session)
    success = False
    try:
        yield
        success = True
    finally:
        try:
            session.finish(success)
        finally:
            _ACTIVE.reset(token)


class TransferTicket:
    def __init__(self, capture, name, start, stream):
        self.capture, self.name, self.start, self.stream = capture, name, start, stream
        self.end = None

    def finish(self):
        import torch
        self.end = torch.cuda.Event(enable_timing=True)
        self.end.record(self.stream)

    def begin_wait(self, stream):
        if self.end is None or _ACTIVE.get() is not self.capture or stream == self.stream:
            return None
        import torch
        start = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        return start

    def accept(self, wait_start=None, consumer=None):
        # Staged but unconsumed copies never contribute residency evidence.
        if self.end is not None and _ACTIVE.get() is self.capture:
            wait_end = None
            if wait_start is not None:
                import torch
                wait_end = torch.cuda.Event(enable_timing=True)
                wait_end.record(consumer)
            self.capture.accepted.append((self.name, self.start, self.end, wait_start, wait_end))
            self.end = None
            return wait_end
        return None


def begin_transfer(module, device, stream=None):
    capture = _ACTIVE.get()
    if capture is None:
        return None
    name = capture.reserve(module, device)
    if name is None:
        return None
    import torch
    stream = stream if stream is not None else torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    return TransferTicket(capture, name, start, stream)


def record_placement_samples(model, device, revision, samples):
    """Record actual placement-copy intervals after the existing load sync."""
    if not samples:
        return
    key = (str(device), revision)
    with _LOCK:
        entry = _PLACEMENT_STORE.get(model)
        if entry is None or entry[0] != key:
            entry = (key, {})
            _PLACEMENT_STORE[model] = entry
        names = dict(model.named_modules())
        for name, start, end in samples:
            if name not in names:
                continue
            elapsed = start.elapsed_time(end)
            if isfinite(elapsed) and elapsed > 0:
                entry[1].setdefault(name, deque(maxlen=_SAMPLES)).append(elapsed)


def placement_evidence(model, device, revision):
    with _LOCK:
        entry = _PLACEMENT_STORE.get(model)
        if entry is None or entry[0] != (str(device), revision):
            return {}
        # Placement service is not exposed stall. Require repeat
        # measurements and use a padded maximum as an eviction-cost proxy.
        return {name: max(values) * 1.25 for name, values in entry[1].items() if len(values) >= 2}


def adaptive_resident_set(loading, evidence, budget, streams, prefixes=("blocks.",), *, placement=None, group_swaps=False,
                          root_prefix="diffusion_model."):
    """Try measured swaps without increasing the baseline bytes or scratch reserve.

    Replay ModelPatcher.load's admission arithmetic in its original order.
    Only fresh CPU weights and manual-cast main-block modules may change
    decisions. Incoming weights need actual runtime stall evidence; a
    baseline resident candidate may use repeated placement service samples.
    """
    if not evidence or not loading or streams < 0 or not isfinite(budget):
        return None
    if (len({row[2] for row in loading}) != len(loading)
            or any(row[0] < 0 or row[1] < 0 or getattr(row[3], "forge_patched_weights", False)
                   or any(p.device.type != "cpu" for p in row[4].values()) for row in loading)):
        return None
    parameter_ids = [id(p) for row in loading for p in row[4].values()]
    if len(set(parameter_ids)) != len(parameter_ids):
        return None
    scratch = [row[0] + sum(x[1] for x in loading[i + 1:i + 1 + streams]) for i, row in enumerate(loading)]

    def replay(forced=None):
        used = reserve = 0
        selected = set()
        for i, row in enumerate(loading):
            potential = max(reserve, scratch[i])
            fits = used + row[1] + potential < budget
            admit = fits if forced is None else i in forced
            if admit:
                if not fits:
                    return None
                used += row[1]
                selected.add(i)
            else:
                reserve = potential
        return selected, used, reserve

    baseline, used, reserve = replay()
    scores = {}
    observed = set()
    for i, row in enumerate(loading):
        if (row[2].startswith(root_prefix) and row[2].removeprefix(root_prefix).startswith(prefixes)
                and hasattr(row[3], "parameters_manual_cast")):
            name = row[2].removeprefix(root_prefix)
            score = evidence.get(name)
            if type(score) in (float, int) and isfinite(score) and score > 0:
                scores[i] = score
                observed.add(i)
            elif i in baseline and placement:
                proxy = placement.get(name)
                if type(proxy) in (float, int) and isfinite(proxy) and proxy > 0:
                    scores[i] = proxy
    selected = baseline.copy()
    # A bounded search, not a new global placement algorithm.
    for _ in range(4):
        # Candidate order considers stall saved per resident byte, while
        # the actual acceptance still requires positive absolute gain and
        # replay of the exact original weight and scratch ceilings.
        density = lambda i: scores[i] / max(1, loading[i][1])
        outgoing = sorted(selected & scores.keys(), key=lambda i: (density(i), scores[i], i))[:16]
        incoming = sorted(observed - selected, key=lambda i: (-density(i), -scores[i], i))[:16]
        best = None
        for dst in incoming:
            for src in outgoing:
                gain = scores[dst] - scores[src]
                if scores[dst] < 1.15 * scores[src] or (best is not None and gain <= best[0]):
                    continue
                proposal = (selected - {src}) | {dst}
                result = replay(proposal)
                if (result is not None and result[1] <= used and result[2] <= reserve
                        and result[1] + result[2] < budget):
                    best = gain, proposal
        # Try a bounded two-for-one exchange only if the original search stalls.
        if best is None and group_swaps:
            from itertools import combinations

            def consider(destinations, sources):
                nonlocal best
                saved = sum(scores[i] for i in destinations)
                cost = sum(scores[i] for i in sources)
                gain = saved - cost
                if not isfinite(gain) or saved < 1.15 * cost or (best is not None and gain <= best[0]):
                    return
                proposal = (selected - set(sources)) | set(destinations)
                result = replay(proposal)
                if (result is not None and result[1] <= used and result[2] <= reserve
                        and result[1] + result[2] < budget):
                    best = gain, proposal

            for dst in incoming[:4]:
                for sources in combinations(outgoing[:4], 2):
                    consider((dst,), sources)
            for src in outgoing[:4]:
                for destinations in combinations(incoming[:4], 2):
                    consider(destinations, (src,))
        if best is None:
            break
        selected = best[1]
    if selected != baseline:
        return frozenset(loading[i][2] for i in selected)
    return None
