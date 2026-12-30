"""Adaptive CUDA recovery budgets. Estimates never alter model precision."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil, isfinite, prod
import re
from weakref import WeakKeyDictionary

MIB = 1024**2
_UNITS = {"bytes": 1, "byte": 1, "b": 1, "kb": 1000, "mb": 1000**2,
          "gb": 1000**3, "tb": 1000**4, "kib": 1024, "mib": MIB,
          "gib": 1024**3, "tib": 1024**4}
_SIZE = r"(\d+(?:\.\d+)?)\s*(bytes?|[kmgt]i?b|b)\b"


@dataclass(frozen=True)
class FailureMemory:
    allocation: int = 0
    free: int | None = None
    placement: bool = False


def failure_memory(error):
    """Parse only allocator diagnostics, never retain the exception/frame."""
    message = str(error)
    def read(pattern, fallback):
        match = re.search(pattern, message, re.IGNORECASE)
        if match is None:
            return fallback
        value = float(match[1]) * _UNITS[match[2].lower()]
        return int(value) if isfinite(value) and 0 <= value <= 1024**5 else fallback
    return FailureMemory(read(r"tried to allocate\s+" + _SIZE, 0),
                         read(_SIZE + r"\s+is free", None),
                         bool(getattr(error, "_forge_placement_rolled_back", False)))


def plan_reserve(memory, minimum, overhead, inference, *, available=None, total=None,
                 workspace=0, prior_request=0, prior_headroom=0, observed=0,
                 failure=None, retry=True):
    """Return incremental bytes; preserve the caller and configured floors.

    The optional increment is limited by usable capacity after reclamation.
    A floor exceeding available memory is deliberately NOT lowered.
    """
    # A failed placement may never publish a successful load observation.
    # Its original caller floor is nevertheless a hard requirement.
    floor = max(inference, max(0, memory, minimum or 0, prior_request if retry else 0) + overhead)
    margin = max(128*MIB, min(512*MIB, (total or 8*1024**3)//32))
    target = max(floor, workspace + overhead + margin, observed * 1.25 + overhead + margin)
    if retry:
        failure = failure or FailureMemory()
        deficit = max(0, failure.allocation - (failure.free or 0))
        previous = max(floor, prior_request + overhead)
        if not failure.placement:
            previous = max(previous, prior_headroom)
        target = max(target, previous + max(margin, deficit + margin))
    if available is not None:
        target = max(floor, min(target, max(0, available)))
    return max(0, ceil(target - overhead))


class RetryBudget:
    """Keep one adaptive plan per target during a single retry.

    Later load calls may increase an explicit caller floor, but must not
    interpret their own earlier retry reserve as another allocation failure.
    """
    def __init__(self, failure=None):
        self.failure = failure
        self._target = None
        self._reserve = 0

    def text_reserve(self, patcher, memory, minimum):
        if self._target is not patcher:
            self._reserve = adaptive_reserve(patcher, memory, minimum, text=True, failure=self.failure)
            self._target = patcher
        self._reserve = max(self._reserve, memory, minimum or 0, 0)
        return self._reserve


def prompt_shape(prompt):
    # No second tokenization or prompt content retained. UTF-8 length plus
    # template allowance is a conservative proxy, not an exact token count.
    if not isinstance(prompt, (list, tuple)) or not prompt or not all(isinstance(p, str) for p in prompt):
        return 1, 512
    return len(prompt), max(77, max(len(p.encode("utf-8", errors="replace")) for p in prompt) + 64)


def estimate_workspace(batch, tokens, width, mlp, heads, element, staged, outputs=1):
    # Current block activations, requested intermediate outputs, and a
    # conservative attention score buffer. Do not reserve all model weights.
    rows = batch * tokens
    return staged + rows * ((6 + outputs) * width + 3 * mlp) * element + batch * heads * tokens**2 * 4


@dataclass(frozen=True)
class MemorySample:
    available: int
    total: int
    allocated: int
    peak: int
    reclaimable: int = 0
    physical_free: int = 0
    reusable: int = 0

    @property
    def capacity(self):
        """Potential budget after safe eviction, not live execution headroom."""
        return min(self.total, self.available + self.reclaimable)


def observed_growth(before, after):
    # Global peak counters are never reset. An unchanged historical peak
    # cannot establish the current invocation's peak workspace.
    peak = after.peak - before.allocated if after.peak > before.peak else 0
    return max(0, after.allocated - before.allocated, peak)


class WorkspaceHistory:
    def __init__(self):
        self.owners = WeakKeyDictionary()

    def remember(self, owner, key, value):
        if value <= 0:
            return
        entries = self.owners.setdefault(owner, OrderedDict())
        recent = entries.pop(key, ())
        entries[key] = (*recent, int(value))[-3:]
        while len(entries) > 8:
            entries.popitem(last=False)

    def estimate(self, owner, key):
        return max(self.owners.get(owner, {}).get(key, (0,)))


_HISTORY = WorkspaceHistory()
_CURRENT = ContextVar("forge_oom_workspace", default=None)


def _sample(device):
    import torch
    from backend.physical_vram import clamp_physical_free
    try:
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        allocated = stats["allocated_bytes.all.current"]
        peak = stats["allocated_bytes.all.peak"]
        reusable = max(0, stats["reserved_bytes.all.current"] - stats["active_bytes.all.current"])
        from backend import aimdo_runtime
        reclaimable = max(0, int(aimdo_runtime.reclaimable_bytes(device)))
        physical_free = max(0, clamp_physical_free(free, device))
        return MemorySample(min(total, physical_free + reusable),
                            total, allocated, peak, reclaimable, physical_free, reusable)
    except (RuntimeError, AssertionError, KeyError, AttributeError) as error:
        from backend.aimdo_safety import AimdoOwnershipError
        if isinstance(error, AimdoOwnershipError):
            raise
        return None


class _Observation:
    def __init__(self, patcher, prompt, outputs):
        self.patcher = patcher
        self.batch, self.tokens = prompt_shape(prompt)
        self.outputs = outputs
        self.key = (patcher.patches_uuid, str(patcher.load_device), self.batch,
                    1 << (self.tokens - 1).bit_length(), outputs)
        self.load_key = None
        self.before = None
        self.request = 0


@contextmanager
def observe_text(patcher, prompt, outputs=1):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (_CURRENT.get() is not None or patcher.load_device.type != "cuda"
            or not hasattr(patcher, "model")):
        yield
        return
    try:
        state = _Observation(patcher, prompt, outputs)
        # Request accounting is unconditional. Allocator sampling on the
        # successful path remains an optional performance-profile feature.
        state.measure = single_gpu_flag("memory_safeguards")
    except (TypeError, AttributeError, ValueError):
        yield
        return
    token = _CURRENT.set(state)
    try:
        yield
        if state.before is not None:
            after = _sample(patcher.load_device)
            if after is not None and state.load_key is not None:
                try:
                    _HISTORY.remember(patcher.model, state.load_key, observed_growth(state.before, after))
                except (TypeError, RuntimeError):
                    pass  # Optional telemetry must never invalidate a successful encode.
    finally:
        _CURRENT.reset(token)


def _load_key(state):
    from backend import memory_management as mm
    from backend.placement_scope import requested_scope
    patcher = state.patcher
    # Scope and declared text dtype may change without a new model object.
    return (*state.key, patcher.patches_uuid, str(mm.text_encoder_dtype(patcher.load_device)),
            tuple(requested_scope(patcher.model)))


def record_text_request(patcher, memory, minimum):
    """Record explicit requirements BEFORE attempting any placement."""
    state = _CURRENT.get()
    if state is not None and state.patcher is patcher:
        state.request = max(state.request, 0, memory, minimum or 0)


def record_text_load(patcher, memory, minimum):
    record_text_request(patcher, memory, minimum)
    state = _CURRENT.get()
    if state is not None and state.patcher is patcher and state.measure:
        state.before = _sample(patcher.load_device)
        try:
            state.load_key = _load_key(state)
        except (TypeError, RuntimeError, AttributeError, ValueError):
            state.load_key = None


def output_count(engine):
    count = 1
    for name, processor in vars(engine).items():
        if name.startswith("text_processing_engine"):
            layers = getattr(getattr(processor, "text_encoder", None), "layer", None)
            if type(layers) in (list, tuple):
                count = max(count, len(layers))
    return count


def _geometry(patcher, *, text, batch, tokens, outputs):
    """Metadata only: logical dimensions and declared computation dtypes."""
    import torch
    from backend import memory_management as mm
    from backend.placement_scope import excluded, requested_scope
    root = patcher.model
    scope = requested_scope(root)
    dtype = (mm.text_encoder_dtype(patcher.load_device) if text else
             getattr(getattr(root, "diffusion_model", root), "computation_dtype", torch.float16))
    width = mlp = heads = staged = 0
    element = 2
    def positive(value):
        return value if type(value) is int and value > 0 else 0
    def bytes_of(value):
        return max(2, getattr(value, "itemsize", 2)) if isinstance(value, torch.dtype) else 2
    for name, module in root.named_modules():
        if excluded(scope, name):
            continue
        cfg = getattr(module, "config", None)
        def field(*names):
            return max((positive(cfg.get(k) if isinstance(cfg, dict) else getattr(cfg, k, None)) for k in names), default=0)
        width = max(width, field("hidden_size", "d_model"))
        mlp = max(mlp, field("intermediate_size", "d_ff"))
        heads = max(heads, field("num_attention_heads", "num_heads"))
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim < 2:
            continue
        compute = getattr(weight, "computation_dtype", None) or getattr(module, "_computation_dtype", None)
        compute = compute or getattr(module, "computation_dtype", None)
        factory = getattr(module, "factory_kwargs", None)
        if isinstance(factory, dict):
            compute = compute or factory.get("dtype")
        # A native FP32 parameter remains a conservative FP32 estimate even
        # when the default text dtype is FP16. No casts are performed here.
        compute = compute or (weight.dtype if weight.dtype in
                              (torch.float16, torch.bfloat16, torch.float32) else dtype)
        storage = weight.numel() * weight.element_size()
        logical = getattr(weight, "tensor_shape", None)
        if not isinstance(logical, (tuple, list, torch.Size)):
            logical = weight.shape
        logical = tuple(logical)
        incoming = positive(getattr(module, "in_features", None))
        outgoing = positive(getattr(module, "out_features", None))
        if incoming and outgoing:
            logical = (outgoing, incoming)
        logical_bytes = prod(logical) * bytes_of(compute)
        element = max(element, bytes_of(compute))
        # Quantized/converted weight and its dense materialization may coexist.
        materialization = max(storage, logical_bytes)
        if weight.dtype != compute or type(weight) is not torch.nn.Parameter:
            materialization = max(materialization, storage + logical_bytes)
        staged = max(staged, materialization)
    return estimate_workspace(batch, tokens, width, mlp, heads, element, staged, outputs) if text else staged


def adaptive_reserve(patcher, memory=0, minimum=None, *, text, failure=None, prompt=None, retry=True):
    from backend import memory_management as mm
    state = _CURRENT.get()
    if state is not None and state.patcher is not patcher:
        state = None
    batch, tokens = (state.batch, state.tokens) if state is not None else prompt_shape(prompt)
    outputs = state.outputs if state is not None else 1
    sample = _sample(patcher.load_device)
    try:
        geometry = _geometry(patcher, text=text, batch=batch, tokens=tokens, outputs=outputs)
    except (RuntimeError, TypeError, AttributeError, ValueError):
        geometry = 0  # opaque formats still use the caller and failure evidence
    try:
        learned = _HISTORY.estimate(patcher.model, _load_key(state)) if state is not None else 0
    except (TypeError, RuntimeError, AttributeError, ValueError):
        learned = 0
    before = state.before if state is not None else None
    signal = failure
    overhead = mm.extra_reserved_memory()
    reserve = plan_reserve(memory, minimum, overhead, mm.minimum_inference_memory(),
                           available=sample.capacity if retry and sample is not None else None,
                           total=sample.total if sample is not None else None,
                           workspace=geometry, observed=learned, failure=signal,
                           prior_request=state.request if state is not None else 0,
                           prior_headroom=before.available if before is not None else 0, retry=retry)
    if retry:
        mm.logger.info("Adaptive CUDA reserve: %.0f MiB total (geometry %.0f, observed %.0f, failed allocation %.0f, driver free %.0f, reusable Torch %.0f, reclaimable VBAR %.0f MiB)",
                       (reserve + overhead)/MIB, geometry/MIB, learned/MIB,
                       (signal.allocation if signal is not None else 0)/MIB,
                       sample.physical_free/MIB if sample is not None else -1,
                       sample.reusable/MIB if sample is not None else -1,
                       (sample.reclaimable if sample is not None else 0)/MIB)
    return reserve


def text_workspace(patcher, prompt=None, *, memory=0, minimum=None):
    """Total native text workspace target for non-retry placement decisions."""
    from backend import memory_management as mm
    return adaptive_reserve(patcher, memory, minimum, text=True, prompt=prompt, retry=False) + mm.extra_reserved_memory()
