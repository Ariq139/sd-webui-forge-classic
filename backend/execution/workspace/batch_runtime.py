"""Shared batch guard state, activation headroom and read-only optional execution.

Architecture-specific policies select the features and geometry; this module
owns the common request-local state and preserves nested suppression.
"""
from contextlib import contextmanager
from contextvars import ContextVar

MIB = 1024 ** 2
_BATCH = ContextVar("forge_batch_guard", default=False)
_MODE = ContextVar("forge_batch_mode", default="strict")
_WORKSPACE = ContextVar("forge_batch_workspace", default=None)


def batch_guard_active():
    return _BATCH.get()


@contextmanager
def batch_guard(enabled, *, features, placement_features=(), bounded_features=(), mode="strict"):
    if not enabled:
        yield
        return
    if mode not in ("strict", "placement", "bounded"):
        raise ValueError("Invalid batch guard mode")
    from backend.performance.performance_profile import suppress_features
    allowed = bounded_features if mode == "bounded" else placement_features if mode == "placement" else frozenset()
    # Nested scopes may suppress more features, never undo an outer guard.
    if batch_guard_active() and _MODE.get() != "bounded":
        mode = "strict"
        allowed = frozenset()
    token = _BATCH.set(True)
    mode_token = _MODE.set(mode)
    try:
        with suppress_features(name for name in features if name not in allowed):
            yield
    finally:
        _MODE.reset(mode_token)
        _BATCH.reset(token)


def bounded_batch_active():
    return batch_guard_active() and _MODE.get() == "bounded"


def workspace_margin(rows, width, mlp_width, element_size):
    """Reserve the next native block's live activations and one large INT8 weight."""
    if min(rows, width, mlp_width, element_size) <= 0:
        return None
    # Include two model-width and two MLP-width activations, a native
    # weight transfer, and a fixed allocator/kernel safety margin.
    return max(512 * MIB, rows * (2 * width + 2 * mlp_width) * element_size
               + max(width * mlp_width, width * width) + 128 * MIB)


def workspace_allowance(capacity, free, margin, charged=0):
    if margin is None:
        return 0
    return max(0, min(max(0, int(capacity) - max(0, int(charged))),
                      max(0, int(free) - int(margin))))


class BatchWorkspace:
    def __init__(self, device, margin, session=None):
        self.device = device
        self.margin = margin
        self.session = session
        self.failed = False

    @property
    def ready(self):
        return (self.margin is not None and not self.failed
                and not getattr(self.session, "batch_acceleration_failed", False))


@contextmanager
def batch_workspace(device, rows, width, mlp_width, element_size):
    if not bounded_batch_active():
        yield
        return
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    state = BatchWorkspace(device, workspace_margin(rows, width, mlp_width, element_size),
                           current_prefetch_session())
    token = _WORKSPACE.set(state)
    try:
        yield
    finally:
        _WORKSPACE.reset(token)


def batch_workspace_ready(device=None):
    state = _WORKSPACE.get()
    return (bounded_batch_active() and state is not None and state.ready
            and (device is None or state.device == device))


def batch_optional_allowance(device, capacity, charged=0):
    if not batch_workspace_ready(device):
        return 0
    import torch
    return workspace_allowance(capacity, torch.cuda.mem_get_info(device)[0],
                               _WORKSPACE.get().margin, charged)


def decline_batch_acceleration():
    state = _WORKSPACE.get()
    if state is not None:
        state.failed = True
        if state.session is not None:
            state.session.batch_acceleration_failed = True


def optional_failed(feature):
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    session = current_prefetch_session()
    return session is not None and feature in session.failed_optional_features


def try_readonly_optional(run, *, feature=None, cleanup=None):
    """Decline a read-only fast path on allocation OOM, outside CUDA capture."""
    import torch
    if feature is not None and optional_failed(feature):
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return run()
    try:
        return run()
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import memory_error_kind
        if memory_error_kind(error) not in ("cuda", "unknown", "accelerator"):
            raise
        # Drop the failed frame before the caller retries the ordinary path.
    if feature is not None:
        from backend.memory.transfer.prefetch_runtime import current_prefetch_session
        session = current_prefetch_session()
        if session is not None:
            session.failed_optional_features.add(feature)
    if cleanup is not None:
        cleanup()
    return None


def try_batch_optional(run, *, feature=None, cleanup=None):
    """Retry only a read-only optional operation, never an in-place model block."""
    if not batch_guard_active():
        return try_readonly_optional(run, feature=feature, cleanup=cleanup)
    if not batch_workspace_ready():
        return None
    import torch
    try:
        return run()
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, _WORKSPACE.get().device):
            raise
        # The failed frame is unwound; do not swallow unrelated CUDA errors.
    decline_batch_acceleration()
    if cleanup is not None:
        cleanup()
    return None
