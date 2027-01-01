"""Fail-closed ownership for asynchronous native transfers.

Completion failure is not an allocation failure. Hold the actual owners for
the lifetime of the process and prevent subsequent placement/unpinning.
"""
from contextlib import contextmanager
from functools import wraps
from threading import RLock


class TransferOwnershipError(RuntimeError):
    """A submitted transfer's completion cannot be established."""


_LOCK = RLock()
_QUARANTINE = []
_FAILURE = None
_ACTIVE_SCOPES = 0
_PLACEMENT_SCOPES = 0
_DEFERRED = {}
_DRAIN_LOCK = RLock()


def ensure_transfer_healthy(owner=None):
    if _FAILURE is not None:
        if owner is not None:
            with _LOCK:
                _QUARANTINE.append(owner)
        raise TransferOwnershipError("Native transfer ownership requires a process restart: " + _FAILURE)


def poison_transfer(owner, error, description):
    global _FAILURE
    with _LOCK:
        _QUARANTINE.append(owner)
        if _FAILURE is None:
            _FAILURE = description + ": " + str(error)
    return _FAILURE


def quarantine(owner, error, description):
    raise TransferOwnershipError(poison_transfer(owner, error, description)) from error


def synchronize_owned(completion, owner, description):
    ensure_transfer_healthy((owner, completion))
    try:
        completion.synchronize()
    except BaseException as error:
        quarantine((owner, completion), error, description)


def query_owned(completion, owner, description):
    ensure_transfer_healthy((owner, completion))
    try:
        return completion.query()
    except BaseException as error:
        quarantine((owner, completion), error, description)


def record_owned(stream, owner, description):
    """If an event cannot be recorded, drain before allowing owners to die."""
    import torch
    ensure_transfer_healthy((owner, stream))
    try:
        event = torch.cuda.Event()
        event.record(stream)
        return event
    except BaseException as error:
        from backend.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            quarantine((owner, stream), error, description)
        synchronize_owned(stream, owner, description)
        raise


def active_transfer_owners():
    """True across threads and suspended dispatchers, through final retirement."""
    with _LOCK:
        return _ACTIVE_SCOPES != 0


@contextmanager
def transfer_scope(owner, cleanup):
    """Keep speculative owners live until their completion is established."""
    global _ACTIVE_SCOPES
    from backend.memory_errors import fatal_cuda_error
    with _LOCK:
        ensure_transfer_healthy(owner)
        admitted = not _PLACEMENT_SCOPES
        if admitted:
            _ACTIVE_SCOPES += 1
    if not admitted:
        yield False
        return
    try:
        try:
            yield True
        except BaseException as error:
            if not fatal_cuda_error(error):
                cleanup(False)
            raise
        else:
            cleanup(True)
    except BaseException as error:
        if fatal_cuda_error(error):
            poison_transfer(owner, error, "Active native transfer")
        raise
    finally:
        with _LOCK:
            _ACTIVE_SCOPES -= 1


def defer_transfer_owner(owner):
    """Retired ordinary copies may outlive the submitting Python scope."""
    with _LOCK:
        _DEFERRED[id(owner)] = owner


def forget_transfer_owner(owner):
    with _LOCK:
        _DEFERRED.pop(id(owner), None)


def _drain_deferred():
    # Serialize only retirement, not independent model placement work.
    with _DRAIN_LOCK:
        with _LOCK:
            owners = tuple(_DEFERRED.values())
        for owner in owners:
            owner.close()


def placement_boundary(*, on_active=None, drain=True):
    """Exclude new speculative transfers during destructive placement.

    Nested placement on the normal worker remains valid. An in-flight owner
    must finish before a load, eviction, unpin or optional cache retirement.
    """
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            global _PLACEMENT_SCOPES
            with _LOCK:
                ensure_transfer_healthy()
                blocked = bool(_ACTIVE_SCOPES)
                if not blocked:
                    _PLACEMENT_SCOPES += 1
            if blocked:
                if on_active is not None:
                    return on_active(*args, **kwargs)
                raise RuntimeError("Cannot change model placement during an active native transfer")
            try:
                if drain:
                    _drain_deferred()
                return function(*args, **kwargs)
            finally:
                with _LOCK:
                    _PLACEMENT_SCOPES -= 1
        return run
    return decorate
