"""Fail-closed ownership for asynchronous native transfers.

Completion failure is not an allocation failure. Hold the actual owners for
the lifetime of the process and prevent subsequent placement/unpinning.
"""
from threading import RLock


class TransferOwnershipError(RuntimeError):
    """A submitted transfer's completion cannot be established."""


_LOCK = RLock()
_QUARANTINE = []
_FAILURE = None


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
    except BaseException:
        synchronize_owned(stream, owner, description)
        raise
