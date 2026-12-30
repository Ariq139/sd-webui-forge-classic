"""Placement failure and strict-reserve helpers, independent of CUDA initialization."""


def strict_resident_delta(free_bytes, resident_bytes, reserve_bytes):
    """Return extra resident allowance; negative values request eviction.

    Zero is a full-load sentinel in the existing patcher API, so represent
    zero additional allowance by its established fractional-byte sentinel.
    """
    return (max(0, free_bytes + resident_bytes - reserve_bytes) - resident_bytes) or 0.1


def remove_record(records, record):
    """Remove a specific owner, not an equal weak-reference wrapper."""
    for i, value in enumerate(records):
        if value is record:
            records.pop(i)
            return True
    return False


def rollback_placement(record, records, track, flush):
    """Retain a failed owner until detach succeeds, including fresh loads.

    The caller has already invalidated its resident stamp and unwound the
    failed allocation. Never retry an optional allocation over a failed drain
    or detach. A tracked record may be reclaimed by a later explicit unload.
    """
    track()
    if not record.model_unload():
        raise RuntimeError("Full placement rollback did not complete")
    remove_record(records, record)
    flush()
