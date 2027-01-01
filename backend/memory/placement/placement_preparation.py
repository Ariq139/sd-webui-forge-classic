"""Cold-placement admission for repeated native Krea offload work."""
MIB = 1024**2
_HOT = "diffusion_model.blocks."
_COLD = ("diffusion_model.txtfusion.", "diffusion_model.txtmlp.")


def phase_priority(name):
    if name.startswith(_HOT):
        return 0
    return 2 if name.startswith(_COLD) else 1


def pin_jobs(offloaded, selective=False):
    """Keep original order within each phase; avoid tiny cold registrations."""
    rows = sorted(offloaded, key=lambda r: phase_priority(r[1])) if selective else offloaded
    for _, name, _, params in rows:
        for param, value in params.items():
            if selective and phase_priority(name) == 2 and value.numel() * value.element_size() < 64 * 1024:
                continue
            yield name, param


def packed_payload_bytes(group):
    return sum(q.numel() * q.element_size() + s.numel() * s.element_size()
               + (0 if b is None else b.numel() * b.element_size()) for _, q, s, b in group)


def should_coalesce(group, budget):
    # Existing native Krea packed execution cannot admit a larger payload.
    # Already joined groups are handled by the caller, without a new copy.
    return packed_payload_bytes(group) <= max(0, budget)


def placement_parameters(module):
    """Return local parameters and whether the legacy scan sees descendants.

    A plain leaf cannot have a different recursive parameter set. Preserve
    the original iterator contract for custom implementations and parents.
    """
    import torch
    params = dict(module.named_parameters(recurse=False))
    cls, base, attrs = type(module), torch.nn.Module, vars(module)
    if (not module._modules and cls.named_parameters is base.named_parameters
            and cls._named_members is base._named_members and cls.named_modules is base.named_modules
            and "named_parameters" not in attrs and "_named_members" not in attrs
            and "named_modules" not in attrs):
        return params, False
    return params, any(name not in params for name, _ in module.named_parameters(recurse=True))


def candidate_parent_names(offloaded_names):
    """Only parents of offloaded projections can form an offloaded group."""
    return {name.rpartition(".")[0] for name in offloaded_names}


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
