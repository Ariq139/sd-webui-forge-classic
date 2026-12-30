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
