"""Pure workspace sizing for optional compute paths; no device allocations."""
from math import isfinite

MIB = 1024**2
GIB = 1024**3


def scaled_compute_capacity(total, baseline):
    """Preserve the small-device ceiling; grow with physical VRAM above 16 GiB."""
    if not isfinite(total) or total <= 0 or baseline <= 0:
        return 0
    return max(baseline, int(total * baseline // (16 * GIB)))


def device_compute_capacity(device, baseline):
    from backend import memory_management as mm
    return scaled_compute_capacity(mm.get_total_memory(device), baseline)


def affordable_rows(total, row_bytes, available, *, alignment=1, minimum=1,
                    max_rows=None, minimum_tail=0):
    """Largest affordable partial tile with explicit kernel alignment/tail rules.

    A zero result means decline rather than enter a non-progressing loop.
    """
    if (min(total, row_bytes, available, alignment, minimum) <= 0
            or not all(isfinite(v) for v in (total, row_bytes, available))
            or minimum_tail < 0):
        return 0
    rows = min(int(total) - 1, int(available // row_bytes))
    if max_rows is not None:
        rows = min(rows, int(max_rows))
    rows -= rows % alignment
    while rows >= minimum:
        tail = total % rows
        if not tail or tail >= minimum_tail:
            return rows
        rows -= alignment
    return 0


def pressure_rows(total, native, fixed, per_row, free, margin, *, alignment=1,
                  minimum=1, minimum_tail=0, min_savings=16*MIB):
    """A full native GEMM wins when it fits; otherwise bound peak workspace."""
    if (min(total, native, per_row) <= 0 or min(fixed, margin, min_savings) < 0
            or not all(isfinite(v) for v in (native, fixed, per_row, free, margin))
            or free >= native + margin):
        return 0
    available = min(free - margin - fixed, native - fixed - min_savings)
    return affordable_rows(total, per_row, available, alignment=alignment,
                           minimum=minimum, minimum_tail=minimum_tail)


def host_compute_capacity(baseline):
    """Retain an OS-visible host reserve when preparing optional CPU weights."""
    try:
        import psutil
        from backend.memory.pressure.memory_pressure import windows_commit_headroom
        memory = psutil.virtual_memory()
        commit = windows_commit_headroom()
        headroom = min(memory.available, commit) if commit is not None else memory.available
        return min(scaled_compute_capacity(memory.total, baseline),
                   max(0, int(headroom) - GIB))
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
        return 0


def projection_tile_rows(batch, tokens, output_width, temporary_width, element, free, margin, *, minimum_tail=0):
    if min(batch, tokens, output_width, temporary_width, element) <= 0:
        return 0
    result = batch * tokens * output_width * element
    native = result + batch * tokens * temporary_width * element
    per_row = batch * (temporary_width + output_width) * element
    return pressure_rows(tokens, native, result, per_row, free, margin,
                         alignment=128, minimum=128, minimum_tail=minimum_tail)
