"""Integer-only policy for bounded transformer projection workspace."""

MIB = 1024**2


def projection_tile_rows(batch, tokens, output_width, temporary_width, element, free, margin, *, minimum_tail=0):
    if min(batch, tokens, output_width, temporary_width, element) <= 0:
        return 0
    from backend.execution.workspace.compute_capacity import pressure_rows
    result = batch * tokens * output_width * element
    native = result + batch * tokens * temporary_width * element
    per_row = batch * (temporary_width + output_width) * element
    return pressure_rows(tokens, native, result, per_row, free, margin,
                         alignment=128, minimum=128, minimum_tail=minimum_tail)
