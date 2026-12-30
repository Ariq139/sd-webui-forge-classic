"""Integer-only admission for optional packed dense row projections."""

MIB = 1024**2


def packed_row_plan(n, per_row, available, dense_bytes, *, alignment=1, max_tiles=16):
    if min(n, per_row, available, dense_bytes, alignment, max_tiles) <= 0:
        return None
    if n % alignment:
        return None
    # Make each optional tile worthwhile. Do not trade a small memory
    # saving for dozens of GEMMs or repeated transfers.
    rows = min(n - 1, min(128 * MIB, available) // per_row)
    minimum = (n + max_tiles - 1) // max_tiles
    if alignment > 1:
        if rows < alignment:
            return None
        rows = alignment * (1 << ((rows // alignment).bit_length() - 1))
        blocks = (minimum + alignment - 1) // alignment
        minimum = alignment * (1 << ((blocks - 1).bit_length()))
    elif rows >= 128:
        rows -= rows % 128
    if rows < minimum or rows >= n or dense_bytes - rows * per_row < 16 * MIB:
        return None
    return rows, minimum
