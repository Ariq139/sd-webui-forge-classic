"""Integer-only admission for optional packed dense row projections."""

MIB = 1024**2


def packed_row_plan(n, per_row, available, dense_bytes, *, alignment=1, max_tiles=None):
    if min(n, per_row, available, dense_bytes, alignment) <= 0:
        return None
    if n % alignment or max_tiles is not None and max_tiles <= 0:
        return None
    # Real workspace and savings bounds replace a fixed 128 MiB tile
    # and a sixteen-GEMM ceiling. Keep exact packed block alignment.
    rows = min(n - 1, available // per_row, (dense_bytes - 16 * MIB) // per_row)
    if rows < alignment:
        return None
    minimum = alignment if max_tiles is None else (n + max_tiles - 1) // max_tiles
    if alignment > 1:
        # Power-of-two block count keeps every halving retry aligned.
        rows = alignment * (1 << ((rows // alignment).bit_length() - 1))
        blocks = (minimum + alignment - 1) // alignment
        minimum = alignment * (1 << ((blocks - 1).bit_length()))
    elif rows >= 128:
        rows -= rows % 128
    if rows < minimum or rows >= n:
        return None
    return rows, minimum
