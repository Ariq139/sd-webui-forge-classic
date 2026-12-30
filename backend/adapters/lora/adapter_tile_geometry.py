"""Pure integer row partitioning for bounded adapter reconstruction."""


def kron_row_tiles(outer_rows, inner_rows, maximum_rows):
    if min(outer_rows, inner_rows, maximum_rows) <= 0:
        raise ValueError("positive row geometry required")
    if inner_rows <= maximum_rows:
        step = max(1, maximum_rows // inner_rows)
        for a in range(0, outer_rows, step):
            b = min(outer_rows, a + step)
            yield a, b, 0, inner_rows, a * inner_rows, b * inner_rows
    else:
        for a in range(outer_rows):
            for j in range(0, inner_rows, maximum_rows):
                end = min(inner_rows, j + maximum_rows)
                yield a, a + 1, j, end, a * inner_rows + j, a * inner_rows + end
