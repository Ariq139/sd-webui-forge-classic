"""Integer-only policy for bounded transformer projection workspace."""

MIB = 1024**2


def projection_tile_rows(batch, tokens, output_width, temporary_width, element, free, margin):
    if min(batch, tokens, output_width, temporary_width, element) <= 0:
        return 0
    result = batch * tokens * output_width * element
    native = result + batch * tokens * temporary_width * element
    if free >= native + margin:
        return 0
    tile_limit = min(64 * MIB, free - margin - result)
    per_row = batch * (temporary_width + output_width) * element
    rows = min(tokens - 1, tile_limit // per_row)
    rows = rows // 128 * 128
    if rows < 128 or (tokens + rows - 1) // rows > 16:
        return 0
    bounded = result + rows * per_row
    if bounded + margin > free or native - bounded < 16 * MIB:
        return 0
    return rows
