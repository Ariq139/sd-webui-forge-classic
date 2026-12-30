"""One optional, versioned resident output-row tile of a streamed INT8 weight."""
MIB = 1024**2


def source_stamp(q, scale, device, stream, width):
    try:
        return (id(q), q.data_ptr(), q._version, tuple(q.shape), tuple(q.stride()), q.dtype,
                id(scale), scale.data_ptr(), scale._version, tuple(scale.shape), tuple(scale.stride()), scale.dtype,
                device, stream, width)
    except RuntimeError:
        return None


def prefix_bytes(width, k, scale_count):
    return width * k + 4 * scale_count


def can_keep_prefix(size, budget, retained, working, free, required, *, limit=16 * MIB):
    return (0 < size <= limit and retained + working + size <= budget
            and free >= required + size + 512 * MIB)


class StreamedPrefix:
    def __init__(self, q, scale, stamp, raw, scales):
        self.source, self.scale_source, self.stamp = q, scale, stamp
        self.raw, self.scales = raw, scales
        self.bytes = raw.untyped_storage().nbytes() + scales.untyped_storage().nbytes()

    def matches(self, q, scale, stamp):
        return (stamp is not None and self.source is q and self.scale_source is scale
                and self.stamp == stamp)
