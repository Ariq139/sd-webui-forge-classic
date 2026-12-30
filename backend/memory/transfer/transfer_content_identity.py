"""Reuse only completed, unchanged transfer contents across audited consumers."""


class TransferContent:
    def __init__(self, source, version, packed, metadata=()):
        self.source, self.version = source, version
        self.packed, self.metadata = packed, metadata

    def matches(self, source):
        if source is not self.source:
            return False
        try:
            if self.packed == "quantized":
                return self.version.matches(source)
            if self.packed:
                if (source.tensor_type, source.gguf_cls, tuple(source.real_shape),
                        source.baked, source.computation_dtype) != self.metadata:
                    return False
                return self.version.matches(source, source.data, self.metadata)
            return self.version.matches(source, source)
        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
            return False
