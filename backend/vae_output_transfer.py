"""Bounded, request-local asynchronous half-width VAE output copies.

CPU postprocessing still sees FP32 pixels. A single reusable pinned
destination overlaps its D2H copy with the next GPU decode. The producer
and copy events protect both owners, including interrupted/failed decodes.
"""
import torch


class OutputTransfer:
    MAX_BYTES = 16 * 1024**2

    def __init__(self, device, enabled, workspace):
        self.device = torch.device(device)
        self.enabled = enabled
        self.workspace = workspace
        self.buffer = self.stream = self.pending = None
        self.bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if self.stream is not None:
                self.stream.synchronize()
        finally:
            self.pending = self.buffer = self.stream = None
            self.bytes = 0

    def take(self):
        if self.pending is None:
            return None
        index, owner, event = self.pending
        event.synchronize()
        self.pending = None
        # Conversion makes the returned tensor independent of the pin.
        return index, self.buffer.to(dtype=torch.float32)

    def submit(self, index, value):
        if not self.enabled or self.pending is not None:
            return False
        from backend import memory_management as mm
        from backend.host_tile_ring import ring_admitted, retained_host_ring_bytes, track_host_ring
        from backend.memory_pressure import windows_commit_headroom
        import psutil

        size = value.numel() * value.element_size()
        if (type(value) is not torch.Tensor or value.device != self.device
                or value.dtype not in (torch.float16, torch.bfloat16)
                or not (value.is_contiguous() or value.ndim == 4 and value.is_contiguous(memory_format=torch.channels_last))
                or not 0 < size <= self.MAX_BYTES
                or torch.cuda.is_current_stream_capturing()
                or not mm.PINNING_ENABLED or mm.PINNING_SUSPENDED
                or mm.host_pressure_level() != 0
                or mm.get_free_memory(self.device) < self.workspace + size + 256 * 1024**2):
            self.enabled = False
            return False
        if self.buffer is None or self.buffer.shape != value.shape or self.buffer.dtype != value.dtype:
            self.buffer = None
            self.bytes = 0
            with mm._PIN_LOCK:
                memory = psutil.virtual_memory()
                commit = windows_commit_headroom()
                available = min(memory.available, commit) if commit is not None else memory.available
                if not ring_admitted(size, mm.TOTAL_PINNED_MEMORY, retained_host_ring_bytes(),
                                     mm.MAX_PINNED_MEMORY, available, max(2 * 1024**3, memory.total // 20), 0):
                    self.enabled = False
                    return False
                try:
                    self.buffer = torch.empty_like(value, device="cpu", pin_memory=True)
                except (MemoryError, torch.OutOfMemoryError):
                    self.enabled = False
                    return False
                except RuntimeError as error:
                    if not mm.is_oom(error):
                        raise
                    self.enabled = False
                    return False
                self.bytes = self.buffer.untyped_storage().nbytes()
                track_host_ring(self)
        try:
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=self.device)
            event = torch.cuda.Event()
        except torch.OutOfMemoryError:
            self.enabled = False
            return False
        producer = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(producer)
        # Keep the actual source alive until the copy completes, even if
        # recording the event or submitting the copy fails.
        with torch.cuda.stream(self.stream):
            try:
                value.record_stream(self.stream)
                self.buffer.copy_(value, non_blocking=True)
                event.record(self.stream)
            except BaseException:
                self.stream.synchronize()
                raise
        self.pending = (index, value, event)
        return True
