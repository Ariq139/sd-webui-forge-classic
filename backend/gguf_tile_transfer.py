"""Bounded two-slot packed-row transfer; blocking path is always available."""
from contextlib import contextmanager

import torch


def tile_ranges(total, tile_rows):
    for start in range(0, total, tile_rows):
        yield start, min(total, start + tile_rows)


@contextmanager
def packed_tiles(rows, device, tile_rows, *, overlap=False):
    count = (rows.shape[0] + tile_rows - 1) // tile_rows
    stream = None
    if overlap and device.type == "cuda" and rows.device.type == "cpu" and rows.is_pinned() and count > 1:
        from backend import memory_management
        # This stream is already bounded by the automatic host policy.
        stream = memory_management.get_offload_stream(device)
    if stream is None:
        yield ((start, end, rows[start:end].to(device=device, copy=True, non_blocking=False))
               for start, end in tile_ranges(rows.shape[0], tile_rows))
        return

    current = torch.cuda.current_stream(device)
    buffers = [torch.empty((tile_rows, rows.shape[1]), device=device, dtype=rows.dtype) for _ in range(2)]
    # The allocator may reuse storage previously used on the compute stream.
    stream.wait_stream(current)
    for buffer in buffers:
        buffer.record_stream(stream)
    ready = [None, None]
    consumed = [None, None]

    def stage(index):
        start = index * tile_rows
        end = min(rows.shape[0], start + tile_rows)
        slot = index % 2
        with torch.cuda.stream(stream):
            if consumed[slot] is not None:
                stream.wait_event(consumed[slot])
            buffers[slot][:end-start].copy_(rows[start:end], non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
            ready[slot] = event

    def iterate():
        stage(0)
        for index, (start, end) in enumerate(tile_ranges(rows.shape[0], tile_rows)):
            slot = index % 2
            current.wait_event(ready[slot])
            if index + 1 < count:
                stage(index + 1)
            # The caller consumes this buffer on the original compute stream.
            yield start, end, buffers[slot][:end-start]
            event = torch.cuda.Event()
            event.record(current)
            consumed[slot] = event

    iterator = iterate()
    try:
        yield iterator
    finally:
        # Copy owners must remain valid even on an interrupted/failed tile.
        # GPU buffers are allocated on the original consumer stream.
        iterator.close()
        stream.synchronize()
