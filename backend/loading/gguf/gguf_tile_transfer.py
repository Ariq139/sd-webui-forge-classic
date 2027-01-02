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

    from backend.transfer_ownership import transfer_scope, synchronize_owned, record_owned, quarantine
    current = torch.cuda.current_stream(device)
    buffers = []
    owner = (rows, buffers, stream, current)

    def cleanup(completed):
        # The host source and both destinations survive until all copy
        # submissions finish. The destinations were allocated on current.
        synchronize_owned(stream, owner, "GGUF packed-row copy retirement")

    with transfer_scope(owner, cleanup) as admitted:
        if not admitted:
            yield ((start, end, rows[start:end].to(device=device, copy=True, non_blocking=False))
                   for start, end in tile_ranges(rows.shape[0], tile_rows))
            return
        buffers.extend(torch.empty((tile_rows, rows.shape[1]), device=device, dtype=rows.dtype) for _ in range(2))
        stream.wait_stream(current)
        for buffer in buffers:
            buffer.record_stream(stream)
        ready = [None, None]
        consumed = [None, None]

        def stage(index):
            start = index * tile_rows
            end = min(rows.shape[0], start + tile_rows)
            slot = index % 2
            with torch.cuda.device(device), torch.cuda.stream(stream):
                if consumed[slot] is not None:
                    stream.wait_event(consumed[slot])
                buffers[slot][:end - start].copy_(rows[start:end], non_blocking=True)
                ready[slot] = record_owned(stream, owner, "GGUF packed-row ready event")

        def iterate():
            stage(0)
            for index, (start, end) in enumerate(tile_ranges(rows.shape[0], tile_rows)):
                slot = index % 2
                try:
                    current.wait_event(ready[slot])
                except BaseException as error:
                    quarantine(owner, error, "GGUF packed-row consumer handoff")
                if index + 1 < count:
                    stage(index + 1)
                yield start, end, buffers[slot][:end - start]
                consumed[slot] = record_owned(current, owner, "GGUF packed-row consumer event")

        iterator = iterate()
        try:
            yield iterator
        finally:
            iterator.close()


def bounded_tile_rows(total, per_row, output_bytes, free_bytes, budget, *, reserve=128 * 1024**2):
    """Use available capacity to admit smaller tiles instead of full decode."""
    if total <= 0 or per_row <= 0 or output_bytes < 0 or reserve < 0:
        raise ValueError("Invalid packed tile geometry")
    available = min(budget, free_bytes - output_bytes - reserve)
    return min(total, int(available) // per_row) if available >= per_row else 0


def retry_packed_tiles(run, rows, is_allocation_oom, cleanup, *, overlap=False):
    """Unwind each failed output and copy scope before the next attempt."""
    if rows < 1:
        raise ValueError("Invalid packed tile row count")
    while True:
        try:
            return run(rows, overlap=overlap)
        except RuntimeError as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error) or not is_allocation_oom(error) or rows == 1:
                raise
        cleanup()
        overlap = False
        rows = max(1, rows // 2)


def packed_row_view(data, nrows, width, block_size, block_bytes):
    if (data.dtype != torch.uint8 or not data.is_contiguous()
            or nrows <= 0 or width <= 0 or block_size <= 0 or width % block_size):
        return None
    row_bytes = width // block_size * block_bytes
    if data.numel() != nrows * row_bytes:
        return None
    return data.reshape(nrows, row_bytes)


def gather_packed_rows(rows, indices):
    if indices.dtype not in (torch.int32, torch.int64) or indices.numel() == 0:
        return None
    ids = indices.detach().to(device="cpu", dtype=torch.long).flatten()
    if ids.min().item() < 0 or ids.max().item() >= rows.shape[0]:
        return None
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    return rows.index_select(0, unique), inverse.reshape(indices.shape)
