"""Retry failed native VAE batches without replaying committed CPU rows."""
import torch


def retry_native_batches(output, completed, source, failed_batch, run, cleanup):
    total = source.shape[0]
    if not 0 <= completed < total:
        raise ValueError("Invalid native VAE retry boundary")
    if completed and (type(output) is not torch.Tensor or output.device.type != "cpu"
                      or output.ndim == 0 or output.shape[0] != total):
        raise ValueError("Invalid committed VAE output")
    failed_batch = min(failed_batch, total - completed)
    if failed_batch < 2:
        return output, completed, max(1, failed_batch)
    if completed == 0:
        output = None
    batch = max(1, failed_batch // 2)
    reductions = 1
    while completed < total:
        stop = min(completed + batch, total)
        failed = False
        try:
            part = run(source[completed:stop])
        except torch.cuda.OutOfMemoryError as error:
            from backend.memory.recovery.memory_errors import is_device_allocation_oom
            if not is_device_allocation_oom(error, torch.device("cuda")):
                raise
            failed = True
        if failed:
            # Leave the failed frame before retiring optional GPU owners.
            cleanup()
            if reductions >= 2 or batch == 1:
                break
            batch = max(1, batch // 2)
            reductions += 1
            continue
        if (type(part) is not torch.Tensor or part.device.type != "cpu"
                or part.ndim == 0 or part.shape[0] != stop - completed):
            return None, 0, batch
        if output is None:
            output = torch.empty((total, *part.shape[1:]), dtype=part.dtype, device="cpu")
        if part.shape != output[completed:stop].shape or part.dtype != output.dtype:
            return None, 0, batch
        output[completed:stop].copy_(part)
        completed = stop
        del part
    return output, completed, batch
