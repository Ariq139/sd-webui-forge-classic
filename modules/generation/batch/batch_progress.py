"""Progress estimates based on processing batches rather than sampler passes."""


def batch_progress(batch, job_no, sampling_steps, preview_step):
    if batch is None:
        return None, None, None, None
    number, count, start_job, passes = batch
    if job_no < start_job:
        fraction = 0.0
    else:
        step = max(0, min(sampling_steps, preview_step)) / sampling_steps if sampling_steps > 0 else 0.0
        fraction = max(0.0, min(1.0, (job_no - start_job + step) / max(1, passes)))
    overall = max(0.0, min(1.0, (number - 1 + fraction) / count)) if count else None
    return number, count, fraction, overall
