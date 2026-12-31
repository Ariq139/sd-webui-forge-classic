"""Allocation-triggered fallback after the failing frame is unwound."""

def native_first(run, fallback, is_allocation_oom, cleanup):
    """Use a slow memory fallback only after a real allocation failure."""
    try:
        return run()
    except RuntimeError as error:
        if not is_allocation_oom(error):
            raise
    # The failed native allocation frame is now unwound.
    cleanup()
    return fallback()
