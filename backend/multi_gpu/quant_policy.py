"""Per-device admission for existing block-scaled and tensorwise FP kernels."""

_MIN_CAPABILITY = {
    "float8_e4m3fn": (8, 9),
    "float8_e5m2": (8, 9),
    "nvfp4": (10, 0),
    "mxfp8": (10, 0),
}


def eligible_formats(capability, disabled, *, cuda_available):
    if not cuda_available or capability is None:
        return frozenset()
    return frozenset(name for name, minimum in _MIN_CAPABILITY.items()
                     if capability >= minimum and name not in disabled)


def effective_full_precision(baseline, explicitly_forced, quant_format, device, policy, *, enabled):
    """Relax only the union-of-device-capabilities fallback, never a user override."""
    if not baseline or explicitly_forced or not enabled:
        return baseline
    return quant_format not in policy.get(str(device), ())
