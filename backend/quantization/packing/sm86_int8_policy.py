"""Conservative SM86-only tile choice for the opt-in FP32/INT8 Krea kernel.

The old 16x64x32 tile remains authoritative everywhere else; no quantization
parameters or mathematical operation is changed by this policy.
"""


def weight_only_tile(m, n, k, capability):
    if capability == (8, 6) and 64 <= m <= 2048 and n >= 128 and 32 <= k <= 2048:
        return (32, 64, 32)
    return (16, 64, 32)
