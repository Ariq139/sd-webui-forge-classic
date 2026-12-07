from backend.multi_gpu.quant_policy import eligible_formats, effective_full_precision


def test_device_capabilities_and_existing_disable_policy():
    assert not eligible_formats((8, 6), set(), cuda_available=True)
    assert eligible_formats((8, 9), {"float8_e5m2"}, cuda_available=True) == {"float8_e4m3fn"}
    assert eligible_formats((10, 0), {"mxfp8"}, cuda_available=True) == {"float8_e4m3fn", "float8_e5m2", "nvfp4"}
    assert not eligible_formats((12, 0), set(), cuda_available=False)
    assert not eligible_formats(None, set(), cuda_available=True)


def test_full_precision_override_stays_conservative():
    policy = {"cuda:0": frozenset(), "cuda:1": frozenset({"float8_e4m3fn"})}
    def decision(device, *, baseline=True, forced=False, enabled=True, fmt="float8_e4m3fn"):
        return effective_full_precision(baseline, forced, fmt, device, policy, enabled=enabled)
    assert decision("cuda:0")
    assert not decision("cuda:1")
    assert decision("cuda:1", forced=True)
    assert decision("cuda:1", enabled=False)
    assert decision("cuda:1", fmt="int8_tensorwise")
    assert decision("cuda:2")
    assert decision("cpu")
    assert not decision("cuda:0", baseline=False)
