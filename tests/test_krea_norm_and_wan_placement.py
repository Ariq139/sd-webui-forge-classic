import pytest
import torch

from backend.krea_norm_cache import norm_source_stamp, reuse_norm_weight
from backend.placement_scope import move_active_subtrees
from backend.wan_decoder_placement import (decoder_scope, scope_sources_on_cpu,
                                           single_frame_temporal_prefixes)


class Cache:
    def __init__(self, budget=128):
        self.entries, self.sources = {}, {}
        self.budget, self.used = budget, 0

    def put(self, key, value):
        size = value.untyped_storage().nbytes()
        if size + self.used > self.budget:
            return False
        self.entries[key] = value
        self.used += size
        return True


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_norm_reuse_exact_version_and_stream(dtype):
    source = torch.nn.Parameter(torch.arange(4, dtype=dtype))
    cache = Cache()
    calls, hits = [], []
    device = torch.device("cpu")

    def compute():
        calls.append(1)
        return source.float() + 1

    with torch.no_grad():
        a = reuse_norm_weight(cache, source, device, 1, compute)
        b = reuse_norm_weight(cache, source, device, 1, compute, on_hit=lambda: hits.append(1))
        assert a is b and len(calls) == len(hits) == 1
        c = reuse_norm_weight(cache, source, device, 2, compute)
        assert c is not a and len(calls) == 2
        source.add_(1)
        d = reuse_norm_weight(cache, source, device, 1, compute)
        assert d is not a and len(calls) == 3
        torch.testing.assert_close(d, source.float() + 1, rtol=0, atol=0)


def test_norm_declines_unversioned_and_oversize_and_budget():
    with torch.inference_mode():
        source = torch.nn.Parameter(torch.ones(4))
        assert norm_source_stamp(source) is None
    assert norm_source_stamp(torch.nn.Parameter(torch.ones(20000))) is None
    source = torch.nn.Parameter(torch.ones(4))
    cache = Cache(0)
    calls = []

    def compute():
        calls.append(1)
        return source.float() + 1

    with torch.no_grad():
        for _ in range(2):
            reuse_norm_weight(cache, source, torch.device("cpu"), 0, compute)
    assert len(calls) == 2 and not cache.entries and not cache.sources


class Resample(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.spatial = torch.nn.Conv2d(2, 2, 1)
        if mode == "upsample3d":
            self.time_conv = torch.nn.Conv3d(2, 2, (3, 1, 1))

    def forward(self, x, feat_cache=None):
        return self.spatial(x)


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.upsamples = torch.nn.Sequential(Resample("upsample3d"), Resample("upsample2d"), Resample("upsample3d"))

    def run_up(self, x):
        return self.upsamples(x)

    def forward(self, x):
        return self.run_up(x)


def temporal(decoder):
    return single_frame_temporal_prefixes(decoder, decoder_type=Decoder, resample_type=Resample,
                                          decoder_forward=Decoder.forward, run_up=Decoder.run_up,
                                          resample_forward=Resample.forward)


def model():
    root = torch.nn.Module()
    root.encoder = torch.nn.Linear(2, 2)
    root.conv1 = torch.nn.Linear(2, 2)
    root.conv2 = torch.nn.Linear(2, 2)
    root.decoder = Decoder()
    return root


def size_of(module):
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


def test_temporal_scope_leaves_only_unused_weights_on_cpu():
    root = model()
    prefixes = temporal(root.decoder)
    assert prefixes == ("decoder.upsamples.0.time_conv", "decoder.upsamples.2.time_conv")
    scope = decoder_scope(root, size_of, prefixes)
    assert tuple(name for name, _ in scope) == ("encoder", "conv1", *prefixes)
    assert scope_sources_on_cpu(root, scope)
    assert sum(size for _, size in scope) == sum(size_of(root.get_submodule(name)) for name, _ in scope)
    move_active_subtrees(root, "meta", scope)
    assert scope_sources_on_cpu(root, scope)
    assert root.conv2.weight.device.type == "meta"
    for layer in root.decoder.upsamples:
        assert layer.spatial.weight.device.type == "meta"
        if layer.mode == "upsample3d":
            assert layer.time_conv.weight.device.type == "cpu"


def test_temporal_scope_declines_overrides_and_falls_back_on_alias():
    root = model()
    prefixes = temporal(root.decoder)
    root.decoder.upsamples[0].forward = lambda x: x
    assert temporal(root.decoder) == ()
    root = model()
    root.decoder.upsamples[0].time_conv.weight = torch.nn.Parameter(torch.ones(2, 2, 3, 1, 1))
    root.decoder.upsamples[2].time_conv.weight = root.decoder.upsamples[0].time_conv.weight
    # Sharing entirely within excluded subtrees is harmless, but a share
    # with an active module must reject the expanded scope.
    root.decoder.register_parameter("active_alias", root.decoder.upsamples[0].time_conv.weight)
    scope = decoder_scope(root, size_of, prefixes)
    assert tuple(name for name, _ in scope) == ("encoder", "conv1")
    root.encoder.to("meta")
    assert not scope_sources_on_cpu(root, scope)
