import pytest
import torch

from backend.activation_workspace import ActivationScratch
from backend.vae_phase_policy import phase_eviction_rank, phase_kind, phase_prefixes


def test_workspace_reuse_and_pressure_trim():
    x = torch.empty(1)
    scratch = ActivationScratch(128)
    with scratch.borrow(x, (4, 4)) as a:
        a.fill_(7)
        address = a.data_ptr()
        with scratch.borrow(x, (4, 4)) as b:
            assert b.data_ptr() != address
        scratch.trim(0)
        assert torch.all(a == 7)
    scratch.trim(0)
    assert scratch.bytes == 0 and scratch.buffer is None
    with scratch.borrow(x, (4, 4)) as b:
        assert scratch.bytes == 0
    scratch.trim(128)
    with scratch.borrow(x, (4, 4)) as c:
        address = c.data_ptr()
    with scratch.borrow(x, (2, 4)) as d:
        assert d.data_ptr() == address
    assert scratch.bytes == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_workspace_never_reuses_another_stream_owner():
    x = torch.empty(1, device="cuda")
    scratch = ActivationScratch()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(first), scratch.borrow(x, (64, 64)) as a:
        a.fill_(1)
        address = a.data_ptr()
    with torch.cuda.stream(second), scratch.borrow(x, (64, 64)) as b:
        assert b.data_ptr() != address
        b.fill_(2)
    first.synchronize()
    second.synchronize()
    assert torch.all(a == 1) and torch.all(b == 2)


def test_phase_keeps_shared_postprocessing_and_optional_none():
    root = torch.nn.Module()
    root.encoder = torch.nn.Linear(2, 2)
    root.decoder = torch.nn.Linear(2, 2)
    root.quant_conv = None
    root.post_quant_conv = torch.nn.Linear(2, 2)
    root.bn = torch.nn.BatchNorm1d(2)
    assert phase_prefixes(root, encode=False) == ("encoder",)
    assert phase_prefixes(root, encode=True) == ("decoder", "post_quant_conv")
    root.quant_conv = 1
    assert phase_prefixes(root, encode=False) == ()


def test_auxiliary_priority_does_not_change_unrecognized_or_disabled_order():
    aux = type("Qwen2DVAE", (), {"__module__": "backend.nn.wan_vae_2d"})()
    denoiser = type("KModel", (), {"__module__": "backend.modules.k_model"})()
    assert phase_kind(aux) == "auxiliary" and phase_kind(denoiser) == "denoiser"
    assert phase_eviction_rank(aux, True) < phase_eviction_rank(denoiser, True)
    assert phase_eviction_rank(aux, False) == phase_eviction_rank(denoiser, False)
    assert phase_kind(object()) is None
