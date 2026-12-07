import pytest
import torch
import torch.nn.functional as F

from backend.packed_linear_kernels import gguf_block_bytes, packed_geometry
from backend.text_processing.prefix_reuse import common_prefix_pairs, offset_causal_mask, run_shared_prefix


@pytest.mark.parametrize("qtype,baked,size", [
    ("Q2_K", False, 84), ("Q3_K", True, 110), ("Q4_K", False, 144),
    ("Q4_K", True, 160), ("Q5_K", False, 176), ("Q6_K", True, 210),
])
def test_packed_geometry(qtype, baked, size):
    assert gguf_block_bytes(qtype, baked) == size
    assert packed_geometry(qtype, baked, 64, 512, 128 * size)
    assert not packed_geometry(qtype, baked, 64, 512, 128 * size - 1)
    assert not packed_geometry(qtype, baked, 63, 512, 126 * size)
    assert not packed_geometry(qtype, baked, 64, 511, 128 * size)


def test_prefix_pairing_excludes_complete_and_forbidden_sequences():
    rows = {"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 6],
            "c": [8, 9, 1], "d": [8, 9, 2, 3],
            "complete": [1, 2, 3, 4], "pad": [1, 2, 3, 4, 99],
            "none": None}
    assert list(common_prefix_pairs(rows, forbidden=(99,), minimum=2)) == [
        ("a", "b", 4), ("c", "d", 2)]


def test_offset_mask_matches_full_causal_slice():
    full = offset_causal_mask(7, 0, dtype=torch.float32, device="cpu")
    torch.testing.assert_close(offset_causal_mask(3, 4, dtype=torch.float32, device="cpu"),
                               full[4:], rtol=0, atol=0)


class ToyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(8, 24, bias=False)
        self.out = torch.nn.Linear(8, 8, bias=False)
        self.ff = torch.nn.Linear(8, 8, bias=False)
        self.calls = []

    def forward(self, x, attention_mask, freqs_cis, optimized_attention, past_key_value):
        self.calls.append(x.shape[1])
        q, k, v = self.qkv(x + freqs_cis).chunk(3, dim=-1)
        q, k, v = (t.unsqueeze(1) for t in (q, k, v))
        if past_key_value:
            old_k, old_v, index = past_key_value
            end = index + k.shape[2]
            if old_k.shape[2] >= end:
                old_k[:, :, index:end].copy_(k)
                old_v[:, :, index:end].copy_(v)
                k, v = old_k[:, :, :end], old_v[:, :, :end]
            else:
                assert old_k.shape[2] == index
                k = torch.cat((old_k, k), dim=2)
                v = torch.cat((old_v, v), dim=2)
        y = x + self.out(optimized_attention(q, k, v, attn_mask=attention_mask).squeeze(1))
        return y + self.ff(y).tanh(), (k, v, k.shape[2])


@pytest.mark.parametrize("requested", [None, 1, (0, 2)])
@pytest.mark.parametrize("reuse_workspace", [False, True])
@pytest.mark.parametrize("direct_snapshots", [False, True])
@torch.no_grad()
def test_divergent_prefix_layer_outputs(requested, reuse_workspace, direct_snapshots):
    torch.manual_seed(13)
    layers = torch.nn.ModuleList([ToyBlock() for _ in range(3)])
    norm = torch.nn.LayerNorm(8)
    prefix = torch.randn(1, 5, 8)
    suffixes = [torch.randn(1, 3, 8), torch.randn(1, 2, 8)]
    position = torch.randn(1, 8, 8)
    expected = []
    for suffix in suffixes:
        x = torch.cat((prefix, suffix), dim=1)
        pos = position[:, :x.shape[1]]
        mask = offset_causal_mask(x.shape[1], 0, dtype=x.dtype, device=x.device)
        captures = []
        for i, layer in enumerate(layers):
            if isinstance(requested, tuple) and i in requested:
                captures.append(x.clone())
            x, _ = layer(x, mask, pos, F.scaled_dot_product_attention, None)
            if type(requested) is int and i == requested:
                break
        expected.append(norm(x) if requested is None else
                        torch.stack(captures, dim=1) if isinstance(requested, tuple) else x)
    for layer in layers:
        layer.calls.clear()
    actual = run_shared_prefix(layers, prefix, suffixes, position[:, :5],
                               [position[:, 5:5 + s.shape[1]] for s in suffixes],
                               F.scaled_dot_product_attention, requested, norm, reuse_workspace=reuse_workspace, direct_snapshots=direct_snapshots)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-6)
    assert layers[0].calls == [5, 3, 2]


@pytest.mark.parametrize("qtype,size", [("Q4_0", 18), ("Q8_0", 34)])
def test_small_gguf_block_geometry(qtype, size):
    assert gguf_block_bytes(qtype, False) == gguf_block_bytes(qtype, True) == size
    assert packed_geometry(qtype, False, 64, 128, 64 * 4 * size)
    assert not packed_geometry(qtype, False, 64, 96, 64 * 3 * size)
    assert not packed_geometry(qtype, False, 64, 128, 64 * 4 * size - 1)


@torch.no_grad()
def test_direct_prefix_snapshots_and_dtype_fallback():
    from backend.text_processing.prefix_reuse import PrefixStateAssembly
    prefix = torch.randn(1, 5, 8)
    suffix = torch.randn(1, 3, 8)
    collector = PrefixStateAssembly(3)
    expected = []
    for i in range(3):
        p, s = prefix + i, suffix - i
        if i == 2:
            p = p.double()
        expected.append(torch.cat((p, s), dim=1))
        collector.append(p, s)
    torch.testing.assert_close(collector.finish(), torch.stack(expected, dim=1), rtol=0, atol=0)
