import pytest
import torch
import torch.nn.functional as F

from backend.bounded_execution import delta_triangular_inverse, bounded_delta_rule, resident_mlp, lora_residual_tiles
from backend.native_gqa import grouped_masked_attention


def test_triangular_solve_matches_original_row_recurrence():
    lower = torch.randn(2, 3, 8, 8).tril(-1) * 0.1
    reference = lower.clone()
    for i in range(1, 8):
        row = reference[..., i, :i].clone()
        sub = reference[..., :i, :i].clone()
        reference[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    reference += torch.eye(8)
    torch.testing.assert_close(delta_triangular_inverse(lower), reference, rtol=1e-5, atol=1e-6)


def test_bounded_delta_passes_state_and_preserves_final_partial_chunk():
    q = torch.ones(1, 19, 2, 3)
    v = torch.arange(19.).reshape(1, 19, 1, 1).expand(1, 19, 2, 4)
    g = torch.zeros(1, 19, 2)
    lengths = []
    def rule(q, k, v, g, beta, *, chunk_size, initial_state, output_final_state, triangular):
        lengths.append(q.shape[1])
        out = v.cumsum(1)
        if initial_state is not None:
            out = out + initial_state
        return out, out[:, -1:]
    out, state = bounded_delta_rule(rule, q, q, v, g, g, chunk_size=4, chunks_per_group=2, output_final_state=True)
    assert lengths == [8, 8, 3]
    torch.testing.assert_close(out, v.cumsum(1))
    torch.testing.assert_close(state, out[:, -1:])


@pytest.mark.parametrize("head_mask", [False, True])
@pytest.mark.parametrize("boolean", [False, True])
def test_masked_grouped_attention(head_mask, boolean):
    q = torch.randn(2, 4, 7, 8)
    k = torch.randn(2, 2, 11, 8)
    v = torch.randn_like(k)
    mask = torch.rand(2, 4 if head_mask else 1, 7, 11) > .3
    if not boolean:
        mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, -100.)
    expected = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=mask)
    torch.testing.assert_close(grouped_masked_attention(q, k, v, mask), expected)


def test_resident_mlp_and_lora_preserve_inputs():
    x = torch.randn(2, 9, 8)
    original = x.clone()
    gate, up, down = torch.randn(16, 8), torch.randn(16, 8), torch.randn(8, 16)
    expected = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    actual = resident_mlp(x, gate, up, down, F.silu, 5)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    hidden = F.linear(x, gate)
    output = lora_residual_tiles(x, hidden, down, 0.25, 5)
    torch.testing.assert_close(output, x + F.linear(hidden, down) * 0.25)
    torch.testing.assert_close(x, original, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_actual_gated_delta_rule_parity(device, dtype):
    from backend.bounded_execution import torch_chunk_gated_delta_rule
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    torch.manual_seed(109)
    shape = (1, 145, 2, 8)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn((*shape[:-1], 12), device=device, dtype=dtype) * 0.2
    g = -torch.rand(shape[:-1], device=device) * 0.1
    beta = torch.rand(shape[:-1], device=device, dtype=dtype) * 0.5
    initial = torch.randn(1, 2, 8, 12, device=device) * 0.01
    expected, state = torch_chunk_gated_delta_rule(q, k, v, g, beta,
        initial_state=initial, output_final_state=True)
    actual, final = bounded_delta_rule(torch_chunk_gated_delta_rule, q, k, v, g, beta,
        initial_state=initial, output_final_state=True)
    torch.testing.assert_close(actual, expected, rtol=0.02 if dtype != torch.float32 else 2e-4,
                               atol=0.001 if dtype != torch.float32 else 2e-5)
    torch.testing.assert_close(final, state, rtol=2e-4, atol=2e-5)


@torch.no_grad()
def test_stationary_offload_stages_once_per_projection():
    from backend.bounded_execution import stationary_offloaded_mlp
    x = torch.randn(2, 17, 8)
    gate, up, down = torch.randn(16, 8), torch.randn(16, 8), torch.randn(8, 16)
    calls = []
    def stage(weight):
        calls.append(id(weight))
        return weight.clone()
    actual = stationary_offloaded_mlp(x, gate, up, down, torch.nn.functional.silu, 5, stage=stage)
    expected = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, gate))
        * torch.nn.functional.linear(x, up), down)
    torch.testing.assert_close(actual, expected)
    assert calls == [id(gate), id(up), id(down)]


@torch.no_grad()
def test_bounded_gated_delta_repeats_only_group_heads():
    from backend.bounded_execution import torch_chunk_gated_delta_rule
    q = torch.randn(1, 129, 2, 8)
    k = torch.randn_like(q)
    v = torch.randn(1, 129, 4, 8) * .1
    g = -torch.rand(1, 129, 4) * .1
    beta = torch.rand_like(g) * .5
    expected, state = torch_chunk_gated_delta_rule(q.repeat_interleave(2, dim=2),
        k.repeat_interleave(2, dim=2), v, g, beta, output_final_state=True)
    actual, final = bounded_delta_rule(torch_chunk_gated_delta_rule, q, k, v, g, beta, output_final_state=True)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(final, state, rtol=2e-4, atol=2e-5)


@torch.no_grad()
def test_owned_norm_keeps_storage_and_matches_reference():
    from backend.bounded_execution import normalize_owned_tiles
    norm = torch.nn.RMSNorm(8)
    value = torch.randn(2, 3, 17, 8)
    expected = norm(value)
    pointer = value.data_ptr()
    actual = normalize_owned_tiles(value, norm, 7)
    assert actual.data_ptr() == pointer
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cuda_stationary_mlp_and_owned_norm(dtype):
    from backend.bounded_execution import stationary_offloaded_mlp, normalize_owned_tiles
    device = torch.device("cuda", torch.cuda.current_device())
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA required")
    torch.manual_seed(71)
    x = torch.randn(2, 65, 128, device=device, dtype=dtype) * .1
    gate, up, down = [(torch.randn(shape) * .05).to(dtype) for shape in ((256,128),(256,128),(128,256))]
    expected = F.linear(F.silu(F.linear(x, gate.to(device))) * F.linear(x, up.to(device)), down.to(device))
    actual = stationary_offloaded_mlp(x, gate, up, down, F.silu, 16)
    torch.testing.assert_close(actual, expected, rtol=.02, atol=.002)
    norm = torch.nn.RMSNorm(128, device=device, dtype=dtype)
    reference = norm(actual)
    torch.testing.assert_close(normalize_owned_tiles(actual, norm, 16), reference, rtol=.02, atol=.002)
