import pytest
import torch
from backend.hidden_state_assembly import HiddenStateAssembly, hidden_state_count
from backend.native_gqa import grouped_attention


@pytest.mark.parametrize("batch", [1, 2])
def test_direct_hidden_states_match_native_and_do_not_alias(batch):
    collector = HiddenStateAssembly(3)
    expected = []
    state = torch.randn(batch, 7, 16)
    for _ in range(3):
        expected.append(state.unsqueeze(1).clone())
        collector.append(state)
        state.add_(1)
    actual = collector.finish()
    torch.testing.assert_close(actual, torch.cat(expected, dim=1), rtol=0, atol=0)
    assert actual.is_contiguous()
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()


def test_hidden_state_count_and_dtype_fallback():
    assert hidden_state_count([4, 1, 1, -1, 20], 4) == 2
    assert hidden_state_count("all", 4) == 5
    assert hidden_state_count(2, 4) == 0
    first = torch.randn(1, 3, 4, dtype=torch.float16)
    second = first.float()
    collector = HiddenStateAssembly(2)
    collector.append(first)
    collector.append(second)
    torch.testing.assert_close(collector.finish(), torch.stack((first, second), dim=1), rtol=0, atol=0)


@pytest.mark.parametrize("batch,heads,groups", [(1, 4, 1), (2, 8, 2), (1, 8, 4)])
def test_grouped_attention_matches_explicit_repeat(batch, heads, groups):
    q = torch.randn(batch, heads, 11, 16)
    k = torch.randn(batch, groups, 11, 16)
    v = torch.randn_like(k)
    repeat = heads // groups
    expected = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(repeat, dim=1),
                                                               v.repeat_interleave(repeat, dim=1))
    expected = expected.transpose(1, 2).reshape(batch, 11, -1)
    torch.testing.assert_close(grouped_attention(q, k, v), expected)
