import torch

from backend.placement_preparation import phase_priority, pin_jobs, packed_payload_bytes, should_coalesce


def test_hot_pinning_precedes_cold_and_skips_only_tiny_cold():
    tiny = torch.empty(8)
    big = torch.empty(32768)
    rows = [(1, 'diffusion_model.txtfusion.a', None, {'weight': big, 'bias': tiny}),
            (1, 'diffusion_model.other', None, {'weight': tiny}),
            (1, 'diffusion_model.blocks.0.a', None, {'weight': tiny}),
            (1, 'diffusion_model.blocks.1.a', None, {'weight': big})]
    assert list(pin_jobs(rows)) == [(r[1], k) for r in rows for k in r[3]]
    actual = list(pin_jobs(rows, True))
    assert actual == [(rows[i][1], 'weight') for i in (2, 3, 1, 0)]
    assert phase_priority('diffusion_model.txtmlp.0') == 2


def test_pack_admission_accounts_for_scales_and_biases():
    q = torch.empty((32, 64), dtype=torch.int8)
    s = torch.empty(32, dtype=torch.float32)
    b = torch.empty(32, dtype=torch.bfloat16)
    group = [(None, q, s, b), (None, q, s, None)]
    size = 2 * (2048 + 128) + 64
    assert packed_payload_bytes(group) == size
    assert should_coalesce(group, size)
    assert not should_coalesce(group, size - 1)
    assert not should_coalesce(group, 0)
