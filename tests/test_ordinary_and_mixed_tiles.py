from contextlib import nullcontext
import torch
import torch.nn.functional as F

from backend.bounded_mixed_linear import linear_row_tiles
from backend.ordinary_transfer import OrdinaryTransferPool


def test_linear_row_tiles_preserves_full_dense_reference():
    x = torch.randn(2, 9, 16)
    w = torch.randn(37, 16)
    b = torch.randn(37)
    seen = []
    def decode(start, stop):
        seen.append((start, stop))
        return nullcontext(w[start:stop])
    actual = linear_row_tiles(x, 37, 8, decode, b)
    torch.testing.assert_close(actual, F.linear(x, w, b))
    assert seen == [(0, 8), (8, 16), (16, 24), (24, 32), (32, 37)]


class Event:
    def __init__(self, ready=False):
        self.ready = ready
    def query(self):
        return self.ready
    def synchronize(self):
        self.ready = True


def test_ordinary_pool_retires_only_completed_storage():
    pool = OrdinaryTransferPool(128)
    v = torch.ones(16)
    done = Event()
    pool.retire((v,), (torch.ones(16),), done)
    assert pool.charged == 64
    pool.reap(128)
    assert pool.pool.take((v,), v.device) is None
    done.ready = True
    pool.reap(128)
    assert pool.charged == 0
    reused = pool.pool.take((v,), v.device)
    assert reused[0] is v
    pool.retire(reused, (), Event())
    pool.release_idle()
    assert pool.charged == 64
    pool.close()
    assert pool.charged == pool.pool.bytes == 0


def test_retry_row_tiles_releases_and_shrinks_multiple_times():
    import pytest
    from backend.bounded_mixed_linear import retry_row_tiles
    calls, cleared = [], []
    def run(rows):
        calls.append(rows)
        if rows > 1:
            raise torch.OutOfMemoryError("allocation")
        return rows
    assert retry_row_tiles(run, 16, lambda: cleared.append(True)) == 1
    assert calls == [16, 8, 4, 2, 1]
    assert len(cleared) == 4
    with pytest.raises(ValueError):
        retry_row_tiles(lambda rows: (_ for _ in ()).throw(ValueError("layout")), 4, lambda: None)


def test_workspace_budget_never_overcommits():
    from backend.prefetch_runtime import remaining_workspace_budget
    assert remaining_workspace_budget(64, 24, 16, 8) == 16
    assert remaining_workspace_budget(32, 24, 16) == 0


def test_convrot_tiled_preserves_original_epilogue_order():
    from backend.bounded_mixed_linear import convrot_row_tiles
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(2, 7, 16).to(dtype)
        raw = torch.randint(-16, 16, (37, 16), dtype=torch.int8)
        bias = torch.randn(37).to(dtype)
        for scale in (torch.rand(1).to(dtype), torch.rand(37).to(dtype)):
            if dtype == torch.float16:
                expected = F.linear(x, raw.to(dtype) * scale.reshape(-1, 1), bias)
            else:
                expected = F.linear(x, raw.to(dtype)) * scale + bias
            torch.testing.assert_close(convrot_row_tiles(x, raw, scale, bias, 8), expected)
