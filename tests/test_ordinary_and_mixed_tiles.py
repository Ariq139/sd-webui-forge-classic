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
