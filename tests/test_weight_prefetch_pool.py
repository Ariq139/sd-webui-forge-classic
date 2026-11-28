from unittest import mock

import torch
from backend import weight_prefetch as wp


def test_prefetch_recycling_waits_for_completion_and_explicit_native_consumer():
    device = torch.device("cpu")
    state = wp.WeightPrefetch(device, 64, reuse_buffers=True)
    module = torch.nn.Linear(2, 2)
    source = torch.ones(2, 2)
    ready = mock.Mock()
    ready.query.return_value = False
    done = mock.Mock()
    done.query.return_value = False
    unused = torch.empty_like(source)
    entry = (source, wp.TransferSource(source, source), unused, ready, False, 16)
    state.pending[module] = entry
    state.bytes = 16
    state.discard(module)
    assert state.bytes == 16 and state.pool.bytes == 0
    ready.query.return_value = True
    state._reap()
    assert state.bytes == 0 and state.pool.bytes == 16
    assert state.pool.take((source,), device)[0] is unused
    with mock.patch.object(torch.cuda, "Event", return_value=done):
        for marked in (False, True):
            value = torch.empty_like(source)
            state.in_use[module] = ((source, wp.TransferSource(source, source), value, ready, False, 16), mock.Mock())
            state.bytes = 16
            done.query.return_value = False
            if marked:
                state.mark_native_consumer_completed(module)
            state.discard(module)
            assert state.bytes == 16 and state.pool.bytes == 0
            done.query.return_value = True
            state._reap()
            assert state.bytes == 0
            assert state.pool.bytes == (16 if marked else 0)
    state.close()
    assert state.pool.bytes == 0
