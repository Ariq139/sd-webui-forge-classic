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


def test_packed_int8_recycling_requires_exact_storage_stream_and_retirement():
    from types import SimpleNamespace

    device = torch.device("cpu")
    state = wp.WeightPrefetch(device, 64, reuse_buffers=True)
    module = torch.nn.Linear(2, 2)
    source = SimpleNamespace(_layout_cls="TensorWiseINT8Layout")
    parts = (torch.empty((2, 4), dtype=torch.int8), torch.empty(2))
    stream, other_stream, ready, done = (mock.Mock() for _ in range(4))
    done.query.return_value = False
    entry = (source, None, parts, ready, "quantized", 16)
    state.in_use[module] = (entry, stream)
    state.bytes = 16
    assert not state.mark_native_int8_completed(module, parts[0], parts[1], other_stream)
    assert not state.mark_native_int8_completed(module, parts[0].clone(), parts[1], stream)
    assert not state.mark_native_int8_completed(module, parts[0], parts[1].clone(), stream)
    assert not state.mark_native_int8_completed(module, parts[0][:1], parts[1], stream)
    source._layout_cls = "TensorCoreFP8Layout"
    assert not state.mark_native_int8_completed(module, *parts, stream)
    source._layout_cls = "TensorWiseINT8Layout"
    assert state.mark_native_int8_completed(module, *parts, stream)
    with mock.patch.object(torch.cuda, "Event", return_value=done):
        state.discard(module)
    done.record.assert_called_once_with(stream)
    assert state.bytes == 16 and state.pool.bytes == 0
    done.query.return_value = True
    state._reap()
    assert state.bytes == 0 and state.pool.bytes == 16
    assert state.pool.take(parts, device) is parts
    state.close()
