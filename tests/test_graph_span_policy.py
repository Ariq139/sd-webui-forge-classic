from backend.graph_span_policy import choose_span, enough_graph_memory, span_replay_prefetch


def test_contiguous_span_and_final_block_preservation():
    assert choose_span([True, True, False, True, True]) == (0, 2)
    assert choose_span([False, True, True, True, False], maximum=3) == (1, 4)
    assert choose_span([False, True]) is None
    assert choose_span([False, True], preserve_last=False) == (1, 2)
    assert choose_span([False, True, False, True]) == (1, 2)
    assert choose_span([]) is None


def test_graph_budget_does_not_steal_transfer_headroom():
    assert enough_graph_memory(1024, 256, 512, 256)
    assert not enough_graph_memory(1023, 256, 512, 256)
    assert enough_graph_memory(512, 256, 512, 256, captured=True)
    assert not enough_graph_memory(511, 256, 512, 256, captured=True)


def test_only_actual_replay_stages_next_offloaded_block():
    assert span_replay_prefetch((1, 3), False) is None
    assert span_replay_prefetch((1, 3), True) == 2
    assert span_replay_prefetch(None, True) is None
