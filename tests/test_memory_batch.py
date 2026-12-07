from modules.batch_resources import choose_microbatch, split_microbatches


def test_memory_microbatch_preserves_every_original_index_and_order():
    groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    maximum = choose_microbatch(4, lambda count: count * 100, 250)
    assert maximum == 2
    split = split_microbatches(groups, maximum)
    assert split == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    assert [item for group in split for item in group] == list(range(10))
    assert choose_microbatch(4, lambda count: count * 100, 400) == 4
