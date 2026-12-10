from modules.batch_progress import batch_progress


def test_one_pass_batch_and_overall():
    assert batch_progress((2, 4, 1, 1), 1, 8, 4) == (2, 4, 0.5, 0.375)
    assert batch_progress((2, 4, 1, 1), 2, 8, 0) == (2, 4, 1.0, 0.5)


def test_hires_passes_share_one_batch():
    assert batch_progress((1, 2, 0, 2), 0, 8, 8) == (1, 2, 0.5, 0.25)
    assert batch_progress((1, 2, 0, 2), 1, 4, 2) == (1, 2, 0.75, 0.375)
    assert batch_progress((1, 2, 0, 2), 2, 4, 0) == (1, 2, 1.0, 0.5)


def test_skipped_first_pass_and_infinite():
    assert batch_progress((1, 2, 1, 1), 0, 8, 8) == (1, 2, 0.0, 0.0)
    assert batch_progress((5, None, 4, 1), 4, 8, 2) == (5, None, 0.25, None)
    assert batch_progress(None, 0, 0, 0) == (None, None, None, None)
