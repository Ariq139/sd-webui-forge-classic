import pytest
from backend.optional_memory_policy import bounded_worth_trying


@pytest.mark.parametrize("free, expected", [(49, False), (50, True), (99, True), (100, False), (1000, False)])
def test_tile_only_in_useful_memory_band(free, expected):
    assert bounded_worth_trying(free, 80, 30, 20) is expected


def test_no_extra_work_for_larger_or_invalid_workspace():
    assert not bounded_worth_trying(50, 30, 40, 0)
    assert not bounded_worth_trying(50, 60, 60, 0)
    assert not bounded_worth_trying(50, 60, -1, 0)
