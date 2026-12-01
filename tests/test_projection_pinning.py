from unittest.mock import Mock

import pytest

from backend.projection_pinning import ProjectionPins


def test_any_member_releases_the_entire_group_once():
    pins, pinned, owner = ProjectionPins(), set(), object()
    pin, unpin = Mock(return_value=True), Mock(return_value=True)
    assert pins.register(("q", "k", "v"), owner, pinned, pin)
    pin.assert_called_once_with(owner)
    assert pinned == {"q", "k", "v"}
    assert pins.release("k", pinned, unpin)
    assert not pins.release("q", pinned, unpin)
    unpin.assert_called_once_with(owner)
    assert not pinned and not pins.groups


def test_failure_preserves_ownership_and_duplicate_registration_is_rejected():
    pins, pinned, owner = ProjectionPins(), set(), object()
    pin = Mock(return_value=False)
    assert not pins.register(("q", "k"), owner, pinned, pin)
    assert not pinned and not pins.groups
    pin.return_value = True
    assert pins.register(("q", "k"), owner, pinned, pin)
    assert not pins.register(("k", "v"), object(), pinned, pin)
    with pytest.raises(RuntimeError):
        pins.release("q", pinned, Mock(return_value=False))
    assert pinned == {"q", "k"}
    assert pins.groups["q"][1] is owner
    assert pins.release("k", pinned, Mock(return_value=True))
