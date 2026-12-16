from backend.small_m_layout import layout_candidate, ReuseCandidates


def test_only_small_m_and_native_group_geometry():
    assert layout_candidate(1, 256, 1024, 4, 16, 256, 16)
    assert layout_candidate(2, 256, 1024, 6, 16, 256, None)
    assert not layout_candidate(3, 256, 1024, 4, 16, 256, 16)
    assert not layout_candidate(1, 255, 1024, 4, 16, 256, 16)
    assert not layout_candidate(1, 256, 1024, 4, 16, 256, None)


def test_candidate_attempted_only_after_reuse():
    class Owner:
        pass
    candidates = ReuseCandidates()
    layer, source = Owner(), Owner()
    assert not candidates.admit(layer, source)
    assert candidates.admit(layer, source)
    assert not candidates.admit(layer, source)
    replacement = Owner()
    assert not candidates.admit(layer, replacement)
    assert candidates.admit(layer, replacement)
