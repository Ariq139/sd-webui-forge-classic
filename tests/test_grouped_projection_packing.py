from backend.grouped_projection_packing import group_geometry, MIB


def test_group_geometry():
    assert group_geometry(128, (256, 512), 1024, 4, MIB, 2*MIB)
    assert group_geometry(512, (256, 512), 1024, 6, MIB, MIB)
    for rows, widths, k, bits, size, allowance in (
        (2, (256, 512), 1024, 4, MIB, MIB),
        (513, (256, 512), 1024, 4, MIB, MIB),
        (128, (255, 512), 1024, 4, MIB, MIB),
        (128, (256, 512), 1025, 4, MIB, MIB),
        (128, (256, 512), 1024, 5, MIB, MIB),
        (128, (256, 512), 1024, 4, MIB, MIB-1),
        (128, (256, 512), 1024, 4, 65*MIB, 80*MIB),
    ):
        assert not group_geometry(rows, widths, k, bits, size, allowance)
