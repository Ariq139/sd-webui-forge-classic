import pytest

from backend.checkpoint_read_order import read_ordered, storage_order


class Reader:
    def __init__(self, offsets):
        self.offsets = offsets
        self.read = []
    def keys(self):
        return ['a', 'b', 'c']
    def offset_keys(self):
        return self.offsets
    def get_tensor(self, key):
        self.read.append(key)
        return key + '-data'


def test_physical_order_preserves_dictionary_order():
    reader = Reader(['c', 'a', 'b'])
    value = read_ordered(reader)
    assert reader.read == ['c', 'a', 'b']
    assert list(value) == ['a', 'b', 'c']
    assert value['b'] == 'b-data'
    assert storage_order(reader, ['b', 'c']) == ('c', 'b')


@pytest.mark.parametrize('offsets', [['a', 'c'], ['a', 'a', 'c'], None])
def test_incomplete_or_unsupported_offset_metadata_falls_back(offsets):
    reader = Reader(offsets)
    assert storage_order(reader, reader.keys()) == ('a', 'b', 'c')
    read_ordered(reader)
    assert reader.read == ['a', 'b', 'c']
