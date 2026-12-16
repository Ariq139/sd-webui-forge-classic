import torch
from backend.packed_weight_identity import TransferSource
from backend.transfer_content_identity import TransferContent
from backend.staging_buffer_pool import StagingBufferPool


def test_dense_content_hit_and_mutation():
    source = torch.nn.Parameter(torch.ones(8), requires_grad=False)
    tag = TransferContent(source, TransferSource(source, source), False)
    pool = StagingBufferPool(128)
    staged = (source.detach().clone(),)
    ready = object()
    assert pool.offer(staged, 128, content=(tag, ready))
    assert pool.take_cached((source,), source.device, source) == (staged, ready)
    assert pool.bytes == 0
    pool.offer(staged, 128, content=(tag, ready))
    source.add_(1)
    assert pool.take_cached((source,), source.device, source) is None
    assert pool.take((source,), source.device) is staged


def test_packed_adapter_checks_version_and_owner():
    class Version:
        valid = True
        def matches(self, source):
            return self.valid
    source, version = object(), Version()
    tag = TransferContent(source, version, "quantized")
    assert tag.matches(source)
    assert not tag.matches(object())
    version.valid = False
    assert not tag.matches(source)


def test_gguf_metadata_changes_invalidate_even_with_same_owner():
    class Weight:
        tensor_type = 1
        gguf_cls = object()
        real_shape = (4, 8)
        baked = False
        computation_dtype = torch.float16
        data = torch.zeros(8, dtype=torch.uint8)
    class Version:
        def matches(self, owner, raw, metadata):
            return True
    w = Weight()
    metadata = (w.tensor_type, w.gguf_cls, w.real_shape, w.baked, w.computation_dtype)
    tag = TransferContent(w, Version(), True, metadata)
    assert tag.matches(w)
    w.baked = True
    assert not tag.matches(w)
