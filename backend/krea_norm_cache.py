"""Exact, request-scoped reuse of native Krea RMSNorm weight conversions."""
import torch


def norm_source_stamp(source):
    if (type(source) is not torch.nn.Parameter or source.device.type != "cpu"
            or source.layout != torch.strided or source.ndim != 1
            or not 0 < source.numel() * 4 <= 64 * 1024
            or source.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None
    try:
        version = source._version
    except RuntimeError:
        return None
    return (id(source), source.data_ptr(), version, source.dtype,
            tuple(source.shape), tuple(source.stride()))


def reuse_norm_weight(cache, source, device, stream, compute, *, on_hit=None):
    stamp = norm_source_stamp(source)
    if stamp is None:
        return compute()
    owner = ("krea_norm_source", id(source))
    key = ("krea_norm_fp32_plus_one", stamp, device, stream)
    value = cache.entries.get(key)
    if value is not None and cache.sources.get(owner) is source:
        if on_hit is not None:
            on_hit()
        return value
    value = compute()
    if (norm_source_stamp(source) == stamp and type(value) is torch.Tensor
            and value.dtype == torch.float32 and value.device == device
            and value.shape == source.shape and cache.put(key, value)):
        # Keep the source identity alive, so Python id/allocator reuse cannot
        # turn a newly created parameter into a hit. Cleared with the scope.
        cache.sources[owner] = source
    return value
