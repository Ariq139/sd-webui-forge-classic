"""AIMDO residency entries: demand materialization of one module slot."""
import logging
import weakref

import torch

from backend.memory.aimdo.safety import AimdoOwnershipError, finish_failed_copy
from backend.memory.aimdo.sources import DenseSnapshot, PackedSnapshot, _view_raw

logger = logging.getLogger("aimdo")
MIB = 1024**2



class AimdoLease:
    __slots__ = ("entry", "owner", "weight", "bias", "device", "stream", "released")

    def __init__(self, entry, owner, weight, bias, device, stream=None):
        self.entry = entry
        self.owner = owner
        self.weight = weight
        self.bias = bias
        self.device = device
        self.stream = stream
        self.released = False


class AimdoEntry:
    """One module slot inside a model-owned VBAR region."""

    def __init__(self, owner, module, name, kind, weight_snapshot, bias_snapshot, parts, slot):
        self.owner_ref = weakref.ref(owner)
        self.module_ref = weakref.ref(module)
        self.name = name
        self.kind = kind
        self.weight_snapshot = weight_snapshot
        self.bias_snapshot = bias_snapshot
        self.parts = parts
        self.slot = slot
        self.signature = None
        self.ready_event = None
        self.pin_count = 0
        self.lease_count = 0
        self.revision = 0
        self.copy_count = 0
        self.reuse_count = 0
        self.disabled = False
        self.closed = False

    @property
    def owner(self):
        return None if self.closed else self.owner_ref()

    @property
    def has_bias(self):
        return self.bias_snapshot is not None

    def _disable(self, reason):
        if not self.disabled:
            logger.debug("AIMDO disabled mapping for %s: %s", self.name, reason)
        self.disabled = True
        self.signature = None

    def needs_refresh(self):
        module = self.module_ref()
        if module is None:
            return True
        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (weight is None or self.weight_snapshot is None
                or not self.weight_snapshot.matches(weight)
                or (bias is None) != (self.bias_snapshot is None)
                or bias is not None and not self.bias_snapshot.matches(bias))

    def refresh(self):
        """Validate source identities/versions and refresh changed CPU values.

        A changed tensor with the same layout is copied into its existing VBAR
        slot on the next use. A layout change retires this slot permanently to
        avoid ever reinterpreting a mapped address with a different shape/dtype.
        """
        if self.closed or self.disabled:
            return False
        module = self.module_ref()
        if module is None:
            self._disable("module owner is gone")
            return False
        source = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        if source is None:
            self._disable("weight source is missing")
            return False
        if type(source).__name__ in ("QuantizedTensor", "ParameterGGUF") and getattr(source, "gguf_cls", True) is not None:
            if self.kind != "packed":
                self._disable("weight changed from dense to quantized")
                return False
            snapshot = self.weight_snapshot
            if snapshot is None or not snapshot.matches(source):
                replacement = PackedSnapshot.capture(source)
                if replacement is None or snapshot is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("quantized storage layout changed")
                    return False
                self.weight_snapshot = replacement
                self.signature = None
                self.revision += 1
        else:
            if self.kind != "dense":
                self._disable("weight changed from quantized to dense")
                return False
            snapshot = self.weight_snapshot
            if snapshot is None or not snapshot.matches(source):
                replacement = DenseSnapshot.capture(source)
                if replacement is None or snapshot is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("dense weight layout changed")
                    return False
                self.weight_snapshot = replacement
                self.signature = None
                self.revision += 1
        if self.has_bias:
            if bias is None:
                self._disable("bias was removed")
                return False
            snapshot = self.bias_snapshot
            if not snapshot.matches(bias):
                replacement = DenseSnapshot.capture(bias)
                if replacement is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("bias layout changed")
                    return False
                self.bias_snapshot = replacement
                self.signature = None
                self.revision += 1
        elif bias is not None:
            self._disable("bias was added")
            return False
        return True

    def source_parts(self):
        if self.kind == "packed":
            parts = list(self.weight_snapshot.storage.parts)
        else:
            parts = [self.weight_snapshot.source]
        if self.has_bias:
            parts.append(self.bias_snapshot.source)
        return tuple(parts)

    def _build_weight_bias(self, mapped_parts):
        if self.kind == "packed":
            count = len(self.weight_snapshot.storage.parts)
            weight = self.weight_snapshot.storage.rebuild(tuple(mapped_parts[:count]))
        else:
            count = 1
            weight = mapped_parts[0]
        bias = mapped_parts[count] if self.has_bias else None
        return weight, bias

    def materialize(self, device, stream=None):
        owner = self.owner
        if owner is None or owner.closed or self.disabled:
            return None
        region = owner.region
        # The acquisition resolves the stream before entering the native API.
        try:
            # Reopen the native watermark after explicit reclamation only
            # after the shared workspace check has admitted this fault.
            if region.needs_prioritize:
                region.prioritize()
            signature = region.fault(self.slot)
        except MemoryError:
            return None
        except Exception as error:
            owner.fail(error, "VBAR fault failed")
        if signature is None:
            return None
        self.pin_count += 1
        old_signature = self.signature
        try:
            mapped = [_view_raw(region.raw_tensor(self.slot, part.name), part)
                      for part in self.parts]
            need_copy = old_signature is None or not region.signature_equal(signature, old_signature)
            if need_copy:
                sources = self.source_parts()
                if len(sources) != len(mapped):
                    raise RuntimeError("AIMDO source and mapped part counts differ")
                for dst, src in zip(mapped, sources):
                    dst.copy_(src, non_blocking=True)
                if stream is not None:
                    try:
                        event = torch.cuda.Event()
                        event.record(stream)
                        self.ready_event = event
                    except Exception:
                        try:
                            stream.synchronize()
                        except BaseException as error:
                            owner.fail(error, "Could not synchronize VBAR copy")
                        self.ready_event = None
                self.signature = signature
                self.copy_count += 1
            else:
                if self.ready_event is not None and stream is not None:
                    stream.wait_event(self.ready_event)
                self.reuse_count += 1
            return self._build_weight_bias(mapped)
        except AimdoOwnershipError:
            # Completion is uncertain; keep the native pin and source owner.
            raise
        except BaseException as error:
            from backend.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                owner.fail(error, "Fatal CUDA failure during VBAR materialization")
            self.signature = None
            self.ready_event = None
            # Partial submissions may still be writing to these pages. Never
            # unpin until the exact copy/consumer stream has finished.
            try:
                finish_failed_copy(stream, region.unpin, self.slot)
            except BaseException as cleanup_error:
                owner.fail(cleanup_error, "Failed materialization could not retire its pin")
            self.pin_count -= 1
            raise

    def clear_sources(self):
        self.signature = None
        self.ready_event = None
        self.weight_snapshot = None
        self.bias_snapshot = None
