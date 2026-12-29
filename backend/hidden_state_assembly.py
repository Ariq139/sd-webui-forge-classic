"""Collect selected inference activations without clone-and-concatenate peaks."""
import torch


class HiddenStateAssembly:
    def __init__(self, count):
        self.count = count
        self.buffer = None
        self.written = 0
        self.fallback = None

    def append(self, value):
        if self.fallback is not None:
            self.fallback.append(value.unsqueeze(1).clone())
            return
        if self.buffer is None and self.count > 0:
            self.buffer = torch.empty((value.shape[0], self.count, *value.shape[1:]),
                                      dtype = value.dtype, device=value.device)
        if (self.buffer is None or self.written == self.count
                or value.dtype != self.buffer.dtype or value.device != self.buffer.device
                or value.shape != self.buffer[:, 0].shape):
            # Preserve native cat dtype/shape rules if a caller supplies an
            # unexpected state. Previously copied values remain independent.
            self.fallback = [] if self.buffer is None or self.written == 0 else list(self.buffer[:, :self.written].split(1, dim=1))
            self.buffer = None
            self.fallback.append(value.unsqueeze(1).clone())
            return
        self.buffer[:, self.written].copy_(value)
        self.written += 1

    def finish(self):
        if self.fallback is not None:
            return torch.cat(self.fallback, dim=1)
        if self.written == 0:
            return torch.cat([], dim=1)
        if self.written != self.count:
            # Normally exact; avoid exposing unwritten storage.
            return self.buffer[:, :self.written].contiguous()
        return self.buffer


def hidden_state_count(request, layer_count):
    if type(request) is str and request == "all":
        return layer_count + 1
    if type(request) is list and all(type(index) is int for index in request):
        return len(set(request).intersection(range(layer_count + 1)))
    return 0
