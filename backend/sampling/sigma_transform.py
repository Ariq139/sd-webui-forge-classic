"""Versioned fixed-schedule transforms; never replace dynamic solver values."""
import torch


class SigmaTransform:
    def __init__(self, sigmas, transform, enabled, revision=lambda: None):
        self.sigmas = sigmas
        self.transform = transform
        self.revision = revision
        self.enabled = (enabled and type(sigmas) is torch.Tensor and sigmas.ndim == 1
                        and sigmas.dtype in (torch.float32, torch.float64))
        self.key = self.values = None

    def fixed_values(self):
        if self.enabled:
            try:
                key = (self.sigmas._version, self.sigmas.data_ptr(), self.sigmas.dtype,
                       self.sigmas.device, tuple(self.sigmas.shape), tuple(self.sigmas.stride()), self.revision())
            except RuntimeError:
                key = None
            if key is not None:
                if self.values is None or key != self.key:
                    self.values = self.transform(self.sigmas)
                    self.key = key
                return self.values
        self.key = self.values = None
        return None

    def value(self, index):
        values = self.fixed_values()
        return values[index] if values is not None else self.transform(self.sigmas[index])


def dpmpp_2m_coefficients(sigmas):
    """Keep the solver's original scalar expression order; only batch fixed coefficients."""
    t = sigmas.log().neg()
    h = t[1:] - t[:-1]
    ratio = t[1:].neg().exp() / t[:-1].neg().exp()
    expm1 = (-h).expm1()
    # The first and terminal step do not consume second-order coefficients.
    r = h[:-1] / h[1:]
    inv = torch.cat((h.new_zeros((1,))[:h.numel()], 1 / (2 * r)))
    return torch.stack((ratio, expm1, 1 + inv, inv), dim=-1)
