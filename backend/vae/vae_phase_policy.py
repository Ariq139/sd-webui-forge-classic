"""Native VAE phase placement policy; no device placement occurs here."""
import sys

import torch


_VAE_PHASE_LAYOUTS = {
    ("backend.nn.wan_vae", "WanVAE"): ("wan", True, True),
    ("backend.nn.wan_vae_2d", "Qwen2DVAE"): ("qwen2d", False, True),
    ("backend.nn.vae", "IntegratedAutoencoderKL"): ("image", False, False),
    ("backend.nn.vae", "AutoencoderKLFlux2"): ("image", False, False),
    ("backend.nn.qwen21_vae", "Wan22VAE"): ("wan22", True, True),
}


def native_vae_phase_layout(model):
    """Return (stage adapter, causal phase split, resumable encoder)."""
    cls = type(model)
    key = cls.__module__, cls.__name__
    if getattr(sys.modules.get(key[0]), key[1], None) is cls:
        return _VAE_PHASE_LAYOUTS.get(key)
    return None


_AUXILIARY_TYPES = frozenset({
    ("backend.patcher.clip", "JointTextEncoder"),
    *_VAE_PHASE_LAYOUTS,
})


def phase_prefixes(model, *, encode, causal=False):
    inactive, optional = ("decoder", "post_quant_conv") if encode else ("encoder", "quant_conv")
    if causal:
        optional = "conv2" if encode else "conv1"
    if not isinstance(getattr(model, inactive, None), torch.nn.Module):
        return ()
    quant = getattr(model, optional, None)
    if quant is None:
        return () if causal else (inactive,)
    return (inactive, optional) if isinstance(quant, torch.nn.Module) else ()


def select_phase_scope(desired, previous, loaded, on_cpu):
    """Keep a warm safe superset of active weights rather than reload it.

    A prior narrower exclusion is safe only when every excluded module and
    its charged size still occurs in the newly proved exclusion. A broader
    or different exclusion needs the original unload/reconcile transition.
    """
    if not desired:
        return ()
    if previous:
        if not on_cpu(previous):
            return ()
        if loaded and all(row in desired for row in previous):
            return previous
        if not loaded and not on_cpu(desired):
            return ()
        return desired
    return () if loaded or not on_cpu(desired) else desired


def phase_kind(model):
    cls = type(model)
    identity = cls.__module__, cls.__name__
    if identity in _AUXILIARY_TYPES:
        return "auxiliary"
    if identity == ("backend.modules.k_model", "KModel"):
        return "denoiser"
    return None


def phase_eviction_rank(model, enabled):
    # Priority only: the original unload eligibility and memory checks stay.
    return int(bool(enabled and phase_kind(model) != "auxiliary"))
