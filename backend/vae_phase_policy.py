"""Native VAE phase placement policy; no device placement occurs here."""
import torch


_AUXILIARY_TYPES = frozenset({
    ("backend.patcher.clip", "JointTextEncoder"),
    ("backend.nn.wan_vae", "WanVAE"),
    ("backend.nn.wan_vae_2d", "Qwen2DVAE"),
    ("backend.nn.vae", "IntegratedAutoencoderKL"),
    ("backend.nn.vae", "AutoencoderKLFlux2"),
    ("backend.nn.qwen21_vae", "Wan22VAE"),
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
