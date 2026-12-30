"""Retire request-owned optional storage at real pipeline boundaries."""


def drain_auxiliary_transfers():
    """Keep timing metadata but do not carry retired GPU copies into a VAE/TE."""
    from backend.memory.transfer.weight_prefetch import prefetch_active
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    if prefetch_active():
        return False
    session = current_prefetch_session()
    if session is None or session.ordinary is None:
        return False
    if session.ordinary.borrowed_bytes:
        # A nested extension call is not a safe ownership boundary.
        return False
    session.close_ordinary()
    return True


def clear_model_transition(engine):
    """Release only optional cache owners; never mutate live reference inputs."""
    from backend.memory.transfer.transfer_ownership import ensure_transfer_healthy
    ensure_transfer_healthy()
    from backend.memory.transfer.weight_prefetch import prefetch_active
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session, reset_sampling_prefetch, release_idle_prefetch
    if prefetch_active():
        raise RuntimeError("Cannot replace a model during an active weight transfer scope")
    session = current_prefetch_session()
    if session is not None and session.ordinary is not None and session.ordinary.borrowed_bytes:
        raise RuntimeError("Cannot replace a model during an active ordinary transfer")
    from backend.memory.residency.resident_denoiser_graph import discard_resident_graph
    from modules.generation.batch.batch_resources import current_bulk, evict_bulk_graph
    from backend.sampling.invariant_cache import clear_invariants
    from backend.sampling.krea_cache import clear_current_krea_cache
    from backend.sampling.persistent_invariants import clear_persistent_invariants
    from backend.text_processing.krea_text_cache import reclaim_prompt_caches
    from backend.model_specific.krea.krea_txt2img_cache import clear_persistent_krea_outputs
    from backend.sampling.sampling_function import _discard_parallel_cfg_cache
    from modules.generation.conditioning.lora_schedule import retire_model_bindings

    discard_resident_graph()
    evict_bulk_graph()
    reset_sampling_prefetch()
    release_idle_prefetch()
    clear_invariants()
    clear_current_krea_cache()
    clear_persistent_invariants()
    clear_persistent_krea_outputs()
    reclaim_prompt_caches()
    # Avoid importing an unused architecture just to empty its cache.
    import sys
    krea = sys.modules.get("backend.nn.krea")
    if krea is not None:
        krea.clear_krea_position_cache()
    bulk = current_bulk()
    if bulk is not None:
        bulk.conditions.clear()
        bulk.modulations.clear()
        bulk.timing.clear()
    if not _discard_parallel_cfg_cache():
        raise RuntimeError("Could not release the cached parallel CFG replica before model replacement")
    retire_model_bindings(engine)
    clear = getattr(engine, "clear_raw_conditioning_cache", None)
    if callable(clear):
        clear()
