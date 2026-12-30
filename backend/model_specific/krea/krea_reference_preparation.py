"""Bounded Krea reference preparation; exact input and VAE revision only."""
def reference_admitted(engine):
    from backend import memory_management as mm
    from backend.args import args, dynamic_args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.text_processing.krea_text_cache import native_text_path
    from backend.sampling.invariant_cache import cache_dependencies_safe
    clip = engine.forge_objects.clip.patcher
    vae = engine.forge_objects.vae.patcher
    return (single_gpu_flag("krea_reference_preparation")
            and clip.load_device.type == "cuda" and vae.load_device == clip.load_device
            and dynamic_args.context_handler is None
            and native_text_path(engine.text_processing_engine_qwen, clip)
            and not vae.patches and not vae.object_patches and not vae.weight_wrapper_patches
            and cache_dependencies_safe(vae.model)
            and not getattr(args, "deterministic", False))

