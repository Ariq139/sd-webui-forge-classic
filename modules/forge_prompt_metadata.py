"""Immutable conditioning keys and per-sample prompt/infotext alignment."""


def conditioning_signature(prompts):
    """Snapshot ordered strings and encoder attributes, not a mutable list."""
    return (tuple(prompts), getattr(prompts, "is_negative_prompt", False),
            getattr(prompts, "width", None), getattr(prompts, "height", None),
            getattr(prompts, "distilled_cfg_scale", None))


def effective_batch(raw, parsed, effective):
    """Retain extra-network tags only when the conditioned text is unchanged."""
    if not len(raw) == len(parsed) == len(effective):
        raise ValueError("A batch callback changed the number of prompts")
    return [original if stripped == actual else actual
            for original, stripped, actual in zip(raw, parsed, effective)]


def record_batch(p, indices, prompts, negative_prompts):
    """Keep the global result arrays aligned with actual native batch slots."""
    if not len(indices) == len(prompts) == len(negative_prompts):
        raise ValueError("Batch prompt and negative prompt counts do not match the batch")
    for field, values in (("all_prompts", prompts), ("all_negative_prompts", negative_prompts)):
        target = getattr(p, field)
        if not isinstance(target, list):
            target = list(target)
            setattr(p, field, target)
        for index, value in zip(indices, values):
            target[index] = value
    if 0 in indices:
        first = indices.index(0)
        p.main_prompt = prompts[first]
        p.main_negative_prompt = negative_prompts[first]


def matching_comments(p, field, indices, values):
    """Keep saved raw comments only if their paired stripped text still matches."""
    raw = getattr(p, "_all_" + field + "_c", ())
    stripped = getattr(p, "_all_" + field + "_stripped_c", ())
    return [raw[index] if index < len(raw) and index < len(stripped)
            and stripped[index] == value else value
            for index, value in zip(indices, values)]
