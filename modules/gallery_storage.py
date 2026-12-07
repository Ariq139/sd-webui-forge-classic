"""Keep completed native UI samples on disk, not in decoded Pillow buffers."""
import os

from PIL import Image
from modules.ui_result_recovery import SavedImage, compact_gallery


def compact_saved_samples(images, start=0):
    """Only replace successful lossless saves; never discard unsaved pixels."""
    compacted = 0
    for index in range(start, len(images)):
        image = images[index]
        if (not isinstance(image, Image.Image) or image.mode not in ("RGB", "RGBA")
                or getattr(image, "_forge_auxiliary", False)):
            continue
        path = getattr(image, "already_saved_as", None)
        if not isinstance(path, (str, os.PathLike)) or not str(path).lower().endswith(".png"):
            continue
        reference = compact_gallery(image)
        if isinstance(reference, SavedImage):
            images[index] = reference
            compacted += 1
    return compacted


def materialize_saved_samples(images):
    """Compatibility fallback for a grid or postprocess callback."""
    output = []
    for value in images:
        if isinstance(value, SavedImage):
            if not value.unchanged():
                raise FileNotFoundError("Saved generation image was removed or overwritten")
            with Image.open(value.path) as opened:
                image = opened.copy()
            image.already_saved_as = value.path
            output.append(image)
        else:
            output.append(value)
    return output
