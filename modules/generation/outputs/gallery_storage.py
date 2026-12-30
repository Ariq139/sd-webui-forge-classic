"""Keep completed native UI samples on disk, not in decoded Pillow buffers."""
import os

from PIL import Image
from modules.interface.ui_result_recovery import SavedImage


def publish_unique_png(temp_path, path, image):
    """Publish a completed RGB PNG with an atomic no-clobber operation.

    A collision or unsupported filesystem leaves the temp file available
    for the normal save path; the caller keeps its Pillow pixels in RAM.
    """
    path = os.path.abspath(path)
    try:
        stat = os.stat(temp_path)
        os.link(temp_path, path)
    except OSError:
        return None
    # The target is committed. A failure to remove the temp name should
    # not trigger an overwrite or invalidate the successfully saved image.
    try:
        os.unlink(temp_path)
    except OSError:
        import logging
        logging.getLogger(__name__).warning("Unable to unlink temporary PNG %s", temp_path)
    return SavedImage(path, stat.st_size, stat.st_mtime_ns, image.width, image.height, stat.st_dev, stat.st_ino)


def preserve_before_overwrite(images, path):
    """Retain prior samples if this job is about to overwrite their file."""
    path = os.path.normcase(os.path.abspath(path))
    for index, value in enumerate(images):
        if isinstance(value, SavedImage) and os.path.normcase(value.path) == path:
            if not value.unchanged():
                # An external change already invalidated this reference;
                # normal delivery reports partial results rather than guessing.
                continue
            with Image.open(value.path) as opened:
                images[index] = opened.copy()
        elif isinstance(value, Image.Image):
            prior = getattr(value, "already_saved_as", None)
            if isinstance(prior, (str, os.PathLike)) and os.path.normcase(os.path.abspath(prior)) == path:
                del value.already_saved_as
                if hasattr(value, "_forge_saved_reference"):
                    del value._forge_saved_reference


def compact_saved_samples(images, start=0):
    """Only replace successful lossless saves; never discard unsaved pixels."""
    compacted = 0
    for index in range(start, len(images)):
        image = images[index]
        if (not isinstance(image, Image.Image) or image.mode != "RGB"
                or getattr(image, "_forge_auxiliary", False)):
            continue
        path = getattr(image, "already_saved_as", None)
        if not isinstance(path, (str, os.PathLike)) or not str(path).lower().endswith(".png"):
            continue
        reference = getattr(image, "_forge_saved_reference", None)
        if isinstance(reference, SavedImage):
            if reference.unchanged():
                images[index] = reference
                compacted += 1
            else:
                # Still own the decoded pixels. Prevent Gradio's saved-path
                # override from delivering a missing/replaced file.
                del image._forge_saved_reference
                del image.already_saved_as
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
