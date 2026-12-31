"""Shared native UI input preparation and non-generating mask inspection."""
from PIL import Image, ImageFilter, ImageOps


def _require(image, message):
    if not isinstance(image, Image.Image) or min(image.size) <= 0:
        raise ValueError(message)
    return image


def _binary(image):
    return image.convert("L").point(lambda value: 255 if value > 128 else 0)


def _uploaded_mask(image):
    # Transparent PNG masks use alpha. Opaque images use white/black
    # luminance, matching the UI's documented mask convention.
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    return _binary(alpha if alpha.getextrema() != (255, 255) else rgba)


def prepare_input(mode, source, foreground=None, *, invert=False, fix_image=ImageOps.exif_transpose):
    """Return the image and *non-inverted* binary mask expected by processing.

    Validate the effective selection before the sampler is entered. Preview
    and generation use this same function. API and batch input routes are
    deliberately separate.
    """
    if mode not in (0, 1, 2, 3, 4):
        raise ValueError("Select an img2img or inpaint input mode.")
    source = _require(source, "Add a source image before generating.")
    if mode == 0 or mode == 1 and foreground is None:
        return fix_image(source), None

    mask = None
    if mode == 4:
        image = fix_image(source)
        uploaded = _require(foreground, "Upload a mask image before generating. White selects the area to edit.")
        mask = _uploaded_mask(fix_image(uploaded))
        if mask.size != image.size:
            if mask.width * image.height != mask.height * image.width:
                raise ValueError("Image and mask aspect ratios differ. Crop or align the mask to the source image first.")
            # An explicit uploaded mask of the same aspect ratio can be
            # mapped exactly to source coordinates, without distorting it.
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
    else:
        drawing = _require(foreground, "Paint a mask on the image before generating.")
        if drawing.size != source.size:
            raise ValueError("The drawing and source sizes differ. Clear the drawing and paint it again.")
        drawing = drawing.convert("RGBA")
        image = Image.alpha_composite(source.convert("RGBA"), drawing) if mode in (1, 3) else source
        # Apply the same EXIF transform to the drawing when the source is
        # normalized. A 180-degree rotation or mirror may retain dimensions.
        orientation = image.getexif().get(274, 1)
        transform = {
            2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90,
        }.get(orientation)
        image = fix_image(image)
        if mode in (2, 3):
            alpha = drawing.getchannel("A")
            if transform is not None:
                alpha = alpha.transpose(transform)
            if not alpha.getbbox():
                raise ValueError("The mask is empty. Paint the area to edit, or use img2img for the whole image.")
            if mode == 3:
                # Preserve the existing color-sketch dilation.
                alpha = alpha.filter(ImageFilter.MaxFilter(int(0.015 * min(alpha.size)) * 2 + 1))
            mask = _binary(alpha)
            if not mask.getbbox():
                raise ValueError("The mask is empty after thresholding. Paint a visible area before inpainting.")
            if mask.size != image.size:
                raise ValueError("The image orientation changed. Reload the image and paint a new mask.")

    if mask is not None:
        effective = ImageOps.invert(mask) if invert else mask
        if not effective.getbbox():
            raise ValueError("No pixels are selected for inpainting. Paint a mask or change Mask mode.")
    return image, mask


def preview_selection(image, mask, *, invert=False, only_masked=True, width=None, height=None, preview_side=1024):
    """A bounded RGB thumbnail of the effective binary selection, before blur."""
    if mask is None:
        raise ValueError("Select an inpainting mode to preview a mask.")
    effective = ImageOps.invert(mask) if invert else mask
    coverage = effective.histogram()[255] * 100 / (effective.width * effective.height)
    preview = image.copy()
    preview.thumbnail((preview_side, preview_side), Image.Resampling.LANCZOS)
    preview = preview.convert("RGB")
    selection = effective.resize(preview.size, Image.Resampling.NEAREST).point(lambda value: 115 if value else 0)
    overlay = Image.composite(Image.new("RGB", preview.size, (255, 45, 45)), preview, selection)
    area = "Only masked: the selected crop is sampled, then pasted back into the source image." if only_masked else "Whole picture: the image is sampled at the requested output size."
    geometry = f" Requested sampling size {int(width)} × {int(height)}." if width and height else ""
    return overlay, f"Source {image.width} × {image.height}; selected {coverage:.1f}% before mask blur. {area}{geometry}"


def source_pair(mode, init_img, sketch, sketch_fg, init_img_with_mask, init_img_with_mask_fg,
                inpaint_color_sketch, inpaint_color_sketch_fg, init_img_inpaint, init_mask_inpaint):
    """Keep the native six-mode input order in one place."""
    sources = ((init_img, None), (sketch, sketch_fg), (init_img_with_mask, init_img_with_mask_fg),
               (inpaint_color_sketch, inpaint_color_sketch_fg), (init_img_inpaint, init_mask_inpaint))
    if mode not in range(len(sources)):
        raise ValueError("Select an img2img or inpaint input mode.")
    return sources[int(mode)]
