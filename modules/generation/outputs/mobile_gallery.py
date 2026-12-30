"""Page the native UI result before Gradio serializes images.

Only audited metadata with a known gallery-to-generated-image mapping is
admitted. Full results remain in the existing capability-scoped cache.
"""
import html
import json
from modules.interface.ui_result_utils import valid_gallery_kinds

PAGE_SIZE = 12
PAGE_PIXELS = 16 * 1024**2


def gallery_pages(values, data):
    """Bound estimated decoded pixels as well as entry count.

    An individual oversized original is isolated, not resized/replaced.
    Native PIL and compact saved-image records carry the same dimensions.
    """
    from PIL import Image
    from modules.interface.ui_result_recovery import SavedImage

    def pixels(item):
        if isinstance(item, (list, tuple)) and item:
            item = item[0]
        if isinstance(item, (Image.Image, SavedImage)):
            w, h = item.width, item.height
        else:
            w, h = data.get("width"), data.get("height")
        if type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
            return 512 * 512
        return w * h

    pages = []
    start = used = 0
    for i, item in enumerate(values):
        size = pixels(item)
        if i > start and (i - start >= PAGE_SIZE or used + size > PAGE_PIXELS):
            pages.append((start, i))
            start, used = i, 0
        used += size
    if start < len(values):
        pages.append((start, len(values)))
    return pages


def mobile_token(token):
    """Mobile preview transport, regardless of final-gallery pagination."""
    return isinstance(token, str) and token.endswith((".m)", ".f)"))


def paginated_token(token):
    """Paginate only the immutable layout selected for this generation."""
    return isinstance(token, str) and token.endswith((".m)", ".p)"))


def decode_restore_request(value):
    """Explicit layout override is independent of the immutable task token."""
    if not isinstance(value, str):
        return None, 0, None
    token, separator, page = value.partition("#")
    if not separator:
        return token, 0, None
    if page == "full":
        return token, 0, "full"
    layout = None
    if page.startswith("paged:"):
        page = page[6:]
        layout = "paged"
    if (layout is None and not paginated_token(token)) or not page.isascii() or not page.isdecimal() or len(page) > 7:
        return None, 0, None
    return token, int(page), layout


def split_restore_request(value):
    token, page, _ = decode_restore_request(value)
    return token, page


def page_result(result, page=0, *, retained=True):
    if not isinstance(result, (tuple, list)) or len(result) != 5:
        return result, None
    gallery = result[0]
    values = gallery.get("value") if isinstance(gallery, dict) else gallery
    if not isinstance(values, (tuple, list)) or len(values) <= 1:
        return result, None
    try:
        data = json.loads(result[2])
    except (ValueError, TypeError):
        return result, None
    if not isinstance(data, dict):
        return result, None
    count = len(values)
    kinds = data.get("gallery_kinds")
    texts = data.get("infotexts")
    if not valid_gallery_kinds(kinds, count) or not isinstance(texts, list) or len(texts) != count:
        return result, None
    generated = sum(kind == "image" for kind in kinds)
    arrays = ("all_prompts", "all_negative_prompts", "all_seeds", "all_subseeds")
    if any(not isinstance(data.get(key), list) or len(data[key]) < generated for key in arrays):
        return result, None
    ranges = gallery_pages(values, data)
    pages = len(ranges)
    if pages <= 1:
        return result, None
    if not retained:
        # Do not drop unsaved images when the bounded recovery cache cannot
        # retain the entire job. The ordinary response is the only copy.
        if isinstance(result[-1], str):
            return (*result[:-1], result[-1] + "<p>Gallery pagination unavailable: delivering the full gallery to preserve all results.</p>"), None
        return result, None
    page = max(0, min(page, pages - 1))
    start, end = ranges[page]
    before = sum(kind == "image" for kind in kinds[:start])
    within = sum(kind == "image" for kind in kinds[start:end])
    selected_kinds = kinds[start:end]
    first = next((i for i, kind in enumerate(selected_kinds) if kind != "grid"), len(selected_kinds))
    info = dict(data)
    for key in arrays:
        info[key] = data[key][before:before + within]
    info["infotexts"] = texts[start:end]
    info["gallery_kinds"] = selected_kinds
    info["index_of_first_image"] = first
    info["_forge_mobile_page"] = {
        "page": page, "pages": pages, "total": count,
        "start": start, "end": end, "generated_offset": before,
        "generated_total": generated, "retained": retained,
    }
    # Native seed reuse is based on per-image infotext. Also align the
    # top-level fallback seed and prompt with the page's first generated image.
    for scalar, array in zip(("prompt", "negative_prompt", "seed", "subseed"), arrays):
        if info[array]:
            info[scalar] = info[array][0]
    output = dict(gallery) if isinstance(gallery, dict) else {"__type__": "update"}
    output.update(value=list(values[start:end]), selected_index=0)
    text = texts[start]
    infotext = "<p>" + html.escape(text).replace("\n", "<br>\n") + "</p>" if isinstance(text, str) else ""
    log = result[-1]
    if not isinstance(log, str):
        return result, None
    log += ("<p>Gallery page: images %d-%d of %d. Save/ZIP applies to the displayed page.</p>"
            % (start + 1, end, count))
    return (output, result[1], json.dumps(info), infotext, log), info["_forge_mobile_page"]
