from PIL import Image

from modules.gallery_storage import compact_saved_samples, materialize_saved_samples, publish_unique_png, preserve_before_overwrite
from modules.ui_result_recovery import SavedImage, resolve_delivery_gallery


def test_compact_keeps_unsaved_and_auxiliary_images_and_preserves_order(tmp_path):
    saved = Image.new("RGB", (16, 12), "red")
    path = tmp_path / "sample.png"
    temp = tmp_path / "sample.tmp"
    saved.save(temp, format="PNG")
    saved._forge_saved_reference = publish_unique_png(temp, path, saved)
    saved.already_saved_as = str(path)
    unsaved = Image.new("RGB", (16, 12), "green")
    auxiliary = Image.new("RGB", (16, 12), "blue")
    auxiliary.already_saved_as = str(path)
    auxiliary._forge_auxiliary = True
    images = [saved, unsaved, auxiliary]
    assert compact_saved_samples(images) == 1
    assert isinstance(images[0], SavedImage)
    assert images[1] is unsaved and images[2] is auxiliary
    assert compact_saved_samples(images) == 0
    rebuilt = materialize_saved_samples(images)
    assert rebuilt[0].tobytes() == saved.tobytes()
    assert rebuilt[0].already_saved_as == str(path)
    result, kind = resolve_delivery_gallery(({"value": images}, None, "{}", "info", "log"))
    assert kind == "normal" and result[0]["value"][0] == str(path)
    assert result[0]["value"][1] is unsaved


def test_missing_saved_reference_warns_without_erasing_existing_gallery(tmp_path):
    image = Image.new("RGB", (8, 8))
    path = tmp_path / "sample.png"
    temp = tmp_path / "sample.tmp"
    image.save(temp, format="PNG")
    image._forge_saved_reference = publish_unique_png(temp, path, image)
    image.already_saved_as = str(path)
    values = [image]
    assert compact_saved_samples(values) == 1
    path.unlink()
    result, kind = resolve_delivery_gallery(({"value": values}, None, "{}", "info", "log"))
    assert kind == "partial" and result[0] == {"__type__": "update"}
    assert "unavailable" in result[-1]


def test_collision_preserves_previous_pixels_and_unsaved_fallback(tmp_path):
    original = Image.new("RGB", (8, 8), "red")
    other = Image.new("RGB", (8, 8), "green")
    path = tmp_path / "sample.png"
    temp = tmp_path / "sample.tmp"
    original.save(temp, format="PNG")
    original.already_saved_as = str(path)
    original._forge_saved_reference = publish_unique_png(temp, path, original)
    gallery = [original]
    assert compact_saved_samples(gallery) == 1
    other.save(temp, format="PNG")
    assert publish_unique_png(temp, path, other) is None
    assert temp.exists()
    preserve_before_overwrite(gallery, path)
    temp.replace(path)
    assert gallery[0].tobytes() == original.tobytes()
    assert not hasattr(gallery[0], "already_saved_as")
    other.already_saved_as = str(path)
    gallery.append(other)
    assert compact_saved_samples(gallery) == 0
