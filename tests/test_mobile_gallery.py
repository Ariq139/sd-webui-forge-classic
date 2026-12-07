import json

from modules.mobile_gallery import page_result, split_restore_request
from modules.ui_result_recovery import ResultCache, public_task, receipt


def make_result(count=31):
    kinds = ["grid"] + ["image"] * (count - 2) + ["auxiliary"]
    n = count - 2
    data = dict(gallery_kinds=kinds, infotexts=[f"info {i}" for i in range(count)],
                index_of_first_image=1, all_prompts=[f"p{i}" for i in range(n)],
                all_negative_prompts=[""] * n, all_seeds=list(range(100, 100+n)),
                all_subseeds=list(range(n)))
    return ({"value": list(range(count)), "visible": True}, None, json.dumps(data), "info", "stats")


def test_page_preserves_generated_ordinals_and_metadata():
    original = make_result()
    value, page = page_result(original, 1)
    data = json.loads(value[2])
    assert value[0]["value"] == list(range(12, 24))
    assert page["generated_offset"] == 11 and page["pages"] == 3
    assert data["all_seeds"] == list(range(111, 123))
    assert data["infotexts"][0] == "info 12"
    assert data["index_of_first_image"] == 0
    assert json.loads(original[2])["all_seeds"][0] == 100
    last, meta = page_result(original, 100)
    assert meta["page"] == 2 and last[0]["value"] == list(range(24, 31))
    assert json.loads(last[2])["gallery_kinds"][-1] == "auxiliary"


def test_page_recovery_is_private_and_bounded():
    token = "task(" + "a"*32 + "." + "b"*32 + ".m)"
    cache = ResultCache()
    assert cache.begin(token, "txt2img")
    cache.finish(token, "txt2img", make_result())
    status, value = cache.replay(token, "txt2img", 2)
    assert status == "ready" and len(value[0]["value"]) == 7
    assert cache.replay(token, "img2img", 2)[1] is None
    assert cache.replay(public_task(token), "txt2img", 2)[1] is None
    assert split_restore_request(token + "#2") == (token, 2)
    assert split_restore_request(token + "#-1") == (None, 0)
    assert 'data-forge-page="2"' in receipt(value, token, "restore", json.loads(value[2])["_forge_mobile_page"])[-1]


def test_unretained_result_is_first_page_only_and_bad_metadata_declines():
    value, meta = page_result(make_result(), 2, retained=False)
    assert len(value[0]["value"]) == 12 and meta["pages"] == 1
    assert "Only the first page" in value[-1]
    bad = list(make_result())
    bad[2] = "{}"
    assert page_result(bad)[0] is bad


def test_large_images_get_smaller_pages_and_saved_dimensions_match(tmp_path):
    from PIL import Image
    from modules.mobile_gallery import gallery_pages
    from modules.ui_result_recovery import compact_gallery
    original = make_result(13)
    image = Image.new("RGB", (4096, 4096))
    path = tmp_path / "image.png"
    image.save(path)
    image.already_saved_as = str(path)
    values = [image] * 13
    data = json.loads(original[2])
    assert gallery_pages(values, data) == [(i, i + 1) for i in range(13)]
    assert gallery_pages(compact_gallery(values), data) == gallery_pages(values, data)
