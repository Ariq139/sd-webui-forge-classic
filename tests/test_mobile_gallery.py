import json

from modules.mobile_gallery import mobile_token, paginated_token, page_result, split_restore_request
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


def test_unretained_result_preserves_all_images_and_bad_metadata_declines():
    value, meta = page_result(make_result(), 2, retained=False)
    assert len(value[0]["value"]) == 31 and meta is None
    assert "preserve all results" in value[-1]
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


def test_layout_token_modes_and_restore_contract():
    prefix = "task(" + "a" * 32 + "." + "b" * 32
    for suffix, mobile, paged in (("", False, False), (".m", True, True),
                                  (".p", False, True), (".f", True, False)):
        token = prefix + suffix + ")"
        assert public_task(token) == "task(" + "a" * 32 + ")"
        assert mobile_token(token) == mobile
        assert paginated_token(token) == paged
        assert split_restore_request(token) == (token, 0)
        assert split_restore_request(token + "#2") == ((token, 2) if paged else (None, 0))
        cache = ResultCache()
        assert cache.begin(token, "txt2img")
        cache.finish(token, "txt2img", make_result())
        status, value = cache.replay(token, "txt2img", 2 if paged else None)
        assert status == "ready"
        assert len(value[0]["value"]) == (7 if paged else 31)
        assert cache.replay(token, "img2img")[1] is None
    assert public_task(prefix + ".x)") is None

def test_explicit_gallery_layout_switch_preserves_private_token():
    from modules.mobile_gallery import decode_restore_request
    token = "task(" + "a"*32 + "." + "b"*32 + ".m)"
    full_token = token.replace(".m)", ")")
    assert decode_restore_request(token + "#full") == (token, 0, "full")
    assert decode_restore_request(full_token + "#paged:2") == (full_token, 2, "paged")
    assert decode_restore_request(full_token + "#2") == (None, 0, None)
    assert decode_restore_request(token + "#paged:-1") == (None, 0, None)
    cache = ResultCache()
    assert cache.begin(token, "txt2img")
    cache.finish(token, "txt2img", make_result())
    status, result = cache.replay(token, "txt2img", None)
    assert status == "ready" and len(result[0]["value"]) == 31
    assert 'data-forge-layout="full"' in receipt(result, token, "restore", layout="full")[-1]
    status, result = cache.replay(token, "txt2img", 1)
    assert status == "ready" and len(result[0]["value"]) == 12
    assert cache.replay(token, "img2img", None)[1] is None
