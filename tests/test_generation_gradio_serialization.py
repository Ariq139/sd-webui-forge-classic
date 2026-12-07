"""Exercise real Gradio postprocessing without launching a model or a server."""
import asyncio
import os

import pytest
from PIL import Image

from modules.ui_result_recovery import ResultCache, receipt


def test_saved_gallery_and_partial_log_serialize(tmp_path):
    gr = pytest.importorskip("gradio")
    if not hasattr(gr, "Blocks"):
        pytest.skip("Gradio Blocks required")

    with gr.Blocks() as demo:
        button = gr.Button()
        outputs = [gr.Gallery(), gr.Video(visible=False), gr.Textbox(), gr.HTML(), gr.HTML()]
        button.click(lambda: None, outputs=outputs)
    fn = demo.fns[0]

    images = []
    for i in range(160):
        path = tmp_path / f"{i}.png"
        image = Image.new("RGB", (64, 64), (i, 0, 0))
        image.save(path)
        image.already_saved_as = str(path)
        images.append(image)

    token = "task(" + "1" * 32 + "." + "2" * 32 + ")"
    log = "<div class='performance'><p>Time taken: 10 min.</p></div>"
    result = (gr.update(value=images, visible=True), gr.update(value=None, visible=False), "metadata", "info", log)
    cache = ResultCache(budget=256 * 1024)
    assert cache.begin(token, "txt2img")
    cache.finish(token, "txt2img", result)
    status, recovered = cache.replay(token, "txt2img")
    assert status == "ready"

    async def serialize(value):
        return await demo.postprocess_data(fn, value, None)

    normal = asyncio.run(serialize(receipt(recovered, token, "restore")))
    assert len(normal[0]["value"]) == 160
    assert normal[2] == "metadata" and "Time taken:" in normal[4]
    assert "data-forge-result" in normal[4]
    # A disappearing saved file must not cause the other four outputs to be
    # overwritten by an incomplete recovery. The statistics remain renderable.
    os.unlink(images[-1].already_saved_as)
    status, partial = cache.replay(token, "txt2img")
    assert status == "partial"
    serialized = asyncio.run(serialize(receipt(partial, token, "partial")))
    assert all(item.get("__type__") == "update" and "value" not in item for item in serialized[:4])
    assert "10 min." in serialized[4] and "displayed images may be older" in serialized[4]


def test_mobile_gallery_postprocessing_sends_only_requested_page(tmp_path):
    import json
    from modules.mobile_gallery import page_result
    gr = pytest.importorskip("gradio")
    if not hasattr(gr, "Blocks"):
        pytest.skip("Gradio Blocks required")
    with gr.Blocks() as demo:
        button = gr.Button()
        outputs = [gr.Gallery(), gr.Video(visible=False), gr.Textbox(), gr.HTML(), gr.HTML()]
        button.click(lambda: None, outputs=outputs)
    images = [Image.new("RGB", (32, 32), (i, 0, 0)) for i in range(30)]
    data = dict(gallery_kinds=["image"] * 30, infotexts=[str(i) for i in range(30)],
                all_prompts=[""] * 30, all_negative_prompts=[""] * 30,
                all_seeds=list(range(30)), all_subseeds=list(range(30)))
    original = (gr.update(value=images, visible=True), gr.update(value=None, visible=False), json.dumps(data), "info", "log")
    page, info = page_result(original, 1)
    token = "task(" + "1" * 32 + "." + "2" * 32 + ".m)"
    serialized = asyncio.run(demo.postprocess_data(demo.fns[0], receipt(page, token, "restore", info), None))
    assert len(serialized[0]["value"]) == 12
    assert json.loads(serialized[2])["all_seeds"] == list(range(12, 24))
    assert 'data-forge-page="1"' in serialized[4]
