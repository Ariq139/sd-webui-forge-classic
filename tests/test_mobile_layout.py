"""Optional Chromium fixture tests; no model, GPU, or running Forge needed.

Run with: python -m unittest discover -s tests -p test_mobile_layout.py -v
Install Playwright and Chromium (or set FORGE_TEST_CHROMIUM to a browser path).
The fixture models the Gradio rows, galleries and job controls; it is not a
substitute for testing the complete WebUI in mobile Safari and Chrome.
"""
import os
import shutil
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]

BASE_CSS = """
* { box-sizing: border-box; }
body { margin: 8px; font: 16px sans-serif; }
gradio-app { display: block; }
.hidden, [hidden] { display: none !important; }
.row, .resize-handle-row, #quicksettings { display: flex; gap: 8px; }
.column { display: flex; flex-direction: column; min-width: 0; }
.row > *, #quicksettings > div { min-width: 0; }
button { cursor: pointer; }
.resize-handle { width: 16px; min-width: 16px; cursor: col-resize; }
body.resizing * { pointer-events: none !important; }
body.resizing .resize-handle { pointer-events: initial !important; }
#context-menu { position: absolute; z-index: 9999; width: 200px; background: white; border: 2px solid black; }
.context-menu-items { list-style: none; margin: 0; padding: 0; }
#lightboxModal { display: none; position: fixed; inset: 0; z-index: 1001; overflow: auto; flex-direction: column; background: black; }
.modalControls { display: flex; position: absolute; top: 0; left: 0; right: 0; z-index: 1; }
.modalControls .cursor { color: white; cursor: pointer; }
.modalPrev, .modalNext { position: absolute; top: 50%; color: white; cursor: pointer; }
.modalNext { right: 0; }
#lightboxModal > img { margin: auto; width: auto; }
#lightboxModal > img.modalImageFullscreen { width: 100%; height: 100%; object-fit: contain; min-height: 0; }
.gradio-gallery img { width: 48px; height: 48px; }
#txt2img_results { min-height: 420px; }
@media (max-width: 768px) {
 #quicksettings { flex-wrap: wrap; }
 #quicksettings > div { flex: 1 1 18rem; }
}
"""

HTML = """<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
<gradio-app>
<div id="quicksettings"><div id="forge_ui_preset">Preset</div><div id="setting_sd_model_checkpoint">Checkpoint</div><div id="forge_ui_dtype">Dtype</div><div id="forge_vram_mode">VRAM</div></div>
<div id="tabs"><div class="tab-wrapper"><div class="tab-container" role="tablist">
<button data-tab-id="txt2img" role="tab" aria-selected="true">txt2img</button><button data-tab-id="ideogram" role="tab" aria-selected="false">Ideogram</button></div>
<div id="tab_txt2img" class="tabitem">
<div class="column"><div class="generate-box" id="txt2img_generate_box"><button id="txt2img_generate"><span>Generate</span></button><button id="txt2img_interrupt" style="display:none">Interrupt</button><button id="txt2img_interrupting" style="display:none">Interrupting</button></div></div>
<div class="resize-handle-row" id="split"><div style="flex-grow:1;min-width:320px;height:100px">Controls</div><div style="flex-grow:1;min-width:320px;height:100px">Output</div></div>
<div class="resize-handle-row" id="split2"><div style="flex-grow:1;min-width:320px;height:100px">Other</div><div style="flex-grow:1;min-width:320px;height:100px">Other output</div></div>
<div class="resize-handle-row" id="hidden" style="display:none"><div>Hidden</div><div>Hidden</div></div>
<div style="height:700px"></div><div id="txt2img_results"><div class="gradio-gallery" id="txt2img_gallery"><div class="thumbnails"></div></div><div class="gradio-gallery" id="extra_gallery"><div class="thumbnails"></div></div></div></div>
<div id="tab_ideogram" class="tabitem" style="display:none"><div class="row forge-native-split" id="native_split"><div class="column" style="flex:2;min-width:320px"><div class="row forge-native-fields"><div style="min-width:160px">Width</div><div style="min-width:160px">Height</div><div style="min-width:160px">Steps</div></div></div><div class="column" style="flex:2;min-width:320px"><div class="gradio-gallery" id="ideogram_gallery"><div class="thumbnails"></div></div></div></div></div>
</div></div></gradio-app>"""

BOOTSTRAP = """
window.after = [];
function gradioApp() { const app = document.querySelector('gradio-app'); app.getElementById = id => document.getElementById(id); return app; }
function onUiLoaded(fn) { fn(); }
function onAfterUiUpdate(fn) { after.push(fn); }
function getUIOption(name, fallback) { return fallback; }
let uiCurrentTab = document.querySelector('[role=tab]');
window.calls = {generate:0, repeat:0, cancel:0, escape:0};
document.getElementById('txt2img_generate').onclick = () => calls.generate++;
document.addEventListener('keydown', e => {if(e.key === 'Escape') calls.escape++;});
for (const [name, colors] of [['txt2img_gallery',['red','blue']],['extra_gallery',['green','black']],['ideogram_gallery',['orange','purple']]]) {
    const gallery = document.getElementById(name);
    for (const color of colors) {
        const button = document.createElement('button');
        button.className = 'thumbnail-item thumbnail-small';
        button.dataset.color = color;
        const img = document.createElement('img');
        img.src = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="' + color + '"/></svg>');
        button.append(img); gallery.querySelector('.thumbnails').append(button);
        button.onclick = () => { gallery.querySelectorAll('.thumbnail-item').forEach(b => b.classList.toggle('selected', b === button)); };
    }
    gallery.querySelector('.thumbnail-item').classList.add('selected');
}
"""


@unittest.skipIf(sync_playwright is None, "Playwright not installed")
class MobileLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pw = sync_playwright().start()
        binary = os.environ.get("FORGE_TEST_CHROMIUM") or shutil.which("chromium") or shutil.which("google-chrome")
        try:
            cls.browser = cls.pw.chromium.launch(executable_path=binary, args=["--no-sandbox"])
        except Exception as exc:
            cls.pw.stop()
            raise unittest.SkipTest(f"Chromium unavailable: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()

    def page(self, width=390, height=844, touch=False):
        context = self.browser.new_context(viewport={"width": width, "height": height}, has_touch=touch, is_mobile=touch, reduced_motion="reduce")
        self.addCleanup(context.close)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        page.set_content(HTML)
        page.add_style_tag(content=BASE_CSS)
        css = (ROOT / "style.css").read_text()
        page.add_style_tag(content=css[css.index("/* Responsive interaction layer."):])
        page.add_script_tag(content=BOOTSTRAP)
        js = ROOT / "javascript"
        page.add_script_tag(path=js / "resizeHandle.js")
        context_source = (js / "contextMenus.js").read_text().split("let regen_txt2img", 1)[0]
        page.add_script_tag(content=context_source)
        ui = (js / "ui.js").read_text()
        start = ui.index("function active_gallery()")
        end = ui.find("function extract_image_from_gallery(", start)
        page.add_script_tag(content=ui[start:end if end != -1 else len(ui)])
        page.add_script_tag(path=js / "imageviewer.js")
        page.evaluate("""() => {
            appendContextMenuOption('#txt2img_generate', 'Generate forever', () => calls.repeat++);
            appendContextMenuOption('#txt2img_generate', 'Cancel generate forever', () => calls.cancel++);
            appendContextMenuOption('#txt2img_interrupting', 'Cancel generate forever', () => calls.cancel++);
            addContextMenuEventListener();
            setupAllResizeHandles();
        }""")
        return page

    def test_phone_widths_and_native_layout(self):
        page = self.page()
        for width in (320, 390, 768, 1024, 1440):
            with self.subTest(width=width):
                page.set_viewport_size({"width": width, "height": 844})
                page.wait_for_function("w => document.querySelector('#split').classList.contains('forge-split-narrow') === (w <= 768)", arg=width)
                self.assertEqual(page.locator('#split .resize-handle').is_visible(), width > 768)
                self.assertEqual(page.locator('#txt2img_mobile_actions').is_visible(), width <= 768)
                self.assertFalse(page.locator('#hidden').is_visible())
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        page.set_viewport_size({"width": 320, "height": 640})
        page.evaluate("document.getElementById('tab_txt2img').style.display='none'; document.getElementById('tab_ideogram').style.display='block';")
        self.assertEqual(page.locator('#native_split').evaluate("el => getComputedStyle(el).flexDirection"), 'column')
        self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))

    def test_independent_resize_and_rotation(self):
        page = self.page(width=1200)
        handle = page.locator('#split .resize-handle')
        other = page.locator('#split2 > div').first
        other_width = other.evaluate('el => el.offsetWidth')
        before = handle.get_attribute('aria-valuenow')
        bounds = handle.bounding_box()
        page.mouse.move(bounds['x'] + 8, bounds['y'] + 30)
        page.mouse.down()
        page.mouse.move(bounds['x'] + 108, bounds['y'] + 30)
        page.mouse.up()
        after = int(handle.get_attribute('aria-valuenow'))
        self.assertGreater(after, int(before))
        self.assertEqual(other.evaluate('el => el.offsetWidth'), other_width)
        self.assertFalse(page.evaluate("document.body.classList.contains('resizing')"))
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function("!document.querySelector('#split .resize-handle').getClientRects().length")
        page.set_viewport_size({"width": 1200, "height": 844})
        page.wait_for_function("document.querySelector('#split .resize-handle').getClientRects().length > 0")
        self.assertAlmostEqual(int(handle.get_attribute('aria-valuenow')), after, delta=2)
        handle.focus()
        handle.press('Home')
        self.assertAlmostEqual(int(handle.get_attribute('aria-valuenow')), int(before), delta=2)
        page.locator('#split').evaluate("el => el.style.width='500px'")
        page.wait_for_function("document.querySelector('#split').classList.contains('forge-split-narrow')")
        self.assertTrue(page.locator('#split2 .resize-handle').is_visible())

    def test_menu_touch_and_job_state(self):
        page = self.page(touch=True)
        more = page.get_by_role('button', name='More generation actions')
        more.tap()
        menu = page.locator('#context-menu')
        self.assertTrue(menu.is_visible())
        rect = menu.bounding_box()
        self.assertGreaterEqual(rect['x'], 0)
        self.assertLessEqual(rect['x'] + rect['width'], 390)
        self.assertLessEqual(rect['y'] + rect['height'], 844)
        self.assertEqual(page.evaluate('calls.generate'), 0)
        menu.get_by_role('button', name='Generate forever', exact=True).tap()
        self.assertEqual(page.evaluate('calls.repeat'), 1)
        self.assertFalse(menu.is_visible())
        page.locator('#txt2img_interrupting').evaluate("el => el.style.display='block'")
        more.tap()
        self.assertEqual(menu.get_by_role('button').count(), 1)
        self.assertEqual(menu.get_by_role('button').inner_text(), 'Cancel generate forever')
        page.keyboard.press('Escape')
        self.assertEqual(page.evaluate('calls.escape'), 0)
        self.assertFalse(menu.is_visible())
        self.assertEqual(more.get_attribute('aria-expanded'), 'false')
        page.evaluate('addContextMenuEventListener(); addContextMenuEventListener()')
        self.assertEqual(more.count(), 1)
        page.get_by_role('button', name='View results').tap()
        page.wait_for_function("window.scrollY > 100")
        page.locator('#txt2img_generate_box').evaluate("el => el.style.display='none'")
        self.assertFalse(more.is_visible())

    def test_desktop_right_click_child(self):
        page = self.page(width=1200)
        self.assertFalse(page.locator('#txt2img_mobile_actions').is_visible())
        page.locator('#txt2img_generate span').click(button='right')
        self.assertTrue(page.locator('#context-menu').is_visible())
        self.assertEqual(page.evaluate('calls.generate'), 0)

    def test_gallery_swipe_scoped_and_escape(self):
        page = self.page(touch=True)
        page.evaluate("""() => {
            const source = document.querySelector('#extra_gallery img');
            modalZoomSet(document.getElementById('modalImage'), true);
            showModal({target:source, stopPropagation(){}});
        }""")
        modal = page.locator('#lightboxModal')
        self.assertTrue(modal.is_visible())
        page.evaluate("""() => {
            const target = document.getElementById('modalImage');
            const first = new Touch({identifier:1,target,clientX:250,clientY:300});
            const last = new Touch({identifier:1,target,clientX:110,clientY:310});
            target.dispatchEvent(new TouchEvent('touchstart',{touches:[first]}));
            target.dispatchEvent(new TouchEvent('touchend',{touches:[],changedTouches:[last]}));
        }""")
        self.assertEqual(page.locator('#extra_gallery .selected').get_attribute('data-color'), 'black')
        self.assertEqual(page.locator('#txt2img_gallery .selected').get_attribute('data-color'), 'red')
        page.evaluate("document.getElementById('modalImage').dispatchEvent(new PointerEvent('click',{pointerType:'touch',bubbles:true}))")
        self.assertTrue(modal.is_visible())
        page.keyboard.press('Escape')
        self.assertFalse(modal.is_visible())
        self.assertEqual(page.evaluate('calls.escape'), 0)
        page.evaluate("""() => {
            document.getElementById('tab_txt2img').style.display='none';
            document.getElementById('tab_ideogram').style.display='block';
            document.querySelector('[data-tab-id=txt2img]').setAttribute('aria-selected','false');
            document.querySelector('[data-tab-id=ideogram]').setAttribute('aria-selected','true');
            showModal({target:document.querySelector('#ideogram_gallery img'), stopPropagation(){}});
        }""")
        self.assertEqual(page.evaluate('active_gallery().id'), 'ideogram_gallery')
        self.assertFalse(page.locator('#modal_save').is_visible())


if __name__ == '__main__':
    unittest.main()
