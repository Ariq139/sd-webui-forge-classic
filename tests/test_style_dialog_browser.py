"""Browser-only regression fixture; no generation server or GPU required."""
import os
import shutil
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(sync_playwright is None, "Playwright not installed")
class StyleDialogBrowserTests(unittest.TestCase):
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

    def fixture(self, width=390, fallback=False):
        page = self.browser.new_page(viewport={"width": width, "height": 844}, has_touch=True, is_mobile=True)
        self.addCleanup(page.close)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        page.set_content('''<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
          <div id="txt2img" style="overflow:hidden">
          <button id="txt2img_styles_edit_button" class="forge-style-dialog-trigger">Edit styles</button>
          <div id="txt2img_styles_dialog" class="gr-group popup-dialog forge-style-dialog">
            <div class="styler"><input id="style_name" role="listbox" aria-expanded="false">
            <textarea id="style_prompt" rows="6"></textarea>
            <button id="save">Save</button><button id="close" class="forge-style-dialog-close">Close</button></div>
          </div></div><button id="outside">Other control</button>''')
        page.add_style_tag(content='''* {box-sizing:border-box} body {margin:8px}
          :root {--body-background-fill:white;--body-text-color:black;--border-color-primary:#999}
          .gr-group, .styler {display:flex;flex-direction:column;overflow:hidden;gap:12px}
          button,input,textarea {font:16px sans-serif;min-height:40px}''')
        css = (ROOT / "style.css").read_text()
        start = css.index("/* Prompt style editors open locally;")
        end = css.index("\n\n", start) if "\n\n" in css[start:] else len(css)
        page.add_style_tag(content=css[start:end])
        page.evaluate('''() => {
          window.gradioApp=()=>document;
          window.onUiUpdate=fn=>window.checkMount=fn;
          window.onUiTabChange=()=>{};
          window.calls={save:0,outside:0};
          document.querySelector('#save').onclick=()=>calls.save++;
          document.querySelector('#outside').onclick=()=>calls.outside++;
          window.fetch=()=>{throw Error('Opening must not fetch');};
        }''')
        if fallback:
            page.evaluate("HTMLElement.prototype.showPopover=undefined")
        page.add_script_tag(path=ROOT / "javascript" / "styleDialogs.js")
        return page

    def test_local_open_close_reopen_preserves_live_component(self):
        for width in (320, 390, 1024):
            for fallback in (False, True):
                with self.subTest(width=width, fallback=fallback):
                    page = self.fixture(width, fallback)
                    trigger = page.locator('#txt2img_styles_edit_button')
                    dialog = page.locator('#txt2img_styles_dialog')
                    self.assertFalse(dialog.is_visible())
                    trigger.click()
                    self.assertTrue(dialog.is_visible())
                    self.assertEqual(dialog.evaluate('e=>e.parentElement.id'), 'txt2img')
                    self.assertEqual(dialog.evaluate('e=>document.activeElement===e'), True)
                    bounds=dialog.bounding_box()
                    self.assertGreaterEqual(bounds['x'], 0)
                    self.assertLessEqual(bounds['x']+bounds['width'], width+1)
                    page.locator('#style_prompt').fill('kept draft')
                    page.locator('#save').click()
                    self.assertEqual(page.evaluate('calls.save'), 1)
                    page.locator('#close').click()
                    self.assertFalse(dialog.is_visible())
                    trigger.click()
                    self.assertEqual(page.locator('#style_prompt').input_value(), 'kept draft')
                    page.keyboard.press('Escape')
                    self.assertFalse(dialog.is_visible())
                    self.assertEqual(trigger.get_attribute('aria-expanded'), 'false')

    def test_saving_selected_style_reads_current_textareas_not_stale_gradio_inputs(self):
        page = self.fixture()
        page.locator('#txt2img_styles_edit_button').click()
        page.evaluate("""() => {
            const dialog = document.getElementById('txt2img_styles_dialog');
            const positive = document.createElement('div');
            positive.id = 'txt2img_edit_style_prompt';
            positive.innerHTML = '<textarea>old positive</textarea>';
            const negative = document.createElement('div');
            negative.id = 'txt2img_edit_style_neg_prompt';
            negative.innerHTML = '<textarea>old negative</textarea>';
            dialog.querySelector('.styler').append(positive, negative);
        }""")
        page.locator('#txt2img_edit_style_prompt textarea').fill('new positive, {prompt}')
        page.locator('#txt2img_edit_style_neg_prompt textarea').fill('new negative')
        saved = page.evaluate("""() => forgeStyleSaveInputs(
            'txt2img', 'selected-style', 'old positive', 'old negative'
        )""")
        self.assertEqual(saved, ['selected-style', 'new positive, {prompt}', 'new negative'])
        self.assertTrue(page.locator('#txt2img_styles_dialog').is_visible())

        # The same helper must read from img2img and avoid cross-tab leakage.
        fallback = page.evaluate("""() => forgeStyleSaveInputs(
            'img2img', 'selected-style', 'cached positive', 'cached negative'
        )""")
        self.assertEqual(fallback, ['selected-style', 'cached positive', 'cached negative'])

    def test_outside_dismissal_and_remount(self):
        page = self.fixture()
        trigger = page.locator('#txt2img_styles_edit_button')
        dialog = page.locator('#txt2img_styles_dialog')
        trigger.click()
        page.mouse.click(1,1)
        self.assertFalse(dialog.is_visible())
        trigger.click()
        page.evaluate("""() => {
          const old=document.querySelector('#txt2img_styles_dialog');
          const next=old.cloneNode(true); next.removeAttribute('popover');
          next.removeAttribute('data-forge-style-open'); old.replaceWith(next); checkMount();
        }""")
        self.assertFalse(dialog.is_visible())
        trigger.click()
        self.assertTrue(dialog.is_visible())
        self.assertEqual(dialog.evaluate('e=>e.parentElement.id'), 'txt2img')
        # Simulate a Svelte attribute-only tab switch.
        page.evaluate("document.querySelector('#txt2img').style.display='none'")
        page.wait_for_function("!document.querySelector('#txt2img_styles_dialog').hasAttribute('data-forge-style-open')")
        page.evaluate("document.querySelector('#txt2img').style.display='' ")
        trigger.click()
        self.assertTrue(dialog.is_visible())

    def test_fixed_position_style_selection_keeps_editor_open(self):
        # Gradio's options are position:fixed and can extend beyond the
        # editor bounds. Mousedown may remove an option before click arrives.
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                page = self.fixture(fallback=fallback)
                page.locator('#txt2img_styles_edit_button').click()
                dialog = page.locator('#txt2img_styles_dialog')
                page.evaluate('''() => {
                    const dialog = document.querySelector('#txt2img_styles_dialog');
                    dialog.style.height = '230px';
                    dialog.style.maxHeight = '230px';
                    const bounds = dialog.getBoundingClientRect();
                    const option = document.createElement('button');
                    option.id = 'style_option';
                    option.setAttribute('role', 'option');
                    option.textContent = 'Selected style';
                    option.style.cssText = `position:fixed;left:${bounds.left+30}px;top:${bounds.bottom+12}px;width:160px;height:40px;z-index:3000`;
                    option.onclick = () => { calls.selected = (calls.selected || 0) + 1; };
                    dialog.querySelector('.styler').append(option);
                }''')
                bounds = dialog.bounding_box()
                option = page.locator('#style_option')
                rect = option.bounding_box()
                self.assertGreater(rect['y'], bounds['y'] + bounds['height'])
                coords = {'clientX': rect['x'] + 10, 'clientY': rect['y'] + 10}
                option.dispatch_event('pointerdown', {'pointerType': 'touch', **coords})
                option.dispatch_event('click', {'detail': 1, **coords})
                self.assertEqual(page.evaluate('calls.selected'), 1)
                self.assertTrue(dialog.is_visible())

                # Simulate selection removing its option on mousedown.
                page.evaluate('''() => {
                    const option = document.createElement('button');
                    option.id = 'removing_style_option';
                    option.addEventListener('mousedown', () => {
                        calls.selected++;
                        option.remove();
                    });
                    document.querySelector('#txt2img_styles_dialog .styler').append(option);
                }''')
                removing = page.locator('#removing_style_option')
                removing.dispatch_event('pointerdown', {'pointerType': 'touch', **coords})
                removing.dispatch_event('mousedown')
                page.locator('#outside').dispatch_event('click', {'detail': 1, **coords})
                self.assertEqual(page.evaluate('calls.selected'), 2)
                self.assertEqual(page.evaluate('calls.outside'), 0)
                self.assertTrue(dialog.is_visible())

                page.locator('#outside').dispatch_event('pointerdown', {'pointerType': 'touch'})
                page.locator('#outside').dispatch_event('click', {'detail': 1})
                self.assertFalse(dialog.is_visible())
                self.assertEqual(page.evaluate('calls.outside'), 0)

    def test_missing_dialog_reports_retry(self):
        page = self.fixture()
        page.evaluate("window.removedDialog=document.querySelector('#txt2img_styles_dialog'); removedDialog.remove()")
        page.locator('#txt2img_styles_edit_button').click()
        self.assertTrue(page.locator('.forge-style-dialog-status').is_visible())
        page.evaluate("document.querySelector('#txt2img').append(removedDialog)")
        page.locator('#txt2img_styles_edit_button').click()
        self.assertTrue(page.locator('#txt2img_styles_dialog').is_visible())
        self.assertEqual(page.locator('.forge-style-dialog-status').count(), 0)


if __name__ == '__main__':
    unittest.main()
