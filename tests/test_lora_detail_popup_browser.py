"""Browser-only regression: LoRA metadata editor must display and load its data."""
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
class LoraDetailPopupBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        binary = os.environ.get("FORGE_TEST_CHROMIUM") or shutil.which("chromium") or shutil.which("google-chrome")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=binary, args=["--no-sandbox"])
        except Exception as exc:
            cls.playwright.stop()
            raise unittest.SkipTest(f"Chromium unavailable: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def test_hidden_lora_editor_is_visible_above_popup_overlay(self):
        css = (ROOT / "style.css").read_text()
        css = css[css.index("/* fullscreen popup"):css.index("/* fullpage image viewer")]
        js = (ROOT / "javascript" / "extraNetworks.js").read_text()
        popup_js = js[js.index("let globalPopup = null;"):js.index("function extraNetworksFlattenMetadata")]
        edit_js = js[js.index("let extraPageUserMetadataEditors = {};"):js.index("function extraNetworksRefreshSingleCard")]

        for width in (390, 1280):
            with self.subTest(width=width):
                page = self.browser.new_page(viewport={"width": width, "height": 844})
                self.addCleanup(page.close)
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                self.addCleanup(lambda errors=errors: self.assertFalse(errors, errors))
                page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
                <div class="card" data-name="sample">
                    <button id="edit-card">Edit LoRA details</button>
                </div>
                <main id="gradio-root">
                    <div id="txt2img_lora_edit_user_metadata" class="gr-group edit-user-metadata hide">
                        <div class="styler"><h2>LoRA metadata editor</h2>
                            <div id="txt2img_lora_edit_user_metadata_name"><textarea></textarea></div>
                            <div id="txt2img_lora_edit_user_metadata_button" class="gr-button hide">
                                <button type="button">Edit</button>
                            </div>
                            <p id="loaded-settings">Waiting for LoRA settings</p>
                            <input value="notes">
                        </div>
                    </div>
                </main>""")
                # Gradio 5's Group.svelte class:hide rule hides the root.
                page.add_style_tag(content="div.gr-group.hide, div.gr-button.hide { display:none; } :root {--body-background-fill:#fff;}")
                page.add_style_tag(content=css)
                page.evaluate("""() => {
                    window.gradioApp = () => document;
                    window.gradioCommittedName = '';
                    window.updateInput = el => {
                        el.dispatchEvent(new Event('input', {bubbles:true}));
                        // Gradio/Svelte may commit the textbox binding in a microtask.
                        queueMicrotask(() => { window.gradioCommittedName = el.value; });
                    };
                    window.loaded = 0;
                    document.querySelector('#txt2img_lora_edit_user_metadata_button button').onclick = () => {
                        loaded++;
                        document.getElementById('loaded-settings').textContent =
                            'Settings for ' + window.gradioCommittedName;
                    };
                }""")
                page.add_script_tag(content=popup_js + edit_js)
                self.assertFalse(page.locator("#txt2img_lora_edit_user_metadata").is_visible())
                page.evaluate("""() => extraNetworksEditUserMetadata({
                    currentTarget: document.getElementById('edit-card'),
                    stopPropagation() {}
                }, 'txt2img', 'lora')""")

                editor = page.locator("#txt2img_lora_edit_user_metadata")
                self.assertTrue(editor.is_visible())
                self.assertTrue(page.locator(".global-popup").is_visible())
                rect = editor.bounding_box()
                self.assertGreaterEqual(rect["x"], 0)
                self.assertLessEqual(rect["x"] + rect["width"], width + 1)
                page.wait_for_function("window.loaded === 1")
                self.assertEqual(page.locator("#loaded-settings").inner_text(), "Settings for sample")
                self.assertEqual(page.locator("#txt2img_lora_edit_user_metadata_name textarea").input_value(), "sample")
                self.assertEqual(editor.evaluate("el => el.parentElement.className"), "global-popup-inner")
                page.evaluate("closePopup()")
                self.assertFalse(editor.is_visible())
                page.evaluate("""() => extraNetworksEditUserMetadata({
                    currentTarget: document.getElementById('edit-card'),
                    stopPropagation() {}
                }, 'txt2img', 'lora')""")
                self.assertTrue(editor.is_visible())
                page.wait_for_function("window.loaded === 2")
                self.assertEqual(page.locator("#loaded-settings").inner_text(), "Settings for sample")


if __name__ == "__main__":
    unittest.main()
