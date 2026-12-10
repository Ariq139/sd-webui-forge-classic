"""Optional Chromium checks of the Forge gallery styles and native tab markup.

Run with python -m unittest discover -s tests -p test_gallery_ui_browser.py.
These fixtures deliberately do not launch Gradio or an inference model.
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
CSS = (ROOT / "style.css").read_text()


@unittest.skipIf(sync_playwright is None, "Playwright not installed")
class GalleryBrowserTests(unittest.TestCase):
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

    def page(self, width):
        page = self.browser.new_page(viewport={"width": width, "height": 844}, reduced_motion="reduce")
        self.addCleanup(page.close)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        return page

    def test_responsive_gallery_and_native_progress_style(self):
        page = self.page(390)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div class="forge-generation-progress">
              <div class="forge-progress-track"><div class="forge-progress-fill" style="width:40%"></div></div>
              <div class="forge-progress-track"><div class="forge-progress-fill" style="width:60%"></div></div>
            </div>
            <details class="forge-completed-gallery forge-completed-panel" open>
              <summary>Completed images</summary>
              <div class="forge-completed-grid"></div>
              <div class="forge-completed-image-actions forge-completed-toolbar"></div>
            </details>""")
        page.add_style_tag(content="""* {box-sizing:border-box}
            body {margin:8px;font:16px sans-serif}
            :root {--loader-color:rgb(249,115,22);--color-accent:rgb(249,115,22);
              --size-4:16px;--border-color-primary:#999;--body-text-color:#222;
              --background-fill-primary:#fff;--background-fill-secondary:#eee;
              --button-secondary-background-fill:#eee;--button-secondary-text-color:#222}
            .dark {--body-text-color:#eee;--background-fill-primary:#222;
              --background-fill-secondary:#333;--button-secondary-background-fill:#333;
              --button-secondary-text-color:#eee}
            """)
        start = CSS.index(".forge-gallery-mode")
        end = CSS.index("/* Block interaction before startup preset hydration", start)
        page.add_style_tag(content=CSS[start:end])
        page.evaluate("""() => {
            for (const action of ['Download','Save','ZIP','img2img','Inpaint','Extras']) {
                const b = document.createElement('button');
                b.className = 'forge-gallery-button'; b.textContent = action;
                document.querySelector('.forge-completed-toolbar').append(b);
            }
            for (let i=0; i<6; i++) {
                const item=document.createElement('article');
                item.innerHTML='<button class="forge-completed-preview"></button>';
                document.querySelector('.forge-completed-grid').append(item);
            }
        }""")
        for width in (320, 390, 700, 1024, 1440):
            for dark in (False, True):
                with self.subTest(width=width, dark=dark):
                    page.set_viewport_size({"width": width, "height": 844})
                    page.evaluate("dark => document.documentElement.classList.toggle('dark', dark)", dark)
                    result = page.evaluate("""() => {
                        const grid = document.querySelector('.forge-completed-grid');
                        const toolbar = document.querySelector('.forge-completed-toolbar');
                        const buttons = [...toolbar.children];
                        const tracks = [...document.querySelectorAll('.forge-progress-track')];
                        return {overflow:document.documentElement.scrollWidth > innerWidth,
                            grid:getComputedStyle(grid).gridTemplateColumns.split(' ').length,
                            cols:getComputedStyle(toolbar).gridTemplateColumns.split(' ').length,
                            widths:buttons.map(b=>b.getBoundingClientRect().width),
                            heights:buttons.map(b=>b.getBoundingClientRect().height),
                            fills:tracks.map(t=>getComputedStyle(t.firstElementChild).backgroundColor),
                            tracks:tracks.map(t=>t.getBoundingClientRect().height)};
                    }""")
                    self.assertFalse(result["overflow"])
                    self.assertEqual(result["grid"], 2 if width <= 380 else 3 if width <= 700 else 4)
                    self.assertEqual(result["cols"], 3 if width < 600 else 6)
                    self.assertLessEqual(max(result["widths"]) - min(result["widths"]), 1)
                    self.assertGreaterEqual(min(result["heights"]), 44)
                    self.assertEqual(result["fills"], ["rgb(249, 115, 22)"] * 2)
                    self.assertEqual(result["tracks"], [16, 16])

    def test_programmatic_tab_selection_and_width_changes(self):
        page = self.page(320)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div id="tabs" class="tabs"><div class="tab-wrapper">
              <div class="tab-container visually-hidden"></div>
              <div class="tab-container" role="tablist"></div>
              <div class="overflow-menu"><button>More</button></div>
            </div></div>""")
        page.add_style_tag(content="""* {box-sizing:border-box}
            body {margin:8px;font:16px sans-serif}
            .tab-wrapper {display:flex;max-width:100%;overflow:hidden;position:relative}
            .tab-container {display:flex;min-width:0;flex:1}
            .tab-container button {flex:0 0 auto;width:96px;height:40px}
            .visually-hidden {position:absolute;visibility:hidden;width:max-content}
            """)
        start = CSS.index(".tab-wrapper.forge-scroll-tabs")
        end = CSS.index("/*", CSS.index(".forge-scroll-tabs-ready > .overflow-menu", start))
        page.add_style_tag(content=CSS[start:end])
        page.evaluate("""() => {
            const measure=document.querySelector('.visually-hidden');
            const nav=document.querySelector('[role=tablist]');
            for(let i=0;i<8;i++) {
                const b=document.createElement('button');
                b.textContent='Tab '+i; measure.append(b);
                const n=b.cloneNode(true); n.setAttribute('role','tab');
                n.setAttribute('aria-selected',String(i===0)); nav.append(n);
            }
            window.gradioApp=()=>document;
        }""")
        ui = (ROOT / "javascript" / "ui.js").read_text()
        start = ui.index("const forgeTabWidths")
        marker = "document.fonts?.ready.then(forgeScheduleScrollableTabs);"
        end = ui.index(marker, start) + len(marker)
        page.add_script_tag(content=ui[start:end])
        wrapper = page.locator(".tab-wrapper")
        page.wait_for_function("document.querySelector('.tab-wrapper').classList.contains('forge-scroll-tabs-ready')")
        for width in (320, 390, 700, 1024, 1440):
            page.set_viewport_size({"width": width, "height": 844})
            self.assertEqual(page.locator('[role=tablist] > button').count(), 8)
            self.assertFalse(page.locator(".overflow-menu").is_visible())
            self.assertTrue(wrapper.evaluate("e => e.getBoundingClientRect().right <= innerWidth + 1"))
        page.set_viewport_size({"width": 320, "height": 844})
        page.evaluate("""() => {
            const buttons=document.querySelectorAll('[role=tablist] > button');
            buttons[0].setAttribute('aria-selected','false');
            buttons[7].setAttribute('aria-selected','true');
        }""")
        page.wait_for_function("""() => {
            const w=document.querySelector('.tab-wrapper').getBoundingClientRect();
            const b=document.querySelector('[aria-selected=true]').getBoundingClientRect();
            return b.left >= w.left-1 && b.right <= w.right+1;
        }""")
        self.assertGreater(wrapper.evaluate("e => e.scrollLeft"), 0)


if __name__ == "__main__":
    unittest.main()
