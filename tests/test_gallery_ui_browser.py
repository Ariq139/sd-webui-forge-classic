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

    def test_gallery_select_index_precedes_gradio_selected_class_update(self):
        page = self.page(390)
        page.set_content("""<!doctype html>
            <div id="tabs"><div class="tab-wrapper"><div class="tab-container">
                <button role="tab" aria-selected="true" data-tab-id="txt2img"></button>
            </div></div></div>
            <div id="txt2img_gallery" class="gradio-gallery">
                <button id="first" class="thumbnail-item thumbnail-small selected">First</button>
                <button id="second" class="thumbnail-item thumbnail-small">Second</button>
            </div><button id="outside">Outside</button>""")
        page.evaluate("window.gradioApp = () => document")
        js = (ROOT / "javascript" / "ui.js").read_text()
        part = js[js.index("function active_gallery()"):js.index("function gallery_container_buttons(")]
        page.add_script_tag(content=part)

        # The capture listener sees the newly clicked item before Gradio
        # updates .selected; a second read cannot reuse the stale click.
        page.locator("#second").click()
        self.assertEqual(page.evaluate("forgeGalleryEventSelectionIndex()"), 1)
        self.assertEqual(page.evaluate("forgeGalleryEventSelectionIndex()"), 0)
        page.locator("#second").click()
        page.locator("#outside").click()
        self.assertEqual(page.evaluate("forgeGalleryEventSelectionIndex()"), 0)

    def test_responsive_gallery_and_native_progress_style(self):
        page = self.page(390)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div class="forge-generation-progress">
              <div class="forge-progress-track progressDiv"><div class="forge-progress-fill progress" style="width:40%"></div><span class="forge-progress-label">Batch 1 · 40%</span></div>
              <div class="forge-progress-track progressDiv"><div class="forge-progress-fill progress" style="width:60%"></div><span class="forge-progress-label">Overall · 60%</span></div>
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
        page.add_style_tag(content=CSS[CSS.index(".progressDiv {"):CSS.index(".livePreview {")])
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
                            backgrounds:tracks.map(t=>getComputedStyle(t).backgroundColor),
                            radii:tracks.map(t=>getComputedStyle(t).borderRadius),
                            tracks:tracks.map(t=>t.getBoundingClientRect().height)};
                    }""")
                    self.assertFalse(result["overflow"])
                    self.assertEqual(result["grid"], 2 if width <= 380 else 3 if width <= 700 else 4)
                    self.assertEqual(result["cols"], 3 if width < 600 else 6)
                    self.assertLessEqual(max(result["widths"]) - min(result["widths"]), 1)
                    self.assertGreaterEqual(min(result["heights"]), 44)
                    self.assertEqual(result["fills"], ["rgb(0, 96, 223)"] * 2)
                    self.assertEqual(result["backgrounds"], ["rgb(66, 76, 91)" if dark else "rgb(180, 192, 204)"] * 2)
                    self.assertEqual(result["radii"], ["3px"] * 2)
                    self.assertEqual(result["tracks"], [20, 20])

    def test_programmatic_tab_selection_and_width_changes(self):
        page = self.page(320)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div id="txt2img_extra_tabs" class="tabs extra-networks"><div class="tab-wrapper">
              <div class="tab-container visually-hidden"></div>
              <div class="tab-container" role="tablist"></div>
              <div class="overflow-menu"><button>More</button></div>
            </div><div class="extra-networks-controls-div"><input type="search"></div></div>""")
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
                n.setAttribute('aria-selected',String(i===0));
                if (i < 2) nav.append(n);
            }
            // Simulate Gradio 5.29's measured-width overflow recalculation,
            // not a pre-populated native tab strip.
            window.addEventListener('resize', () => {
                const width=nav.getBoundingClientRect().width;
                const offset=nav.getBoundingClientRect().left;
                const count=[...measure.children].filter(b => b.getBoundingClientRect().right-offset < width).length;
                if (nav.children.length === count) return;
                nav.replaceChildren(...[...measure.children].slice(0,count).map((b,i) => {
                    const n=b.cloneNode(true); n.setAttribute('role','tab');
                    n.setAttribute('aria-selected',String(i===0)); return n;
                }));
            });
            window.gradioApp=()=>document;
            window.onUiUpdate=fn=>new MutationObserver(fn).observe(document.body,{childList:true,subtree:true});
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
            page.wait_for_function("document.querySelector('[role=tablist]').children.length === 8")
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


    def test_startup_notice_tracks_readiness_and_failure(self):
        page = self.page(320)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div id="forge_startup_notice"><div class="forge-startup-notice" data-forge-startup-stage="scripts">
              <span class="forge-startup-spinner" aria-hidden="true"></span>
              <span class="forge-startup-message" role="status">Initializing WebUI… Loading interface scripts.</span>
              <button class="forge-startup-retry" hidden>Retry connection</button>
            </div></div><div id="forge_preset_hydrated"></div>""")
        page.add_style_tag(content=CSS)
        page.evaluate("""() => {
            window.gradioApp=()=>document;
            window.get_uiCurrentTabContent=()=>({id:window.activeTab || "tab_txt2img"});
            window.forgeWorkspaceDraftReady=()=>window.draftReady;
            window.forgePresetStartup={failed:false};
            window.draftReady=false;
        }""")
        source = (ROOT / "javascript" / "ui.js").read_text()
        start = source.index("let recoveryOptionsReady = false;")
        end = source.index("function restoreProgressAfterPageResume", start)
        page.add_script_tag(content=source[start:end])
        notice = page.locator("#forge_startup_notice")
        message = notice.locator(".forge-startup-message")
        retry = notice.locator(".forge-startup-retry")
        self.assertTrue(notice.is_visible())
        self.assertFalse(retry.is_visible())
        page.evaluate("forgeSyncStartupIndicator(); recoveryScriptsReady=true; forgeSyncStartupIndicator()")
        self.assertIn("Preparing preset", message.inner_text())
        page.evaluate("forgePresetStartup.failed=true; forgeSyncStartupIndicator()")
        self.assertIn("initialization failed", message.inner_text())
        self.assertTrue(retry.is_visible())
        self.assertFalse(notice.locator(".forge-startup-spinner").is_visible())
        page.evaluate("""() => {
            forgePresetStartup.failed=false;
            document.querySelector("#forge_preset_hydrated").innerHTML='<span data-forge-preset-ready="1"></span>';
            forgeSyncStartupIndicator();
        }""")
        self.assertIn("Loading settings", message.inner_text())
        page.evaluate("recoveryOptionsReady=true; forgeSyncStartupIndicator()")
        self.assertIn("Restoring saved", message.inner_text())
        self.assertFalse(retry.is_visible())
        self.assertFalse(page.evaluate("document.documentElement.scrollWidth > innerWidth"))
        page.evaluate("activeTab='tab_extras'; forgeSyncStartupIndicator()")
        self.assertFalse(notice.is_visible())
        page.evaluate("activeTab='tab_txt2img'; forgeSyncStartupIndicator()")
        self.assertTrue(notice.is_visible())
        page.evaluate("draftReady=true; forgeSyncStartupIndicator()")
        self.assertFalse(notice.is_visible())
        page.evaluate("document.querySelector('#forge_preset_hydrated').replaceChildren(); forgeSyncStartupIndicator()")
        self.assertTrue(notice.is_visible())
        self.assertIn("Preparing preset", message.inner_text())

    def test_workspace_chooser_after_gallery_panel(self):
        page = self.page(390)
        page.set_content("""<div id="txt2img_results"><div id="txt2img_results_panel">
            <div id="txt2img_gallery_container"></div><div class="forge-completed-panel"></div>
            <div id="image_buttons_txt2img"></div></div></div>""")
        page.evaluate("""() => {
            window.gradioApp=()=>document;
            window.forgeWorkspaceStore=()=>({id:'123456789',recent:()=>[]});
            window.forgeWorkspaceEnabled=()=>true;
        }""")
        source = (ROOT / "javascript" / "workspaceRecovery.js").read_text()
        start = source.index("function forgeRenderWorkspaceChooser(")
        end = source.index('if (typeof window !== "undefined")', start)
        page.add_script_tag(content=source[start:end])
        page.evaluate("forgeRenderWorkspaceChooser()")
        self.assertTrue(page.locator("#txt2img_results_panel + #forge_workspace_chooser").count())
        page.evaluate("forgeRenderWorkspaceChooser(true)")
        self.assertEqual(page.locator("#forge_workspace_chooser").count(), 1)
        self.assertTrue(page.locator("#txt2img_results_panel + #forge_workspace_chooser").count())


    def test_lora_compact_rows_on_mobile(self):
        page = self.page(390)
        page.set_content("""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
            <div id="txt2img_lora_pane" class="extra-network-pane">
              <div class="extra-network-cards extra-network-cards-simple">
                <div class="card extra-network-simple-card"><div class="button-row">
                  <span class="card-button">i</span><span class="card-button">e</span><span class="card-button">c</span>
                </div><div class="actions"><span class="name">Short LoRA name</span></div></div>
              </div>
            </div>""")
        page.add_style_tag(content=CSS)
        for width in (320, 390, 700, 1024):
            page.set_viewport_size({"width": width, "height": 844})
            result = page.evaluate("""() => {
                const card=document.querySelector('.extra-network-simple-card');
                const pane=document.querySelector('#txt2img_lora_pane');
                return {row:getComputedStyle(card).flexDirection,
                    cardHeight:card.getBoundingClientRect().height,
                    paneHeight:pane.getBoundingClientRect().height,
                    overflow:document.documentElement.scrollWidth > innerWidth};
            }""")
            self.assertEqual(result["row"], "row")
            self.assertLess(result["cardHeight"], 75)
            self.assertLess(result["paneHeight"], 52 * 16)
            self.assertFalse(result["overflow"])


    def test_primary_and_secondary_share_image_and_parameters(self):
        page = self.page(390)
        page.set_content("""<div id="txt2img_results_panel">
            <div id="txt2img_gallery_container"><div id="txt2img_gallery">Old result</div></div>
            <div id="html_log_txt2img"></div>
            <div id="html_info_txt2img">Old prompt</div>
            <div class="image-buttons"><button>Old save</button></div></div>""")
        page.add_style_tag(content=CSS)
        page.add_script_tag(content=(ROOT / "javascript" / "completedGallery.js").read_text())
        ui = (ROOT / "javascript" / "ui.js").read_text()
        page.add_script_tag(content=ui[ui.index("function forgeNativeGalleryDelivered("):ui.index("function completedGallery(tab)")])
        page.evaluate("""() => {
            window.liveWanted=true;
            window.secondaryWanted=true;
            window.gradioApp=()=>document;
            window.generationRecovery={txt2img:{record:{token:"a",serverDone:false,delivered:false},lastReceipt:null,restoring:false}};
            window.gallery=new ForgeCompletedGallery("txt2img",{
                primary:()=>liveWanted,nativeDelivered:forgeNativeGalleryDelivered,
                secondary:()=>secondaryWanted,enabled:()=>true,
                visible:()=>true,anchor:()=>document.querySelector("#txt2img_gallery_container")});
            gallery.pump=()=>{};
            gallery.setTask("a");
            const entries=[{id:1,ordinal:1,available:true,infotext:"Prompt A",seed:"1",width:64,height:64},
                {id:2,ordinal:2,available:true,infotext:"Prompt B",seed:"2",width:64,height:64}];
            const summary={revision:2,attempt:1,completed:2,expected:3,retained:2,finished:false,page:0,pages:1,entries};
            gallery.state.accept("a",-1,summary);
            gallery.reconcile();
            for (const card of gallery.cards.values()) {
                card.url="data:image/svg+xml,"+encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="'+(card.entry.id===1?'red':'blue')+'"/></svg>');
                card.image.src=card.url;
            }
            gallery.updateSelection();
        }""")
        primary = page.locator(".forge-primary-live-gallery")
        self.assertEqual(primary.count(), 1)
        self.assertEqual(primary.locator("pre").inner_text(), "Prompt B")
        self.assertFalse(page.locator("#txt2img_gallery").is_visible())
        self.assertFalse(page.locator("#html_info_txt2img").is_visible())
        self.assertEqual(primary.locator(".forge-primary-live-image img").get_attribute("src"),
                         page.locator("details.forge-completed-panel .forge-completed-preview").nth(1).locator("img").get_attribute("src"))
        primary.locator(".forge-primary-live-thumbnails button").first.click()
        self.assertEqual(primary.locator("pre").inner_text(), "Prompt A")
        self.assertEqual(page.locator("details.forge-completed-panel pre").inner_text(), "Prompt A")
        page.evaluate("secondaryWanted=false; gallery.reconcile()")
        self.assertTrue(primary.is_visible())
        self.assertFalse(page.locator("details.forge-completed-panel").is_visible())
        second = page.locator("details.forge-completed-panel")
        page.evaluate("""() => {
            secondaryWanted=true;
            generationRecovery.txt2img.record.serverDone=true;
            gallery.state.observe({...gallery.state.summary, revision:3, finished:true});
            gallery.reconcile();
        }""")
        self.assertTrue(second.evaluate("(el) => el.open"))
        # A partial/stale receipt must not hide retained completed images.
        page.evaluate("""() => {
            const c=generationRecovery.txt2img;
            const mark=document.createElement("span");
            mark.setAttribute("data-forge-result","partial:a:1");
            document.querySelector("#html_log_txt2img").append(mark);
            c.lastReceipt="partial:a:1";
            c.record.terminal=true;
            gallery.reconcile();
        }""")
        self.assertTrue(second.evaluate("(el) => el.open"))
        # Even a normal receipt is insufficient if the gallery is empty.
        page.evaluate("""() => {
            const c=generationRecovery.txt2img;
            Object.assign(c.record,{delivered:true,terminal:false,recover:false});
            c.lastReceipt="normal:a:2";
            document.querySelector("[data-forge-result]").setAttribute("data-forge-result",c.lastReceipt);
            gallery.reconcile();
        }""")
        self.assertTrue(second.evaluate("(el) => el.open"))
        page.evaluate("""() => {
            document.querySelector("#txt2img_gallery").innerHTML='<img data-testid="detailed-image" alt="New result">';
            liveWanted=false;
            gallery.reconcile();
        }""")
        self.assertEqual(primary.count(), 0)
        self.assertTrue(page.locator("#txt2img_gallery").is_visible())
        self.assertTrue(page.locator("#html_info_txt2img").is_visible())
        self.assertFalse(second.evaluate("(el) => el.open"))
        second.locator(":scope > summary").click()
        page.evaluate("gallery.reconcile(); gallery.reconcile()")
        self.assertTrue(second.evaluate("(el) => el.open"))
        page.evaluate("""() => {
            generationRecovery.txt2img.record={token:"b",delivered:false,serverDone:false};
            gallery.setTask("b");
            gallery.state.accept("b",-1,{revision:1,attempt:1,completed:0,expected:2,retained:0,finished:false,page:0,pages:1,entries:[]});
            gallery.reconcile();
        }""")
        self.assertTrue(second.evaluate("(el) => el.open"))


if __name__ == "__main__":
    unittest.main()
