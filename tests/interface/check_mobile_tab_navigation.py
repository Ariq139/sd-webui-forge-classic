"""Optional Chromium fixture for native mobile tab modes.

Run from the checkout with Playwright installed:
    python tests/interface/check_mobile_tab_navigation.py
Set FORGE_TEST_CHROMIUM to use a system Chromium executable. This fixture
checks the actual navigation script against representative nested Gradio
markup; it does not start the full WebUI or emulate Svelte's tab allocator.
"""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "javascript/tabNavigation.js"
STYLE = (ROOT / "style.css").read_text(encoding="utf-8")
start = STYLE.index(".tab-wrapper.forge-scroll-tabs {")
end = STYLE.index("/* live preview */", start)
CSS = STYLE[start:end]
HTML = """<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0}.tab-wrapper{position:relative;width:100%;display:flex;min-width:0;box-sizing:border-box}
.tab-container{display:flex;flex:1;min-width:0;gap:2px}
.visually-hidden{position:absolute;visibility:hidden;width:max-content;height:1px;overflow:hidden}
button{flex:0 0 auto;min-width:110px;height:40px}
.overflow-menu{position:relative}.overflow-dropdown{position:absolute;right:0;display:flex;flex-direction:column}
""" + CSS + """</style><div id="forge_preset_architecture"><span data-forge-architecture="wan"></span></div>
<main></main><script>
let option,optionsChanged;
const gradioApp=()=>document;
const getUIOption=(key,fallback)=>option??fallback;
const onOptionsChanged=fn=>optionsChanged=fn;
function mount(id,labels,parent=document.querySelector('main')){
    const el=document.createElement('section');el.id=id;parent.append(el);
    const wrapper=document.createElement('div');wrapper.className='tab-wrapper';el.append(wrapper);
    const measure=document.createElement('div');measure.className='tab-container visually-hidden';wrapper.append(measure);
    const nav=document.createElement('div');nav.className='tab-container';nav.role='tablist';wrapper.append(nav);
    const menu=document.createElement('div');menu.className='overflow-menu';
    menu.innerHTML='<button>More</button><div class="overflow-dropdown"></div>';wrapper.append(menu);
    for(const [i,label] of labels.entries()){
        const b=document.createElement('button');b.textContent=label;measure.append(b);
        const n=b.cloneNode(true);n.role='tab';n.dataset.tabId=i;n.setAttribute('aria-selected',String(i===0));nav.append(n);
        menu.lastElementChild.append(b.cloneNode(true));
    }
}
mount('tabs',['txt2img','img2img','LTX Video','Ideogram 4','Extensions']);
mount('mode_img2img',['img2img','Sketch','Inpaint','Inpaint sketch','Inpaint upload','Batch'],document.getElementById('tabs'));
mount('img2img_tabs_resize',['Resize to','Resize by'],document.getElementById('mode_img2img'));
mount('img2img_batch_source',['Upload','From directory'],document.getElementById('mode_img2img'));
mount('extra_networks',['LoRA','Styles','Checkpoints','Embeddings']);
mount('extension_nested',['First','Second','Third','Fourth']);
mount('settings',['Category A','Category B']);
</script>"""


def check(browser, name, **device):
    page = browser.new_page(**device)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.set_content(HTML)
        page.add_script_tag(path=str(SCRIPT))
        page.evaluate("forgeSyncScrollableTabs()")
        mobile = page.evaluate("forgeMobileTabs.matches")
        default = ".forge-overflow-tabs" if mobile else ".forge-scroll-tabs"
        assert page.locator(default).count() == 6, name
        assert page.locator("#settings > .tab-wrapper").get_attribute("class") == "tab-wrapper"
        assert page.locator("#tabs > .tab-wrapper > .overflow-menu .forge-hidden-overflow-tab").count() == 2
        page.evaluate("option='Scroll';optionsChanged()")
        page.wait_for_function("document.querySelectorAll('.forge-scroll-tabs-ready').length===6")
        page.evaluate("document.querySelector('#forge_preset_architecture span').dataset.forgeArchitecture='ltx2';forgeSyncScrollableTabs()")
        assert page.locator("#mode_img2img > .tab-wrapper > .overflow-menu .forge-hidden-overflow-tab").count() == 3
        assert page.locator("#tabs > .tab-wrapper > .overflow-menu .forge-hidden-overflow-tab").count() == 1
        page.evaluate("document.querySelector('#forge_preset_architecture span').dataset.forgeLegacyVideo='0';forgeSyncScrollableTabs()")
        assert page.locator("#tabs > .tab-wrapper > .overflow-menu .forge-hidden-overflow-tab").count() == 3
        page.evaluate("document.querySelector('#forge_preset_architecture span').dataset.forgeLegacyVideo='1';forgeSyncScrollableTabs()")
        assert page.locator("#tabs > .tab-wrapper > .overflow-menu .forge-hidden-overflow-tab").count() == 1
        page.evaluate("option='Overflow button';optionsChanged()")
        page.wait_for_function(f"document.querySelectorAll('{default}').length===6")
        if mobile:
            assert page.evaluate("forgeTabObservers.size") == 0
            assert page.locator(".forge-scroll-tabs-ready").count() == 0
            assert page.locator('.tab-wrapper[style*="--forge-tab-content-width"]').count() == 0
        page.evaluate("mount('new_extension',['A','B','C']);forgeSyncScrollableTabs()")
        assert page.locator(default).count() == 7
        page.evaluate("document.getElementById('new_extension').remove();forgeSyncScrollableTabs()")
        assert page.evaluate("forgeTabObservers.size") == (0 if mobile else 6)
        assert not errors, errors
        print(name, "PASS")
    finally:
        page.close()


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("FORGE_TEST_CHROMIUM"), headless=True)
        try:
            check(browser, "phone", viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
            check(browser, "touch tablet", viewport={"width": 900, "height": 1100}, has_touch=True, is_mobile=True)
            check(browser, "desktop", viewport={"width": 1200, "height": 800})
        finally:
            browser.close()
