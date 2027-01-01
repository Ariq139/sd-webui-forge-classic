const forgeTabWidths = new WeakMap();
const forgeTabSelections = new WeakMap();
// Retain the native Gradio tab controls in both modes. Only their width
// constraints change; no duplicate tabs or synthetic menu items.
const forgeTabObservers = new Map();
const forgeMobileTabs = window.matchMedia("(max-width: 700px), (pointer: coarse)");

function forgeUseScrollableTabs() {
    return !forgeMobileTabs.matches || getUIOption("forge_mobile_tab_navigation", "Overflow button") === "Scroll";
}

function forgeStopObservingTab(wrapper) {
    const previous = forgeTabObservers.get(wrapper);
    previous?.selection.disconnect();
    previous?.size?.disconnect();
    forgeTabObservers.delete(wrapper);
    forgeTabWidths.delete(wrapper);
    forgeTabSelections.delete(wrapper);
}

function forgeFilterOverflowTabs(wrapper, root) {
    const marker = root.querySelector("#forge_preset_architecture [data-forge-architecture]")?.dataset;
    const preset = marker?.forgeArchitecture;
    const owner = wrapper.parentElement?.id;
    // Keep the existing preset-specific restrictions while the native menu
    // is rebuilding. Do not override Gradio's own visibility or disabled state.
    for (const button of wrapper.querySelectorAll(":scope > .overflow-menu > .overflow-dropdown > button")) {
        const label = button.textContent.trim().toLowerCase();
        let hidden = false;
        if (owner === "tabs" && preset) {
            const required = {"ltx video": "ltx2", "ideogram 4": "ideogram"}[label];
            hidden = (!!required && required !== preset)
                || (preset === "ltx2" && marker.forgeLegacyVideo === "0" && ["txt2img", "img2img"].includes(label));
        } else if (owner === "mode_img2img" && preset === "ltx2") {
            hidden = ["inpaint", "inpaint sketch", "inpaint upload"].includes(label);
        }
        button.classList.toggle("forge-hidden-overflow-tab", hidden);
    }
}

function forgeObserveScrollableTab(wrapper, measure, nav) {
    const previous = forgeTabObservers.get(wrapper);
    if (previous?.measure === measure && previous.nav === nav) return;
    previous?.selection.disconnect();
    previous?.size?.disconnect();
    // Svelte can update the selected tab using attributes only. Legacy
    // onUiUpdate observes childList, so a programmatic selection otherwise
    // remains offscreen until the next click or resize.
    const selection = new MutationObserver(forgeScheduleScrollableTabs);
    selection.observe(nav, {subtree:true, attributes:true, attributeFilter:["aria-selected"]});
    const size = typeof ResizeObserver === "function" ? new ResizeObserver(forgeScheduleScrollableTabs) : null;
    size?.observe(wrapper);
    size?.observe(measure);
    forgeTabObservers.set(wrapper, {measure, nav, selection, size});
}
let forgeTabScrollScheduled = false;
let forgeTabResizeScheduled = false;
function forgeRequestTabRemeasure() {
    if (forgeTabResizeScheduled) return;
    forgeTabResizeScheduled = true;
    requestAnimationFrame(() => {
        forgeTabResizeScheduled = false;
        window.dispatchEvent(new Event("resize"));
    });
}

function forgeSyncScrollableTabs() {
    const root = gradioApp();
    const scroll = forgeUseScrollableTabs();
    for (const wrapper of forgeTabObservers.keys()) {
        if (!wrapper.isConnected || !root.contains(wrapper)) forgeStopObservingTab(wrapper);
    }
    // All native Gradio tab bars, including nested generation, Extra
    // Networks and third-party extensions. Settings has its own sidebar.
    for (const wrapper of root.querySelectorAll(".tab-wrapper")) {
        if (wrapper.parentElement?.id === "settings") continue;
        forgeFilterOverflowTabs(wrapper, root);
        if (!scroll) {
            const wasScrolling = wrapper.classList.contains("forge-scroll-tabs");
            wrapper.classList.remove("forge-scroll-tabs", "forge-scroll-tabs-ready");
            wrapper.classList.add("forge-overflow-tabs");
            if (wasScrolling) {
                wrapper.style.removeProperty("--forge-tab-content-width");
                wrapper.scrollLeft = 0;
                forgeRequestTabRemeasure();
            }
            forgeStopObservingTab(wrapper);
            continue;
        }
        wrapper.classList.remove("forge-overflow-tabs");
        const measure = wrapper.querySelector(":scope > .tab-container.visually-hidden");
        const nav = wrapper.querySelector(":scope > .tab-container[role='tablist']");
        if (!measure || !nav || !wrapper.getClientRects().length) continue;
        if (!wrapper.classList.contains("forge-scroll-tabs")) {
            wrapper.classList.add("forge-scroll-tabs");
            forgeRequestTabRemeasure();
        }
        forgeObserveScrollableTab(wrapper, measure, nav);
        const buttons = Array.from(measure.children).filter(button =>
            button.matches("button") && button.getClientRects().length);
        // Make the real row wide enough for Gradio's own overflow
        // calculation (it uses a strict less-than boundary). All real
        // buttons retain native click handlers, IDs, disabled states and ARIA.
        const measured = Math.ceil(measure.getBoundingClientRect().width) + 4;
        if (measured > 4 && forgeTabWidths.get(wrapper) !== measured) {
            forgeTabWidths.set(wrapper, measured);
            wrapper.style.setProperty("--forge-tab-content-width", measured + "px");
            forgeRequestTabRemeasure();
        }
        const actual = Array.from(nav.querySelectorAll(":scope > button[role='tab']"))
            .filter(button => button.getClientRects().length);
        const ready = buttons.length > 0 && actual.length >= buttons.length;
        wrapper.classList.toggle("forge-scroll-tabs-ready", ready);
        if (!ready) continue;
        const selected = nav.querySelector(":scope > button[aria-selected='true']");
        const previous = forgeTabSelections.get(wrapper);
        if (selected && (previous?.selected !== selected || previous?.width !== wrapper.clientWidth)) {
            forgeTabSelections.set(wrapper, {selected, width:wrapper.clientWidth});
            const bounds = wrapper.getBoundingClientRect(), rect = selected.getBoundingClientRect();
            if (rect.left < bounds.left) wrapper.scrollLeft -= bounds.left-rect.left;
            else if (rect.right > bounds.right) wrapper.scrollLeft += rect.right-bounds.right;
        }
    }
}

function forgeScheduleScrollableTabs() {
    if (forgeTabScrollScheduled) return;
    forgeTabScrollScheduled = true;
    requestAnimationFrame(() => {
        forgeTabScrollScheduled = false;
        forgeSyncScrollableTabs();
    });
}

window.addEventListener("resize", forgeScheduleScrollableTabs);
window.addEventListener("orientationchange", forgeScheduleScrollableTabs);
window.addEventListener("pageshow", forgeScheduleScrollableTabs);
forgeMobileTabs.addEventListener?.("change", forgeScheduleScrollableTabs);
if (typeof onOptionsChanged === "function") onOptionsChanged(forgeScheduleScrollableTabs);
if (typeof onOptionsAvailable === "function") onOptionsAvailable(forgeScheduleScrollableTabs);
window.addEventListener("forge-scripts-ready", forgeScheduleScrollableTabs);
if (typeof onUiUpdate === "function") onUiUpdate(records => {
    if (forgeUiMutationTouches(records, ".tab-wrapper, #forge_preset_architecture")) forgeScheduleScrollableTabs();
});
if (typeof onUiLoaded === "function") onUiLoaded(forgeScheduleScrollableTabs);
if (typeof onUiTabChange === "function") onUiTabChange(forgeScheduleScrollableTabs);
document.addEventListener("click", event => {
    if (event.target?.closest?.(".tab-wrapper button")) forgeScheduleScrollableTabs();
}, true);
document.addEventListener("change", event => {
    if (event.target?.closest?.("#forge_ui_preset")) forgeScheduleScrollableTabs();
}, true);
document.fonts?.ready.then(forgeScheduleScrollableTabs);
