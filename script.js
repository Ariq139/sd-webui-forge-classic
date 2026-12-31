function gradioApp() {
    const elems = document.getElementsByTagName("gradio-app");
    const elem = elems.length == 0 ? document : elems[0];

    if (elem !== document) {
        elem.getElementById = function (id) {
            return document.getElementById(id);
        };
    }
    return elem.shadowRoot ? elem.shadowRoot : elem;
}

/**
 * Get the currently selected top-level UI tab button (e.g. the button that says "Extras").
 */
function get_uiCurrentTab() {
    const wrapper = gradioApp().querySelector("#tabs > .tab-wrapper");
    const selected = wrapper?.querySelector(":scope > .tab-container[role='tablist'] > button[aria-selected='true'], :scope > .tab-container[role='tablist'] > button.selected");
    if (selected) return selected;
    const overflow = [...(wrapper?.querySelectorAll(":scope > .overflow-menu > .overflow-dropdown > button") || [])];
    const current = overflow.find(button => button.getAttribute("aria-selected") === "true" || button.classList.contains("selected"));
    if (current) return current;
    const panels = gradioApp().querySelectorAll("#tabs > .tab-wrapper > .tabitem[id^='tab_'], #tabs > .tabitem[id^='tab_']");
    const panel = Array.from(panels).find(item => getComputedStyle(item).display !== "none" && item.getClientRects().length);
    if (!panel) return null;
    const id = panel.id.slice(4);
    return overflow.find(button => button.dataset.tabId === id || button.getAttribute("aria-controls") === panel.id) || null;
}

/**
 * Get the visible top-level tab panel. Gradio 5 nests these inside
 * .tab-wrapper; older Gradio versions put them directly below #tabs.
 */
function get_uiCurrentTabContent() {
    const tabs = gradioApp().getElementById("tabs");
    const panels = Array.from(tabs?.querySelectorAll(
        ":scope > .tab-wrapper > .tabitem[id^='tab_'], :scope > .tabitem[id^='tab_']") || []);
    const tabId = get_uiCurrentTab()?.getAttribute("data-tab-id");
    const shown = panel => panel?.isConnected && getComputedStyle(panel).display !== "none" &&
        !!panel.getClientRects().length;
    const selected = tabId && panels.find(panel => panel.id === "tab_" + tabId);
    if (shown(selected)) return selected;
    return panels.find(shown) || null;
}

let forgeUIOptionsRaw = null;
let forgeUIOptionsValues = null;

function forgeReadUIOptions() {
    const raw = gradioApp().querySelector("#settings_json textarea")?.value || null;
    if (raw !== forgeUIOptionsRaw) {
        forgeUIOptionsRaw = raw;
        try {
            const values = raw ? JSON.parse(raw) : null;
            forgeUIOptionsValues = values && typeof values === "object" && !Array.isArray(values) ? values : null;
        } catch (e) {
            forgeUIOptionsValues = null;
        }
    }
    return forgeUIOptionsValues;
}

/**
 * Read a frontend option after Gradio has hydrated the hidden settings field.
 * Gradio 5 can load the legacy scripts before that field is populated, so
 * reading only the old `opts` object can leave event-driven UI features with
 * stale defaults during the first generation.
 */
function getUIOption(name, fallback) {
    try {
        const values = forgeReadUIOptions();
        if (values && Object.prototype.hasOwnProperty.call(values, name)) {
            const value = values[name];
            // Keep the old fresh-value contract for callers that edit arrays
            // or objects. Scalar lookups no longer parse the settings JSON.
            return value !== null && typeof value === "object" ? JSON.parse(forgeUIOptionsRaw)[name] : value;
        }
    } catch (e) {
        // The settings field may not exist while the page is hydrating.
    }

    if (typeof opts !== "undefined" && opts && Object.prototype.hasOwnProperty.call(opts, name)) {
        return opts[name];
    }

    return fallback;
}

/**
 * Gradio 5 may put elem_id on a component wrapper rather than the native
 * button. Calling .click() on that wrapper silently misses Gradio handlers.
 * Use this for programmatic actions such as Save, checkpoint changes and
 * invisible event targets; it does not alter ordinary user clicks.
 */
function forgeClickGradioButton(idOrElement) {
    const element = typeof idOrElement === "string"
        ? (gradioApp().getElementById(idOrElement) || document.getElementById(idOrElement))
        : idOrElement;
    const button = element?.matches?.("button") ? element : element?.querySelector?.("button");
    if (!button?.isConnected || button.disabled) return false;
    button.click();
    return true;
}

const uiUpdateCallbacks = [];
const uiAfterUpdateCallbacks = [];
const uiLoadedCallbacks = [];
const uiTabChangeCallbacks = [];
const optionsChangedCallbacks = [];
const optionsAvailableCallbacks = [];
let uiCurrentTab = null;

/**
 * Register callback to be called at each UI update.
 * The callback receives an array of MutationRecords as an argument.
 */
function onUiUpdate(callback) {
    uiUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called soon after UI updates.
 * The callback receives no arguments.
 *
 * This is preferred over `onUiUpdate` if you don't need
 * access to the MutationRecords, as your function will
 * not be called quite as often.
 */
function onAfterUiUpdate(callback) {
    uiAfterUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called when the UI is loaded.
 * The callback receives no arguments.
 */
function onUiLoaded(callback) {
    uiLoadedCallbacks.push(callback);
}

/**
 * Register callback to be called when the UI tab is changed.
 * The callback receives no arguments.
 */
function onUiTabChange(callback) {
    uiTabChangeCallbacks.push(callback);
}

/**
 * Register callback to be called when the options are changed.
 * The callback receives no arguments.
 */
function onOptionsChanged(callback) {
    optionsChangedCallbacks.push(callback);
}

let opts = {};

/**
 * Register callback to be called when the options (in opts global variable) are available.
 * The callback receives no arguments.
 * If you register the callback after the options are available, it's just immediately called.
 */
function onOptionsAvailable(callback) {
    if (Object.keys(opts).length > 0) {
        callback();
        return;
    }

    optionsAvailableCallbacks.push(callback);
}

// Built-in callbacks can filter irrelevant mutations without changing
// the global onUiUpdate contract used by extensions.
function forgeUiMutationTouches(records, selector) {
    if (!records) return true;
    for (const record of records) {
        const target = record.target;
        const element = target.nodeType === 1 ? target : target.parentElement;
        if (element?.closest(selector)) return true;
        for (const nodes of [record.addedNodes, record.removedNodes]) {
            for (const node of nodes) {
                if (node.nodeType === 1 && (node.matches(selector) || node.querySelector(selector))) return true;
            }
        }
    }
    return false;
}

function executeCallbacks(queue, arg) {
    for (const callback of queue) {
        try {
            callback(arg);
        } catch (e) {
            console.error("error running callback", callback, ":", e);
        }
    }
}

let uiAfterUpdateTimeout = null;

/**
 * Schedule the execution of the callbacks registered with onAfterUiUpdate.
 * The callbacks are executed after a short while, unless another call to this function is made.
 * TL;DR: The callbacks are executed only once even when there are multiple mutations observed.
 */
function scheduleAfterUiUpdateCallbacks() {
    clearTimeout(uiAfterUpdateTimeout);
    uiAfterUpdateTimeout = setTimeout(function () {
        executeCallbacks(uiAfterUpdateCallbacks);
    }, 250);
}

let executedOnLoaded = false;

function uiIsReady() {
    const root = gradioApp();
    return (
        root.querySelector("#txt2img_prompt") &&
        root.querySelector("#txt2img_generate")
    );
}

function runUiLoadedCallbacks() {
    if (!executedOnLoaded && uiIsReady()) {
        executedOnLoaded = true;
        executeCallbacks(uiLoadedCallbacks);
    }
}

function setupUiMutationObserver() {
    const mutationObserver = new MutationObserver(function (m) {
        runUiLoadedCallbacks();

        executeCallbacks(uiUpdateCallbacks, m);
        scheduleAfterUiUpdateCallbacks();
        const newTab = get_uiCurrentTabContent() || get_uiCurrentTab();
        if (newTab && newTab !== uiCurrentTab) {
            uiCurrentTab = newTab;
            executeCallbacks(uiTabChangeCallbacks);
        }
    });
    mutationObserver.observe(gradioApp(), { childList: true, subtree: true });

    // Gradio 5 invokes Blocks(js=...) after the document has already loaded.
    // Give the complete bundled script a turn to register its callbacks, then
    // perform the initial check that DOMContentLoaded used to trigger.
    setTimeout(function () {
        runUiLoadedCallbacks();
    }, 0);
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setupUiMutationObserver);
} else {
    setupUiMutationObserver();
}

// Keyboard Shortcuts:
// - Ctrl + Enter to start/restart a generation
// - Alt / Option + Enter to skip a generation
// - Esc to interrupt a generation

document.addEventListener("keydown", function (e) {
    const isEnter = e.key === "Enter";
    const isCtrlKey = e.metaKey || e.ctrlKey;
    const isAltKey = e.altKey;
    const isEsc = e.key === "Escape";

    if (!((isCtrlKey && isEnter) || (isAltKey && isEnter) || isEsc)) return;

    const tabContent = get_uiCurrentTabContent();
    if (!tabContent) return;
    // Gradio 5 frequently puts elem_id on the component wrapper, not the
    // underlying button. Match the component and click its native child.
    const component = suffix => tabContent.querySelector("[id$=_" + suffix + "]");
    const native = element => element?.matches?.("button") ? element : element?.querySelector?.("button");
    const generate = component("generate");
    const interrupt = component("interrupt");
    const interrupting = component("interrupting");
    const skip = component("skip");
    const generateButton = native(generate);
    const interruptButton = native(interrupt);
    const interruptingButton = native(interrupting);
    const skipButton = native(skip);
    if (!generateButton) return;
    // Visibility is controlled on the wrapper in Forge and can also be
    // toggled by a Gradio remount. Checking only the child's display
    // accidentally clicks a hidden Interrupt or Skip button.
    const shown = (element, button) => button?.isConnected && !button.disabled &&
        element?.isConnected && !!element.getClientRects().length &&
        !!button.getClientRects().length && getComputedStyle(element).visibility !== "hidden";
    const stoppingButton = () => shown(interrupting, interruptingButton) ? interruptingButton :
        shown(interrupt, interruptButton) ? interruptButton : null;

    if (isCtrlKey && isEnter) {
        e.preventDefault();

        const stop = stoppingButton();
        if (stop) {
            if (window._interruptObserver) window._interruptObserver.disconnect();
            if (!opts.ctrl_enter_interrupt) {
                // The first interrupt hides its button in favor of the
                // Interrupting placeholder. Wait for BOTH to disappear.
                const observer = new MutationObserver(() => {
                    if (!generateButton.isConnected || !stoppingButton()) {
                        observer.disconnect();
                        if (window._interruptObserver === observer) window._interruptObserver = null;
                        // Gradio may have replaced the native Generate button.
                        const current = native(component("generate"));
                        if (current?.isConnected && !current.disabled) current.click();
                    }
                });
                window._interruptObserver = observer;
                // Stop controls have their style toggled on component wrappers
                // and may be remounted; observing only native buttons misses
                // both transitions and makes Ctrl+Enter restart unresponsive.
                observer.observe(tabContent, {
                    attributes:true, attributeFilter:["style", "class", "hidden"],
                    childList:true, subtree:true,
                });
            }
            stop.click();
        } else {
            generateButton.click();
        }

        return;
    }

    if (isAltKey && isEnter) {
        e.preventDefault();
        if (shown(skip, skipButton)) skipButton.click();
        return;
    }

    if (isEsc) {
        const globalPopup = document.querySelector(".global-popup");
        const lightboxModal = document.querySelector("#lightboxModal");

        const isPopupActive = globalPopup && globalPopup.style.display !== "none";
        const isLightboxFocused = !!lightboxModal && document.activeElement === lightboxModal;

        const stop = stoppingButton();
        if (!isPopupActive && !isLightboxFocused && stop) {
            e.preventDefault();
            stop.click();
        }
    }
});

/**
 * Check whether an UI element is not in another hidden element or tab content
 */
function uiElementIsVisible(el) {
    if (!el || el === document) return true;
    // A Gradio 5 image input may live in a shadow root or in a document
    // fragment. getComputedStyle() throws for those non-Element ancestors,
    // which used to break image pasting into otherwise visible controls.
    if (el.nodeType !== 1) return uiElementIsVisible(el.parentNode);
    const computedStyle = getComputedStyle(el);
    if (computedStyle.display === "none" || computedStyle.visibility === "hidden") return false;
    return uiElementIsVisible(el.parentNode);
}

function uiElementInSight(el) {
    const clRect = el.getBoundingClientRect();
    const windowHeight = window.innerHeight;
    const isOnScreen = clRect.bottom > 0 && clRect.top < windowHeight;

    return isOnScreen;
}

// Gradio 5 evaluates callback code through the browser global scope. Keep the
// webui helpers available there for extensions and component _js callbacks.
Object.assign(window, {
    gradioApp,
    get_uiCurrentTab,
    get_uiCurrentTabContent,
    onUiUpdate,
    onAfterUiUpdate,
    onUiLoaded,
    onUiTabChange,
    onOptionsChanged,
    onOptionsAvailable,
    getUIOption,
    forgeClickGradioButton,
    uiElementIsVisible,
    uiElementInSight,
});
