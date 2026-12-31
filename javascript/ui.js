// various functions for interaction with ui.py not large enough to warrant putting them in separate files

function set_theme(theme) {
    const gradioURL = window.location.href;
    if (!gradioURL.includes("?__theme=")) {
        window.location.replace(gradioURL + "?__theme=" + theme);
    }
}

function active_gallery() {
    const root = gradioApp();
    const tab = root.querySelector('#tabs > .tab-wrapper > .tab-container > [role="tab"][aria-selected="true"], #tabs > .tab-container > [role="tab"][aria-selected="true"]');
    const id = tab?.getAttribute("data-tab-id");
    const gallery = id && root.getElementById(id + "_gallery");
    if (gallery?.getClientRects().length) return gallery;
    const scope = (id && root.getElementById("tab_" + id)) || root.getElementById("tabs");
    return Array.from(scope?.querySelectorAll("div[id$=_gallery].gradio-gallery") || []).find(el => el.getClientRects().length && getComputedStyle(el).visibility !== "hidden") || null;
}

function all_gallery_buttons() {
    return Array.from(active_gallery()?.querySelectorAll(".thumbnail-item.thumbnail-small, .thumbnail-item.thumbnail-lg") || [])
        .filter(el => el.getClientRects().length && getComputedStyle(el).visibility !== "hidden");
}

function selected_gallery_button() {
    return all_gallery_buttons().find(elem => elem.classList.contains("selected")) ?? null;
}

function selected_gallery_index() {
    return all_gallery_buttons().findIndex(elem => elem.classList.contains("selected"));
}

// Gradio 5 fires Gallery.select from a Svelte reactive update, which can
// precede the selected thumbnail's DOM class update. Capture the clicked
// thumbnail index before Gradio's event handler runs. The payload passed to
// the backend contains only an integer, never its output file object.
let forgePendingGallerySelection = null;
document.addEventListener("click", event => {
    const thumbnail = event.target?.closest?.(".thumbnail-item.thumbnail-small, .thumbnail-item.thumbnail-lg");
    const gallery = active_gallery();
    if (!thumbnail || !gallery?.contains(thumbnail)) {
        forgePendingGallerySelection = null;
        return;
    }
    const index = all_gallery_buttons().indexOf(thumbnail);
    forgePendingGallerySelection = index >= 0 ? {gallery, index, time: performance.now()} : null;
}, true);
document.addEventListener("keydown", () => { forgePendingGallerySelection = null; }, true);

function forgeGalleryEventSelectionIndex() {
    const pending = forgePendingGallerySelection;
    forgePendingGallerySelection = null;
    if (pending?.gallery === active_gallery() && performance.now() - pending.time < 2000)
        return pending.index;
    return selected_gallery_index();
}

function gallery_container_buttons(gallery_container) {
    return gradioApp().querySelectorAll(`#${gallery_container} .thumbnail-item.thumbnail-small, #${gallery_container} .thumbnail-item.thumbnail-lg`);
}

function selected_gallery_index_id(gallery_container) {
    return Array.from(gallery_container_buttons(gallery_container)).findIndex((elem) =>
        elem.classList.contains("selected"),
    );
}

function extract_image_from_gallery(gallery) {
    if (gallery.length === 0) {
        return [null];
    }

    let index = selected_gallery_index();

    if (index < 0 || index >= gallery.length) {
        // Use the first image in the gallery as the default
        index = 0;
    }

    return [[gallery[index]]];
}

window.args_to_array = Array.from; // Compatibility with e.g. extensions that may expect this to be around

// Gradio hides overflowed tab buttons in an alternative menu until its
// width measurement completes. Programmatic Send-to actions must work even
// before Forge's scrollable tab strip has restored all native buttons.
function forgeClickTabButton(containerId, tabId, fallbackLabel) {
    const tabs = gradioApp().getElementById(containerId);
    if (!tabs) return false;
    const native = tabs.querySelector(
        `:scope > .tab-wrapper > .tab-container[role='tablist'] > button[data-tab-id="${tabId}"]`);
    const overflow = Array.from(tabs.querySelectorAll(
        ":scope > .tab-wrapper > .overflow-menu > .overflow-dropdown > button")).find(button =>
        button.textContent?.trim().toLowerCase() === fallbackLabel?.toLowerCase());
    const button = native || overflow;
    if (!button || button.disabled) return false;
    button.click();
    return true;
}

function switch_main_tab(tabId) {
    return forgeClickTabButton("tabs", tabId, tabId);
}

function switch_to_txt2img() {
    switch_main_tab("txt2img");

    return Array.from(arguments);
}

function switch_to_img2img_tab(no) {
    if (!switch_main_tab("img2img")) return;
    const id = forgeImg2imgModes[no];
    if (!id) return;
    const labels = ["img2img", "Sketch", "Inpaint", "Inpaint sketch", "Inpaint upload", "Batch"];
    const select = () => forgeClickTabButton("mode_img2img", id, labels[no]);
    // Gradio can remount the nested tab strip in the frame after switching
    // the outer tab. Try once more if the initial native target is absent.
    if (!select()) requestAnimationFrame(select);
}

function switch_to_img2img() {
    switch_to_img2img_tab(0);
    return Array.from(arguments);
}

function switch_to_sketch() {
    switch_to_img2img_tab(1);
    return Array.from(arguments);
}

function switch_to_inpaint() {
    switch_to_img2img_tab(2);
    return Array.from(arguments);
}

function switch_to_inpaint_sketch() {
    switch_to_img2img_tab(3);
    return Array.from(arguments);
}

function switch_to_extras() {
    switch_main_tab("extras");

    return Array.from(arguments);
}

function get_tab_index(tabId) {
    const buttons = gradioApp().getElementById(tabId).querySelectorAll(".tab-wrapper > .tab-container[role='tablist'] > button[role='tab']");
    for (let i = 0; i < buttons.length; i++) {
        if (buttons[i].classList.contains("selected")) {
            return i;
        }
    }
    return 0;
}

// The displayed tab is authoritative at submit time. Gradio's hidden
// select-event outputs may still be waiting in its event queue.
function forgeSelectedTabId(containerId) {
    const tabs = gradioApp().getElementById(containerId);
    const selected = tabs?.querySelector(":scope > .tab-wrapper > .tab-container[role='tablist'] > button[aria-selected='true']");
    const id = selected?.getAttribute("data-tab-id");
    if (id) return id;
    // Gradio's overflow entries do not expose data-tab-id. The selected
    // native panel still has its explicit elem_id even in that fallback.
    const panel = tabs?.querySelector(":scope > .tabitem:not([style*='display: none'])");
    const ids = {
        img2img_img2img_tab:"img2img_image", img2img_img2img_sketch_tab:"img2img_sketch",
        img2img_inpaint_tab:"inpaint", img2img_inpaint_sketch_tab:"inpaint_sketch",
        img2img_inpaint_upload_tab:"inpaint_upload", img2img_batch_tab:"batch",
        img2img_tab_resize_to:"to", img2img_tab_resize_by:"by",
        img2img_batch_upload_tab:"batch_upload", img2img_batch_from_dir_tab:"batch_from_dir"
    };
    return ids[panel?.id] || null;
}

const forgeImg2imgModes = ["img2img_image", "img2img_sketch", "inpaint", "inpaint_sketch", "inpaint_upload", "batch"];

function forgeImg2imgSubmitArgs(args, positions) {
    const res = Array.from(args);
    const mode = forgeImg2imgModes.indexOf(forgeSelectedTabId("mode_img2img"));
    if (mode >= 0) res[positions[0]] = mode;
    const resize = forgeSelectedTabId("img2img_tabs_resize");
    if (resize === "to" || resize === "by") res[positions[1]] = resize === "by" ? 1 : 0;
    const source = forgeSelectedTabId("img2img_batch_source");
    if (source === "batch_upload" || source === "batch_from_dir")
        res[positions[2]] = source === "batch_upload" ? "upload" : "from dir";
    return res;
}

function create_tab_index_args(tabId, args) {
    const res = Array.from(args);
    res[0] = get_tab_index(tabId);
    return res;
}

function get_img2img_tab_index() {
    const res = Array.from(arguments);
    res.splice(-2);
    res[0] = get_tab_index("mode_img2img");
    return res;
}

function create_submit_args(args, outputCount) {
    const res = Array.from(args);
    // Native handlers know their output count even after a video clears
    // the gallery. Preserve the legacy one-argument extension helper.
    if (Number.isInteger(outputCount) && outputCount > 0) return res.slice(0, -outputCount);
    if (Array.isArray(res[res.length - 5])) return res.slice(0, -5);
    if (Array.isArray(res[res.length - 4])) return res.slice(0, -4);
    if (Array.isArray(res[res.length - 3])) return res.slice(0, -3);
    return res;
}

function setSubmitButtonsVisibility(tabname, showInterrupt, showSkip, showInterrupting) {
    for (const [suffix, show] of [["interrupt", showInterrupt], ["skip", showSkip], ["interrupting", showInterrupting]]) {
        const element = gradioApp().getElementById(tabname + "_" + suffix);
        if (element) element.style.display = show ? "block" : "none";
    }
}

function showSubmitButtons(tabname, show) {
    setSubmitButtonsVisibility(tabname, !show, !show, false);
}

function showSubmitInterruptingPlaceholder(tabname) {
    setSubmitButtonsVisibility(tabname, false, true, true);
}

function showRestoreProgressButton(tabname, show) {
    const button = gradioApp().getElementById(tabname + "_restore_progress");
    if (!button) return;
    button.style.setProperty("display", show ? "flex" : "none", "important");
}

const generationRecovery = {};
const completedGalleries = {};
const forgeControlRequests = new Map();

function forgeControlMessage(tab, message) {
    const root = gradioApp();
    const box = root.getElementById(tab + "_generate_box");
    if (!box) return;
    let status = root.getElementById(tab + "_generation_control_status");
    if (!message) { status?.remove(); return; }
    if (!status) {
        status = document.createElement("p");
        status.id = tab + "_generation_control_status";
        status.className = "forge-generation-control-status";
        status.setAttribute("role", "status");
        box.after(status);
    }
    if (status.textContent !== message) status.textContent = message;
}

async function forgeRequestGenerationControl(tab, action, controller) {
    const token = controller.record?.token;
    if (!token || !controller.busy || forgeControlRequests.get(tab)?.token === token) return;
    const request = {token};
    forgeControlRequests.set(tab, request);
    const current = () => generationRecovery[tab] === controller &&
        controller.record?.token === token && controller.busy;
    const messages = {
        stopping: "Stopping after the current batch. Click Interrupting again to stop immediately.",
        interrupting: "Interrupt requested.",
        skipping: "Skip requested.",
        cancelled: "Queued generation cancellation requested.",
        not_sampling: "Skip is available while a batch is sampling.",
        not_active: "Generation is not active yet. Try again.",
    };
    try {
        forgeControlMessage(tab, "Sending " + action + " request…");
        // The client may have submitted before Gradio invokes the Python
        // function. Retry only explicit not-active replies, never a lost
        // response that could turn a graceful stop into a hard interrupt.
        for (let attempt = 0; attempt < 20 && current(); attempt++) {
            const abort = new AbortController();
            const timeout = setTimeout(() => abort.abort(), 5000);
            let result;
            try {
                const response = await fetch("./internal/generation-control", {
                    method: "POST", credentials: "same-origin", cache: "no-store",
                    headers: {"Content-Type": "application/json"}, signal: abort.signal,
                    body: JSON.stringify({recovery_token: token, recovery_tab: tab, action})
                });
                if (!response.ok) throw new Error("Control request failed");
                result = await response.json();
            } finally { clearTimeout(timeout); }
            if (!current()) return;
            if (result.status === "not_active" && attempt < 19) {
                await new Promise(resolve => setTimeout(resolve, 500));
                continue;
            }
            forgeControlMessage(tab, messages[result.status] || "Control request rejected.");
            if (["stopping", "interrupting", "cancelled"].includes(result.status))
                showSubmitInterruptingPlaceholder(tab);
            return;
        }
    } catch (_) {
        if (current()) forgeControlMessage(tab, "Control acknowledgement unavailable. Check generation before retrying.");
    } finally {
        if (forgeControlRequests.get(tab) === request) forgeControlRequests.delete(tab);
    }
}

document.addEventListener("click", event => {
    const button = event.composedPath().find(node => node?.matches?.(
        "#txt2img_interrupt, #txt2img_interrupting, #txt2img_skip, #img2img_interrupt, #img2img_interrupting, #img2img_skip"));
    if (!button) return;
    const tab = button.id.split("_")[0], controller = generationRecovery[tab];
    if (!controller?.busy || !forgePublicTask(controller.record?.token)) return;
    // Bypass Gradio's event queue for the task owning these controls.
    // Keyboard-triggered button.click() uses the same path.
    event.preventDefault();
    event.stopImmediatePropagation();
    forgeRequestGenerationControl(tab, button.id.endsWith("_skip") ? "skip" : "interrupt", controller);
}, true);
const forgeGalleryModes = {auto: "Auto", paged: "Paged", full: "Full"};
const forgeGalleryModePreferences = Object.create(null);
const forgeGalleryPendingLayouts = Object.create(null);

function forgeGalleryMode(tab) {
    if (!(tab in forgeGalleryModePreferences)) {
        const saved = forgeWorkspaceStore().read("gallery-mode:" + tab);
        forgeGalleryModePreferences[tab] = typeof saved === "string" &&
            Object.prototype.hasOwnProperty.call(forgeGalleryModes, saved) ? saved : "auto";
    }
    return forgeGalleryModePreferences[tab];
}

function renderGalleryMode(tab) {
    const root = gradioApp();
    const toolbar = root.getElementById("image_buttons_" + tab);
    if (!toolbar?.isConnected) return;
    let select = root.getElementById(tab + "_gallery_mode");
    if (!select) {
        select = document.createElement("div");
        select.id = tab + "_gallery_mode";
        select.className = "forge-gallery-mode forge-gallery-segments";
        select.setAttribute("role", "group");
        select.setAttribute("aria-label", "Gallery layout");
        for (const [value, label] of Object.entries(forgeGalleryModes)) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "forge-gallery-button";
            button.textContent = label;
            button.dataset.mode = value;
            button.title = value === "auto" ? "Paged on mobile, full on desktop" :
                value === "paged" ? "Bounded gallery pages" : "All images (higher browser memory use)";
            button.addEventListener("click", () => {
                forgeGalleryModePreferences[tab] = value;
                forgeWorkspaceStore().write("gallery-mode:" + tab, value);
                const mobile = window.matchMedia("(max-width: 700px), (pointer: coarse)").matches;
                const layout = value === "full" || (value === "auto" && !mobile) ? "full" : "paged";
                const controller = generationRecovery[tab];
                if (controller?.record?.delivered) controller.changeLayout(layout);
                else if (controller?.record?.token && !controller.record.terminal)
                    forgeGalleryPendingLayouts[tab] = {token: controller.record.token, layout};
                renderGalleryMode(tab);
            });
            select.append(button);
        }
    }
    if (select.parentNode !== toolbar) toolbar.appendChild(select);
    const controller = generationRecovery[tab];
    for (const button of select.children) {
        const pressed = String(button.dataset.mode === forgeGalleryMode(tab));
        if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
        if (button.disabled !== !!controller?.restoring) button.disabled = !!controller?.restoring;
    }
}

const forgeCompletedActions = new Map();
function forgeCompletedActionRequest(tab, action) {
    const key = tab + ":" + action;
    const pending = forgeCompletedActions.get(key);
    if (!pending) return [""];
    clearTimeout(pending.timer);
    forgeCompletedActions.delete(key);
    return [pending.raw];
}

function forgeDispatchCompletedAction(tab, action, token, imageId) {
    if (!["txt2img", "img2img"].includes(tab) ||
        !["img2img", "inpaint", "extras", "save", "zip"].includes(action) ||
        !forgePublicTask(token) || !Number.isInteger(imageId) || imageId <= 0) return false;
    const key = tab + ":" + action;
    if (forgeCompletedActions.has(key)) return false;
    const element = gradioApp().getElementById(tab + "_completed_" + action);
    const button = element?.matches("button") ? element : element?.querySelector("button");
    if (!button?.isConnected || button.disabled) return false;
    const pending = {raw: JSON.stringify({token, image_id: imageId}), timer: null};
    forgeCompletedActions.set(key, pending);
    pending.timer = setTimeout(() => {
        if (forgeCompletedActions.get(key) === pending) forgeCompletedActions.delete(key);
    }, 10000);
    button.click();
    return true;
}

function forgeLiveResultsMode() {
    // Keep Haoming's normal live main gallery as the default. Forge mode
    // explicitly opts into the separate retained-results projection.
    return getUIOption("forge_live_gallery_mode", "haoming");
}

function forgePrimaryLiveWanted(tab, token) {
    if (getUIOption("do_not_show_images", false)) return false;
    const controller = generationRecovery[tab];
    const record = controller?.record;
    if (!record || (token !== undefined && record.token !== token)) return false;
    // Keep Haoming's ordinary sampling gallery. Use the retained main-only
    // projection after background/reconnection or failed native delivery.
    // Never enable a second visible gallery in Haoming mode.
    if (forgeLiveResultsMode() !== "forge" && !record.recover && !record.terminal) return false;
    return !record.delivered || (record.recover && !controller.env.hasReceipt(tab, record.token));
}

function forgeNativeGalleryDelivered(tab, token) {
    const controller = generationRecovery[tab];
    const record = controller?.record;
    if (!token || record?.token !== token || !record.delivered || controller.restoring) return false;
    // Require an accepted receipt for this task and actual native image
    // content, even after workspace recovery. If the native gallery has no
    // usable image, the retained fallback remains available.
    const root = gradioApp();
    const raw = root.getElementById("html_log_" + tab)?.querySelector("[data-forge-result]")?.getAttribute("data-forge-result");
    if (!raw || raw !== controller.lastReceipt ||
            !(raw.startsWith("normal:" + token + ":") || raw.startsWith("restore:" + token + ":"))) return false;
    return !!root.getElementById(tab + "_gallery")?.querySelector(".thumbnail-item img, img[data-testid='detailed-image']");
}

function forgeReuseSeedArgs(tab, generationInfo) {
    const record = generationRecovery[tab]?.record;
    if (record && forgePrimaryLiveWanted(tab, record.token)) {
        const gallery = completedGalleries[tab];
        const card = gallery?.cards.get(gallery.selectedId);
        // While a new task is active or awaiting delivery, the native
        // generation_info can still belong to the previous task.
        if (gallery?.state.token !== record.token || !gallery.hasCard(card)) return ["", -1];
        return [JSON.stringify({infotexts: [card.entry.infotext]}), 0];
    }
    return [generationInfo, selected_gallery_index_id(tab + "_gallery")];
}

function completedGallery(tab) {
    if (!completedGalleries[tab]) completedGalleries[tab] = new ForgeCompletedGallery(tab, {
        visible: () => document.visibilityState !== "hidden" && navigator.onLine !== false,
        enabled: () => !getUIOption("do_not_show_images", false) &&
            (forgeLiveResultsMode() === "forge" || forgePrimaryLiveWanted(tab)),
        primary: forgePrimaryLiveWanted,
        nativeDelivered: forgeNativeGalleryDelivered,
        secondary: () => forgeLiveResultsMode() === "forge", // independent completed gallery in Forge mode
        anchor: name => gradioApp().getElementById(name + "_gallery_container"),
        action: forgeDispatchCompletedAction,
        readPage: (name, token) => {
            const saved = forgeWorkspaceStore().read("completed-page:" + name);
            return saved?.token === token && Number.isInteger(saved.page) ? saved.page : -1;
        },
        writePage: (name, token, page) => forgeWorkspaceStore().write("completed-page:" + name, {token, page}),
    });
    return completedGalleries[tab];
}

function recoveryController(tab) {
    if (!generationRecovery[tab]) {
        generationRecovery[tab] = new ForgeGenerationRecovery(tab, {
            read(name) { return forgeWorkspaceStore().read("result:" + name); },
            write(name, record, baseline, selectPage, newTask) { return forgeWorkspaceStore().writeResult(name, record, baseline, selectPage, newTask); },
            token() {
                const bytes = new Uint8Array(32);
                window.crypto.getRandomValues(bytes);
                const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
                const mobile = window.matchMedia("(max-width: 700px), (pointer: coarse)").matches;
                return "task(" + hex.slice(0, 32) + "." + hex.slice(32) + forgeGalleryTokenSuffix(forgeGalleryMode(tab), mobile) + ")";
            },
            visible: () => document.visibilityState !== "hidden" && navigator.onLine !== false,
            buttons(name, busy, restore) {
                showSubmitButtons(name, !busy);
                if (!busy) forgeControlMessage(name, "");
                showRestoreProgressButton(name, restore);
            },
            notify(name, record) {
                completedGallery(name).refresh();
                document.dispatchEvent(new CustomEvent("forge-generation-complete", {
                    detail: {tab: name, total: record.total || 0}
                }));
            },
            pager(name, record, restoring) {
                const gallery = completedGallery(name);
                gallery.setTask(record?.token || null);
                gallery.reconcile();
                renderMobilePager(name, record, restoring);
            },
            hasReceipt(name, token) {
                const log = gradioApp().getElementById("html_log_" + name);
                const marker = log?.querySelector("[data-forge-result]");
                return !!marker?.getAttribute("data-forge-result")?.includes(":" + token + ":");
            },
            readStats(name, token) {
                const log = gradioApp().getElementById("html_log_" + name);
                const marker = log?.querySelector("[data-forge-result]");
                if (!marker || !marker.getAttribute("data-forge-result")?.includes(":" + token + ":")) return "";
                return log.querySelector(".performance")?.textContent?.trim() || "";
            },
            stats(name, stats, warning, token) {
                const log = gradioApp().getElementById("html_log_" + name);
                if (!log) return;
                let fallback = log.parentElement?.querySelector(".forge-recovery-stats[data-tab='" + name + "']");
                const marker = log.querySelector("[data-forge-result]");
                const current = marker?.getAttribute("data-forge-result")?.includes(":" + token + ":");
                const hasStats = current && log.querySelector(".performance .time");
                const message = [hasStats ? "" : stats, warning,
                    forgeWorkspaceStorageWarning ? "Browser storage is full or unavailable; recovery may not survive a full reload." : ""].filter(Boolean).join(" ");
                if (!message) {
                    if (fallback) fallback.remove();
                    return;
                }
                if (!fallback) {
                    fallback = document.createElement("div");
                    fallback.className = "forge-recovery-stats";
                    fallback.dataset.tab = name;
                    log.after(fallback);
                }
                // Never inject HTML supplied by a status response.
                if (fallback.textContent !== message) fallback.textContent = message;
            },
            later: (fn, ms) => setTimeout(fn, ms),
            cancelTimer: id => clearTimeout(id),
            watch(name, token, done) {
                const container = gradioApp().getElementById(name + "_gallery_container");
                const gallery = gradioApp().getElementById(name + "_gallery");
                if (!container) {
                    const timer = setTimeout(() => done(null), 0);
                    return () => clearTimeout(timer);
                }
                const completed = completedGallery(name);
                const controller = generationRecovery[name];
                const record = controller?.record;
                const observe = response => {
                    controller?.rememberServer(token, response);
                    completed.observe(token, response?.completed_gallery);
                };
                completed.setTask(token);
                completed.resume();
                return requestProgress(forgePublicTask(token), container, gallery, response => {
                    observe(response);
                    done(response);
                }, observe, forgeRecoveryGrace(record), {token, tab: name, serverInstance: record?.serverInstance});
            },
            restore(name) {
                const element = gradioApp().getElementById(name + "_restore_progress");
                const button = element?.matches("button") ? element : element?.querySelector("button");
                if (!button) return false;
                button.click();
                return true;
            },
        });
    }
    return generationRecovery[tab];
}

async function submitGeneration(tab, args, upscale = false, workspaceFields = []) {
    const res = Array.from(args);
    if (typeof forgePresetReady === "function" && !forgePresetReady()) {
        res[0] = "forge-workspace-no-submit";
        forgeEnsurePresetHydration();
        return res;
    }
    if (typeof forgeWorkspaceStore !== "function" || typeof ForgeGenerationRecovery !== "function" || typeof ForgeCompletedGallery !== "function") {
        // An unrelated failed script load must not make native Generate
        // unusable; explicit submits can still use the legacy task path.
        const id = randomId();
        const container = gradioApp().getElementById(tab + "_gallery_container");
        if (container) {
            showSubmitButtons(tab, false);
            requestProgress(id, container, gradioApp().getElementById(tab + "_gallery"), () => showSubmitButtons(tab, true));
        }
        res[0] = id;
        if (upscale) res[2] = selected_gallery_index();
        return res;
    }
    const controller = recoveryController(tab);
    forgeRestoreDraft(tab);
    if (!forgeWorkspaceDraftReady(tab)) {
        res[0] = "forge-workspace-no-submit";
        forgeWorkspaceDraftMessage(tab, "Restoring saved generation settings. Generate is temporarily blocked.");
        return res;
    }
    res[0] = await forgeWorkspaceSubmitClaim(tab, () => {
        if (!forgeWorkspaceDraftReady(tab)) return "forge-workspace-no-submit";
        const token = controller.tryBegin();
        if (token !== "forge-workspace-no-submit") {
            // A private submission must publish its head before releasing
            // the mutex. A session-only write cannot coordinate other tabs.
            if (forgeWorkspaceEnabled() && !forgeWorkspaceStore().hasDurableResult(tab, token)) {
                controller.abortUnsubmitted(token);
                forgeWorkspaceDraftMessage(tab, "Browser storage could not save this workspace. Free storage or disable persistent workspace recovery before generating.");
                return "forge-workspace-no-submit";
            }
            forgeWorkspaceSubmitted(tab, workspaceFields, res);
        }
        return token;
    });
    if (upscale) res[2] = selected_gallery_index();
    return res;
}

// Retain the legacy JS entry points for extensions. Native events pass an
// explicit input count instead of guessing how many output values follow.
function legacyGenerationSubmit(tab, args, upscale = false) {
    showSubmitButtons(tab, false);
    const id = randomId();
    const container = gradioApp().getElementById(tab + "_gallery_container");
    if (container) requestProgress(id, container, gradioApp().getElementById(tab + "_gallery"), () => showSubmitButtons(tab, true));
    const res = create_submit_args(args, upscale ? 4 : 5);
    res[0] = id;
    if (upscale) res[2] = selected_gallery_index();
    return res;
}
function submit() { return legacyGenerationSubmit("txt2img", arguments); }
function submit_txt2img_upscale() { return legacyGenerationSubmit("txt2img", arguments, true); }
function submit_img2img() { return legacyGenerationSubmit("img2img", arguments); }

function submit_extras() {
    showSubmitButtons("extras", false);

    const id = randomId();

    requestProgress(
        id,
        gradioApp().getElementById("extras_gallery_container"),
        gradioApp().getElementById("extras_gallery"),
        function () {
            showSubmitButtons("extras", true);
        },
    );

    const res = create_submit_args(arguments, 3);
    res[0] = id;
    return res;
}

function restoreProgressTxt2img() { return [recoveryController("txt2img").requestRestore()]; }
function restoreProgressImg2img() { return [recoveryController("img2img").requestRestore()]; }

function renderMobilePager(tab, record, restoring) {
    const root = gradioApp();
    const gallery = root.getElementById(tab + "_gallery");
    if (!gallery) return;
    let bar = root.getElementById(tab + "_mobile_pager");
    const show = record?.pages > 1 && record.layoutOverride !== "full";
    if (!show) {
        bar?.remove();
        return;
    }
    if (!bar) {
        bar = document.createElement("div");
        bar.id = tab + "_mobile_pager";
        bar.className = "forge-mobile-pager forge-gallery-pager";
        bar.setAttribute("role", "group");
        bar.setAttribute("aria-label", "Result gallery pages");
        const prev = document.createElement("button"), next = document.createElement("button"), label = document.createElement("span");
        prev.type = next.type = "button";
        prev.className = next.className = "forge-gallery-button";
        prev.textContent = "‹";
        next.textContent = "›";
        prev.setAttribute("aria-label", "Previous result page");
        next.setAttribute("aria-label", "Next result page");
        label.className = "forge-gallery-page-label";
        prev.addEventListener("click", () => {
            const c = recoveryController(tab);
            c.changePage(c.record.page - 1);
        });
        next.addEventListener("click", () => {
            const c = recoveryController(tab);
            c.changePage(c.record.page + 1);
        });
        bar.append(prev, label, next);
    }
    if (bar.previousElementSibling !== gallery) gallery.after(bar);
    const label = (restoring ? "Loading page " : "Page ") + (record.page + 1) + " / " + record.pages + " (" + record.total + " images)";
    if (bar.children[1].textContent !== label) bar.children[1].textContent = label;
    const prevDisabled = !!restoring || !!record.terminal || record.page === 0;
    const nextDisabled = !!restoring || !!record.terminal || record.page + 1 >= record.pages;
    if (bar.children[0].disabled !== prevDisabled) bar.children[0].disabled = prevDisabled;
    if (bar.children[2].disabled !== nextDisabled) bar.children[2].disabled = nextDisabled;
}

function observeGenerationReceipts(tabs = ["txt2img", "img2img"]) {
    if (!recoveryScriptsReady || typeof forgeWorkspaceStore !== "function") return;
    for (const tab of tabs) {
        const log = gradioApp().getElementById("html_log_" + tab);
        const marker = log?.querySelector("[data-forge-result]");
        if (marker) {
            const page = marker.hasAttribute("data-forge-page") ? {
                page: Number(marker.dataset.forgePage), pages: Number(marker.dataset.forgePages),
                total: Number(marker.dataset.forgeTotal)
            } : null;
            const c = recoveryController(tab);
            c.receive(marker.getAttribute("data-forge-result"), page, marker.dataset.forgeLayout || null);
            const pending = forgeGalleryPendingLayouts[tab];
            if (pending && pending.token !== c.record?.token) delete forgeGalleryPendingLayouts[tab];
            else if (pending && c.record?.delivered && c.record.serverDone && !c.restoring && !c.record.terminal) {
                delete forgeGalleryPendingLayouts[tab];
                c.changeLayout(pending.layout);
            }
            if (typeof forgeCompleteModalPage === "function") forgeCompleteModalPage(tab);
        }
        const controller = generationRecovery[tab];
        controller?.refreshStats();
        if (controller) renderMobilePager(tab, controller.record, controller.restoring);
        completedGalleries[tab]?.reconcile();
        const gallery = gradioApp().getElementById(tab + "_gallery");
        if (recoveryOptionsReady && typeof forgeGalleryTokenSuffix === "function") renderGalleryMode(tab);
        if (gallery) {
            for (const img of gallery?.querySelectorAll(".thumbnail-item img") || []) {
                if (img.loading !== "lazy") img.loading = "lazy";
                if (img.decoding !== "async") img.decoding = "async";
            }
        }
    }
}

// Gradio may mount a generation tab after onUiLoaded has fired, or
// replace the gallery during hydration. Reconnect once per mounted node.
const recoveryMounts = {};
let recoveryMountTimer = null;
let recoveryOptionsReady = false;
let recoveryScriptsReady = false;

function forgeStartupStage({scriptsReady, presetReady, presetFailed, optionsReady, draftReady}) {
    if (!presetReady && presetFailed) return "failed";
    if (!scriptsReady) return "scripts";
    if (!presetReady) return "preset";
    if (!optionsReady) return "settings";
    if (!draftReady) return "workspace";
    return "ready";
}

const forgeStartupMessages = {
    scripts: "Initializing WebUI… Loading interface scripts.",
    preset: "Initializing WebUI… Preparing preset and model controls.",
    settings: "Initializing WebUI… Loading settings.",
    workspace: "Initializing WebUI… Restoring saved generation settings.",
    failed: "WebUI initialization failed. Check the server log or retry the connection.",
    ready: "WebUI ready.",
};

function forgeSyncStartupIndicator() {
    const root = gradioApp();
    const notice = root.getElementById("forge_startup_notice")?.querySelector(".forge-startup-notice");
    if (!notice) return;
    const presetReady = !!root.querySelector("#forge_preset_hydrated [data-forge-preset-ready]");
    const presetFailed = !!root.querySelector("#forge_preset_hydrated [data-forge-preset-error]") ||
        (typeof forgePresetStartup !== "undefined" && !!forgePresetStartup?.failed);
    const current = get_uiCurrentTabContent()?.id;
    const tab = current === "tab_txt2img" ? "txt2img" : current === "tab_img2img" ? "img2img" : null;
    // Do not keep the banner open for a hidden generation tab or claim
    // readiness before the visible generation tab has restored its draft.
    const draftReady = !tab || (typeof forgeWorkspaceDraftReady === "function" && forgeWorkspaceDraftReady(tab));
    const stage = forgeStartupStage({scriptsReady:recoveryScriptsReady, presetReady, presetFailed,
        optionsReady:recoveryOptionsReady, draftReady});
    const message = notice.querySelector(".forge-startup-message");
    const retry = notice.querySelector(".forge-startup-retry");
    if (notice.dataset.forgeStartupStage !== stage) notice.dataset.forgeStartupStage = stage;
    if (message && message.textContent !== forgeStartupMessages[stage]) message.textContent = forgeStartupMessages[stage];
    if (retry) {
        if (retry.hidden !== (stage !== "failed")) retry.hidden = stage !== "failed";
        if (!retry.dataset.forgeBound) {
            retry.dataset.forgeBound = "1";
            retry.addEventListener("click", () => {
                const target = typeof forgePresetRetryURL === "function" ? forgePresetRetryURL(location.href, true) : location.href;
                if (target && target !== location.href) location.replace(target);
                else location.reload();
            });
        }
    }
}

function restoreProgressAfterPageResume(reload = false) {
    if (document.visibilityState === "hidden" || navigator.onLine === false) {
        for (const controller of Object.values(generationRecovery)) controller.background();
        for (const gallery of Object.values(completedGalleries)) gallery.pause();
        return;
    }
    forgeSyncStartupIndicator();
    if (!recoveryScriptsReady || typeof forgeWorkspaceStore !== "function") return;
    // Hydration must not depend on the options or recovery mounts being ready:
    // the native Gradio session has to initialize its schema first.
    forgeEnsurePresetHydration();
    forgeSyncStartupIndicator();
    if (!recoveryOptionsReady) return;
    observeGenerationReceipts();
    for (const tab of ["txt2img", "img2img"]) {
        const root = gradioApp();
        const container = root.getElementById(tab + "_gallery_container");
        const button = root.getElementById(tab + "_generate");
        const restore = root.getElementById(tab + "_restore_progress");
        if (!container?.isConnected || !button?.isConnected || !restore?.isConnected) continue;
        const first = !recoveryMounts[tab], replaced = recoveryMounts[tab] !== container;
        recoveryMounts[tab] = container;
        forgeRestoreDraft(tab);
        const controller = recoveryController(tab);
        const gallery = completedGallery(tab);
        gallery.setTask(controller.record?.token || null);
        if (replaced && !first) controller.background();
        controller.resume(first || reload || replaced);
        gallery.resume();
        showRestoreProgressButton(tab, !!controller.record);
    }
    forgeRestoreView();
    forgeRenderWorkspaceChooser();
    forgeSyncStartupIndicator();
}

function reconcileRecoveryMounts() {
    if (!recoveryScriptsReady || typeof forgeWorkspaceStore !== "function") {
        forgeSyncStartupIndicator();
        return;
    }
    forgeEnsurePresetHydration();
    forgeSyncStartupIndicator();
    if (!recoveryOptionsReady || recoveryMountTimer !== null) return;
    const root = gradioApp();
    if (["txt2img", "img2img"].every(tab => recoveryMounts[tab] && recoveryMounts[tab] === root.getElementById(tab + "_gallery_container") && forgeWorkspaceDraftReady(tab))) return;
    recoveryMountTimer = setTimeout(() => {
        recoveryMountTimer = null;
        restoreProgressAfterPageResume();
    }, 80);
}

onUiUpdate(reconcileRecoveryMounts);
onUiTabChange(forgeSyncStartupIndicator);
// Reconcile only generation panels touched by a DOM update. Full scans
// still run at startup, recovery, and explicit option changes.
const forgeReceiptTabs = new Set();
let forgeReceiptTimer = null;
onUiUpdate(records => {
    for (const tab of ["txt2img", "img2img"]) {
        if (forgeUiMutationTouches(records, `#html_log_${tab}, #${tab}_gallery_container, #${tab}_gallery, #image_buttons_${tab}`))
            forgeReceiptTabs.add(tab);
    }
    if (!forgeReceiptTabs.size || forgeReceiptTimer !== null) return;
    forgeReceiptTimer = setTimeout(() => {
        forgeReceiptTimer = null;
        const tabs = Array.from(forgeReceiptTabs);
        forgeReceiptTabs.clear();
        observeGenerationReceipts(tabs);
    }, 0);
});
onOptionsChanged(() => {
    for (const tab of ["txt2img", "img2img"]) {
        const gallery = completedGalleries[tab];
        if (!gallery) continue;
        gallery.reconcile();
        if (gallery.env.enabled()) gallery.refresh();
        if (recoveryOptionsReady) renderGalleryMode(tab);
    }
});
onOptionsAvailable(() => {
    recoveryOptionsReady = true;
    restoreProgressAfterPageResume();
});
window.addEventListener("forge-scripts-ready", () => {
    recoveryScriptsReady = true;
    // The legacy one-shot onUiLoaded hook may have fired before ui.js was
    // fetched. Load settings here as well, without duplicate subscriptions.
    if (!Object.keys(opts).length) load_webui_settings();
    if (getUIOption("forge_persist_workspace", null) !== null) recoveryOptionsReady = true;
    restoreProgressAfterPageResume();
});
document.addEventListener("visibilitychange", () => restoreProgressAfterPageResume());
window.addEventListener("pageshow", event => restoreProgressAfterPageResume(event.persisted));
window.addEventListener("online", () => restoreProgressAfterPageResume());
window.addEventListener("focus", () => restoreProgressAfterPageResume());
window.addEventListener("offline", () => restoreProgressAfterPageResume());
window.addEventListener("pagehide", () => {
    for (const controller of Object.values(generationRecovery)) controller.background();
    for (const gallery of Object.values(completedGalleries)) gallery.pause();
});

const forgeTabWidths = new WeakMap();
const forgeTabSelections = new WeakMap();
const forgeTabObservers = new WeakMap();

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
    // Every native Gradio tab bar, including nested generation/Extra
    // Networks tabs. Only the Settings page's custom sidebar is exempt.
    for (const wrapper of root.querySelectorAll(".tab-wrapper")) {
        if (wrapper.parentElement?.id === "settings") continue;
        const measure = wrapper.querySelector(":scope > .tab-container.visually-hidden");
        const nav = wrapper.querySelector(":scope > .tab-container[role='tablist']");
        if (!measure || !nav || !wrapper.getClientRects().length) continue;
        wrapper.classList.add("forge-scroll-tabs");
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
        if (!ready) {
            // Preserve preset visibility in Gradio's fallback menu.
            if (wrapper.parentElement.id === "tabs") {
                const preset = root.querySelector("#forge_preset_architecture [data-forge-architecture]")?.dataset.forgeArchitecture;
                const presets = {"LTX Video":"ltx2", "Ideogram 4":"ideogram"};
                for (const button of wrapper.querySelectorAll(":scope > .overflow-menu > .overflow-dropdown > button")) {
                    const required = presets[button.textContent.trim()];
                    if (required && preset) {
                        const display = required === preset ? "" : "none";
                        if (button.style.display !== display) button.style.display = display;
                    }
                }
            }
            continue;
        }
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

/**
 * Configure the width and height elements on `tabname` to accept
 * pasting of resolutions in the form of "width x height".
 */
function setupResolutionPasting(tabname) {
    const width = gradioApp().querySelector(`#${tabname}_width input[type=number]`);
    const height = gradioApp().querySelector(`#${tabname}_height input[type=number]`);
    if (!width || !height) return;
    for (const el of [width, height]) {
        if (el.dataset.forgeResolutionPaste === "1") continue;
        el.dataset.forgeResolutionPaste = "1";
        el.addEventListener("paste", function (event) {
            // Either number field can be replaced by a Gradio remount.
            const width = gradioApp().querySelector(`#${tabname}_width input[type=number]`);
            const height = gradioApp().querySelector(`#${tabname}_height input[type=number]`);
            if (!width || !height) return;
            const pasteData = event.clipboardData.getData("text/plain");
            const parsed = pasteData.match(/^\s*(\d+)\D+(\d+)\s*$/);
            if (parsed) {
                width.value = parsed[1];
                height.value = parsed[2];
                updateInput(width);
                updateInput(height);
                event.preventDefault();
            }
        });
    }
}

/**
 * Allow the user to click on the Style name in order to deselect it just like Gradio 3
 */
function restoreStyleDeselection(tabname) {
    const dropdown = gradioApp().getElementById(`${tabname}_styles`);
    if (!dropdown || dropdown.dataset.forgeStyleDeselect === "1") return;
    dropdown.dataset.forgeStyleDeselect = "1";
    dropdown.addEventListener("click", (e) => {
        const target = e.target;
        // Gradio can render the remove control as a <button> or a <div>.
        // Never swallow its native click, or consume a token click when
        // the remove control is absent.
        if (target?.closest?.(".token-remove")) return;
        const style = target?.closest?.(".token");
        const remove = style?.querySelector(".token-remove");
        if (!remove || typeof remove.click !== "function") return;
        remove.click();
        e.preventDefault();
        e.stopPropagation();
    });
}

function forgeSetupParameterControls() {
    for (const tab of ["txt2img", "img2img"]) {
        setupResolutionPasting(tab);
        restoreStyleDeselection(tab);
    }
}

onUiLoaded(function () {
    setTimeout(() => restoreProgressAfterPageResume(), 0);
    forgeSetupParameterControls();
    load_webui_settings();
});
onAfterUiUpdate(forgeSetupParameterControls);
window.addEventListener("forge-scripts-ready", forgeSetupParameterControls);

function modelmerger() {
    const id = randomId();
    requestProgress(id, gradioApp().getElementById("modelmerger_results_panel"), null, function () { });

    const res = create_submit_args(arguments, 5);
    res[0] = id;
    return res;
}

function ask_for_style_name(_, prompt_text, negative_prompt_text) {
    const name = prompt("Style name:");
    return [name, prompt_text, negative_prompt_text];
}

function confirm_clear_prompt(prompt, negative_prompt) {
    if (confirm("Delete prompt?")) {
        prompt = "";
        negative_prompt = "";
    }

    return [prompt, negative_prompt];
}

let forgeSettingsTextarea = null;
let forgeSettingsRetry = null;
function load_webui_settings() {
    const json_elem = gradioApp().getElementById("settings_json");
    const textarea = json_elem?.querySelector("textarea");
    if (textarea && forgeSettingsTextarea === textarea) return;
    let values = null;
    try { values = JSON.parse(textarea?.value || "null"); } catch (_) {}
    if (!textarea || !values || typeof values !== "object" || Array.isArray(values) || !Object.keys(values).length) {
        if (forgeSettingsRetry === null) forgeSettingsRetry = setTimeout(() => {
            forgeSettingsRetry = null;
            load_webui_settings();
        }, 100);
        return;
    }
    forgeSettingsTextarea = textarea;
    opts = values;

    executeCallbacks(optionsAvailableCallbacks); // global optionsAvailableCallbacks
    executeCallbacks(optionsChangedCallbacks); // global optionsChangedCallbacks

    Object.defineProperty(textarea, "value", {
        set: function (newValue) {
            const valueProp = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
            const oldValue = valueProp.get.call(textarea);
            valueProp.set.call(textarea, newValue);

            if (oldValue != newValue) {
                try {
                    const next = JSON.parse(textarea.value);
                    if (!next || typeof next !== "object" || Array.isArray(next) || !Object.keys(next).length) return;
                    opts = next;
                } catch (_) {
                    // Gradio can temporarily replace the settings value with
                    // an empty or incomplete payload while remounting.
                    return;
                }
            }

            executeCallbacks(optionsChangedCallbacks);
        },
        get: function () {
            const valueProp = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
            return valueProp.get.call(textarea);
        },
    });

    json_elem.parentElement.style.display = "none";
}

onOptionsChanged(function () {
    const elem = gradioApp().getElementById("sd_checkpoint_hash");
    const sd_checkpoint_hash = opts.sd_checkpoint_hash || "";
    const shorthash = sd_checkpoint_hash.substring(0, 10);

    if (elem && elem.textContent != shorthash) {
        elem.textContent = shorthash;
        elem.title = sd_checkpoint_hash;
        elem.href = "https://civitai.com/search/models?query=" + sd_checkpoint_hash;
    }
});

let txt2img_textarea = undefined;
let img2img_textarea = undefined;

let isReloading = false;

function restart_reload() {
    document.body.style.backgroundColor = "var(--background-fill-primary)";
    document.body.innerHTML =
        '<h1 style="font-family:monospace;margin-top:20%;color:lightgray;text-align:center;">Reloading...</h1>';
    const requestPing = function () {
        requestGet(
            "./internal/ping",
            {},
            function (data) {
                location.reload();
            },
            function () {
                setTimeout(requestPing, 500);
            },
        );
    };

    setTimeout(requestPing, 2000);
    isReloading = true;
    return [];
}

window.addEventListener("beforeunload", (e) => {
    if (isReloading || !opts.confirm_leave) return;
    e.preventDefault();
    e.returnValue = "";
});

// Simulate an `input` DOM event for Gradio Textbox component. Needed after you edit its contents in javascript,
// otherwise your edits will only visible on web page and not sent to python.
function updateInput(target) {
    const e = new Event("input", { bubbles: true });
    Object.defineProperty(e, "target", { value: target });
    target.dispatchEvent(e);
}

function selectCheckpoint(name, vaeTE) {
    const root = gradioApp();
    const checkpointField = root.getElementById("change_checkpoint_text");
    const input = checkpointField?.matches?.("input, textarea")
        ? checkpointField : checkpointField?.querySelector("input, textarea");
    const modulesField = vaeTE ? root.getElementById("change_modules_text") : null;
    const modules = modulesField?.matches?.("input, textarea")
        ? modulesField : modulesField?.querySelector("input, textarea");
    // Do not submit a stale checkpoint/VAEs when Gradio remounts the fields.
    if (!input || (vaeTE && !modules)) {
        console.warn("Checkpoint selection unavailable: model inputs are not ready.");
        return false;
    }
    input.value = name;
    updateInput(input);

    if (vaeTE) {
        modules.value = JSON.stringify(vaeTE);
        updateInput(modules);
    }

    return forgeClickGradioButton("change_checkpoint");
}

function currentImg2imgSourceResolution(w, h, r) {
    const root = gradioApp();
    const mode = forgeSelectedTabId("mode_img2img");
    const sources = {img2img_image:"img2img_image", img2img_sketch:"img2img_sketch",
        inpaint:"img2maskimg", inpaint_sketch:"inpaint_sketch", inpaint_upload:"img_inpaint_base"};
    const source = sources[mode] && root.getElementById(sources[mode]);
    const img = source?.querySelector("img.forge-image, img:not([aria-hidden='true'])");
    // Report original pixels. The backend rounds the scaled size once.
    // A blank canvas's 1x1 backing surface is not an uploaded image.
    const width = img?.naturalWidth || 0, height = img?.naturalHeight || 0;
    return [width, height, r];
}

function currentImg2imgDetectedResolution(w, h) {
    const [width, height] = currentImg2imgSourceResolution(w, h);
    if (!width || !height) return [0, 0];
    const step = Number(getUIOption("res_step", 64)) || 64;
    const align = value => Math.max(64, Math.min(2048, sRound(value, step)));
    return [align(width), align(height)];
}

function updateImg2imgResizeToTextAfterChangingImage() {
    // At the time this is called from gradio, the image has no yet been replaced.
    // There may be a better solution, but this is simple and straightforward so I'm going with it.

    setTimeout(function () {
        forgeClickGradioButton("img2img_update_resize_to");
    }, 500);

    return [];
}

function setRandomSeed(elem_id) {
    const input = gradioApp().querySelector("#" + elem_id + " input, #" + elem_id + " textarea");
    if (!input) return [];

    input.value = "-1";
    updateInput(input);
    return [];
}

function switchWidthHeight(tabname) {
    const width = gradioApp().querySelector("#" + tabname + "_width input[type=number]");
    const height = gradioApp().querySelector("#" + tabname + "_height input[type=number]");
    if (!width || !height) return [];

    const tmp = width.value;
    width.value = height.value;
    height.value = tmp;

    updateInput(width);
    updateInput(height);
    return [];
}

let onEditTimers = {};

// calls func after afterMs milliseconds has passed since the input elem has been edited by user
function onEdit(editId, elem, afterMs, func) {
    const edited = function () {
        const existingTimer = onEditTimers[editId];
        if (existingTimer) clearTimeout(existingTimer);
        onEditTimers[editId] = setTimeout(func, afterMs);
    };

    elem.addEventListener("input", edited);

    return edited;
}

onOptionsAvailable(function () {
    const value = opts.gallery_height || "";
    const height = typeof value === "number" ? `${value}px` : value;
    if (typeof height === "string" && height.trim().toLowerCase() !== "auto" && CSS.supports("min-height", height)) {
        document.documentElement.style.setProperty("--gallery-height", height);
    } else {
        document.documentElement.style.removeProperty("--gallery-height");
    }
});
