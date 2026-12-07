// A non-secret workspace ID survives a browser discard in the URL.
// Private capabilities and drafts stay in the same-origin browser storage.
class ForgeWorkspaceStore {
    constructor(env) {
        this.env = env;
        const url = new URL(env.href());
        const existing = url.searchParams.get("forge_workspace");
        const valid = typeof existing === "string" && /^[0-9a-f]{32}$/.test(existing);
        this.id = valid ? existing : env.id();
        this.prefix = "forge.workspace.v1:" + encodeURIComponent(url.pathname) + ":" + this.id + ":";
        if (!valid && env.enabled()) {
            url.searchParams.set("forge_workspace", this.id);
            try { env.replace(url.href); } catch (_) { /* session fallback */ }
        }
        // Migrate a live pre-upgrade tab's own session record only. Never
        // discover a different workspace merely because it shares an origin.
        if (!valid) {
            for (const tab of ["txt2img", "img2img"]) {
                const legacy = this.parse(this.get("session", "forge_result_" + tab));
                if (legacy && typeof legacy.token === "string") this.write("result:" + tab, legacy);
                this.remove("session", "forge_result_" + tab);
            }
        }
    }

    parse(raw) {
        if (typeof raw !== "string" || raw.length > 262144) return null;
        try { return JSON.parse(raw); } catch (_) { return null; }
    }

    get(kind, key) {
        try { return this.env.storage(kind).getItem(key); } catch (_) { return null; }
    }

    remove(kind, key) {
        try { this.env.storage(kind).removeItem(key); } catch (_) {}
    }

    read(name) {
        const key = this.prefix + name;
        const session = this.parse(this.get("session", key));
        const local = this.env.enabled() ? this.parse(this.get("local", key)) : null;
        // Prefer the newest copy; another tab explicitly opening the same
        // workspace can update the durable record while this tab is open.
        const item = local && (!session || local.updated >= session.updated) ? local : session;
        return item && Object.prototype.hasOwnProperty.call(item, "value") ? item.value : null;
    }

    write(name, value) {
        const key = this.prefix + name;
        let raw;
        try { raw = JSON.stringify({updated: this.env.now(), value}); } catch (_) { return false; }
        if (raw.length > 262144) return false;
        let saved = false;
        try { this.env.storage("session").setItem(key, raw); saved = true; } catch (_) {}
        if (this.env.enabled()) {
            try { this.env.storage("local").setItem(key, raw); saved = true; }
            catch (_) { this.env.warn?.(); }
        } else {
            this.remove("local", key);
        }
        return saved;
    }

    clearDurable() {
        try {
            const storage = this.env.storage("local");
            for (let i = storage.length - 1; i >= 0; i--) {
                const key = storage.key(i);
                if (key?.startsWith(this.prefix)) storage.removeItem(key);
            }
        } catch (_) {}
    }
}

function forgeRandomWorkspaceId() {
    const bytes = new Uint8Array(16);
    window.crypto.getRandomValues(bytes);
    return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

let forgeWorkspace = null;
let forgeWorkspaceStorageWarning = false;
function forgeWorkspaceStore() {
    if (!forgeWorkspace) forgeWorkspace = new ForgeWorkspaceStore({
        href: () => window.location.href,
        replace: href => history.replaceState(history.state, "", href),
        id: forgeRandomWorkspaceId,
        storage: kind => kind === "local" ? window.localStorage : window.sessionStorage,
        enabled: () => getUIOption("forge_persist_workspace", true),
        now: () => Date.now(),
        warn: () => { forgeWorkspaceStorageWarning = true; },
    });
    return forgeWorkspace;
}

function forgeWorkspaceEnabled() {
    return getUIOption("forge_persist_workspace", true);
}

// Restore a view once after mounting. User interaction cancels retries so
// a late gallery response cannot scroll the user away from a new edit.
let forgeViewRestoring = false, forgeViewReady = false, forgeViewTimer = null;
function forgeViewNodes() {
    const root = gradioApp();
    return [root.getElementById("tabs"), root.getElementById("tab_txt2img"), root.getElementById("tab_img2img"), document.querySelector("gradio-app")];
}

function forgeSaveView() {
    if (!forgeWorkspaceEnabled() || !forgeViewReady || forgeViewRestoring) return;
    const button = get_uiCurrentTab();
    const value = {tab: button?.textContent?.trim() || "", y: window.scrollY,
        scroll: forgeViewNodes().map(node => node?.scrollTop || 0)};
    forgeWorkspaceStore().write("view", value);
}

function forgeRestoreView() {
    if (forgeViewReady || forgeViewRestoring || !forgeWorkspaceEnabled()) return;
    const root = gradioApp();
    const buttons = [...root.querySelectorAll("#tabs > .tab-wrapper > .tab-container[role='tablist'] > button[role='tab']")];
    if (!buttons.length) return;
    const saved = forgeWorkspaceStore().read("view");
    if (!saved) { forgeViewReady = true; return; }
    forgeViewRestoring = true;
    const tab = buttons.find(button => button.textContent.trim() === saved.tab && !button.disabled && button.offsetParent);
    if (tab && !tab.classList.contains("selected")) tab.click();
    let tries = 0;
    const apply = () => {
        if (!forgeViewRestoring) return;
        if (Number.isFinite(saved.y)) window.scrollTo(0, Math.max(0, saved.y));
        forgeViewNodes().forEach((node, i) => {
            const y = saved.scroll?.[i];
            if (node && Number.isFinite(y)) node.scrollTop = Math.max(0, y);
        });
        // Gallery height may grow when recovery delivers thumbnails.
        if (++tries < 12) forgeViewTimer = setTimeout(apply, 500);
        else { forgeViewRestoring = false; forgeViewReady = true; forgeViewTimer = null; }
    };
    forgeViewTimer = setTimeout(apply, 150);
}

function forgeFinishViewRestore() {
    if (!forgeViewRestoring) return;
    forgeViewRestoring = false;
    forgeViewReady = true;
    if (forgeViewTimer !== null) clearTimeout(forgeViewTimer);
    forgeViewTimer = null;
}

if (typeof document !== "undefined") {
    onUiTabChange(forgeSaveView);
    let scrollTimer = null;
    document.addEventListener("scroll", () => {
        if (!forgeViewReady || forgeViewRestoring || scrollTimer !== null) return;
        scrollTimer = setTimeout(() => { scrollTimer = null; forgeSaveView(); }, 150);
    }, true);
    for (const event of ["pointerdown", "touchstart", "wheel", "keydown"]) {
        document.addEventListener(event, forgeFinishViewRestore, {capture: true, passive: true});
    }
    window.addEventListener("pagehide", forgeSaveView);
    document.addEventListener("visibilitychange", () => { if (document.hidden) forgeSaveView(); });
    onOptionsChanged(() => {
        if (!forgeWorkspaceEnabled()) forgeWorkspace?.clearDurable();
    });
}

if (typeof module !== "undefined" && module.exports) module.exports = {ForgeWorkspaceStore};
