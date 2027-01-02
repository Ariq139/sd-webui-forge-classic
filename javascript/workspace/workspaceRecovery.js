// A non-secret workspace ID survives a browser discard in the URL.
// Private capabilities and drafts stay in the same-origin browser storage.
class ForgeWorkspaceStore {
    constructor(env) {
        this.env = env;
        const url = new URL(env.href());
        const existing = url.searchParams.get("forge_workspace");
        const valid = typeof existing === "string" && /^[0-9a-f]{32}$/.test(existing);
        this.root = "forge.workspace.v1:" + encodeURIComponent(url.pathname) + ":";
        this.deletedRoot = "forge.workspace.deleted.v1:" + encodeURIComponent(url.pathname) + ":";
        // Only locally known workspace URLs can resume saved browser state.
        // Copied URLs on another browser profile receive a new random ID.
        // Keep locally saved pre-upgrade workspaces available.
        const owned = valid && this.knownWorkspace(existing);
        this.id = owned ? existing : env.id();
        this.prefix = this.root + this.id + ":";
        this.isNew = !owned;
        this.revoked = false;
        this.rememberOwnership();
        if (!owned) {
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
        if (env.enabled()) this.prune();
    }

    workspaceIds(kind) {
        const ids = new Set();
        try {
            const storage = this.env.storage(kind);
            for (let i = 0; i < storage.length; i++) {
                const key = storage.key(i);
                if (!key?.startsWith(this.root)) continue;
                const rest = key.slice(this.root.length);
                if (/^[0-9a-f]{32}:/.test(rest)) ids.add(rest.slice(0, 32));
            }
        } catch (_) {}
        return ids;
    }

    isDeleted(id = this.id) {
        const key = this.deletedRoot + id;
        return this.get("local", key) !== null || this.get("session", key) !== null;
    }

    knownWorkspace(id) {
        return !this.isDeleted(id) && (this.workspaceIds("session").has(id) ||
            (this.env.enabled() && this.workspaceIds("local").has(id)));
    }

    rememberOwnership() {
        const key = this.prefix + "__owner";
        const raw = JSON.stringify({updated: this.env.now(), value: true});
        for (const kind of this.env.enabled() ? ["session", "local"] : ["session"]) {
            try {
                const storage = this.env.storage(kind);
                if (storage.getItem(key) === null) storage.setItem(key, raw);
            } catch (_) {}
        }
    }

    isRevoked() {
        return this.revoked || this.isDeleted();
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

    readValue(name) {
        if (this.isRevoked()) return null;
        const key = this.prefix + name;
        const session = this.parse(this.get("session", key));
        const local = this.env.enabled() ? this.parse(this.get("local", key)) : null;
        // Prefer the newest copy; another tab explicitly opening the same
        // workspace can update the durable record while this tab is open.
        const item = local && (!session || local.updated >= session.updated) ? local : session;
        return item && Object.prototype.hasOwnProperty.call(item, "value") ? item.value : null;
    }

    resultStateKey(tab, token) {
        return "result-state:" + tab + ":" + encodeURIComponent(token);
    }

    read(name) {
        const head = this.readValue(name);
        if (!name.startsWith("result:") || typeof head?.token !== "string") return head;
        const key = this.resultStateKey(name.slice(7), head.token);
        const record = {...(this.readValue(key) || head)};
        // Separate, write-once marks cannot be reverted by an overlapping
        // localStorage read/modify/write of the same token.
        for (const flag of ["serverDone", "delivered", "notified"]) {
            if (this.readValue(key + ":" + flag) === true) record[flag] = true;
        }
        const view = this.readValue(key + ":view");
        if (Number.isInteger(view)) record.page = view;
        return record;
    }

    hasDurableResult(tab, token) {
        return !this.isRevoked() && this.parse(this.get("local", this.prefix + "result:" + tab))?.value?.token === token;
    }

    pruneResultStates(tab, token) {
        const prefix = this.prefix + "result-state:" + tab + ":";
        const keep = this.prefix + this.resultStateKey(tab, token);
        for (const kind of ["session", "local"]) {
            if (this.parse(this.get(kind, this.prefix + "result:" + tab))?.value?.token !== token) continue;
            try {
                const storage = this.env.storage(kind);
                for (let i = storage.length - 1; i >= 0; i--) {
                    const key = storage.key(i);
                    if (key?.startsWith(prefix) && key !== keep && !key.startsWith(keep + ":")) this.remove(kind, key);
                }
            } catch (_) {}
        }
    }

    write(name, value) {
        if (this.isRevoked()) return false;
        this.rememberOwnership();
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

    writeResult(tab, record, baseline = null, selectPage = false, newTask = baseline === null) {
        if (typeof record?.token !== "string") return false;
        const key = "result:" + tab;
        const stateKey = this.resultStateKey(tab, record.token);
        const previous = this.read(key);
        if (!previous || previous.token !== record.token) {
            // Only the explicit submission path advances the durable head.
            // Old asynchronous callbacks write token-specific keys instead,
            // so even a concurrent stale write cannot replace a newer head.
            if (!newTask || (previous && (previous.startedAt || 0) >= (record.startedAt || 0))) return false;
            const saved = this.write(key, record);
            if (saved) this.pruneResultStates(tab, record.token);
            return saved;
        }
        // Completion, delivery and notification are irreversible for a token.
        // A controller writes only fields it actually changed since its last
        // snapshot; conflicting changes from another tab win over stale
        // callbacks. An explicit user page selection is the only view override.
        const merged = {...previous};
        const sameBaseline = baseline?.token === record.token;
        const stale = (previous.serverDone && !record.serverDone) ||
                      (previous.delivered && !record.delivered);
        for (const [field, value] of Object.entries(record)) {
            if (["token", "startedAt"].includes(field)) continue;
            if (["serverDone", "delivered", "notified"].includes(field)) {
                if (value === true || !(field in merged)) merged[field] = value;
                continue;
            }
            if (["page", "layoutOverride"].includes(field) && selectPage) {
                merged[field] = value;
                continue;
            }
            if (stale) continue;
            if (sameBaseline) {
                if (Object.is(value, baseline[field]) || !Object.is(previous[field], baseline[field])) continue;
            }
            merged[field] = value;
        }
        const saved = this.write(stateKey, merged);
        for (const flag of ["serverDone", "delivered", "notified"]) {
            if (merged[flag] === true && this.readValue(stateKey + ":" + flag) !== true) {
                this.write(stateKey + ":" + flag, true);
            }
        }
        if (selectPage && Number.isInteger(record.page)) this.write(stateKey + ":view", record.page);
        return saved;
    }

    // Only authoritative task responses can clear a saved pending flag.
    // Never infer completion from a network error, or from a young task
    // that has not yet registered on the server.
    reconcileSavedTask(id, tab, token, response, now = this.env.now()) {
        if (!/^[0-9a-f]{32}$/.test(id) || !["txt2img", "img2img"].includes(tab) || this.isDeleted(id)) return false;
        const prefix = this.root + id + ":";
        try {
            const storage = this.env.storage("local");
            const head = this.parse(storage.getItem(prefix + "result:" + tab));
            if (head?.value?.token !== token) return false;
            const key = prefix + this.resultStateKey(tab, token);
            const record = this.parse(storage.getItem(key))?.value || head.value;
            if (record.token !== token || record.serverDone || record.terminal ||
                    this.parse(storage.getItem(key + ":serverDone"))?.value === true) return false;
            const verdict = forgeSavedTaskStatus(record, response, now, head.updated);
            if (!verdict.done) return false;
            const next = {...record, serverDone: true, terminal: verdict.terminal,
                recover: !verdict.terminal && !record.delivered,
                warning: verdict.terminal ? "The previous generation is no longer recoverable. Check saved output files; it was not restarted." : ""};
            if (typeof response.result_stats === "string" && response.result_stats) next.stats = response.result_stats.slice(0, 2048);
            storage.setItem(key, JSON.stringify({updated: now, value: next}));
            storage.setItem(key + ":serverDone", JSON.stringify({updated: now, value: true}));
            return true;
        } catch (_) { return false; }
    }

    recent(includeEmpty = false) {
        const found = new Map();
        try {
            const storage = this.env.storage("local");
            for (let i = 0; i < storage.length; i++) {
                const key = storage.key(i);
                if (!key?.startsWith(this.root)) continue;
                const rest = key.slice(this.root.length);
                const id = rest.slice(0, 32);
                if (!/^[0-9a-f]{32}$/.test(id) || rest[32] !== ":" || this.isDeleted(id)) continue;
                const data = this.parse(storage.getItem(key));
                if (!data || !Number.isFinite(data.updated)) continue;
                const entry = found.get(id) || {id, updated: 0, active: false, keys: [], hasData: false, pending: []};
                entry.updated = Math.max(entry.updated, data.updated);
                entry.keys.push(key);
                const name = rest.slice(33);
                if (name !== "__owner") entry.hasData = true;
                if (name.startsWith("result:") && typeof data.value?.token === "string") {
                    const stateKey = this.root + id + ":" + this.resultStateKey(name.slice(7), data.value.token);
                    const state = this.parse(storage.getItem(stateKey))?.value || data.value;
                    const done = this.parse(storage.getItem(stateKey + ":serverDone"))?.value === true;
                    if (!done && !state.serverDone && !state.terminal) {
                        entry.active = true;
                        entry.pending.push({tab: name.slice(7), ...state, updated: data.updated});
                    }
                }
                found.set(id, entry);
            }
        } catch (_) {}
        return [...found.values()].filter(entry => includeEmpty || entry.hasData).sort((a, b) => b.updated - a.updated);
    }

    prune() {
        let inactive = 0;
        for (const entry of this.recent(true)) {
            if (entry.id === this.id || entry.active) continue;
            if (++inactive > 12 || this.env.now() - entry.updated > 7 * 86400000) {
                for (const key of entry.keys) this.remove("local", key);
            }
        }
    }

    deleteWorkspace(id = this.id) {
        if (!/^[0-9a-f]{32}$/.test(id)) return false;
        const prefix = this.root + id + ":";
        const tombstone = this.deletedRoot + id;
        // Mark deletion first so stale tabs cannot recreate a deleted draft
        // or task record. Tombstones contain only random workspace IDs.
        let durable = false, session = false;
        try {
            const storage = this.env.storage("local");
            storage.setItem(tombstone, "1");
            durable = storage.getItem(tombstone) === "1";
        } catch (_) {}
        if (!durable && this.env.enabled()) return false;
        try {
            const storage = this.env.storage("session");
            storage.setItem(tombstone, "1");
            session = storage.getItem(tombstone) === "1";
        } catch (_) {}
        if (!durable && !session) return false;
        if (id === this.id) this.revoked = true;
        let removed = true;
        for (const kind of ["local", "session"]) {
            try {
                const storage = this.env.storage(kind);
                for (let i = storage.length - 1; i >= 0; i--) {
                    const key = storage.key(i);
                    if (key?.startsWith(prefix)) storage.removeItem(key);
                }
            } catch (_) {
                if (kind === "local" && !this.env.enabled() && !durable) continue;
                removed = false;
            }
        }
        return removed;
    }

    deleteAllWorkspaces() {
        const ids = new Set([this.id, ...this.workspaceIds("local"), ...this.workspaceIds("session")]);
        let success = true;
        for (const id of ids) if (!this.deleteWorkspace(id)) success = false;
        return success;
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

function forgeSavedTaskStatus(record, response, now, updated = 0) {
    if (!response || !/^[0-9a-f]{32}$/.test(response.server_instance || "")) return {label: "Status unavailable"};
    if (response.active) return {label: "Generating"};
    if (response.queued) return {label: "Queued"};
    if (response.result_status === "ready") return {label: "Completed", done: true, terminal: false};
    if (["partial", "unavailable"].includes(response.result_status)) return {label: "Result unavailable", done: true, terminal: true};
    if (response.result_status === "unknown") {
        const since = Number.isFinite(record.startedAt) ? record.startedAt : updated;
        const restarted = /^[0-9a-f]{32}$/.test(record.serverInstance || "") && record.serverInstance !== response.server_instance;
        if (restarted || (Number.isFinite(since) && now - since >= 90000)) {
            return {label: "No active generation", done: true, terminal: true};
        }
        return {label: "Awaiting registration"};
    }
    return {label: "Awaiting server result"};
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

// IndexedDB readwrite transactions on one object store serialize across
// same-origin tabs, including insecure LAN HTTP where Web Locks may be absent.
// The callback is synchronous and persists the new head before returning;
// no lock is held while generation itself runs.
function forgeWithWorkspaceSubmitLock(factory, key, callback, timeout = 4000) {
    return new Promise(resolve => {
        let settled = false, db = null, transaction = null;
        const finish = result => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            try { db?.close(); } catch (_) {}
            resolve(result);
        };
        const timer = setTimeout(() => {
            try { transaction?.abort(); } catch (_) {}
            finish({ok: false});
        }, timeout);
        let open;
        try { open = factory.open("forge-workspace-submit-v1", 1); }
        catch (_) { finish({ok: false}); return; }
        open.onupgradeneeded = () => {
            if (!open.result.objectStoreNames.contains("claims")) open.result.createObjectStore("claims");
        };
        open.onerror = open.onblocked = () => finish({ok: false});
        open.onsuccess = () => {
            db = open.result;
            if (settled) { db.close(); return; }
            try {
                transaction = db.transaction("claims", "readwrite");
                transaction.onerror = transaction.onabort = () => finish({ok: false});
                const request = transaction.objectStore("claims").get(key);
                request.onsuccess = () => {
                    if (settled) return;
                    // No IDB data is modified. The readwrite transaction is
                    // only a cross-tab mutex for the localStorage decision.
                    try { finish({ok: true, value: callback()}); }
                    catch (_) { finish({ok: false}); }
                };
                request.onerror = () => finish({ok: false});
            } catch (_) { finish({ok: false}); }
        };
    });
}

async function forgeWorkspaceSubmitClaim(tab, callback) {
    const store = forgeWorkspaceStore();
    const guarded = () => {
        if (store.isRevoked()) {
            forgeWorkspaceDraftMessage(tab, "This workspace was cleared. Open a new workspace before generating.");
            return "forge-workspace-no-submit";
        }
        return callback();
    };
    if (!forgeWorkspaceEnabled()) return guarded();
    let factory;
    try { factory = window.indexedDB; } catch (_) {}
    const result = factory ? await forgeWithWorkspaceSubmitLock(factory, store.prefix + tab, guarded) : {ok: false};
    if (result.ok) return result.value;
    // Never fall back to an unlocked shared-workspace submit. Users may
    // disable persistent recovery to use the independent session path.
    forgeWorkspaceDraftMessage(tab, "Could not coordinate this workspace with other tabs. Try Generate again, or disable persistent workspace recovery if browser storage is unavailable.");
    return "forge-workspace-no-submit";
}

function forgeWorkspaceURL(id = null) {
    const url = new URL(window.location.href);
    if (id) url.searchParams.set("forge_workspace", id);
    else url.searchParams.delete("forge_workspace");
    url.searchParams.delete("forge_init_retry");
    return url.href;
}

async function forgeDeleteWorkspaces(id = null, all = false) {
    const store = forgeWorkspaceStore();
    const subject = all ? "all workspaces on this browser for this Forge instance" : "this workspace";
    if (!window.confirm("Clear " + subject + "? Saved prompts, gallery recovery and settings drafts will be removed. Running server jobs and saved output files will not be deleted or stopped.")) return;
    const clear = () => all ? store.deleteAllWorkspaces() : store.deleteWorkspace(id);
    let factory;
    try { factory = window.indexedDB; } catch (_) {}
    // Share the submission mutex with Generate. Its readwrite transaction
    // serializes all workspace keys in the same object store.
    const result = factory ? await forgeWithWorkspaceSubmitLock(factory, store.prefix, clear)
        : (!forgeWorkspaceEnabled() ? {ok: true, value: clear()} : {ok: false});
    if (!result.ok || !result.value) {
        window.alert("Could not fully clear workspace storage. Close other Forge tabs and try again, or clear this site's browser storage.");
        if (!store.isRevoked()) return;
    }
    if (all || id === store.id) window.location.replace(forgeWorkspaceURL());
    else forgeRenderWorkspaceChooser(true);
}

const forgeWorkspaceStatus = new Map();
let forgeWorkspaceStatusCheck = null;
let forgeWorkspaceStatusLast = 0;
async function forgeRefreshWorkspaceStatuses(force = false) {
    if (!forgeWorkspaceEnabled() || document.hidden || forgeWorkspaceStatusCheck ||
            (!force && Date.now() - forgeWorkspaceStatusLast < 15000)) return;
    const store = forgeWorkspaceStore();
    const pending = store.recent().flatMap(entry => entry.pending.map(record => ({id: entry.id, record})));
    if (!pending.length) return;
    forgeWorkspaceStatusLast = Date.now();
    const check = new AbortController();
    forgeWorkspaceStatusCheck = check;
    const timer = setTimeout(() => check.abort(), 15000);
    try {
        // Limit simultaneous requests. Tokens stay inside same-origin POSTs.
        for (let start = 0; start < pending.length && !check.signal.aborted; start += 4) {
            await Promise.all(pending.slice(start, start + 4).map(async ({id, record}) => {
                const publicId = typeof forgePublicTask === "function" ? forgePublicTask(record.token) : null;
                if (!publicId || !["txt2img", "img2img"].includes(record.tab)) return;
                let response = null;
                try {
                    const reply = await fetch("./internal/progress", {method: "POST", credentials: "same-origin",
                        cache: "no-store", headers: {"Content-Type": "application/json"}, signal: check.signal,
                        body: JSON.stringify({id_task: publicId, recovery_token: record.token, recovery_tab: record.tab, live_preview: false})});
                    if (reply.ok) response = await reply.json();
                } catch (_) {}
                const verdict = forgeSavedTaskStatus(record, response, Date.now(), record.updated);
                forgeWorkspaceStatus.set(record.token, {label: verdict.label, at: Date.now()});
                if (verdict.done) {
                    const reconcile = () => store.reconcileSavedTask(id, record.tab, record.token, response, Date.now());
                    let factory;
                    try { factory = window.indexedDB; } catch (_) {}
                    if (factory) await forgeWithWorkspaceSubmitLock(factory, store.root + id + ":" + record.tab, reconcile);
                }
            }));
        }
    } finally {
        clearTimeout(timer);
        forgeWorkspaceStatusCheck = null;
        forgeRenderWorkspaceChooser(true);
    }
}

function forgeWorkspaceStatusLabel(entry) {
    if (!entry.active) return "Saved";
    const labels = entry.pending.map(record => {
        const status = forgeWorkspaceStatus.get(record.token);
        return status && Date.now() - status.at < 30000 ? status.label : "Status unverified";
    });
    if (labels.includes("Generating")) return "Generating";
    if (labels.includes("Queued")) return "Queued";
    return labels[0] || "Status unverified";
}

function forgeRenderWorkspaceChooser(refresh = false) {
    const store = forgeWorkspaceStore();
    const root = gradioApp();
    for (const tab of ["txt2img", "img2img", "video"]) {
        // Keep the video chooser inside its results column so it does
        // not add a third child to the resizable settings/results row.
        const anchor = root.getElementById(tab === "video" ? "forge_video_workspace_anchor" : tab + "_results_panel");
        if (!anchor?.isConnected) continue;
        const id = tab === "txt2img" ? "forge_workspace_chooser" : "forge_workspace_chooser_" + tab;
        let box = root.getElementById(id);
        if (box && !refresh) {
            if (box.previousElementSibling !== anchor) anchor.after(box);
            continue;
        }
        if (!box) {
            box = document.createElement("details");
            box.id = id;
            box.className = "forge-completed-gallery forge-workspace-manager";
            box.addEventListener("toggle", () => {
                if (box.open) {
                    forgeRenderWorkspaceChooser(true);
                    forgeRefreshWorkspaceStatuses();
                }
            });
        }
        const summary = document.createElement("summary");
        summary.textContent = "Manage workspaces (this browser)";
        const controls = document.createElement("div");
        controls.className = "forge-completed-image-actions";
        const addButton = (container, label, action) => {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = label;
            button.addEventListener("click", action);
            container.append(button);
        };
        addButton(controls, "New workspace", () => window.location.assign(forgeWorkspaceURL()));
        addButton(controls, "Clear current", () => forgeDeleteWorkspaces(store.id));
        addButton(controls, "Clear all", () => forgeDeleteWorkspaces(null, true));
        addButton(controls, "Refresh status", () => forgeRefreshWorkspaceStatuses(true));
        const list = document.createElement("div");
        const recent = store.recent().filter(entry => entry.id !== store.id);
        for (const entry of recent) {
            const row = document.createElement("div");
            row.className = "forge-completed-image-actions";
            const label = forgeWorkspaceStatusLabel(entry) + " · " + new Date(entry.updated).toLocaleString();
            if (forgeWorkspaceEnabled()) addButton(row, "Resume " + label, () => window.location.assign(forgeWorkspaceURL(entry.id)));
            else row.append(label);
            addButton(row, "Delete", () => forgeDeleteWorkspaces(entry.id));
            list.append(row);
        }
        const note = document.createElement("p");
        note.textContent = "Current workspace: " + store.id.slice(0, 8) + ". Workspaces are local to this browser profile. Clearing does not remove images or videos saved on the server.";
        box.replaceChildren(summary, controls, note, list);
        if (box.previousElementSibling !== anchor) anchor.after(box);
    }
}

if (typeof window !== "undefined") {
    window.setInterval(() => {
        if (gradioApp().querySelector(".forge-workspace-manager[open]")) forgeRefreshWorkspaceStatuses();
    }, 15000);
    window.addEventListener("storage", event => {
        const store = forgeWorkspace;
        if (!store) return;
        if (event.key === store.deletedRoot + store.id && store.isRevoked()) {
            store.revoked = true;
            window.location.replace(forgeWorkspaceURL());
        }
    });
}

// Restore a view once after mounting. User interaction cancels retries so
// a late gallery response cannot scroll the user away from a new edit.
let forgeViewRestoring = false, forgeViewReady = false, forgeViewTimer = null;
function forgeViewNodes() {
    const root = gradioApp();
    return [root.getElementById("tabs"), root.getElementById("tab_txt2img"), root.getElementById("tab_img2img"), document.querySelector("gradio-app"), root.getElementById("tab_video")];
}

function forgeSaveView() {
    if (!forgeWorkspaceEnabled() || !forgeViewReady || forgeViewRestoring) return;
    const button = get_uiCurrentTab();
    const value = {tab: button?.textContent?.trim() || "", tabId: get_uiCurrentTabContent()?.id || "", y: window.scrollY,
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
    let tries = 0, tabTries = 0;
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
    const selectTab = () => {
        if (!forgeViewRestoring) return;
        const wrapper = gradioApp().querySelector("#tabs > .tab-wrapper");
        if (saved.tabId && get_uiCurrentTabContent()?.id === saved.tabId) {
            forgeViewTimer = setTimeout(apply, 150);
            return;
        }
        const id = saved.tabId?.startsWith("tab_") ? saved.tabId.slice(4) : null;
        const matches = button => (id && button.dataset.tabId === id) || (saved.tab && button.textContent.trim() === saved.tab);
        const allowed = button => !button.disabled && !button.hidden &&
            button.getAttribute("aria-disabled") !== "true" &&
            !button.classList.contains("forge-hidden-overflow-tab") && button.style.display !== "none";
        const tab = [...(wrapper?.querySelectorAll(":scope > .tab-container[role='tablist'] > button[role='tab']") || [])]
            .find(button => matches(button) && allowed(button) && button.offsetParent);
        const overflow = [...(wrapper?.querySelectorAll(":scope > .overflow-menu > .overflow-dropdown > button") || [])]
            .find(button => matches(button) && allowed(button));
        const measured = [...(wrapper?.querySelectorAll(":scope > .tab-container.visually-hidden > button") || [])]
            .some(matches);
        const target = tab || overflow;
        if (!target && measured && ++tabTries < 20) {
            if (typeof forgeScheduleScrollableTabs === "function") forgeScheduleScrollableTabs();
            forgeViewTimer = setTimeout(selectTab, 100);
            return;
        }
        if (target && !target.classList.contains("selected") && target.getAttribute("aria-selected") !== "true") target.click();
        forgeViewTimer = setTimeout(apply, 150);
    };
    selectTab();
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

// One native preset initialization per document. A fresh document is the
// retry boundary, so a late Gradio update cannot overwrite an edited draft.
class ForgePresetStartup {
    constructor(env) {
        this.env = env;
        this.requested = false;
        this.finished = false;
        this.failed = false;
        this.timer = null;
        this.completed = 0;
    }

    arm() {
        if (this.timer !== null) this.env.cancel(this.timer);
        this.timer = this.env.later(() => {
            this.timer = null;
            if (this.env.ready()) {
                this.ensure();
                return;
            }
            this.failed = true;
            if (!this.env.reloadOnce()) this.env.status(true);
        }, this.requested ? 90000 : 45000);
    }

    ensure() {
        if (this.env.ready()) {
            if (!this.finished) {
                this.finished = true;
                if (this.timer !== null) this.env.cancel(this.timer);
                this.timer = null;
                this.env.success(this.completed++ > 0);
            }
            return true;
        }
        if (this.finished) {
            // The preset marker was destroyed by a full Gradio remount.
            // Never unlock a replacement session using an earlier marker.
            this.finished = false;
            this.requested = false;
            this.failed = false;
        }
        if (this.env.error?.()) {
            if (this.timer !== null) this.env.cancel(this.timer);
            this.timer = null;
            this.failed = true;
        }
        if (this.failed) {
            this.env.status(true);
            return false;
        }
        const button = this.env.button();
        // The root Gradio load event handles first-session hydration. Keep the
        // button only for a later in-document remount, after a marker existed.
        if (this.timer === null) {
            this.env.status(false);
            this.arm();
        }
        if (this.completed > 0 && button && !button.disabled && !this.requested) {
            this.requested = true;
            this.arm();
            try { button.click(); }
            catch (_) {
                this.env.cancel(this.timer);
                this.timer = null;
                this.failed = true;
                this.env.status(true);
            }
        }
        return false;
    }
}

function forgePresetRetryURL(href, manual = false) {
    const url = new URL(href);
    if (!manual && url.searchParams.get("forge_init_retry") === "1") return null;
    url.searchParams.set("forge_init_retry", "1");
    return url.href;
}

let forgePresetStartup = null;
function forgeEnsurePresetHydration() {
    if (!forgePresetStartup) {
        forgePresetStartup = new ForgePresetStartup({
            ready: forgePresetReady,
            error: () => !!gradioApp().querySelector("#forge_preset_hydrated [data-forge-preset-error]"),
            button() {
                const element = gradioApp().getElementById("forge_preset_initialize");
                const button = element?.matches("button") ? element : element?.querySelector("button");
                return button?.isConnected ? button : null;
            },
            later: (fn, ms) => setTimeout(fn, ms),
            cancel: timer => clearTimeout(timer),
            reloadOnce() {
                const target = forgePresetRetryURL(location.href);
                if (!target) return false;
                location.replace(target);
                return true;
            },
            success(remounted) {
                if (remounted) {
                    for (const tab of ["txt2img", "img2img", "video"]) {
                        const state = forgeDraftState(tab);
                        if (state.timer !== null) clearTimeout(state.timer);
                        if (state.waiting !== null) clearTimeout(state.waiting);
                        Object.assign(state, {ready:false, restoring:false, nonce:"", timer:null, waiting:null});
                    }
                }
                const url = new URL(location.href);
                if (url.searchParams.has("forge_init_retry")) {
                    url.searchParams.delete("forge_init_retry");
                    try { history.replaceState(history.state, "", url.href); } catch (_) {}
                }
            },
            status(failed) {
                // A timeout can fire without any Gradio DOM mutation.
                if (typeof forgeSyncStartupIndicator === "function") forgeSyncStartupIndicator();
                for (const tab of ["txt2img", "img2img", "video"]) {
                    const root = gradioApp();
                    if (failed && root.getElementById(tab + "_workspace_status")?.querySelector("[data-forge-init-retry]")) continue;
                    forgeWorkspaceDraftMessage(tab, failed
                        ? "Preset initialization failed. Check the Forge server log, then retry the connection."
                        : "Waiting for preset initialization.");
                    if (!failed) continue;
                    const status = root.getElementById(tab + "_workspace_status");
                    if (!status) continue;
                    const retry = document.createElement("button");
                    retry.type = "button";
                    retry.textContent = "Retry connection";
                    retry.dataset.forgeInitRetry = "1";
                    retry.addEventListener("click", () => {
                        const target = forgePresetRetryURL(location.href, true);
                        if (target === location.href) location.reload();
                        else location.replace(target);
                    });
                    status.append(" ", retry);
                }
            }
        });
    }
    return forgePresetStartup.ensure();
}

if (typeof module !== "undefined" && module.exports) module.exports = {ForgeWorkspaceStore, forgeWithWorkspaceSubmitLock, ForgePresetStartup, forgePresetRetryURL, forgeSavedTaskStatus};


// Native Gradio values are captured, including dropdown values and checkbox
// states, not rendered labels or transient dropdown search text.
const forgeDrafts = {};
function forgeDraftState(tab) {
    if (!forgeDrafts[tab]) forgeDrafts[tab] = {ready: false, restoring: false, nonce: "", timer: null, waiting: null};
    return forgeDrafts[tab];
}

function forgeDraftValue(value) {
    if (typeof value === "string") return value.length <= 65536;
    if (typeof value === "number") return Number.isFinite(value);
    if (typeof value === "boolean") return true;
    return Array.isArray(value) && value.length <= 128 &&
        value.every(item => typeof item === "string" && item.length <= 4096 || typeof item === "number" && Number.isFinite(item) || typeof item === "boolean");
}

function forgePresetReady() {
    return !!gradioApp().querySelector("#forge_preset_hydrated [data-forge-preset-ready]");
}

function forgeVideoWorkspaceAvailable() {
    const root = gradioApp();
    const architecture = root.querySelector("#forge_preset_architecture [data-forge-architecture]")?.dataset.forgeArchitecture;
    return !!root.getElementById("forge_video_controls") &&
        typeof forgeVideoGeometry !== "undefined" && !!forgeVideoGeometry[architecture];
}

function forgeWorkspaceDraftReady(tab) {
    return forgePresetReady() && (tab === "video" && !forgeVideoWorkspaceAvailable() ||
        !forgeWorkspaceEnabled() || forgeDraftState(tab).ready);
}

const forgePendingDrafts = new Map();

function forgeFlushDraftFields(tab) {
    const pending = forgePendingDrafts.get(tab);
    if (!pending) return;
    forgePendingDrafts.delete(tab);
    clearTimeout(pending.timer);
    const store = pending.store;
    if (!forgeWorkspaceEnabled() || store !== forgeWorkspaceStore() || store.isRevoked()) return;
    const fields = store.read("draft:" + tab) || {};
    let changed = false;
    for (const [key, value] of pending.fields) {
        if (fields[key] === value || (Array.isArray(value) && JSON.stringify(fields[key]) === JSON.stringify(value))) continue;
        fields[key] = value;
        changed = true;
    }
    if (changed) store.write("draft:" + tab, fields);
}

function forgeFlushAllDraftFields() {
    for (const tab of forgePendingDrafts.keys()) forgeFlushDraftFields(tab);
}

window.addEventListener("pagehide", forgeFlushAllDraftFields);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) forgeFlushAllDraftFields();
});
onOptionsChanged(() => {
    if (!forgeWorkspaceEnabled()) forgeFlushAllDraftFields();
});

function forgeWorkspaceField(tab, key, value, immediate = false) {
    if (!forgeWorkspaceEnabled() || !forgeDraftState(tab).ready || !forgeDraftValue(value) ||
            tab === "video" && key !== "forge_video_history_refs" && !forgeVideoWorkspaceAvailable()) return [];
    let pending = forgePendingDrafts.get(tab);
    if (!pending) {
        pending = {store: forgeWorkspaceStore(), fields: new Map(), timer: null};
        forgePendingDrafts.set(tab, pending);
        // Bound the persistence delay even during continuous typing.
        pending.timer = setTimeout(() => forgeFlushDraftFields(tab), 250);
    }
    pending.fields.set(key, Array.isArray(value) ? value.slice() : value);
    if (immediate) forgeFlushDraftFields(tab);
    return [];
}

function forgeWorkspaceSubmitted(tab, positions, args) {
    forgeFlushDraftFields(tab);
    if (!forgeWorkspaceEnabled() || !positions.length) return;
    const fields = {};
    for (const [index, key] of positions) if (forgeDraftValue(args[index])) fields[key] = args[index];
    forgeWorkspaceStore().write("draft:" + tab, fields);
}

function forgeWorkspaceDraftRequest(tab) {
    forgeFlushDraftFields(tab);
    const state = forgeDraftState(tab);
    return JSON.stringify({nonce: state.nonce, fields: forgeWorkspaceStore().read("draft:" + tab) || {}});
}

function forgeWorkspaceDraftMessage(tab, message) {
    // Draft completion/cancellation may not mutate a mounted gallery.
    if (typeof forgeSyncStartupIndicator === "function") forgeSyncStartupIndicator();
    const root = gradioApp(), anchor = root.getElementById(tab === "video" ? "forge_video_status" : tab + "_gallery_container");
    if (!anchor) return;
    let status = root.getElementById(tab + "_workspace_status");
    if (!message) { status?.remove(); return; }
    if (!status) {
        status = document.createElement("p");
        status.id = tab + "_workspace_status";
        status.className = "forge-recovery-stats";
        status.setAttribute("role", "status");
        anchor.after(status);
    }
    if (status.textContent !== message) status.textContent = message;
}

function forgeWorkspaceDraftDone(tab, nonce) {
    const state = forgeDraftState(tab);
    if (!state.restoring || state.nonce !== nonce) return [];
    if (state.timer !== null) clearTimeout(state.timer);
    state.timer = null;
    state.restoring = false;
    state.ready = true;
    if (tab === "video" && typeof forgeVideoLengthBasis !== "undefined") forgeVideoLengthBasis = "frames";
    forgeWorkspaceDraftMessage(tab, "");
    return [];
}

// The server returns validated values to a hidden component first. Only this
// synchronous, nonce-guarded frontend stage can update native fields.
// Gradio 5.29 handles {"__type__":"update"} without props as a no-op.
function forgeWorkspaceApply(tab, raw, count) {
    const state = forgeDraftState(tab);
    const skip = () => Array.from({length: count}, () => ({__type__: "update"}));
    let payload;
    try { payload = JSON.parse(raw); } catch (_) { return skip(); }
    if (!forgeWorkspaceEnabled() || !forgePresetReady() || !state.restoring ||
            tab === "video" && !forgeVideoWorkspaceAvailable() ||
            state.nonce !== payload?.nonce || !Array.isArray(payload.values) ||
            payload.values.length !== count) return skip();
    const nonce = state.nonce;
    if (state.timer !== null) clearTimeout(state.timer);
    // Gradio applies frontend outputs through microtasks; keep capture and
    // Generate blocked until that update has been applied.
    state.timer = setTimeout(() => forgeWorkspaceDraftDone(tab, nonce), 0);
    return payload.values;
}

function forgeCancelDraft(tab, message) {
    const state = forgeDraftState(tab);
    if (state.ready || !forgePresetReady() || tab === "video" && !state.restoring && !forgeVideoWorkspaceAvailable()) return;
    if (state.timer !== null) clearTimeout(state.timer);
    if (state.waiting !== null) clearTimeout(state.waiting);
    state.timer = state.waiting = null;
    state.nonce = "";
    state.restoring = false;
    state.ready = true;
    forgeWorkspaceDraftMessage(tab, message);
}

function forgeRestoreDraft(tab) {
    const state = forgeDraftState(tab);
    if (state.ready || state.restoring || tab === "video" && !forgeVideoWorkspaceAvailable()) return;
    // Native preset hydration updates component ranges and choices in the
    // Gradio session. Never unlock editing or generation before its marker.
    if (!forgeEnsurePresetHydration()) return;
    if (!forgeWorkspaceEnabled()) { state.ready = true; forgeWorkspaceDraftMessage(tab, ""); return; }
    const root = gradioApp();
    const fields = forgeWorkspaceStore().read("draft:" + tab);
    if (!fields || !Object.keys(fields).length) { state.ready = true; forgeWorkspaceDraftMessage(tab, ""); return; }
    const element = root.getElementById(tab + "_workspace_restore");
    const button = element?.matches("button") ? element : element?.querySelector("button");
    if (!button?.isConnected) {
        // There is no in-flight restore yet; allow user edits to cancel it.
        forgeWorkspaceDraftMessage(tab, "Waiting for saved settings controls. Edit a field to continue without restoring.");
        return;
    }
    state.restoring = true;
    forgeWorkspaceDraftMessage(tab, "Restoring saved generation settings…");
    state.nonce = forgeRandomWorkspaceId();
    state.timer = setTimeout(() => {
        forgeCancelDraft(tab, "Saved settings could not be restored. Check the displayed fields before generating.");
    }, 15000);
    button.click();
}

if (typeof document !== "undefined") {
    const presetControls = "#forge_ui_preset, #setting_sd_model_checkpoint, #setting_sd_modules, #forge_refresh_checkpoint, #forge_ui_dtype, #forge_vram_mode";
    const generationInputs = {
        txt2img: "#txt2img_settings, #txt2img_prompt, #txt2img_neg_prompt",
        img2img: "#img2img_settings, #img2img_prompt, #img2img_neg_prompt",
        video: "#forge_video_settings",
    };
    const generateControls = "#txt2img_generate, #img2img_generate, #txt2img_upscale, #forge_video_generate, #forge_video_resume";
    const pathMatches = (event, selector) => event.composedPath().some(node => node?.matches?.(selector));
    // Protect keyboard and accessibility interactions as well as pointer
    // clicks while startup's native Gradio output can still replace values.
    for (const type of ["pointerdown", "mousedown", "click", "keydown", "beforeinput", "input", "change"]) {
        document.addEventListener(type, event => {
            if (!event.isTrusted || (type === "keydown" && event.key === "Tab")) return;
            const preset = pathMatches(event, presetControls);
            const generating = pathMatches(event, generateControls);
            const tabs = Object.keys(generationInputs).filter(tab => pathMatches(event, generationInputs[tab]));
            const presetList = pathMatches(event, "#forge_ui_preset");
            // Gradio 5 selects options on mousedown or Enter. Let users
            // focus, open, filter, scroll and dismiss the list during startup,
            // but do not commit a model/preset while hydration owns the schema.
            const presetCommit = presetList && (
                (["mousedown", "click"].includes(type) && pathMatches(event, "[role=option]")) ||
                (type === "keydown" && event.key === "Enter")
            );
            if (!forgePresetReady()) {
                if (presetList && !presetCommit) return;
                if (preset || generating || tabs.length) {
                    if (event.cancelable) event.preventDefault();
                    event.stopImmediatePropagation();
                    return;
                }
            }
            if (generating && pathMatches(event, "#forge_video_generate, #forge_video_resume") &&
                    !forgeWorkspaceDraftReady("video")) {
                if (event.cancelable) event.preventDefault();
                event.stopImmediatePropagation();
                forgeRestoreDraft("video");
                return;
            }
            // A real edit or preset selection invalidates the restore epoch.
            // Do not treat scrolling, focus or a Generate click as an edit.
            if (!generating && (presetCommit || (["click", "beforeinput", "input", "change"].includes(type) &&
                    (type !== "click" || pathMatches(event, "button, input[type=checkbox], input[type=radio], input[type=range], select, [role=option], [role=combobox], [role=checkbox], [role=slider]"))))) {
                for (const tab of preset ? Object.keys(generationInputs) : tabs) {
                    // Selecting the first video preset must not consume a
                    // draft that was deferred while an image preset was active.
                    if (preset && tab === "video" && !forgeDraftState(tab).restoring) continue;
                    forgeCancelDraft(tab, "Saved settings restore canceled by user input. Check the displayed fields before generating.");
                }
            }
        }, true);
    }
    // Persist direct prompt input synchronously in case the OS discards the
    // page before Gradio's debounced change event runs.
    document.addEventListener("input", event => {
        const target = event.target;
        if (!(target instanceof HTMLTextAreaElement)) return;
        const field = target.closest("#txt2img_prompt, #txt2img_neg_prompt, #img2img_prompt, #img2img_neg_prompt, #hires_prompt, #hires_neg_prompt, #forge_video_prompt, #forge_video_negative");
        if (!field) return;
        const tab = field.id.startsWith("forge_video_") ? "video" : field.id.startsWith("img2img_") ? "img2img" : "txt2img";
        forgeWorkspaceField(tab, field.id, target.value, true);
    }, true);
}
