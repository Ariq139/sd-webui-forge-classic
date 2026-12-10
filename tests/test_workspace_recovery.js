const test = require("node:test");
const assert = require("node:assert/strict");
const {ForgeWorkspaceStore, forgeWithWorkspaceSubmitLock} = require("../javascript/workspaceRecovery.js");

function browser(seed = 0) {
    let n = seed, time = 0, href = "http://host:7860/proxy/?x=1#old";
    const local = new Map();
    let session = new Map(), enabled = true;
    const storage = map => ({
        getItem: key => map.get(key) ?? null,
        setItem: (key, val) => map.set(key, val),
        removeItem: key => map.delete(key),
        get length() { return map.size; }, key: i => [...map.keys()][i]
    });
    const env = {
        href: () => href, replace: url => { href = url; }, id: () => (++n).toString(16).padStart(32, "0"),
        storage: kind => storage(kind === "local" ? local : session),
        enabled: () => enabled, now: () => ++time,
    };
    return {env, local, get href() { return href; }, reload() { session = new Map(); },
        open(url) { href = url; session = new Map(); }, disable() { enabled = false; }};
}

test("full reload with destroyed session storage restores private task and draft", () => {
    const b = browser();
    const first = new ForgeWorkspaceStore(b.env);
    first.write("result:txt2img", {token:"private-token", page:2, serverDone:false});
    first.write("draft:txt2img", {prompt:"example", batch:50});
    assert.match(b.href, /forge_workspace=/);
    assert.ok(!b.href.includes("private-token") && b.href.endsWith("#old"));
    b.reload();
    const second = new ForgeWorkspaceStore(b.env);
    assert.equal(second.id, first.id);
    assert.deepEqual(second.read("result:txt2img"), {token:"private-token", page:2, serverDone:false});
    assert.equal(second.read("draft:txt2img").batch, 50);
    assert.equal(second.read("result:img2img"), null);
});

test("new workspace URL and different origin storage are isolated", () => {
    const b = browser(), first = new ForgeWorkspaceStore(b.env);
    first.write("result:txt2img", {token:"private"});
    b.open("http://host:7860/proxy/");
    const second = new ForgeWorkspaceStore(b.env);
    assert.notEqual(first.id, second.id);
    assert.equal(second.read("result:txt2img"), null);
    const other = browser(100);
    other.open(b.href);
    const foreign = new ForgeWorkspaceStore(other.env);
    assert.notEqual(foreign.id, second.id);
    assert.match(other.href, new RegExp(foreign.id));
    assert.equal(foreign.read("result:txt2img"), null);
    assert.equal(new ForgeWorkspaceStore(other.env).id, foreign.id);
});

test("clearing a workspace revokes stale tabs and copied URLs", () => {
    const b = browser(), current = new ForgeWorkspaceStore(b.env);
    current.write("draft:txt2img", {prompt:"private"});
    const oldURL = b.href, oldSession = b.env.storage("session");
    b.reload();
    const another = new ForgeWorkspaceStore(b.env);
    assert.equal(another.id, current.id);
    assert.equal(another.deleteWorkspace(), true);
    assert.equal(current.write("draft:txt2img", {prompt:"late"}), false);
    assert.equal(current.read("draft:txt2img"), null);
    b.open(oldURL);
    const replacement = new ForgeWorkspaceStore({...b.env, storage: kind => kind === "session" ? oldSession : b.env.storage(kind)});
    assert.notEqual(replacement.id, current.id);
    assert.equal(replacement.read("draft:txt2img"), null);
    assert.equal(replacement.recent().length, 0);
});

test("clear all workspaces is scoped to this origin and Forge path", () => {
    const b = browser(), a = new ForgeWorkspaceStore(b.env);
    a.write("draft:txt2img", {prompt:"a"});
    b.open("http://host:7860/other/");
    const other = new ForgeWorkspaceStore(b.env);
    other.write("draft:txt2img", {prompt:"other"});
    b.open("http://host:7860/proxy/");
    const current = new ForgeWorkspaceStore(b.env);
    current.write("draft:img2img", {prompt:"b"});
    b.local.set("unrelated", "keep");
    assert.equal(current.deleteAllWorkspaces(), true);
    assert.equal(a.write("view", {}), false);
    assert.equal(current.recent().length, 0);
    assert.equal(other.read("draft:txt2img").prompt, "other");
    assert.equal(b.local.get("unrelated"), "keep");
});

test("storage failure and disabled durable storage preserve session-only recovery", () => {
    const b = browser();
    const store = new ForgeWorkspaceStore(b.env);
    store.write("result:txt2img", {token:"private"});
    b.disable();
    store.clearDurable();
    assert.equal(store.read("result:txt2img").token, "private");
    assert.equal(b.local.size, 0);
    b.reload();
    assert.equal(new ForgeWorkspaceStore(b.env).read("result:txt2img"), null);
});

test("latest durable record wins over older session record", () => {
    const b = browser(), first = new ForgeWorkspaceStore(b.env);
    first.write("result:txt2img", {token:"old"});
    const oldSession = b.env.storage("session");
    b.reload();
    const second = new ForgeWorkspaceStore(b.env);
    second.write("result:txt2img", {token:"new"});
    const env = {...b.env, storage: kind => kind === "session" ? oldSession : b.env.storage(kind)};
    assert.equal(new ForgeWorkspaceStore(env).read("result:txt2img").token, "new");
});


test("late update cannot replace a newer generation record", () => {
    const b = browser(), store = new ForgeWorkspaceStore(b.env);
    assert.equal(store.writeResult("txt2img", {token:"first", startedAt:1}), true);
    assert.equal(store.writeResult("txt2img", {token:"second", startedAt:2}), true);
    assert.equal(store.writeResult("txt2img", {token:"first", startedAt:1, serverDone:true}), false);
    assert.equal(store.read("result:txt2img").token, "second");
});

test("saved workspace chooser lists only same-path local workspaces", () => {
    const b = browser(), first = new ForgeWorkspaceStore(b.env);
    first.writeResult("txt2img", {token:"private", startedAt:1});
    b.open("http://host:7860/proxy/");
    const second = new ForgeWorkspaceStore(b.env);
    assert.equal(second.recent()[0].id, first.id);
    assert.equal(second.recent()[0].active, true);
    b.open("http://host:7860/other/");
    assert.equal(new ForgeWorkspaceStore(b.env).recent().length, 0);
});


test("same-token stale background update cannot roll back completion or gallery page", () => {
    const b = browser(), a = new ForgeWorkspaceStore(b.env);
    const record = {token:"private", startedAt:1, serverDone:false, delivered:false, page:0, recover:false};
    a.writeResult("txt2img", record);
    const oldSession = b.env.storage("session");
    b.reload();
    const other = new ForgeWorkspaceStore({...b.env, storage: kind => kind === "session" ? oldSession : b.env.storage(kind)});
    const stale = other.read("result:txt2img");
    a.writeResult("txt2img", {...record, serverDone:true, delivered:true, page:3, stats:"finished"}, record);
    other.writeResult("txt2img", {...stale, recover:true}, stale);
    const completed = a.read("result:txt2img");
    assert.equal(completed.serverDone, true);
    assert.equal(completed.delivered, true);
    assert.equal(completed.page, 3);
    assert.equal(completed.stats, "finished");
    assert.equal(completed.recover, false);
    // Even an older caller without a snapshot must not undo completion.
    other.writeResult("txt2img", {...stale, recover:true});
    assert.equal(a.read("result:txt2img").page, 3);
});

test("only an explicit page selection overrides newer view state", () => {
    const b = browser(), store = new ForgeWorkspaceStore(b.env);
    const old = {token:"private", startedAt:1, serverDone:true, delivered:true, page:0, recover:false, stats:"done"};
    store.writeResult("txt2img", old);
    store.writeResult("txt2img", {...old, page:3, recover:true}, old, true);
    store.writeResult("txt2img", {...old, recover:true, stats:"late"}, old);
    assert.equal(store.read("result:txt2img").page, 3);
    store.writeResult("txt2img", {...old, page:2, recover:true}, old, true);
    assert.equal(store.read("result:txt2img").page, 2);
    const before = store.read("result:txt2img");
    store.writeResult("txt2img", {...before, recover:false}, before);
    assert.equal(store.read("result:txt2img").recover, false);
});


test("late draft response is ignored after timeout, user edit or nonce replacement", () => {
    const fs = require("node:fs");
    const vm = require("node:vm");
    const source = fs.readFileSync(require.resolve("../javascript/workspaceRecovery.js"), "utf8");
    const timers = new Map();
    let nextTimer = 0, presetReady = true, enabled = true;
    const context = vm.createContext({
        gradioApp: () => ({querySelector: () => presetReady ? {} : null, getElementById: () => null}),
        getUIOption: () => enabled,
        setTimeout: fn => { timers.set(++nextTimer, fn); return nextTimer; },
        clearTimeout: id => timers.delete(id),
    });
    vm.runInContext(source + "\nforgeWorkspaceDraftMessage = (_, message) => {}; globalThis.api = {forgeDraftState, forgeWorkspaceApply, forgeCancelDraft, forgeWorkspaceDraftReady};", context);
    const {forgeDraftState, forgeWorkspaceApply, forgeCancelDraft, forgeWorkspaceDraftReady} = context.api;
    const state = forgeDraftState("txt2img");
    const payload = JSON.stringify({nonce: "old", values: ["restored", 20]});
    state.restoring = true; state.nonce = "old";
    const values = forgeWorkspaceApply("txt2img", payload, 2);
    assert.deepEqual(Array.from(values), ["restored", 20]);
    assert.equal(forgeWorkspaceDraftReady("txt2img"), false);
    for (const callback of [...timers.values()]) callback();
    assert.equal(forgeWorkspaceDraftReady("txt2img"), true);
    state.ready = false; state.restoring = true; state.nonce = "old";
    forgeCancelDraft("txt2img", "canceled");
    assert.equal(forgeWorkspaceApply("txt2img", payload, 2).every(v => v.__type__ === "update"), true);
    state.ready = false; state.restoring = true; state.nonce = "new";
    assert.equal(forgeWorkspaceApply("txt2img", payload, 2).every(v => v.__type__ === "update"), true);
    presetReady = false; enabled = false;
    assert.equal(forgeWorkspaceDraftReady("txt2img"), false);
});


test("old state writes cannot replace new head; monotonic markers survive conflicting state writes", () => {
    const b = browser(), store = new ForgeWorkspaceStore(b.env);
    const old = {token:"old", startedAt:1, serverDone:false, delivered:false, page:0};
    store.writeResult("txt2img", old);
    const completed = {...old, serverDone:true, delivered:true, page:2};
    store.writeResult("txt2img", completed, old, true);
    // Emulate an already-started concurrent callback's last storage write.
    store.write(store.resultStateKey("txt2img", old.token), old);
    const read = store.read("result:txt2img");
    assert.equal(read.serverDone, true);
    assert.equal(read.delivered, true);
    assert.equal(read.page, 2);
    const next = {token:"new", startedAt:2, serverDone:false};
    store.writeResult("txt2img", next, completed, false, true);
    store.write(store.resultStateKey("txt2img", old.token), completed);
    assert.equal(store.read("result:txt2img").token, "new");
    assert.equal(store.writeResult("txt2img", completed, old, false, false), false);
    assert.equal(store.hasDurableResult("txt2img", "new"), true);
});

function fakeIndexedDB() {
    const waiting = [];
    let active = false;
    function drain() {
        if (active || !waiting.length) return;
        active = true;
        Promise.resolve().then(waiting.shift());
    }
    return {
        open() {
            const request = {};
            Promise.resolve().then(() => {
                let ownsTransaction = false;
                request.result = {
                    close() { if (ownsTransaction) { ownsTransaction = false; active = false; drain(); } },
                    transaction(_, mode) {
                        assert.equal(mode, "readwrite");
                        return {objectStore: () => ({get: () => {
                            const read = {};
                            waiting.push(() => { ownsTransaction = true; read.onsuccess(); });
                            drain();
                            return read;
                        }})};
                    },
                };
                request.onsuccess();
            });
            return request;
        },
    };
}

test("simultaneous shared-workspace submissions serialize the read and publish decision", async () => {
    const b = browser(), a = new ForgeWorkspaceStore(b.env);
    const session = b.env.storage("session");
    b.reload();
    const other = new ForgeWorkspaceStore({...b.env, storage: kind => kind === "session" ? session : b.env.storage(kind)});
    const factory = fakeIndexedDB();
    let submissions = 0;
    const submit = store => {
        if (store.read("result:txt2img")?.serverDone === false) return "blocked";
        const token = "token-" + (++submissions);
        store.writeResult("txt2img", {token, startedAt:submissions, serverDone:false});
        return token;
    };
    const outcomes = await Promise.all([
        forgeWithWorkspaceSubmitLock(factory, a.prefix + "txt2img", () => submit(a)),
        forgeWithWorkspaceSubmitLock(factory, other.prefix + "txt2img", () => submit(other)),
    ]);
    assert.equal(submissions, 1);
    assert.deepEqual(outcomes.map(result => result.value).sort(), ["blocked", "token-1"]);
    assert.equal(other.read("result:txt2img").token, "token-1");
    const failed = await forgeWithWorkspaceSubmitLock({open() { throw Error("disabled"); }}, "test", () => { throw Error("must not run"); });
    assert.equal(failed.ok, false);
});


test("preset startup is single flight and retries only in a fresh document", () => {
    const {ForgePresetStartup, forgePresetRetryURL} = require("../javascript/workspaceRecovery.js");
    let ready = false, mounted = false, clicks = 0, success = 0, reloaded = 0, failed = 0, callback;
    const startup = new ForgePresetStartup({
        ready: () => ready,
        button: () => mounted ? {click: () => clicks++} : null,
        later: fn => { callback = fn; return 1; },
        cancel: () => {},
        status: error => { if (error) failed++; },
        success: () => success++,
        reloadOnce: () => { reloaded++; return false; },
    });
    startup.ensure();
    assert.equal(clicks, 0);
    mounted = true;
    startup.ensure();
    startup.ensure();
    assert.equal(clicks, 0, "native load owns first-session hydration");
    callback();
    assert.equal(reloaded, 1);
    assert.equal(failed, 1);
    startup.ensure();
    assert.equal(clicks, 0);
    ready = true;
    assert.equal(startup.ensure(), true);
    assert.equal(success, 1);
    ready = false;
    startup.ensure();
    startup.ensure();
    assert.equal(clicks, 1, "remount uses one explicit initialization request");
    ready = true;
    assert.equal(startup.ensure(), true);
    assert.equal(success, 2);
    const url = "http://localhost:7860/?forge_workspace=" + "a".repeat(32) + "#txt2img";
    const retry = forgePresetRetryURL(url);
    assert.equal(new URL(retry).searchParams.get("forge_workspace"), "a".repeat(32));
    assert.equal(new URL(retry).hash, "#txt2img");
    assert.equal(forgePresetRetryURL(retry), null);
    assert.equal(forgePresetRetryURL(retry, true), retry);
});


test("missing initialization control also times out, and remounts reinitialize", () => {
    const {ForgePresetStartup} = require("../javascript/workspaceRecovery.js");
    let ready = false, clicks = 0, mounted = false, callback, reloads = 0;
    const successes = [];
    const startup = new ForgePresetStartup({
        ready: () => ready,
        button: () => mounted ? {click: () => clicks++} : null,
        later: fn => { callback = fn; return 1; },
        cancel: () => {},
        status: () => {},
        success: remounted => successes.push(remounted),
        reloadOnce: () => { reloads++; return false; },
    });
    startup.ensure();
    assert.equal(clicks, 0);
    callback();
    assert.equal(reloads, 1);
    assert.equal(clicks, 0);
    ready = true;
    startup.ensure();
    ready = false;
    mounted = true;
    startup.ensure();
    assert.equal(clicks, 1);
    ready = true;
    startup.ensure();
    assert.deepEqual(successes, [false, true]);
});

test("workspace status reconciliation never treats connection loss or a young unknown task as completion", () => {
    const {forgeSavedTaskStatus} = require("../javascript/workspaceRecovery.js");
    const server = "a".repeat(32), record = {startedAt:1000, serverInstance:server};
    const unknown = {server_instance:server, result_status:"unknown", active:false, queued:false};
    assert.equal(forgeSavedTaskStatus(record, null, 200000).done, undefined);
    assert.equal(forgeSavedTaskStatus(record, unknown, 2000).done, undefined);
    assert.equal(forgeSavedTaskStatus(record, {...unknown, active:true}, 200000).label, "Generating");
    assert.equal(forgeSavedTaskStatus(record, {...unknown, queued:true}, 200000).label, "Queued");
    assert.equal(forgeSavedTaskStatus(record, unknown, 200000).terminal, true);
    assert.equal(forgeSavedTaskStatus(record, {...unknown, server_instance:"b".repeat(32)}, 2000).terminal, true);
    assert.equal(forgeSavedTaskStatus(record, {...unknown, result_status:"ready"}, 2000).terminal, false);
    assert.equal(forgeSavedTaskStatus(record, {...unknown, result_status:"pending"}, 200000).done, undefined);
});

test("authoritative stale workspace reconciliation cannot replace another generation", () => {
    const b = browser(), store = new ForgeWorkspaceStore(b.env);
    const token = "private", server = "a".repeat(32);
    store.writeResult("txt2img", {token, startedAt:1, serverInstance:server, serverDone:false});
    const response = {server_instance:server, result_status:"unknown", active:false, queued:false};
    assert.equal(store.reconcileSavedTask(store.id, "txt2img", "old", response, 100000), false);
    assert.equal(store.reconcileSavedTask(store.id, "txt2img", token, response, 100000), true);
    assert.equal(store.read("result:txt2img").serverDone, true);
    assert.equal(store.read("result:txt2img").terminal, true);
    assert.equal(store.recent()[0].active, false);
});

test("preset startup waits for enabled control and reports explicit backend failure", () => {
    const {ForgePresetStartup} = require("../javascript/workspaceRecovery.js");
    let disabled = true, clicks = 0, failed = 0, ready = false, error = false, delay;
    const startup = new ForgePresetStartup({ready:()=>ready, error:()=>error,
        button:()=>({disabled, click:()=>clicks++}), later:(_, ms)=>{delay=ms;return 1;},
        cancel:()=>{}, success:()=>{}, status:value=>{if(value)failed++;}, reloadOnce:()=>false});
    startup.ensure(); assert.equal(clicks, 0); assert.equal(delay, 45000);
    ready = true; startup.ensure();
    ready = false; startup.ensure(); assert.equal(clicks, 0); assert.equal(delay, 45000);
    disabled=false; startup.ensure(); assert.equal(clicks, 1); assert.equal(delay, 90000);
    error=true; startup.ensure(); assert.equal(failed, 1); assert.equal(clicks, 1);
});
