const test = require("node:test");
const assert = require("node:assert/strict");
const {ForgeWorkspaceStore} = require("../javascript/workspaceRecovery.js");

function browser() {
    let n = 0, time = 0, href = "http://host:7860/proxy/?x=1#old";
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
    const other = browser();
    other.open(b.href);
    assert.equal(new ForgeWorkspaceStore(other.env).read("result:txt2img"), null);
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
