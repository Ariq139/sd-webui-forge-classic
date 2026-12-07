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
