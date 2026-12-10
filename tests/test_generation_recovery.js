// Run with node --test tests/test_generation_recovery.js
const assert = require("node:assert/strict");
const test = require("node:test");
const {ForgeGenerationRecovery, forgePublicTask, forgeGalleryTokenSuffix, forgePaginatedToken, forgeMobileToken} = require("../javascript/generationRecovery.js");

function harness(stored = null) {
    let value = stored, number = 0, visible = true, busy = false, restored = 0, hasReceipt = true, notifications = 0;
    let stats = [], watches = [], timers = new Map(), next = 0;
    const env = {
        read: () => value,
        write: (_, record) => { value = {...record}; },
        token: () => "task(" + String(++number).padStart(32, "0") + "." + "a".repeat(32) + ")",
        visible: () => visible,
        hasReceipt: () => hasReceipt,
        notify: () => { notifications++; },
        buttons: (_, v) => { busy = v; },
        stats: (_, text, warning) => { stats = [text, warning]; },
        later: fn => { timers.set(++next, fn); return next; },
        cancelTimer: id => timers.delete(id),
        watch: (_, token, done) => {
            const entry = {token, done, cancelled: false}; watches.push(entry);
            return () => { entry.cancelled = true; };
        },
        restore: () => { restored++; controller.requestRestore(); return true; },
    };
    const controller = new ForgeGenerationRecovery("txt2img", env);
    return {
        controller, watches,
        get busy() { return busy; }, get record() { return value; }, get restored() { return restored; },
        get stats() { return stats; }, get notifications() { return notifications; },
        show(v) { visible = v; },
        receiptPresent(v) { hasReceipt = v; },
        durable(record) { value = {...record}; },
        fire() { const callbacks = [...timers.values()]; timers.clear(); callbacks.forEach(fn => fn()); },
        result(kind, token) { controller.receive(kind + ":" + token + ":12345678"); },
    };
}

test("progress completion does not acknowledge gallery; later generations work", () => {
    const h = harness();
    const a = h.controller.begin();
    assert.equal(h.controller.begin(), a);
    h.watches.at(-1).done({result_status:"ready", result_stats:"Time taken: 90 sec."});
    assert.equal(h.record.delivered, false);
    assert.equal(h.busy, false);
    h.result("normal", a);
    assert.equal(h.busy, false);
    const b = h.controller.begin();
    assert.notEqual(b, a);
    assert.equal(h.record.delivered, false);
});

test("background resume restores the same completed task", () => {
    const h = harness();
    const a = h.controller.begin();
    const old = h.watches.at(-1);
    h.show(false);
    h.controller.background();
    assert.equal(old.cancelled, true);
    old.done({result_status:"ready"});
    assert.equal(h.restored, 0);
    h.show(true);
    h.controller.resume();
    assert.equal(h.watches.at(-1).token, a);
    h.watches.at(-1).done({result_status:"ready"});
    h.fire();
    assert.equal(h.restored, 1);
    h.result("restore", a);
    assert.equal(h.busy, false);
    assert.equal(h.record.delivered, true);
});

test("oversized gallery still displays stats and releases controls", () => {
    const h = harness();
    const a = h.controller.begin();
    h.watches.at(-1).done({result_status:"partial", result_stats:"Time taken: 10 min. A: 7 GB"});
    assert.match(h.stats[0], /10 min/);
    assert.match(h.stats[1], /gallery/);
    assert.equal(h.busy, false);
    assert.notEqual(h.controller.begin(), a);
});

test("late previous result cannot acknowledge current job", () => {
    const h = harness();
    const a = h.controller.begin();
    h.result("normal", a);
    const b = h.controller.begin();
    h.result("normal", a);
    assert.equal(h.record.token, b);
    assert.equal(h.record.delivered, false);
    h.result("normal", b);
    h.controller.receive("restore:" + a + ":aabbccdd");
    assert.equal(h.record.recover, true);
    assert.equal(h.watches.at(-1).token, b);
});

test("network failure retains token and permits retry", () => {
    const h = harness();
    const a = h.controller.begin();
    h.watches.at(-1).done(null);
    assert.equal(h.record.token, a);
    assert.equal(h.busy, true);
    h.fire();
    assert.equal(h.watches.at(-1).token, a);
});


test("stats survive a later missing log and a page resume", () => {
    const h = harness();
    const token = h.controller.begin();
    h.watches.at(-1).done({result_status:"ready", result_stats:"Time taken: 20 min."});
    h.result("normal", token);
    assert.equal(h.record.stats, "Time taken: 20 min.");
    h.controller.refreshStats();
    assert.equal(h.stats[0], "Time taken: 20 min.");
    h.controller.resume();
    assert.equal(h.busy, false);
});

test("duplicate restore does not start another gallery transfer", () => {
    const h = harness();
    const token = h.controller.begin();
    assert.equal(h.controller.requestRestore(), token);
    assert.equal(h.controller.requestRestore(), "");
});


test("new generation can start during recovery of a completed task", () => {
    const h = harness();
    const first = h.controller.begin();
    h.watches.at(-1).done({result_status: "ready", result_stats: "Time taken: 100 sec."});
    h.fire();
    assert.equal(h.restored, 1);
    assert.equal(h.record.serverDone, true);
    assert.equal(h.busy, false);
    const second = h.controller.begin();
    assert.notEqual(second, first);
    h.result("restore", first);
    assert.equal(h.record.token, second);
    assert.equal(h.record.delivered, false);
    h.result("normal", second);
    assert.equal(h.busy, false);
});

test("late partial recovery does not revoke an already delivered gallery", () => {
    const h = harness();
    const token = h.controller.begin();
    h.result("normal", token);
    h.result("partial", token);
    assert.equal(h.record.delivered, true);
    assert.equal(h.record.serverDone, true);
    assert.equal(h.record.terminal, true);
    assert.match(h.stats[1], /may be older/);
});

test("resume recovers a delivered job if its receipt disappeared", () => {
    const h = harness();
    const token = h.controller.begin();
    h.result("normal", token);
    h.receiptPresent(false);
    h.controller.resume();
    assert.equal(h.watches.at(-1).token, token);
    assert.equal(h.record.recover, true);
});

test("online event does not restart an in-flight restore", () => {
    const h = harness();
    const token = h.controller.begin();
    h.watches.at(-1).done({result_status: "ready"});
    h.fire();
    const count = h.watches.length;
    h.controller.resume();
    assert.equal(h.watches.length, count);
    assert.equal(h.record.token, token);
});


test("mobile page recovery keeps the requested page and rejects stale delivery", () => {
    const key = "task(" + "1".repeat(32) + "." + "2".repeat(32) + ".m)";
    const h = harness({token:key, page:0, pages:4, total:40, serverDone:true, delivered:true, notified:true});
    h.controller.changePage(1);
    assert.equal(h.record.page, 1);
    assert.equal(h.restored, 1);
    h.controller.receive("restore:" + key + ":11111111", {page:0, pages:4, total:40});
    assert.equal(h.record.page, 1);
    assert.equal(h.record.recover, true);
    h.controller.receive("restore:" + key + ":22222222", {page:1, pages:4, total:40});
    assert.equal(h.record.page, 1);
    assert.equal(h.record.recover, false);
    assert.equal(h.notifications, 0);
});

test("only one completion notification per generation", () => {
    const h = harness();
    const a = h.controller.begin();
    h.watches.at(-1).done({result_status:"ready"});
    h.result("normal", a);
    h.result("restore", a);
    assert.equal(h.notifications, 1);
    const b = h.controller.begin();
    h.result("normal", b);
    assert.equal(h.notifications, 2);
});


test("cold reload reconnects without generating a new token", () => {
    const token = "task(" + "b".repeat(32) + "." + "c".repeat(32) + ".m)";
    const h = harness({token, delivered:false, serverDone:false, terminal:false});
    assert.equal(h.controller.tryBegin(), "forge-workspace-no-submit");
    assert.equal(h.watches.at(-1).token, token);
    h.watches.at(-1).done({result_status:"ready", result_stats:"Time taken: 5 min."});
    assert.notEqual(h.controller.tryBegin(), token);
});

test("unknown after grace period permits a fresh manual submission only", () => {
    const h = harness();
    const token = h.controller.begin();
    h.watches.at(-1).done({result_status:"unknown", active:false, queued:false});
    assert.equal(h.record.serverDone, true);
    assert.equal(h.record.terminal, true);
    assert.match(h.stats[1], /not restarted/);
    assert.notEqual(h.controller.tryBegin(), token);
});

test("gallery layout modes preserve mobile preview transport and legacy tokens", () => {
    const prefix = "task(" + "a".repeat(32) + "." + "b".repeat(32);
    for (const [mode, mobile, suffix, paged] of [
        ["auto", false, "", false], ["auto", true, ".m", true],
        ["paged", false, ".p", true], ["paged", true, ".m", true],
        ["full", false, "", false], ["full", true, ".f", false],
        ["invalid", true, ".m", true],
    ]) {
        assert.equal(forgeGalleryTokenSuffix(mode, mobile), suffix);
        const token = prefix + suffix + ")";
        assert.equal(forgePublicTask(token), "task(" + "a".repeat(32) + ")");
        assert.equal(forgeMobileToken(token), mobile);
        assert.equal(forgePaginatedToken(token), paged);
        const h = harness({token, page:2, pages:4, total:40, serverDone:true, delivered:true});
        assert.equal(h.controller.requestRestore(), token + (paged ? "#2" : ""));
        h.controller.receive("restore:" + token + ":12345678", paged ? {page:2, pages:4, total:40} : null);
        assert.equal(h.record.delivered, true);
        assert.equal(h.record.recover, false);
        assert.equal(h.record.pages, paged ? 4 : 0);
    }
    assert.equal(forgePublicTask(prefix + ".x)"), null);
});


test("manual generation reconciles same-token completion from another tab", () => {
    const token = "task(" + "b".repeat(32) + "." + "c".repeat(32) + ")";
    const h = harness({token, startedAt:1, serverDone:false, delivered:false, terminal:false});
    h.controller.resume();
    const oldWatch = h.watches.at(-1);
    h.durable({...h.record, serverDone:true, delivered:true});
    const next = h.controller.tryBegin();
    assert.notEqual(next, "forge-workspace-no-submit");
    assert.notEqual(next, token);
    assert.equal(oldWatch.cancelled, true);
    assert.equal(h.record.token, next);
    oldWatch.done({result_status:"ready"});
    assert.equal(h.record.serverDone, false);
});

test("newer pending workspace task is adopted instead of resubmitted", () => {
    const token = "task(" + "b".repeat(32) + "." + "c".repeat(32) + ")";
    const next = "task(" + "d".repeat(32) + "." + "e".repeat(32) + ")";
    const h = harness({token, startedAt:1, serverDone:true, delivered:true});
    h.durable({token:next, startedAt:2, serverDone:false, delivered:false});
    assert.equal(h.controller.tryBegin(), "forge-workspace-no-submit");
    assert.equal(h.record.token, next);
    assert.equal(h.watches.at(-1).token, next);
});


test("a newer completed durable task permits the next manual generation", () => {
    const a = "task(" + "b".repeat(32) + "." + "c".repeat(32) + ")";
    const b = "task(" + "d".repeat(32) + "." + "e".repeat(32) + ")";
    const h = harness({token:a, startedAt:1, serverDone:false, delivered:false});
    h.durable({token:b, startedAt:2, serverDone:true, delivered:true});
    const next = h.controller.tryBegin();
    assert.notEqual(next, "forge-workspace-no-submit");
    assert.notEqual(next, a);
    assert.notEqual(next, b);
    assert.equal(h.record.token, next);
});

test("failed durable publish abandons an unsubmitted generation", () => {
    const h = harness();
    const token = h.controller.begin();
    h.controller.abortUnsubmitted(token);
    assert.equal(h.record.serverDone, true);
    assert.equal(h.record.terminal, true);
    assert.equal(h.busy, false);
    assert.match(h.record.warning, /not submitted/);
    assert.equal(h.notifications, 0);
});


test("restart identity expires a missing task without resubmitting", () => {
    const {forgeRestartedTaskMissing} = require("../javascript/generationRecovery.js");
    const h = harness();
    const token = h.controller.begin();
    const first = "a".repeat(32), second = "b".repeat(32);
    h.controller.rememberServer(token, {server_instance:first, result_status:"pending"});
    assert.equal(h.record.serverInstance, first);
    const missing = {server_instance:second, result_status:"unknown", active:false, queued:false};
    assert.equal(forgeRestartedTaskMissing(first, missing), true);
    assert.equal(forgeRestartedTaskMissing(first, {...missing, result_status:"pending"}), false);
    assert.equal(forgeRestartedTaskMissing(first, {...missing, server_instance:first}), false);
    assert.equal(forgeRestartedTaskMissing(first, null), false);
    h.watches.at(-1).done(missing);
    assert.equal(h.busy, false);
    assert.equal(h.record.terminal, true);
    assert.match(h.record.warning, /Forge restarted/);
    const watches = h.watches.length;
    h.controller.resume(true);
    assert.equal(h.watches.length, watches);
    assert.equal(h.record.token, token);
    assert.notEqual(h.controller.tryBegin(), token);
});

test("legacy old tasks use a short grace but new submissions retain registration time", () => {
    const {forgeRecoveryGrace} = require("../javascript/generationRecovery.js");
    assert.equal(forgeRecoveryGrace({startedAt: 1000}, 100000), 5);
    assert.equal(forgeRecoveryGrace({startedAt: 1000}, 2000), 90);
    assert.equal(forgeRecoveryGrace({startedAt: 1000, serverInstance: "a".repeat(32)}, 100000), 5);
});

test("current recoverable gallery can switch between full and paged layouts", () => {
    const token = "task(" + "a".repeat(32) + "." + "b".repeat(32) + ".m)";
    const h = harness({token, page:1, pages:4, total:40, serverDone:true, delivered:true, notified:true});
    assert.equal(h.controller.changeLayout("full"), true);
    assert.equal(h.record.layoutOverride, "full");
    assert.equal(h.record.page, 0);
    assert.equal(h.controller.restoring, true);
    h.controller.receive("restore:" + token + ":11111111", null, "full");
    assert.equal(h.record.pages, 0);
    assert.equal(h.record.recover, false);
    assert.equal(h.controller.changeLayout("paged"), true);
    h.controller.receive("restore:" + token + ":22222222", {page:0,pages:4,total:40}, "paged");
    assert.equal(h.record.pages, 4);
    assert.equal(h.controller.changePage(1), true);
    h.controller.receive("restore:" + token + ":33333333", {page:1,pages:4,total:40}, "paged");
    assert.equal(h.record.page, 1);
    assert.equal(h.record.recover, false);
});
