// Run: node tests/test_repeat_lifecycle.js
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(require("node:path").join(__dirname, "../javascript/contextMenus.js"), "utf8");
const start = source.indexOf("    function startRepeat(");
const end = source.indexOf("    function cancelTxt2img(", start);
assert.ok(start >= 0 && end > start);

function setup(initial = null) {
    let now = 1000, record = initial, clicks = 0, cancelled = false, warnings = 0, tick;
    const context = vm.createContext({
        repeatTask: () => record,
        nativeInfinite: () => false,
        idleGenerateButton: () => ({click: () => { clicks++; }}),
        document: {visibilityState: "visible"}, navigator: {onLine: true},
        setInterval: callback => { tick = callback; return 1; },
        Date: {now: () => now}, console: {warn: () => {}},
        alert: () => { warnings++; }, cancel: () => { cancelled = true; }
    });
    vm.runInContext(source.slice(start, end) + "\nstartRepeat('txt2img', cancel);", context);
    return {
        advance(ms) { now += ms; if (!cancelled) tick(); },
        set(value) { record = value; },
        hide(value) { context.document.visibilityState = value ? "hidden" : "visible"; },
        get clicks() { return clicks; }, get cancelled() { return cancelled; },
        get warnings() { return warnings; }
    };
}
const pending = token => ({token, serverDone:false, ready:false, terminal:false});
const done = token => ({token, serverDone:true, ready:true, terminal:false});

{
    const s = setup();
    s.advance(500);
    assert.equal(s.clicks, 1);
    s.advance(40001);
    assert.equal(s.cancelled, true);
    assert.equal(s.clicks, 1);
}
{
    const s = setup();
    s.advance(500);
    s.set(pending("a"));
    for (let i=0; i<100; i++) s.advance(1000);
    assert.equal(s.cancelled, false);
    assert.equal(s.clicks, 1);
    s.set({...pending("a"), serverDone:true});
    s.advance(5000);
    assert.equal(s.clicks, 1);
    s.set(done("a"));
    s.advance(500);
    assert.equal(s.clicks, 2);
    s.set(pending("b"));
    s.advance(500);
    assert.equal(s.clicks, 2);
}
{
    const s = setup(pending("a"));
    s.advance(500);
    s.set({...pending("a"), terminal:true, serverDone:true});
    s.advance(500);
    assert.equal(s.cancelled, true);
    assert.equal(s.clicks, 0);
}
{
    const s = setup({...pending("a"), serverDone:true});
    s.advance(500);
    s.advance(90001);
    assert.equal(s.cancelled, true);
    assert.equal(s.clicks, 0);
}
{
    const s = setup(pending("a"));
    s.advance(500);
    s.set(null);
    s.advance(500);
    s.advance(40001);
    assert.equal(s.cancelled, true);
    assert.equal(s.clicks, 0);
}
{
    const s = setup(done("a"));
    s.hide(true);
    s.advance(100000);
    assert.equal(s.clicks, 0);
    s.hide(false);
    s.advance(500);
    assert.equal(s.clicks, 1);
}
{
    const s = setup({...pending("bulk"), serverDone:true, bulkDelivery:true});
    s.advance(500);
    s.advance(90001);
    assert.equal(s.cancelled, false);
    assert.equal(s.clicks, 0);
    s.set(done("bulk"));
    s.advance(500);
    assert.equal(s.clicks, 1);
}
console.log("7 repeat lifecycle scenarios passed");
