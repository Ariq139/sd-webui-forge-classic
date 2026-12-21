const test = require("node:test");
const assert = require("node:assert/strict");
const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../javascript/progressbar.js"), "utf8");
const start = source.indexOf("    function resumeMobilePreview() {");
const end = source.indexOf("    async function pollMobilePreview()", start);

test("mobile preview restarts after visibility/connection suspension without duplicates", () => {
    assert.ok(start >= 0 && end > start);
    const document = {hidden:true};
    const navigator = {onLine:true};
    let polls = 0, aborts = 0;
    const create = new Function("document", "navigator", "pollMobilePreview", "clearTimeout",
        "let divProgress = {}, mobile = true, gallery = {}, previewTimer = 1, previewFailures = 4, previewRequest = null;\n" +
        source.slice(start, end) + "\nreturn {resumeMobilePreview, setRequest:r=>previewRequest=r};");
    const api = create(document, navigator, () => polls++, () => {});
    api.setRequest({abort:()=>aborts++});
    api.resumeMobilePreview();
    assert.equal(aborts, 1);
    document.hidden = false;
    api.resumeMobilePreview();
    assert.equal(polls, 0);
    api.setRequest(null);
    api.resumeMobilePreview();
    assert.equal(polls, 1);
    navigator.onLine = false;
    api.resumeMobilePreview();
    assert.equal(polls, 1);
});

test("resuming a gallery with an old revision refreshes instead of only pumping thumbnails", () => {
    const g = new ForgeCompletedGallery("txt2img", {visible:()=>true});
    g.state.reset("task-a");
    g.state.page = {revision:4};
    g.state.revision = 4;
    g.state.summary = {revision:12};
    g.cards.set(1, {entry:{available:true}});
    let refreshes = 0, pumps = 0;
    g.reconcile = () => {};
    g.refresh = () => refreshes++;
    g.pump = () => pumps++;
    g.resume();
    assert.equal(refreshes, 1);
    assert.equal(pumps, 0);
    g.state.revision = 12;
    g.resume();
    assert.equal(pumps, 1);
    g.paused = true;
    g.pageFailures = 4;
    g.resume();
    assert.equal(refreshes, 2);
    assert.equal(g.pageFailures, 0);
});

test("completed gallery retries a transient final page failure without another progress event", async () => {
    const g = new ForgeCompletedGallery("txt2img", {visible:()=>true, enabled:()=>true});
    g.state.reset("task-a");
    g.reconcile = () => {};
    g.render = () => {};
    let calls = 0;
    g.post = async () => {
        if (++calls === 1) throw new Error("offline");
        return {ok:true, json:async()=>({attempt:1, revision:12, completed:12,
            pages:1, page:0, entries:[], finished:true})};
    };
    await g.refresh();
    assert.ok(g.pageRetryTimer !== null);
    assert.equal(g.pageFailures, 1);
    await new Promise(resolve => setTimeout(resolve, 1250));
    assert.equal(calls, 2);
    assert.equal(g.state.revision, 12);
    assert.equal(g.pageFailures, 0);
    assert.equal(g.pageRetryTimer, null);
});
