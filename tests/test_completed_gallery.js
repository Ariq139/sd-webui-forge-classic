const test = require("node:test");
const assert = require("node:assert/strict");
const {ForgeCompletedPageState} = require("../javascript/completedGallery.js");

function page(revision, number, completed, attempt = 1) {
    return {revision, page:number, pages:Math.ceil(completed/12), completed, expected:50,
        retained:completed, attempt, finished:false, entries:[]};
}

test("50-image job can display the first 25 before completion", () => {
    const state = new ForgeCompletedPageState();
    state.reset("a");
    assert.equal(state.observe(page(25, 2, 25)), true);
    assert.equal(state.accept("a", -1, page(25, 2, 25)), true);
    assert.equal(state.page.completed, 25);
    assert.equal(state.page.pages, 3);
    assert.equal(state.move(-1), true);
    assert.equal(state.wanted, 1);
    assert.equal(state.accept("a", 1, page(26, 1, 26)), true);
    assert.equal(state.wanted, 1);
});

test("late task and page responses cannot replace current results", () => {
    const state = new ForgeCompletedPageState();
    state.reset("a");
    state.observe(page(30, 2, 30));
    assert.equal(state.accept("a", -1, page(29, 2, 29)), false);
    assert.equal(state.accept("a", -1, page(30, 2, 30)), true);
    state.move(-1);
    assert.equal(state.accept("a", -1, page(31, 2, 31)), false);
    state.reset("b");
    assert.equal(state.accept("a", -1, page(32, 2, 32)), false);
});

test("OOM retry resets the page but not revision ordering", () => {
    const state = new ForgeCompletedPageState();
    state.reset("a");
    state.accept("a", -1, page(25, 2, 25));
    state.move(-1);
    state.observe(page(26, 0, 0, 2));
    assert.equal(state.wanted, -1);
    assert.equal(state.accept("a", -1, page(25, 2, 25)), false);
    assert.equal(state.accept("a", -1, page(27, 0, 1, 2)), true);
    assert.equal(state.page.attempt, 2);
});


test("a retry response for an older manual page returns to latest", () => {
    const state = new ForgeCompletedPageState();
    state.reset("a");
    assert.equal(state.accept("a", -1, page(25, 2, 25)), true);
    state.move(-1);
    assert.equal(state.accept("a", 1, page(26, 0, 0, 2)), false);
    assert.equal(state.wanted, -1);
    assert.equal(state.accept("a", -1, page(27, 0, 1, 2)), true);
});


test("completed selection and actions use stable image IDs in displayed page order", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const calls = [];
    const gallery = new ForgeCompletedGallery("txt2img", {action: (...args) => {calls.push(args); return true;}});
    gallery.state.reset("task-a");
    const entries = [{id:5, available:true}, {id:9, available:true}, {id:11, available:false}];
    gallery.state.page = {entries};
    const a = {entry:entries[0]}, b = {entry:entries[1]}, unavailable = {entry:entries[2]};
    gallery.cards.set(9,b); gallery.cards.set(5,a); gallery.cards.set(11,unavailable);
    assert.equal(gallery.adjacent(a,1), b);
    assert.equal(gallery.adjacent(a,-1), b);
    assert.equal(gallery.adjacent(b,1), a);
    assert.equal(gallery.action(b,"img2img"), true);
    assert.deepEqual(calls, [["txt2img","img2img","task-a",9]]);
    assert.equal(gallery.action(unavailable,"save"), false);
    gallery.cards.delete(9);
    assert.equal(gallery.action(b,"save"), false);
    assert.equal(gallery.adjacent(a,1), a);
});

test("late full-resolution response cannot change a replacement viewer", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const gallery = new ForgeCompletedGallery("txt2img",{});
    gallery.state.reset("task-a");
    const a = {entry:{id:1,available:true,width:1024,height:1024}};
    const b = {entry:{id:2,available:true,width:512,height:512}};
    gallery.cards.set(1,a); gallery.cards.set(2,b);
    const pending = [], shown = [];
    gallery.post = () => new Promise(resolve => pending.push(resolve));
    const first = gallery.loadViewer(a,(...args)=>shown.push(["a",...args]));
    const second = gallery.loadViewer(b,(...args)=>shown.push(["b",...args]));
    const response = {ok:true, blob:async()=>new Blob(["image"],{type:"image/png"})};
    pending[0](response);
    pending[1](response);
    await Promise.all([first,second]);
    assert.equal(shown.length,1);
    assert.equal(shown[0][0],"b");
    assert.ok(gallery.viewURL);
    gallery.cancelViewer();
    assert.equal(gallery.viewURL,null);
});


test("closing viewer aborts in-flight full-resolution request and ignores late results", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const gallery = new ForgeCompletedGallery("img2img",{});
    gallery.state.reset("task-a");
    const card = {entry:{id:1,available:true}};
    gallery.cards.set(1,card);
    let finish, signal, shown = 0;
    gallery.post = (_, data, abortSignal) => {
        assert.equal(data.view,true);
        signal = abortSignal;
        return new Promise(resolve => finish = resolve);
    };
    const loading = gallery.loadViewer(card,()=>shown++);
    gallery.cancelViewer();
    assert.equal(signal.aborted,true);
    finish({ok:true,blob:async()=>new Blob(["late"],{type:"image/png"})});
    await loading;
    assert.equal(shown,0);
    assert.equal(gallery.viewURL,null);
});

test("completed viewer loads adjacent pages and selects their boundary image", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img", {});
    const a={entry:{id:1,available:true}}, b={entry:{id:2,available:true}}, c={entry:{id:3,available:true}};
    g.state.reset("a");
    g.state.page={page:0,pages:2,attempt:1,entries:[a.entry,b.entry]};
    g.cards.set(1,a);g.cards.set(2,b);
    g.refresh=async()=>{
        assert.equal(g.state.wanted,1);
        g.state.page={page:1,pages:2,attempt:1,entries:[c.entry]};
        g.cards.clear();g.cards.set(3,c);
    };
    assert.equal(await g.navigateViewer(a,1),b);
    assert.equal(await g.navigateViewer(b,1),c);
    assert.equal(g.viewerNavigation,null);
});


test("Latest jumps to newest page even while already following and persists the sentinel", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const writes = [], calls = [];
    const g = new ForgeCompletedGallery("txt2img", {writePage:(...args)=>writes.push(args)});
    g.state.reset("a");
    g.state.wanted = 1;
    g.refresh = async force => calls.push([force, g.state.wanted, g.selectNewest]);
    await g.latest();
    await g.latest();
    assert.deepEqual(calls, [[true,-1,true],[true,-1,true]]);
    assert.deepEqual(writes, [["txt2img","a",-1],["txt2img","a",-1]]);
});

test("Latest rejects delayed responses for a previously selected page", () => {
    const s = new ForgeCompletedPageState();
    s.reset("a");
    s.accept("a",-1,page(25,2,25));
    s.move(-1);
    s.wanted = -1;
    assert.equal(s.accept("a",1,page(26,1,26)),false);
    assert.equal(s.accept("a",-1,page(26,2,26)),true);
});


test("Latest aborts an older page request and only renders the fresh response", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img",{enabled:()=>true,visible:()=>true});
    g.state.reset("a");
    g.state.accept("a",-1,page(25,2,25));
    g.state.move(-1);
    const pending=[], rendered=[];
    g.reconcile=()=>{};
    g.render=()=>rendered.push(g.state.page.page);
    g.post=(_,data,signal)=>new Promise(resolve=>pending.push({data,signal,resolve}));
    const old=g.refresh(), latest=g.latest();
    assert.equal(pending[0].data.page,1);
    assert.equal(pending[0].signal.aborted,true);
    assert.equal(pending[1].data.page,-1);
    pending[1].resolve({ok:true,json:async()=>page(38,3,38)});
    await latest;
    pending[0].resolve({ok:true,json:async()=>page(26,1,26)});
    await old;
    assert.deepEqual(rendered,[3]);
    assert.equal(g.state.wanted,-1);
});

test("failed follow-latest request remains retryable without another generation poll", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img",{enabled:()=>true,visible:()=>true});
    g.state.reset("a");
    g.reconcile=()=>{};
    g.render=()=>{};
    g.post=async()=>({ok:false});
    await g.latest();
    assert.ok(g.pageError.includes("Tap Latest"));
    g.post=async()=>({ok:true,json:async()=>page(38,3,38)});
    await g.latest();
    assert.equal(g.pageError,"");
    assert.equal(g.state.page.page,3);
});


test("Latest follows selection until a user chooses another image", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img", {});
    g.state.reset("a");
    const a={entry:{id:1,available:true}}, b={entry:{id:2,available:true}}, c={entry:{id:3,available:true}};
    g.cards.set(1,a); g.syncSelection([a.entry]);
    assert.equal(g.selectedId,1);
    g.cards.set(2,b); g.syncSelection([a.entry,b.entry]);
    assert.equal(g.selectedId,2);
    assert.equal(g.selectCard(a),true);
    g.cards.set(3,c); g.syncSelection([a.entry,b.entry,c.entry]);
    assert.equal(g.selectedId,1);
    g.selectNewest=true; g.syncSelection([a.entry,b.entry,c.entry]);
    assert.equal(g.selectedId,3);
});

test("retention clamps a manual page without losing the follow sentinel", () => {
    const s = new ForgeCompletedPageState();
    s.reset("a");
    s.wanted=10;
    assert.equal(s.accept("a",10,page(25,2,25)),true);
    assert.equal(s.wanted,2);
    s.wanted=-1;
    assert.equal(s.accept("a",-1,page(38,3,38)),true);
    assert.equal(s.wanted,-1);
});

test("Latest retries a failed thumbnail, but does not retry on each poll", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img", {});
    g.state.reset("a");
    const card={entry:{id:1,available:true},node:{},url:null,failed:true};
    g.cards.set(1,card);
    g.panel={};
    g.nodes={grid:{children:[card.node]}};
    g.updateSelection=()=>{}; g.pump=()=>{};
    g.refresh=async()=>g.render([card.entry]);
    g.render([card.entry]);
    assert.equal(card.failed,true);
    await g.latest();
    assert.equal(card.failed,false);
    assert.equal(g.retryThumbnails,false);
    card.failed=true;
    g.render([card.entry]);
    assert.equal(card.failed,true);
});

test("OOM retry first reported by a page response discards old-attempt cards", async () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const g = new ForgeCompletedGallery("txt2img", {enabled:()=>true,visible:()=>true});
    g.state.reset("a");
    g.state.accept("a",-1,page(25,2,25));
    g.state.move(-1);
    g.cards.set(1,{entry:{id:1,available:true}});
    g.releaseCard=()=>{};
    g.reconcile=()=>{};
    g.post=async()=>({ok:true,json:async()=>page(26,0,0,2)});
    // Do not schedule a follow-up test timer; assert the immediate reset.
    g.paused=false;
    const clear=g.clearCards.bind(g);
    g.clearCards=()=>{clear();g.paused=true;};
    await g.refresh();
    assert.equal(g.cards.size,0);
    assert.equal(g.state.page,null);
    assert.equal(g.state.wanted,-1);
});


test("live selection keeps stable result identity and per-image metadata", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    const gallery = new ForgeCompletedGallery("txt2img", {});
    gallery.state.reset("task-a");
    const a = {entry:{id:1,available:true,infotext:"prompt A"},url:"blob:a"};
    const b = {entry:{id:2,available:true,infotext:"prompt B"},url:"blob:b"};
    gallery.cards.set(1,a);
    gallery.cards.set(2,b);
    gallery.syncSelection([a.entry,b.entry]);
    assert.equal(gallery.cards.get(gallery.selectedId).entry.infotext,"prompt B");
    gallery.selectCard(a);
    assert.equal(gallery.cards.get(gallery.selectedId).url,"blob:a");
    assert.equal(gallery.cards.get(gallery.selectedId).entry.infotext,"prompt A");
});


test("Forge completed gallery stays open after generation and native delivery", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    let live = true, native = false;
    const anchor = {};
    const gallery = new ForgeCompletedGallery("txt2img", {
        enabled: () => true, visible: () => true, anchor: () => anchor,
        primary: () => live, nativeDelivered: () => native, secondary: () => true
    });
    gallery.setTask("a");
    gallery.state.summary = {...page(25, 2, 25), finished:false};
    gallery.panel = {open:true, hidden:false, previousElementSibling:anchor, remove() {}};
    const node = () => ({textContent:"", disabled:false, hidden:false});
    gallery.nodes = {
        title:node(), label:node(), pageLabel:node(), prev:node(), next:node(),
        latest:{getAttribute:() => "false", setAttribute() {}, disabled:false},
        empty:node()
    };
    gallery.updateSelection = () => {};

    gallery.reconcile();
    assert.equal(gallery.panel.open, true);
    assert.equal(gallery.panel.hidden, false); // visible with live Forge main gallery

    gallery.state.summary = {...page(26, 2, 25), finished:true};
    live = false;
    native = true;
    gallery.reconcile();
    assert.equal(gallery.panel.open, true); // must not auto-collapse on completed generation
    assert.equal(gallery.panel.hidden, false); // must not disappear when native gallery arrives

    gallery.panel.open = false; // a deliberate user close is still respected
    gallery.secondaryOpen = false;
    gallery.reconcile();
    assert.equal(gallery.panel.open, false);
    assert.equal(gallery.panel.hidden, false); // summary remains available to reopen

    gallery.setTask("b");
    assert.equal(gallery.secondaryOpen, true); // each new task starts expanded
});

test("Haoming gallery mode removes Forge live and completed panels", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    let forge = true;
    let removedPrimary = 0, removedSecondary = 0;
    const gallery = new ForgeCompletedGallery("img2img", {
        enabled:() => forge, secondary:() => forge,
        visible:() => true, anchor:() => ({})
    });
    gallery.state.reset("task-a");
    gallery.state.summary = page(25, 2, 25);
    gallery.panel = {open:true, remove() {removedSecondary++;}};
    gallery.primaryPanel = {remove() {removedPrimary++;}};
    gallery.primaryAnchor = {classList:{remove() {}}};
    forge = false;
    gallery.reconcile();
    assert.equal(gallery.panel, null);
    assert.equal(gallery.primaryPanel, null);
    assert.equal(removedSecondary, 1);
    assert.equal(removedPrimary, 1);
});

test("Forge's secondary gallery remains enabled alongside primary and native views", () => {
    const {ForgeCompletedGallery} = require("../javascript/completedGallery.js");
    let enabled = true;
    const gallery = new ForgeCompletedGallery("txt2img", {
        secondary:() => enabled,
        primary:() => true, nativeDelivered:() => true
    });
    assert.equal(gallery.secondaryShouldShow(), true);
    enabled = false;
    assert.equal(gallery.secondaryShouldShow(), false);
});
