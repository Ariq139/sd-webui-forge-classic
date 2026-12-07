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
