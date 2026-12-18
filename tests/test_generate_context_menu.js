const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../javascript/contextMenus.js"), "utf8");
const settings = fs.readFileSync(path.join(__dirname, "../modules/shared_options.py"), "utf8");
const css = fs.readFileSync(path.join(__dirname, "../style.css"), "utf8");
const initializeSource = source.slice(0, source.indexOf("let initResponse = contextMenuInit();"));
assert.ok(initializeSource.includes("let contextMenuInit"), "Expected the context menu initializer");

class FakeElement {
    constructor(id = "", tag = "div") {
        this.id = id;
        this.tagName = tag;
        this.style = {};
        this.attributes = {};
        this.children = [];
        this.handlers = {};
        this.isConnected = true;
    }
    matches(selector) { return selector === "#" + this.id; }
    setAttribute(name, value) { this.attributes[name] = value; }
    addEventListener(name, listener) { this.handlers[name] = listener; }
    append(...nodes) { for (const node of nodes) this.appendChild(node); }
    appendChild(node) { this.children.push(node); node.parent = this; }
    getBoundingClientRect() { return {width: 180, height: 76}; }
    focus() { this.focused = true; }
    click() { this.handlers.click?.({stopPropagation() { this.stopped = true; }}); }
    remove() {
        this.isConnected = false;
        if (this.parent) this.parent.children = this.parent.children.filter(node => node !== this);
    }
    querySelector(selector) {
        if (selector.startsWith("#") && this.id === selector.slice(1)) return this;
        if (selector === ".gradio-container" && this.className === "gradio-container") return this;
        if (selector === "button" && this.tagName === "button") return this;
        for (const child of this.children) {
            const found = child.querySelector(selector);
            if (found) return found;
        }
        return null;
    }
}

function harness() {
    const opts = {};
    let actionCount = 0;
    const root = new FakeElement("gradio-root");
    const theme = new FakeElement("gradio-container");
    theme.className = "gradio-container";
    root.appendChild(theme);
    const document = {
        documentElement: {clientWidth: 390, clientHeight: 820},
        createElement: tag => new FakeElement("", tag),
    };
    const window = {
        getComputedStyle: () => ({background: "black", color: "white", fontFamily: "sans-serif"}),
        addEventListener: () => {},
    };
    const getUIOption = (key, fallback) => opts[key] ?? fallback;
    const init = new Function("getUIOption", "gradioApp", "document", "window", "uiCurrentTab",
        initializeSource + "\nreturn contextMenuInit();");
    const [appendOption, , listen] = init(getUIOption, () => root, document, window, null);
    appendOption("#txt2img_generate", "Generate forever", () => { actionCount++; });
    appendOption("#img2img_generate", "Generate forever", () => {});
    appendOption("#txt2img_interrupt", "Cancel generate forever", () => {});
    appendOption("#img2img_interrupting", "Cancel generate forever", () => {});
    appendOption("#extension_button", "Other extension action", () => {});
    listen();

    function fire(type, id, touchCount = 0, point = {clientX: 25, clientY: 40}) {
        const target = new FakeElement(id);
        const event = {
            type,
            composedPath: () => [target],
            touches: Array.from({length:touchCount}, () => point),
            clientX: point.clientX,
            clientY: point.clientY,
            prevented: false,
            preventDefault() { this.prevented = true; },
        };
        root.handlers[type](event);
        return event;
    }

    return {opts, root, theme, listen, fire, actionCount: () => actionCount};
}

test("Generate context menu setting is a default-on checkbox", () => {
    assert.match(settings, /"forge_show_generate_context_menu": OptionInfo\(True, "Show Generate forever context menu"\)/);
});

test("Desktop right-click opens the menu by default and not after hiding it", () => {
    const h = harness();
    assert.equal(h.fire("contextmenu", "txt2img_generate").prevented, true);
    assert.ok(h.root.querySelector("#context-menu"));
    h.opts.forge_show_generate_context_menu = false;
    h.listen(); // UI update after Apply settings must close any visible menu.
    assert.equal(h.root.querySelector("#context-menu"), null);
    for (const id of ["txt2img_generate", "img2img_generate", "txt2img_interrupt", "img2img_interrupting"]) {
        assert.equal(h.fire("contextmenu", id).prevented, false);
        assert.equal(h.root.querySelector("#context-menu"), null);
    }
    h.opts.forge_show_generate_context_menu = true;
    assert.equal(h.fire("contextmenu", "img2img_generate").prevented, true);
    assert.ok(h.root.querySelector("#context-menu"));
});

test("Mobile one-finger tap is untouched, and two-finger menu obeys setting", () => {
    const h = harness();
    assert.equal(h.fire("touchstart", "txt2img_generate", 1).prevented, false);
    assert.equal(h.root.querySelector("#context-menu"), null);
    assert.equal(h.fire("touchstart", "txt2img_generate", 2).prevented, true);
    assert.ok(h.root.querySelector("#context-menu"));
    h.opts.forge_show_generate_context_menu = false;
    h.listen();
    assert.equal(h.root.querySelector("#context-menu"), null);
    assert.equal(h.fire("touchstart", "txt2img_generate", 2).prevented, false);
    assert.equal(h.root.querySelector("#context-menu"), null);
});

test("Disabling Generate menu does not suppress other registered context menus", () => {
    const h = harness();
    h.opts.forge_show_generate_context_menu = false;
    assert.equal(h.fire("contextmenu", "extension_button").prevented, true);
    assert.ok(h.root.querySelector("#context-menu"));
});

test("Menu renders as a themed opaque popover with semantic, touch-sized actions", () => {
    const h = harness();
    h.fire("contextmenu", "txt2img_generate");
    const menu = h.root.querySelector("#context-menu");
    assert.equal(menu.parent, h.theme, "Theme variables must be inherited from the Gradio container");
    assert.equal(menu.style.background, undefined, "Do not copy a transparent tab background");
    assert.equal(menu.children[0].tagName, "ul");
    const item = menu.children[0].children[0];
    assert.equal(item.tagName, "li");
    const action = item.children[0];
    assert.equal(action.tagName, "button");
    assert.equal(action.type, "button");
    assert.equal(action.focused, true, "Menu must focus its first keyboard action");
    assert.match(css, /#context-menu\s*\{[^}]*background:\s*var\(--background-fill-primary,/s);
    assert.match(css, /#context-menu\s+\.context-menu-items\s*>\s*li\s*>\s*button\s*\{[^}]*min-height:\s*44px/s);
    assert.match(css, /button:focus-visible\s*\{[^}]*outline:\s*2px/s);
});

test("Menu stays inside a narrow viewport when opened at bottom right", () => {
    const h = harness();
    const ev = h.fire("contextmenu", "txt2img_generate", 0, {clientX: 380, clientY: 814});
    assert.equal(ev.prevented, true);
    const menu = h.root.querySelector("#context-menu");
    assert.equal(menu.style.left, "202px");
    assert.equal(menu.style.top, "736px");
    assert.equal(menu.style.maxWidth, "300px");
    assert.equal(menu.style.maxHeight, "804px");
});

test("Semantic action button still runs Generate forever and closes the menu", () => {
    const h = harness();
    h.fire("contextmenu", "txt2img_generate");
    const menu = h.root.querySelector("#context-menu");
    const action = menu.querySelector("button");
    action.click();
    assert.equal(h.actionCount(), 1);
    assert.equal(h.root.querySelector("#context-menu"), null);
});
