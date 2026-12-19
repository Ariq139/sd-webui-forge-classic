// Regression fixtures for Gradio 5 components whose elem_id is on a wrapper.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const read = name => fs.readFileSync(path.join(__dirname, "..", name), "utf8");
const script = read("script.js");
const ui = read("javascript/ui.js");
const viewer = read("javascript/imageviewer.js");
const extensions = read("javascript/extensions.js");
const params = read("javascript/generationParams.js");
const history = read("javascript/history.js");
const dragdrop = read("javascript/dragdrop.js");
const images = read("javascript/imageDragAndDrop.js");
const settingsJs = read("javascript/settings.js");
const hires = read("javascript/hires_fix.js");
const accordion = read("javascript/inputAccordion.js");

function between(source, start, end) {
    const a = source.indexOf(start);
    const b = source.indexOf(end, a + start.length);
    assert.ok(a >= 0 && b > a, `Cannot locate source section: ${start}`);
    return source.slice(a, b);
}

function makeButton() {
    return {isConnected:true, disabled:false, clicks:0,
        matches: s => s === "button", click() { this.clicks++; }};
}
function makeWrapper(button) {
    return {isConnected:true, matches:()=>false, querySelector:s => s === "button" ? button : null};
}
function makeClickHelper(root) {
    return new Function("gradioApp", "document",
        between(script, "function forgeClickGradioButton(", "const uiUpdateCallbacks") +
        "\nreturn forgeClickGradioButton;")(() => root, {getElementById:()=>null});
}

test("Programmatic Gradio click reaches the native button inside a wrapper", () => {
    const native = makeButton(), inner = makeButton(), disabled = makeButton();
    disabled.disabled = true;
    const fields = {native, wrapped:makeWrapper(inner), disabled:makeWrapper(disabled)};
    const click = makeClickHelper({getElementById: id => fields[id] || null});
    assert.equal(click("native"), true);
    assert.equal(native.clicks, 1);
    assert.equal(click("wrapped"), true);
    assert.equal(inner.clicks, 1);
    assert.equal(click("disabled"), false);
    assert.equal(disabled.clicks, 0);
    assert.equal(click("not-rendered"), false);
    inner.isConnected = false;
    assert.equal(click("wrapped"), false);
});

test("Checkpoint card updates live model inputs and submits the wrapped hidden button", () => {
    const checkpoint = {value:"", events:[], dispatchEvent(e) { this.events.push(e.type); }};
    const modules = {value:"", events:[], dispatchEvent(e) { this.events.push(e.type); }};
    const ckptField = {matches:()=>false, querySelector:()=>checkpoint};
    const modulesField = {matches:()=>false, querySelector:()=>modules};
    const trigger = makeButton();
    const fields = {change_checkpoint_text:ckptField, change_modules_text:modulesField,
        change_checkpoint:makeWrapper(trigger)};
    const root = {getElementById: id => fields[id] || null};
    const click = makeClickHelper(root);
    const updateInput = input => input.dispatchEvent({type:"input"});
    const select = new Function("gradioApp", "updateInput", "forgeClickGradioButton", "console",
        between(ui, "function selectCheckpoint(", "function currentImg2imgSourceResolution(") +
        "\nreturn selectCheckpoint;")(() => root, updateInput, click, {warn() {}});
    assert.equal(select("Models/test.safetensors", ["vae.safetensors"]), true);
    assert.equal(checkpoint.value, "Models/test.safetensors");
    assert.equal(modules.value, '["vae.safetensors"]');
    assert.deepEqual(checkpoint.events, ["input"]);
    assert.deepEqual(modules.events, ["input"]);
    assert.equal(trigger.clicks, 1);

    delete fields.change_modules_text;
    assert.equal(select("new-model", ["other-vae"]), false);
    assert.equal(trigger.clicks, 1, "Must not submit stale settings");
});

test("Img2img resize preview invokes its hidden native Gradio action", () => {
    const hidden = makeButton();
    const click = makeClickHelper({getElementById:id=>id==="img2img_update_resize_to" ? makeWrapper(hidden) : null});
    const jobs = [];
    const fn = new Function("setTimeout", "forgeClickGradioButton",
        between(ui, "function updateImg2imgResizeToTextAfterChangingImage(", "function setRandomSeed(") +
        "\nreturn updateImg2imgResizeToTextAfterChangingImage;")((fn,ms)=>{jobs.push({fn,ms});}, click);
    assert.deepEqual(fn(), []);
    assert.equal(jobs[0].ms, 500);
    jobs[0].fn();
    assert.equal(hidden.clicks, 1);
});

test("Lightbox Save clicks the actual gallery Save button", () => {
    const save = makeButton();
    const root = {getElementById: id => id === "save_txt2img" ? makeWrapper(save) : null};
    const click = makeClickHelper(root);
    const gallery = {id:"txt2img_gallery", isConnected:true,
        closest: selector => selector.includes("#txt2img_gallery_container")
            ? {id:"txt2img_gallery_container"} : null};
    const api = new Function("gradioApp", "forgeClickGradioButton", "modalGallery",
        "modalPageTransition", "modalCompleted",
        between(viewer, "function saveImage() {", "function modalSaveImage(") +
        "\nreturn saveImage;")(() => root, click, gallery, null, null);
    api();
    assert.equal(save.clicks, 1);
});

test("Extension index Install uses live input and restores button if hidden handler disappears", () => {
    const input = {value:"", events:[], dispatchEvent(e){this.events.push(e.type);}};
    const hidden = makeButton(), fields = {
        extension_to_install:{matches:()=>false,querySelector:()=>input},
        install_extension_button:makeWrapper(hidden),
    };
    const root = {getElementById:id => fields[id] || null};
    const click = makeClickHelper(root);
    const jobs = [];
    const install = new Function("gradioApp", "updateInput", "forgeClickGradioButton", "queueMicrotask",
        between(extensions, "function install_extension_from_index(", "function config_state_confirm_restore(") +
        "\nreturn install_extension_from_index;")(
        () => root, element => element.dispatchEvent({type:"input"}), click, fn => jobs.push(fn));
    const card = {disabled:false,textContent:"Install"};
    assert.equal(install(card, "https://example.com/repo"), false);
    assert.equal(input.value, "https://example.com/repo");
    assert.deepEqual(input.events, ["input"]);
    assert.equal(card.textContent, "Installing...");
    jobs.shift()();
    assert.equal(hidden.clicks, 1);

    delete fields.install_extension_button;
    card.disabled = false;
    card.textContent = "Install";
    install(card, "https://example.com/new");
    jobs.shift()();
    assert.equal(card.disabled, false);
    assert.equal(card.textContent, "Install");
});

test("Closing the lightbox refreshes metadata through the selected tab ID", () => {
    const clicks = [];
    class Observer {
        constructor(callback) { this.callback = callback; }
    }
    const selected = {getAttribute: key => key === "data-tab-id" ? "img2img" : null};
    const root = {querySelector: () => selected};
    const observer = new Function("MutationObserver", "gradioApp", "forgeClickGradioButton",
        between(params, "let modalObserver = new MutationObserver(", "function attachGalleryListeners(") +
        "\nreturn modalObserver;")(Observer, () => root, id => clicks.push(id));
    observer.callback([{target:{style:{display:"none"}}}]);
    assert.deepEqual(clicks, ["img2img_generation_info_button"]);
});

test("Send-to reaches tabs in Gradio overflow, even after reordering", () => {
    let overflowClicks = 0, innerClicks = 0, frame = null;
    const overflow = {textContent:"Extras",disabled:false,click:()=>{overflowClicks++;}};
    const inner = {disabled:false,click:()=>{innerClicks++;}};
    let mounted = false;
    const tabs = {
        querySelector:()=>null,
        querySelectorAll:()=>[overflow],
    };
    const nested = {
        querySelector:()=>mounted ? inner : null,
        querySelectorAll:()=>[],
    };
    const root = {getElementById:id=>id==="tabs"?tabs:id==="mode_img2img"?nested:null};
    const source = between(ui, "function forgeClickTabButton(", "function switch_to_img2img() {");
    const api = new Function("gradioApp", "forgeImg2imgModes", "requestAnimationFrame", source +
        "\nreturn {forgeClickTabButton,switch_main_tab,switch_to_img2img_tab};")(
        ()=>root, ["img2img_image","img2img_sketch","inpaint","inpaint_sketch","inpaint_upload","batch"], fn=>{frame=fn;});
    assert.equal(api.switch_main_tab("extras"), true);
    assert.equal(overflowClicks,1);
    // Show a native img2img tab that is mounted only after a frame.
    tabs.querySelector = () => ({disabled:false,click(){}});
    api.switch_to_img2img_tab(2);
    assert.equal(innerClicks,0);
    assert.equal(typeof frame, "function");
    mounted = true;
    frame();
    assert.equal(innerClicks,1);
});

test("Style token clicks work with button or div remove controls without swallowing other clicks", () => {
    let handler, removed = 0;
    const dropdown = {dataset:{}, addEventListener:(name,fn)=>{handler=fn;}};
    const restore = new Function("gradioApp",
        between(ui, "function restoreStyleDeselection(", "function forgeSetupParameterControls(") +
        "\nreturn restoreStyleDeselection;")(() => ({getElementById:id=>id==="txt2img_styles"?dropdown:null}));
    restore("txt2img");
    assert.equal(typeof handler,"function");
    const remove = {click(){removed++;}};
    const token = {querySelector:()=>remove};
    const calls=[];
    handler({target:{closest:s=>s===".token"?token:null}, preventDefault:()=>calls.push("prevent"),
        stopPropagation:()=>calls.push("stop")});
    assert.equal(removed,1);
    assert.deepEqual(calls,["prevent","stop"]);
    handler({target:{closest:s=>s===".token-remove"?remove:token},
        preventDefault:()=>{throw Error("Native button click swallowed");},
        stopPropagation:()=>{throw Error("Native button click swallowed");}});
    assert.equal(removed,1);
    token.querySelector=()=>null;
    handler({target:{closest:s=>s===".token"?token:null},
        preventDefault:()=>{throw Error("Missing button click swallowed");},
        stopPropagation:()=>{throw Error("Missing button click swallowed");}});
});

test("Prompt drag-and-drop targets the actual prompt instead of assuming tab index 1", () => {
    const tabWrapper = {id:"img2img_prompt"};
    const target = {closest:()=>tabWrapper};
    const active = {getAttribute:()=> "txt2img"};
    const choose = new Function("gradioApp",
        between(dragdrop,"function dragDropPromptTab(", "window.document.addEventListener(") +
        "\nreturn dragDropPromptTab;")(() => ({querySelector:()=>active}));
    assert.equal(choose(target),"img2img");
    assert.equal(choose({closest:()=>({id:"txt2img_neg_prompt"})}),"txt2img");
    assert.equal(choose({closest:()=>null}),"txt2img");
    assert.doesNotMatch(dragdrop, /get_tab_index\("tabs"\)\s*==\s*1/);
    assert.equal((dragdrop.match(/new Event\("change", \{bubbles: true\}\)/g)||[]).length,3);
});

test("Undo/redo tolerates absent or remounted optional prompt textareas", () => {
    let available, update, ctrl=0;
    const fields = new Map();
    const makeTextarea = () => ({
        value:"first", handlers:{}, addEventListener(name,fn){this.handlers[name]=fn;},
    });
    const first = makeTextarea();
    fields.set("#txt2img_prompt textarea", first);
    const root = {querySelector:key=>fields.get(key)||null};
    const opts = {undo_redo:true};
    new Function("onOptionsAvailable","onAfterUiUpdate","gradioApp","document",
        "opts","getUIOption","updateInput",history)(
        fn=>{available=fn;}, fn=>{update=fn;}, ()=>root,{querySelector:()=>null},opts,
        (name,fallback)=>opts[name]??fallback,()=>{ctrl++;});
    assert.doesNotThrow(()=>available());
    assert.equal(typeof first.handlers.keydown,"function");
    const oldHandler = first.handlers.keydown;
    update();
    assert.equal(first.handlers.keydown,oldHandler, "Duplicate listeners must not be added");
    const newer = makeTextarea();
    fields.set("#txt2img_prompt textarea",newer);
    update();
    assert.equal(typeof newer.handlers.keydown,"function", "Remounted inputs need new listeners");
    const event = {key:"Z",ctrlKey:true,shiftKey:true,preventDefault(){this.handled=true;}};
    newer.handlers.keydown(event);
    assert.equal(event.handled,true);
});

test("Optional image hover handler ignores hidden tabs and binds once after mount", () => {
    let available, update;
    const elements = {};
    const opts = {remove_image_on_hover:true};
    new Function("onOptionsAvailable","onAfterUiUpdate","gradioApp","document",
        "opts","getUIOption",images)(
        fn=>{available=fn;},fn=>{update=fn;},
        ()=>({getElementById:id=>elements[id]||null}),{getElementById:()=>null},
        opts,(name,fallback)=>opts[name]??fallback);
    assert.doesNotThrow(()=>available());
    const listeners=[];
    elements.extras_image={addEventListener:(name,fn)=>listeners.push(fn),
        querySelector:()=>null};
    update();
    update();
    assert.equal(listeners.length,1);
    opts.remove_image_on_hover=false;
    assert.doesNotThrow(()=>listeners[0]({dataTransfer:{types:["text/html"]}}));
});

test("Active tab lookup finds Gradio 5 nested tab panels and aria-selected buttons", () => {
    const txt = {id:"tab_txt2img",isConnected:true,getClientRects:()=>[],
        hidden:false};
    const img = {id:"tab_img2img",isConnected:true,getClientRects:()=>[{}],
        hidden:false};
    const selected = {getAttribute:name=>name==="data-tab-id"?"img2img":null};
    const tabs = {querySelectorAll:()=>[txt,img]};
    const root = {querySelector:()=>selected,getElementById:id=>id==="tabs"?tabs:null};
    const api = new Function("gradioApp","getComputedStyle",
        between(script,"function get_uiCurrentTab() {","/**\n * Read a frontend option") +
        "\nreturn {get_uiCurrentTab,get_uiCurrentTabContent};")(
        ()=>root, elem=>({display:elem.hidden?"none":"flex"}));
    assert.equal(api.get_uiCurrentTabContent(),img);
    img.hidden=true; img.getClientRects=()=>[];
    txt.hidden=false; txt.getClientRects=()=>[{}];
    assert.equal(api.get_uiCurrentTabContent(),txt);
});

test("Ctrl+Enter, Alt+Enter and Escape reach native buttons despite Gradio wrappers", () => {
    let listener, watcher;
    const parent = {isConnected:true,
        querySelector:selector=>fields[selector.replace("[id$=_","").replace("]","")]||null};
    const fields={};
    for (const key of ["generate","interrupt","interrupting","skip"]) {
        const button=makeButton();
        const wrapper=makeWrapper(button);
        wrapper.getClientRects=()=>wrapper.visible?[{}]:[];
        wrapper.visible=key==="generate"||key==="skip";
        button.getClientRects=()=>[{}];
        fields[key]=wrapper;
    }
    const win={};
    const observed=[];
    class Observer {
        constructor(callback){this.callback=callback;watcher=this;}
        observe(node,opts){observed.push({node,opts});}
        disconnect(){this.disconnected=true;}
    }
    const doc={
        addEventListener(name,fn){if(name==="keydown") listener=fn;},
        querySelector:()=>null,activeElement:null,
    };
    new Function("document","get_uiCurrentTabContent","getComputedStyle","opts","window","MutationObserver",
        "forgePublicTask",between(script,
            'document.addEventListener("keydown", function (e) {',
            "/**\n * Check whether an UI element") + "\n")(
        doc,()=>parent,()=>({display:"block",visibility:"visible"}),
        {ctrl_enter_interrupt:false},win,Observer,()=>true);
    const press=(key,flags={})=>{
        const event={key,preventDefault(){this.prevented=true;},...flags};
        listener(event);return event;
    };
    assert.equal(press("Enter",{ctrlKey:true}).prevented,true);
    assert.equal(fields.generate.querySelector("button").clicks,1);
    assert.equal(press("Enter",{altKey:true}).prevented,true);
    assert.equal(fields.skip.querySelector("button").clicks,1);
    fields.interrupt.visible=true;
    assert.equal(press("Escape").prevented,true);
    assert.equal(fields.interrupt.querySelector("button").clicks,1);
    press("Enter",{ctrlKey:true});
    assert.equal(fields.interrupt.querySelector("button").clicks,2);
    assert.equal(observed[0].node,parent, "Watch wrapper remounts and style changes");
    fields.interrupt.visible=false;
    watcher.callback();
    assert.equal(fields.generate.querySelector("button").clicks,2);
    assert.equal(watcher.disconnected,true);
});

test("Settings Show all pages button binds even if search markup uses a textarea or is absent", () => {
    const callbacks = {};
    const button={dataset:{},addEventListener:(name,cb)=>{callbacks[name]=cb;}};
    const root={
        querySelector:()=>null,
        getElementById:id=>id==="settings_show_all_pages"?button:null,
    };
    let shown=0;
    const fn=new Function("settingsSetupNavigation","gradioApp","settingsShowAllTabs",
        "settingsPanels","clearTimeout","setTimeout",
        between(settingsJs,"function setupSettingsSearch() {","function startSettingsLayoutObserver() {") +
        "\nreturn setupSettingsSearch;")(()=>({}),()=>root,()=>{shown++;},()=>[],
            ()=>{},()=>0);
    assert.equal(fn(),true);
    callbacks.click();
    assert.equal(shown,1);
});

test("Accordion preset changes before hydration do not crash and can later update", () => {
    let current=null,setup=0,applied=0;
    const fn=new Function("gradioApp","setupAccordion",
        between(accordion,"function inputAccordionChecked(","function setupAccordion(") +
        "\nreturn inputAccordionChecked;")(
        ()=>({getElementById:()=>current}),()=>{setup++;});
    assert.equal(fn("txt2img_hr",true),false);
    current={visibleCheckbox:null};
    assert.equal(fn("txt2img_hr",true),false);
    assert.equal(setup,1);
    current.visibleCheckbox={checked:false};
    current.onVisibleCheckboxChange=()=>{applied++;};
    assert.equal(fn("txt2img_hr",true),true);
    assert.equal(current.visibleCheckbox.checked,true);
    assert.equal(applied,1);
});

test("Hires fix js returns parameters when slider controls are absent or remounting", () => {
    const fields={};
    const root={getElementById:id=>fields[id]||null};
    const callback=new Function("gradioApp","getUIOption",hires+
        "\nreturn onCalcResolutionHires;")(()=>root,(key,fallback)=>fallback);
    const args=[true,512,768,2,0,0];
    assert.deepEqual(callback(...args),args);
    const row={style:{}},changes=[];
    fields.txt2img_hires_fix_row2=row;
    for(const id of ["txt2img_hr_scale","txt2img_hr_resize_x","txt2img_hr_resize_y"]) {
        fields[id]={classList:{toggle:(name,value)=>changes.push({id,name,value})}};
    }
    callback(...args);
    assert.equal(row.style.display,"");
    assert.equal(changes.length,3);
    assert.equal(changes[0].value,false);
    assert.equal(changes[1].value,true);
});

test("Visible image control lookup handles shadow roots and detached ancestors", () => {
    const doc={nodeType:9};
    const shadow={nodeType:11,parentNode:null};
    const el={nodeType:1,parentNode:shadow};
    let styleReads=0;
    const isVisible=new Function("document","getComputedStyle",
        between(script,"function uiElementIsVisible(","function uiElementInSight(") +
        "\nreturn uiElementIsVisible;")(doc,()=>{
            styleReads++;return {display:"block",visibility:"visible"};});
    assert.equal(isVisible(el),true);
    assert.equal(styleReads,1,"Do not read computed style of a ShadowRoot");
    assert.equal(isVisible({nodeType:1,parentNode:doc}),true);
    assert.equal(isVisible(null),true);
});

test("Lightbox metadata listener does not poll forever when galleries or tabs are hidden", () => {
    let loaded, updated, observer;
    const fields={};
    class Observer {
        constructor(callback) { this.callback=callback;this.observed=[];this.disconnects=0;observer=this; }
        observe(node,opts){this.observed.push({node,opts});}
        disconnect(){this.disconnects++;}
    }
    const src=between(params,"let txt2img_gallery = undefined;","function attachGalleryListeners(");
    new Function("onUiLoaded","onAfterUiUpdate","gradioApp","MutationObserver",
        "setTimeout",src+"\nreturn true;")(
        fn=>{loaded=fn;},fn=>{updated=fn;},
        ()=>({getElementById:id=>fields[id]||null,querySelector:()=>null}),
        Observer,()=>{throw Error("Must not poll hidden tabs");});
    assert.doesNotThrow(()=>loaded());
    assert.doesNotThrow(()=>updated());
    assert.equal(observer.observed.length,0);
    fields.lightboxModal={style:{display:"none"}};
    updated();
    updated();
    assert.equal(observer.observed.length,1);
    assert.equal(observer.observed[0].node,fields.lightboxModal);
    const newer={style:{display:"none"}};
    fields.lightboxModal=newer;
    updated();
    assert.equal(observer.observed.length,2);
    assert.equal(observer.observed[1].node,newer);
    assert.equal(observer.disconnects>=2,true);
});
