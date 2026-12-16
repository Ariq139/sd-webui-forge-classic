// Run with node tests/test_generation_page.js
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const read = name => fs.readFileSync(path.join(__dirname, "../javascript", name), "utf8");
const extract = (s, a, b) => {
    const start = s.indexOf(a), end = s.indexOf(b, start);
    assert.ok(start >= 0 && end > start);
    return s.slice(start, end);
};
const extra = read("extraNetworks.js"), ui = read("ui.js"), counters = read("token-counters.js");
const cases = [];
function test(name, fn) { fn(); cases.push(name); }
const prompt = new Function("opts", "updateInput", "activePromptFields", "gradioApp",
    extract(extra, "const re_extranet =", "function saveCardPreview(") + "\nreturn {updatePromptArea,cardClicked};")(
    {extra_networks_add_text_separator:" "}, ()=>{}, {}, ()=>({}));
test("LoRA weights are not part of the network identity", () => {
    for (const tag of ["<lora:x:-0.5>", "<lora:x:0.8:0.4>", "<lora:x:te=0.8:unet=0.4>", "<lora:x:0.2@0.8>"]) {
        const textarea = {value:"scene " + tag};
        prompt.updatePromptArea("<lora:x:1>", textarea, false);
        assert.equal(textarea.value, "scene");
    }
});
test("activation text is literal, with adjacent trigger text removed", () => {
    for (const [before, tag, expected] of [
        ["aXb","a.b","aXb a.b"], ["portrait","[test","portrait [test"],
        ["portrait [test","[test","portrait"], ["scene <lora:x:0.5> trigger","<lora:x:1> trigger","scene"],
        ["","<lora:x:1>","<lora:x:1>"], ["cats","cat","cats cat"]
    ]) {
        const textarea = {value:before};
        prompt.updatePromptArea(tag, textarea, false);
        assert.equal(textarea.value, expected);
    }
});
test("search opens matching groups, preserves independent manual disclosure", () => {
    let query = "";
    const sync = new Function("gradioApp","document",
        extract(extra,"const extraNetworkGroupStates","function setupExtraNetworksForTab") + "\nreturn syncExtraNetworkSearchGroups;")(
        ()=>({getElementById:()=>({value:query})}), {addEventListener(){}});
    const group = (category,open,match) => ({dataset:{category,autoOpenRelated:"true"},open,hidden:false,isConnected:true,
        addEventListener(_,fn){this.toggle=fn},querySelector(){return match?{}:null}});
    const a=group("SDXL",false,true), b=group("Flux",true,false), cards={querySelectorAll:()=>[a,b]};
    sync("txt2img_lora",cards,false);
    query="match";
    sync("txt2img_lora",cards,true);
    assert.ok(a.open && !a.hidden && !b.open && b.hidden);
    query="";
    sync("txt2img_lora",cards,false);
    assert.ok(!a.open && b.open && !b.hidden);
    a.open=true; a.toggle();
    const fresh=group("SDXL",false,true), other=group("SDXL",false,true);
    sync("txt2img_lora",{querySelectorAll:()=>[fresh]},false);
    sync("img2img_lora",{querySelectorAll:()=>[other]},false);
    assert.ok(fresh.open && !other.open);
});
test("image and resize selection is taken from the current native tabs", () => {
    let selected={mode_img2img:"inpaint",img2img_tabs_resize:"by",img2img_batch_source:"batch_from_dir"};
    let overflow=false;
    const root={getElementById:id=>id==="img2maskimg"?{querySelector:()=>({naturalWidth:1000,naturalHeight:700})}:
        selected[id]?{querySelector:q=>q.includes("tabitem")?(overflow?{id:"img2img_inpaint_tab"}:null):
        overflow?null:{getAttribute:()=>selected[id]}}:null};
    const m=new Function("gradioApp","sRound","getUIOption",
        extract(ui,"function forgeSelectedTabId(","function create_tab_index_args(")+
        extract(ui,"function currentImg2imgSourceResolution(","function updateImg2imgResizeToTextAfterChangingImage(")+
        "\nreturn {forgeImg2imgSubmitArgs,currentImg2imgSourceResolution,currentImg2imgDetectedResolution};")(
        ()=>root,(v,s)=>Math.floor(v/s+.5)*s,()=>64);
    const args=m.forgeImg2imgSubmitArgs(["task",0,0,"upload"],[1,2,3]);
    assert.deepEqual(args,["task",2,1,"from dir"]);
    assert.deepEqual(m.currentImg2imgSourceResolution(0,0,1.5),[1000,700,1.5]);
    assert.deepEqual(m.currentImg2imgDetectedResolution(),[1024,704]);
    overflow=true;
    assert.equal(m.forgeImg2imgSubmitArgs(["task",0,0,"upload"],[1,2,3])[1],2);
    overflow=false;selected.mode_img2img="batch";
    assert.deepEqual(m.currentImg2imgSourceResolution(0,0,1.5),[0,0,1.5]);
});
test("reuse seed reads the selected current-task infotext, not the old native gallery", () => {
    const record={token:"a"}, card={entry:{infotext:"Prompt A\nSteps: 20, Seed: 123"}};
    let live=true;
    const seed=new Function("generationRecovery","completedGalleries","forgePrimaryLiveWanted","selected_gallery_index_id",
        extract(ui,"function forgeReuseSeedArgs(","function completedGallery(tab)")+"\nreturn forgeReuseSeedArgs;")(
        {txt2img:{record}}, {txt2img:{state:{token:"a"},cards:new Map([[1,card]]),selectedId:1,hasCard:c=>c===card}},
        ()=>live,()=>3);
    assert.equal(JSON.parse(seed("txt2img","old")[0]).infotexts[0],card.entry.infotext);
    record.token="b";assert.deepEqual(seed("txt2img","old"),["",-1]);
    live=false;assert.deepEqual(seed("txt2img","native"),["native",3]);
});
test("token counter remount rebinds exactly once", () => {
    let clicks=0, binds=0, removals=0;
    const parent={style:{},insertBefore(){}}, counter={parentElement:parent,style:{},classList:{toggle(){}}};
    const makeTextarea=()=>({isConnected:true,removeEventListener(){removals++}});
    let textarea=makeTextarea();
    const prompt={parentElement:parent};
    const root={getElementById:id=>id==="p"?prompt:id==="c"?counter:{click(){clicks++}},querySelector:()=>textarea};
    const fn=new Function("gradioApp","onEdit","getUIOption",
        "const forgeTokenCounterBindings={}, promptTokenCountUpdateFunctions={};\n"+
        extract(counters,"function setupTokenCounting(","function runCodeForTokenCounters(")+
        "\nreturn setupTokenCounting;")(()=>root,(_,el,ms,func)=>{binds++;return func},()=>false);
    fn("p","c","b");fn("p","c","b");
    assert.equal(binds,1);assert.equal(clicks,1);
    textarea.isConnected=false;textarea=makeTextarea();
    fn("p","c","b");fn("p","c","b");
    assert.equal(binds,2);assert.equal(removals,1);assert.equal(clicks,2);
});
console.log(cases.length + " generation page regression scenarios passed");
