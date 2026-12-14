const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const source=fs.readFileSync(path.join(__dirname,"../javascript/ui.js"),"utf8");
const start=source.indexOf("let recoveryOptionsReady = false;");
const end=source.indexOf("function restoreProgressAfterPageResume",start);
assert.ok(start >= 0 && end > start);
const state={preset:false,error:false,tab:"tab_txt2img",draft:false,failed:false};
const message={textContent:"Initializing WebUI… Loading interface scripts."};
const retry={hidden:true,dataset:{},bindings:0,addEventListener(){this.bindings++}};
const notice={dataset:{forgeStartupStage:"scripts"},querySelector:s=>s.includes("message")?message:retry};
const root={getElementById:()=>({querySelector:()=>notice}),
    querySelector:s=>s.includes("data-forge-preset-ready")?(state.preset?{}:null):(state.error?{}:null)};
const api=new Function("gradioApp","get_uiCurrentTabContent","forgeWorkspaceDraftReady","forgePresetStartup",
    source.slice(start,end)+"\nreturn {sync:forgeSyncStartupIndicator,flags:(scripts,options)=>{recoveryScriptsReady=scripts;recoveryOptionsReady=options;}};")(
    ()=>root,()=>({id:state.tab}),()=>state.draft,state);
let checks=0;
function expect(stage,hidden=true) {
    api.sync();
    assert.equal(notice.dataset.forgeStartupStage,stage);
    assert.equal(retry.hidden,hidden);
    assert.equal(retry.bindings,1);
    checks++;
}
expect("scripts");
api.flags(true,false);expect("preset");
state.error=true;expect("failed",false);
state.error=false;state.failed=true;expect("failed",false);
state.preset=true;expect("settings");
api.flags(true,true);expect("workspace");
state.tab="tab_extras";expect("ready");
state.tab="tab_txt2img";expect("workspace");
state.draft=true;expect("ready");
state.tab="tab_img2img";state.draft=false;expect("workspace");
state.failed=false;state.preset=false;expect("preset");
state.preset=true;state.draft=true;expect("ready");
console.log(checks+" startup indicator state checks passed");
