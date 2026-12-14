const promptTokenCountUpdateFunctions = {};
const forgeTokenCounterBindings = Object.create(null);

function update_txt2img_tokens(...args) {
    // Called from Gradio
    update_token_counter("txt2img_token_button");
    update_token_counter("txt2img_negative_token_button");
    return (args.length === 2) ? args[0] : args;
}

function update_img2img_tokens(...args) {
    // Called from Gradio
    update_token_counter("img2img_token_button");
    update_token_counter("img2img_negative_token_button");
    return (args.length === 2) ? args[0] : args;
}

function update_token_counter(button_id) {
    promptTokenCountUpdateFunctions[button_id]?.();
}

function recalculatePromptTokens(name) {
    promptTokenCountUpdateFunctions[name]?.();
}

function recalculate_prompts_txt2img() {
    // Called from Gradio
    recalculatePromptTokens("txt2img_prompt");
    recalculatePromptTokens("txt2img_neg_prompt");
    return Array.from(arguments);
}

function recalculate_prompts_img2img() {
    // Called from Gradio
    recalculatePromptTokens("img2img_prompt");
    recalculatePromptTokens("img2img_neg_prompt");
    return Array.from(arguments);
}

function setupTokenCounting(id, id_counter, id_button) {
    const root = gradioApp();
    const prompt = root.getElementById(id);
    const counter = root.getElementById(id_counter);
    const textarea = root.querySelector(`#${id} textarea[data-testid='textbox']`);
    if (!prompt || !counter || !textarea || typeof onEdit !== "function") return;
    if (counter.parentElement !== prompt.parentElement) {
        prompt.parentElement.insertBefore(counter, prompt);
        prompt.parentElement.style.position = "relative";
    }
    toggleTokenCountingVisibility(id, id_counter, id_button);
    const old = forgeTokenCounterBindings[id];
    if (old?.textarea === textarea && old.counter === counter) return;
    if (old) old.textarea.removeEventListener("input", old.func);
    const func = onEdit(id, textarea, 1000, () => {
        const current = forgeTokenCounterBindings[id];
        if (current?.textarea !== textarea || !textarea.isConnected) return;
        const app = gradioApp();
        if (!getUIOption("disable_token_counters", false))
            app.getElementById(id_button)?.click();
    });
    forgeTokenCounterBindings[id] = {textarea, counter, func};
    promptTokenCountUpdateFunctions[id] = func;
    promptTokenCountUpdateFunctions[id_button] = func;
    func();
}

function toggleTokenCountingVisibility(id, id_counter, id_button) {
    const counter = gradioApp().getElementById(id_counter);
    if (!counter) return;
    const enabled = !getUIOption("disable_token_counters", false);
    const display = enabled ? "block" : "none";
    if (counter.style.display !== display) counter.style.display = display;
    counter.classList.toggle("token-counter-visible", enabled);
}

function runCodeForTokenCounters(fun) {
    fun("txt2img_prompt", "txt2img_token_counter", "txt2img_token_button");
    fun("txt2img_neg_prompt", "txt2img_negative_token_counter", "txt2img_negative_token_button");
    fun("img2img_prompt", "img2img_token_counter", "img2img_token_button");
    fun("img2img_neg_prompt", "img2img_negative_token_counter", "img2img_negative_token_button");
}

function forgeSetupTokenCounters() {
    runCodeForTokenCounters(setupTokenCounting);
}

onUiLoaded(forgeSetupTokenCounters);
onAfterUiUpdate(forgeSetupTokenCounters);
window.addEventListener("forge-scripts-ready", forgeSetupTokenCounters);
onOptionsChanged(() => {
    runCodeForTokenCounters(toggleTokenCountingVisibility);
    if (!getUIOption("disable_token_counters", false))
        for (const {func} of Object.values(forgeTokenCounterBindings)) func();
});
