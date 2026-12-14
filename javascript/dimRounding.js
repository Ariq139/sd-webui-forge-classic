/** @param {number} val @param {int} step @returns {int} */
function sRound(val, step) {
    return Math.floor(val / step + 0.5) * step;
}

(function () {
    const bound = new WeakSet();
    function roundDimension() {
        for (const id of ["txt2img_width", "txt2img_height", "img2img_width", "img2img_height"]) {
            const input = gradioApp().getElementById(id)?.querySelector('input[type="number"]');
            if (!input || bound.has(input)) continue;
            bound.add(input);
            input.addEventListener("blur", () => {
                const step = Number(getUIOption("res_step", 64)) || 64;
                const value = input.valueAsNumber;
                if (!Number.isFinite(value)) return;
                const min = input.min === "" ? 64 : Number(input.min);
                const max = input.max === "" ? 2048 : Number(input.max);
                const rounded = Math.max(min, Math.min(max, sRound(value, step)));
                if (Number(input.value) === rounded) return;
                input.value = String(rounded);
                updateInput(input);
            });
        }
    }
    onOptionsAvailable(roundDimension);
    onAfterUiUpdate(roundDimension);
    window.addEventListener("forge-scripts-ready", roundDimension);
})();
