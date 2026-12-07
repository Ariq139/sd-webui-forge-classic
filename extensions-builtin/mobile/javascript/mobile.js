(function () {
    function isMobile(root) {
        if (window.matchMedia("(max-width: 700px)").matches) return true;
        for (const tab of ["txt2img", "img2img"]) {
            const results = root.getElementById(tab + "_results");
            const settings = root.getElementById(tab + "_settings");
            if (results && settings && results.offsetParent && settings.offsetParent
                    && results.offsetLeft <= settings.offsetLeft) return true;
        }
        return false;
    }

    function reconcile() {
        const root = gradioApp();
        if (root.querySelector(".toprow-compact-tools")) return;
        const mobile = isMobile(root);
        for (const tab of ["txt2img", "img2img"]) {
            const button = root.getElementById(tab + "_generate_box");
            const results = root.getElementById(tab + "_results");
            const target = mobile ? results : root.getElementById(tab + "_actions_column");
            if (!button || !results || !target) continue;
            if (button.parentElement !== target || button !== target.firstElementChild) {
                target.insertBefore(button, target.firstElementChild);
            }
            // Avoid needless DOM writes and mutation-observer feedback.
            if (results.classList.contains("mobile") !== mobile) results.classList.toggle("mobile", mobile);
        }
    }

    let timer = null;
    function schedule() {
        if (timer !== null) return;
        timer = setTimeout(() => { timer = null; reconcile(); }, 60);
    }

    window.addEventListener("resize", schedule);
    window.addEventListener("orientationchange", schedule);
    window.visualViewport?.addEventListener("resize", schedule);
    window.addEventListener("pageshow", schedule);
    document.addEventListener("visibilitychange", schedule);
    onAfterUiUpdate(schedule);
    onUiLoaded(schedule);
})();
