(function () {
    const patched = new WeakSet();

    /** @param {HTMLDivElement} gradioImage */
    function patchDragAndDrop(gradioImage) {
        // A hidden or remounting tab may not render its image component.
        if (!gradioImage || patched.has(gradioImage)) return;
        patched.add(gradioImage);
        gradioImage.addEventListener("dragover", (e) => {
            if (!getUIOption("remove_image_on_hover", true)) return;
            const types = Array.from(e.dataTransfer?.types || []);
            if (!types.includes("text/uri-list") && !types.includes("text/html")) return;
            const closeButton = gradioImage.querySelector('button[aria-label="Remove Image"]');
            closeButton?.click();
        });
    }

    function setup() {
        const root = gradioApp();
        for (const id of ["extras_image", "pnginfo_image"]) {
            patchDragAndDrop(root.getElementById(id) || document.getElementById(id));
        }
    }

    onOptionsAvailable(() => { if (opts.remove_image_on_hover) setup(); });
    // Bind newly mounted image components without duplicating event listeners.
    onAfterUiUpdate(() => { if (getUIOption("remove_image_on_hover", true)) setup(); });
})();
