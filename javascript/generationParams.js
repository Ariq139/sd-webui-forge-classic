// attaches listeners to the txt2img and img2img galleries to update displayed generation param text when the image changes

let txt2img_gallery = undefined;
let img2img_gallery = undefined;
let modal = undefined;

onUiLoaded(setupListeners);
onAfterUiUpdate(setupListeners);

function setupListeners() {
    const root = gradioApp();
    txt2img_gallery = root.getElementById("txt2img_gallery");
    img2img_gallery = root.getElementById("img2img_gallery");

    // When either gallery is hidden, or the lightbox is not mounted yet,
    // the old 50ms polling loop ran forever on mobile and after tab hiding.
    // Bind only when a modal actually exists and rebind on a Gradio remount.
    const current = root.getElementById("lightboxModal");
    if (current === modal) return;
    modalObserver.disconnect();
    modal = current;
    if (modal) modalObserver.observe(modal, {
        attributes: true,
        attributeFilter: ["style"],
    });
}

let modalObserver = new MutationObserver(function (mutations) {
    mutations.forEach(function (mutationRecord) {
        const selected = gradioApp().querySelector(
            "#tabs > .tab-wrapper > .tab-container[role='tablist'] > button[aria-selected='true'], " +
            "#tabs > .tab-wrapper > .tab-container[role='tablist'] > button.selected");
        const tab = selected?.getAttribute("data-tab-id");
        if (mutationRecord.target.style.display === "none" && (tab === "txt2img" || tab === "img2img")) {
            forgeClickGradioButton(tab + "_generation_info_button");
        }
    });
});

function attachGalleryListeners(tab_name) {
    let gallery = gradioApp().querySelector("#" + tab_name + "_gallery");
    return gallery;
}
