// attaches listeners to the txt2img and img2img galleries to update displayed generation param text when the image changes

let txt2img_gallery = undefined;
let img2img_gallery = undefined;
let modal = undefined;

onUiLoaded(setupListeners);

function setupListeners() {
    if (!txt2img_gallery) {
        txt2img_gallery = attachGalleryListeners("txt2img");
    }
    if (!img2img_gallery) {
        img2img_gallery = attachGalleryListeners("img2img");
    }
    if (!modal) {
        modal = gradioApp().getElementById("lightboxModal");
        if (modal) {
            modalObserver.observe(modal, {
                attributes: true,
                attributeFilter: ["style"],
            });
        }
    }

    if (!txt2img_gallery || !img2img_gallery || !modal) setTimeout(setupListeners, 50);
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
