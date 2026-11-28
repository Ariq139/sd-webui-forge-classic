// A full size 'lightbox' preview modal shown when left clicking on gallery previews
let modalGallery = null;

function closeModal() {
    gradioApp().getElementById("lightboxModal").style.display = "none";
    modalGallery = null;
}

function modalGalleryButtons() {
    if (modalGallery?.isConnected) {
        return Array.from(modalGallery.querySelectorAll(".thumbnails > .thumbnail-item.thumbnail-small"));
    }
    return all_gallery_buttons();
}

let modalLivePreviewEnabled = null;

function isModalLivePreviewEnabled() {
    if (modalLivePreviewEnabled === null) {
        modalLivePreviewEnabled = !!getUIOption("js_live_preview_in_modal_lightbox", false);
    }

    return modalLivePreviewEnabled;
}

function showModal(event) {
    const source = event.target || event.srcElement;
    modalGallery = source.closest(".gradio-gallery") || active_gallery();
    const modalImage = gradioApp().getElementById("modalImage");
    const modalToggleLivePreviewBtn = gradioApp().getElementById("modal_toggle_live_preview");
    modalToggleLivePreviewBtn.innerHTML = isModalLivePreviewEnabled() ? "&#x1F5C7;" : "&#x1F5C6;";
    const lb = gradioApp().getElementById("lightboxModal");
    modalImage.src = source.src;
    if (modalImage.style.display === "none") {
        lb.style.setProperty("background-image", "url(" + source.src + ")");
    }
    lb.style.display = "flex";
    lb.focus();

    const tabTxt2Img = gradioApp().getElementById("tab_txt2img");
    const tabImg2Img = gradioApp().getElementById("tab_img2img");
    // show the save button in modal only on txt2img or img2img tabs
    if (tabTxt2Img?.getClientRects().length || tabImg2Img?.getClientRects().length) {
        gradioApp().getElementById("modal_save").style.display = "inline";
    } else {
        gradioApp().getElementById("modal_save").style.display = "none";
    }
    event.stopPropagation();
}

function negmod(n, m) {
    return ((n % m) + m) % m;
}

function updateOnBackgroundChange() {
    const modalImage = gradioApp().getElementById("modalImage");
    if (modalImage && modalImage.offsetParent) {
        let currentButton = modalGalleryButtons().find(button => button.classList.contains("selected"));
        let preview = modalGallery?.querySelectorAll(".livePreview > img") || [];
        if (isModalLivePreviewEnabled() && preview.length > 0) {
            // show preview image if available
            modalImage.src = preview[preview.length - 1].src;
        } else if (currentButton?.children?.length > 0 && modalImage.src != currentButton.children[0].src) {
            modalImage.src = currentButton.children[0].src;
            if (modalImage.style.display === "none") {
                const modal = gradioApp().getElementById("lightboxModal");
                modal.style.setProperty("background-image", `url(${modalImage.src})`);
            }
        }
    }
}

function modalImageSwitch(offset) {
    let galleryButtons = modalGalleryButtons();

    if (galleryButtons.length > 1) {
        let result = galleryButtons.findIndex(button => button.classList.contains("selected"));

        if (result != -1) {
            let nextButton = galleryButtons[negmod(result + offset, galleryButtons.length)];
            if (!nextButton?.querySelector("img")) return;
            nextButton.click();
            const modalImage = gradioApp().getElementById("modalImage");
            const modal = gradioApp().getElementById("lightboxModal");
            modalImage.src = nextButton.querySelector("img").src;
            if (modalImage.style.display === "none") {
                modal.style.setProperty("background-image", `url(${modalImage.src})`);
            }
            setTimeout(function () {
                modal.focus();
            }, 10);
        }
    }
}

function saveImage() {
    const tabTxt2Img = gradioApp().getElementById("tab_txt2img");
    const tabImg2Img = gradioApp().getElementById("tab_img2img");
    const saveTxt2Img = "save_txt2img";
    const saveImg2Img = "save_img2img";
    if (tabTxt2Img?.getClientRects().length) {
        gradioApp().getElementById(saveTxt2Img)?.click();
    } else if (tabImg2Img?.getClientRects().length) {
        gradioApp().getElementById(saveImg2Img)?.click();
    }
}

function modalSaveImage(event) {
    saveImage();
    event.stopPropagation();
}

function modalNextImage(event) {
    modalImageSwitch(1);
    event.stopPropagation();
}

function modalPrevImage(event) {
    modalImageSwitch(-1);
    event.stopPropagation();
}

function modalKeyHandler(event) {
    switch (event.key) {
        case "s":
            if (gradioApp().getElementById("modal_save")?.getClientRects().length) saveImage();
            event.stopPropagation();
            event.preventDefault();
            break;
        case "ArrowLeft":
            modalPrevImage(event);
            break;
        case "ArrowRight":
            modalNextImage(event);
            break;
        case "Escape":
            closeModal();
            event.stopPropagation();
            event.preventDefault();
            break;
    }
}

function setupImageForLightbox(e) {
    if (e.dataset.modded) {
        return;
    }

    e.dataset.modded = true;
    e.style.cursor = "pointer";
    e.style.userSelect = "none";

    e.addEventListener(
        "mousedown",
        function (evt) {
            if (evt.button == 1) {
                open(evt.target.src);
                evt.preventDefault();
                return;
            }
        },
        true,
    );

    e.addEventListener(
        "click",
        function (evt) {
            if (!getUIOption("js_modal_lightbox", true) || evt.button != 0) return;

            modalZoomSet(gradioApp().getElementById("modalImage"), getUIOption("js_modal_lightbox_initially_zoomed", true));
            evt.preventDefault();
            showModal(evt);
        },
        true,
    );
}

function modalZoomSet(modalImage, enable) {
    if (modalImage) modalImage.classList.toggle("modalImageFullscreen", !!enable);
}

function modalZoomToggle(event) {
    let modalImage = gradioApp().getElementById("modalImage");
    modalZoomSet(modalImage, !modalImage.classList.contains("modalImageFullscreen"));
    event.stopPropagation();
}

function modalLivePreviewToggle(event) {
    const modalToggleLivePreview = gradioApp().getElementById("modal_toggle_live_preview");
    modalLivePreviewEnabled = !isModalLivePreviewEnabled();
    modalToggleLivePreview.innerHTML = modalLivePreviewEnabled ? "&#x1F5C7;" : "&#x1F5C6;";
    event.stopPropagation();
}

function modalTileImageToggle(event) {
    const modalImage = gradioApp().getElementById("modalImage");
    const modal = gradioApp().getElementById("lightboxModal");
    const isTiling = modalImage.style.display === "none";
    if (isTiling) {
        modalImage.style.display = "block";
        modal.style.setProperty("background-image", "none");
    } else {
        modalImage.style.display = "none";
        modal.style.setProperty("background-image", `url(${modalImage.src})`);
    }

    event.stopPropagation();
}

onAfterUiUpdate(function () {
    let fullImg_preview = gradioApp().querySelectorAll(
        // Gradio 5.29 wraps the detailed image in a gallery preview button.
        ".gradio-gallery > button > button > img, .gradio-gallery button.media-button > img[data-testid='detailed-image'], .gradio-gallery > .livePreview",
    );
    if (fullImg_preview != null) {
        fullImg_preview.forEach(setupImageForLightbox);
    }
    updateOnBackgroundChange();
});

function createLightboxModal() {
    //const modalFragment = document.createDocumentFragment();
    const modal = document.createElement("div");
    modal.onclick = event => { if (event.target === modal) closeModal(); };
    modal.id = "lightboxModal";
    modal.tabIndex = 0;
    modal.addEventListener("keydown", modalKeyHandler, true);

    const modalControls = document.createElement("div");
    modalControls.className = "modalControls gradio-container";
    modal.append(modalControls);

    const modalZoom = document.createElement("span");
    modalZoom.className = "modalZoom cursor";
    modalZoom.innerHTML = "&#10529;";
    modalZoom.addEventListener("click", modalZoomToggle, true);
    modalZoom.title = "Toggle zoomed view";
    modalControls.appendChild(modalZoom);

    const modalTileImage = document.createElement("span");
    modalTileImage.className = "modalTileImage cursor";
    modalTileImage.innerHTML = "&#8862;";
    modalTileImage.addEventListener("click", modalTileImageToggle, true);
    modalTileImage.title = "Preview tiling";
    modalControls.appendChild(modalTileImage);

    const modalSave = document.createElement("span");
    modalSave.className = "modalSave cursor";
    modalSave.id = "modal_save";
    modalSave.innerHTML = "&#x1F5AB;";
    modalSave.addEventListener("click", modalSaveImage, true);
    modalSave.title = "Save Image(s)";
    modalControls.appendChild(modalSave);

    const modalToggleLivePreview = document.createElement("span");
    modalToggleLivePreview.className = "modalToggleLivePreview cursor";
    modalToggleLivePreview.id = "modal_toggle_live_preview";
    modalToggleLivePreview.innerHTML = "&#x1F5C6;";
    modalToggleLivePreview.onclick = modalLivePreviewToggle;
    modalToggleLivePreview.title = "Toggle live preview";
    modalControls.appendChild(modalToggleLivePreview);

    const modalClose = document.createElement("span");
    modalClose.className = "modalClose cursor";
    modalClose.innerHTML = "&times;";
    modalClose.onclick = closeModal;
    modalClose.title = "Close image viewer";
    modalControls.appendChild(modalClose);

    const modalImage = document.createElement("img");
    modalImage.id = "modalImage";
    modalImage.onclick = event => {
        // Touch users can inspect or swipe without an incidental tap closing the viewer.
        if (event.pointerType === "mouse" || (!event.pointerType && !matchMedia("(pointer: coarse)").matches)) closeModal();
    };
    let swipe = null;
    modalImage.addEventListener("touchstart", event => {
        swipe = event.touches.length === 1 && modalImage.classList.contains("modalImageFullscreen")
            ? {x: event.touches[0].clientX, y: event.touches[0].clientY} : null;
    }, {passive: true});
    modalImage.addEventListener("touchcancel", () => { swipe = null; });
    modalImage.addEventListener("touchend", event => {
        if (swipe && event.touches.length === 0 && event.changedTouches.length === 1) {
            const point = event.changedTouches[0];
            const dx = point.clientX - swipe.x, dy = point.clientY - swipe.y;
            if (Math.abs(dx) >= 60 && Math.abs(dx) > 1.5 * Math.abs(dy)) modalImageSwitch(dx < 0 ? 1 : -1);
        }
        swipe = null;
    }, {passive: true});
    modalImage.tabIndex = 0;
    modalImage.addEventListener("keydown", modalKeyHandler, true);
    modal.appendChild(modalImage);

    const modalPrev = document.createElement("a");
    modalPrev.className = "modalPrev";
    modalPrev.innerHTML = "&#10094;";
    modalPrev.tabIndex = 0;
    modalPrev.addEventListener("click", modalPrevImage, true);
    modalPrev.addEventListener("keydown", modalKeyHandler, true);
    modal.appendChild(modalPrev);

    const modalNext = document.createElement("a");
    modalNext.className = "modalNext";
    modalNext.innerHTML = "&#10095;";
    modalNext.tabIndex = 0;
    modalNext.addEventListener("click", modalNextImage, true);
    modalNext.addEventListener("keydown", modalKeyHandler, true);

    modal.appendChild(modalNext);

    for (const control of [...modalControls.children, modalPrev, modalNext]) {
        control.setAttribute("role", "button");
        control.tabIndex = 0;
        control.setAttribute("aria-label", control.title || (control === modalPrev ? "Previous image" : "Next image"));
        control.addEventListener("keydown", event => {
            if (event.key !== "Enter" && event.key !== " ") return;
            event.preventDefault();
            event.stopPropagation();
            control.click();
        });
    }

    const root = gradioApp();
    (root instanceof ShadowRoot ? root : document.body).appendChild(modal);
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", createLightboxModal);
} else {
    createLightboxModal();
}
