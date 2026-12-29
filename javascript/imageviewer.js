// A full size 'lightbox' preview modal shown when left clicking on gallery previews
let modalGallery = null;
let modalCompleted = null;
let modalTrigger = null;
let modalPageTransition = null;
let modalZoomState = {scale: 1, x: 0, y: 0, native: false};
let modalZoomFocus = null;

// Coordinates are relative to the viewer's center, not the center of
// the image file. Clamp offsets to the actual contained image dimensions.
function modalZoomGeometry(viewport, width, height) {
    if (!(viewport.width > 0 && viewport.height > 0 && width > 0 && height > 0)) return null;
    const fit = Math.min(viewport.width / width, viewport.height / height);
    return {width:width * fit, height:height * fit, viewportWidth:viewport.width,
        viewportHeight:viewport.height, nativeScale:1 / fit};
}

function modalClampZoom(state, geometry) {
    const scale = Math.max(.05, Math.min(12, state.scale));
    const maxX = Math.max(0, (geometry.width * scale - geometry.viewportWidth) / 2);
    const maxY = Math.max(0, (geometry.height * scale - geometry.viewportHeight) / 2);
    return {...state, scale, x:Math.max(-maxX, Math.min(maxX, state.x)),
        y:Math.max(-maxY, Math.min(maxY, state.y))};
}

function modalFocalZoom(state, scale, from, to, geometry) {
    const next = Math.max(.05, Math.min(12, scale)), ratio = next / state.scale;
    return modalClampZoom({...state, scale:next, native:false,
        x:to.x - (from.x - state.x) * ratio,
        y:to.y - (from.y - state.y) * ratio}, geometry);
}

function modalGeometry(image) {
    const viewport = image.parentElement?.getBoundingClientRect();
    return viewport && modalZoomGeometry(viewport, image.naturalWidth, image.naturalHeight);
}

function modalApplyZoom(image, useNative = false) {
    const geometry = modalGeometry(image);
    if (!geometry) return;
    if (useNative && modalZoomState.native) {
        const focus = modalZoomFocus || {x: 0, y: 0};
        modalZoomState = {...modalFocalZoom(modalZoomState, geometry.nativeScale, focus, focus, geometry), native: true};
    }
    modalZoomState = modalClampZoom(modalZoomState, geometry);
    const {x, y, scale} = modalZoomState;
    image.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
    image.classList.toggle("forge-image-pannable", geometry.width * scale > geometry.viewportWidth + 1 ||
        geometry.height * scale > geometry.viewportHeight + 1);
}

function modalCenterPoint(image, clientX, clientY) {
    const rect = image.parentElement.getBoundingClientRect();
    return {x:clientX - rect.left - rect.width / 2, y:clientY - rect.top - rect.height / 2};
}

function modalGestureScale(scale, geometry) {
    // Preserve native-size mode for originals smaller than the viewport.
    // A wheel/pinch zoom-out must never snap a small original up to fit.
    return Math.max(Math.min(1, geometry.nativeScale), Math.min(12, scale));
}

function modalZoomAt(image, scale, from, to = from) {
    const geometry = modalGeometry(image);
    if (!geometry) return;
    modalZoomState = modalFocalZoom(modalZoomState, modalGestureScale(scale, geometry), from, to, geometry);
    image.classList.add("modalImageFullscreen");
    modalApplyZoom(image);
}

function modalPan(image, dx, dy) {
    modalZoomState = {...modalZoomState, native:false, x:modalZoomState.x + dx, y:modalZoomState.y + dy};
    modalApplyZoom(image);
}

function modalCanPan(image) {
    return image.classList.contains("forge-image-pannable");
}

function modalResetForImage(image) {
    if (image) modalZoomSet(image, !modalZoomState.native);
}

function closeModal(restoreFocus = true) {
    const root = gradioApp(), modal = root.getElementById("lightboxModal");
    if (!modal) return;
    if (modalPageTransition) clearTimeout(modalPageTransition.timer);
    modalPageTransition = null;
    modal.style.display = "none";
    const image = root.getElementById("modalImage");
    if (image) {
        image.onerror = null;
        image.removeAttribute("src");
        image.style.display = "block";
        image.style.removeProperty("transform");
        image.classList.remove("forge-image-pannable");
    }
    modalZoomState = {scale: 1, x: 0, y: 0, native: false};
    modalZoomFocus = null;
    modal.style.setProperty("background-image", "none");
    const completed = modalCompleted, trigger = modalTrigger;
    modalCompleted = modalGallery = modalTrigger = null;
    completed?.owner.cancelViewer();
    if (restoreFocus === true && trigger?.isConnected) trigger.focus({preventScroll:true});
}

function closeCompletedModal(owner, card = null) {
    if (modalCompleted?.owner === owner && (!card || modalCompleted.card === card)) closeModal(false);
}

// object-fit:contain gives the element a larger box than its drawn pixels.
function modalPointInsideImage(rect, naturalWidth, naturalHeight, x, y, contain = true) {
    if (!rect || rect.width <= 0 || rect.height <= 0) return false;
    let width = rect.width, height = rect.height;
    if (contain && naturalWidth > 0 && naturalHeight > 0) {
        const scale = Math.min(width / naturalWidth, height / naturalHeight);
        width = naturalWidth * scale;
        height = naturalHeight * scale;
    }
    const left = rect.left + (rect.width - width) / 2;
    const top = rect.top + (rect.height - height) / 2;
    return x >= left && x <= left + width && y >= top && y <= top + height;
}

function modalImageTapCloses(rect, naturalWidth, naturalHeight, x, y, contain, touch, gesture) {
    if (gesture) return false;
    return !touch || !modalPointInsideImage(rect, naturalWidth, naturalHeight, x, y, contain);
}

function modalSource(src) {
    const root = gradioApp(), image = root.getElementById("modalImage");
    if (src) image.src = src;
    else image.removeAttribute("src");
    if (image.style.display === "none") root.getElementById("lightboxModal").style.setProperty("background-image", src ? "url(" + src + ")" : "none");
}

function openCompletedModal(owner, card, navigate = false) {
    const root = gradioApp(), modal = root.getElementById("lightboxModal"), image = root.getElementById("modalImage");
    if (!modal || !image || !owner.hasCard(card)) return false;
    const sameViewer = navigate && modalCompleted?.owner === owner;
    if (!sameViewer) {
        closeModal(false);
        modalZoomSet(image, getUIOption("js_modal_lightbox_initially_zoomed", true));
    }
    image.onerror = null;
    modalGallery = null;
    if (sameViewer && modalCompleted.card !== card) modalResetForImage(image);
    modalCompleted = {owner, card};
    owner.selectCard?.(card);
    modalTrigger = card.preview;
    image.alt = "Completed image " + card.entry.ordinal;
    modalSource(card.url);
    const status = root.getElementById("modal_completed_status");
    const actions = root.getElementById("modal_completed_actions");
    status.hidden = actions.hidden = false;
    status.textContent = "Loading original — #" + card.entry.ordinal;
    root.getElementById("modal_toggle_live_preview").style.display = "none";
    const save = root.getElementById("modal_save");
    save.style.display = "inline";
    save.title = "Save selected completed image";
    save.setAttribute("aria-label", save.title);
    modal.style.display = "flex";
    modalApplyZoom(image, true);
    modal.focus({preventScroll:true});
    owner.loadViewer(card, (url, message) => {
        if (modalCompleted?.owner !== owner || modalCompleted.card !== card) return;
        status.textContent = message;
        if (url) {
            image.onerror = () => {
                image.onerror = null;
                modalSource(card.url);
                status.textContent = "Original preview unsupported by browser; download the original.";
            };
            modalSource(url);
        }
    });
    return true;
}

function updateCompletedModalThumbnail(owner, card) {
    if (modalCompleted?.owner !== owner || modalCompleted.card !== card || !card.url || owner.viewURL) return;
    const image = gradioApp().getElementById("modalImage");
    if (image && !image.getAttribute("src")) modalSource(card.url);
}

function modalGalleryButtons() {
    if (modalCompleted || modalGallery && !modalGallery.isConnected) return [];
    if (modalGallery) {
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
    if (modalCompleted || modalPageTransition) closeModal(false);
    modalGallery = source.closest("[id$='_gallery'].gradio-gallery") ||
        source.closest(".gradio-gallery") || active_gallery();
    modalTrigger = source.closest("button") || source;
    gradioApp().getElementById("modal_completed_actions").hidden = true;
    gradioApp().getElementById("modal_completed_status").hidden = true;
    const modalImage = gradioApp().getElementById("modalImage");
    const modalToggleLivePreviewBtn = gradioApp().getElementById("modal_toggle_live_preview");
    modalToggleLivePreviewBtn.style.display = "";
    modalToggleLivePreviewBtn.innerHTML = isModalLivePreviewEnabled() ? "&#x1F5C7;" : "&#x1F5C6;";
    const save = gradioApp().getElementById("modal_save");
    save.title = "Save Image(s)";
    save.setAttribute("aria-label", save.title);
    const lb = gradioApp().getElementById("lightboxModal");
    modalImage.src = source.src;
    if (modalImage.style.display === "none") {
        lb.style.setProperty("background-image", "url(" + source.src + ")");
    }
    lb.style.display = "flex";
    modalApplyZoom(modalImage, true);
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
    if (modalCompleted) return;
    if (modalPageTransition) {
        forgeCompleteModalPage(modalPageTransition.tab);
        return;
    }
    if (modalImage && modalImage.offsetParent) {
        if (modalGallery && !modalGallery.isConnected) {
            closeModal(false);
            return;
        }
        let currentButton = modalGalleryButtons().find(button => button.classList.contains("selected"));
        let preview = modalGallery?.querySelectorAll(".livePreview > img") || [];
        if (isModalLivePreviewEnabled() && preview.length > 0) {
            // show preview image if available
            modalImage.src = preview[preview.length - 1].src;
        } else if (currentButton?.children?.length > 0 && modalImage.src != currentButton.children[0].src) {
            modalResetForImage(modalImage);
            modalImage.src = currentButton.children[0].src;
            if (modalImage.style.display === "none") {
                const modal = gradioApp().getElementById("lightboxModal");
                modal.style.setProperty("background-image", `url(${modalImage.src})`);
            }
        }
    }
}

function forgePageTarget(page, pages, index, length, offset) {
    if (!Number.isInteger(page) || !Number.isInteger(pages) || pages < 2 || length < 1 || index < 0) return null;
    if (index + offset >= 0 && index + offset < length) return null;
    return negmod(page + (offset > 0 ? 1 : -1), pages);
}

function forgeCompleteModalPage(tab) {
    const pending = modalPageTransition;
    if (!pending || pending.tab !== tab || typeof recoveryController !== "function") return false;
    const root = gradioApp(), controller = recoveryController(tab);
    if (controller.record?.token !== pending.token || controller.record.terminal) {
        closeModal(false);
        return false;
    }
    if (controller.restoring || controller.record.page !== pending.page) return false;
    const marker = root.getElementById("html_log_" + tab)?.querySelector("[data-forge-result]");
    const raw = marker?.getAttribute("data-forge-result");
    if (!raw || raw === pending.receipt || !raw.includes(":" + pending.token + ":")
            || Number(marker.dataset.forgePage) !== pending.page) return false;
    const gallery = root.getElementById(tab + "_gallery");
    if (!gallery?.isConnected) return false;
    const buttons = Array.from(gallery.querySelectorAll(".thumbnails > .thumbnail-item.thumbnail-small"));
    const button = buttons[pending.last ? buttons.length - 1 : 0];
    const source = button?.querySelector("img") || (!buttons.length ? gallery.querySelector("img[data-testid='detailed-image']") : null);
    if (!source?.src) return false;
    clearTimeout(pending.timer);
    modalPageTransition = null;
    modalGallery = gallery;
    modalTrigger = button || source;
    modalResetForImage(root.getElementById("modalImage"));
    button?.click();
    modalSource(source.src);
    root.getElementById("lightboxModal")?.focus({preventScroll:true});
    return true;
}

function modalImageSwitch(offset) {
    if (modalPageTransition) return;
    if (modalCompleted) {
        const {owner, card} = modalCompleted;
        if (owner.viewerNavigation) return;
        owner.navigateViewer(card, offset).then(next => {
            if (modalCompleted?.owner !== owner || modalCompleted.card !== card) return;
            if (next && next !== card) openCompletedModal(owner, next, true);
            else if (!owner.hasCard(card)) closeModal(false);
        });
        return;
    }
    let galleryButtons = modalGalleryButtons();
    let index = galleryButtons.findIndex(button => button.classList.contains("selected"));
    if (index < 0 && galleryButtons.length === 1) index = 0;
    const tab = modalGallery?.id === "txt2img_gallery" ? "txt2img" : modalGallery?.id === "img2img_gallery" ? "img2img" : null;
    if (tab && typeof recoveryController === "function") {
        const c = recoveryController(tab);
        const record = c.record;
        if (record?.delivered && !c.restoring && !record.terminal && record.pages > 1 && record.layoutOverride !== "full") {
            const target = forgePageTarget(record.page, record.pages, galleryButtons.length ? index : 0, galleryButtons.length || 1, offset);
            if (target !== null) {
                const marker = gradioApp().getElementById("html_log_" + tab)?.querySelector("[data-forge-result]");
                const transition = {tab, token: record.token, page: target, last: offset < 0,
                    receipt: marker?.getAttribute("data-forge-result"), timer: null};
                modalPageTransition = transition;
                transition.timer = setTimeout(() => {
                    if (modalPageTransition === transition) closeModal(false);
                }, 60000);
                if (!c.changePage(target)) {
                    clearTimeout(transition.timer);
                    modalPageTransition = null;
                }
                return;
            }
        }
    }
    if (galleryButtons.length > 1 && index >= 0) {
        const nextButton = galleryButtons[negmod(index + offset, galleryButtons.length)];
        const source = nextButton?.querySelector("img");
        if (!source) return;
        modalResetForImage(gradioApp().getElementById("modalImage"));
        nextButton.click();
        modalSource(source.src);
        setTimeout(() => gradioApp().getElementById("lightboxModal")?.focus(), 10);
    }
}

function saveImage() {
    if (modalPageTransition || modalCompleted?.owner.viewerNavigation) return;
    if (modalCompleted) {
        const {owner, card} = modalCompleted;
        if (owner.action(card, "save")) closeModal(false);
        return;
    }
    if (modalGallery) {
        const container = modalGallery.closest("#txt2img_gallery_container, #img2img_gallery_container");
        if (modalGallery.isConnected && container) {
            forgeClickGradioButton("save_" + container.id.replace("_gallery_container", ""));
        }
        return;
    }
    const tabTxt2Img = gradioApp().getElementById("tab_txt2img");
    const tabImg2Img = gradioApp().getElementById("tab_img2img");
    const saveTxt2Img = "save_txt2img";
    const saveImg2Img = "save_img2img";
    if (tabTxt2Img?.getClientRects().length) {
        forgeClickGradioButton(saveTxt2Img);
    } else if (tabImg2Img?.getClientRects().length) {
        forgeClickGradioButton(saveImg2Img);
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
    if (!modalImage) return;
    modalZoomState = {scale: 1, x: 0, y: 0, native: !enable};
    modalZoomFocus = null;
    modalImage.classList.toggle("modalImageFullscreen", !!enable);
    modalImage.classList.remove("forge-image-pannable");
    modalImage.style.removeProperty("transform");
    modalApplyZoom(modalImage, true);
}

function modalZoomToggle(event) {
    const image = gradioApp().getElementById("modalImage");
    if (!image || image.style.display === "none") return;
    const geometry = modalGeometry(image);
    if (geometry) {
        if (modalZoomState.native || Math.abs(modalZoomState.scale - 1) > .01) {
            modalZoomSet(image, true);
        } else {
            const focus = modalZoomFocus || {x: 0, y: 0};
            modalZoomAt(image, geometry.nativeScale > 1.05 ? geometry.nativeScale : 2, focus);
            modalZoomState.native = geometry.nativeScale > 1.05;
        }
    }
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
        modalApplyZoom(modalImage, true);
    } else {
        modalImage.style.display = "none";
        modal.style.setProperty("background-image", `url(${modalImage.src})`);
    }

    event.stopPropagation();
}

if (typeof onAfterUiUpdate === "function") onAfterUiUpdate(function () {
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
    let suppressDismissUntil = 0;
    const gestureRecent = () => Date.now() < suppressDismissUntil;
    modal.onclick = event => {
        if (!gestureRecent() && (event.target === modal || event.target === modalControls)) closeModal();
    };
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
    modalZoom.title = "Toggle fit / zoomed view (pinch or scroll to zoom at a point)";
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
    modalClose.onclick = () => closeModal();
    modalClose.title = "Close image viewer";
    modalControls.appendChild(modalClose);

    const modalImage = document.createElement("img");
    modalImage.id = "modalImage";
    modalImage.draggable = false;
    modalImage.addEventListener("load", () => modalApplyZoom(modalImage, true));
    window.addEventListener("resize", () => {
        if (modal.style.display === "flex") modalApplyZoom(modalImage, true);
    });
    modalImage.onclick = event => {
        const touch = event.pointerType === "touch" || event.pointerType === "pen" ||
            (!event.pointerType && matchMedia("(pointer: coarse)").matches);
        // Keep zoomed pixels interactive for panning; blank space still closes.
        const pan = modalCanPan(modalImage) || Math.abs(modalZoomState.scale - 1) > .01;
        if (modalImageTapCloses(modalImage.getBoundingClientRect(), modalImage.naturalWidth,
            modalImage.naturalHeight, event.clientX, event.clientY, true, touch || pan, gestureRecent())) closeModal();
    };
    modalImage.addEventListener("wheel", event => {
        if (modal.style.display !== "flex" || modalImage.style.display === "none" ||
                (!event.ctrlKey && Math.abs(event.deltaX) > Math.abs(event.deltaY))) return;
        event.preventDefault();
        event.stopPropagation();
        const focus = modalCenterPoint(modalImage, event.clientX, event.clientY);
        const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? modal.clientHeight : 1);
        modalZoomFocus = focus;
        modalZoomAt(modalImage, modalZoomState.scale * Math.exp(-delta * .002), focus);
        suppressDismissUntil = Date.now() + 500;
    }, {passive:false});
    let drag = null;
    modalImage.addEventListener("pointerdown", event => {
        if (event.pointerType !== "mouse" || event.button !== 0) return;
        modalZoomFocus = modalCenterPoint(modalImage, event.clientX, event.clientY);
        if (!modalCanPan(modalImage)) return;
        drag = {id:event.pointerId, x:event.clientX, y:event.clientY, moved:false};
        modalImage.setPointerCapture(event.pointerId);
    });
    modalImage.addEventListener("pointermove", event => {
        if (event.pointerType === "mouse") modalZoomFocus = modalCenterPoint(modalImage, event.clientX, event.clientY);
        if (drag?.id !== event.pointerId) return;
        const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
        if (dx || dy) {
            modalPan(modalImage, dx, dy);
            drag.x = event.clientX; drag.y = event.clientY;
            drag.moved = true;
            suppressDismissUntil = Date.now() + 500;
        }
    });
    const endDrag = event => {
        if (drag?.id !== event.pointerId) return;
        if (drag.moved) suppressDismissUntil = Date.now() + 500;
        drag = null;
    };
    modalImage.addEventListener("pointerup", endDrag);
    modalImage.addEventListener("pointercancel", endDrag);
    modalImage.addEventListener("lostpointercapture", endDrag);
    const pinch = touches => {
        const a = touches[0], b = touches[1];
        return {distance:Math.hypot(b.clientX-a.clientX, b.clientY-a.clientY),
            point:modalCenterPoint(modalImage, (a.clientX+b.clientX)/2, (a.clientY+b.clientY)/2)};
    };
    let gesture = null, lastTap = null;
    modal.addEventListener("touchstart", event => {
        if (event.target !== modalImage && !gesture) return;
        if (event.touches.length > 1) {
            gesture = {multi:true, moved:true, pinch:pinch(event.touches)};
            lastTap = null;
            return;
        }
        const point = event.touches[0];
        modalZoomFocus = modalCenterPoint(modalImage, point.clientX, point.clientY);
        const inside = modalPointInsideImage(modalImage.getBoundingClientRect(), modalImage.naturalWidth,
            modalImage.naturalHeight, point.clientX, point.clientY, true);
        gesture = {x:point.clientX, y:point.clientY, lastX:point.clientX, lastY:point.clientY,
            multi:false, moved:false, pan:inside && modalCanPan(modalImage),
            swipe:inside && Math.abs(modalZoomState.scale - 1) < .01};
    }, {passive:true});
    modal.addEventListener("touchmove", event => {
        if (!gesture) return;
        if (event.touches.length > 1) {
            const now = pinch(event.touches), before = gesture.pinch;
            if (before?.distance > 0 && now.distance > 0) {
                modalZoomAt(modalImage, modalZoomState.scale * now.distance / before.distance,
                    before.point, now.point);
                modalZoomFocus = now.point;
            }
            gesture.multi = gesture.moved = true;
            gesture.pinch = now;
            if (event.cancelable) event.preventDefault();
        } else if (event.touches.length === 1 && !gesture.multi) {
            const point = event.touches[0];
            if (Math.hypot(point.clientX - gesture.x, point.clientY - gesture.y) > 10) gesture.moved = true;
            if (gesture.pan && gesture.moved) {
                modalPan(modalImage, point.clientX-gesture.lastX, point.clientY-gesture.lastY);
                if (event.cancelable) event.preventDefault();
            }
            gesture.lastX = point.clientX; gesture.lastY = point.clientY;
        }
    }, {passive:false});
    modal.addEventListener("touchcancel", () => {
        suppressDismissUntil = Date.now() + 500;
        gesture = lastTap = null;
    }, {passive:true});
    modal.addEventListener("touchend", event => {
        if (!gesture || event.touches.length) return;
        if (event.changedTouches.length === 1 && !gesture.multi) {
            const point = event.changedTouches[0], dx = point.clientX - gesture.x, dy = point.clientY - gesture.y;
            if (Math.hypot(dx, dy) > 10) gesture.moved = true;
            if (gesture.swipe && Math.abs(dx) >= 60 && Math.abs(dx) > 1.5 * Math.abs(dy)) {
                modalImageSwitch(dx < 0 ? 1 : -1);
            } else if (!gesture.moved && modalPointInsideImage(modalImage.getBoundingClientRect(), modalImage.naturalWidth,
                    modalImage.naturalHeight, point.clientX, point.clientY, true)) {
                const now = Date.now();
                if (lastTap && now - lastTap.time < 350 && Math.hypot(point.clientX - lastTap.x, point.clientY - lastTap.y) < 32) {
                    const focus = modalCenterPoint(modalImage, point.clientX, point.clientY);
                    modalZoomAt(modalImage, modalZoomState.scale > 1.01 ? 1 : 2.5, focus);
                    gesture.moved = true;
                    lastTap = null;
                } else lastTap = {time: now, x: point.clientX, y: point.clientY};
            }
        }
        if (gesture.multi || gesture.moved) {
            suppressDismissUntil = Date.now() + 500;
            lastTap = null;
        }
        gesture = null;
    }, {passive:true});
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

    const completedStatus = document.createElement("p");
    completedStatus.id = "modal_completed_status";
    completedStatus.setAttribute("role", "status");
    completedStatus.hidden = true;
    const completedActions = document.createElement("div");
    completedActions.id = "modal_completed_actions";
    completedActions.hidden = true;
    for (const [action, label] of [["download","Download original"],["img2img","img2img"],
        ["inpaint","Inpaint"],["extras","Extras"],["zip","Save ZIP"]]) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", event => {
            event.stopPropagation();
            if (!modalCompleted) return;
            const {owner, card} = modalCompleted;
            if (action === "download") owner.download(card);
            else if (owner.action(card, action)) closeModal(false);
        });
        completedActions.append(button);
    }
    modal.append(completedStatus, completedActions);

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

if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", createLightboxModal);
    else createLightboxModal();
}
if (typeof module !== "undefined" && module.exports) {
    module.exports = {modalPointInsideImage, modalImageTapCloses, forgePageTarget, modalZoomGeometry, modalClampZoom, modalFocalZoom, modalGestureScale};
}
