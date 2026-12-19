// Prompt-style editors stay mounted in their original Gradio component tree.
// Opening/closing is a DOM operation, not a queued Gradio event.
let forgeActiveStyleDialog = null;
// A Gradio dropdown can remove its option on mousedown before the click
// arrives. Remember where that interaction started, not just the click target.
let forgeStylePointerStartedInside = false;

function forgeStyleDialogPointerDown(event) {
    const active = forgeActiveStyleDialog;
    if (!active) {
        forgeStylePointerStartedInside = false;
        return;
    }
    const path = event.composedPath();
    const bounds = active.dialog.getBoundingClientRect();
    const inBounds = event.clientX >= bounds.left && event.clientX <= bounds.right &&
        event.clientY >= bounds.top && event.clientY <= bounds.bottom;
    // Fixed-position dropdown options may extend outside the editor rectangle.
    // Distinguish a child option from a click on the popover backdrop.
    forgeStylePointerStartedInside = path.includes(active.dialog) &&
        (path[0] !== active.dialog || inBounds);
}

function forgeStyleDialogElement(id) {
    return gradioApp().getElementById(id) || document.getElementById(id);
}

function forgeCloseStyleDialog(id, restoreFocus = true) {
    const active = forgeActiveStyleDialog;
    if (!active || (id && active.dialog.id !== id)) return;
    forgeActiveStyleDialog = null;
    forgeStylePointerStartedInside = false;
    active.mountObserver?.disconnect();
    if (active.dialog.hasAttribute("popover")) {
        try { active.dialog.hidePopover(); } catch (_) {}
        active.dialog.removeAttribute("popover");
    }
    active.dialog.removeAttribute("data-forge-style-open");
    active.trigger.setAttribute("aria-expanded", "false");
    if (restoreFocus && active.trigger.isConnected && active.trigger.getClientRects().length)
        active.trigger.focus({preventScroll:true});
}

function forgeOpenStyleDialog(trigger, id) {
    const dialog = forgeStyleDialogElement(id);
    if (!dialog?.isConnected || !dialog.classList.contains("forge-style-dialog")) return false;
    if (forgeActiveStyleDialog?.dialog === dialog) return true;
    forgeCloseStyleDialog(null, false);
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-label", "Prompt styles");
    dialog.setAttribute("aria-modal", "true");
    dialog.tabIndex = -1;
    trigger.setAttribute("aria-haspopup", "dialog");
    trigger.setAttribute("aria-controls", id);
    trigger.setAttribute("aria-expanded", "true");
    dialog.setAttribute("data-forge-style-open", "");
    // The browser top layer avoids clipping by Gradio's overflow containers.
    // Older browsers use the fixed-position CSS fallback.
    if (typeof dialog.showPopover === "function") {
        dialog.setAttribute("popover", "manual");
        try { dialog.showPopover(); }
        catch (_) { dialog.removeAttribute("popover"); }
    }
    const mountObserver = new MutationObserver(forgeCheckStyleDialogMount);
    // Programmatic tab switches can hide an ancestor without a child-list
    // mutation. Watch just this trigger's ancestry while the editor is open.
    for (let node = trigger; node; node = node.parentElement)
        mountObserver.observe(node, {attributes:true, attributeFilter:["class", "style", "hidden"]});
    forgeActiveStyleDialog = {dialog, trigger, mountObserver};
    trigger.parentElement?.querySelector(".forge-style-dialog-status")?.remove();
    // Do not focus a text input automatically (opens the mobile keyboard).
    dialog.focus({preventScroll:true});
    return true;
}

// A Gradio 5 textbox's reactive component value may lag the textarea when a
// user edits a selected style and immediately clicks Save. Always serialize
// the live editor text, not the potentially stale input arguments. The
// selected style name still comes from Gradio's dropdown input.
function forgeStyleSaveInputs(tab, name, prompt, negativePrompt) {
    const root = gradioApp();
    const read = (suffix, fallback) => {
        const field = root.getElementById(tab + suffix) || document.getElementById(tab + suffix);
        return field?.querySelector("textarea")?.value ?? fallback;
    };
    return [
        name,
        read("_edit_style_prompt", prompt),
        read("_edit_style_neg_prompt", negativePrompt),
    ];
}

function forgeStyleDialogClick(event) {
    const pointerStartedInside = forgeStylePointerStartedInside;
    forgeStylePointerStartedInside = false;
    const path = event.composedPath();
    const trigger = path.find(node => node.matches?.(".forge-style-dialog-trigger"));
    if (trigger) {
        if (trigger.disabled || trigger.querySelector?.("button:disabled")) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        const id = trigger.id.replace(/_styles_edit_button$/, "_styles_dialog");
        if (forgeOpenStyleDialog(trigger, id)) return;
        // A tab can be mounting when the first click arrives. Report a
        // retryable local error; never enqueue a deferred popup.
        const status = document.createElement("span");
        status.setAttribute("role", "status");
        status.className = "forge-style-dialog-status";
        status.textContent = "Style editor is still loading. Tap the brush again.";
        trigger.parentElement?.querySelector(".forge-style-dialog-status")?.remove();
        trigger.after(status);
        setTimeout(() => status.remove(), 4000);
        return;
    }
    const active = forgeActiveStyleDialog;
    if (!active) return;
    const close = path.find(node => node.matches?.(".forge-style-dialog-close"));
    if (close && path.includes(active.dialog)) {
        event.preventDefault();
        event.stopImmediatePropagation();
        forgeCloseStyleDialog(active.dialog.id);
        return;
    }
    const bounds = active.dialog.getBoundingClientRect();
    // Fixed-position Gradio options can be outside the dialog rectangle.
    // Only direct, out-of-bounds dialog targets can be backdrop dismissals.
    // If an option unmounted on mousedown, its subsequent click can be
    // retargeted outside the dialog. Consume that click, not the editor.
    const backdrop = !pointerStartedInside && path[0] === active.dialog && event.detail > 0 &&
        (event.clientX < bounds.left || event.clientX > bounds.right ||
         event.clientY < bounds.top || event.clientY > bounds.bottom);
    const outside = !pointerStartedInside && (!path.includes(active.dialog) || backdrop);
    if (pointerStartedInside && !path.includes(active.dialog)) {
        event.preventDefault();
        event.stopImmediatePropagation();
        return;
    }
    if (outside) {
        event.preventDefault();
        event.stopImmediatePropagation();
        forgeCloseStyleDialog(active.dialog.id);
    }
}

function forgeStyleDialogKey(event) {
    const active = forgeActiveStyleDialog;
    if (!active) return;
    if (event.key === "Escape") {
        // Gradio's dropdown gets the first Escape when its list is open.
        if (active.dialog.querySelector('[aria-expanded="true"][role="listbox"]')) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        forgeCloseStyleDialog(active.dialog.id);
    } else if (event.key === "Tab") {
        const focusable = [...active.dialog.querySelectorAll('button, input, textarea, select, a[href], [tabindex]')]
            .filter(node => !node.disabled && node.tabIndex >= 0 && node.getClientRects().length);
        const index = focusable.indexOf(event.composedPath()[0]);
        if (!focusable.length || index < 0 || (!event.shiftKey && index === focusable.length - 1) || (event.shiftKey && index === 0)) {
            event.preventDefault();
            (focusable[event.shiftKey ? focusable.length - 1 : 0] || active.dialog).focus();
        }
    }
}

function forgeCheckStyleDialogMount() {
    const active = forgeActiveStyleDialog;
    if (active && (!active.dialog.isConnected || !active.trigger.isConnected ||
        forgeStyleDialogElement(active.dialog.id) !== active.dialog || !active.trigger.getClientRects().length))
        forgeCloseStyleDialog(active.dialog.id, false);
}

document.addEventListener("pointerdown", forgeStyleDialogPointerDown, true);
document.addEventListener("pointercancel", () => { forgeStylePointerStartedInside = false; }, true);
document.addEventListener("click", forgeStyleDialogClick, true);
document.addEventListener("keydown", forgeStyleDialogKey, true);
window.addEventListener("pagehide", () => forgeCloseStyleDialog(null, false));
onUiUpdate(forgeCheckStyleDialogMount);
onUiTabChange(forgeCheckStyleDialogMount);
