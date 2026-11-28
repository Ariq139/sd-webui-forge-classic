// Keep split-pane geometry local to each row, including panes in hidden tabs.
(function () {
    const PAD = 16;
    const MOBILE = window.matchMedia("(max-width: 768px)");
    const rows = new Map();
    let active = null;

    function finish(state) {
        if (active !== state) return;
        active = null;
        state.drag = null;
        document.body.classList.remove("resizing");
    }

    function setTemplate(state, value) {
        if (state.template !== value || state.parent.style.gridTemplateColumns !== state.appliedTemplate) {
            state.parent.style.gridTemplateColumns = value;
            state.template = value;
            state.appliedTemplate = state.parent.style.gridTemplateColumns;
        }
    }

    function apply(state) {
        const {parent, handle, minLeft, minRight} = state;
        const width = parent.clientWidth;
        if (!width || !parent.isConnected) {
            finish(state);
            return;
        }
        const narrow = MOBILE.matches || width < minLeft + minRight + PAD;
        parent.classList.toggle("forge-split-narrow", narrow);
        if (narrow || parent.closest(".extra-network-dirs-hidden")) {
            finish(state);
            return;
        }
        const available = width - PAD;
        if (state.ratio === null) {
            setTemplate(state, state.original);
        } else {
            const left = Math.round(Math.max(minLeft, Math.min(available - minRight, state.ratio * available)));
            setTemplate(state, left + "px " + PAD + "px minmax(" + minRight + "px, 1fr)");
        }
        const left = state.left.offsetWidth;
        for (const [name, value] of [["min", minLeft], ["max", available - minRight], ["now", left]]) {
            const attr = "aria-value" + name;
            if (handle.getAttribute(attr) !== String(value)) handle.setAttribute(attr, String(value));
        }
    }

    function resize(state, pixels) {
        const available = state.parent.clientWidth - PAD;
        if (available < state.minLeft + state.minRight || !Number.isFinite(pixels)) return;
        state.ratio = Math.max(state.minLeft, Math.min(available - state.minRight, pixels)) / available;
        apply(state);
    }

    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(entries => {
        for (const entry of entries) {
            const state = rows.get(entry.target);
            if (state) apply(state);
        }
    }) : null;

    function setup(parent) {
        if (rows.has(parent) || parent.children.length !== 2 || parent.matches(".hidden, [hidden]") || parent.style.display === "none") return;
        const [left, right] = parent.children;
        if (left.classList.contains("hidden")) return;
        const grow = Number(left.style.flexGrow);
        const basis = left.style.flexBasis;
        const fixed = !grow && basis && basis !== "auto";
        const leftTrack = fixed ? basis : (grow || 1) + "fr";
        const rightTrack = (Number(right.style.flexGrow) || 1) + "fr";
        const minLeft = fixed ? Math.max(100, Math.min(320, /^\d+(\.\d+)?px$/.test(basis) ? parseFloat(basis) / 2 : 160)) : 320;
        const minRight = fixed ? 240 : 320;
        const original = "minmax(" + minLeft + "px, " + leftTrack + ") " + PAD + "px minmax(" + minRight + "px, " + rightTrack + ")";
        const handle = document.createElement("div");
        handle.className = "resize-handle";
        handle.tabIndex = 0;
        handle.setAttribute("role", "separator");
        handle.setAttribute("aria-orientation", "vertical");
        handle.setAttribute("aria-label", "Resize panels");
        handle.title = "Drag to resize; double-click or Home to reset";
        const state = {
            parent, left, right, handle, original, ratio: null, drag: null,
            minLeft, minRight, template: null, appliedTemplate: null,
        };
        rows.set(parent, state);
        parent.classList.add("forge-resizable");
        parent.insertBefore(handle, right);

        handle.addEventListener("pointerdown", event => {
            if (!event.isPrimary || event.button !== 0 || active || parent.classList.contains("forge-split-narrow")) return;
            event.preventDefault();
            active = state;
            state.drag = {id: event.pointerId, x: event.clientX, width: left.offsetWidth};
            document.body.classList.add("resizing");
            try {
                handle.setPointerCapture(event.pointerId);
            } catch (error) {
                finish(state);
            }
        });
        handle.addEventListener("pointermove", event => {
            if (active === state && state.drag.id === event.pointerId) {
                resize(state, state.drag.width + event.clientX - state.drag.x);
            }
        });
        for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
            handle.addEventListener(type, event => {
                if (state.drag?.id === event.pointerId) finish(state);
            });
        }
        function reset() {
            state.ratio = null;
            apply(state);
        }
        handle.addEventListener("dblclick", reset);
        handle.addEventListener("keydown", event => {
            if (event.key === "Home") reset();
            else if (event.key === "ArrowLeft" || event.key === "ArrowRight") resize(state, left.offsetWidth + (event.key === "ArrowLeft" ? -24 : 24));
            else return;
            event.preventDefault();
        });
        observer?.observe(parent);
        apply(state);
    }

    function refresh() {
        for (const [parent, state] of rows) {
            if (!parent.isConnected || state.handle.parentElement !== parent || state.left.parentElement !== parent || state.right.parentElement !== parent) {
                finish(state);
                observer?.unobserve(parent);
                state.handle.remove();
                if (parent.style.gridTemplateColumns === state.appliedTemplate) parent.style.removeProperty("grid-template-columns");
                rows.delete(parent);
                parent.classList.remove("forge-resizable", "forge-split-narrow");
            }
        }
        for (const parent of gradioApp().querySelectorAll(".resize-handle-row")) {
            setup(parent);
            const state = rows.get(parent);
            if (state) apply(state);
        }
    }

    window.addEventListener("resize", refresh);
    window.addEventListener("blur", () => { if (active) finish(active); });
    onUiLoaded(refresh);
    onAfterUiUpdate(refresh);
    window.setupResizeHandle = setup;
    window.setupAllResizeHandles = refresh;
})();
