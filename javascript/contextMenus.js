let contextMenuInit = function () {
    let eventListenerApplied = false;
    let menuSpecs = new Map();

    const uid = function () {
        return Date.now().toString(36) + Math.random().toString(36).substring(2);
    };

    let trigger = null;
    const generateContextMenuTargets = new Set([
        "txt2img_generate", "txt2img_interrupt", "txt2img_interrupting",
        "img2img_generate", "img2img_interrupt", "img2img_interrupting",
    ]);

    function generateContextMenuDisabled(element) {
        return generateContextMenuTargets.has(element?.id) &&
            getUIOption("forge_show_generate_context_menu", true) === false;
    }

    function closeContextMenu(restoreFocus = false) {
        const menu = gradioApp().querySelector("#context-menu");
        if (menu) menu.remove();
        if (trigger) {
            trigger.setAttribute("aria-expanded", "false");
            if (restoreFocus && trigger.isConnected) trigger.focus({preventScroll: true});
        }
        trigger = null;
    }

    function showContextMenu(event, element, menuEntries) {
        closeContextMenu();
        if (!menuEntries.length) return;
        const baseStyle = window.getComputedStyle(uiCurrentTab || element);
        const contextMenu = document.createElement("nav");
        contextMenu.id = "context-menu";
        contextMenu.setAttribute("aria-label", "Generation actions");
        contextMenu.style.background = baseStyle.background;
        contextMenu.style.position = "fixed";
        contextMenu.style.boxSizing = "border-box";
        contextMenu.style.overflow = "auto";
        contextMenu.style.color = baseStyle.color;
        contextMenu.style.fontFamily = baseStyle.fontFamily;
        const viewport = window.visualViewport;
        const left = viewport?.offsetLeft ?? 0;
        const top = viewport?.offsetTop ?? 0;
        const width = viewport?.width ?? document.documentElement.clientWidth;
        const height = viewport?.height ?? document.documentElement.clientHeight;
        contextMenu.style.maxWidth = Math.max(1, width - 16) + "px";
        contextMenu.style.maxHeight = Math.max(1, height - 16) + "px";

        const contextMenuList = document.createElement("ul");
        contextMenuList.className = "context-menu-items";
        contextMenu.append(contextMenuList);
        for (const entry of menuEntries) {
            const action = document.createElement("a");
            action.tabIndex = 0;
            action.setAttribute("role", "button");
            action.innerHTML = entry.name;
            action.addEventListener("click", function (e) {
                e.stopPropagation();
                closeContextMenu(true);
                entry.func();
            });
            action.addEventListener("keydown", e => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                e.stopPropagation();
                action.click();
            });
            contextMenuList.append(action);
        }
        gradioApp().appendChild(contextMenu);

        const x = event.clientX ?? left;
        const y = event.clientY ?? top;
        const bounds = contextMenu.getBoundingClientRect();
        const maxX = Math.max(left + 8, left + width - bounds.width - 8);
        const maxY = Math.max(top + 8, top + height - bounds.height - 8);
        contextMenu.style.left = Math.max(left + 8, Math.min(x, maxX)) + "px";
        contextMenu.style.top = Math.max(top + 8, Math.min(y, maxY)) + "px";
        trigger = element;
        if (trigger) trigger.setAttribute("aria-expanded", "true");
        contextMenu.querySelector("a")?.focus({preventScroll: true});
    }

    function appendContextMenuOption(targetElementSelector, entryName, entryFunction) {
        let currentItems = menuSpecs.get(targetElementSelector);

        if (!currentItems) {
            currentItems = [];
            menuSpecs.set(targetElementSelector, currentItems);
        }
        let newItem = {
            id: targetElementSelector + "_" + uid(),
            name: entryName,
            func: entryFunction,
            isNew: true,
        };

        currentItems.push(newItem);
        return newItem["id"];
    }

    function removeContextMenuOption(uid) {
        menuSpecs.forEach(function (v) {
            let index = -1;
            v.forEach(function (e, ei) {
                if (e["id"] == uid) {
                    index = ei;
                }
            });
            if (index >= 0) {
                v.splice(index, 1);
            }
        });
    }

    function addContextMenuEventListener() {
        // Applying Settings may disable the menu while it is already visible.
        if (generateContextMenuDisabled(trigger)) closeContextMenu();
        if (eventListenerApplied) return;
        const root = gradioApp();
        root.addEventListener("click", function (e) {
            if (e.isTrusted && !e.composedPath().includes(root.querySelector("#context-menu"))) closeContextMenu();
        });
        function openMenu(e) {
            if (e.type === "touchstart" && e.touches.length !== 2) return;
            const entries = [];
            let target = null;
            menuSpecs.forEach(function (items, selector) {
                const element = e.composedPath().find(node => node.matches?.(selector));
                if (element && items.length) {
                    target = element;
                    entries.push(...items);
                }
            });
            if (target) {
                // Do not consume the event when hidden; native Generate and
                // Interrupt clicks and other extensions' menus still work.
                if (generateContextMenuDisabled(target)) {
                    closeContextMenu();
                    return;
                }
                e.preventDefault();
                showContextMenu(e.type === "touchstart" ? e.touches[0] : e, target, entries);
            } else {
                closeContextMenu();
            }
        }
        root.addEventListener("contextmenu", openMenu);
        root.addEventListener("touchstart", openMenu, {passive: false});
        root.addEventListener("keydown", e => {
            if (e.key === "Escape" && root.querySelector("#context-menu")) {
                e.preventDefault();
                e.stopPropagation();
                closeContextMenu(true);
            }
        }, true);
        window.addEventListener("resize", () => closeContextMenu());
        window.visualViewport?.addEventListener("resize", () => closeContextMenu());
        window.visualViewport?.addEventListener("scroll", () => closeContextMenu());
        eventListenerApplied = true;
    }

    return [appendContextMenuOption, removeContextMenuOption, addContextMenuEventListener];
};

let initResponse = contextMenuInit();
let appendContextMenuOption = initResponse[0];
let removeContextMenuOption = initResponse[1];
let addContextMenuEventListener = initResponse[2];

let regen_txt2img = null;
let regen_img2img = null;

(function () {
    function nativeInfinite(tab) {
        const count = gradioApp().querySelector("#" + tab + "_batch_count input[type=number], #" + tab + "_batch_count input[type=range]");
        return count && count.value !== "" && Number(count.value) === 0;
    }

    function idleGenerateButton(tab) {
        const generate = gradioApp().querySelector("#" + tab + "_generate");
        const interrupt = gradioApp().querySelector("#" + tab + "_interrupt");
        const interrupting = gradioApp().querySelector("#" + tab + "_interrupting");
        if (!generate || !generate.offsetParent || generate.disabled || interrupt?.offsetParent || interrupting?.offsetParent) return null;
        return generate;
    }

    function repeatTask(tab) {
        const controller = typeof generationRecovery !== "undefined" ? generationRecovery[tab] : null;
        const record = controller?.record;
        if (!record) return null;
        const receipt = controller.lastReceipt;
        const accepted = !!receipt && (receipt.startsWith("normal:" + record.token + ":") ||
            receipt.startsWith("restore:" + record.token + ":")) &&
            controller.env.hasReceipt(tab, record.token);
        const bulkDelivery = record.layoutOverride === "full" || record.total >= 128 ||
            (typeof forgePaginatedToken === "function" && forgePaginatedToken(record.token));
        return {token:record.token, terminal:!!record.terminal, serverDone:!!record.serverDone,
            bulkDelivery:!!bulkDelivery, ready:!!(record.serverDone && record.delivered && !record.terminal &&
                !record.recover && !controller.restoring && accepted)};
    }

    function startRepeat(tab, cancel) {
        // The generation controller already owns the private capability,
        // server completion and native delivery. Never poll an obsolete
        // localStorage public task ID or submit while recovery is pending.
        const initial = repeatTask(tab);
        let token = initial?.token || null;
        let tracked = !!initial && !initial.ready && !initial.terminal;
        let waiting = false, uncertainSince = null;
        const submitTimeout = 40000, deliveryTimeout = 90000;
        function stopUncertain(message) {
            cancel();
            console.warn("Generate forever stopped: " + message);
            alert("Generate forever stopped: " + message);
        }

        if (nativeInfinite(tab)) {
            if (!tracked) idleGenerateButton(tab)?.click();
            return null;
        }

        return setInterval(() => {
            if (nativeInfinite(tab)) {
                cancel();
                return;
            }
            if (document.visibilityState === "hidden" || navigator.onLine === false) {
                uncertainSince = null;
                return;
            }
            const current = repeatTask(tab);
            if (current?.token && current.token !== token) {
                token = current.token;
                waiting = false;
                tracked = true;
                uncertainSince = null;
            }
            const uncertain = (timeout, message) => {
                if (uncertainSince === null) uncertainSince = Date.now();
                if (Date.now() - uncertainSince >= timeout) stopUncertain(message);
            };
            if (waiting || (tracked && !current)) {
                uncertain(submitTimeout, "the previous submission could not be confirmed. Check the active job before restarting.");
                return;
            }
            if (tracked) {
                if (current.terminal) {
                    stopUncertain("the previous result is unavailable or failed. Check the result before restarting.");
                    return;
                }
                if (!current.ready) {
                    if (current.serverDone)
                        uncertain(current.bulkDelivery ? 300000 : deliveryTimeout, "the previous result has not reached the main gallery.");
                    else uncertainSince = null;
                    return;
                }
                tracked = false;
            }
            // Even a previously completed persisted record can require
            // restoration after a reconnect. Wait for its browser receipt.
            if (current && !current.terminal && !current.ready) {
                tracked = true;
                token = current.token;
                return;
            }
            const generate = idleGenerateButton(tab);
            if (!generate) return;
            token = current?.token || null;
            waiting = true;
            uncertainSince = Date.now();
            generate.click();
        }, 500);
    }

    function cancelTxt2img() {
        clearInterval(regen_txt2img);
        regen_txt2img = null;
    }
    function cancelImg2img() {
        clearInterval(regen_img2img);
        regen_img2img = null;
    }

    // A user interrupt must stop the client-side repeat loop too; otherwise
    // a successful interrupted result would immediately start another job.
    document.addEventListener("click", event => {
        const button = event.composedPath().find(node => node?.matches?.(
            "#txt2img_interrupt, #txt2img_interrupting, #img2img_interrupt, #img2img_interrupting"));
        if (!button) return;
        if (button.id.startsWith("txt2img_")) cancelTxt2img();
        else cancelImg2img();
    }, true);

    function repeatTxt2img() {
        if (regen_txt2img == null && regen_img2img == null) regen_txt2img = startRepeat("txt2img", cancelTxt2img);
    }
    function repeatImg2img() {
        if (regen_txt2img == null && regen_img2img == null) regen_img2img = startRepeat("img2img", cancelImg2img);
    }

    for (const [tab, repeat, cancel] of [["txt2img", repeatTxt2img, cancelTxt2img], ["img2img", repeatImg2img, cancelImg2img]]) {
        appendContextMenuOption("#" + tab + "_generate", "Generate forever", repeat);
        appendContextMenuOption("#" + tab + "_interrupt", "Generate forever", repeat);
        for (const name of ["generate", "interrupt", "interrupting"]) {
            appendContextMenuOption("#" + tab + "_" + name, "Cancel generate forever", cancel);
        }
    }
})();

onAfterUiUpdate(addContextMenuEventListener);
