let contextMenuInit = function () {
    let eventListenerApplied = false;
    let menuSpecs = new Map();

    const uid = function () {
        return Date.now().toString(36) + Math.random().toString(36).substring(2);
    };

    let trigger = null;

    function closeContextMenu(restoreFocus = false) {
        const menu = gradioApp().querySelector("#context-menu");
        if (menu) menu.remove();
        if (trigger) {
            trigger.setAttribute("aria-expanded", "false");
            if (restoreFocus && trigger.isConnected) trigger.focus({preventScroll: true});
        }
        trigger = null;
    }

    function showContextMenu(event, element, menuEntries, button = null) {
        closeContextMenu();
        if (!menuEntries.length) return;
        const baseStyle = window.getComputedStyle(uiCurrentTab || element);
        const contextMenu = document.createElement("nav");
        contextMenu.id = "context-menu";
        contextMenu.setAttribute("aria-label", "Generation actions");
        if (baseStyle.backgroundColor !== "rgba(0, 0, 0, 0)") contextMenu.style.backgroundColor = baseStyle.backgroundColor;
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
            const item = document.createElement("li");
            const action = document.createElement("button");
            action.type = "button";
            action.innerHTML = entry.name;
            action.addEventListener("click", function (e) {
                e.stopPropagation();
                closeContextMenu(true);
                entry.func();
            });
            item.append(action);
            contextMenuList.append(item);
        }
        gradioApp().appendChild(contextMenu);

        const rect = button?.getBoundingClientRect();
        const x = rect?.left ?? event.clientX ?? left;
        const y = rect?.bottom ?? event.clientY ?? top;
        const bounds = contextMenu.getBoundingClientRect();
        const maxX = Math.max(left + 8, left + width - bounds.width - 8);
        const maxY = Math.max(top + 8, top + height - bounds.height - 8);
        contextMenu.style.left = Math.max(left + 8, Math.min(x, maxX)) + "px";
        contextMenu.style.top = Math.max(top + 8, Math.min(y, maxY)) + "px";
        trigger = button;
        if (trigger) trigger.setAttribute("aria-expanded", "true");
        contextMenu.querySelector("button")?.focus({preventScroll: true});
    }

    function setupMobileActions() {
        for (const tab of ["txt2img", "img2img"]) {
            const root = gradioApp();
            const box = root.getElementById(tab + "_generate_box");
            const results = root.getElementById(tab + "_results");
            if (!box || !results) continue;
            const id = tab + "_mobile_actions";
            const previous = root.getElementById(id);
            if (previous?.previousElementSibling === box) continue;
            previous?.remove();

            const row = document.createElement("div");
            row.className = "forge-mobile-generation-actions";
            row.id = id;
            const more = document.createElement("button");
            more.type = "button";
            more.textContent = "More generation actions";
            more.setAttribute("aria-expanded", "false");
            more.addEventListener("click", event => {
                event.stopPropagation();
                if (trigger === more) {
                    closeContextMenu(true);
                    return;
                }
                const target = ["interrupting", "interrupt", "generate"].map(name => root.getElementById(tab + "_" + name))
                    .find(element => element?.getClientRects().length && getComputedStyle(element).visibility !== "hidden");
                if (target) showContextMenu(event, target, menuSpecs.get("#" + target.id) || [], more);
            });
            const jump = document.createElement("button");
            jump.type = "button";
            jump.textContent = "View results";
            jump.addEventListener("click", () => {
                closeContextMenu();
                root.getElementById(tab + "_results")?.scrollIntoView({block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
            });
            row.append(more, jump);
            box.after(row);
        }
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
        setupMobileActions();
        if (eventListenerApplied) return;
        const root = gradioApp();
        root.addEventListener("click", function (e) {
            if (e.isTrusted && !e.composedPath().includes(root.querySelector("#context-menu"))) closeContextMenu();
        });
        root.addEventListener("contextmenu", function (e) {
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
                e.preventDefault();
                showContextMenu(e, target, entries);
            } else {
                closeContextMenu();
            }
        });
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

    function startRepeat(tab, cancel) {
        const key = tab + "_task_id";
        let task = localGet(key);
        let awaitingTask = false;
        let checking = false;
        let uncertainSince = 0;
        const timeoutMs = 40000;
        function stopUncertain() {
            cancel();
            console.warn("Generate forever stopped: previous submission could not be confirmed.");
            alert("Generate forever stopped because the previous submission could not be confirmed. Check the active job before restarting.");
        }

        // Native Batch Count 0 already repeats on the server.
        if (nativeInfinite(tab)) {
            if (!task) idleGenerateButton(tab)?.click();
            return null;
        }

        return setInterval(function () {
            if (nativeInfinite(tab)) {
                cancel();
                return;
            }

            const current = localGet(key);
            if (current && current !== task) {
                task = current;
                awaitingTask = false;
                uncertainSince = 0;
            }

            if (task || awaitingTask) {
                if (!uncertainSince) uncertainSince = Date.now();
                if (Date.now() - uncertainSince >= timeoutMs) {
                    stopUncertain();
                    return;
                }
            }

            if (task) {
                if (checking) return;
                checking = true;
                const previous = task;
                // A missing browser task id can also mean a failed progress poll.
                // Only confirmed server completion permits another submission.
                request("./internal/progress", { id_task: previous, live_preview: false }, function (res) {
                    checking = false;
                    if (task !== previous) return;
                    if (res.completed && !res.active && !res.queued && !localGet(key)) {
                        task = null;
                        uncertainSince = 0;
                    } else if (res.active || res.queued) {
                        uncertainSince = 0;
                    }
                }, function () {
                    checking = false;
                });
                return;
            }

            if (awaitingTask) return;
            const generate = idleGenerateButton(tab);
            if (!generate) return;
            awaitingTask = true;
            uncertainSince = Date.now();
            generate.click();
            task = localGet(key);
            if (task) awaitingTask = false;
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
