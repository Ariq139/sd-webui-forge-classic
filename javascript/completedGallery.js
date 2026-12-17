// One bounded completed-result store, projected into the main live gallery
// or a fallback disclosure when no main result is available. Never mutate
// Gradio's final result value.
class ForgeCompletedPageState {
    constructor() {
        this.reset(null);
    }

    reset(token) {
        this.token = token;
        this.summary = null;
        this.wanted = -1; // Follow the latest page until the user navigates.
        this.page = null;
        this.revision = -1;
    }

    observe(summary) {
        if (!summary || !Number.isInteger(summary.revision)) return false;
        if (this.summary && summary.revision < this.summary.revision) return false;
        if (this.summary && this.summary.attempt !== summary.attempt) {
            this.wanted = -1;
            this.page = null;
            this.revision = -1;
        }
        this.summary = summary;
        return this.revision !== summary.revision;
    }

    accept(token, wanted, page) {
        if (token !== this.token || wanted !== this.wanted || !page
                || !Number.isInteger(page.revision) || !Array.isArray(page.entries)
                || page.entries.length > 12 || page.revision < this.revision
                || (this.summary && page.revision < this.summary.revision)) return false;
        const retry = this.summary && this.summary.attempt !== page.attempt;
        this.observe(page);
        // A retry resets the user's page selection to latest. Fetch that
        // page instead of accepting a response for the previous selection.
        if (retry && wanted !== -1) return false;
        this.page = page;
        this.revision = page.revision;
        // Retention can shrink the page count while a workspace is away.
        // The server clamps an explicit request; persist the actual page,
        // but preserve -1 as the independent follow-latest sentinel.
        if (wanted >= 0) this.wanted = page.page;
        return true;
    }

    move(delta) {
        if (!this.page) return false;
        const target = Math.max(0, Math.min(this.page.pages - 1, this.page.page + delta));
        if (target === this.page.page) return false;
        this.wanted = target;
        return true;
    }
}

class ForgeCompletedGallery {
    constructor(tab, env) {
        this.tab = tab;
        this.env = env;
        this.state = new ForgeCompletedPageState();
        this.panel = null;
        this.secondaryOpen = true;
        this.secondaryAutoCollapsed = false;
        this.primaryPanel = null;
        this.primaryAnchor = null;
        this.primaryNodes = null;
        this.cards = new Map();
        this.pageRequest = null;
        this.mediaRequest = null;
        this.downloadRequest = null;
        this.downloadURL = null;
        this.downloadTimer = null;
        this.paused = false;
        this.retryTimer = null;
        this.viewRequest = null;
        this.viewURL = null;
        this.viewerNavigation = null;
        this.selectedId = null;
        this.selectNewest = true;
        this.retryThumbnails = false;
        this.pageError = "";
        this.pageRetryTimer = null;
    }

    hasCard(card) {
        return !!card && !this.paused && !!this.state.token && card.entry.available &&
            this.cards.get(card.entry.id) === card;
    }

    adjacent(card, offset) {
        if (!this.hasCard(card)) return null;
        const ordered = (this.state.page?.entries || []).map(entry => this.cards.get(entry.id)).filter(item => this.hasCard(item));
        const index = ordered.indexOf(card);
        return index < 0 || !ordered.length ? null : ordered[((index + offset) % ordered.length + ordered.length) % ordered.length];
    }

    async navigateViewer(card, offset) {
        if (this.viewerNavigation || !this.hasCard(card)) return null;
        const page = this.state.page;
        const ordered = (page?.entries || []).map(entry => this.cards.get(entry.id)).filter(item => this.hasCard(item));
        const index = ordered.indexOf(card);
        if (index < 0) return null;
        if (index + offset >= 0 && index + offset < ordered.length) return ordered[index + offset];
        if (!(page.pages > 1)) return this.adjacent(card, offset);
        const target = ((page.page + (offset > 0 ? 1 : -1)) % page.pages + page.pages) % page.pages;
        const nav = {card, token: this.state.token, attempt: page.attempt};
        this.viewerNavigation = nav;
        this.selectNewest = false;
        this.state.wanted = target;
        this.rememberPage();
        try {
            await this.refresh(true);
            if (this.viewerNavigation !== nav || this.state.token !== nav.token
                    || this.state.page?.attempt !== nav.attempt || this.state.page?.page !== target) return null;
            const candidates = this.state.page.entries.map(entry => this.cards.get(entry.id)).filter(item => this.hasCard(item));
            return candidates[offset > 0 ? 0 : candidates.length - 1] || null;
        } finally {
            if (this.viewerNavigation === nav) {
                this.viewerNavigation = null;
                this.updateSelection();
            }
        }
    }

    action(card, action) {
        if (this.viewerNavigation || !this.hasCard(card)) return false;
        const sent = this.env.action?.(this.tab, action, this.state.token, card.entry.id) === true;
        if (!sent) {
            this.pageError = "Image action unavailable; try again.";
            if (this.nodes?.label) this.nodes.label.textContent = this.pageError;
        }
        return sent;
    }

    cancelViewer() {
        this.viewerNavigation = null;
        this.viewRequest?.abort();
        this.viewRequest = null;
        if (this.viewURL) URL.revokeObjectURL(this.viewURL);
        this.viewURL = null;
    }

    async loadViewer(card, display) {
        this.cancelViewer();
        if (!this.hasCard(card)) return;
        const controller = new AbortController(), token = this.state.token;
        this.viewRequest = controller;
        const current = () => !controller.signal.aborted && this.viewRequest === controller &&
            this.state.token === token && this.hasCard(card);
        const timeout = setTimeout(() => controller.abort(), 45000);
        try {
            let response;
            for (let attempt = 0; attempt < 3; attempt++) {
                response = await this.post("./internal/completed-image", {image_id:card.entry.id, view:true}, controller.signal);
                if (!current()) return;
                if (response.status !== 503 || attempt === 2) break;
                await new Promise(resolve => setTimeout(resolve, 500));
                if (!current()) return;
            }
            if (!response.ok) throw new Error("Original unavailable");
            const blob = await response.blob();
            if (!current()) return;
            this.viewURL = URL.createObjectURL(blob);
            display(this.viewURL, "#" + card.entry.ordinal + " · " + card.entry.width + "×" + card.entry.height);
        } catch (_) {
            if (this.viewRequest === controller && this.state.token === token && this.hasCard(card)) {
                display(null, "Full-resolution preview unavailable; try downloading the original.");
            }
        } finally {
            clearTimeout(timeout);
            if (this.viewRequest === controller) this.viewRequest = null;
        }
    }

    setTask(token) {
        if (token === this.state.token) return;
        this.cancel();
        this.clearCards();
        this.panel?.remove();
        this.panel = null;
        this.secondaryOpen = true;
        this.secondaryAutoCollapsed = false;
        this.state.reset(token);
        this.pageError = "";
        this.retryThumbnails = false;
        if (token) this.state.wanted = this.env.readPage?.(this.tab, token) ?? -1;
        this.selectNewest = this.state.wanted === -1;
    }

    rememberPage() {
        if (this.state.token) this.env.writePage?.(this.tab, this.state.token, this.state.wanted);
    }

    cancel() {
        if (typeof closeCompletedModal === "function") closeCompletedModal(this);
        this.cancelViewer();
        this.pageRequest?.abort();
        this.mediaRequest?.abort();
        this.downloadRequest?.abort();
        this.pageRequest = this.mediaRequest = this.downloadRequest = null;
        if (this.downloadTimer !== null) clearTimeout(this.downloadTimer);
        if (this.downloadURL) URL.revokeObjectURL(this.downloadURL);
        this.downloadURL = this.downloadTimer = null;
        if (this.retryTimer !== null) clearTimeout(this.retryTimer);
        this.retryTimer = null;
        if (this.pageRetryTimer !== null) clearTimeout(this.pageRetryTimer);
        this.pageRetryTimer = null;
    }

    clearCards() {
        for (const card of this.cards.values()) this.releaseCard(card);
        this.cards.clear();
        this.selectedId = null;
        this.dropPrimary();
    }

    releaseCard(card) {
        if (this.viewerNavigation?.card !== card && typeof closeCompletedModal === "function") closeCompletedModal(this, card);
        card.image.removeAttribute("src");
        if (card.url) URL.revokeObjectURL(card.url);
        card.node.remove();
        card.primaryNode?.remove();
    }

    pause() {
        this.paused = true;
        this.cancel();
        this.clearCards();
    }

    resume() {
        if (!this.state.token || !this.env.visible()) return;
        const wasPaused = this.paused;
        this.paused = false;
        this.reconcile();
        if (wasPaused || !this.state.page || !this.cards.size) this.refresh();
        else {
            for (const card of this.cards.values()) if (card.entry.available) card.failed = false;
            this.pump();
        }
    }

    observe(token, summary) {
        if (token !== this.state.token || !summary) return;
        const prior = this.state.summary;
        if (this.state.observe(summary) && !this.paused) {
            if (prior && prior.attempt !== this.state.summary.attempt) {
                this.cancel();
                this.clearCards();
                this.selectNewest = true;
                this.rememberPage();
            }
            this.reconcile();
            this.refresh();
        }
    }

    async latest() {
        // Refresh even if already following, including after a failed poll.
        this.state.wanted = -1;
        this.selectNewest = true;
        this.retryThumbnails = true;
        this.rememberPage();
        return this.refresh(true);
    }

    dropPrimary() {
        if (!this.primaryPanel) return;
        this.primaryPanel.remove();
        this.primaryAnchor?.classList.remove("forge-primary-live-active", "forge-primary-show-sampling");
        for (const card of this.cards.values()) {
            card.primaryNode?.remove();
            delete card.primaryNode;
            delete card.primaryImage;
        }
        this.primaryPanel = this.primaryAnchor = this.primaryNodes = null;
    }

    // Both projections use the very same card and object URL, not a second
    // preview request or the previous Gradio gallery's index/infotext.
    makePrimary() {
        const panel = document.createElement("section");
        panel.className = "forge-completed-panel forge-primary-live-gallery";
        panel.setAttribute("aria-label", "Main live results");
        const make = (tag, cls) => {
            const node = document.createElement(tag);
            if (cls) node.className = cls;
            return node;
        };
        const button = (text, label, callback) => {
            const node = make("button", "forge-gallery-button");
            node.type = "button";
            node.textContent = text;
            node.setAttribute("aria-label", label);
            node.addEventListener("click", callback);
            return node;
        };
        const title = make("p", "forge-completed-status");
        const main = make("button", "forge-primary-live-image");
        main.type = "button";
        main.setAttribute("aria-label", "Open selected image at full resolution");
        const image = make("img");
        image.alt = "Selected completed image";
        image.decoding = "async";
        const placeholder = make("span");
        main.append(image, placeholder);
        main.addEventListener("click", () => {
            const card = this.cards.get(this.selectedId);
            if (this.hasCard(card) && typeof openCompletedModal === "function") openCompletedModal(this, card);
        });
        const nav = make("div", "forge-gallery-pager");
        const move = delta => {
            if (this.state.move(delta)) {
                this.selectNewest = false;
                this.rememberPage();
                this.refresh(true);
            }
        };
        const prev = button("‹", "Previous live result page", () => move(-1));
        const next = button("›", "Next live result page", () => move(1));
        const page = make("span", "forge-gallery-page-label");
        const latest = button("Latest", "Follow newest live results", () => this.latest());
        const sampling = button("Sampling preview", "Toggle sampling preview", () => {
            this.primaryAnchor?.classList.toggle("forge-primary-show-sampling");
            this.syncPrimary();
        });
        nav.append(prev, page, next, latest, sampling);
        const grid = make("div", "forge-completed-grid forge-primary-live-thumbnails");
        const actions = make("div", "forge-completed-image-actions forge-completed-toolbar");
        const actionButtons = [];
        for (const [action, label] of [["download","Download"],["save","Save"],["zip","ZIP"],
                ["img2img","img2img"],["inpaint","Inpaint"],["extras","Extras"]]) {
            const el = button(label, label + " selected live result", () => {
                const card = this.cards.get(this.selectedId);
                if (!this.hasCard(card)) return;
                if (action === "download") this.download(card);
                else this.action(card, action);
            });
            actions.append(el);
            actionButtons.push(el);
        }
        const info = make("pre", "forge-primary-live-info");
        panel.append(title, main, nav, grid, actions, info);
        this.primaryPanel = panel;
        this.primaryNodes = {title, main, image, placeholder, prev, next, page, latest, sampling,
            grid, actionButtons, info};
    }

    syncPrimary() {
        const page = this.state.page;
        const entries = page?.entries || [];
        const anchor = this.env.primary?.(this.tab, this.state.token) && this.env.anchor(this.tab);
        if (!anchor?.isConnected || this.paused ||
                !entries.some(entry => this.hasCard(this.cards.get(entry.id)))) {
            this.dropPrimary();
            return;
        }
        if (!this.primaryPanel) this.makePrimary();
        if (this.primaryAnchor !== anchor) {
            this.primaryAnchor?.classList.remove("forge-primary-live-active", "forge-primary-show-sampling");
            this.primaryAnchor = anchor;
        }
        if (this.primaryPanel.parentNode !== anchor) anchor.prepend(this.primaryPanel);
        anchor.classList.add("forge-primary-live-active");
        const nodes = this.primaryNodes;
        const setText = (el, value) => { if (el.textContent !== value) el.textContent = value; };
        const setAttr = (el, key, value) => { if (el.getAttribute(key) !== value) el.setAttribute(key, value); };
        const setDisabled = (el, value) => { if (el.disabled !== value) el.disabled = value; };
        const selected = this.cards.get(this.selectedId);
        const available = this.hasCard(selected);
        for (const [index, entry] of entries.entries()) {
            const card = this.cards.get(entry.id);
            if (!card) continue;
            if (!card.primaryNode) {
                const node = document.createElement("button");
                node.type = "button";
                node.className = "forge-completed-preview";
                node.setAttribute("aria-label", "Select completed image " + entry.ordinal);
                const image = document.createElement("img");
                image.alt = "Completed image " + entry.ordinal;
                image.loading = "lazy";
                image.decoding = "async";
                const caption = document.createElement("span");
                caption.className = "forge-completed-ordinal";
                caption.textContent = "#" + entry.ordinal;
                node.append(image, caption);
                node.addEventListener("click", () => this.selectCard(card));
                card.primaryNode = node;
                card.primaryImage = image;
            }
            if (nodes.grid.children[index] !== card.primaryNode)
                nodes.grid.insertBefore(card.primaryNode, nodes.grid.children[index] || null);
            if (card.url) setAttr(card.primaryImage, "src", card.url);
            setDisabled(card.primaryNode, !this.hasCard(card));
            setAttr(card.primaryNode, "aria-pressed", String(card === selected && available));
        }
        if (available && selected.url) {
            setAttr(nodes.image, "src", selected.url);
            nodes.image.hidden = false;
            nodes.placeholder.hidden = true;
        } else {
            nodes.image.removeAttribute("src");
            nodes.image.hidden = true;
            nodes.placeholder.hidden = false;
            setText(nodes.placeholder, available ?
                (selected.failed ? "Preview unavailable. Open original or tap Latest to retry." : "Loading completed image…") :
                "Select an available image");
        }
        setDisabled(nodes.main, !available);
        setText(nodes.title, "Live results · " + this.state.summary.completed +
            (available ? " · #" + selected.entry.ordinal + " · Seed " + selected.entry.seed +
                " · " + selected.entry.width + "×" + selected.entry.height : "") +
            (this.pageError ? " · " + this.pageError : ""));
        setText(nodes.info, available ? selected.entry.infotext : "");
        setText(nodes.page, (page.page + 1) + " / " + page.pages);
        setDisabled(nodes.prev, !!this.pageRequest || page.page === 0);
        setDisabled(nodes.next, !!this.pageRequest || page.page + 1 >= page.pages);
        setAttr(nodes.latest, "aria-pressed", String(this.state.wanted === -1));
        nodes.sampling.hidden = !anchor.querySelector(".livePreview");
        setAttr(nodes.sampling, "aria-pressed", String(anchor.classList.contains("forge-primary-show-sampling")));
        for (const [index, el] of nodes.actionButtons.entries())
            setDisabled(el, !available || !!this.viewerNavigation || (index === 0 && !!this.downloadRequest));
    }

    syncSecondaryDisclosure() {
        // Collapse once per task only after the actual native result arrives.
        // Server completion can precede Gradio delivery by several seconds.
        // A manual reopen must survive subsequent polling and DOM updates.
        if (!this.secondaryAutoCollapsed && this.env.nativeDelivered?.(this.tab, this.state.token)) {
            this.secondaryAutoCollapsed = true;
            this.secondaryOpen = false;
            if (this.panel?.open) this.panel.open = false;
        }
    }

    makePanel() {
        const panel = document.createElement("details");
        panel.className = "forge-completed-gallery forge-completed-panel";
        panel.open = this.secondaryOpen;
        const title = document.createElement("summary");
        title.textContent = "Completed images";
        const label = document.createElement("p");
        label.className = "forge-completed-status";
        label.setAttribute("role", "status");
        const nav = document.createElement("div");
        nav.className = "forge-completed-nav forge-gallery-pager";
        nav.setAttribute("role", "group");
        nav.setAttribute("aria-label", "Completed image pages");
        const button = (text, description, callback) => {
            const el = document.createElement("button");
            el.type = "button";
            el.className = "forge-gallery-button";
            el.textContent = text;
            el.title = description;
            el.setAttribute("aria-label", description);
            el.addEventListener("click", callback);
            return el;
        };
        const prev = button("‹", "Previous completed-image page", () => {
            if (this.state.move(-1)) { this.selectNewest = false; this.rememberPage(); this.refresh(true); }
        });
        const next = button("›", "Next completed-image page", () => {
            if (this.state.move(1)) { this.selectNewest = false; this.rememberPage(); this.refresh(true); }
        });
        const latest = button("Latest", "Jump to newest image and follow new results", () => this.latest());
        const pageLabel = document.createElement("span");
        pageLabel.className = "forge-gallery-page-label";
        nav.append(prev, pageLabel, next, latest);
        const grid = document.createElement("div");
        grid.className = "forge-completed-grid";
        const selection = document.createElement("p");
        selection.className = "forge-completed-selection";
        const actions = document.createElement("div");
        actions.className = "forge-completed-image-actions forge-completed-toolbar";
        actions.setAttribute("role", "group");
        actions.setAttribute("aria-label", "Selected completed image actions");
        const act = action => {
            const card = this.cards.get(this.selectedId);
            if (this.hasCard(card)) {
                if (action === "download") this.download(card);
                else this.action(card, action);
            }
        };
        const actionButtons = [];
        for (const [action, text, description] of [
            ["download","Download","Download original"], ["save","Save","Save selected image"],
            ["zip","ZIP","Save selected image as ZIP"], ["img2img","img2img","Send to img2img"],
            ["inpaint","Inpaint","Send to inpaint"], ["extras","Extras","Send to Extras"]]) {
            const el = button(text, description, () => act(action));
            el.disabled = true;
            actions.append(el);
            actionButtons.push(el);
        }
        const parameters = document.createElement("details");
        parameters.className = "forge-completed-parameters";
        const paramsTitle = document.createElement("summary"), info = document.createElement("pre");
        paramsTitle.textContent = "Generation parameters";
        parameters.append(paramsTitle, info);
        const empty = document.createElement("p");
        empty.className = "forge-completed-empty";
        empty.textContent = "No completed images yet.";
        panel.addEventListener("toggle", () => {
            if (this.panel !== panel) return;
            this.secondaryOpen = panel.open;
            if (panel.open) this.pump();
        });
        panel.append(title, nav, label, grid, empty, selection, actions, parameters);
        this.panel = panel;
        this.nodes = {title, label, prev, next, latest, pageLabel, grid, empty, selection,
            actionButtons, download:actionButtons[0], parameters, info};
        this.updateSelection();
    }

    selectCard(card) {
        if (!this.hasCard(card)) return false;
        this.selectedId = card.entry.id;
        this.selectNewest = false;
        this.updateSelection();
        return true;
    }

    updateSelection() {
        if (!this.panel || !this.nodes) return;
        const card = this.cards.get(this.selectedId);
        const available = this.hasCard(card);
        for (const item of this.cards.values()) {
            const selected = item === card && available;
            if (item.preview.getAttribute("aria-pressed") !== String(selected))
                item.preview.setAttribute("aria-pressed", String(selected));
        }
        const {selection, info, parameters, actionButtons, download} = this.nodes;
        const text = available ? "#" + card.entry.ordinal + " · Seed " + card.entry.seed +
            " · " + card.entry.width + "×" + card.entry.height : "";
        if (selection.textContent !== text) selection.textContent = text;
        const metadata = available ? card.entry.infotext : "";
        if (info.textContent !== metadata) info.textContent = metadata;
        if (parameters.hidden !== !available) parameters.hidden = !available;
        for (const el of actionButtons) {
            const disabled = !available || !!this.viewerNavigation || (el === download && !!this.downloadRequest);
            if (el.disabled !== disabled) el.disabled = disabled;
        }
        this.syncPrimary();
    }

    secondaryShouldShow() {
        // Never show two completed-result galleries for the same task.
        // Native Gradio results take over after delivery; retained results
        // remain accessible only if neither main display is available.
        return this.env.secondary?.() !== false &&
            !this.env.primary?.(this.tab, this.state.token) &&
            !this.env.nativeDelivered?.(this.tab, this.state.token);
    }

    reconcile() {
        this.syncSecondaryDisclosure();
        if (!this.env.enabled()) {
            if (this.panel) {
                this.secondaryOpen = this.panel.open;
                this.cancel();
                this.clearCards();
                this.panel.remove();
                this.panel = null;
            }
            return;
        }
        if (!this.state.summary) return;
        const anchor = this.env.anchor(this.tab);
        if (!anchor) return;
        const created = !this.panel;
        if (created) this.makePanel();
        if (this.panel.previousElementSibling !== anchor) anchor.after(this.panel);
        const secondaryHidden = !this.secondaryShouldShow();
        if (this.panel.hidden !== secondaryHidden) this.panel.hidden = secondaryHidden;
        if (created && this.state.page) this.render(this.state.page.entries);
        const summary = this.state.summary, page = this.state.page;
        const count = summary.expected === null ? String(summary.completed) : summary.completed + "/" + summary.expected;
        const title = "Completed images · " + count + (summary.finished ? " · Finished" : "");
        if (this.nodes.title.textContent !== title) this.nodes.title.textContent = title;
        const following = this.state.wanted === -1;
        let message = this.pageError || (this.pageRequest ? "Updating…" :
            following ? (summary.finished ? "Latest results" : "Following latest") : "Browsing earlier results");
        if (summary.attempt > 1) message += " · Attempt " + summary.attempt;
        if (summary.retained < summary.completed) message += " · " + summary.retained + " recent results retained; check saved output files.";
        if (this.nodes.label.textContent !== message) this.nodes.label.textContent = message;
        const pageText = page ? (page.page + 1) + " / " + page.pages : "— / —";
        if (this.nodes.pageLabel.textContent !== pageText) this.nodes.pageLabel.textContent = pageText;
        const disabled = [!page || !!this.pageRequest || page.page === 0,
            !page || !!this.pageRequest || page.page + 1 >= page.pages, false];
        for (const [i, button] of [this.nodes.prev, this.nodes.next, this.nodes.latest].entries()) {
            if (button.disabled !== disabled[i]) button.disabled = disabled[i];
        }
        const pressed = String(following);
        if (this.nodes.latest.getAttribute("aria-pressed") !== pressed) this.nodes.latest.setAttribute("aria-pressed", pressed);
        if (this.nodes.empty.hidden !== !!page?.entries.length) this.nodes.empty.hidden = !!page?.entries.length;
        const emptyText = this.pageError ? "No images available on this page." :
            this.pageRequest && !page ? "Loading completed images…" : "No completed images yet.";
        if (this.nodes.empty.textContent !== emptyText) this.nodes.empty.textContent = emptyText;
        this.updateSelection();
    }

    async post(path, data, signal) {
        return fetch(path, {method: "POST", credentials: "same-origin", cache: "no-store",
            headers: {"Content-Type": "application/json"}, signal,
            body: JSON.stringify({recovery_token: this.state.token, recovery_tab: this.tab, ...data})});
    }

    async refresh(force = false) {
        if (this.paused || !this.state.token || !this.env.visible() || !this.env.enabled()) return;
        if (this.pageRequest && !force) return;
        this.pageRequest?.abort();
        if (this.pageRetryTimer !== null) clearTimeout(this.pageRetryTimer);
        this.pageRetryTimer = null;
        const controller = new AbortController();
        this.pageRequest = controller;
        this.pageError = "";
        const token = this.state.token, wanted = this.state.wanted;
        this.reconcile();
        const timeout = setTimeout(() => controller.abort(), 15000);
        let again = false;
        try {
            const response = await this.post("./internal/completed-gallery", {page: wanted}, controller.signal);
            if (!response.ok) throw new Error("Page request failed");
            const page = await response.json();
            if (controller.signal.aborted || this.pageRequest !== controller || this.state.token !== token) return;
            const previousAttempt = this.state.summary?.attempt;
            const accepted = this.state.accept(token, wanted, page);
            const attemptChanged = previousAttempt !== undefined && this.state.summary?.attempt !== previousAttempt;
            if (attemptChanged) {
                // A page response may be the first notice of a server OOM
                // retry. Drop old-attempt images/actions before retrying.
                if (typeof closeCompletedModal === "function") closeCompletedModal(this);
                this.cancelViewer();
                this.mediaRequest?.abort();
                this.downloadRequest?.abort();
                this.clearCards();
                this.selectNewest = true;
                this.rememberPage();
            }
            if (accepted) {
                this.reconcile();
                this.render(page.entries);
                if (this.state.wanted !== wanted) this.rememberPage();
            } else if (page) {
                again = true;
            } else if (!page && this.state.summary) {
                // Expired recovery must not leave controls showing an old page.
                this.clearCards();
                this.state.page = null;
                this.pageError = "Completed results are no longer available. Check saved output files.";
            }
        } catch (_) {
            if (this.pageRequest === controller && this.state.token === token)
                this.pageError = "Could not refresh completed images. Tap Latest to retry.";
        } finally {
            clearTimeout(timeout);
            if (this.pageRequest === controller) {
                this.pageRequest = null;
                this.reconcile();
                if (again && !this.paused && this.pageRetryTimer === null) {
                    this.pageRetryTimer = setTimeout(() => { this.pageRetryTimer = null; this.refresh(); }, 500);
                }
            }
        }
    }

    render(entries) {
        if (!this.panel) return;
        const ids = new Set(entries.map(entry => entry.id));
        for (const [id, card] of this.cards) {
            if (!ids.has(id)) {
                this.releaseCard(card);
                this.cards.delete(id);
            }
        }
        if (this.mediaRequest && !this.cards.has(this.mediaRequest.imageId)) this.mediaRequest.abort();
        for (const entry of entries) {
            if (this.cards.has(entry.id)) continue;
            const node = document.createElement("article"), image = document.createElement("img");
            image.alt = "Completed image " + entry.ordinal;
            image.loading = "lazy";
            image.decoding = "async";
            const preview = document.createElement("button");
            preview.type = "button";
            preview.className = "forge-completed-preview";
            preview.setAttribute("aria-label", "View completed image " + entry.ordinal);
            preview.setAttribute("aria-pressed", "false");
            preview.disabled = !entry.available;
            preview.title = entry.available ? "View image " + entry.ordinal : "Original unavailable";
            const caption = document.createElement("span");
            caption.className = "forge-completed-ordinal";
            caption.textContent = "#" + entry.ordinal;
            preview.append(image, caption);
            const card = {node, image, entry, preview, url: null, failed: !entry.available};
            preview.addEventListener("click", () => {
                this.selectCard(card);
                if (typeof openCompletedModal === "function") openCompletedModal(this, card);
            });
            node.append(preview);
            this.cards.set(entry.id, card);
            this.nodes.grid.append(node);
        }
        // Eviction can shift page boundaries; keep displayed order aligned
        // with the server's completion order without reloading shared cards.
        for (const [i, entry] of entries.entries()) {
            const node = this.cards.get(entry.id).node;
            if (this.nodes.grid.children[i] !== node) this.nodes.grid.insertBefore(node, this.nodes.grid.children[i] || null);
        }
        if (this.retryThumbnails) {
            // Explicit Latest is also a retry for failed thumbnail fetches.
            // Do not reset failures on every automatic progress poll.
            for (const card of this.cards.values()) {
                if (card.entry.available && !card.url) card.failed = false;
            }
            this.retryThumbnails = false;
        }
        this.syncSelection(entries);
        this.updateSelection();
        this.pump();
    }

    syncSelection(entries) {
        const candidates = entries.map(entry => this.cards.get(entry.id)).filter(card => this.hasCard(card));
        if ((this.selectNewest && this.state.wanted === -1) || !this.hasCard(this.cards.get(this.selectedId))) {
            const chosen = this.state.wanted === -1 ? candidates[candidates.length - 1] : candidates[0];
            this.selectedId = chosen?.entry.id ?? null;
        }
        // Following latest keeps selecting new arrivals until the user
        // explicitly selects an image or navigates to another page.
    }

    async pump() {
        if (this.paused || this.mediaRequest || !this.env.visible() ||
                (!(this.panel?.open && !this.panel.hidden) && !this.primaryPanel)) return;
        const selected = this.cards.get(this.selectedId);
        // Fetch the newly selected result first, then fill the rest of the
        // page. The live panel and fallback share this one request.
        const card = selected && !selected.url && !selected.failed ? selected :
            [...this.cards.values()].find(item => !item.url && !item.failed);
        if (!card) return;
        const controller = new AbortController();
        controller.imageId = card.entry.id;
        this.mediaRequest = controller;
        const timeout = setTimeout(() => controller.abort(), 15000);
        const token = this.state.token;
        try {
            const response = await this.post("./internal/completed-image", {image_id: card.entry.id}, controller.signal);
            if (response.status === 503) {
                // Another thumbnail encoder is busy; retry without looping.
                if (this.retryTimer === null) this.retryTimer = setTimeout(() => { this.retryTimer = null; this.pump(); }, 1000);
                return;
            }
            if (!response.ok) throw new Error("Thumbnail unavailable");
            const blob = await response.blob();
            if (controller.signal.aborted || this.state.token !== token || this.cards.get(card.entry.id) !== card) return;
            card.url = URL.createObjectURL(blob);
            card.image.src = card.url;
            this.updateSelection();
            if (typeof updateCompletedModalThumbnail === "function") updateCompletedModalThumbnail(this, card);
        } catch (_) {
            if ((!controller.signal.aborted || this.mediaRequest === controller) &&
                    this.state.token === token && this.cards.get(card.entry.id) === card) {
                card.failed = true;
                this.updateSelection();
            }
        } finally {
            clearTimeout(timeout);
            if (this.mediaRequest === controller) {
                this.mediaRequest = null;
                if (this.retryTimer === null) this.pump();
            }
        }
    }

    async download(card) {
        if (this.viewerNavigation || this.downloadRequest || !this.hasCard(card)) return;
        const controller = new AbortController();
        this.downloadRequest = controller;
        this.updateSelection();
        const token = this.state.token;
        const timeout = setTimeout(() => controller.abort(), 120000);
        try {
            const response = await this.post("./internal/completed-image", {image_id: card.entry.id, download: true}, controller.signal);
            if (!response.ok) throw new Error("Original unavailable");
            const blob = await response.blob();
            if (controller.signal.aborted || this.state.token !== token) return;
            if (this.downloadTimer !== null) clearTimeout(this.downloadTimer);
            if (this.downloadURL) URL.revokeObjectURL(this.downloadURL);
            this.downloadURL = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = this.downloadURL;
            const match = /filename="([a-zA-Z0-9._-]+)"/.exec(response.headers.get("Content-Disposition") || "");
            link.download = match ? match[1] : "completed-image-" + card.entry.ordinal;
            document.body.append(link);
            link.click();
            link.remove();
            const url = this.downloadURL;
            this.downloadTimer = setTimeout(() => {
                URL.revokeObjectURL(url);
                if (this.downloadURL === url) this.downloadURL = this.downloadTimer = null;
            }, 30000);
        } catch (_) {
            if (!controller.signal.aborted) {
                this.pageError = "Original unavailable — retry download.";
                this.reconcile();
            }
        } finally {
            clearTimeout(timeout);
            if (this.downloadRequest === controller) this.downloadRequest = null;
            this.updateSelection();
        }
    }
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {ForgeCompletedPageState, ForgeCompletedGallery};
}
