// Generation completion and browser delivery are separate events.
const forgeTokenPattern = /^task\(([0-9a-f]{32})\.([0-9a-f]{32})(?:\.[mpf])?\)$/;
const forgeReceiptPattern = /^(normal|restore|partial|unavailable):(task\([0-9a-f]{32}\.[0-9a-f]{32}(?:\.[mpf])?\)):[0-9a-f]{8}$/;

// Mobile preview transport and gallery layout are independent. Existing tokens
// remain valid: no suffix = desktop/full, .m = mobile/paged.
function forgeGalleryTokenSuffix(mode, mobile) {
    if (mode === "paged") return mobile ? ".m" : ".p";
    if (mode === "full") return mobile ? ".f" : "";
    return mobile ? ".m" : "";
}

function forgePaginatedToken(token) {
    return typeof token === "string" && (token.endsWith(".m)") || token.endsWith(".p)"));
}

function forgeMobileToken(token) {
    return typeof token === "string" && (token.endsWith(".m)") || token.endsWith(".f)"));
}

function forgePublicTask(token) {
    const match = forgeTokenPattern.exec(token || "");
    return match ? "task(" + match[1] + ")" : null;
}

function forgeKnownRecoveryServer(response) {
    return !!response && /^[0-9a-f]{32}$/.test(response.server_instance || "") &&
        ["pending", "ready", "partial", "unavailable"].includes(response.result_status);
}

function forgeRestartedTaskMissing(previous, response) {
    return typeof previous === "string" && /^[0-9a-f]{32}$/.test(previous) &&
        !!response && /^[0-9a-f]{32}$/.test(response.server_instance || "") &&
        previous !== response.server_instance && response.result_status === "unknown" &&
        !response.active && !response.queued;
}

function forgeRecoveryGrace(record, now = Date.now()) {
    // Old saved jobs have already had time to register. An unknown task
    // must still be confirmed by an authoritative response, not a timeout.
    return record && Number.isFinite(record.startedAt) &&
        now - record.startedAt > 90000 ? 5 : 90;
}

class ForgeGenerationRecovery {
    constructor(tab, env) {
        this.tab = tab;
        this.env = env;
        this.record = env.read(tab);
        if (!this.record || !forgePublicTask(this.record.token)) this.record = null;
        this.persistedRecord = this.record ? {...this.record} : null;
        this.busy = !!this.record && !this.record.serverDone && !this.record.terminal;
        this.stopPoll = null;
        this.timer = null;
        this.epoch = 0;
        this.restoring = false;
        this.attempts = 0;
        this.lastReceipt = null;
    }

    persist(selectPage = false, newTask = false) {
        const saved = this.env.write(this.tab, this.record, this.persistedRecord, selectPage, newTask) !== false;
        if (saved) this.persistedRecord = this.record ? {...this.record} : null;
        return saved;
    }

    refreshStats() {
        if (this.record) this.env.stats(this.tab, this.record.stats || "", this.record.warning || "", this.record.token);
    }

    notifyComplete() {
        if (!this.record?.serverDone || this.record.notified) return;
        this.record.notified = true;
        this.persist();
        this.env.notify?.(this.tab, this.record);
    }

    stop() {
        this.epoch++;
        if (this.stopPoll) this.stopPoll();
        this.stopPoll = null;
        if (this.timer !== null) this.env.cancelTimer(this.timer);
        this.timer = null;
    }

    setBusy(value) {
        this.busy = value;
        this.env.buttons(this.tab, value, !!this.record);
        this.env.pager?.(this.tab, this.record, this.restoring);
    }

    tryBegin() {
        // A cold reload or a second tab with the same workspace URL must
        // reconnect, not submit the remembered task as a new job.
        const saved = this.env.read(this.tab);
        if (saved && forgePublicTask(saved.token)) {
            const same = saved.token === this.record?.token;
            const completedElsewhere = same && !this.record.serverDone &&
                (saved.serverDone || saved.terminal);
            const newer = !same &&
                (!this.record || (saved.startedAt || 0) >= (this.record.startedAt || 0));
            const newerPending = newer && !saved.serverDone && !saved.terminal;
            if (completedElsewhere || newer) {
                this.stop();
                this.record = {...saved};
                this.persistedRecord = {...saved};
                this.restoring = false;
                this.setBusy(newerPending);
                if (newerPending) {
                    this.resume(true);
                    return "forge-workspace-no-submit";
                }
            }
        }
        if (this.record && !this.record.serverDone && !this.record.terminal) {
            if (!this.stopPoll && !this.restoring && this.timer === null) this.resume();
            return "forge-workspace-no-submit";
        }
        return this.begin();
    }

    begin() {
        // Duplicate click/keyboard events reuse the same capability only
        // while the current request still owns the generation controls.
        if (this.busy && this.record && !this.record.serverDone && !this.record.terminal) return this.record.token;
        this.stop();
        this.restoring = false;
        this.attempts = 0;
        const startedAt = Math.max(Date.now(), (this.record?.startedAt || 0) + 1,
            (this.env.read(this.tab)?.startedAt || 0) + 1);
        this.record = {token: this.env.token(), startedAt, delivered: false, serverDone: false, recover: false, terminal: false, stats: "", warning: "", page: 0, pages: 0, total: 0};
        this.persist(false, true);
        this.refreshStats();
        this.setBusy(true);
        this.watch();
        return this.record.token;
    }

    abortUnsubmitted(token) {
        if (this.record?.token !== token) return;
        this.stop();
        this.record.serverDone = true;
        this.record.terminal = true;
        this.record.recover = false;
        this.record.warning = "Generation was not submitted because the workspace could not be saved.";
        this.persist();
        this.refreshStats();
        this.setBusy(false);
    }

    rememberServer(token, response) {
        if (!this.record || this.record.token !== token || !forgeKnownRecoveryServer(response)
                || this.record.serverInstance === response.server_instance) return;
        this.record.serverInstance = response.server_instance;
        this.persist();
    }

    watch() {
        this.stop();
        if (!this.record || !this.env.visible()) return;
        const token = this.record.token;
        const epoch = this.epoch;
        this.setBusy(!this.record.serverDone);
        this.stopPoll = this.env.watch(this.tab, token, response => {
            if (epoch !== this.epoch || !this.record || this.record.token !== token) return;
            this.stopPoll = null;
            const status = response && response.result_status;
            const restarted = forgeRestartedTaskMissing(this.record.serverInstance, response);
            this.rememberServer(token, response);
            const stats = response && response.result_stats || "";
            if (stats) {
                this.record.stats = stats.slice(0, 2048);
                this.persist();
                this.refreshStats();
            }
            if (status === "ready") {
                this.record.serverDone = true;
                this.record.warning = "";
                this.persist();
                this.refreshStats();
                this.notifyComplete();
                this.setBusy(false);
                // Normal delivery may still be serializing the gallery.
                // Do not mark it delivered just because sampling finished.
                this.timer = this.env.later(() => {
                    this.timer = null;
                    if (!this.record || this.record.token !== token || !this.env.visible()) return;
                    if ((!this.record.delivered || this.record.recover) && this.attempts < 3) {
                        if (this.env.restore(this.tab)) return;
                    }
                    this.restoring = false;
                    this.setBusy(false);
                }, this.record.recover ? 1500 : 15000);
            } else if (status === "partial" || status === "unavailable") {
                // Avoid overwriting an intact gallery with a partial recovery.
                // Independent stats are still available even for huge results.
                this.record.serverDone = true;
                this.record.terminal = true;
                if (!this.record.delivered || this.record.recover) {
                    this.record.warning = "Generation finished, but the full gallery is unavailable for recovery. Displayed images may be from the previous job; check saved output files.";
                }
                this.record.recover = false;
                this.persist();
                this.notifyComplete();
                this.refreshStats();
                this.restoring = false;
                this.setBusy(false);
            } else if (!response || response.result_status === "pending") {
                // Network interruption does not prove that a job ended.
                this.restoring = false;
                this.record.recover = true;
                this.record.warning = "Connection interrupted; reconnecting to the existing generation.";
                this.persist();
                this.refreshStats();
                this.setBusy(!this.record.serverDone);
                this.timer = this.env.later(() => {
                    this.timer = null;
                    if (this.env.visible() && this.record?.token === token) this.watch();
                }, 5000);
            } else {
                // The authoritative poll has exhausted its unknown-task grace
                // period. A restarted server/expired result is not rerun.
                this.restoring = false;
                this.record.serverDone = true;
                this.record.terminal = true;
                this.record.recover = false;
                this.record.warning = restarted
                    ? "Forge restarted. The previous generation is no longer available. Check saved output files; it was not restarted."
                    : "The saved generation is no longer available on the server. Check saved output files. It was not restarted.";
                this.persist();
                this.refreshStats();
                this.setBusy(false);
            }
        });
    }

    requestRestore() {
        if (!this.record || this.restoring) return "";
        this.stop();
        this.record.recover = true;
        this.persist();
        this.restoring = true;
        this.attempts++;
        this.setBusy(!this.record.serverDone);
        const token = this.record.token;
        this.timer = this.env.later(() => {
            this.timer = null;
            if (!this.record || this.record.token !== token) return;
            this.restoring = false;
            if (this.attempts < 3 && this.env.visible()) this.watch();
            else this.setBusy(false);
        }, 15000);
        if (this.record.layoutOverride === "full") return token + "#full";
        if (this.record.layoutOverride === "paged") return token + "#paged:" + (this.record.page || 0);
        return forgePaginatedToken(token) ? token + "#" + (this.record.page || 0) : token;
    }

    changePage(page) {
        if (!this.record || this.restoring || !this.record.delivered || this.record.terminal
                || this.record.layoutOverride === "full"
                || !Number.isInteger(page) || page < 0 || page >= this.record.pages || page === this.record.page) return false;
        this.record.page = page;
        this.record.recover = true;
        this.persist(true);
        this.attempts = 0;
        if (!this.env.restore(this.tab)) this.watch();
        return true;
    }

    changeLayout(layout) {
        if (!["full", "paged"].includes(layout) || !this.record?.delivered || !this.record.serverDone
                || this.restoring || this.record.terminal) return false;
        const current = this.record.layoutOverride || (forgePaginatedToken(this.record.token) ? "paged" : "full");
        if (layout === current) return false;
        this.record.layoutOverride = layout;
        this.record.page = 0;
        this.record.recover = true;
        this.persist(true);
        this.attempts = 0;
        if (!this.env.restore(this.tab)) this.watch();
        return true;
    }

    receive(raw, page = null, layout = null) {
        const match = forgeReceiptPattern.exec(raw || "");
        if (!match || !this.record || this.lastReceipt === raw) return;
        this.lastReceipt = raw;
        const [, kind, token] = match;
        if (token !== this.record.token) {
            // A delayed old response may have replaced the current outputs.
            // Reapply the newest completed result, never acknowledge the old ID.
            if (this.record.delivered && !this.restoring) {
                this.record.recover = true;
                this.persist();
                this.attempts = 0;
                if (this.env.visible()) this.watch();
            }
            return;
        }
        const full = kind === "normal" || kind === "restore";
        if (full && ((this.record.layoutOverride && layout !== this.record.layoutOverride)
                || (!this.record.layoutOverride && layout)
                || (page && page.page !== (this.record.page || 0)))) {
            // An older page's Gradio output arrived out of order. Reapply the
            // requested page without acknowledging this delivery.
            this.record.recover = true;
            this.persist();
            this.restoring = false;
            if (this.env.visible()) this.watch();
            return;
        }
        this.stop();
        this.restoring = false;
        this.record.serverDone = true;
        if (full && page) {
            this.record.page = page.page;
            this.record.pages = page.pages;
            this.record.total = page.total;
        } else if (full) {
            this.record.page = this.record.pages = this.record.total = 0;
        }
        this.record.delivered = full || this.record.delivered;
        this.record.terminal = !full;
        this.record.recover = !this.env.visible() && full;
        const receivedStats = this.env.readStats?.(this.tab, token);
        if (receivedStats) this.record.stats = receivedStats.slice(0, 2048);
        this.record.warning = full ? "" : "Full result recovery is unavailable. Displayed images may be older; check saved output files.";
        this.persist();
        if (kind !== "unavailable") this.notifyComplete();
        this.attempts = 0;
        this.refreshStats();
        this.setBusy(false);
    }

    background() {
        if (this.record && (this.busy || !this.record.delivered) && !this.record.terminal) {
            this.record.recover = true;
            this.persist();
        }
        this.stop();
        this.restoring = false;
    }

    resume(reload = false) {
        if (!this.record || !this.env.visible()) return;
        const saved = this.env.read(this.tab);
        if (saved?.token === this.record.token && saved.serverDone && !this.record.serverDone) {
            this.stop();
            this.record = {...saved};
            this.persistedRecord = {...saved};
            this.restoring = false;
        }
        this.refreshStats();
        // A terminal record remains terminal across subsequent page reloads.
        // Only an explicit Restore action may request it again.
        if (this.record.terminal) {
            this.stop();
            this.restoring = false;
            this.setBusy(false);
            return;
        }
        if ((this.restoring || this.stopPoll || this.timer !== null) && !reload) return;
        if (reload || (this.record.delivered && !this.record.terminal && this.env.hasReceipt && !this.env.hasReceipt(this.tab, this.record.token))) {
            this.record.recover = true;
            this.record.terminal = false;
            this.persist();
        }
        if (this.record.recover || (!this.record.delivered && !this.record.terminal)) {
            this.attempts = 0;
            this.watch();
        } else {
            this.setBusy(false);
        }
    }
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {ForgeGenerationRecovery, forgePublicTask, forgeGalleryTokenSuffix, forgePaginatedToken, forgeMobileToken,
        forgeKnownRecoveryServer, forgeRestartedTaskMissing, forgeRecoveryGrace};
}
