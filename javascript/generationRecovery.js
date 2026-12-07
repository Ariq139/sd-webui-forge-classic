// Generation completion and browser delivery are separate events.
const forgeTokenPattern = /^task\(([0-9a-f]{32})\.([0-9a-f]{32})\)$/;
const forgeReceiptPattern = /^(normal|restore|partial|unavailable):(task\([0-9a-f]{32}\.[0-9a-f]{32}\)):[0-9a-f]{8}$/;

function forgePublicTask(token) {
    const match = forgeTokenPattern.exec(token || "");
    return match ? "task(" + match[1] + ")" : null;
}

class ForgeGenerationRecovery {
    constructor(tab, env) {
        this.tab = tab;
        this.env = env;
        this.record = env.read(tab);
        if (!this.record || !forgePublicTask(this.record.token)) this.record = null;
        this.busy = false;
        this.stopPoll = null;
        this.timer = null;
        this.epoch = 0;
        this.restoring = false;
        this.attempts = 0;
        this.lastReceipt = null;
    }

    persist() { this.env.write(this.tab, this.record); }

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
    }

    begin() {
        // Duplicate click/keyboard events reuse the same capability only
        // while the current request still owns the generation controls.
        if (this.busy && this.record) return this.record.token;
        this.stop();
        this.restoring = false;
        this.attempts = 0;
        this.record = {token: this.env.token(), delivered: false, recover: false, terminal: false};
        this.persist();
        this.env.stats(this.tab, "", "");
        this.setBusy(true);
        this.watch();
        return this.record.token;
    }

    watch() {
        this.stop();
        if (!this.record || !this.env.visible()) return;
        const token = this.record.token;
        const epoch = this.epoch;
        this.setBusy(true);
        this.stopPoll = this.env.watch(this.tab, token, response => {
            if (epoch !== this.epoch || !this.record || this.record.token !== token) return;
            this.stopPoll = null;
            const status = response && response.result_status;
            const stats = response && response.result_stats || "";
            if (stats) this.env.stats(this.tab, stats, "");
            if (status === "ready") {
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
                }, 1500);
            } else if (status === "partial" || status === "unavailable") {
                // Avoid overwriting an intact gallery with a partial recovery.
                // Independent stats are still available even for huge results.
                this.record.terminal = true;
                this.persist();
                if (!this.record.delivered || this.record.recover) {
                    this.env.stats(this.tab, stats, "Generation finished, but the full gallery is unavailable for recovery. Check saved output files.");
                }
                this.restoring = false;
                this.setBusy(false);
            } else {
                // Unknown and failed requests are not proof of completion.
                // Keep the capability for a reconnect or the restore button.
                this.restoring = false;
                this.setBusy(false);
            }
        });
    }

    requestRestore() {
        if (!this.record) return "";
        this.stop();
        this.record.recover = true;
        this.persist();
        this.restoring = true;
        this.attempts++;
        this.setBusy(true);
        const token = this.record.token;
        this.timer = this.env.later(() => {
            this.timer = null;
            if (!this.record || this.record.token !== token) return;
            this.restoring = false;
            if (this.attempts < 3 && this.env.visible()) this.watch();
            else this.setBusy(false);
        }, 15000);
        return token;
    }

    receive(raw) {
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
        this.stop();
        this.restoring = false;
        this.record.delivered = kind === "normal" || kind === "restore";
        this.record.terminal = !this.record.delivered;
        this.record.recover = !this.env.visible() && this.record.delivered;
        this.persist();
        this.attempts = 0;
        // The original log or recovery log now contains the performance data.
        this.env.stats(this.tab, "", "");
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
        if (reload) {
            this.record.recover = true;
            this.record.terminal = false;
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
    module.exports = {ForgeGenerationRecovery, forgePublicTask};
}
