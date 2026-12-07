// Completion is independent of thumbnail loading or mobile page navigation.
(function () {
    let notificationButton = null;
    let legacyHead = null;

    function secureNotifications() {
        return window.isSecureContext && typeof window.Notification === "function";
    }

    function explain(message) {
        if (notificationButton) notificationButton.title = message;
        let status = gradioApp().getElementById("forge_notification_status");
        if (!status && notificationButton) {
            status = document.createElement("span");
            status.id = "forge_notification_status";
            status.setAttribute("role", "status");
            notificationButton.after(status);
        }
        if (status && status.textContent !== message) status.textContent = message;
    }

    function playSound() {
        const audio = gradioApp().querySelector("#audio_notification #waveform > div")?.shadowRoot?.querySelector("audio");
        if (!audio) return;
        const volume = Number(opts.notification_volume);
        audio.volume = Number.isFinite(volume) ? Math.min(1, Math.max(0, volume / 100)) : 1;
        try { audio.play()?.catch(() => {}); } catch (_) { /* Autoplay may be blocked. */ }
    }

    async function notify(text) {
        playSound();
        if (document.hasFocus() || !secureNotifications() || Notification.permission !== "granted") return;
        try {
            // Mobile browsers may only permit a service-worker notification.
            // Do not register a worker that could intercept the WebUI routes.
            const registration = await navigator.serviceWorker?.getRegistration();
            if (registration?.active) {
                await registration.showNotification("Stable Diffusion", {body: text, tag: "forge-generation"});
                return;
            }
            const notification = new Notification("Stable Diffusion", {body: text});
            notification.onclick = () => { window.focus(); notification.close(); };
        } catch (_) {
            explain("System notifications are unavailable in this browser. In-page completion status still works.");
        }
    }

    document.addEventListener("forge-generation-complete", event => {
        const count = Number(event.detail?.total);
        void notify(count > 0 ? "Generation finished: " + count + " gallery items." : "Generation finished.");
    });

    onAfterUiUpdate(function () {
        const button = gradioApp().getElementById("request_notifications");
        if (button && button !== notificationButton) {
            notificationButton = button;
            button.addEventListener("click", async () => {
                if (!secureNotifications()) {
                    explain("Browser notifications require HTTPS (or localhost) and browser support.");
                    return;
                }
                try {
                    const permission = await Notification.requestPermission();
                    explain(permission === "granted"
                        ? "Notification permission granted; background delivery depends on browser support."
                        : "Notification permission was not granted.");
                } catch (_) {
                    explain("System notifications are unavailable in this browser.");
                }
            }, true);
        }
        // Legacy extras/extension galleries lack task receipts. Do not count
        // native txt2img/img2img pages as new generations.
        const image = gradioApp().querySelector("#extras_results .thumbnail-item > img");
        const src = image?.src;
        if (!src || src === legacyHead) return;
        legacyHead = src;
        void notify("Image processing finished.");
    });
})();
