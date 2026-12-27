// code related to showing and updating progressbar shown as the image is being made

// Retained as compatibility hooks for extensions.
function rememberGallerySelection() { }

function getGallerySelectedIndex() { }

function request(url, data, handler, errorHandler, timeout = 0) {
    let xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.timeout = timeout;
    let settled = false;
    xhr.onerror = xhr.ontimeout = xhr.onabort = () => {
        if (!settled) {
            settled = true;
            errorHandler();
        }
    };
    xhr.onreadystatechange = function () {
        if (xhr.readyState === 4 && !settled) {
            settled = true;
            if (xhr.status === 200) {
                try {
                    let js = JSON.parse(xhr.responseText);
                    handler(js);
                } catch (error) {
                    console.error(error);
                    errorHandler();
                }
            } else {
                errorHandler();
            }
        }
    };
    let js = JSON.stringify(data);
    xhr.send(js);
    return xhr;
}

function pad2(x) {
    return x < 10 ? "0" + x : x;
}

function formatTime(secs) {
    if (secs > 3600) {
        return (
            pad2(Math.floor(secs / 60 / 60)) + ":" + pad2(Math.floor(secs / 60) % 60) + ":" + pad2(Math.floor(secs) % 60)
        );
    } else if (secs > 60) {
        return pad2(Math.floor(secs / 60)) + ":" + pad2(Math.floor(secs) % 60);
    } else {
        return Math.floor(secs) + "s";
    }
}

let originalAppTitle = document.title && document.title !== "undefined" ? document.title : "Stable Diffusion";

onUiLoaded(function () {
    if (document.title && document.title !== "undefined") {
        originalAppTitle = document.title;
    }
});

function progressTitleEnabled() {
    return getUIOption("show_progress_in_title", true) !== false;
}

function setTitle(progress) {
    let title = originalAppTitle || "Stable Diffusion";

    if (progressTitleEnabled() && progress) {
        title = "[" + progress.trim() + "] " + title;
    }

    if (document.title != title) {
        document.title = title;
    }
}

function randomId() {
    return (
        "task(" +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        ")"
    );
}

// Built-in token counters defer work while this browser has outstanding jobs.
const forgeProgressRequests = new Set();

// starts sending progress requests to "/internal/progress" uri, creating progressbar above progressbarContainer element and
// preview inside gallery element. Cleans up all created stuff when the task is over and calls atEnd.
// calls onProgress every time there is a progress update
function requestProgress(id_task, progressbarContainer, gallery, atEnd, onProgress, inactivityTimeout = 40, recovery = null) {
    const progressOwner = {};
    let dateStart = new Date();
    let wasEverActive = false;
    let parentProgressbar = progressbarContainer.parentNode;
    let wakeLock = null;
    let wakeLockPending = false;
    let failures = 0;
    let progressTimer = null, previewTimer = null;
    let progressRequest = null, previewRequest = null;
    const mobile = !!recovery && forgeMobileToken(recovery.token);
    let binaryPreview = !!recovery;
    let mobileFrame = -1, previewURL = null, decodingImage = null, previewFailures = 0;
    let mobileActive = false;
    let recoveryServer = recovery?.serverInstance || null;

    function mobilePolicy() {
        const connection = navigator.connection;
        const slow = connection?.saveData || ["slow-2g", "2g", "3g"].includes(connection?.effectiveType);
        return {side: slow ? 384 : Math.min(window.innerWidth || 512, 512) <= 384 ? 384 : 512,
            delay: slow ? 3000 : 1200};
    }

    function progressDelay(active) {
        const configured = Number(getUIOption("live_preview_refresh_period", 500)) || 500;
        if (document.hidden) return Math.max(configured, 2000);
        return mobile ? Math.max(configured, active ? 1000 : 2000) : configured;
    }

    if (gallery && gallery.classList.contains("hidden")) gallery = gallery.parentElement.querySelector(".gradio-video");

    let requestWakeLock = async function () {
        if (!divProgress || document.visibilityState === "hidden" || !navigator.wakeLock
                || !getUIOption("prevent_screen_sleep_during_generation", true) || wakeLock || wakeLockPending) return;
        wakeLockPending = true;
        try {
            const lock = await navigator.wakeLock.request("screen");
            if (!divProgress || document.visibilityState === "hidden") await lock.release();
            else {
                wakeLock = lock;
                lock.addEventListener("release", () => { if (wakeLock === lock) wakeLock = null; });
            }
        } catch (_) {
            // Unsupported or backgrounded mobile clients need no wake lock.
        } finally {
            wakeLockPending = false;
        }
    };

    let releaseWakeLock = async function () {
        if (!wakeLock) return;
        const lock = wakeLock;
        wakeLock = null;
        try {
            await lock.release();
        } catch (err) {
            console.error("Wake Lock release failed", err);
        }
    };

    let divProgress = document.createElement("div");
    divProgress.className = "forge-generation-progress";
    divProgress.hidden = !getUIOption("show_progressbar", true);
    function makeTrack(label) {
        const row = document.createElement("div");
        row.className = "forge-progress-row";
        const track = document.createElement("div");
        track.className = "progressDiv forge-progress-track";
        track.setAttribute("role", "progressbar");
        track.setAttribute("aria-label", label);
        track.setAttribute("aria-valuemin", "0");
        track.setAttribute("aria-valuemax", "100");
        const fill = document.createElement("div"), text = document.createElement("span");
        fill.className = "progress forge-progress-fill";
        text.className = "forge-progress-label";
        text.textContent = label;
        track.append(fill, text);
        row.append(track);
        divProgress.append(row);
        return {row, track, fill, text};
    }
    const batchBar = makeTrack("Current batch");
    const overallBar = makeTrack("Overall progress");
    const batchTask = !!recovery || ["txt2img_gallery_container", "img2img_gallery_container"].includes(progressbarContainer.id);
    batchBar.row.hidden = !batchTask || !getUIOption("forge_show_sampling_progress", true);
    parentProgressbar.insertBefore(divProgress, progressbarContainer);

    function paint(bar, value, label) {
        const known = Number.isFinite(value);
        const percent = known ? Math.max(0, Math.min(1, value)) * 100 : 0;
        const transition = percent === 0 ? "none" : "";
        if (bar.fill.style.transition !== transition) bar.fill.style.transition = transition;
        const width = percent + "%";
        if (bar.fill.style.width !== width) bar.fill.style.width = width;
        if (known) {
            const value = percent.toFixed(0);
            if (bar.track.getAttribute("aria-valuenow") !== value) bar.track.setAttribute("aria-valuenow", value);
        } else if (bar.track.hasAttribute("aria-valuenow")) bar.track.removeAttribute("aria-valuenow");
        const text = label + (known ? " · " + percent.toFixed(0) + "%" : "");
        if (bar.text.textContent !== text) {
            bar.text.textContent = text;
            bar.track.title = text;
        }
        if (bar.track.getAttribute("aria-valuetext") !== text) bar.track.setAttribute("aria-valuetext", text);
    }

    function updateBars(res) {
        const hidden = !getUIOption("show_progressbar", true);
        const batchHidden = !getUIOption("forge_show_sampling_progress", true) ||
            !(batchTask || res.batch_no > 0 || res.sampling_active);
        if (divProgress.hidden !== hidden) divProgress.hidden = hidden;
        if (batchBar.row.hidden !== batchHidden) batchBar.row.hidden = batchHidden;
        const elapsed = Number.isFinite(res.elapsed) ? " · " + formatTime(res.elapsed) : "";
        const batch = res.batch_no > 0 ? " " + res.batch_no + (res.batch_count > 0 ? "/" + res.batch_count : "") : "";
        const step = res.sampling_active && res.sampling_steps > 0
            ? " · Step " + res.sampling_step + "/" + res.sampling_steps : "";
        const count = res.completed_gallery ? " · " + res.completed_gallery.completed + " images completed" : "";
        const phase = res.active && !res.sampling_active ? " · Preparing/processing" : "";
        const current = Number.isFinite(res.batch_progress) ? res.batch_progress
            : res.sampling_active && res.sampling_steps > 0 ? res.sampling_step / res.sampling_steps : null;
        paint(batchBar, res.active ? current : null, "Batch" + batch + step + phase);
        const eta = Number.isFinite(res.eta) && res.eta > 0 ? " · ETA " + formatTime(res.eta) : "";
        const status = !res.active ? (res.textinfo || "Waiting") : res.infinite ? "Overall · Infinite" + count + elapsed
            : "Overall" + count + eta + elapsed;
        paint(overallBar, res.active && !res.infinite && Number.isFinite(res.progress) ? res.progress : null, status);
    }

    let livePreview = null;

    let removeProgressBar = function (notify = true, response = null) {
        if (!divProgress) return;
        releaseWakeLock();
        setTitle("");
        divProgress.remove();
        if (livePreview) livePreview.remove();
        if (decodingImage) {
            decodingImage.onload = decodingImage.onerror = null;
            decodingImage.removeAttribute("src");
            decodingImage = null;
        }
        if (previewURL) URL.revokeObjectURL(previewURL);
        previewURL = null;
        divProgress = null;
        clearTimeout(progressTimer);
        clearTimeout(previewTimer);
        if (recovery) {
            document.removeEventListener("visibilitychange", resumeMobilePreview);
            window.removeEventListener("pageshow", resumeMobilePreview);
            window.removeEventListener("focus", resumeMobilePreview);
            window.removeEventListener("online", resumeMobilePreview);
            window.removeEventListener("offline", resumeMobilePreview);
        }
        if (progressRequest && progressRequest.readyState !== 4) progressRequest.abort();
        if (previewRequest && previewRequest.readyState !== 4) previewRequest.abort();
        forgeProgressRequests.delete(progressOwner);
        try {
            if (notify) atEnd(response);
        } finally {
            if (!forgeProgressRequests.size) window.dispatchEvent(new Event("forge-progress-idle"));
        }
    };

    let funProgress = function (id_task) {
        if (!divProgress) return;
        requestWakeLock();
        progressRequest = request(
            "./internal/progress",
            { id_task: id_task, live_preview: false, ...(recovery ? {recovery_token: recovery.token, recovery_tab: recovery.tab} : {}) },
            function (res) {
                if (!divProgress) return;
                failures = 0;
                // Only a successful authoritative response can prove that a
                // remembered task is absent. Network errors never do.
                if (recovery && forgeRestartedTaskMissing(recoveryServer, res)) {
                    removeProgressBar(true, res);
                    return;
                }
                if (recovery && forgeKnownRecoveryServer(res)) recoveryServer = res.server_instance;
                if (recovery ? ["ready", "partial", "unavailable"].includes(res.result_status) : res.completed) {
                    removeProgressBar(true, res);
                    return;
                }

                let progressText = "";

                if (res.progress > 0 && !res.infinite) {
                    progressText = ((res.progress || 0) * 100.0).toFixed(0) + "%";
                }

                if (res.eta) {
                    progressText += " ETA: " + formatTime(res.eta);
                }

                setTitle(progressText || "Generating");

                if (res.textinfo && res.textinfo.indexOf("\n") == -1) {
                    progressText = res.textinfo + " " + progressText;
                }

                updateBars(res);

                let elapsedFromStart = (new Date() - dateStart) / 1000;

                if (res.active) wasEverActive = true;
                mobileActive = res.active;

                if (!recovery && !res.active && wasEverActive) {
                    removeProgressBar();
                    return;
                }

                if (elapsedFromStart > inactivityTimeout && !res.queued && !res.active && res.result_status !== "pending") {
                    removeProgressBar(true, res);
                    return;
                }

                if (onProgress) {
                    onProgress(res);
                }

                progressTimer = setTimeout(() => {
                    funProgress(id_task, res.id_live_preview);
                }, progressDelay(res.active));
            },
            function () {
                if (!divProgress) return;
                if (recovery && ++failures <= 5) {
                    progressTimer = setTimeout(() => funProgress(id_task), Math.min(8000, 500 * 2 ** failures));
                } else removeProgressBar();
            },
            recovery ? 15000 : 0,
        );
    };

    function resumeMobilePreview() {
        if (!divProgress || !binaryPreview || !gallery) return;
        clearTimeout(previewTimer);
        previewTimer = null;
        if (document.hidden || navigator.onLine === false) {
            previewRequest?.abort();
            return;
        }
        // A suspended browser may never run the old timer. Restart only
        // if no preview request is in flight; its finally block reschedules.
        previewFailures = 0;
        if (!previewRequest) pollMobilePreview();
    }

    async function pollMobilePreview() {
        if (!divProgress || document.hidden || navigator.onLine === false || previewRequest) return;
        const policy = mobile ? mobilePolicy() : {delay: progressDelay(true)};
        const schedule = delay => {
            if (divProgress && !document.hidden && navigator.onLine !== false) {
                clearTimeout(previewTimer);
                previewTimer = setTimeout(pollMobilePreview, delay);
            }
        };
        if (!mobileActive || !getUIOption("live_previews_enable", true) || !gallery?.isConnected) {
            schedule(2000);
            return;
        }
        const controller = new AbortController();
        previewRequest = controller;
        const timeout = setTimeout(() => controller.abort(), 15000);
        let url = null;
        try {
            const res = await fetch(mobile ? "./internal/mobile-preview" : "./internal/preview", {
                method: "POST", credentials: "same-origin", cache: "no-store",
                headers: {"Content-Type": "application/json"}, signal: controller.signal,
                body: JSON.stringify({recovery_token: recovery.token, recovery_tab: recovery.tab,
                    id_live_preview: mobileFrame, ...(mobile ? {side: policy.side} : {})})
            });
            if (!divProgress) return;
            if (res.status === 204) {
                previewFailures = 0;
                return;
            }
            if (!mobile && (res.status === 404 || res.status === 405)) {
                // Older compatible servers can keep the original JSON route.
                binaryPreview = false;
                return;
            }
            if (!res.ok) throw new Error("Preview request failed: " + res.status);
            const frame = Number(res.headers.get("X-Forge-Preview-Id"));
            if (!Number.isSafeInteger(frame) || frame <= mobileFrame) return;
            const blob = await res.blob();
            if (!divProgress || controller.signal.aborted) return;
            url = URL.createObjectURL(blob);
            const img = new Image();
            decodingImage = img;
            img.src = url;
            await Promise.race([img.decode(), new Promise((_, reject) => {
                controller.signal.addEventListener("abort", () => reject(new Error("Preview cancelled")), {once: true});
            })]);
            if (!divProgress || controller.signal.aborted || !gallery?.isConnected) return;
            if (!livePreview) {
                livePreview = document.createElement("div");
                livePreview.className = "livePreview";
                gallery.insertBefore(livePreview, gallery.firstElementChild);
            }
            livePreview.replaceChildren(img);
            if (previewURL) URL.revokeObjectURL(previewURL);
            previewURL = url;
            url = null;
            mobileFrame = frame;
            previewFailures = 0;
        } catch (_) {
            if (!controller.signal.aborted || (!document.hidden && navigator.onLine !== false))
                previewFailures = Math.min(previewFailures + 1, 4);
        } finally {
            clearTimeout(timeout);
            if (url) URL.revokeObjectURL(url);
            decodingImage = null;
            if (previewRequest === controller) previewRequest = null;
            if (binaryPreview) {
                schedule(Math.min(12000, Math.max(policy.delay, progressDelay(true)) * 2 ** previewFailures));
            } else if (divProgress) {
                previewTimer = setTimeout(() => funLivePreview(id_task, mobileFrame), progressDelay(true));
            }
        }
    }

    let newestPreview = -1;
    let funLivePreview = function (id_task, id_live_preview) {
        if (!divProgress) return;
        // The independent status request is authoritative. A queued job
        // or disabled preview does not need a second network request.
        if (!mobileActive || !getUIOption("live_previews_enable", true) || !gallery?.isConnected) {
            previewTimer = setTimeout(() => funLivePreview(id_task, id_live_preview), Math.max(1000, progressDelay(false)));
            return;
        }
        previewRequest = request(
            "./internal/progress",
            { id_task: id_task, id_live_preview: id_live_preview, ...(recovery ? {recovery_token: recovery.token, recovery_tab: recovery.tab} : {}) },
            function (res) {
                previewRequest = null;
                if (!divProgress) {
                    return;
                }

                if (res.live_preview && gallery && res.id_live_preview > newestPreview) {
                    const frame = res.id_live_preview;
                    newestPreview = frame;
                    let img = new Image();
                    img.onload = function () {
                        if (!divProgress || !gallery.isConnected || frame !== newestPreview) return;
                        if (!livePreview) {
                            livePreview = document.createElement("div");
                            livePreview.className = "livePreview";
                            gallery.insertBefore(livePreview, gallery.firstElementChild);
                        }

                        livePreview.appendChild(img);
                        if (livePreview.childElementCount > 2) {
                            livePreview.removeChild(livePreview.firstElementChild);
                        }
                    };
                    img.src = res.live_preview;
                }

                previewTimer = setTimeout(() => {
                    funLivePreview(id_task, res.id_live_preview);
                }, getUIOption("live_preview_refresh_period", 500) || 500);
            },
            function () {
                previewRequest = null;
                if (!divProgress) return;
                // Preview transport is optional; it must not terminate the
                // authoritative generation-status poll.
                if (recovery) previewTimer = setTimeout(() => funLivePreview(id_task, id_live_preview), 2000);
                else removeProgressBar();
            },
            recovery ? 15000 : 0,
        );
    };

    forgeProgressRequests.add(progressOwner);
    setTitle("Generating");
    funProgress(id_task, 0);

    if (gallery) {
        if (binaryPreview) {
            document.addEventListener("visibilitychange", resumeMobilePreview);
            window.addEventListener("pageshow", resumeMobilePreview);
            window.addEventListener("focus", resumeMobilePreview);
            window.addEventListener("online", resumeMobilePreview);
            window.addEventListener("offline", resumeMobilePreview);
            pollMobilePreview();
        } else funLivePreview(id_task, 0);
    }
    return () => removeProgressBar(false);
}
