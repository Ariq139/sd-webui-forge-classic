// Dedicated Video tab: edit derived values locally, without a network
// round-trip per keystroke. The worker repeats validation on submission.
const forgeVideoGeometry = {wan: [5, 4], ltx2: [9, 8]};
let forgeVideoLengthBasis = "frames";

function forgeVideoLengthUpdate(raw, frames, duration, fps, basis) {
    try {
        const [arch] = JSON.parse(raw);
        const geometry = forgeVideoGeometry[arch];
        if (!geometry) throw new Error("Select a supported video preset.");
        if (!Number.isSafeInteger(fps) || fps < 1 || (arch === "ltx2" && fps > 60))
            throw new Error("FPS must be a positive integer (LTX: 1–60).");
        const requested = basis === "duration" ? duration * fps : frames;
        if (!Number.isFinite(requested) || requested <= 0 || requested > Number.MAX_SAFE_INTEGER)
            throw new Error("Enter a positive duration or frame count.");
        const [minimum, step] = geometry;
        const count = minimum + Math.max(0, Math.floor((requested - minimum) / step + 0.5)) * step;
        if (!Number.isSafeInteger(count)) throw new Error("Frame count cannot be represented exactly.");
        const seconds = count / fps;
        return [count, seconds, `${count} frames · ${seconds.toFixed(3)} s at ${fps} FPS. Frame alignment: ${minimum}+${step}n.`];
    } catch (error) {
        return [frames, duration, error.message || "Invalid video length."];
    }
}

function forgeVideoLengthInput(raw, frames, duration, fps, basis) {
    forgeVideoLengthBasis = basis;
    forgeWorkspaceField("video", "forge_video_basis", basis);
    const result = forgeVideoLengthUpdate(raw, frames, duration, fps, basis);
    return basis === "duration" ? [result[0], result[2]] : [result[1], result[2]];
}

function forgeVideoLengthCommit(raw, frames, duration, fps, basis) {
    forgeVideoLengthBasis = basis;
    forgeWorkspaceField("video", "forge_video_basis", basis);
    return forgeVideoLengthUpdate(raw, frames, duration, fps, basis);
}

// A click on Generate can arrive before the framework's blur callback
// delivers derived values. Read the actual editor values and last field.
document.addEventListener("input", event => {
    if (!event.isTrusted) return;
    const ids = event.composedPath().map(node => node?.id);
    if (ids.includes("forge_video_duration")) forgeVideoLengthBasis = "duration";
    else if (ids.includes("forge_video_frames") || ids.includes("forge_video_fps")) forgeVideoLengthBasis = "frames";
}, true);

function forgeVideoCanSubmit(args) {
    if (!forgeWorkspaceDraftReady("video") || forgeWorkspaceStore().isRevoked()) {
        // State inputs are server-owned; the config textbox carries the
        // no-submit marker through Gradio's actual Python input contract.
        args[1] = "forge-workspace-no-submit";
        return false;
    }
    return true;
}

function forgeVideoResumeArgs(args) {
    if (forgeVideoCanSubmit(args)) forgeWorkspaceField("video", "forge_video_progressive_job", args[2], true);
    return args;
}

function forgeVideoSubmitArgs(args, positions, workspacePositions) {
    if (!forgeVideoCanSubmit(args)) return args;
    const read = (id, fallback) => {
        const field = gradioApp().getElementById(id)?.querySelector("input");
        return field ? (field.value.trim() === "" ? null : Number(field.value)) : fallback;
    };
    args[positions.basis] = forgeVideoLengthBasis;
    for (const name of ["duration", "frames", "fps"])
        args[positions[name]] = read("forge_video_" + name, args[positions[name]]);
    if (workspacePositions) forgeWorkspaceSubmitted("video", workspacePositions, args);
    return args;
}
