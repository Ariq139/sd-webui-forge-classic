// Read the current editor rather than a possibly delayed Gradio value.
function forgeWildcardEditorField(id) {
    return gradioApp().getElementById(id)?.querySelector("textarea, input");
}

function forgeWildcardEditorText(id, fallback) {
    return forgeWildcardEditorField(id)?.value ?? fallback;
}

async function forgeWildcardCopy(id) {
    const field = forgeWildcardEditorField(id);
    if (!field || !field.value) return ["Nothing to copy."];
    const value = field.value;
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(value);
            return ["Copied to clipboard."];
        }
    } catch (_) {
        // HTTP LAN sessions may not expose the modern clipboard API.
    }
    const previous = document.activeElement;
    const scratch = document.createElement("textarea");
    scratch.value = value;
    scratch.style.position = "fixed";
    scratch.style.left = "-9999px";
    document.body.appendChild(scratch);
    let copied = false;
    try {
        scratch.select();
        copied = document.execCommand("copy");
    } catch (_) {
        // Leave manual copying available if the browser denies access.
    } finally {
        scratch.remove();
        previous?.focus();
    }
    if (copied) return ["Copied to clipboard."];
    field.focus();
    field.select();
    return ["Clipboard unavailable. Text selected; use Ctrl/Cmd+C."];
}
