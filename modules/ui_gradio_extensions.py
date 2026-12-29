import json
import os

import gradio as gr
import gradio.processing_utils

from modules import localization, scripts, shared, util
from modules.paths import data_path, script_path


_assets_head = ""
_assets_css_paths = []
_assets_css = ""
_assets_js = ""


def _install_gradio_dropdown_compatibility():
    """Keep Gradio 4's unset Dropdown values valid under Gradio 5."""

    original_preprocess = gr.Dropdown.preprocess
    if getattr(original_preprocess, "_sd_webui_empty_multiselect_compat", False):
        return

    def preprocess(self, payload):
        if not self.multiselect and payload in (None, ""):
            return None

        # Some Gradio 5 browser payloads serialize an unset legacy value as
        # the literal string "None". Only normalize it when the component
        # does not offer "None" as a real choice.
        if not self.multiselect and payload == "None":
            choice_values = [value for _, value in self.choices]
            if payload not in choice_values:
                return None

        if self.multiselect and payload == "":
            payload = []

        return original_preprocess(self, payload)

    preprocess._sd_webui_empty_multiselect_compat = True
    gr.Dropdown.preprocess = preprocess


_install_gradio_dropdown_compatibility()


def webpath(fn):
    api_prefix = getattr(gradio.processing_utils, "API_PREFIX", "")
    return f"{api_prefix}/file={util.truncate_path(fn)}?{os.path.getmtime(fn)}"


def javascript_js():
    """Load legacy scripts in order after Gradio 5 hydrates the page."""

    sources = []
    script_js = os.path.join(script_path, "script.js")
    sources.append(script_js)
    for script in scripts.list_scripts("javascript", ".js"):
        sources.append(script.path)

    for script in scripts.list_scripts("javascript", ".mjs"):
        sources.append(script.path)

    source_urls = [
        {"src": webpath(source_path), "module": source_path.endswith(".mjs")}
        for source_path in sources
    ]
    localization_js = localization.localization_js(shared.opts.localization).replace("</", "<\\/")
    scripts_json = json.dumps(source_urls).replace("</", "<\\/")
    theme_js = f'set_theme({json.dumps(shared.cmd_opts.theme)});' if shared.cmd_opts.theme else ""

    return f'''async function() {{
    {localization_js};
    const scripts = {scripts_json};
    const preloads = new Map();
    function preloadFollowing(index) {{
        // Fetch a few classic scripts ahead, but execute in the exact
        // original order, including extensions and individual retries.
        for (let next = index + 1; next < Math.min(scripts.length, index + 5); next++) {{
            const item = scripts[next];
            if (item.module || preloads.has(next)) continue;
            const link = document.createElement("link");
            if (!link.relList?.supports?.("preload")) return;
            link.rel = "preload";
            link.as = "script";
            link.href = item.src;
            preloads.set(next, link);
            document.head.appendChild(link);
        }}
    }}
    try {{
        const failed = [];
        for (const [index, item] of scripts.entries()) {{
            try {{ preloadFollowing(index); }} catch (_) {{
                // Preloading is optional; normal script loading is authoritative.
            }}
            const load = () => new Promise(resolve => {{
                const script = document.createElement("script");
                script.type = item.module ? "module" : "text/javascript";
                script.src = item.src;
                script.onload = () => resolve(true);
                script.onerror = () => {{ script.remove(); resolve(false); }};
                document.head.appendChild(script);
            }});
            // A failed download must not suppress unrelated built-in scripts.
            // Retry only load failures; never execute a successfully loaded
            // script twice in the same document.
            if (!await load() && !await load()) {{
                failed.push(item.src);
                console.error("Forge script download failed:", item.src);
            }}
            preloads.get(index)?.remove();
            preloads.delete(index);
        }}
        if (failed.length) {{
            const notice = document.createElement("div");
            notice.setAttribute("role", "alert");
            notice.style.cssText = "padding:8px;background:var(--background-fill-primary, white);color:var(--body-text-color, black);position:relative;z-index:1000";
            notice.textContent = "Forge could not load " + failed.length + " UI script(s). Some features may be unavailable. ";
            const retry = document.createElement("button");
            retry.textContent = "Reload UI";
            retry.onclick = () => location.reload();
            notice.append(retry);
            document.body.prepend(notice);
        }}
        {theme_js}
    }} finally {{
        for (const link of preloads.values()) link.remove();
        window.dispatchEvent(new Event("forge-scripts-ready"));
    }}
}}'''


def css_paths():
    paths = list(scripts.list_files_with_name("style.css"))
    user_css = os.path.join(data_path, "user.css")
    if os.path.exists(user_css):
        paths.append(user_css)

    return paths


def css_text():
    """Return CSS that cannot be represented as a Gradio css path."""

    from modules.shared_gradio_themes import resolve_var

    light = resolve_var("background_fill_primary")
    dark = resolve_var("background_fill_primary_dark")
    # Style html as well as body so dark mode covers overscroll.
    return (
        f"html, body {{ background-color: {light} !important; }} "
        f"body.dark {{ background-color: {dark} !important; }} "
        f"html.dark, html:has(.dark) {{ background-color: {dark} !important; }} "
        f"@media (prefers-color-scheme: dark) {{ html, body {{ background-color: {dark} !important; }} }}"
    )


def _path_list(value):
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [value]
    return list(value)


def _blocks_init(self, *args, **kwargs):
    if _assets_head:
        existing_head = kwargs.get("head")
        kwargs["head"] = f"{_assets_head}\n{existing_head or ''}"

    if _assets_css_paths:
        kwargs["css_paths"] = [*_assets_css_paths, *_path_list(kwargs.get("css_paths"))]

    if _assets_css:
        existing_css = kwargs.get("css") or ""
        kwargs["css"] = f"{_assets_css}\n{existing_css}"

    if _assets_js:
        kwargs["js"] = _assets_js

    return _blocks_init_original(self, *args, **kwargs)


_blocks_init_original = gr.Blocks.__init__
if not getattr(gr.Blocks, "_sd_webui_assets_patched", False):
    gr.Blocks.__init__ = _blocks_init
    gr.Blocks._sd_webui_assets_patched = True



def reload_javascript():
    global _assets_head, _assets_css_paths, _assets_css, _assets_js

    _assets_head = '<meta name="referrer" content="no-referrer"/>'
    _assets_css_paths = css_paths()
    _assets_css = css_text()
    _assets_js = javascript_js()
