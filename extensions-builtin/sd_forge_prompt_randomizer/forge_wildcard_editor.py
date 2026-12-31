"""Gradio wildcard browser; file operations are local and outside generation."""

import json

import gradio as gr

from forge_wildcard_library import ExpansionError, WildcardLibrary


def build_wildcard_editor(root, elem_id):
    library = WildcardLibrary(root)
    with gr.Accordion("Wildcard library", open=False):
        gr.Markdown("Browse existing UTF-8 wildcard files, including nested folders. Load a file before editing; Refresh only updates the list.")
        with gr.Row():
            selection = gr.Dropdown(label="Wildcard file", choices=library.names(), value=None,
                                    elem_id=elem_id("wildcard_file"), interactive=True)
            refresh = gr.Button("Refresh", size="sm")
            load = gr.Button("Load / reload", size="sm")
        reference = gr.Textbox(label="Loaded wildcard reference", interactive=False,
                               elem_id=elem_id("wildcard_reference"))
        contents = gr.Textbox(label="File contents (one entry per line)", lines=10, max_lines=24,
                              elem_id=elem_id("wildcard_contents"), interactive=True)
        with gr.Row():
            copy_reference = gr.Button("Copy reference", size="sm")
            copy_contents = gr.Button("Copy contents", size="sm")
            save = gr.Button("Save wildcard", variant="primary")
        status = gr.Textbox(label="Wildcard editor status", interactive=False,
                            value="Choose an existing wildcard file, then Load / reload.")
        snapshot = gr.State(None)

        def refresh_files(selected):
            names = library.names()
            return gr.update(choices=names, value=selected if selected in names else None), (
                f"{len(names)} wildcard file(s). Select a file and load it."
                if names else "No wildcard files found. Add .txt files to the data directory's wildcards/ folder and refresh."
            )

        def load_file(name):
            try:
                text, revision = library.read(name)
            except ExpansionError as exc:
                return gr.skip(), gr.skip(), gr.skip(), str(exc)
            return f"__{name}__", text, (name, revision), f"Loaded {name}."

        def save_file(name, text, loaded):
            if not loaded or name != loaded[0]:
                return gr.skip(), "Load the selected wildcard before saving."
            try:
                revision, changed = library.save(name, text, loaded[1])
            except ExpansionError as exc:
                return gr.skip(), str(exc)
            return (name, revision), f"Saved {name}." if changed else "No changes to save."

        events = dict(queue=False, api_name=False, show_progress="hidden")
        refresh.click(refresh_files, inputs=[selection], outputs=[selection, status], **events)
        load.click(load_file, inputs=[selection], outputs=[reference, contents, snapshot, status], **events)
        # Read the live textarea, including the last keystroke before Save.
        save.click(save_file, inputs=[selection, contents, snapshot], outputs=[snapshot, status],
                   js=f"(name, text, snapshot) => [name, forgeWildcardEditorText({json.dumps(contents.elem_id)}, text), snapshot]",
                   **events)
        for button, field in ((copy_reference, reference), (copy_contents, contents)):
            button.click(fn=None, inputs=[], outputs=[status],
                         js=f"() => forgeWildcardCopy({json.dumps(field.elem_id)})", **events)
