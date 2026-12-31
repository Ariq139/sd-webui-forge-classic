"""Gradio wildcard browser; file operations are local and outside generation."""

import json

import gradio as gr

from forge_wildcard_library import ExpansionError, WildcardLibrary


def build_wildcard_editor(root, elem_id):
    library = WildcardLibrary(root)
    with gr.Accordion("Wildcard library", open=False):
        gr.Markdown("Browse, create, edit and remove UTF-8 wildcard files, including nested folders. Load a file before editing or removing it; Refresh only updates the list.")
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
            remove = gr.Button("Remove wildcard", size="sm")
        with gr.Accordion("Create wildcard", open=False):
            new_name = gr.Textbox(label="New wildcard name", placeholder="folder/name",
                                  info=".txt is optional; missing folders are created.",
                                  elem_id=elem_id("wildcard_new_name"))
            new_contents = gr.Textbox(label="Initial entries (one per line)", lines=5, max_lines=16,
                                      elem_id=elem_id("wildcard_new_contents"))
            create = gr.Button("Create wildcard", variant="primary")
            gr.Markdown("Creating a file loads it into the editor, replacing any unsaved editor text. Existing files are never overwritten.")
        status = gr.Textbox(label="Wildcard editor status", interactive=False,
                            value="Choose an existing wildcard file, then Load / reload.")
        snapshot = gr.State(None)

        def refresh_files(selected):
            names = library.names()
            return gr.update(choices=names, value=selected if selected in names else None), (
                f"{len(names)} wildcard file(s). Select a file and load it."
                if names else "No wildcard files found. Open Create wildcard to add one."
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

        def create_file(name, text):
            try:
                name, text, revision = library.create(name, text)
            except ExpansionError as exc:
                return (*(gr.skip() for _ in range(6)), str(exc))
            return (gr.update(choices=library.names(), value=name), f"__{name}__", text,
                    (name, revision), "", "", f"Created {name}.")

        def remove_file(name, loaded):
            if not name:
                return (*(gr.skip() for _ in range(4)), "Removal cancelled.")
            if not loaded or name != loaded[0]:
                return (*(gr.skip() for _ in range(4)), "Load the selected wildcard before removing it.")
            try:
                library.remove(name, loaded[1])
            except ExpansionError as exc:
                return (*(gr.skip() for _ in range(4)), str(exc))
            return gr.update(choices=library.names(), value=None), "", "", None, f"Removed {name}."

        events = dict(queue=False, api_name=False, show_progress="hidden")
        refresh.click(refresh_files, inputs=[selection], outputs=[selection, status], **events)
        load.click(load_file, inputs=[selection], outputs=[reference, contents, snapshot, status], **events)
        # Read the live textarea, including the last keystroke before Save.
        save.click(save_file, inputs=[selection, contents, snapshot], outputs=[snapshot, status],
                   js=f"(name, text, snapshot) => [name, forgeWildcardEditorText({json.dumps(contents.elem_id)}, text), snapshot]",
                   **events)
        create.click(create_file, inputs=[new_name, new_contents],
                     outputs=[selection, reference, contents, snapshot, new_name, new_contents, status],
                     js=f"(name, text) => [forgeWildcardEditorText({json.dumps(new_name.elem_id)}, name), "
                        f"forgeWildcardEditorText({json.dumps(new_contents.elem_id)}, text)]",
                     **events)
        remove.click(remove_file, inputs=[selection, snapshot],
                     outputs=[selection, reference, contents, snapshot, status],
                     js="(name, snapshot) => [name && confirm('Permanently remove wildcard ' + name + '? Unsaved edits will be lost.') ? name : '', snapshot]",
                     **events)
        for button, field in ((copy_reference, reference), (copy_contents, contents)):
            button.click(fn=None, inputs=[], outputs=[status],
                         js=f"() => forgeWildcardCopy({json.dumps(field.elem_id)})", **events)
