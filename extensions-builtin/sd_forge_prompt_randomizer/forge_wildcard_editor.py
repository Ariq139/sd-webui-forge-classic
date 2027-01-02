"""Gradio wildcard browser; file operations are local and outside generation."""

import json

import gradio as gr

from forge_wildcard_library import ExpansionError, WildcardLibrary
from modules.ui_components import FormRow, ToolButton


def build_wildcard_editor(root, elem_id):
    library = WildcardLibrary(root)
    with gr.Accordion("Wildcard library", open=False, elem_classes=["forge-wildcard-library"]):
        with FormRow(variant="compact"):
            selection = gr.Dropdown(label="Wildcard file", choices=library.names(), value=None,
                                    elem_id=elem_id("wildcard_file"), interactive=True)
            refresh = ToolButton(value="\U0001f504", tooltip="Refresh file list")
            load = gr.Button("Load", size="sm", tooltip="Load or reload the selected file")
        with FormRow(variant="compact"):
            reference = gr.Textbox(label="Loaded reference", interactive=False,
                                   elem_id=elem_id("wildcard_reference"))
            copy_reference = ToolButton(value="\U0001f4cb", tooltip="Copy wildcard reference")
        contents = gr.Textbox(label="Entries (one per line)", lines=8, max_lines=20,
                              elem_id=elem_id("wildcard_contents"), interactive=True,
                              elem_classes=["forge-wildcard-text"])
        with gr.Row(elem_classes=["forge-workflow-actions"]):
            save = gr.Button("Save", variant="primary", size="sm", tooltip="Save changes to the loaded wildcard")
            copy_contents = gr.Button("Copy entries", size="sm")
            remove = gr.Button("Remove", size="sm", tooltip="Permanently remove the loaded wildcard")
        status = gr.Textbox(label="Editor status", interactive=False,
                            value="Select and load a wildcard to edit.", elem_classes=["forge-wildcard-status"])
        with gr.Accordion("Create wildcard", open=False):
            new_name = gr.Textbox(label="Name", placeholder="folder/name",
                                  info=".txt is optional; nested folders are created.",
                                  elem_id=elem_id("wildcard_new_name"))
            new_contents = gr.Textbox(label="Initial entries", lines=4, max_lines=12,
                                      elem_id=elem_id("wildcard_new_contents"),
                                      elem_classes=["forge-wildcard-text"])
            create = gr.Button("Create", variant="primary", size="sm", tooltip="Create and load a new wildcard")
            gr.Markdown("Creating or reloading a file replaces unsaved editor text. Existing files are never overwritten.",
                        elem_classes=["forge-randomizer-note"])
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
