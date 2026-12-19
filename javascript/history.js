(function () {
    const editTimers = {};
    const attached = new WeakSet();

    const delay = 600;
    const limit = 16;

    class TextboxHistory {
        /** @param {string} id */
        constructor(id, textarea) {
            /** @type {HTMLTextAreaElement} */
            this.textarea = textarea;
            /** @type {string[]} */
            this.undoStack = [];
            /** @type {string[]} */
            this.redoStack = [];

            this.#snapshot();

            this.textarea.addEventListener("keydown", (e) => {
                const prev = editTimers[id];

                const key = e.key.toLowerCase();
                if ((e.ctrlKey || e.metaKey) && (key === "z" || key === "y")) {
                    e.preventDefault();
                    if (prev) clearTimeout(prev);
                    if (key === "y" || e.shiftKey) this.#redo();
                    else this.#undo();
                    return false;
                }

                if (["Control", "Meta", "Shift", "Alt"].includes(e.key)) return true;

                if (prev) clearTimeout(prev);
                editTimers[id] = setTimeout(() => this.#snapshot(), delay);
            });
        }

        #undo() {
            this.#snapshot(false);

            if (this.undoStack.length < 2) return;

            const current = this.undoStack.pop();
            this.redoStack.push(current);

            const prev = this.undoStack.at(-1);
            this.textarea.value = prev;
            updateInput(this.textarea);
        }

        #redo() {
            if (this.redoStack.length < 1) return;

            const current = this.textarea.value;
            this.undoStack.push(current);

            const prev = this.redoStack.pop();
            this.textarea.value = prev;
            updateInput(this.textarea);
        }

        #snapshot(reset = true) {
            const current = this.textarea.value;
            if (current === this.undoStack.at(-1)) return;

            this.undoStack.push(current);
            if (this.undoStack.length > limit) this.undoStack.shift();
            if (reset) this.redoStack.length = 0;
        }
    }

    function setup() {
        const IDs = [
            "txt2img_prompt",
            "txt2img_neg_prompt",
            "img2img_prompt",
            "img2img_neg_prompt",
            "hires_prompt",
            "hires_neg_prompt",
        ];

        for (const id of IDs) {
            const selector = `#${id} textarea`;
            const textarea = gradioApp().querySelector(selector) || document.querySelector(selector);
            if (!textarea || attached.has(textarea)) continue;
            attached.add(textarea);
            new TextboxHistory(id, textarea);
        }
    }

    onOptionsAvailable(() => { if (opts.undo_redo) setup(); });
    onAfterUiUpdate(() => { if (getUIOption("undo_redo", false)) setup(); });
})();
