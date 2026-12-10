"""Read-once native safetensors detection and diffusers-format fallback."""


def detect_checkpoint_once(path, load_file, convert, preprocess, guess, remap, phase):
    with phase("checkpoint/read"):
        state, metadata = load_file(path, return_metadata=True)
    with phase("checkpoint/quantization metadata"):
        state, metadata = convert(state, metadata)
    with phase("checkpoint/architecture"):
        native = preprocess(state)
        try:
            config = guess(native)
        except ModuleNotFoundError:
            # Native detection reads names/shapes. Drop the prefixed dictionary
            # before remapping the same converted, original-key tensors.
            del native
        else:
            return native, metadata, config
    with phase("checkpoint/diffusers conversion"):
        state = remap(state, "")
        if state is None:
            raise ModuleNotFoundError("Failed to recognize model...")
        state = preprocess(state)
        return state, metadata, guess(state)
