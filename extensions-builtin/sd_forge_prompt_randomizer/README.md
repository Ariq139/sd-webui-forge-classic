# Prompt Randomizer Integrated

A built-in, opt-in local prompt expander for Forge Neo's standard txt2img and img2img image-processing paths. No separate extension, Python package, network request, or GPU allocation is needed for expansion.

## Usage

Open **Prompt Randomizer Integrated** below the generation controls to enable it. Enter templates in the normal positive, negative, or explicit Hires.fix prompt fields. Styles containing templates are supported as well.

Choose the distribution, then set the prompt seed (or use the dice button to follow image seeds). True random disables the unused seed control. The **Prompt prefix / suffix** panel separates positive and negative templates into tabs. **Wildcard library** contains the file editor and creation controls; **Template syntax** contains inline examples. The generation arguments and expansion behavior are unchanged.

| Syntax | Meaning |
| --- | --- |
| `{red|blue|green}` | Choose one alternative per image. |
| `{3::red|blue}` | Choose red with weight 3, blue with weight 1. |
| `{hat|{red|blue} scarf}` | Nested alternatives. |
| `{hat|}` | Optionally omit a fragment. |
| `{2$$hat|scarf|coat}` | Choose two distinct alternatives. |
| `{1-3$$hat|scarf|coat}` | Choose a random number of distinct alternatives, from one to three. |
| `{2$$ and $$hat|{red|blue} scarf|{2$$coat|boots}}` | Nested single and numbered selection with a custom separator. |
| `{{red|blue}}` | A single nested-choice wrapper. |
| `{preset}` | Insert the selected native prompt styles at this position, before randomization. |
| `__clothes__` | Choose a line from `wildcards/clothes.txt`. |
| `__clothes/colors__` | Choose a line from a nested text file. |
| `__clothes/{summer|winter}__` | Randomize the wildcard path before drawing a line. |
| `__clothes/{__seasons__}__` | Use another wildcard to choose the path. |
| `{2$$__colors__}` | Draw two distinct line slots from one wildcard file. |
| `{1-3$$ and $$__colors__}` | Draw a random number of distinct lines with a custom separator. |
| `<lora:{__loras__}:{0.4|0.8}>` | Randomize an adapter name and weight. |
| `<lora:{__loras__}:[{0.4|0.8}@0,0.2@1]>` | Randomize an adapter and its starting scheduled strength. |
| `<lora:{__loras__}:{__schedules__}>` | Choose a name and a complete schedule from wildcard files. |
| `{2$$<lora:a:0.5>|<lora:b:0.7>|<lora:c:0.8>}` | Choose two adapter tags without replacement. |
| `\{red|blue\}` / `\__clothes__` | Literal braces or wildcard marker. |

Native `(attention:1.2)`, `[before:after:0.5]`, and `[a|b]` scheduling/alternation remain native syntax. A pipe escaped with `\|` is passed through to the native parser. Ordinary brace groups and unresolved `{preset}` markers remain literal; a single wrapper around a nested choice or wildcard is expandable. Numbered choices sample distinct alternative slots without replacement (identical text can still occur in different slots). The default separator is `, `; use `{2$$ and $$a|b|c}` for a custom separator. Open ranges `{-2$$...}` and `{2-$$...}`, and a zero lower bound, are supported. Counts must fit the available positive-weight alternatives. Numbered wildcard draws are capped at 256 distinct line slots per expression. Dynamic wildcard paths must resolve to valid relative text-file names under the wildcard root; recursive references and path escapes remain rejected. Nested groups are expanded only when selected. Wildcard files are UTF-8 (optional BOM); blank lines and lines beginning with `#` after trimming are ignored. Lines can themselves contain choices and wildcard references. Create `wildcards/` under the WebUI data directory (the `--data-dir` location, or the repository root by default). Existing Dynamic Prompts wildcard collections can be copied there; no files are downloaded or imported automatically.

### Prompt prefix / suffix

Open **Prompt prefix / suffix** to set independent positive and negative prefixes and suffixes. Each field accepts ordinary text, choices, wildcards and other supported prompt-template syntax. Nonempty resolved fragments are joined around the styled prompt with comma separators; empty fragments are omitted. Leave all four fields empty for the original behavior. Affix choices have independent random streams so adding an affix does not change the seeded base-prompt choices. Explicit Hires.fix prompts receive the matching affixes; inherited Hires.fix prompts reuse the complete first-pass result. An already resolved gallery base prompt is not wrapped again. Native style placement with `{preset}` belongs in the main prompt (or its wildcard branches), not in affixes.

### Wildcard library

Open **Wildcard library** inside the randomizer in txt2img or img2img. Select an existing text file, including files in nested directories, and choose **Load / reload**. The editor displays the entire file, including comments and blank lines. **Copy reference** copies its usable `__folder/name.txt__` token; **Copy contents** copies the current editor text. Edit entries and choose **Save wildcard** to update the local file. **Refresh** rescans the library without overwriting editor text. Loading or reloading explicitly replaces editor text.

The editor manages regular UTF-8 text files only. It checks the loaded revision before replacing a file, refuses stale saves and path escapes, and does not modify symbolic links. Saves use an atomic replacement and retain an existing UTF-8 BOM and CRLF line endings where applicable. The size and entry limits still apply. Open **Create wildcard**, enter a relative name (for example, `clothes/colors`) and at least one initial entry, then click **Create wildcard**. Missing folders are created, `.txt` is added automatically if omitted, and an existing file is never overwritten. The new file is selected and loaded into the editor. To remove a file, select and load it, then click **Remove wildcard** and confirm permanent deletion. A changed file must be reloaded before removal. Only that file is removed; folders remain intact. Changes apply to subsequent requests or infinite-generation cycles, not to already resolved prompts.

### Preset placement

Use `{preset}` in the positive, negative or Hires.fix prompt wherever selected native prompt-style text should appear. For example, `portrait, {preset}, {red|blue} coat` with a selected `high detail` style expands to `portrait, high detail, red coat` or the blue variant. This works with the randomizer disabled as well. Styles with `{prompt}` contribute their style-only text at the marker instead of wrapping the whole prompt. Multiple selected styles retain their normal composition order. With no selected style the marker is preserved for other extensions. The native style merger resolves explicit markers before randomization. For a raw prompt containing a wildcard, the randomizer can also resolve a marker emitted by a selected wildcard line: it expands the raw input and style fragments separately, then inserts the selected styles at the emitted marker rather than appending them again. This path is used only when the native styled input still matches the current prompt; another script's modified prompt is not overwritten. Escaped markers remain literal. If no marker is selected, normal style wrapping/appending is used. Separately resolved style choices can change seeded sequences compared with older versions when the raw prompt contains wildcards. A marker emitted from inside a style fragment itself is not recursively substituted.

### Seeds and batches

- **Balanced** is the default in the UI. Each actual choice site has its own shuffled deck. Equal-weight alternatives and wildcard lines are visited once per full deck, nested sites advance only when reached, and deck boundaries avoid repeating the last choice where possible. Weighted choices use shuffled systematic quotas. Numbered selections use conditional decks for the remaining eligible alternatives. Counts in a range are balanced too. This reduces clustering, including when image seeds repeat, but does not promise globally unique complete prompts.
- **Random** retains the original independent seeded selection sequence for existing single-choice templates. With prompt seed `-1`, each actual image seed controls its choices; a fixed nonnegative prompt seed advances per logical image. In Balanced mode, `-1` instead initializes the request's decks from the first actual image seed, or uses the fixed prompt seed. Both modes preserve image noise and global RNG state. Balanced sequences are reproducible with the same starting seed, template order and wildcard contents, not from an individual image seed alone. Select Random explicitly to reproduce the first implementation's sequence.
- **True random** uses the operating system's random source for every choice. The prompt seed is ignored; even repeated image seeds and identical requests receive fresh draws. Repeats can occur naturally, and choices are not reproducible from seeds. Image seeds, noise and global RNG state are unchanged.
- Positive/negative and explicit Hires.fix templates use independent random streams. Identical Hires.fix and first-pass templates reuse the first-pass result. Each standard image-processing invocation starts a new independent sequence; a separate script's repeated invocations may therefore restart it.
- Resolved prompts and the prompt-randomizer mode/base seed are recorded via Neo's normal prompt and infotext machinery. Balanced mode also records its distribution and actual starting seed; True random records its mode but no reproducible prompt seed. Reusing an already resolved prompt with the randomizer disabled avoids expanding literal markers a second time. Reproducing a seeded template requires the same templates, seeds, wildcard contents and implementation; choices are not intended to match Dynamic Prompts' random sequence.
- Ordinary text choices preserve the requested batch size. When randomized positive or Hires.fix prompts contain different shared-model adapter configurations, Neo now splits the logical batch into contiguous compatible physical batches, preserving image, seed, source-image and infotext ordering through its native batch plan. Homogeneous configurations keep their normal batch. This works for finite requests and infinite cycles; each completed physical batch is the native infinite gallery's latest result. A script declaring `requires_original_batch` rejects an incompatible plan. The actual denoiser batch can be smaller, so varying adapters can reduce throughput. Scheduled LoRA tags, including names, weights and complete schedules emitted by random choices or wildcards, use the native LoRA Control lifecycle. Extra-network tags belong in positive/Hires.fix positive prompts, not negative prompts.

### Scheduled LoRA integration

Enable the built-in LoRA and LoRA Control extensions and on-the-fly (online) LoRA patching. The existing syntax is unchanged: `<lora:character:[0.8@0,0.3@1]>` interpolates the denoiser strength over the sampling pass. An explicit text-encoder strength such as `:te=0.4` remains constant; the scheduled tag's legacy default text-encoder strength is zero. Positions must be finite and strictly increasing in the interval 0 to 1, with 2 to 256 points. Before the first and after the last point, strength is held at the nearest endpoint.

The schedule is registered from resolved positive/HR prompts after randomization and style expansion, not from the original template. Each physical batch and first/second sampling pass binds the actual loaded adapter's mutable patches. Baseline patch strengths are restored on transitions and request exit, including interruption and errors. Same-name adapters with different schedules are treated as different batch configurations. Homogeneous batches stay intact; incompatible adjacent slots split without changing logical image/seed/source ordering. Normal refiner alias replacement rebinds the loaded adapter; the refiner's existing model restrictions still apply.

Requests using scheduled strengths conservatively disable independent sampling replicas, automatic microbatch admission, resident CUDA graph reuse, scheduled-weight Krea text-feature reuse and hot LoRA residency admission. Static adapter requests retain the existing path. Invalid or missing schedules/adapters, duplicate scheduled references to one physical adapter, unsupported online patch representations, nested processing during an active scheduled request, Nunchaku scheduling and incompatible simultaneous video-frame configurations produce explicit errors. No automatic change is made to the user's global online-patching setting. Full GPU validation remains required, particularly for quantized backends, refiner and Hires.fix transitions.

### Native UI and result integration

- The built-in generation controls (enabled, prompt seed, distribution, and all four affixes) participate in per-browser workspace recovery. They remain opt-in. The wildcard editor's unsaved contents are not persisted in generation settings.
- PNG infotext contains the resolved text. Pasting image parameters disables randomization and keeps the already resolved style fragments instead of extracting/reapplying styles. An explicit API always-on argument can still enable the extension.
- The selected-image Hires.fix/upscale action recognizes randomized-image metadata, reuses the resolved base prompt and avoids rerolling it or duplicating styles. An explicit current Hires.fix prompt remains an override; the existing same-image-seed option still controls seed reuse.
- Invalid templates and incompatible adapter batches return an input error (HTTP 422 for the standard generation API). Native callback ordering, unsupported video pipelines and third-party extension behavior otherwise retain their existing boundaries.

### Safety, performance and compatibility

The parser runs only when enabled, before Neo's conditioning/extra-network batching. A request-local bounded template cache and wildcard snapshot avoid repeated parsing and disk reads. Each infinite-generation cycle gets a fresh wildcard snapshot, so changes to files can take effect next cycle. Balanced decks persist only for the request; wildcard content hashes invalidate affected decks when files change. At most 2,048 sites and 65,536 deck slots are retained; least-recently-used sites restart their deck if evicted. There are no persistent global caches or RNG changes. Missing or invalid wildcard files, recursion, malformed choices and expansion-limit violations stop the job rather than silently generating partially expanded prompts. Wildcard paths are constrained to the local directory; paths escaping it through symlinks are rejected on resolution. Treat the local wildcard library as trusted user data; it is not a sandbox for malicious concurrent filesystem changes.

Limits: 65,536 characters per expanded template; 16 nested expansions; 8,192 expansion operations per prompt; 256 alternatives per choice; 256 KiB per wildcard file; 128 distinct names/files and 4 MiB of wildcard data per logical request; 8,192 nonblank entries per file; 4,096 image prompts and 16 Mi characters of resolved text per request/cycle.

This is a focused random-choice and plain-text wildcard implementation, not full Dynamic Prompts parity. Combinatorial enumeration, Jinja, globbing, YAML/JSON wildcard libraries, and network-backed generators are not included. Do not enable two prompt expansion extensions at the same time. Dedicated LTX/Ideogram pipelines and WAN video frame batches do not support this extension; standard still-image pipelines do. Full browser/GPU integration and third-party script compatibility require runtime validation. The standard API exposes the always-on script arguments (enable, prompt seed string, distribution `Balanced`, `Random` or `True random`, positive prefix, positive suffix, negative prefix, negative suffix). The first three arguments retain their existing order; omitted affixes default to empty strings. Use the script name returned by the API rather than assuming a fixed positional layout.

## Credits

The familiar choice, weighted-choice and wildcard syntax is inspired by the existing open-source projects below. This implementation was written independently for Neo's seed, prompt-array, and batch lifecycle; it does not vendor or depend on their source code.

- [Dynamic Prompts for AUTOMATIC1111](https://github.com/adieyal/sd-dynamic-prompts) by Adi Eyal and contributors ([MIT license](https://github.com/adieyal/sd-dynamic-prompts/blob/main/LICENSE)).
- [Dynamic Prompts Python library](https://github.com/adieyal/dynamicprompts) by Adi Eyal and others ([MIT license](https://github.com/adieyal/dynamicprompts/blob/main/LICENSE)).
- [AUTOMATIC1111 Wildcards](https://github.com/AUTOMATIC1111/stable-diffusion-webui-wildcards), whose README credits [jtkelm2's original wildcard script](https://github.com/jtkelm2/stable-diffusion-webui-1/blob/main/scripts/wildcards.py). The `__name__` convention is credited to this lineage.
