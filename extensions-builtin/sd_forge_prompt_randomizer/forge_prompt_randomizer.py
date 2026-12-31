"""Local, bounded prompt expansion; no model, GPU or third-party dependencies."""
import hashlib
import math
import random
import re
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from forge_wildcard_library import ExpansionError, MAX_FILE_BYTES, MAX_LINES, resolve_wildcard_path


MAX_TEXT = 65536
MAX_DEPTH = 16
MAX_OPERATIONS = 8192
MAX_LIBRARY_BYTES = 4 * 1024**2
MAX_FILES = 128
MAX_CHOICES = 256
MAX_BALANCED_SITES = 2048
MAX_BALANCED_SLOTS = 65536
_SELECTION = re.compile(r"\s*(\d+(?:-\d*)?|-\d+)\$\$")
_SEPARATOR = re.compile(r"([^${}]{1,128})\$\$")
_WILDCARD = re.compile(r"__([\w./\\: -]{1,200}?)__")
_WEIGHT = re.compile(r"^\s*([^\s:|{}]+)::")


@dataclass(frozen=True)
class Choice:
    options: tuple
    weights: tuple
    minimum: int = 1
    maximum: int = 1
    separator: str = ", "


@dataclass(frozen=True)
class Wildcard:
    name: str
    bounds: str | None = None
    separator: str = ", "


@dataclass(frozen=True)
class Preset:
    """A native style placement marker; never a random choice."""


def _group(text, start):
    """Split top-level variants, not native [a|b] or parenthesized text."""
    depth, i = 1, start + 1
    bounds, separator = None, ", "
    selection = _SELECTION.match(text, i)
    if selection:
        bounds = selection[1]
        i = selection.end()
        custom = _SEPARATOR.match(text, i)
        if custom:
            separator = custom[1]
            i = custom.end()
    brackets, cuts = [], [i]
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            i += 2
            continue
        if char == "{":
            depth += 1
            if depth > MAX_DEPTH:
                raise ExpansionError("Choice nesting limit exceeded")
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i, [text[a:b] for a, b in zip(cuts, [x - 1 for x in cuts[1:]] + [i])], bounds, separator
        elif depth == 1:
            if char in "[(":
                brackets.append("]" if char == "[" else ")")
            elif brackets and char == brackets[-1]:
                brackets.pop()
            elif char == "|" and not brackets:
                cuts.append(i + 1)
                if len(cuts) > MAX_CHOICES:
                    raise ExpansionError("Too many alternatives in a choice")
        i += 1
    raise ExpansionError("Unclosed prompt choice")


def _wildcard_at(text, start):
    """Recognize a wildcard path with balanced nested brace expressions."""
    if not text.startswith("__", start):
        return None
    static = _WILDCARD.match(text, start)
    if static:
        return static.end(), static[1]
    i = start + 2
    while i < len(text) and i - start <= MAX_TEXT:
        if text.startswith("__", i):
            name = text[start + 2:i]
            return (i + 2, name) if name else None
        if text[i] == "{":
            end, _, _, _ = _group(text, i)
            i = end + 1
        elif text[i].isalnum() or text[i] in "_./\\: -" or re.fullmatch(r"\w", text[i]):
            i += 1
        else:
            return None
    return None


def _selection_bounds(bounds, available):
    if bounds is None:
        return 1, 1
    low, dash, high = bounds.partition("-")
    if len(low) > 3 or len(high) > 3:
        raise ExpansionError("Choice selection count exceeds limit")
    minimum = int(low) if low else 1
    maximum = (int(high) if high else available) if dash else minimum
    if not 0 <= minimum <= maximum <= available:
        raise ExpansionError("Choice selection count exceeds available positive-weight alternatives")
    return minimum, maximum


def _parse(text, depth=0):
    if len(text) > MAX_TEXT or depth > MAX_DEPTH:
        raise ExpansionError("Prompt size or nesting limit exceeded")
    nodes, literal = [], []

    def flush():
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            escaped = _wildcard_at(text, i + 1)
            if escaped:
                end, _ = escaped
                literal.append(text[i + 1:end])
                i = end
                continue
            next_char = text[i + 1]
            # Keep native escaping (including pipes) for Neo's parser.
            literal.append(next_char if next_char in "{}" else text[i:i + 2])
            i += 2
            continue
        if char == "{":
            end, parts, bounds, separator = _group(text, i)
            if len(parts) == 1 and bounds is None and parts[0] == "preset":
                flush()
                nodes.append(Preset())
            elif len(parts) == 1 and bounds is not None and (wild := _wildcard_at(parts[0].strip(), 0)) and wild[0] == len(parts[0].strip()):
                # Numbered selection from a single wildcard means distinct file
                # entries, not multiple draws from a one-option choice.
                flush()
                nodes.append(Wildcard(wild[1], bounds, separator))
            elif len(parts) == 1 and bounds is None:
                # Preserve reserved placeholders and ordinary literal braces.
                # A brace wrapper around a single nested choice or wildcard
                # is unambiguous and can be expanded as that nested template.
                inner = parts[0].strip()
                wild = _wildcard_at(inner, 0)
                wrapped = ((wild is not None and wild[0] == len(inner)) or
                           (inner.startswith("{") and inner.endswith("}") and _group(inner, 0)[0] == len(inner) - 1))
                nested = _parse(inner, depth + 1) if wrapped else ()
                if any(isinstance(node, (Choice, Wildcard)) for node in nested):
                    flush()
                    nodes.extend(nested)
                else:
                    literal.append(text[i:end + 1])
            else:
                flush()
                options, weights = [], []
                for part in parts:
                    part = part.strip()
                    match = _WEIGHT.match(part)
                    weight = 1.0
                    if match:
                        try:
                            weight = float(match[1])
                        except ValueError as exc:
                            raise ExpansionError("Invalid choice weight") from exc
                        part = part[match.end():].strip()
                    if not math.isfinite(weight) or weight < 0:
                        raise ExpansionError("Choice weights must be finite and nonnegative")
                    options.append(_parse(part, depth + 1))
                    weights.append(weight)
                total = sum(weights)
                if not math.isfinite(total) or total <= 0:
                    raise ExpansionError("Choice weights need a positive finite sum")
                minimum, maximum = _selection_bounds(bounds, sum(weight > 0 for weight in weights))
                nodes.append(Choice(tuple(options), tuple(weights), minimum, maximum, separator))
            i = end + 1
            continue
        if char == "}":
            raise ExpansionError("Unmatched closing prompt brace")
        match = _wildcard_at(text, i) if char == "_" else None
        if match:
            flush()
            i, name = match
            nodes.append(Wildcard(name))
            continue
        literal.append(char)
        i += 1
    flush()
    return tuple(nodes)


def has_template(text):
    return any(marker in text for marker in ("{", "}", "__"))


@dataclass
class _Deck:
    items: list
    round: int = 0
    index: int = 0
    last: int | None = None


class BalancedSampler:
    """Bounded, request-owned shuffle decks for actual visits to each choice site."""
    def __init__(self, seed):
        self.seed = seed
        self.decks = OrderedDict()
        self.slots = 0

    def pick(self, key, candidates, weights=None):
        deck = self.decks.pop(key, None)
        if deck is not None:
            self.slots -= len(deck.items)
        if deck is None or deck.index == len(deck.items):
            previous = deck.last if deck is not None else None
            round_number = deck.round + 1 if deck is not None else 0
            rng = random.Random(f"forge-prompt-balanced-v1:{self.seed}:{key!r}:{round_number}")
            if weights is None or all(weight == weights[0] for weight in weights):
                items = list(candidates)
            else:
                # Randomized systematic quotas preserve relative weights over
                # successive decks without the clumping of independent draws.
                cumulative = list(accumulate(weights))
                total = cumulative[-1]
                size = min(256, max(16, 4 * len(candidates)))
                shift = rng.random()
                items = [candidates[min(len(candidates) - 1, bisect_right(cumulative, ((i + shift) / size) * total))]
                         for i in range(size)]
            rng.shuffle(items)
            if len(items) > 1 and items[0] == previous:
                other = next((i for i, item in enumerate(items) if item != previous), None)
                if other is not None:
                    items[0], items[other] = items[other], items[0]
            deck = _Deck(items, round=round_number)
        value = deck.items[deck.index]
        deck.index += 1
        deck.last = value
        self.decks[key] = deck
        self.slots += len(deck.items)
        while len(self.decks) > MAX_BALANCED_SITES or self.slots > MAX_BALANCED_SLOTS:
            _, evicted = self.decks.popitem(last=False)
            self.slots -= len(evicted.items)
        return value


class Expander:
    """One bounded cache per logical request/batch; no shared prompt state."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.names = {}
        self.file_versions = {}
        self.file_bytes = 0
        self.templates = OrderedDict()

    def _template(self, text):
        if len(text) > MAX_TEXT:
            raise ExpansionError("Prompt size limit exceeded")
        if not has_template(text):
            return (text,)
        if text not in self.templates:
            self.templates[text] = _parse(text)
            if len(self.templates) > 32:
                self.templates.popitem(last=False)
        self.templates.move_to_end(text)
        return self.templates[text]

    def _wildcard(self, name):
        if name in self.names:
            path = self.names[name]
            return path, self.files[path]
        if len(self.names) >= MAX_FILES:
            raise ExpansionError("Wildcard name count limit exceeded")
        try:
            path = resolve_wildcard_path(self.root, name)
            if path in self.files:
                self.names[name] = path
                return path, self.files[path]
            if len(self.files) >= MAX_FILES:
                raise ExpansionError("Wildcard file count limit exceeded")
            with path.open("rb") as file:
                raw = file.read(MAX_FILE_BYTES + 1)
            if len(raw) > MAX_FILE_BYTES or self.file_bytes + len(raw) > MAX_LIBRARY_BYTES:
                raise ExpansionError("Wildcard library size limit exceeded")
            lines = tuple(line for line in (x.strip() for x in raw.decode("utf-8-sig").splitlines())
                          if line and not line.startswith("#"))
        except (OSError, UnicodeError, RuntimeError) as exc:
            raise ExpansionError(f"Unable to read wildcard __{name}__") from exc
        if not lines or len(lines) > MAX_LINES:
            raise ExpansionError(f"Wildcard __{name}__ is empty or has too many entries")
        self.files[path] = lines
        self.file_versions[path] = hashlib.blake2b(raw, digest_size=16).digest()
        self.names[name] = path
        self.file_bytes += len(raw)
        return path, lines

    def expand(self, text, seed, channel="positive", *, balanced=None, preset=None, true_random=False):
        # Keep seeded modes unchanged. SystemRandom draws from OS entropy,
        # without advancing the image seed or any global RNG.
        if true_random and balanced is not None:
            raise ExpansionError("True random cannot use balanced decks")
        rng = (random.SystemRandom() if true_random else
               random.Random(f"forge-prompt-v1:{seed}:{channel}") if balanced is None else None)
        root = (channel, hashlib.blake2b(text.encode("utf-8", errors="surrogatepass"), digest_size=16).digest())
        out, active = [], set()
        operations = length = 0

        def append(value, index=None):
            nonlocal length
            length += len(value)
            if length > MAX_TEXT:
                raise ExpansionError("Expanded prompt size limit exceeded")
            if index is None:
                out.append(value)
            else:
                out.insert(index, value)

        def choose(node, site):
            if node.minimum == node.maximum:
                count = node.minimum
            elif balanced is not None:
                count = balanced.pick(site + ("count",), range(node.minimum, node.maximum + 1))
            else:
                count = rng.randint(node.minimum, node.maximum)
            if count == 1 and balanced is None:
                # Same RNG draw as the original implementation.
                return rng.choices(range(len(node.options)), weights=node.weights, k=1)
            eligible = [i for i, weight in enumerate(node.weights) if weight > 0]
            selected = []
            for _ in range(count):
                weights = [node.weights[i] for i in eligible]
                if balanced is not None:
                    choice = balanced.pick(site + ("option", tuple(sorted(selected))), eligible, weights)
                else:
                    choice = rng.choices(eligible, weights=weights, k=1)[0]
                eligible.remove(choice)
                selected.append(choice)
            return selected

        def visit(nodes, depth, parent):
            nonlocal operations, length
            if depth > MAX_DEPTH:
                raise ExpansionError("Prompt expansion depth limit exceeded")
            for position, node in enumerate(nodes):
                operations += 1
                if operations > MAX_OPERATIONS:
                    raise ExpansionError("Prompt expansion operation limit exceeded")
                site = parent + (position,)
                if isinstance(node, str):
                    append(node)
                elif isinstance(node, Preset):
                    append(preset() if preset is not None else "{preset}")
                elif isinstance(node, Choice):
                    emitted = False
                    for index in choose(node, site):
                        start, before = len(out), length
                        visit(node.options[index], depth + 1, site + ("choice", index))
                        if length > before:
                            if emitted:
                                append(node.separator, start)
                            emitted = True
                else:
                    name = node.name
                    if "{" in name:
                        start, before = len(out), length
                        visit(self._template(name), depth + 1, site + ("path",))
                        name = "".join(out[start:])
                        del out[start:]
                        length = before
                    path, lines = self._wildcard(name)
                    if path in active:
                        raise ExpansionError(f"Recursive wildcard __{name}__")
                    active.add(path)
                    try:
                        version = self.file_versions[path]
                        key = site + ("wildcard", name, version) if "{" in node.name else site + ("wildcard", version)
                        if node.bounds is None:
                            indices = [balanced.pick(key, range(len(lines))) if balanced is not None else rng.randrange(len(lines))]
                        else:
                            minimum, maximum = _selection_bounds(node.bounds, min(len(lines), MAX_CHOICES))
                            count = minimum if minimum == maximum else (balanced.pick(key + ("count",), range(minimum, maximum + 1)) if balanced is not None else rng.randint(minimum, maximum))
                            if balanced is None:
                                indices = rng.sample(range(len(lines)), count)
                            else:
                                indices, candidates = [], list(range(len(lines)))
                                for _ in range(count):
                                    index = balanced.pick(key + ("multi", tuple(sorted(indices))), candidates)
                                    candidates.remove(index)
                                    indices.append(index)
                        emitted = False
                        for index in indices:
                            start, before = len(out), length
                            visit(self._template(lines[index]), depth + 1, site + ("line", name, version, index) if "{" in node.name else site + ("line", version, index))
                            if length > before:
                                if emitted:
                                    append(node.separator, start)
                                emitted = True
                    finally:
                        active.remove(path)

        visit(self._template(text), 0, root)
        return "".join(out)


def parse_seed(value):
    try:
        seed = int(str(value).strip())
    except (ValueError, TypeError) as exc:
        raise ExpansionError("Prompt seed must be an integer (-1 or 0 to 2^63-1)") from exc
    if not -1 <= seed < 2**63:
        raise ExpansionError("Prompt seed must be -1 or 0 to 2^63-1")
    return seed


def expand_affixes(expander, body, prefix, suffix, seed, channel, *, balanced=None, true_random=False):
    """Expand independent affix streams without changing the base prompt draw."""
    parts = []
    for fragment, position in ((prefix, "prefix"), (suffix, "suffix")):
        if not isinstance(fragment, str) or len(fragment) > MAX_TEXT:
            raise ExpansionError("Prompt affix size limit exceeded")
        value = (expander.expand(fragment, seed, f"{channel}:{position}",
                                 balanced=balanced, true_random=true_random)
                 if has_template(fragment) else fragment)
        parts.append(value.strip(" ,\t\r\n"))
    if not any(parts):
        return body
    value = ", ".join(part for part in (parts[0], body.strip(" ,\t\r\n"), parts[1]) if part)
    if len(value) > MAX_TEXT:
        raise ExpansionError("Expanded prompt size limit exceeded")
    return value
