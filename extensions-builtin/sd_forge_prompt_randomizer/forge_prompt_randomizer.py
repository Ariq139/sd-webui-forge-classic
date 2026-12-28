"""Local, bounded prompt expansion; no model, GPU or third-party dependencies."""
import math
import random
import re
import stat
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path


MAX_TEXT = 65536
MAX_DEPTH = 16
MAX_OPERATIONS = 8192
MAX_FILE_BYTES = 256 * 1024
MAX_LIBRARY_BYTES = 4 * 1024**2
MAX_FILES = 128
MAX_LINES = 8192
MAX_CHOICES = 256
_WILDCARD = re.compile(r"__([\w./\\: -]{1,200}?)__")
_WEIGHT = re.compile(r"^\s*([^\s:|{}]+)::")


class ExpansionError(ValueError):
    pass


@dataclass(frozen=True)
class Choice:
    options: tuple
    weights: tuple


@dataclass(frozen=True)
class Wildcard:
    name: str


def _group(text, start):
    """Split top-level variants, not native [a|b] or parenthesized text."""
    depth, i = 1, start + 1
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
                return i, [text[a:b] for a, b in zip(cuts, [x - 1 for x in cuts[1:]] + [i])]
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
            escaped = _WILDCARD.match(text, i + 1)
            if escaped:
                literal.append(escaped[0])
                i = escaped.end()
                continue
            next_char = text[i + 1]
            # Keep native escaping (including pipes) for Neo's parser.
            literal.append(next_char if next_char in "{}" else text[i:i + 2])
            i += 2
            continue
        if char == "{":
            end, parts = _group(text, i)
            if len(parts) == 1:
                # Ordinary braces, e.g. JSON, are not a random choice.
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
                nodes.append(Choice(tuple(options), tuple(weights)))
            i = end + 1
            continue
        if char == "}":
            raise ExpansionError("Unmatched closing prompt brace")
        match = _WILDCARD.match(text, i) if char == "_" else None
        if match:
            flush()
            nodes.append(Wildcard(match[1]))
            i = match.end()
            continue
        literal.append(char)
        i += 1
    flush()
    return tuple(nodes)


def has_template(text):
    return any(marker in text for marker in ("{", "}", "__"))


class Expander:
    """One bounded cache per logical request/batch; no shared prompt state."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.names = {}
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
        parts = name.split("/")
        if (any(part in ("", ".", "..") for part in parts)
                or "\\" in name or ":" in name):
            raise ExpansionError("Wildcard names must stay inside the wildcard directory")
        relative = name if name.lower().endswith(".txt") else name + ".txt"
        try:
            path = (self.root / relative).resolve(strict=True)
            if not path.is_relative_to(self.root):
                raise ExpansionError("Wildcard path escapes the wildcard directory")
            if path in self.files:
                self.names[name] = path
                return path, self.files[path]
            if len(self.files) >= MAX_FILES:
                raise ExpansionError("Wildcard file count limit exceeded")
            if not stat.S_ISREG(path.stat().st_mode):
                raise ExpansionError("Wildcard must be a regular text file")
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
        self.names[name] = path
        self.file_bytes += len(raw)
        return path, lines

    def expand(self, text, seed, channel="positive"):
        # A private PRNG: no perturbation of Python, NumPy or Torch image RNGs.
        rng = random.Random(f"forge-prompt-v1:{seed}:{channel}")
        out, active = [], set()
        operations = length = 0

        def visit(nodes, depth):
            nonlocal operations, length
            if depth > MAX_DEPTH:
                raise ExpansionError("Prompt expansion depth limit exceeded")
            for node in nodes:
                operations += 1
                if operations > MAX_OPERATIONS:
                    raise ExpansionError("Prompt expansion operation limit exceeded")
                if isinstance(node, str):
                    length += len(node)
                    if length > MAX_TEXT:
                        raise ExpansionError("Expanded prompt size limit exceeded")
                    out.append(node)
                elif isinstance(node, Choice):
                    visit(rng.choices(node.options, weights=node.weights, k=1)[0], depth + 1)
                else:
                    path, lines = self._wildcard(node.name)
                    if path in active:
                        raise ExpansionError(f"Recursive wildcard __{node.name}__")
                    active.add(path)
                    try:
                        visit(self._template(rng.choice(lines)), depth + 1)
                    finally:
                        active.remove(path)

        visit(self._template(text), 0)
        return "".join(out)


def parse_seed(value):
    try:
        seed = int(str(value).strip())
    except (ValueError, TypeError) as exc:
        raise ExpansionError("Prompt seed must be an integer (-1 or 0 to 2^63-1)") from exc
    if not -1 <= seed < 2**63:
        raise ExpansionError("Prompt seed must be -1 or 0 to 2^63-1")
    return seed
