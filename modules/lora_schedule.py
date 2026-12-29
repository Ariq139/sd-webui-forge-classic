"""Request-scoped state for Neo's native scheduled online LoRAs."""
import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


_SCHEDULE_TAG = re.compile(r"<lora:[^:>]+:([^:>]+)(?::[^>]*)?>")
_current = ContextVar("forge_lora_schedule", default=None)


def fail(message):
    from modules.scripts import ScriptInputError

    raise ScriptInputError(f"LoRA Control: {message}")


def is_schedule(value):
    return isinstance(value, str) and ("@" in value or value.startswith("["))


def has_scheduled_prompt(prompt):
    return "<lora:" in prompt and any(is_schedule(match[1]) for match in _SCHEDULE_TAG.finditer(prompt))


def parse_schedule(value):
    if not isinstance(value, str) or not value.startswith("[") or not value.endswith("]"):
        fail("expected [weight@fraction,weight@fraction,...]")
    chunks = value[1:-1].split(",")
    if not 2 <= len(chunks) <= 256:
        fail("a schedule requires 2 to 256 control points")
    points = []
    for chunk in chunks:
        try:
            weight, position = map(float, chunk.split("@"))
        except (ValueError, OverflowError):
            fail(f"invalid schedule point {chunk!r}")
        if not math.isfinite(weight) or not math.isfinite(position) or not 0 <= position <= 1:
            fail("weights must be finite and positions must be between 0 and 1")
        if points and position <= points[-1][1]:
            fail("schedule positions must be strictly increasing")
        points.append((weight, position))
    return tuple(points)


def strength_at(points, progress):
    if progress <= points[0][1]:
        return points[0][0]
    for (left, start), (right, end) in zip(points, points[1:]):
        if progress < end:
            ratio = (progress - start) / (end - start)
            # Avoid overflow in the difference between two finite weights.
            delta = right - left
            return left + delta * ratio if math.isfinite(delta) else left * (1 - ratio) + right * ratio
    return points[-1][0]


@dataclass
class _Request:
    owner: object
    enabled: bool
    planned: bool = False
    schedules: dict = field(default_factory=dict)
    bindings: list = field(default_factory=list)
    patcher: object = None

    def clear(self):
        # Shallow patcher clones and the activation cache may share the
        # mutable lists. Restore the exact original strength on every exit.
        failure = None
        try:
            for patch, baseline, _ in self.bindings:
                try:
                    patch.patch[0][0] = baseline
                except Exception as error:
                    # Restore the remaining wrappers even if an extension
                    # replaced one of the mutable patch records.
                    if failure is None:
                        failure = error
        finally:
            self.bindings.clear()
            self.schedules.clear()
            self.patcher = None
        if failure is not None:
            raise failure


def _state(p):
    current = _current.get()
    return current if current is not None and current.owner is p else None


@contextmanager
def request_scope(p):
    runner = getattr(p, "scripts", None)
    enabled = any(getattr(script, "_forge_lora_control", False)
                  for script in getattr(runner, "alwayson_scripts", ()))
    outer = _current.get()
    # Nested scheduled jobs would share mutable model wrappers. Do not
    # allow a nested request to overwrite the outer request's live patches.
    if outer is not None and (outer.planned or outer.bindings):
        fail("nested processing inside a scheduled LoRA request is unsupported")
    state = _Request(p, enabled)
    token = _current.set(state)
    try:
        yield
    finally:
        try:
            state.clear()
        finally:
            _current.reset(token)


def blocks_parallel():
    state = _current.get()
    return bool(state is not None and (state.planned or state.bindings))


def retire_model_bindings(engine):
    """Restore the retired model before dropping its patcher owner.

    Keep the request's planned flag: the next pass/refiner still performs
    its normal scheduled activation and binds the new model.
    """
    state = _current.get()
    objects = getattr(engine, "forge_objects", None)
    unet = getattr(objects, "unet", None)
    model = getattr(unet, "model", None)
    if (state is not None and state.patcher is not None and model is not None
            and getattr(state.patcher, "model", None) is model):
        state.clear()


def _require_support(state, online, nunchaku):
    if state is None or not state.enabled:
        fail("enable the built-in LoRA Control extension")
    if not online:
        fail("scheduled LoRAs require on-the-fly patching")
    if nunchaku:
        fail("this backend does not expose mutable online LoRA patches")


def plan(p, *, online, nunchaku=False):
    """Inspect resolved positive prompts, before native batch planning."""
    state = _state(p)
    if getattr(p, "disable_extra_networks", False):
        if state is not None:
            state.clear()
            state.planned = False
        return False
    fields = ("all_prompts", "all_hr_prompts") if getattr(p, "enable_hr", False) else ("all_prompts",)
    validated = set()
    for field_name in fields:
        for prompt in getattr(p, field_name, ()) or ():
            if "<lora:" not in prompt:
                continue
            for match in _SCHEDULE_TAG.finditer(prompt):
                if is_schedule(match[1]):
                    if match[1] not in validated:
                        parse_schedule(match[1])
                        validated.add(match[1])
    scheduled = bool(validated)
    if scheduled:
        _require_support(state, online, nunchaku)
    if state is not None:
        state.clear()
        state.planned = scheduled
    return scheduled


def begin_activation(p, params_list, *, online, nunchaku=False):
    """Replace the previous pass's binding before the native loader runs."""
    state = _state(p)
    if state is not None:
        state.clear()
    scheduled = {}
    for params in params_list:
        if len(params.positional) < 2 or not is_schedule(params.positional[1]):
            continue
        _require_support(state, online, nunchaku)
        alias = params.positional[0]
        if alias in scheduled:
            fail(f"duplicate scheduled adapter {alias!r}")
        scheduled[alias] = parse_schedule(params.positional[1])
    if scheduled:
        state.planned = True  # Includes late callback/refiner-generated tags.
    return scheduled


def _matching_patches(patcher, schedules, patch_type):
    found = set()
    patches = []
    seen = set()
    for wrappers in patcher.weight_wrapper_patches.values():
        for patch in wrappers:
            name = getattr(patch, "name", None)
            if name not in schedules:
                continue
            if (type(patch) is not patch_type or len(patch.patch) != 1
                    or not isinstance(patch.patch[0], list) or len(patch.patch[0]) != 5
                    or not isinstance(patch.patch[0][0], (int, float))
                    or not math.isfinite(patch.patch[0][0])):
                fail(f"unsupported online patch representation for {name!r}")
            found.add(name)
            if id(patch) not in seen:
                seen.add(id(patch))
                patches.append((patch, schedules[name]))
    missing = schedules.keys() - found
    if missing:
        fail("no compatible denoiser patches for " + ", ".join(sorted(missing)))
    return patches


def bind_activation(p, scheduled, loaded_networks, failed, patcher, patch_type):
    if not scheduled:
        return
    state = _state(p)
    if state is None:
        fail("activation outside the processing request")
    failed_names = scheduled.keys() & failed.keys()
    if failed_names:
        fail("failed to load scheduled adapters: " + ", ".join(sorted(failed_names)))
    aliases = {}
    counts = {}
    for network in loaded_networks:
        filename = network.network_on_disk.filename
        aliases[network.mentioned_name] = filename
        counts[filename] = counts.get(filename, 0) + 1
    by_file = {}
    for alias, points in scheduled.items():
        filename = aliases.get(alias)
        if filename is None:
            fail(f"scheduled adapter {alias!r} was not loaded")
        if counts[filename] != 1:
            fail(f"scheduled adapter {alias!r} also occurs in another LoRA tag")
        by_file[filename] = points
    patches = _matching_patches(patcher, by_file, patch_type)
    # Validate everything before mutating any wrapper.
    state.schedules = by_file
    state.bindings = [(patch, patch.patch[0][0], points) for patch, points in patches]
    state.patcher = patcher
    for patch, _, points in state.bindings:
        patch.patch[0][0] = points[0][0]


def adjust(p, patcher, step, total_steps, patch_type):
    state = _state(p)
    if state is None or not state.bindings:
        return
    if state.patcher is not patcher:
        # Native sampling clones patchers shallowly. A replacement which
        # drops or deep-copies mutable wrappers is not safe to schedule.
        patches = _matching_patches(patcher, state.schedules, patch_type)
        if {id(patch) for patch, _ in patches} != {id(patch) for patch, _, _ in state.bindings}:
            fail("denoiser replaced the scheduled online patches during sampling")
        state.patcher = patcher
    progress = step / max(1, total_steps)
    strengths = {name: strength_at(points, progress) for name, points in state.schedules.items()}
    for patch, _, _ in state.bindings:
        patch.patch[0][0] = strengths[patch.name]
