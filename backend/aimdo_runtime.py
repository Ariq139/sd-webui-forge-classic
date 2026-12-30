"""Optional comfy-aimdo runtime integration for Forge Neo.

AIMDO initialization is split in two phases:

* :func:`initialize_early` runs before PyTorch is imported (upstream's required
  DLL/API initialization order).
* :func:`initialize_device` runs after PyTorch has initialized the selected
  CUDA device; it verifies an actual allocate/map/evict/remap cycle before the
  VBAR backend is enabled for model placement.

If any prerequisite or device probe fails, AIMDO stays disabled and Neo keeps
its existing tensor-based allocator and transfer paths.
"""
import importlib.metadata
import logging
import re
import sys
from collections import deque

from backend import aimdo_policy as policy
from backend.aimdo_safety import AimdoOwnershipError

logger = logging.getLogger("aimdo")

MIB = 1024**2
GIB = 1024**3

_EARLY_ARGUMENTS = None
_EARLY_VERSION = None
_CONTROL = None
_RUNTIME = None
_LAST_FAILURE = None
_FAILED_PROBES = []
_PACKAGE_NAME = "comfy-aimdo"
_REQUIRED_FEATURE = (0, 6, 2)
_SUPPORTED_SERIES = (0, 6)
_ACTIVATION_HISTORY = deque(maxlen=64)


def _parse_version(text):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(text))
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def compatible_package_version(version_text):
    parsed = _parse_version(version_text)
    return (parsed is not None and parsed >= _REQUIRED_FEATURE
            and parsed[:2] == _SUPPORTED_SERIES)


def _torch_version_ok(torch_module):
    parsed = _parse_version(getattr(torch_module, "__version__", ""))
    if parsed is None:
        return False, "unknown PyTorch version"
    if parsed[:2] < (2, 8):
        return False, "PyTorch 2.8+ is required"
    cuda = getattr(torch_module.version, "cuda", None)
    if cuda:
        found = _parse_version(cuda)
        if found is not None and found[:2] < (12, 8):
            return False, "CUDA 12.8+ is required"
    return True, None


def initialize_early(args=None):
    """Load the optional upstream AIMDO runtime before torch is imported."""
    global _EARLY_ARGUMENTS, _EARLY_VERSION, _CONTROL, _LAST_FAILURE
    if args is None:
        from backend.args import args as parsed
        args = parsed
    _EARLY_ARGUMENTS = args
    _EARLY_VERSION = None
    _CONTROL = None
    _LAST_FAILURE = None
    if not bool(getattr(args, "aimdo", False)):
        return False
    try:
        if sys.modules.get("torch") is not None or "torch" in sys.modules:
            _LAST_FAILURE = "AIMDO must initialize before PyTorch is imported"
            logger.warning("%s; AIMDO disabled, keeping the native backend", _LAST_FAILURE)
            return False
        if getattr(args, "cpu", False):
            _LAST_FAILURE = "AIMDO is not available in CPU mode"
            logger.info("%s", _LAST_FAILURE)
            return False
        from backend.performance_profile import distributed_execution
        if distributed_execution(args):
            _LAST_FAILURE = "AIMDO VBAR residency is single-GPU only"
            logger.warning("%s; AIMDO disabled, keeping the native backend", _LAST_FAILURE)
            return False
        try:
            version = importlib.metadata.version(_PACKAGE_NAME)
        except importlib.metadata.PackageNotFoundError:
            _LAST_FAILURE = ("comfy-aimdo 0.6.2 is not installed; install it explicitly "
                             "or run without --aimdo")
            logger.warning("%s", _LAST_FAILURE)
            return False
        if not compatible_package_version(version):
            _LAST_FAILURE = (f"comfy-aimdo {version} is not an audited 0.6.x release "
                             f"(need >= 0.6.2)")
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            return False
        from comfy_aimdo import control
        if not control.init(nvml_pressure=False):
            _LAST_FAILURE = "comfy-aimdo control.init() failed on this system"
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            return False
        level = str(getattr(args, "loglevel", "") or "").upper()
        try:
            if level == "DEBUG":
                control.set_log_debug()
            elif level in ("ERROR", "CRITICAL"):
                control.set_log_error()
            else:
                control.set_log_warning()
        except AttributeError:
            pass
        if not callable(getattr(control, "init_device", None)):
            raise RuntimeError("comfy-aimdo control.init_device is unavailable")
        _CONTROL = control
        _EARLY_VERSION = version
        logger.info("AIMDO early runtime initialized before PyTorch: comfy-aimdo %s", version)
        return True
    except Exception as error:
        _LAST_FAILURE = f"AIMDO early initialization failed: {error}"
        logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
        return False


def _probe_device(device, model_vbar, aimdo_torch, signature_compare):
    """Exercise allocate -> map -> write -> unpin -> evict -> remap on CUDA."""
    import torch
    size = 8 * MIB
    result = {"ok": False, "device": str(device), "probe_bytes": size}
    free_before = None
    try:
        free_before = int(torch.cuda.mem_get_info(device)[0])
        total = int(torch.cuda.get_device_properties(device).total_memory)
        vbar = model_vbar.ModelVBAR(64 * MIB, int(device.index or 0))
        source = None
        raw = None
        raw2 = None
        mapped2 = None
        try:
            allocation = vbar.alloc(size)
            signature = vbar.fault(allocation[1], allocation[2])
            if signature is None:
                raise RuntimeError("initial VBAR fault failed")
            raw = aimdo_torch.aimdo_to_tensor(allocation, device)
            source = torch.arange(size // 2, dtype=torch.float16, device=device)
            raw.copy_(source.view(torch.uint8))
            torch.cuda.synchronize(device)
            raw = None
            loaded_before = int(vbar.loaded_size())
            vbar.unpin(allocation[1], allocation[2])
            freed = int(vbar.free_memory(size))
            loaded_after = int(vbar.loaded_size())
            vbar.prioritize()
            signature2 = vbar.fault(allocation[1], allocation[2])
            if signature2 is None:
                raise RuntimeError("VBAR remap fault failed after eviction")
            remapped = bool(signature_compare(signature, signature2) is False)
            raw2 = aimdo_torch.aimdo_to_tensor(allocation, device)
            mapped2 = raw2.view(torch.float16)
            raw2.copy_(source.view(torch.uint8))
            torch.cuda.synchronize(device)
            values_ok = bool(torch.equal(mapped2, source))
            vbar.unpin(allocation[1], allocation[2])
            raw2 = mapped2 = None
            result.update({
                "ok": bool(remapped and values_ok and freed > 0 and loaded_before > 0
                           and loaded_after < loaded_before),
                "total_bytes": total,
                "free_before_bytes": free_before,
                "fault_signature": list(signature)[:4] if signature is not None else None,
                "remap_signature_changed": remapped,
                "loaded_before_evict": loaded_before,
                "loaded_after_evict": loaded_after,
                "freed_bytes": freed,
                "remapped_values_equal": values_ok,
                "evicted": bool(loaded_after < loaded_before and freed > 0),
                "remapped": bool(values_ok and remapped),
            })
            if not result["ok"]:
                result["error"] = "AIMDO self-test did not complete every residency transition"
        finally:
            # A failed probe can have submitted a partial copy. Retain its
            # allocation and abort startup if completion/close is uncertain.
            try:
                torch.cuda.synchronize(device)
                raw = raw2 = mapped2 = source = None
                if vbar.close() is False:
                    raise RuntimeError("Probe VBAR close failed")
            except BaseException as error:
                _FAILED_PROBES.append((vbar, raw, raw2, mapped2, source))
                raise AimdoOwnershipError("AIMDO probe cleanup failed; restart required") from error
            free_after = int(torch.cuda.mem_get_info(device)[0])
            result["free_after_bytes"] = free_after
            if free_before is not None:
                result["net_probe_bytes"] = max(0, free_before - free_after)
    except AimdoOwnershipError:
        raise
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["ok"] = False
    return result


class AimdoRuntime:
    def __init__(self, manager, version, probe, device_index):
        self.manager = manager
        self.version = version
        self.probe = dict(probe)
        self.device_index = device_index
        self.closed = False

    def telemetry(self, device=None):
        import torch
        if device is None:
            device = torch.device("cuda", self.device_index)
        else:
            device = torch.device(device)
        manager = self.manager.telemetry(device)
        try:
            free, total = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            allocated = int(stats["allocated_bytes.all.current"])
            reserved = int(stats["reserved_bytes.all.current"])
            active = int(stats["active_bytes.all.current"])
            reusable = max(0, reserved - active)
            physical = int(free)
            try:
                from backend.physical_vram import clamp_physical_free
                physical = int(clamp_physical_free(free, device))
            except (ImportError, AttributeError, RuntimeError, TypeError):
                pass
            reclaimable = int(self.manager.reclaimable_bytes(device))
            breakdown = policy.memory_breakdown(free, total,
                                                physical_free=physical,
                                                allocator_reusable=reusable,
                                                reclaimable_vbar=reclaimable,
                                                virtual_vbar=manager["virtual_bytes"])
            result = {
                "enabled": not self.closed,
                "version": self.version,
                "device": str(device),
                "driver_free_bytes": int(free),
                "total_bytes": int(total),
                "torch_allocated_bytes": allocated,
                "torch_reserved_bytes": reserved,
                "torch_active_bytes": active,
                "torch_reusable_bytes": reusable,
                "physical_free_bytes": physical,
                "reclaimable_vbar_bytes": reclaimable,
                "usable_bytes": breakdown.usable,
                "virtual_vbar_bytes": breakdown.virtual_vbar,
                "probe": dict(self.probe),
            }
        except (RuntimeError, AssertionError, KeyError, AttributeError):
            result = {
                "enabled": not self.closed,
                "version": self.version,
                "device": str(device),
                "reclaimable_vbar_bytes": 0,
                "virtual_vbar_bytes": manager["virtual_bytes"],
                "probe": dict(self.probe),
            }
        result.update(manager)
        return result


def initialize_device(device=None):
    """Initialize AIMDO's device context and verify VBAR transitions on CUDA."""
    global _RUNTIME, _LAST_FAILURE, _CONTROL
    if _CONTROL is None:
        return False
    if _RUNTIME is not None:
        return True
    try:
        import torch
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            _LAST_FAILURE = "AIMDO requires a CUDA device"
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            return False
        if getattr(torch.version, "hip", None):
            _LAST_FAILURE = "AIMDO VBAR backend is currently enabled only for NVIDIA CUDA in Neo"
            logger.warning("%s", _LAST_FAILURE)
            return False
        ok, reason = _torch_version_ok(torch)
        if not ok:
            _LAST_FAILURE = reason
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            return False
        index = int(device.index if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", index)
        if not _CONTROL.init_device(index):
            _LAST_FAILURE = f"comfy-aimdo init_device({index}) failed"
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            return False
        from comfy_aimdo import model_vbar
        from comfy_aimdo import torch as aimdo_torch

        from backend.aimdo_residency import AimdoResidencyManager
        probe = _probe_device(device, model_vbar, aimdo_torch, model_vbar.vbar_signature_compare)
        if not probe.get("ok"):
            _LAST_FAILURE = f"AIMDO device feasibility test failed: {probe.get('error', 'unknown error')}"
            logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
            try:
                _CONTROL.deinit()
            except Exception:
                pass
            _CONTROL = None
            return False
        def vbar_factory(size, device_index):
            return model_vbar.ModelVBAR(int(size), int(device_index))
        def tensor_factory(ptr, nbytes):
            return aimdo_torch.aimdo_to_tensor((None, int(ptr), int(nbytes)), device)
        manager = AimdoResidencyManager(vbar_factory, tensor_factory,
                                        model_vbar.vbar_signature_compare)
        _RUNTIME = AimdoRuntime(manager, _EARLY_VERSION, probe, index)
        logger.info("AIMDO device %s passed allocate/map/evict/remap feasibility; VBAR residency enabled",
                    device)
        return True
    except AimdoOwnershipError as error:
        _LAST_FAILURE = str(error)
        raise
    except Exception as error:
        _LAST_FAILURE = f"AIMDO device initialization failed: {type(error).__name__}: {error}"
        logger.warning("%s; AIMDO disabled", _LAST_FAILURE)
        try:
            if _CONTROL is not None:
                _CONTROL.deinit()
        except Exception:
            pass
        _CONTROL = None
        return False


def enabled(device=None):
    if _RUNTIME is None or _RUNTIME.closed:
        return False
    _RUNTIME.manager.ensure_healthy()
    if device is not None:
        try:
            import torch
            device = torch.device(device)
        except (RuntimeError, TypeError):
            return False
        if device.type != "cuda":
            return False
        if device.index is not None and _RUNTIME.device_index is not None and device.index != _RUNTIME.device_index:
            return False
    return True


def status():
    result = {
        "requested": bool(getattr(_EARLY_ARGUMENTS, "aimdo", False)),
        "available": bool(_CONTROL is not None),
        "enabled": bool(enabled()),
        "version": _EARLY_VERSION,
        "failure": _LAST_FAILURE,
    }
    if _RUNTIME is not None:
        result["probe"] = dict(_RUNTIME.probe)
        result.update(_RUNTIME.manager.telemetry())
    return result


def is_managed(module):
    if _RUNTIME is None:
        return False
    _RUNTIME.manager.ensure_healthy()
    entry = getattr(module, "_aimdo_entry", None)
    if entry is None or entry.closed or entry.disabled:
        return False
    owner = entry.owner
    # Cheap hint for optional transfer paths. Full dtype, source and
    # consumer checks are repeated at acquire, before exposing a pointer.
    return (owner is not None and not owner.closed and owner.budget is not None
            and not getattr(module, "weight_function", None)
            and not getattr(module, "bias_function", None))


def before_placement(patcher, *, invalidate=False):
    if _RUNTIME is not None:
        _RUNTIME.manager.before_placement(patcher, invalidate=invalidate)


def prepare_patcher(patcher, device, modules):
    if _RUNTIME is None or not enabled(device):
        return 0
    return _RUNTIME.manager.prepare_patcher(patcher, device, modules)


def close_patcher(patcher):
    if _RUNTIME is not None:
        _RUNTIME.manager.close_patcher(patcher)


def activate_patcher(patcher, device=None, *, reserve=None):
    if _RUNTIME is None or not enabled(device):
        return False
    return _RUNTIME.manager.activate_patcher(patcher, device, reserve=reserve)


def acquire(module, device, dtype=None, bias_dtype=None):
    if _RUNTIME is None or not enabled(device):
        return None
    return _RUNTIME.manager.acquire(module, device, dtype, bias_dtype)


def release(lease, stream=None):
    if lease is None:
        return
    if _RUNTIME is None:
        raise AimdoOwnershipError("AIMDO runtime disappeared with a live lease")
    _RUNTIME.manager.release(lease, stream)


def reclaim(device, requested, keep=()):
    if _RUNTIME is None or not enabled(device):
        return 0
    return int(_RUNTIME.manager.reclaim(device, requested, keep=keep))


def reclaimable_bytes(device=None):
    if _RUNTIME is None or (device is not None and not enabled(device)):
        return 0
    return int(_RUNTIME.manager.reclaimable_bytes(device))


def resident_bytes(device=None):
    if _RUNTIME is None:
        return 0
    return int(_RUNTIME.manager.resident_bytes(device))


def virtual_bytes(device=None):
    if _RUNTIME is None:
        return 0
    return int(_RUNTIME.manager.virtual_bytes(device))


def telemetry(device=None):
    if _RUNTIME is None:
        return {"enabled": False, "version": _EARLY_VERSION, "failure": _LAST_FAILURE,
                "regions": 0, "slots": 0, "virtual_bytes": 0, "resident_bytes": 0,
                "reclaimable_vbar_bytes": 0, "reclaimable_vbar": 0}
    device = device if device is not None else "cuda"
    return _RUNTIME.telemetry(device)


def is_fatal_cuda_context_error(error):
    """Classify context/driver failures that must not be treated as recoverable."""
    if isinstance(error, AimdoOwnershipError):
        return True
    message = str(error).lower()
    markers = ("cuda error", "device context", "invalid device", "illegal memory",
               "context is destroyed", "unmapped", "cuda driver", "allocation not found")
    return any(marker in message for marker in markers)


def shutdown():
    """Release runtime-owned VBAR regions (used by diagnostics and tests)."""
    global _RUNTIME
    runtime = _RUNTIME
    if runtime is None:
        return
    # Keep the runtime (and its native owners) alive if shutdown fails.
    runtime.manager.close_all()
    runtime.closed = True
    _RUNTIME = None
