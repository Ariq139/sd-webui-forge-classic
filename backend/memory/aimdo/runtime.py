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
from backend.memory.aimdo.safety import AimdoOwnershipError

logger = logging.getLogger("aimdo")

MIB = 1024**2
GIB = 1024**3

_EARLY_ARGUMENTS = None
_EARLY_VERSION = None
_CONTROL = None
_RUNTIME = None
_LAST_FAILURE = None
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
        from backend.performance.performance_profile import distributed_execution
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
            from backend.memory.pressure.physical_vram import sample_cuda_memory
            live = sample_cuda_memory(device)
            reclaimable = int(self.manager.reclaimable_bytes(device))
            breakdown = policy.memory_breakdown(live.driver_free, live.total,
                                                physical_free=live.physical_free,
                                                allocator_reusable=live.reusable,
                                                reclaimable_vbar=reclaimable,
                                                virtual_vbar=manager["virtual_bytes"])
            result = {
                "enabled": not self.closed,
                "version": self.version,
                "device": str(device),
                "driver_free_bytes": live.driver_free,
                "total_bytes": live.total,
                "torch_allocated_bytes": live.allocated,
                "torch_reserved_bytes": live.reserved,
                "torch_active_bytes": live.active,
                "torch_reusable_bytes": live.reusable,
                "physical_free_bytes": live.physical_free,
                "reclaimable_vbar_bytes": reclaimable,
                "usable_bytes": breakdown.usable,
                "virtual_vbar_bytes": breakdown.virtual_vbar,
                "probe": dict(self.probe),
            }
        except (RuntimeError, AssertionError, KeyError, AttributeError) as error:
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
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

        from backend.memory.aimdo.probe import _probe_device
        from backend.memory.aimdo.residency import AimdoResidencyManager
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


def is_managed(module, device=None, dtype=None, *, resident_only=False):
    """Advisory preference, never a promise of future fault admission."""
    if _RUNTIME is None:
        return False
    return _RUNTIME.manager.prefer_mapping(module, device, dtype, resident_only=resident_only)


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
    """Use the shared classification rather than a broader CUDA-only guess."""
    from backend.memory.recovery.memory_errors import fatal_cuda_error
    return fatal_cuda_error(error)
