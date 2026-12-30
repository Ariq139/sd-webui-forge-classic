"""AIMDO CUDA feasibility probe: allocate/map/evict/remap verification.

Imported lazily after PyTorch is available; never import this module during
early AIMDO initialization.
"""

from backend.memory.aimdo.safety import AimdoOwnershipError

MIB = 1024**2
_FAILED_PROBES = []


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
