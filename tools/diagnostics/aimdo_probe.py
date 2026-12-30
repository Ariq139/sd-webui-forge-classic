"""Standalone AIMDO feasibility probe for a CUDA device.

Run from the repository root after installing the optional package:

    python -m pip install comfy-aimdo==0.6.2
    python tools/aimdo_probe.py --device 0

It follows upstream's initialization order (AIMDO control init before torch is
imported), initializes the selected device and prints the real
allocate/map/unpin/evict/prioritize/remap/verify feasibility result as JSON.
Exit code is 0 only when the device passes and the backend is enabled.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", type=int, default=0, help="CUDA device index to probe")
options = parser.parse_args()

from backend.memory.aimdo import runtime as aimdo_runtime

early = aimdo_runtime.initialize_early(SimpleNamespace(aimdo=True, cpu=False, loglevel="INFO"))
if not early:
    print(json.dumps({"ok": False, "stage": "early", **aimdo_runtime.status()}, indent=2, default=str))
    raise SystemExit(1)

import torch

if not torch.cuda.is_available():
    print(json.dumps({"ok": False, "stage": "cuda", "reason": "CUDA unavailable"}, indent=2))
    raise SystemExit(1)

device = torch.device("cuda", options.device)
enabled = aimdo_runtime.initialize_device(device)
status = aimdo_runtime.status()
probe = status.get("probe", {})
result = {
    "ok": bool(enabled and probe.get("ok")),
    "device": str(device),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(device),
    "total_bytes": int(torch.cuda.get_device_properties(device).total_memory),
    "probe": probe,
    "failure": status.get("failure"),
}
print(json.dumps(result, indent=2, default=str))
try:
    aimdo_runtime.shutdown()
except Exception:
    pass
raise SystemExit(0 if result["ok"] else 1)
