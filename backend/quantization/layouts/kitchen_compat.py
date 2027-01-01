"""Audited Comfy-Kitchen contracts, not an unrestricted minimum version.

0.2.43 through 0.2.45 retain the native row producer and CUTLASS call
signatures used here as 0.2.40, but introduce resident-only metadata.
0.2.45 retains the .44 packed-layout and small-M interfaces. Newly
re-enabled fast paths stay experimental until device validation.
"""
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

AUDITED_RELEASES = frozenset(("0.2.40", "0.2.43", "0.2.44", "0.2.45"))
AUDITED_RESIDENT_RELEASES = AUDITED_RELEASES - {"0.2.40"}


@lru_cache(maxsize=1)
def installed_release():
    try:
        return version("comfy-kitchen")
    except PackageNotFoundError:
        return None


def compatible_release(release, experimental=False):
    return release == "0.2.40" or (experimental and release in AUDITED_RELEASES)


def native_abi_enabled():
    from backend.args import args
    return compatible_release(installed_release(), bool(
        getattr(args, "experimental_performance", False)
        and not getattr(args, "disable_auto_performance", False)
        and not getattr(args, "deterministic", False)))


def resident_abi_enabled():
    return native_abi_enabled() and installed_release() in AUDITED_RESIDENT_RELEASES


def canonical_int8_params(params):
    return not getattr(params, "transposed", False) and not getattr(params, "tiled", False)
