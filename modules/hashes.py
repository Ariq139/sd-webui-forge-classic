import hashlib
import os.path

import modules.cache
from modules import shared
from backend.loading.storage.file_identity import cached_sha256, get_or_hash, stable_sha256
from backend.performance.preparation_timing import phase

dump_cache = modules.cache.dump_cache
cache = modules.cache.cache


def calculate_sha256_real(filename: os.PathLike):
    return stable_sha256(filename)[0]


calculate_sha256 = calculate_sha256_real


def sha256_from_cache(filename: os.PathLike, title: str, use_addnet_hash=False):
    # Keep the public title argument and the two cache namespaces. A title
    # is not a file identity; legacy mtime-only records cannot be trusted.
    records = cache("hashes-addnet") if use_addnet_hash else cache("hashes")
    return cached_sha256(records, filename)


def sha256(filename: os.PathLike, title: str, use_addnet_hash=False):
    records = cache("hashes-addnet") if use_addnet_hash else cache("hashes")

    def calculate(path):
        print(f"Calculating sha256 for {path}: ", end="", flush=True)
        with phase("hash/exact file read"):
            result = stable_sha256(path)
        print(result[0])
        return result

    return get_or_hash(records, filename, allow_hash=not shared.cmd_opts.no_hashing, calculate=calculate)


def addnet_hash_safetensors(b):
    """kohya-ss hash for safetensors from https://github.com/kohya-ss/sd-scripts/blob/main/library/train_util.py"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(offset)
    for chunk in iter(lambda: b.read(blksize), b""):
        hash_sha256.update(chunk)

    return hash_sha256.hexdigest()
