import threading
import diskcache
import os

from modules.paths import data_path
from backend.loading.storage.file_identity import file_identity

cache_lock = threading.Lock()
cache_dir = os.environ.get("SD_WEBUI_CACHE_DIR", os.path.join(data_path, "cache"))
caches = {}


dump_cache = lambda: None
"""does nothing since diskcache"""


def cache(subsection):
    """
    Retrieves or initializes a cache for a specific subsection.

    Parameters:
        subsection (str): The subsection identifier for the cache.

    Returns:
        diskcache.Cache: The cache data for the specified subsection.
    """

    cache_obj = caches.get(subsection)
    if not cache_obj:
        with cache_lock:
            cache_obj = caches.get(subsection)
            if not cache_obj:
                cache_obj = diskcache.Cache(os.path.join(cache_dir, subsection))
                caches[subsection] = cache_obj

    return cache_obj


def cached_data_for_file(subsection, title, filename, func):
    """Cache a derived value only for the same file and revision."""
    existing_cache = cache(subsection)
    identity = file_identity(filename)
    key = ("file-v2", title, identity[0])
    entry = existing_cache.get(key)
    if entry and entry.get("identity") == identity and "value" in entry:
        return entry["value"]

    value = func()
    if value is None:
        return None
    if file_identity(filename) != identity:
        raise OSError("File changed while reading cached metadata")
    existing_cache[key] = {"identity": identity, "value": value}
    dump_cache()
    return value
