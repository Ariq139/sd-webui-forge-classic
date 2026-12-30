"""Sequential pread scheduling without changing checkpoint dictionary order."""


def storage_order(reader, keys):
    keys = tuple(keys)
    wanted = set(keys)
    try:
        physical = tuple(key for key in reader.offset_keys() if key in wanted)
    except (AttributeError, TypeError, RuntimeError):
        return keys
    return physical if len(physical) == len(keys) and set(physical) == wanted else keys


def read_ordered(reader):
    keys = tuple(reader.keys())
    values = {key: reader.get_tensor(key) for key in storage_order(reader, keys)}
    return {key: values[key] for key in keys}


def file_signature(path):
    import os
    s = os.stat(path)
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def read_parallel(path, reader, opener, *, keys=None, expected_signature=None):
    """Two independent pread handles; no sharing a mutable reader or cursor.

    Only eager/component-owned materialization uses this path. Direct
    destination reads and destructive leaf loading retain serial ownership.
    Preserve key order and check the source identity before publishing.
    """
    from concurrent.futures import ThreadPoolExecutor
    signature = file_signature(path)
    if expected_signature is not None and signature != expected_signature:
        raise RuntimeError("Checkpoint changed before parallel read")
    keys = tuple(reader.keys() if keys is None else keys)
    ordered = storage_order(reader, keys)
    if len(ordered) < 2:
        values = {key: reader.get_tensor(key) for key in keys}
        if file_signature(path) != signature:
            raise RuntimeError("Checkpoint changed during read")
        return values

    def read_group(group):
        with opener(path) as handle:
            if file_signature(path) != signature:
                raise RuntimeError("Checkpoint changed during parallel read")
            return {key: handle.get_tensor(key) for key in group}

    midpoint = len(ordered) // 2
    first = second = None
    try:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="forge-pread") as workers:
            first = workers.submit(read_group, ordered[:midpoint])
            second = workers.submit(read_group, ordered[midpoint:])
            values = first.result()
            values.update(second.result())
    except RuntimeError as error:
        # Failure to create an optional worker is safe to retry serially;
        # read errors, changed files and other runtime errors are not.
        if "can't start new thread" not in str(error):
            raise
        # Any completed future owns its partial tensors. Drop both owners
        # before the serial fallback to avoid doubling checkpoint RAM.
        first = second = None
        values = None
    if first is None or second is None:
        if file_signature(path) != signature:
            raise RuntimeError("Checkpoint changed before serial fallback")
        values = {key: reader.get_tensor(key) for key in ordered}
    if file_signature(path) != signature:
        raise RuntimeError("Checkpoint changed during parallel read")
    return {key: values[key] for key in keys}


def parallel_pread_admitted(path):
    import psutil
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
    if not single_gpu_flag("remaining_experiments"):
        return False
    try:
        size = file_signature(path)[2]
        memory = psutil.virtual_memory()
        commit = windows_commit_headroom()
        available = min(memory.available, commit) if commit is not None else memory.available
        if size < 128 * 1024**2 or available < size + max(4 * 1024**3, memory.total // 10):
            return False
        from backend.loading.storage.checkpoint_storage import local_nonrotational
        # Two independent readers can seek against each other on an HDD
        # or contend on remote/unknown volumes. Preserve ordered pread there.
        return local_nonrotational(path)
    except (OSError, RuntimeError, ValueError):
        return False
