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
