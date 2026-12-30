"""One registration owner for a complete coalesced CPU projection allocation."""


class ProjectionPins:
    def __init__(self):
        self.groups = {}

    def register(self, keys, owner, pinned, pin):
        keys = tuple(keys)
        if len(keys) < 2 or len(set(keys)) != len(keys) or any(k in pinned for k in keys):
            return False
        if not pin(owner):
            return False
        group = (keys, owner)
        for key in keys:
            self.groups[key] = group
            pinned.add(key)
        return True

    def release(self, key, pinned, unpin):
        group = self.groups.get(key)
        if group is None:
            return False
        keys, owner = group
        if not unpin(owner):
            # Preserve registration owner and all keys until cleanup can succeed.
            from backend.memory.transfer.pin_ranges import HostUnregisterError
            raise HostUnregisterError(f"Unable to unregister coalesced weight storage: {key}")
        for member in keys:
            del self.groups[member]
            pinned.remove(member)
        return True
