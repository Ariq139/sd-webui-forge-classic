import threading
import collections


# reference: https://gist.github.com/vitaliyp/6d54dd76ca2c3cdfc1149d33007dc34a
class FIFOLock(object):
    def __init__(self):
        self._lock = threading.Lock()
        self._inner_lock = threading.Lock()
        self._pending_threads = collections.deque()

    def acquire(self, blocking=True):
        with self._inner_lock:
            lock_acquired = not self._pending_threads and self._lock.acquire(False)
            if lock_acquired:
                return True
            elif not blocking:
                return False

            release_event = threading.Event()
            self._pending_threads.append(release_event)

        try:
            release_event.wait()
        except BaseException:
            with self._inner_lock:
                if release_event.is_set():
                    # The lock was handed to this waiter. Do not strand it
                    # if the wait is interrupted before the caller enters.
                    self._release_next()
                else:
                    self._pending_threads.remove(release_event)
            raise
        return True

    def _release_next(self):
        if self._pending_threads:
            # Hand ownership directly to the oldest waiter. Keep the
            # underlying lock held so a new arrival cannot overtake it.
            self._pending_threads.popleft().set()
        else:
            self._lock.release()

    def release(self):
        with self._inner_lock:
            self._release_next()

    __enter__ = acquire

    def __exit__(self, t, v, tb):
        self.release()
