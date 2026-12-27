"""One Ergo evaluation on the NeuronCores at a time, across every container that shares the compile cache."""
from contextlib import contextmanager
import fcntl
from pathlib import Path


DEFAULT_LOCK = Path("/opt/neuron-compile-cache/ergo-serving-hardware.lock")


@contextmanager
def hardware_lease(path=DEFAULT_LOCK):
    # The task runtime mounts this same host cache into every evaluator. A lock
    # under a private workspace or container /tmp would not serialize peers.
    if not path.parent.is_dir():
        raise RuntimeError("shared Trainium cache mount is required for hardware serialization")
    with path.open("a+") as lock:
        print("WAITING_FOR_HARDWARE_LEASE", path, flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            print("ACQUIRED_HARDWARE_LEASE", path, flush=True)
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
