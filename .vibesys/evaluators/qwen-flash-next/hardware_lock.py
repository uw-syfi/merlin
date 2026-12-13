"""Serialize evaluations that use the same Trainium chips (the GLM evaluator's lease, made per chip).

vibesys-cli gives a job disjoint NeuronCores (NEURON_RT_VISIBLE_CORES), so jobs on different chips may run side by
side: up to eight one-replica checks of a 2-chip deployment task at once. The lease takes one flock per chip of the
job's allocation, in chip order (no deadlock), under the shared persistent cache every evaluator of this image mounts;
a measure (the whole node) therefore waits for every check that holds a chip, and checks on disjoint chips never wait
for each other.
"""
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path


DEFAULT_DIR = Path("/opt/neuron-compile-cache")
ALL_CHIPS = range(16)


@contextmanager
def hardware_lease(chips=ALL_CHIPS, directory=DEFAULT_DIR):
    # The task runtime mounts this same host cache into every evaluator. A lock
    # under a private workspace or container /tmp would not serialize peers.
    directory = Path(directory)
    if not directory.is_dir():
        raise RuntimeError("shared Trainium cache mount is required for hardware serialization")
    chips = sorted(set(chips))
    with ExitStack() as stack:
        print("WAITING_FOR_HARDWARE_LEASE chips", chips, directory, flush=True)
        for chip in chips:
            lock = stack.enter_context((directory / f"qwen-serving-hardware.chip{chip:02d}.lock").open("a+"))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            stack.callback(fcntl.flock, lock.fileno(), fcntl.LOCK_UN)
        print("ACQUIRED_HARDWARE_LEASE chips", chips, flush=True)
        yield
