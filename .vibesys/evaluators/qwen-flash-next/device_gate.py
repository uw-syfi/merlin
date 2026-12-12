"""Infrastructure gate (campaign evaluator v7): wait until NeuronCores are released before using them. (The GLM
evaluator's device_gate.py; the Qwen copy can restrict the gate to the job's allocated chips.)

Why (rounds 4 and 6, run round6-opus55-20261028-03): VibeSys cancels an implementer's advisory evaluation when the
implementer turn reaches its fixed 2 h bound. The killed evaluator releases the shared flock at once, but the
service ranks it started can hold NeuronCores for some seconds more. The next queued evaluation acquired the lock
and its service failed with "Logical Neuron Core(s) not available ... (cores busy, ret=-16)".

The shared lock therefore does not prove idleness. Every Neuron core's driver-reported device memory
(sysfs stats/memory_usage/device_mem/total, visible inside the evaluator container) does: a loaded engine rank
holds ~18 GB per core, an idle core a few KB. Before the seam and before each service launch, this gate waits until
every core is at or below IDLE_BYTES on CONSECUTIVE checks, then records what it saw.

This changes no gate, workload, warmup or metric. If the counters are unreadable it records that and proceeds
(the previous behavior). If cores stay busy past the timeout it records that and proceeds; the runtime then fails
exactly as before.
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

PATTERN = "/sys/class/neuron_device/neuron*/neuron_core*/stats/memory_usage/device_mem/total"
IDLE_BYTES = 256 * 2**20
CONSECUTIVE = 3
INTERVAL_S = 5.0
TIMEOUT_S = 900.0


def _device(f):
    import re
    m = re.search(r"/neuron(\d+)/neuron_core\d+/", f)
    return int(m.group(1)) if m else -1


def busy_cores(pattern=PATTERN, idle_bytes=IDLE_BYTES, devices=None):
    """(cores_seen, busy core files, max bytes); a value that cannot be read counts as busy. `devices` restricts the
    gate to those chips (the job's allocation; other jobs may hold the rest of the node)."""
    files = sorted(f for f in glob.glob(pattern) if devices is None or _device(f) in devices)
    busy, peak = [], 0
    for f in files:
        try:
            value = int(Path(f).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            busy.append(f)
            continue
        peak = max(peak, value)
        if value > idle_bytes:
            busy.append(f)
    return len(files), busy, peak


def busy_devices(pattern=PATTERN, idle_bytes=IDLE_BYTES):
    """(sorted device indices N of /sys/class/neuron_device/neuronN with any core above idle_bytes, counter files
    seen); an unreadable counter counts its device as busy. Used by the AgentX chip-occupancy audit."""
    import re
    files = sorted(glob.glob(pattern))
    busy = set()
    for f in files:
        m = re.search(r"/neuron(\d+)/neuron_core\d+/", f)
        dev = int(m.group(1)) if m else -1
        try:
            if int(Path(f).read_text().split()[0]) > idle_bytes:
                busy.add(dev)
        except (OSError, ValueError, IndexError):
            busy.add(dev)
    return sorted(busy), len(files)


def wait_released(record, *, pattern=PATTERN, idle_bytes=IDLE_BYTES, consecutive=CONSECUTIVE,
                  interval_s=INTERVAL_S, timeout_s=TIMEOUT_S, sleep=time.sleep, clock=time.monotonic, devices=None):
    """Wait for idle cores (of `devices`, default all), write `record` (JSON), and return the summary dict. Never
    raises on busy cores."""
    t0 = clock()
    streak, samples = 0, []
    while True:
        seen, busy, peak = busy_cores(pattern, idle_bytes, devices)
        samples.append(dict(t_s=round(clock() - t0, 2), cores_seen=seen, busy=len(busy), max_bytes=peak))
        if seen == 0:
            outcome = "counters_unavailable"
            break
        streak = streak + 1 if not busy else 0
        if streak >= consecutive:
            outcome = "released"
            break
        if clock() - t0 >= timeout_s:
            outcome = "timeout_still_busy"
            break
        sleep(interval_s)
    summary = dict(gate="device_release_v7", devices=None if devices is None else sorted(devices), outcome=outcome,
                   waited_s=round(clock() - t0, 2),
                   checks=len(samples), idle_bytes=idle_bytes, consecutive=consecutive,
                   busy_at_first_check=samples[0]["busy"], samples=samples[-40:])
    Path(record).write_text(json.dumps(summary, indent=2) + "\n")
    return summary
