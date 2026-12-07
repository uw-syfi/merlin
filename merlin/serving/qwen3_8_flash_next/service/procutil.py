"""Linux process plumbing for a clean group shutdown: prctl flags, descendant sweep, reaping, tracker stop."""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import time

PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36


def _prctl(option: int, arg: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(option, ctypes.c_ulong(arg), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def set_parent_death_signal(sig: int) -> None:
    """Deliver `sig` to this process when its parent (the supervisor's main thread) exits."""
    _prctl(PR_SET_PDEATHSIG, int(sig))


def set_child_subreaper() -> None:
    """Orphaned descendants are re-parented to this process (so it can kill and reap them) instead of init."""
    _prctl(PR_SET_CHILD_SUBREAPER, 1)


def process_table() -> dict[int, tuple[int, int, str]]:
    """pid -> (ppid, pgrp, state) for every visible process."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                stat = f.read().decode("latin-1")
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2 :].split()
        try:
            table[int(name)] = (int(fields[1]), int(fields[2]), fields[0])
        except (IndexError, ValueError):
            continue
    return table


def descendants(root: int, table: dict | None = None) -> list[int]:
    table = process_table() if table is None else table
    children: dict[int, list[int]] = {}
    for pid, (ppid, _, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = [], list(children.get(root, []))
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo.extend(children.get(pid, []))
    return out


def group_members(pgid: int, table: dict | None = None) -> list[int]:
    table = process_table() if table is None else table
    return [pid for pid, (_, pgrp, _) in table.items() if pgrp == pgid]


def reap_children() -> list[tuple[int, int]]:
    """Reap every already-exited child (non-blocking). Only call once no multiprocessing.Process is polled."""
    reaped = []
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
        reaped.append((pid, status))
    return reaped


def sweep_descendants(deadline: float) -> dict:
    """SIGKILL every remaining descendant (re-parented orphans included, thanks to the subreaper flag) and reap
    until no descendant and no member of our process group other than ourselves is left, or until `deadline`."""
    me, pgid = os.getpid(), os.getpgrp()
    killed: set[int] = set()
    reaped: list[int] = []
    while True:
        reaped += [pid for pid, _ in reap_children()]
        table = process_table()
        targets = set(descendants(me, table))
        if pgid == me:  # we lead the group (evaluator: new session): every other member is ours to stop
            targets |= set(group_members(pgid, table))
        targets.discard(me)
        if not targets:
            break
        for pid in targets:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
            killed.add(pid)
        if time.monotonic() > deadline:
            break
        time.sleep(0.02)
    reaped += [pid for pid, _ in reap_children()]
    table = process_table()
    left = set(descendants(me, table))
    if pgid == me:
        left |= set(group_members(pgid, table))
    left.discard(me)
    return dict(killed=sorted(killed), reaped=sorted(reaped), remaining=sorted(left))


def run_multiprocessing_exit_finalizers() -> None:
    """The non-blocking first stage of multiprocessing's normal exit (os._exit skips it): close our queue feeders
    and unlink/unregister our named semaphores, so the resource tracker has nothing left to clean up."""
    from multiprocessing import util

    with contextlib.suppress(Exception):
        util._run_finalizers(0)


def stop_resource_tracker(timeout: float) -> dict | None:
    """Stop multiprocessing's resource tracker (it ignores SIGTERM and lives until every holder of its pipe has
    exited): close our end so it cleans up and exits, then reap it. A tracker that does not exit in time is left
    to `sweep_descendants`."""
    from multiprocessing import resource_tracker

    tracker = resource_tracker._resource_tracker
    pid = getattr(tracker, "_pid", None)
    if pid is None:
        return None
    try:
        tracker._stop(use_blocking_lock=False, wait_timeout=timeout)
    except TypeError:  # older signature without a timeout: close our end ourselves and poll
        fd = getattr(tracker, "_fd", None)
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
            tracker._fd = None
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                if os.waitpid(pid, os.WNOHANG)[0]:
                    break
            except ChildProcessError:
                break
            time.sleep(0.02)
    except Exception as e:  # noqa: BLE001 - never let tracker cleanup abort the shutdown
        return dict(pid=pid, error=f"{type(e).__name__}: {e}")
    alive = True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        alive = False
    return dict(pid=pid, exited=not alive)
