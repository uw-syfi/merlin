"""glm-agentx-uc-c64 plan 17: the threaded host tier's memory, one mapping per tensor, returned to the host when freed.

A tier page is 25.5 MiB. That is under glibc's 32 MiB ceiling for allocations of their own mapping, so after the first free
glibc served pages from its heap and kept them: every rank stayed at the most its DP group had ever held, and the budgets of
prefix_cache.py (which move room between groups) did not bound the host's memory (j29: +212 GiB with the tier already full).
Here a tensor's bytes are an anonymous mapping. When its last user drops it, the mapping goes to `back`, on whatever thread
that is, and `settle`, on the helper thread, keeps up to `keep` bytes of mappings for reuse (steady churn neither faults nor
unmaps) and unmaps the rest. A tensor still read by a reload is therefore never handed out again.

Who holds a tensor (all through host_tier.Lane), and what lets go of it:
- the tier: `Lane.store[hid]`, until the entry's "hdrop" runs on the helper (`_drop`);
- a reload (fill): the lists `_entry` took on the helper, in its future (`_Reload.src`), until its last wave has landed or
  "fill_cancel" has joined the copy (main thread). Each wave's copy is a blocking copy_ into the device staging, so the
  scatter behind it reads the staging, not the mapping;
- a spill: `copy_wave`'s items, until that call returns on the helper; its blocking copy_ writes the mapping, and the device
  gather behind it writes device memory only;
- an export: nothing. It copies device outputs into the hand-off arena, which is not made of these mappings.
An entry dropped while a reload holds it keeps its bytes until that reload has landed: at most one long entry at a time per
rank, ~3.9 GiB, outside the budgets and the kept memory.
host_tier.churn checks this on every prefill rank at start-up.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import mmap
from collections import deque


class _Lease:
    """One use of a mapping: a ctypes array over it, which torch.frombuffer holds for as long as any view of the tensor
    lives (it does not hold a Python class's __buffer__); its end returns the mapping."""

    def __del__(self):
        self.back.append(self.mem)


def _lease(n: int):
    return type("Lease", (_Lease, ctypes.c_char * n), {})


class HostBuffers:
    """A rank's mappings. `tensor` and `settle` on one thread at a time (the rank's helper); a tensor may die on any."""

    def __init__(self, keep: int):
        self.keep = int(keep)
        self.back: deque = deque()  # mappings whose tensors are gone, not settled yet
        self.free: dict[int, list] = {}  # bytes -> the mappings kept for reuse
        self.kinds: dict[int, type] = {}  # bytes -> its `_lease`
        self.kept = 0  # their bytes
        self.stats = dict(mapped=0, reused=0, unmapped=0)

    def tensor(self, shape, dtype):
        """An uninitialized CPU tensor (torch.empty's contract)."""
        import torch

        n = math.prod(shape) * dtype.itemsize
        self.settle()
        if self.free.get(n):
            mem = self.free[n].pop()
            self.kept -= n
            self.stats["reused"] += 1
        else:
            mem = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            with contextlib.suppress(OSError):  # (a kernel without them: 4 KiB pages)
                mem.madvise(mmap.MADV_HUGEPAGE)  # (fewer faults per page, on the helper: a write 14 -> 8 ms, CPU)
            self.stats["mapped"] += 1
        if n not in self.kinds:
            self.kinds[n] = _lease(n)
        use = self.kinds[n].from_buffer(mem)
        use.mem, use.back = mem, self.back
        return torch.frombuffer(use, dtype=dtype).reshape(tuple(shape))

    def settle(self) -> None:
        while self.back:
            mem = self.back.popleft()
            n = len(mem)
            if self.kept + n <= self.keep:
                self.free.setdefault(n, []).append(mem)
                self.kept += n
            else:  # (unmapped as `mem` goes; not close(), which a lease still in its __del__ would refuse)
                self.stats["unmapped"] += 1
            del mem
