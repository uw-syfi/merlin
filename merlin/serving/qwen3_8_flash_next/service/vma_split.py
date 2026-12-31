"""Plan 164: long-lived multi-GB shared mappings split into chunk-sized VMAs (FLASHNEXT_PD_ARENA_SPLIT_MB; default off;
the served deployment's vma_split_mb: 64 MiB).

Why. The harness's memory Sampler reads /proc/<pid>/smaps_rollup of every service process (pd16_job; ~0.5 s a
process). The kernel walks the process's page tables under its mmap_lock held for read, and lets a queued writer in
only between two VMAs (show_smaps_rollup: mmap_lock_is_contended). A 20 GB hand-off arena is ONE VMA, so a writer
(brk, mmap, munmap, mprotect of any thread) that arrives during its walk waits for the rest of it (0.1-0.5 s with
12-24 GB resident), and every later mmap_lock reader of the process (runtime and DMA paths) queues behind the writer:
j766's 9 stall ranks lost 2.1-3.1 ms per decode step to it (plan 95, the profiler's comment 2026-12-18 08:43Z).

What. With FLASHNEXT_PD_ARENA_SPLIT_MB=M, every other M MiB piece of such a mapping gets MADV_DONTDUMP: neighbouring
pieces then differ in one VMA flag (VM_DONTDUMP), so the kernel keeps them apart and a walk yields after at most M
MiB (CPU, 16 GiB memfd: a writer's wait p50 / max 323 / 692 ms whole, 18.6 / 34.2 ms at 64 MiB; the rwsem hand-off
leaves a 10-20 ms floor at HZ=100). MADV_DONTDUMP only keeps those pages out of core dumps (the ranks run with
ulimit -c 0); the pages, their sharing, placement, THP eligibility and the Pss / Rss sums the memory guard reads are
unchanged (tests/test_vma_split.py). Mappings below MIN_CHUNKS pieces stay whole (their walk is already short).
Callers: pd_arena.Arena.map (the hand-off arenas: supervisor and ranks; the supervisor's prompt slab), prompt_slab's
SlabReader and the host PLE table's shards (neuron/engine/ple_host.HostNgramTable). A P/D profile's vma_split_mb
(AgentXPD16Profile) reaches the ranks as the variable (profiles.RANK_ENV) and the supervisor's own mappings as a
parameter (supervisor.make_arenas: chunk_bytes(default=...)); a set variable wins on both sides.
"""

from __future__ import annotations

import mmap
import os
import sys

SPLIT_ENV = "FLASHNEXT_PD_ARENA_SPLIT_MB"  # MiB per piece; "0" / unset: off (one VMA per mapping, as before)
MADV_DONTDUMP = getattr(mmap, "MADV_DONTDUMP", 16)
MIN_CHUNKS = 4  # a mapping of fewer pieces stays whole
MiB = 1 << 20

STATS = dict(mappings=0, pieces=0, errors=[])  # this process's splits (errors: the first few, also logged)


def chunk_bytes(env=None, default=None) -> int:
    """The piece size in bytes from FLASHNEXT_PD_ARENA_SPLIT_MB (whole MiB; set, even to "", it wins), else from
    `default` (whole MiB; None: off), 0 when off. Raises ValueError on a value that is not a whole number of MiB >= 0."""
    v = (os.environ if env is None else env).get(SPLIT_ENV)
    v = str(v if v is not None else "" if default is None else default).strip()
    if not v:
        return 0
    try:
        mb = int(v)
    except ValueError:
        raise ValueError(f"{SPLIT_ENV}={v!r}: a whole number of MiB (0 or unset: off)") from None
    if mb < 0:
        raise ValueError(f"{SPLIT_ENV}={v!r}: a whole number of MiB (0 or unset: off)")
    return mb * MiB


def split(mm, nbytes: int | None = None, chunk: int | None = None, log=None) -> int:
    """Split mapping `mm` (an mmap.mmap; its first `nbytes`, default all of it) into `chunk`-byte VMAs (default:
    chunk_bytes()) by MADV_DONTDUMP on every other piece. Returns the pieces the mapping now spans (1: left whole:
    off, too small, or the first madvise failed). Never raises on a refused madvise: the mapping stays usable
    (partly split), the error is logged and kept in STATS."""
    chunk = chunk_bytes() if chunk is None else int(chunk)
    n = len(mm) if nbytes is None else min(int(nbytes), len(mm))
    if chunk <= 0 or n < MIN_CHUNKS * chunk:
        return 1
    pieces = -(-n // chunk)
    for off in range(chunk, n, 2 * chunk):
        try:
            mm.madvise(MADV_DONTDUMP, off, min(chunk, n - off))
        except (OSError, ValueError) as e:
            pieces = off // chunk  # the pieces before `off`; the rest stays one VMA with the piece before it
            msg = f"{SPLIT_ENV}: madvise(MADV_DONTDUMP) at {off} of a {n} B mapping failed ({e}); {pieces} VMAs"
            if len(STATS["errors"]) < 4:
                STATS["errors"].append(msg)
            if log is None:
                print(msg, file=sys.stderr, flush=True)
            else:
                log(msg)
            break
    if pieces > 1:
        STATS["mappings"] += 1
        STATS["pieces"] += pieces
    return pieces
