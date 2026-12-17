"""Host-RAM budget of the P/D deployment (plan 62): the prefill pools' host KV tier sized at ready from measured memory,
and the per-rank host-memory report that says where the rest goes.

Guard. The evaluator caps the service tree's private memory (Pss_Anon + Pss_Shmem of every process, pd16_job's
`host_private`) at 1,400 GB. The tiers are the only part that grows by design, so once every pool is ready (weights
loaded, regions warmed, self-tests run, tiers still empty) the supervisor measures the tree and gives each tier rank

    tier = min(reservation, floor_to_unit((cap - margin - reserve - staging - arenas - private_ready) / tier_ranks))

  cap            1,400 GB (FLASHNEXT_HOST_RAM_CAP_GB)
  margin         60 GB kept free (FLASHNEXT_HOST_RAM_MARGIN_GB)
  reserve        serving-time growth of everything but the tiers and arenas (scheduler tries, request records,
                 staging, allocator churn), 60 GB (FLASHNEXT_HOST_RESERVE_GB); job 224 grew ~360 GB of
                 non-tier non-arena private memory by its peak (the plan's residual) from what ready shows
  staging        async-restore staging buffers not yet allocated at ready (0 unless the async restore is on)
  arenas         the hand-off arenas' full size (memfd; committed as they fill, so mostly absent at ready)
  private_ready  the tree's private bytes at ready (the arenas' committed pages included: counted twice, on the safe
                 side; the tiers' self-test pages too)
  tier_ranks     prefill ranks holding a tier (32 in AGENTX_PD16)
  reservation    the engine's arena reservation per rank (EngineConfig.host_kv_bytes): address space only, pages are
                 committed on first write, so reserving 32 GiB costs nothing until the tier fills

The result goes to every prefill rank as one record (op `host_cap`) before the first request; every rank applies it
at the same step boundary (HostTier.set_cap on each DP group's tier, the engine's HostKV.set_cap), so the replicated
bookkeeping stays identical. A guard below the profile's starting cap lowers the tier and says so.

Report. `rank_memory()` (each rank, at ready): /proc/self/status and smaps_rollup, glibc's mallinfo2 (bytes in use,
bytes free inside the arenas: retained after warm-up, returned by malloc_trim), the anonymous mappings by kind
([heap], large anonymous mmaps, the rest), Python's allocator blocks and gc objects, the thread count. With
FLASHNEXT_MALLOC_TRIM=1 the rank calls malloc_trim(0) after warm-up and reports both sides (the guard measures after
it); FLASHNEXT_MALLOC_ARENA_MAX=N caps glibc's arenas from the rank's spawn (a rank runs ~90 threads). Job 224's ranks
held ~5.6 GB of private memory each after warm-up (j90: 0.6 GB after the weights, 6.2 GB after warm-up).

Malloc policy (plan 67). A profile may fix its ranks' glibc policy (AGENTX_PD16: at most 4 arenas, a fixed 4 MiB mmap
threshold): the supervisor spawns the ranks under `malloc_policy` (GLIBC_TUNABLES from their exec, mallopt as the
fallback) and every rank then trims (gc + malloc_trim) after each warm-up shape and at ready, before the guard
measures. FLASHNEXT_MALLOC_POLICY=0 turns it off.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import sys

from . import procutil

GB = 10**9
GiB = 1 << 30
CAP_GB = 1400.0
MARGIN_GB = 60.0
RESERVE_GB = 60.0
GUARD_ENV = "FLASHNEXT_HOST_GUARD"  # "0": keep the profile's starting tier (no host_cap record)
TRIM_ENV = "FLASHNEXT_MALLOC_TRIM"


def _env_gb(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


def guard_enabled() -> bool:
    return os.environ.get(GUARD_ENV, "1") != "0"


def guard_params(profile=None) -> dict:
    """The guard's cap / margin / reserve (bytes). The reserve: FLASHNEXT_HOST_RESERVE_GB when set (an override),
    else the deployment profile's host_reserve_gb (AGENTX_PD16: 95, plan 67), else RESERVE_GB."""
    reserve = getattr(profile, "host_reserve_gb", None)
    return dict(cap=_env_gb("FLASHNEXT_HOST_RAM_CAP_GB", CAP_GB) * GB,
                margin=_env_gb("FLASHNEXT_HOST_RAM_MARGIN_GB", MARGIN_GB) * GB,
                reserve=_env_gb("FLASHNEXT_HOST_RESERVE_GB", RESERVE_GB if reserve is None else reserve) * GB)


def guard(private_ready: float, *, arenas: float, tier_ranks: int, unit_bytes: int, reservation: int,
          state_units: int, cap: float = CAP_GB * GB, margin: float = MARGIN_GB * GB, reserve: float = RESERVE_GB * GB,
          staging: float = 0.0) -> dict:
    """The tier per rank (bytes, whole units) and every term of the arithmetic (bytes). `cap_units` is clamped to
    [2 state_units + 2, reservation // unit_bytes]: a tier smaller than that holds no useful entry (`floor` says when
    the clamp lifted it, `ceiling` when the reservation cut it)."""
    assert tier_ranks > 0 and unit_bytes > 0, (tier_ranks, unit_bytes)
    free = cap - margin - reserve - staging - arenas - private_ready
    per_rank = free / tier_ranks
    units = int(max(per_rank, 0.0)) // unit_bytes
    lo, hi = 2 * state_units + 2, int(reservation) // unit_bytes
    out = dict(cap=cap, margin=margin, reserve=reserve, staging=staging, arenas=arenas, private_ready=private_ready,
               tier_ranks=tier_ranks, unit_bytes=unit_bytes, free=free, per_rank=per_rank,
               cap_units=min(max(units, lo), hi), floor=units < lo, ceiling=units > hi)
    out["tier_bytes"] = out["cap_units"] * unit_bytes
    out["peak_private"] = private_ready + reserve + staging + arenas + tier_ranks * out["tier_bytes"]
    return out


def fmt_guard(g: dict) -> str:
    gb = lambda x: f"{x / GB:.1f}"  # noqa: E731
    note = " (raised to the floor)" if g["floor"] else (" (cut to the reservation)" if g["ceiling"] else "")
    return (f"host tier guard: ({gb(g['cap'])} cap - {gb(g['margin'])} margin - {gb(g['reserve'])} reserve - "
            f"{gb(g['staging'])} staging - {gb(g['arenas'])} arenas - {gb(g['private_ready'])} private at ready) / "
            f"{g['tier_ranks']} ranks = {gb(g['per_rank'])} GB -> {g['cap_units']} units of {g['unit_bytes']} B = "
            f"{g['tier_bytes'] / GiB:.2f} GiB per rank{note}; peak private <= {gb(g['peak_private'])} GB")


def apply_host_cap(sched, units: int) -> dict:
    """Record op host_cap on every rank of a prefill pool, at its step boundary: each DP group's HostTier drops host
    entries (victim order) down to the cap and takes it, then the rank's own store (Engine.host_set_cap) and the
    scheduler's host_layout. Identical on every rank: the replicated bookkeeping stays identical. Ignored (None)
    when the pool has no tier."""
    if sched.host_layout is None:
        return None
    units = int(units)
    reserve = sched.host_layout.get("reserve_units", sched.host_layout["cap_units"])
    if not sched.host_layout["state_units"] < units <= reserve:
        raise ValueError(f"host_cap {units} units outside ({sched.host_layout['state_units']}, {reserve}]")
    drops = sum(tr.host.set_cap(units) for tr in sched.tries if tr.host is not None)
    sched.eng.host_set_cap(units)
    sched.host_layout = dict(sched.host_layout, cap_units=units)
    return dict(cap_units=units, drops=drops)


def pool_tier_layouts(groups, ready) -> list:
    """[(group, host_layout)] of the prefill groups whose engines report a host tier."""
    return [(g, (ready[g.index] or {}).get("host_layout")) for g in groups
            if g.role == "prefill" and (ready[g.index] or {}).get("host_layout")]


# ---------------------------------------------------------------------------------------------- /proc readers
def private_bytes(pid: int) -> int:
    """Pss_Anon + Pss_Shmem of one process (0 when it is gone)."""
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            txt = f.read()
    except OSError:
        return 0
    n = 0
    for line in txt.splitlines():
        if line.startswith(("Pss_Anon:", "Pss_Shmem:")):
            n += int(line.split()[1]) * 1024
    return n


def tree_private_bytes(root: int | None = None) -> tuple[int, int]:
    """(private bytes, processes) of `root` (default: this process) and its descendants."""
    root = os.getpid() if root is None else root
    pids = [root, *procutil.descendants(root)]
    return sum(private_bytes(p) for p in pids), len(pids)


def _kv_kb(path: str, keys) -> dict:
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in keys:
                    out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def _kv_count(path: str, key: str) -> int | None:
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k == key:
                    return int(v.split()[0])
    except OSError:
        pass
    return None


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in
                ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks",
                 "keepcost")]


def mallinfo() -> dict | None:
    """glibc mallinfo2 summed over every malloc arena: arena (bytes the arenas hold from the OS), mmapped (chunks
    mmapped on their own), in_use (uordblks), free (fordblks: free inside the arenas, retained), keepcost. None
    without glibc >= 2.33."""
    try:
        libc = ctypes.CDLL(None)
        f = libc.mallinfo2
    except (OSError, AttributeError):
        return None
    f.restype = _Mallinfo2
    m = f()
    return dict(arena=m.arena, mmapped=m.hblkhd, in_use=m.uordblks, free=m.fordblks, keepcost=m.keepcost)


ARENA_ENV = "FLASHNEXT_MALLOC_ARENA_MAX"  # e.g. "4": cap glibc's malloc arenas (one per contending thread otherwise)
M_ARENA_MAX = -8  # mallopt parameter
# Plan 67: the malloc policy of a profile's rank processes (AgentXPD16Profile.malloc_arena_max / malloc_mmap_threshold).
# In j107 (plan 17's A/B, this image) glibc's defaults left 7.93 GB of anonymous memory per rank at ready, the policy
# 5.34: long-lived, rarely written 4-32 MiB buffers took arena pages that earlier transients had dirtied (pages inside
# live chunks: malloc_trim cannot return them); with a fixed 4 MiB threshold they get fresh mmaps instead.
MMAP_ENV = "FLASHNEXT_MALLOC_MMAP_THRESHOLD"  # bytes: mallopt(M_MMAP_THRESHOLD) (fixed; glibc's own one slides up)
WARM_TRIM_ENV = "FLASHNEXT_MALLOC_WARM_TRIM"  # "1": gc + malloc_trim(0) after every warm-up shape and at ready
POLICY_ENV = "FLASHNEXT_MALLOC_POLICY"  # "0": no policy (glibc's defaults) whatever the profile says
M_MMAP_THRESHOLD = -3
TUNABLES = "GLIBC_TUNABLES"
_TUNABLE_NAMES = ("glibc.malloc.arena_max=", "glibc.malloc.mmap_threshold=")


def malloc_policy_env(profile, env=None) -> dict:
    """The environment that gives spawned rank processes the profile's malloc policy ({} for a profile without one,
    or with FLASHNEXT_MALLOC_POLICY=0): GLIBC_TUNABLES (glibc applies it before the child's first malloc; the caller's
    own tunables are kept), the FLASHNEXT_ values apply_malloc_env reads (mallopt, the fallback) and the warm-up trims.
    FLASHNEXT_MALLOC_ARENA_MAX / FLASHNEXT_MALLOC_MMAP_THRESHOLD already in `env` win over the profile's values (a
    profile without a policy keeps impl-62's knob as it was: the rank's own mallopt only)."""
    env = os.environ if env is None else env
    arena, mmap = getattr(profile, "malloc_arena_max", None), getattr(profile, "malloc_mmap_threshold", None)
    if env.get(POLICY_ENV) == "0" or not (arena or mmap):
        return {}
    arena, mmap = int(env.get(ARENA_ENV) or arena or 0), int(env.get(MMAP_ENV) or mmap or 0)
    tun = [t for t in (env.get(TUNABLES) or "").split(":") if t and not t.startswith(_TUNABLE_NAMES)]
    out = {WARM_TRIM_ENV: "1"}
    if arena:
        out[ARENA_ENV] = str(arena)
        tun.append(f"{_TUNABLE_NAMES[0]}{arena}")
    if mmap:
        out[MMAP_ENV] = str(mmap)
        tun.append(f"{_TUNABLE_NAMES[1]}{mmap}")
    out[TUNABLES] = ":".join(tun)
    return out


@contextlib.contextmanager
def malloc_policy(profile, log=None):
    """While the caller spawns rank processes (spawn context: each child execs with this environment), os.environ
    holds the profile's policy (malloc_policy_env); this process applies it too (mallopt). Afterwards os.environ is
    restored, so this process's later children keep glibc's defaults. Yields the policy's environment ({}: none)."""
    env = malloc_policy_env(profile)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    if env:
        applied = apply_malloc_env(strip=False)
        if log is not None:
            log(f"rank malloc policy: {TUNABLES}={env[TUNABLES]} (+ warm-up trims); this process: {applied}")
    try:
        yield env
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def apply_malloc_env(strip: bool = True) -> dict | None:
    """In this process: FLASHNEXT_MALLOC_ARENA_MAX=N: mallopt(M_ARENA_MAX, N) (a rank calls it at spawn, before its
    runtime threads allocate); FLASHNEXT_MALLOC_MMAP_THRESHOLD=B: mallopt(M_MMAP_THRESHOLD, B). With `strip`, the
    policy's entries leave GLIBC_TUNABLES (glibc applied them at this process's exec), so the rank's own children
    (neuronx-cc) start with glibc's defaults. Returns {"arena_max": N, "mmap_threshold": B} of what mallopt took, None
    when neither is set (or without glibc)."""
    want = {"arena_max": (ARENA_ENV, M_ARENA_MAX), "mmap_threshold": (MMAP_ENV, M_MMAP_THRESHOLD)}
    out = {}
    for name, (key, param) in want.items():
        v = os.environ.get(key)
        if not v:
            continue
        try:
            if ctypes.CDLL(None).mallopt(ctypes.c_int(param), ctypes.c_int(int(v))):
                out[name] = int(v)
        except (OSError, AttributeError):
            return None
    if strip and os.environ.get(TUNABLES):
        rest = ":".join(t for t in os.environ[TUNABLES].split(":") if t and not t.startswith(_TUNABLE_NAMES))
        if rest:
            os.environ[TUNABLES] = rest
        else:
            del os.environ[TUNABLES]
    return out or None


def warm_trims() -> bool:
    return os.environ.get(WARM_TRIM_ENV) == "1"


def malloc_trim() -> bool:
    try:
        return bool(ctypes.CDLL(None).malloc_trim(ctypes.c_size_t(0)))
    except (OSError, AttributeError):
        return False


def malloc_arenas() -> int | None:
    """glibc's malloc arena count (malloc_info's <heap> entries; main arena included), None without glibc."""
    try:
        libc = ctypes.CDLL(None)
        libc.open_memstream.restype = ctypes.c_void_p
        libc.malloc_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        libc.fclose.argtypes = [ctypes.c_void_p]
        libc.free.argtypes = [ctypes.c_void_p]
        buf, size = ctypes.c_void_p(), ctypes.c_size_t()
        fp = libc.open_memstream(ctypes.byref(buf), ctypes.byref(size))
        if not fp:
            return None
        libc.malloc_info(0, fp)
        libc.fclose(fp)
        xml = ctypes.string_at(buf, size.value)
        libc.free(buf)
    except (OSError, AttributeError):
        return None
    return xml.count(b"<heap nr=")


def anon_regions(path: str = "/proc/self/smaps") -> dict:
    """Resident anonymous bytes by mapping kind: heap ([heap]), stack, big (anonymous mmaps >= 64 MiB resident: torch /
    runtime arenas, the host tier), mid (1-64 MiB), small; and the count of big ones."""
    out = dict(heap=0, stack=0, big=0, mid=0, small=0, n_big=0)
    try:
        with open(path) as f:
            name, anon = None, 0

            def close():
                if name is None or not anon:
                    return
                if name == "[heap]":
                    out["heap"] += anon
                elif name.startswith("[stack"):
                    out["stack"] += anon
                elif anon >= 64 << 20:
                    out["big"] += anon
                    out["n_big"] += 1
                elif anon >= 1 << 20:
                    out["mid"] += anon
                else:
                    out["small"] += anon

            for line in f:
                head = line.split(None, 6)
                if len(head) >= 5 and "-" in head[0] and ":" in head[3]:  # a mapping header
                    close()
                    name, anon = (head[5].strip() if len(head) > 5 else ""), 0
                elif line.startswith("Anonymous:"):
                    anon = int(line.split()[1]) * 1024
            close()
    except OSError:
        pass
    return out


def rank_memory(trim: bool | None = None) -> dict:
    """The rank's host memory at ready (module docstring, "Report"); `trim` (default: FLASHNEXT_MALLOC_TRIM=1 or the
    malloc policy's trims) calls malloc_trim(0) and adds the after-side."""
    trim = (os.environ.get(TRIM_ENV) == "1" or warm_trims()) if trim is None else trim
    st = _kv_kb("/proc/self/status", ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"))
    sm = _kv_kb("/proc/self/smaps_rollup", ("Pss_Anon", "Pss_Shmem", "Pss_File"))
    out = dict(status=st, pss=sm, malloc=mallinfo(), anon=anon_regions(),
               py=dict(blocks=sys.getallocatedblocks(), gc_objects=len(gc.get_objects()),
                       gc_frozen=gc.get_freeze_count()),
               threads=_kv_count("/proc/self/status", "Threads"), arena_max=os.environ.get(ARENA_ENV) or None,
               mmap_threshold=os.environ.get(MMAP_ENV) or None, arenas=malloc_arenas())
    if trim:
        ok = malloc_trim()
        out["trim"] = dict(ok=ok, status=_kv_kb("/proc/self/status", ("RssAnon",)), malloc=mallinfo(),
                           pss=_kv_kb("/proc/self/smaps_rollup", ("Pss_Anon", "Pss_Shmem")))
    return out


def fmt_rank_memory(m: dict) -> str:
    g = lambda d, k: (d or {}).get(k, 0) / GB  # noqa: E731
    s = (f"host memory at ready: RssAnon {g(m['status'], 'RssAnon'):.2f} GB (Pss_Anon {g(m['pss'], 'Pss_Anon'):.2f}, "
         f"Pss_Shmem {g(m['pss'], 'Pss_Shmem'):.2f}, RssFile {g(m['status'], 'RssFile'):.2f}, VmHWM "
         f"{g(m['status'], 'VmHWM'):.2f}); anon heap {g(m['anon'], 'heap'):.2f} big {g(m['anon'], 'big'):.2f} "
         f"({m['anon'].get('n_big', 0)}) mid {g(m['anon'], 'mid'):.2f} small {g(m['anon'], 'small'):.2f}")
    if m.get("malloc"):
        s += (f"; malloc in use {g(m['malloc'], 'in_use'):.2f} free-in-arenas {g(m['malloc'], 'free'):.2f} mmapped "
              f"{g(m['malloc'], 'mmapped'):.2f}")
    s += (f"; python blocks {m['py']['blocks']} gc objects {m['py']['gc_objects']}; threads {m.get('threads')}; "
          f"arenas {m.get('arenas')}")
    if m.get("trim"):
        s += (f"; malloc_trim -> RssAnon {g(m['trim']['status'], 'RssAnon'):.2f} GB (Pss_Anon "
              f"{g(m['trim'].get('pss'), 'Pss_Anon'):.2f})")
    return s
