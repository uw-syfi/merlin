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
measures. FLASHNEXT_MALLOC_POLICY=0 turns it off. FLASHNEXT_MALLOC_TRIM_THRESHOLD=B adds glibc's trim threshold to the
policy (plan 164; off unless set): no brk churn of a step's transients at the main arena's top. "late:B" sets it only
after the guard, in the supervisor and every rank (LATE_PREFIX), so the start-up the guard measures runs without it.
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
# Plan 164: the policy's trim threshold in bytes (off unless set: the variable, else the profile's
# malloc_trim_threshold, which the served deployment sets to late:8388608; 8 MiB is 2 x the fixed mmap threshold, what
# glibc's own dynamic rule would set). A fixed mmap threshold also freezes glibc's trim threshold at 128 KiB, so the
# ~1-2 MiB of transients a decode step frees at the top of the main arena go back by brk and come back by brk the
# next step (plan 164 on CPU: the PLE embed of a decode step under the served tunables, 2-3 brk and 450-510 minor
# faults a step; with the threshold none). Each brk takes the mmap_lock for write and waits out a /proc
# smaps_rollup walk (plan 95).
# The tunable joins the policy's GLIBC_TUNABLES (and the mallopt fallback) only when set; the ranks' own children
# (neuronx-cc) drop it with the rest of the policy.
TRIM_THRESHOLD_ENV = "FLASHNEXT_MALLOC_TRIM_THRESHOLD"
M_TRIM_THRESHOLD = -1
_TRIM_TUNABLE = "glibc.malloc.trim_threshold="
# Plan 164, late mode: FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B. Set at exec (above), the threshold is in force from a
# rank's first malloc, so a start-up buffer that is never fully written takes pages that earlier transients dirtied at
# an arena's top, which the threshold now keeps: resident at once (j773: +0.19 / +0.23 GB of [heap] per prefill /
# decode rank at ready, +17.2 GB host-wide; tests/bench_trim_late.py). The RAM guard sizes the host tiers once, from
# the tree's private memory at ready, so j773's tiers were 17.2 GB smaller for the whole run. "late:B" leaves the
# threshold out of the ranks' exec (start-up and the guard's measurement run under glibc's frozen 128 KiB one) and sets
# it with mallopt after the guard, before the first request: the supervisor in its own process, every rank at the
# record op "malloc" the supervisor sends each pool (pd_rank.LateTrim). Each rank writes what mallopt took to its slot
# of a shared array; the supervisor serves only when every rank's slot says B (late_trim_report: a missing or failed
# rank, or a live child of a rank, fails the service).
LATE_PREFIX = "late:"
# a rank's slot (supervisor.malloc_slots): 0 until the rank applied the record, B when mallopt took B, else one of
LATE_REFUSED, LATE_NO_MALLOPT, LATE_MISMATCH = -1, -2, -3
LATE_CODES = {0: "no report", LATE_REFUSED: "mallopt returned 0", LATE_NO_MALLOPT: "no glibc mallopt",
              LATE_MISMATCH: "the record's threshold is not the rank's late:B"}


def trim_threshold_mode(env=None, default=None) -> tuple:
    """FLASHNEXT_MALLOC_TRIM_THRESHOLD (unset or "": `default`, a profile's malloc_trim_threshold) as (mode, bytes):
    (None, 0) when off (unset or "0"); ("exec", B) for "B" (the policy's GLIBC_TUNABLES at the ranks' exec and the
    supervisor's mallopt at spawn: plan 164 as E2E13 ran it); ("late", B) for "late:B" (mallopt after the host tier
    guard, in every process: LATE_PREFIX; the served deployment's). ValueError outside [0, 2^31) (mallopt's int), and
    for a late 0."""
    env = os.environ if env is None else env
    raw = str(env.get(TRIM_THRESHOLD_ENV) or default or "").strip()
    late = raw.lower().startswith(LATE_PREFIX)
    v = raw[len(LATE_PREFIX):].strip() if late else raw
    try:
        n = int(v, 0) if v else 0
    except ValueError:
        n = -1
    if not 0 <= n < 1 << 31 or (late and not n):
        raise ValueError(f"{TRIM_THRESHOLD_ENV}={raw!r}: bytes in [0, 2^31) (0 or unset: off), or late:<bytes> with "
                         f"bytes in (0, 2^31)")
    return ("late" if late else "exec" if n else None), n


def _trim_threshold(env) -> int:
    """The exec mode's threshold in bytes: B for FLASHNEXT_MALLOC_TRIM_THRESHOLD=B, 0 when off or late
    (trim_threshold_mode)."""
    mode, n = trim_threshold_mode(env)
    return n if mode == "exec" else 0


def late_trim_threshold(env=None) -> int:
    """The late mode's threshold in bytes: B for FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B, else 0."""
    mode, n = trim_threshold_mode(env)
    return n if mode == "late" else 0


def malloc_policy_env(profile, env=None) -> dict:
    """The environment that gives spawned rank processes the profile's malloc policy ({} for a profile without one,
    or with FLASHNEXT_MALLOC_POLICY=0): GLIBC_TUNABLES (glibc applies it before the child's first malloc; the caller's
    own tunables are kept), the FLASHNEXT_ values apply_malloc_env reads (mallopt, the fallback) and the warm-up trims.
    FLASHNEXT_MALLOC_ARENA_MAX / FLASHNEXT_MALLOC_MMAP_THRESHOLD already in `env` win over the profile's values (a
    profile without a policy keeps impl-62's knob as it was: the rank's own mallopt only). Plan 164's trim threshold:
    "B" joins GLIBC_TUNABLES; "late:B" passes on as FLASHNEXT_MALLOC_TRIM_THRESHOLD only (no tunable, a caller's own
    trim tunable dropped: the ranks start with glibc's frozen threshold and set B after the guard); its value is the
    variable's, else the profile's malloc_trim_threshold."""
    env = os.environ if env is None else env
    arena, mmap = getattr(profile, "malloc_arena_max", None), getattr(profile, "malloc_mmap_threshold", None)
    if env.get(POLICY_ENV) == "0" or not (arena or mmap):
        return {}
    arena, mmap = int(env.get(ARENA_ENV) or arena or 0), int(env.get(MMAP_ENV) or mmap or 0)
    mode, trim = trim_threshold_mode(env, getattr(profile, "malloc_trim_threshold", None))  # plan 164
    names = _TUNABLE_NAMES + ((_TRIM_TUNABLE,) if mode else ())
    tun = [t for t in (env.get(TUNABLES) or "").split(":") if t and not t.startswith(names)]
    out = {WARM_TRIM_ENV: "1"}
    if arena:
        out[ARENA_ENV] = str(arena)
        tun.append(f"{_TUNABLE_NAMES[0]}{arena}")
    if mmap:
        out[MMAP_ENV] = str(mmap)
        tun.append(f"{_TUNABLE_NAMES[1]}{mmap}")
    if mode == "exec":
        out[TRIM_THRESHOLD_ENV] = str(trim)
        tun.append(f"{_TRIM_TUNABLE}{trim}")
    elif mode == "late":
        out[TRIM_THRESHOLD_ENV] = f"{LATE_PREFIX}{trim}"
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
        late = late_trim_threshold(env)
        if log is not None:
            log(f"rank malloc policy: {TUNABLES}={env[TUNABLES]} (+ warm-up trims"
                + (f"; trim threshold {late} late: mallopt in this process and every rank after the host tier guard"
                   if late else "") + f"); this process: {applied}")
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
    runtime threads allocate); FLASHNEXT_MALLOC_MMAP_THRESHOLD=B: mallopt(M_MMAP_THRESHOLD, B);
    FLASHNEXT_MALLOC_TRIM_THRESHOLD=B (plan 164): mallopt(M_TRIM_THRESHOLD, B) ("late:B": none here, set_trim_threshold
    after the guard). With `strip`, the policy's entries leave GLIBC_TUNABLES (glibc applied them at this process's
    exec), so the rank's own children (neuronx-cc) start with glibc's defaults. Returns {"arena_max": N,
    "mmap_threshold": B, "trim_threshold": B} of what mallopt took, None when none is set (or without glibc)."""
    want = {"arena_max": (ARENA_ENV, M_ARENA_MAX), "mmap_threshold": (MMAP_ENV, M_MMAP_THRESHOLD),
            "trim_threshold": (TRIM_THRESHOLD_ENV, M_TRIM_THRESHOLD)}
    out = {}
    for name, (key, param) in want.items():
        v = os.environ.get(key)
        if not v:
            continue
        n = _trim_threshold(os.environ) if key == TRIM_THRESHOLD_ENV else int(v)
        if key == TRIM_THRESHOLD_ENV and not n:
            continue  # "0": off (a 0 threshold would trim on every free)
        try:
            if ctypes.CDLL(None).mallopt(ctypes.c_int(param), ctypes.c_int(n)):
                out[name] = n
        except (OSError, AttributeError):
            return None
    if strip and os.environ.get(TUNABLES):
        names = _TUNABLE_NAMES + ((_TRIM_TUNABLE,) if trim_threshold_mode(os.environ)[0] else ())
        rest = ":".join(t for t in os.environ[TUNABLES].split(":") if t and not t.startswith(names))
        if rest:
            os.environ[TUNABLES] = rest
        else:
            del os.environ[TUNABLES]
    return out or None


def set_trim_threshold(nbytes: int) -> dict:
    """Plan 164 late: mallopt(M_TRIM_THRESHOLD, nbytes) in this process, now (glibc's threshold is process-wide: every
    arena, every thread). {"pid", "trim_threshold": nbytes, "mallopt": its return (1: glibc took it, 0: refused)}, with
    "error" instead of "mallopt" when this process has no glibc mallopt."""
    out = dict(pid=os.getpid(), trim_threshold=int(nbytes))
    try:
        out["mallopt"] = int(ctypes.CDLL(None).mallopt(ctypes.c_int(M_TRIM_THRESHOLD), ctypes.c_int(int(nbytes))))
    except (OSError, AttributeError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def late_slot_code(res: dict) -> int:
    """A rank's slot value for set_trim_threshold's result: the threshold when mallopt took it, else LATE_*."""
    if "error" in res:
        return LATE_NO_MALLOPT
    return int(res["trim_threshold"]) if res.get("mallopt") == 1 else LATE_REFUSED


def _cmdline(pid: int, limit: int = 160) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()[:limit]
    except OSError:
        return "?"


def late_trim_report(threshold: int, own: dict, ranks: list, table: dict, root: int) -> dict:
    """Plan 164 late: which processes of the service tree have the trim threshold, checked once every rank answered
    the record (or the wait ended). `own`: the supervisor's set_trim_threshold result; `ranks`: [(pool, rank, pid,
    slot)] of every rank; `table`: procutil.process_table(); `root`: the supervisor's pid. In force: the supervisor
    when its mallopt took `threshold`, a rank when its slot says `threshold`. Every other live process of the tree is
    listed with its command: a descendant of a rank is a problem (it runs without the threshold: the ranks' children
    start with glibc's defaults); the supervisor's other children are its helpers (the multiprocessing resource
    tracker). `problems` ([] when the supervisor, every rank and every rank's child are covered) fails the service."""
    rank_of = {pid: (pool, r) for pool, r, pid, _ in ranks}
    pools: dict = {}
    problems = []
    for pool, r, pid, slot in ranks:
        p = pools.setdefault(pool, dict(ranks=0, in_force=0, slots=[], not_in_force={}))
        p["ranks"] += 1
        p["slots"].append(int(slot))
        if slot == threshold:
            p["in_force"] += 1
        else:
            why = LATE_CODES.get(int(slot), f"slot {slot}") if slot <= 0 else f"slot {slot} != {threshold}"
            p["not_in_force"][r] = why
            problems.append(f"{pool} r{r} (pid {pid}): {why}")
    own_ok = own.get("mallopt") == 1 and own.get("trim_threshold") == threshold
    if not own_ok:
        problems.append(f"supervisor (pid {own.get('pid')}): "
                        + (own.get("error") or f"mallopt({own.get('trim_threshold')}) returned {own.get('mallopt')}"))
    children, helpers = [], []
    for pid in sorted(procutil.descendants(root, table)):
        if pid in rank_of or table[pid][2] == "Z":  # a rank, or an exited child not reaped yet (no memory)
            continue
        up, seen = table[pid][0], 0
        while up not in rank_of and up != root and up in table and seen < 64:  # the nearest rank above it, if any
            up, seen = table[up][0], seen + 1
        cmd = _cmdline(pid)
        if up in rank_of:
            pool, r = rank_of[up]
            children.append(dict(pid=pid, ppid=table[pid][0], rank=f"{pool} r{r}", cmd=cmd))
            problems.append(f"{pool} r{r}'s child pid {pid} ({cmd[:80]}): no late threshold")
        else:
            helpers.append(dict(pid=pid, kind="resource_tracker" if "resource_tracker" in cmd else "other", cmd=cmd))
    return dict(threshold=int(threshold), after="host tier guard",
                supervisor=dict(pid=own.get("pid"), mallopt=own.get("mallopt"), in_force=own_ok),
                ranks=len(ranks), ranks_in_force=sum(p["in_force"] for p in pools.values()), pools=pools,
                rank_children=children, helpers=helpers, problems=problems)


def fmt_late_trim(rep: dict) -> str:
    pools = ", ".join(f"{k} {v['in_force']}/{v['ranks']}" for k, v in rep["pools"].items())
    helpers = ", ".join(f"{h['kind']} pid {h['pid']}" for h in rep["helpers"]) or "none"
    s = (f"late malloc trim threshold {rep['threshold']}: in force in the supervisor (pid {rep['supervisor']['pid']}"
         f"{'' if rep['supervisor']['in_force'] else ': NOT'}) and {rep['ranks_in_force']}/{rep['ranks']} ranks "
         f"({pools})"
         + (f", {rep['wait_s']:.3f} s after the {rep['after']}" if rep.get("wait_s") is not None else "")
         + f"; rank children: {len(rep['rank_children']) or 'none'}; the supervisor's other processes: {helpers}")
    if rep["problems"]:
        s += "; NOT IN FORCE: " + "; ".join(rep["problems"])
    return s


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
