"""Opt-in host CPU diagnostics of the service processes (FLASHNEXT_CPU_DIAG=1; default off).

Additive only: nothing the service decides reads it. With the variable unset `get()` is None, `start()` does nothing
and every instrumented site costs one global read.

Each service process (the supervisor and every rank: `start` from Supervisor.run and rank.prepare_rank_process)
runs one daemon thread "cpu-diag" that every FLASHNEXT_CPU_DIAG_PERIOD_S (default 10 s) appends one JSON line of
cumulative counters to LOG_DIR/cpu_diag/<proc>.jsonl (diff two lines for a window):
- cpu: process user/sys seconds (os.times), rusage voluntary/involuntary context switches, minor/major faults;
- threads: per OS thread (/proc/self/task/<tid>/stat, status): name (the Python thread's name when it is one),
  user/sys seconds, voluntary/involuntary context switches, minor faults; a row lists only the threads that are
  new or changed since the previous row (the first row lists all; carry the last values forward);
- gc: per generation collections, pause seconds, max pause ms and a pause histogram (gc.callbacks);
- gc_freed: per generation what the collections freed (gc.callbacks' info, plan 116): {collected, uncollectable,
  freeing (collections that freed at least one object), max (the most one collection freed)}: whether pd_rank's
  per-iteration young collections (SyncGc) free anything;
- timers: named host phases {name: [calls, total_s, max_s, n<1ms, n<10ms, n<50ms, n<250ms, n>=250ms]} added by the
  instrumented sites (record exchange drain / broadcasts / parse, serve-loop GC and stats emit, router intake,
  tokenizer pool, leader-message dispatch, event-loop lag); counters {name: total} (records, bytes, tokens).
Stacks (FLASHNEXT_CPU_DIAG_STACK_HZ, default 10; 0 off) in the processes FLASHNEXT_CPU_DIAG_STACK_PROCS names
(default "supervisor,_r0,_r1": the supervisor and ranks 0 and 1 of every pool; "all"): the same thread samples
sys._current_frames() and every FLASHNEXT_CPU_DIAG_STACK_S (default 60 s) appends that window's folded stacks
{"thread;file:func;...;file:func:line": samples} to LOG_DIR/cpu_diag/<proc>.stacks.jsonl (the last partial window
of a killed process is lost). Sampling holds the GIL (~0.1 ms per sample with ~10 Python threads), so a thread is
seen at its current Python frame, a thread blocked in a C call at the frame that made the call.
`python -m merlin.serving.qwen3_8_flash_next.service.cpu_diag DIR [t0 t1]` prints a per-process window summary;
with `--gc` only the GC rows: per process and summed per pool (gc_pools).

Collective stamps (plan 121 step 0b; FLASHNEXT_CPU_DIAG_SYNC=1, default off): every rank stamps time.monotonic()
(one clock for every process of the host) around each record exchange (replica.RecordExchange, kind "x": entry, the
header broadcast's start and end, the payload broadcast's start and end when there is a payload, exit; the payload
bytes and the call's `idle` flag: an idle leader's drain may wait for a record) and each export agree
(pd_rank.agree_flags, prefill pools only, kind "a": entry, the all_reduce's start and end, exit; the flag count). Each
call keeps its index in the process: every rank of a pool makes the same collective calls in the same order, so the
k-th call of a kind is the same collective on every rank. The diag thread appends each period's calls as one line to
LOG_DIR/cpu_diag/sync/<proc>.jsonl (a subdirectory: readers of cpu_diag/*.jsonl see only the counter rows; integer
microseconds after the line's base_us; "t" and "mono" are the unix and monotonic times of the write), and once more
when the diagnostics close (a killed process loses its last partial period).
`python -m merlin.serving.qwen3_8_flash_next.service.cpu_diag sync DIR [t0 t1]` aligns each pool's ranks call by call
and splits every collective's wait into arrival skew and the rest (sync_summary; the busy exchanges only).
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

ENV = "FLASHNEXT_CPU_DIAG"
PERIOD_ENV = "FLASHNEXT_CPU_DIAG_PERIOD_S"
STACK_HZ_ENV = "FLASHNEXT_CPU_DIAG_STACK_HZ"
STACK_S_ENV = "FLASHNEXT_CPU_DIAG_STACK_S"
STACK_PROCS_ENV = "FLASHNEXT_CPU_DIAG_STACK_PROCS"
STACK_PROCS = "supervisor,_r0,_r1"
SYNC_ENV = "FLASHNEXT_CPU_DIAG_SYNC"
# the columns of a collective call's row after its index k: SYNC_STAMPS[kind] time.monotonic() stamps (s; None where
# the call had no such phase), then counts
SYNC_COLS = {"x": ("in", "h0", "h1", "p0", "p1", "out", "bytes", "idle"),  # RecordExchange: header / payload bcasts
             "a": ("in", "c0", "c1", "out", "flags")}  # agree_flags: the all_reduce MIN
SYNC_STAMPS = {"x": 6, "a": 4}
DIR = "cpu_diag"
SYNC_DIR = "sync"  # DIR/sync/<proc>.jsonl: the collective stamps
EDGES = (1e-3, 1e-2, 5e-2, 2.5e-1)  # timer / GC pause histogram edges (s): <1 ms, <10, <50, <250, >=250
STACK_DEPTH = 20
STACK_KEYS_MAX = 4000  # distinct folded stacks per window (the rest count under "<other>")
_CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
_DIAG = None


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ENV, "").strip() == "1"


def get():
    """The process's Diag, or None (off)."""
    return _DIAG


def _f(env, name: str, default: float) -> float:
    try:
        return float(env.get(name, "").strip() or default)
    except ValueError:
        return default


class Diag:
    def __init__(self, path: Path, proc: str, period_s: float = 10.0, stack_hz: float = 10.0, stack_s: float = 60.0,
                 sync: bool = True):
        self.path, self.proc = path, proc
        self.period_s, self.stack_hz, self.stack_s = period_s, stack_hz, stack_s
        self.lock = threading.Lock()
        self.timers: dict = {}
        self.counters: dict = {}
        self.sync_on = sync  # plan 121 step 0b: the collective calls' stamps (sync)
        self.sync_n: dict = {}  # kind -> calls so far (the next call's index)
        self.sync_rows: dict = {}  # kind -> [(k, *stamps, count)] since the last write
        self.gcs = [[0, 0.0, 0.0, 0, 0, 0, 0, 0] for _ in range(3)]  # per generation: n, s, max_s, hist
        self.gc_objs = [[0, 0, 0, 0] for _ in range(3)]  # per generation: collected, uncollectable, freeing, max
        self._gc_t0 = None
        self.stacks: dict = {}
        self._stack_t0 = time.time()
        self.stop = threading.Event()
        self.thread = None
        self.last_error = None
        self._seen: dict = {}  # tid -> the (user, sys, vol, invol) last written

    # --------------------------------------------------------------------------------------------- recording
    def add(self, name: str, dt: float) -> None:
        with self.lock:
            v = self.timers.get(name)
            if v is None:
                v = self.timers[name] = [0, 0.0, 0.0, 0, 0, 0, 0, 0]
            v[0] += 1
            v[1] += dt
            if dt > v[2]:
                v[2] = dt
            v[3 + sum(dt >= e for e in EDGES)] += 1

    def count(self, name: str, n: float = 1) -> None:
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def sync(self, kind: str, *row) -> None:
        """One collective call's row (SYNC_COLS[kind]: time.monotonic() seconds or None, then counts), kept with
        the call's index in this process until the diag thread writes the period's calls out (sync/<proc>.jsonl)."""
        if not self.sync_on:
            return
        with self.lock:
            k = self.sync_n.get(kind, 0)
            self.sync_n[kind] = k + 1
            rows = self.sync_rows.get(kind)
            if rows is None:
                rows = self.sync_rows[kind] = []
            rows.append((k,) + row)

    def take_sync(self) -> dict:
        with self.lock:
            rows, self.sync_rows = self.sync_rows, {}
        return rows

    def sync_line(self, rows: dict) -> dict:
        """One sync/<proc>.jsonl line of `rows` (take_sync): every stamp as integer microseconds after base_us (the
        line's earliest stamp, in microseconds of time.monotonic()); "t" / "mono": the unix and monotonic times of the
        write (unix ~= monotonic + t - mono); cols: each kind's columns."""
        base_us = round(min(r[1] for v in rows.values() for r in v) * 1e6)
        line = dict(t=time.time(), mono=time.monotonic(), proc=self.proc, pid=os.getpid(), base_us=base_us,
                    cols={kind: ["k", *SYNC_COLS[kind]] for kind in rows})
        for kind, v in rows.items():
            ns = SYNC_STAMPS[kind]
            line[kind] = [[r[0], *(None if x is None else round(x * 1e6) - base_us for x in r[1:1 + ns]), *r[1 + ns:]]
                          for r in v]
        return line

    def write_sync(self) -> None:
        rows = self.take_sync()
        if rows:
            self._write(f"{SYNC_DIR}/{self.proc}.jsonl", self.sync_line(rows))

    def _gc_cb(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
            return
        if self._gc_t0 is None:
            return
        dt = time.perf_counter() - self._gc_t0
        self._gc_t0 = None
        gen = min(int(info.get("generation", 0)), 2)
        v = self.gcs[gen]
        v[0] += 1
        v[1] += dt
        if dt > v[2]:
            v[2] = dt
        v[3 + sum(dt >= e for e in EDGES)] += 1
        o, c = self.gc_objs[gen], int(info.get("collected") or 0)
        o[0] += c
        o[1] += int(info.get("uncollectable") or 0)
        if c:
            o[2] += 1
            if c > o[3]:
                o[3] = c

    # --------------------------------------------------------------------------------------------- sampling
    @staticmethod
    def threads() -> list:
        names = {t.native_id: t.name for t in threading.enumerate() if getattr(t, "native_id", None)}
        out = []
        base = "/proc/self/task"
        try:
            tids = os.listdir(base)
        except OSError:
            return out
        for tid in tids:
            try:
                with open(f"{base}/{tid}/stat") as f:
                    s = f.read()
                comm = s[s.find("(") + 1:s.rfind(")")]
                x = s[s.rfind(")") + 2:].split()
                vol = invol = None
                with open(f"{base}/{tid}/status") as f:
                    for line in f:
                        if line.startswith("voluntary_ctxt_switches"):
                            vol = int(line.split()[1])
                        elif line.startswith("nonvoluntary_ctxt_switches"):
                            invol = int(line.split()[1])
            except (OSError, ValueError, IndexError):
                continue  # the thread ended
            t = int(tid)
            out.append(dict(tid=t, name=names.get(t, comm), user_s=int(x[11]) / _CLK, sys_s=int(x[12]) / _CLK,
                            vol=vol, invol=invol, minflt=int(x[7])))
        return out

    def sample(self) -> dict:
        import resource

        tm, ru = os.times(), resource.getrusage(resource.RUSAGE_SELF)
        with self.lock:
            timers = {k: list(v) for k, v in self.timers.items()}
            counters = dict(self.counters)
        threads, seen = [], {}
        for x in self.threads():
            key = (x["user_s"], x["sys_s"], x["vol"], x["invol"])
            seen[x["tid"]] = key
            if self._seen.get(x["tid"]) != key:
                threads.append(x)
        self._seen = seen
        return dict(t=time.time(), proc=self.proc, pid=os.getpid(),
                    cpu=dict(user_s=tm.user, sys_s=tm.system, vol=ru.ru_nvcsw, invol=ru.ru_nivcsw,
                             minflt=ru.ru_minflt, majflt=ru.ru_majflt, maxrss_kb=ru.ru_maxrss),
                    n_threads=len(seen), threads=threads, gc=[list(v) for v in self.gcs],
                    gc_freed=[dict(collected=o[0], uncollectable=o[1], freeing=o[2], max=o[3]) for o in self.gc_objs],
                    gc_counts=list(gc.get_count()), timers=timers, counters=counters)

    def sample_stacks(self, me: int) -> None:
        names = {t.ident: t.name for t in threading.enumerate()}
        st = self.stacks
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            parts, f, d = [], frame, 0
            while f is not None and d < STACK_DEPTH:
                co = f.f_code
                parts.append(f"{os.path.basename(co.co_filename)}:{co.co_name}" + (f":{f.f_lineno}" if d == 0 else ""))
                f, d = f.f_back, d + 1
            key = names.get(ident, str(ident)) + ";" + ";".join(reversed(parts))
            if key not in st and len(st) >= STACK_KEYS_MAX:
                key = names.get(ident, str(ident)) + ";<other>"
            st[key] = st.get(key, 0) + 1

    def _write(self, name: str, row: dict) -> None:
        with open(self.path / name, "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def run(self) -> None:
        me = threading.get_ident()
        tick = 1.0 / self.stack_hz if self.stack_hz > 0 else self.period_s
        next_row = time.monotonic()
        next_stacks = next_row + self.stack_s
        while not self.stop.is_set():
            now = time.monotonic()
            try:
                if self.stack_hz > 0:
                    self.sample_stacks(me)
                if now >= next_row:
                    self._write(f"{self.proc}.jsonl", self.sample())
                    self.write_sync()
                    next_row = now + self.period_s
                if self.stack_hz > 0 and now >= next_stacks:
                    t1 = time.time()
                    self._write(f"{self.proc}.stacks.jsonl", dict(t0=self._stack_t0, t1=t1, hz=self.stack_hz,
                                                                  stacks=self.stacks))
                    self.stacks, self._stack_t0 = {}, t1
                    next_stacks = now + self.stack_s
            except Exception as e:  # noqa: BLE001 - diagnostics never take the process down
                self._error(e)
            self.stop.wait(tick)
        try:
            self.write_sync()  # the collective calls of the last partial period
        except Exception as e:  # noqa: BLE001
            self._error(e)

    def _error(self, e: Exception) -> None:
        with self.lock:
            self.counters["diag_errors"] = self.counters.get("diag_errors", 0) + 1
        self.last_error = f"{type(e).__name__}: {e}"

    def close(self) -> None:
        self.stop.set()


def start(log_dir, proc: str, env=None):
    """Start the process's diagnostics when FLASHNEXT_CPU_DIAG=1 (idempotent); returns the Diag or None."""
    global _DIAG
    env = os.environ if env is None else env
    if _DIAG is not None or not enabled(env) or log_dir is None:
        return _DIAG
    path = Path(log_dir) / DIR
    path.mkdir(parents=True, exist_ok=True)
    sync = env.get(SYNC_ENV, "").strip() == "1"
    if sync:
        (path / SYNC_DIR).mkdir(exist_ok=True)
    procs = env.get(STACK_PROCS_ENV, "").strip() or STACK_PROCS
    stacks = procs == "all" or any(p and (proc == p or proc.endswith(p)) for p in procs.split(","))
    d = Diag(path, proc, period_s=max(0.1, _f(env, PERIOD_ENV, 10.0)),
             stack_hz=max(0.0, _f(env, STACK_HZ_ENV, 10.0)) if stacks else 0.0,
             stack_s=max(1.0, _f(env, STACK_S_ENV, 60.0)), sync=sync)
    gc.callbacks.append(d._gc_cb)
    d.thread = threading.Thread(target=d.run, name="cpu-diag", daemon=True)
    _DIAG = d
    d.thread.start()
    return d


async def loop_lag(stop, period_s: float = 0.05) -> None:
    """Supervisor: the asyncio loop's scheduling lag (a sleep of period_s that wakes late) -> timer loop.lag."""
    import asyncio

    while not stop.is_set():
        t = time.perf_counter()
        await asyncio.sleep(period_s)
        d = _DIAG
        if d is not None:
            d.add("loop.lag", max(0.0, time.perf_counter() - t - period_s))


# ------------------------------------------------------------------------------------------------- reading
def _window(rows: list, t0: float | None, t1: float | None) -> list:
    return [r for r in rows if (t0 is None or r["t"] >= t0) and (t1 is None or r["t"] <= t1)]


def _thread_deltas(rows: list, a: dict, b: dict) -> dict:
    """tid -> (name, cpu s, involuntary switches) between rows a and b of one file: the threads' values carried
    forward over every row (a row lists only new or changed threads); a thread born after a counts from 0, one that
    ended counts to its last values."""
    state, base = {}, None
    for r in rows:
        for x in r["threads"]:
            state[x["tid"]] = x
        if r is a:
            base = dict(state)
        if r is b:
            break
    out = {}
    for tid, x in state.items():
        y = base.get(tid)
        cpu = x["user_s"] + x["sys_s"] - (y["user_s"] + y["sys_s"] if y else 0.0)
        inv = (x["invol"] or 0) - ((y["invol"] or 0) if y else 0)
        out[tid] = (x["name"], cpu, inv)
    return out


def _gc_rows(a: dict, b: dict, dt: float) -> list:
    """Per generation between rows a and b: collections (n, per_s), pause (s, mean ms; max_ms_run: the longest since
    the process started) and what they freed (collected, uncollectable, freeing, per_collection; max_collected_run:
    the most one collection freed since start). Rows written before plan 116 carry no gc_freed: those keys are None."""
    out = []
    fa, fb = a.get("gc_freed"), b.get("gc_freed")
    for g in range(3):
        x, y = a["gc"][g], b["gc"][g]
        n, s = y[0] - x[0], y[1] - x[1]
        row = dict(gen=g, n=n, per_s=round(n / dt, 3), pause_s=round(s, 4),
                   mean_ms=round(1e3 * s / n, 3) if n else None, max_ms_run=round(1e3 * y[2], 2),
                   collected=None, uncollectable=None, freeing=None, per_collection=None, max_collected_run=None)
        if fa is not None and fb is not None:
            c = fb[g]["collected"] - fa[g]["collected"]
            row.update(collected=c, uncollectable=fb[g]["uncollectable"] - fa[g]["uncollectable"],
                       freeing=fb[g]["freeing"] - fa[g]["freeing"], per_collection=round(c / n, 3) if n else None,
                       max_collected_run=fb[g]["max"])
        out.append(row)
    return out


def gc_pools(summary: dict) -> dict:
    """summarize()'s per-process GC rows summed per pool (the process name before "_r": prefill0, decode, ...; the
    supervisor alone): per generation the ranks, collections, pause s, collected, uncollectable and freeing summed,
    max_ms_run / max_collected_run the largest over the ranks, per_collection = collected / n."""
    out: dict = {}
    for proc, s in sorted(summary.items()):
        pool = proc.rsplit("_r", 1)[0] if "_r" in proc else proc
        rows = out.setdefault(pool, [dict(gen=g, ranks=0, n=0, pause_s=0.0, collected=0, uncollectable=0, freeing=0,
                                          max_ms_run=0.0, max_collected_run=0) for g in range(3)])
        for acc, r in zip(rows, s.get("gc") or []):
            acc["ranks"] += 1
            acc["n"] += r["n"]
            acc["pause_s"] = round(acc["pause_s"] + r["pause_s"], 4)
            acc["max_ms_run"] = max(acc["max_ms_run"], r["max_ms_run"])
            for k in ("collected", "uncollectable", "freeing", "max_collected_run"):
                if r[k] is None or acc[k] is None:
                    acc[k] = None
                elif k == "max_collected_run":
                    acc[k] = max(acc[k], r[k])
                else:
                    acc[k] += r[k]
    for rows in out.values():
        for acc in rows:
            acc["per_collection"] = (round(acc["collected"] / acc["n"], 3) if acc["n"] and acc["collected"] is not None
                                     else None)
    return out


def summarize(d, t0: float | None = None, t1: float | None = None, top: int = 6) -> dict:
    """Per process over [t0, t1]: cores used, busiest threads (cores, involuntary switches/s), involuntary context
    switches/s, GC pause s/s and per generation the collections, pauses and objects freed (gc: _gc_rows), per timer
    calls/s, mean ms, busy (s/s) and max ms, counters per s (row diffs)."""
    out = {}
    for p in sorted(Path(d).glob("*.jsonl")):
        if p.name.endswith(".stacks.jsonl"):
            continue
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        sel = _window(rows, t0, t1)
        if len(sel) < 2:
            continue
        a, b = sel[0], sel[-1]
        dt = b["t"] - a["t"]
        th = sorted(((round(c / dt, 3), name, round(inv / dt, 1))
                     for name, c, inv in _thread_deltas(rows, a, b).values()), reverse=True)
        tm = {}
        for k, v in b["timers"].items():
            u = a["timers"].get(k, [0, 0.0])
            n, s = v[0] - u[0], v[1] - u[1]
            if n:
                tm[k] = dict(per_s=round(n / dt, 2), mean_ms=round(1e3 * s / n, 3), busy=round(s / dt, 4),
                             max_ms=round(1e3 * v[2], 1))
        out[p.stem] = dict(window_s=round(dt, 1),
                           cores=round((b["cpu"]["user_s"] + b["cpu"]["sys_s"] - a["cpu"]["user_s"]
                                        - a["cpu"]["sys_s"]) / dt, 3),
                           invol_per_s=round((b["cpu"]["invol"] - a["cpu"]["invol"]) / dt, 1),
                           gc_s_per_s=round((sum(x[1] for x in b["gc"]) - sum(x[1] for x in a["gc"])) / dt, 4),
                           gc=_gc_rows(a, b, dt), threads=th[:top], timers=tm,
                           counters={k: round((v - a["counters"].get(k, 0)) / dt, 2)
                                     for k, v in b["counters"].items() if isinstance(v, (int, float))})
    return out


def load_sync(d) -> dict:
    """proc -> {kind: {k: (the SYNC_COLS[kind] row: stamps in s of time.monotonic(), None where absent; counts)},
    "off": unix - monotonic (the median over the lines)} from d/sync/<proc>.jsonl (d: a cpu_diag directory)."""
    out = {}
    for p in sorted((Path(d) / SYNC_DIR).glob("*.jsonl")):
        kinds, offs = {}, []
        for x in p.read_text().splitlines():
            if not x.strip():
                continue
            line = json.loads(x)
            b = line["base_us"]
            offs.append(line["t"] - line["mono"])
            for kind, ns in SYNC_STAMPS.items():
                rows = kinds.setdefault(kind, {})
                for r in line.get(kind, ()):
                    rows[r[0]] = tuple(None if v is None else (b + v) / 1e6 for v in r[1:1 + ns]) + tuple(r[1 + ns:])
        offs.sort()
        out[p.stem] = dict(kinds, off=offs[len(offs) // 2] if offs else 0.0)
    return out


def _ancestors(r: int, high: bool) -> list:
    """r's ancestors in a binomial tree rooted at rank 0: parent = r with its lowest set bit cleared, or (high) r less
    its highest bit (the two orders a binomial broadcast can take)."""
    out = []
    while r:
        r = r - (1 << (r.bit_length() - 1)) if high else r & (r - 1)
        out.append(r)
    return out


def _phase(calls: list, ranks: list, ipre: int, ia: int, ie: int, bcast: bool) -> dict:
    """One collective of a pool over its aligned calls (each a row per rank, in `ranks` order; columns ipre: the stamp
    before the collective, ia: its start (the arrival), ie: its end). Per rank and call: wait W = end - arrival; with L
    the call's last arrival, skew = min(W, max(0, L - arrival)) is the wait before the pool's last rank arrived (no
    transport removes it; for an all_reduce exact, for a broadcast an upper bound: a rank waits only for its tree
    path) and after = max(0, end - max(arrival, L)) the wait from then on (transport, wake-ups, the GIL). Broadcasts
    (root rank 0) also give lower bounds of the skew: root (no rank has the data before the root sends it) and the
    latest arrival among the rank's binomial-tree ancestors (tree_low / tree_high: _ancestors). spread = L - the first
    arrival; crit_after = the last end - L; pre = arrival - the stamp before (the leader's drain, join and header
    store before the header broadcast; the payload buffer before the payload one; the flag tensor before the agree)."""
    calls = [c for c in calls if all(row[ia] is not None and row[ie] is not None for row in c)]
    m, n = len(calls), len(ranks)
    if not m:
        return dict(calls=0)
    pos = {r: i for i, r in enumerate(ranks)}
    anc = {h: {r: [pos[a] for a in _ancestors(r, h) if a in pos] for r in ranks} for h in (False, True)}
    i0 = pos.get(0)
    acc = {key: [0.0] * n for key in ("w", "skew", "after", "pre", "root", "tree_low", "tree_high")}
    spread, crit, mean_w = [], [], []
    for c in calls:
        A = [row[ia] for row in c]
        E = [row[ie] for row in c]
        L = max(A)
        spread.append(L - min(A))
        crit.append(max(E) - L)
        mean_w.append(sum(e - a for a, e in zip(A, E)) / n)
        for i, r in enumerate(ranks):
            w = E[i] - A[i]
            acc["w"][i] += w
            acc["skew"][i] += min(w, max(0.0, L - A[i]))
            acc["after"][i] += max(0.0, E[i] - max(A[i], L))
            if c[i][ipre] is not None:
                acc["pre"][i] += A[i] - c[i][ipre]
            if bcast:
                if i0 is not None and i != i0:
                    acc["root"][i] += min(w, max(0.0, A[i0] - A[i]))
                for h, key in ((False, "tree_low"), (True, "tree_high")):
                    dep = max((A[j] for j in anc[h][r]), default=A[i])
                    acc[key][i] += min(w, max(0.0, dep - A[i]))
    tot = sum(acc["w"]) or 1e-12

    def ms(x: float) -> float:
        return round(1e3 * x, 3)

    def part(idx: list) -> dict:
        k = m * len(idx) or 1
        return {f"{key}_ms": ms(sum(acc[key][i] for i in idx) / k) for key in ("w", "skew", "after", "pre")}

    mean_w.sort()
    out = dict(calls=m, wait_ms=ms(tot / (m * n)), skew_ms=ms(sum(acc["skew"]) / (m * n)),
               after_ms=ms(sum(acc["after"]) / (m * n)), skew_share=round(sum(acc["skew"]) / tot, 3),
               spread_ms=ms(sum(spread) / m), crit_after_ms=ms(sum(crit) / m),
               p50_wait_ms=ms(mean_w[m // 2]), p90_wait_ms=ms(mean_w[min(m - 1, int(0.9 * m))]),
               leader=part([i0]) if i0 is not None else None,
               followers=part([i for i in range(n) if i != i0]) if n > 1 else None,
               per_rank=[[r, ms(acc["w"][i] / m), ms(acc["skew"][i] / m), ms(acc["after"][i] / m)]
                         for i, r in enumerate(ranks)])
    if bcast:
        out.update({f"{key}_share": round(sum(acc[key]) / tot, 3) for key in ("root", "tree_low", "tree_high")})
    return out


# the phases sync_summary splits, per kind: (name, the stamp before, start, end) as indexes into a load_sync row
SYNC_PHASES = {"x": (("header", 0, 1, 2), ("payload", 2, 3, 4)), "a": (("agree", 0, 1, 2),)}


def sync_summary(d, t0: float | None = None, t1: float | None = None, idle: bool = False) -> dict:
    """Plan 121 step 0b: per pool (the processes <pool>_r<rank> of cpu_diag directory d) and collective (the record
    exchange's header and payload broadcasts, the export agree's all_reduce), its calls aligned on their index over
    the pool's ranks (only the calls every rank recorded; with t0 / t1, those whose first rank entered in the unix
    window; without `idle`, not the exchanges of an idle leader, whose drain may wait IDLE_WAIT_S for a record:
    idle_calls counts them) and each wait split into arrival skew and the rest (_phase); exchange_ms: the whole
    exchange per rank."""
    pools = {}
    for proc, v in load_sync(d).items():
        m = re.match(r"^(.*)_r(\d+)$", proc)
        if m:
            pools.setdefault(m.group(1), {})[int(m.group(2))] = v
    out = {}
    for pool, byrank in sorted(pools.items()):
        ranks = sorted(byrank)
        first = byrank[ranks[0]]
        res = dict(ranks=ranks)
        for kind, phases in SYNC_PHASES.items():
            ks = set.intersection(*(set(byrank[r].get(kind, {})) for r in ranks))
            if t0 is not None or t1 is not None:
                f = first.get(kind, {})
                ks = {k for k in ks if (t0 is None or f[k][0] + first["off"] >= t0)
                      and (t1 is None or f[k][0] + first["off"] <= t1)}
            if kind == "x" and not idle:
                lead = byrank.get(0, first).get("x", {})
                res["idle_calls"] = sum(1 for k in ks if lead[k][7])
                ks = {k for k in ks if not lead[k][7]}
            calls = [[byrank[r][kind][k] for r in ranks] for k in sorted(ks)]
            res.setdefault("calls", {})[kind] = len(calls)
            for name, ipre, ia, ie in phases:
                res[name] = _phase(calls, ranks, ipre, ia, ie, bcast=kind == "x")
            if kind == "x" and calls:
                res["exchange_ms"] = round(1e3 * sum(row[5] - row[0] for c in calls for row in c)
                                           / (len(calls) * len(ranks)), 3)
        out[pool] = res
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "sync":  # plan 121 step 0b: arrival skew vs the rest in each pool's collectives (busy)
        argv = argv[1:]
        t0 = float(argv[1]) if len(argv) > 1 else None
        t1 = float(argv[2]) if len(argv) > 2 else None
        print(json.dumps(sync_summary(argv[0], t0, t1), indent=1))
        return
    only_gc = "--gc" in argv
    argv = [x for x in argv if x != "--gc"]
    t0 = float(argv[1]) if len(argv) > 1 else None
    t1 = float(argv[2]) if len(argv) > 2 else None
    s = summarize(argv[0], t0, t1)
    if only_gc:
        s = dict(pools=gc_pools(s), procs={p: v["gc"] for p, v in s.items()})
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
