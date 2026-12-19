"""Plan 111's restore-drain replay: PDPrefillScheduler's real restore planning and step-end drain
(`_async_restore_setup`, `_plan_restores`, `_restores_issued`) driven by a served job's host-restore admissions, under
today's drain rule and the own-marks rule (PDPrefillScheduler.own_marks), with a worker model in place of the
host-plane worker.

One stub rank per DP group of a pool (its TP ranks hold the same group's restores): each has a group-local model
stager (an engine's split-layout RestoreStager: it queues only its own group's restores, with the per-group tally)
that issues up to K slices per step in the background (the step's between pieces, while the host-plane worker stages
them) and charges tau ms for every slice the step-end drain has to wait for. Every rank plans every group's batches
(replicated); the pool's drain in a step is the largest over its ranks (the step's agree waits for the slowest rank).
`shared=True` gives every rank one stager that queues every group's restores without a tally (the CPU fakes): both
rules then drain alike.

The replay also checks, every step and on every rank, that (1) the replicated restore state (batches' ready steps,
slices and held entries, backlogs, the restoring set, the hosts' held entries, the planning counters) is the same on
every rank and under both rules, and (2) every slice a rank's stager holds of a batch due at the next step is issued
by the step's end (the invariant the rule must keep).

    python -m merlin.serving.qwen3_8_flash_next.service.restore_drain_replay j679 [--K 32] [--tau 18,8]

Job inputs (the job's 01-command artifacts): state_samples.jsonl (each pool's step trace: step numbers and times, the
leader's step_ms / pw_ms / ac_ms / restore_issue_ms), service/service/requests.jsonl (chat requests' placement:
pool, group, host tokens; t_admit) and agentx_run/agentx/profile_export.jsonl (the profiling window). An admission
belongs to the first traced step whose time is at or after its t_admit. A restore's slices are its busiest shard's
64-block chunks + 1 state (the scheduler's `_restore_slices`, on contiguous block ids: round robin over the shards).
Observed per loaded step (window [t0 + 300, t1 - 30], e2e6's): the leader's restore_issue_ms + its retire
(step_ms - pw_ms - ac_ms: the step's agree wait and release).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

ART = Path("/home/ec2-user/merlin/.vibesys-state/.artifacts/qwen-agentx-2chip")
POOLS = ("prefill0", "prefill1")
G = 4
SKIP_S, TAIL_S = 300.0, 30.0
BLOCK = 32
CHUNK, SHARDS = 64, 2  # the served host tier's chunk (blocks) and kv shards per group


class ModelStager:
    """RestoreStager's interface for the replay (no device, no worker thread): `add(n, group)` queues a
    restore's n slices (the per-group tally `added_by` unless `tally` is False), `background(k)` issues up to k queued
    slices (the step's between pieces), `drain(upto)` issues the rest up to slice `upto` and charges tau_ms per slice
    (the wait for the worker)."""

    plane = None

    def __init__(self, tau_ms: float, tally: bool = True):
        self.tau_ms = float(tau_ms)
        self.added = self.issued = 0
        if tally:
            self.added_by: dict = {}
        self.stats = dict(restores=0, slices=0)
        self.wait_ms = 0.0  # drains' waits so far
        self.drained = 0  # slices the drains issued so far

    @property
    def pending(self) -> bool:
        return self.issued < self.added

    def add(self, n: int, group=None) -> None:
        self.added += int(n)
        if hasattr(self, "added_by"):
            self.added_by[group] = self.added
        self.stats["restores"] += 1

    def new_step(self) -> None:
        pass

    def tick(self) -> None:
        pass

    def background(self, k: int) -> None:
        d = max(0, min(self.added, self.issued + int(k)) - self.issued)
        self.issued += d
        self.stats["slices"] += d

    def drain(self, upto: int | None = None) -> None:
        top = self.added if upto is None else min(int(upto), self.added)
        d = max(0, top - self.issued)
        self.issued += d
        self.stats["slices"] += d
        self.drained += d
        self.wait_ms += d * self.tau_ms


class _Host:
    """HostTier's restore holds (hold_restores, restoring, release_restores) for the stub ranks."""

    def __init__(self):
        self.hold_restores = False
        self.restoring: list = []

    def release_restores(self) -> None:
        self.restoring.clear()


@contextlib.contextmanager
def _env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stub_rank(G: int, own: int, tau_ms: float, *, own_marks: bool, diag: bool = True, shared: bool = False,
              chunk: int = CHUNK, shards: int = SHARDS, log=None):
    """A PDPrefillScheduler with only its restore state, set up by the real _async_restore_setup (own_marks and the
    diagnostics' switches as given) around a ModelStager."""
    from .pd_prefill_sched import PDPrefillScheduler

    S = PDPrefillScheduler.__new__(PDPrefillScheduler)
    S.profile = None  # no pool profile: its fields at their defaults (no proactive pre-spill)
    S.own_marks = own_marks
    S.G, S.rank, S.own, S.log, S.step_no, S.live = G, own, own, log or (lambda *_: None), 0, {}
    stager = ModelStager(tau_ms, tally=not shared)
    S.eng = SimpleNamespace(host_stager=lambda: stager, host=SimpleNamespace(chunk=chunk), kv_shards=shards)
    S.host_layout = dict(chunk=chunk, shards=shards)
    S.tries = [SimpleNamespace(host=_Host()) for _ in range(G)]
    d = "1" if diag else "0"  # every switch restore_diag_of reads, whatever the calling environment holds
    with _env(FLASHNEXT_PD_KV_DIAG=d, FLASHNEXT_CPU_DIAG=d):
        S._async_restore_setup()
    assert S.stager is stager and S.restore_own == own_marks
    return S


def _restore_slices_of(host: int, chunk: int = CHUNK, shards: int = SHARDS) -> int:
    """The scheduler's _restore_slices of a restore of `host` tokens on contiguous blocks (round robin over the
    shards)."""
    from .pd_prefill_sched import PDPrefillScheduler

    S = PDPrefillScheduler.__new__(PDPrefillScheduler)
    S.eng = SimpleNamespace(host=SimpleNamespace(chunk=chunk), kv_shards=shards)
    return S._restore_slices(SimpleNamespace(req=SimpleNamespace(blocks=range(host // BLOCK)), adm=dict(host=host)))


def replicated(S) -> tuple:
    """A rank's replicated restore state (the batches without their per-rank mark and holder bit)."""
    return (tuple((g, tuple((b[0], b[2], tuple(sorted((k, tuple(v)) for k, v in b[3].items()))) for b in q))
                  for g, q in sorted(S._rq_batches.items())),
            tuple(sorted(S._rq_backlog.items())), tuple(sorted(S.restoring.items())),
            tuple(tuple(tr.host.restoring) for tr in S.tries),
            tuple(S.restore_counters[k] for k in ("batches", "multi_step", "max_steps")))


def run(adm: dict, steps, *, G: int = G, K: int = 32, tau_ms: float = 18.0, own_marks: bool, shared: bool = False,
        check: bool = True) -> dict:
    """Replay admissions {step: [(rid, group, host tokens)]} over `steps` (consecutive step numbers) on G stub ranks
    (rank g = group g's). Returns per step the drain ms of every rank (`ms`), the slices each drain issued past the
    end of its own due batches (`forced`), and (check) the replicated state per step (`state`, equal on every rank:
    asserted) and the invariant's violations (`late`: must stay 0)."""
    ranks = [stub_rank(G, g, tau_ms, own_marks=own_marks, shared=shared) for g in range(G)]
    out = dict(ms={}, forced={}, state={} if check else None, late=0)
    for s in steps:
        new = adm.get(s, ())
        for R in ranks:
            R.step_no = s
            R.stager.new_step()
            R.restoring = {rid: r for rid, r in R.restoring.items() if r > s and rid in R.live}  # step()'s
            held0 = {g: len(tr.host.restoring) for g, tr in enumerate(R.tries)}
            rids = []
            for rid, g, host in new:  # admission: every rank books every group's restore, its stager its own
                seq = SimpleNamespace(req=SimpleNamespace(group=g, blocks=range(host // BLOCK)), adm=dict(host=host))
                R.live[rid] = seq
                if shared or g == R.own:
                    R.stager.add(R._restore_slices(seq), group=None if shared else g)
                R.tries[g].host.restoring.append(rid)  # HostTier.touch with hold_restores
                rids.append(rid)
            R._plan_restores(rids, held0)
            R.stager.background(K)
            due = [b for g, q in R._rq_batches.items() for b in q if b[0] <= s + 1 and (shared or g == R.own)]
            need = max([b[1] for b in due], default=0)
            w0, f0 = R.stager.wait_ms, R.restore_counters.get("forced_slices", 0)
            R._restores_issued()
            out["late"] += R.stager.issued < need
            out["ms"].setdefault(s, []).append(R.stager.wait_ms - w0)
            out["forced"].setdefault(s, []).append(R.restore_counters.get("forced_slices", 0) - f0)
        if check:
            st = [replicated(R) for R in ranks]
            assert all(x == st[0] for x in st), f"step {s}: the ranks' replicated restore state differs"
            out["state"][s] = st[0]
    return out


# ---------------------------------------------------------------------------------------------- a served job
def _job_dir(job: str) -> Path:
    p = Path(job)
    return p if p.is_dir() else ART / job / "01-command"


def load_job(job: str) -> dict:
    """The job's per-pool step traces, host-restore admissions per step and loaded window."""
    d = _job_dir(job)
    traces = {p: {} for p in POOLS}
    with open(d / "state_samples.jsonl") as fh:
        for line in fh:
            s = json.loads(line)
            for p in POOLS:
                for e in ((s.get("prefill") or {}).get(p) or {}).get("step_trace") or ():
                    traces[p][e["step"]] = e
    traces = {p: [v[k] for k in sorted(v)] for p, v in traces.items()}
    t0 = t1 = None
    with open(d / "agentx_run/agentx/profile_export.jsonl") as fh:
        for line in fh:
            m = json.loads(line)["metadata"]
            if m.get("benchmark_phase") == "profiling":
                a, b = m["request_start_ns"] / 1e9, m["request_end_ns"] / 1e9
                t0, t1 = (a, b) if t0 is None else (min(t0, a), max(t1, b))
    adm = {p: collections.defaultdict(list) for p in POOLS}
    ts = {p: [e["t"] for e in traces[p]] for p in POOLS}
    rid = 0
    with open(d / "service/service/requests.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("type") != "request" or r.get("kind") != "chat":
                continue
            pl = r.get("place") or {}
            p, host = pl.get("pool"), int(pl.get("host") or 0)
            if p not in adm or host <= 0 or not r.get("t_admit"):
                continue
            i = bisect.bisect_left(ts[p], r["t_admit"])
            if i >= len(ts[p]):
                continue
            rid += 1
            adm[p][traces[p][i]["step"]].append((rid, int(pl["group"]), host))
    return dict(traces=traces, adm={p: dict(v) for p, v in adm.items()}, window=(t0 + SKIP_S, t1 - TAIL_S), t0=t0,
                t1=t1)


def _corr(x, y) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def gate(J: dict, pool: str, K: int, tau_ms: float, check: bool = True) -> dict:
    """Both rules on one pool of a loaded job: per loaded step the pool's drain (max over its ranks) against the
    leader's observed retire + restore_issue."""
    T = J["traces"][pool]
    steps = range(T[0]["step"], T[-1]["step"] + 1)
    today = run(J["adm"][pool], steps, K=K, tau_ms=tau_ms, own_marks=False, check=check)
    own = run(J["adm"][pool], steps, K=K, tau_ms=tau_ms, own_marks=True, check=check)
    same = (today["state"] == own["state"]) if check else None
    a, b = J["window"]
    L = [e for e in T if a <= e["t"] <= b]
    rs = [e.get("restore_issue_ms") or 0.0 for e in L]
    ret = [(e.get("step_ms") or 0.0) - (e.get("pw_ms") or 0.0) - (e.get("ac_ms") or 0.0) for e in L]
    obs = [x + y for x, y in zip(rs, ret)]
    mb = [max(today["ms"][e["step"]]) for e in L]
    mf = [max(own["ms"][e["step"]]) for e in L]
    lb = [today["ms"][e["step"]][0] for e in L]
    n = max(1, len(L))
    return dict(pool=pool, K=K, tau_ms=tau_ms, steps=len(L), today=sum(mb) / n, own=sum(mf) / n,
                observed=sum(obs) / n, observed_restore_issue=sum(rs) / n, leader_today=sum(lb) / n,
                corr=_corr(mb, obs), saving=(sum(mb) - sum(mf)) / n,
                forced_today=sum(sum(today["forced"][e["step"]]) for e in L) / n,
                forced_own=sum(sum(own["forced"][e["step"]]) for e in L) / n,
                late=today["late"] + own["late"], replicated_same=same,
                today_ge300=sum(x >= 300 for x in mb) / n, own_ge300=sum(x >= 300 for x in mf) / n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job")
    ap.add_argument("--K", type=int, default=32, help="slices issued in the background per step (frozen: 32)")
    ap.add_argument("--tau", default="18,8", help="ms per drained slice, per pool (frozen: 18,8)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    taus = [float(x) for x in a.tau.split(",")]
    J = load_job(a.job)
    rows = [gate(J, p, a.K, taus[i if i < len(taus) else -1]) for i, p in enumerate(POOLS)]
    for r in rows:
        print(f"{a.job} {r['pool']} (K {r['K']}, tau {r['tau_ms']:g}; {r['steps']} loaded steps): today's rule "
              f"{r['today']:.1f} ms/step vs observed retire+restore_issue {r['observed']:.1f} (leader restore_issue "
              f"{r['observed_restore_issue']:.1f}, replay leader {r['leader_today']:.1f}); corr {r['corr']:.2f}; "
              f"own-marks rule {r['own']:.1f}; saving {r['saving']:.1f} ms/step; forced slices/step "
              f"{r['forced_today']:.2f} -> {r['forced_own']:.2f}; >=300 ms drains {r['today_ge300']:.3f} -> "
              f"{r['own_ge300']:.3f}; invariant violations {r['late']}; replicated state identical "
              f"{r['replicated_same']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
