"""Plan 173's replay: agreed restore readiness (the pool profile's restore_agree) against today's step-end restore
drain, on a served job's step sequence, with PDPrefillScheduler's real restore code on 16 stub ranks per pool.

Every rank (4 DP groups x 4 TP ranks; rank r serves group r // 4) is a PDPrefillScheduler holding only its restore
and composition state (`stub_rank`), set up by the real `_async_restore_setup` / `_restore_agree_setup` with the
served prefill pools' fields (the coded tier, the rule's X; own marks on). Its stager is a model (`RankModel`) of an
engine's split-layout RestoreStager and of the rank's host-plane worker in model time: the worker stages the rank's own
group's restore slices in order (tau ms each), after any urgent spill chunk (tau_s ms each: spills go ahead of
restores on the worker), at a per-rank, per-step speed factor (lognormal, sigma; the same draws for every rule:
paired runs); the step's pieces issue what it finished, and a drain waits for the rest up to its mark (and, under
the rule, up to its deadline). Per step and per rank the replay runs the scheduler's own `_plan_restores` (the
admission's batches), `compose_windows` (the windows: restoring requests skipped), `_restores_issued` (today's drain,
or the rule's bounded drain and flags) and `_sx_restore_agree` (the pool's agree: MIN of the flags over the 16 ranks,
then the postponements and the release); the rows a postponement defers (`next_rows`: the next window step's rows of
the postponed requests, compose_windows' walk).

Inputs (a job's 01-command artifacts): state_samples.jsonl (each pool's step trace: step numbers, end times, rows,
spill_blocks; rank_spread: the slowest rank's restore drain, restore_issue_max), service/service/requests.jsonl (chat
requests: pool, group, t_admit, prompt_tokens, cached_tokens, place.host), the profiling window (j773:
profiler-e2e13-miss windows.json; else agentx_run/agentx/profile_export.jsonl). Steps run from 60 s before the
profiling phase to its end; steps the trace lacks (no rows) are idle steps at interpolated times. An admission belongs
to the first step that ends at or after its t_admit; it joins its group's queue at its cached depth with the
scheduler's snapshot cuts (main depth window-aligned, near-end 3,072 when planned; branch cuts not modelled). A step's
model duration is its observed period less its observed slowest drain, plus the replay's slowest drain (the step's
agree waits for the slowest rank). The pool's spill blocks of a step go to its groups in proportion to their
admitted compute tokens (evenly without admissions), each rank spilling its shard's half in 64-block chunks.

Checks (every step, every rank): (a) a window reads a restored request's blocks only when every rank of its group
issued all of its slices; (b) a host entry is released only when every rank of its group issued its slices; (c) the
ranks' replicated restore state (batches, ready steps, postponements, backlogs, restoring set, held entries,
counters) is identical. Negative controls: control="bypass" (each rank decides alone: its own flags back from the
agree) and control="early_release" (a postponed batch's held entries are not held again) must fail them.

    python -m merlin.serving.qwen3_8_flash_next.service.restore_agree_replay j785 [--calibrate] [--json out.json]

Light steps: fewer than 1,000 pool spill blocks; loaded window [t0 + 300, t1 - 30] of the profiling phase.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

ART = Path("/home/ec2-user/merlin/.vibesys-state/.artifacts/qwen-agentx-2chip")
WINDOWS_J773 = Path("/home/ec2-user/scratch/profiler-e2e13-miss/sg/windows.json")
POOLS = ("prefill0", "prefill1")
G, TP = 4, 4
NR = G * TP
BLOCK, CHUNK, SHARDS = 32, 64, 2
W, TW = 8, 512  # windows per group and rows per window (T = 4,096 per group, 16,384 per pool)
CAP = G * W * TW
SKIP_S, TAIL_S, LEAD_S = 300.0, 30.0, 60.0
LIGHT = 1000  # pool spill blocks below which a step is light
SNAP_MARGIN, SNAP_MIN_GAIN, NEAR_END, NEAR_MIN_GAIN, CHUNK_T = 4, 512, 3072, 16384, 4096
# plan 173's frozen stage-0 lines (VALID: today's rule against these; GO / KILL at X = 10)
FROZEN = dict(
    j773=dict(drain=(19.7, 28.6), share10=(8.2, 10.7), rows=(15429, 15458), net_go=10.0),
    j785=dict(drain=(20.4, 16.4), share10=(7.1, 7.2), rows=(14601, 14747), net_go=8.0, net_kill=4.0),
)
# the switches the stub ranks read from the environment, whatever the calling one holds: no forced postponements, the
# diagnostics off (own marks on a stager turn plan 111's on regardless)
RANK_ENV = {"FLASHNEXT_PD_RESTORE_AGREE_FORCE": "0", "FLASHNEXT_PD_KV_DIAG": "0", "FLASHNEXT_CPU_DIAG": "0"}


class RankModel:
    """One rank's split-layout RestoreStager and host-plane worker in model time (ms). `add(n, group)` queues a
    restore's n slices (the per-group tally `added_by`), `spill(k)` k urgent spill chunks (ahead of every slice not
    started yet). The worker stages a slice in tau ms and a spill chunk in tau_s ms while the launch thread waits in
    a drain, k_in times slower otherwise (the step's launches hold the GIL, and slices wait for the pieces' issue),
    times the step's speed factor f. `advance(t)` commits the jobs the worker starts before t; `pieces(t)` issues
    what it finished by t; `drain(upto, deadline)` waits from `now` for the slices up to `upto`, no later than
    `deadline` (seconds, the scheduler's clock), and issues them; `wait` sums the step's drain waits."""

    plane = None

    def __init__(self, tau: float, tau_s: float, k_in: float = 1.0):
        self.tau, self.tau_s, self.k_in, self.f = float(tau), float(tau_s), float(k_in), 1.0
        self.slow = True  # the launch thread is not waiting in a drain
        self.added = self.issued = 0
        self.added_by: dict = {}
        self.stats = dict(restores=0, slices=0)
        self.cursor = 0.0  # the worker is free from here (end of its committed jobs)
        self.urgent = self.rq = 0  # pending spill chunks / restore slices not started
        self.comp: list = []  # completion times of the committed restore slices, in order
        self.now = self.wait = 0.0

    @property
    def pending(self) -> bool:
        return self.issued < self.added

    def add(self, n: int, group=None) -> None:
        self.added += int(n)
        self.rq += int(n)
        self.added_by[group] = self.added
        self.stats["restores"] += 1

    def spill(self, k: int) -> None:
        self.urgent += int(k)

    def new_step(self) -> None:
        pass

    def _durs(self) -> tuple:
        m = self.f * (self.k_in if self.slow else 1.0)
        return self.tau_s * m, self.tau * m

    def advance(self, t: float) -> None:
        ds, dr = self._durs()
        while (self.urgent or self.rq) and self.cursor < t:
            if self.urgent:
                self.cursor += ds
                self.urgent -= 1
            else:
                self.cursor += dr
                self.rq -= 1
                self.comp.append(self.cursor)
        if not (self.urgent or self.rq) and self.cursor < t:
            self.cursor = t

    def done_by(self, t: float) -> int:
        return bisect.bisect_right(self.comp, t)

    def completion(self, m: int) -> float:
        """When slice m (1-based, cumulative) is staged, with no new job (none comes before the next step): the same
        additions as `advance` (the same float: a wait for it ends with it issued)."""
        if m <= len(self.comp):
            return self.comp[m - 1]
        ds, dr = self._durs()
        cur, k = self.cursor, len(self.comp)
        for _ in range(self.urgent):
            cur += ds
        while k < m:
            cur += dr
            k += 1
        return cur

    def pieces(self, t: float) -> None:
        """The step's pieces up to t: every slice the worker finished is issued."""
        self.advance(t)
        d = self.done_by(t) - self.issued
        if d > 0:
            self.issued += d
            self.stats["slices"] += d

    def drain(self, upto=None, deadline=None) -> bool:
        top = self.added if upto is None else min(int(upto), self.added)
        if self.issued >= top:
            return True
        self.advance(self.now)  # what started before the wait runs at the step's speed
        self.slow = False
        end = max(self.now, self.completion(top))
        if deadline is not None:
            end = min(end, max(self.now, 1e3 * float(deadline)))
        self.wait += end - self.now
        self.now = end
        self.pieces(end)
        self.slow = True
        return self.issued >= top


class _Host:
    """HostTier's restore holds for the stub ranks (entries: the restored requests' ids)."""

    def __init__(self):
        self.hold_restores = False
        self.restoring: list = []

    def release_restores(self) -> None:
        self.restoring.clear()


class _Seq:
    __slots__ = ("rid", "prompt", "done_prompt", "cuts", "in_prefill", "req", "adm", "host", "group", "slices")

    def __init__(self, rid, group, prompt, cached, host):
        self.rid, self.group, self.host = rid, group, host
        self.prompt = range(prompt)
        self.done_prompt = min(cached, prompt - 1)
        self.cuts = cuts_of(prompt, self.done_prompt)
        self.in_prefill = True
        self.req = SimpleNamespace(group=group, blocks=range(host // BLOCK))
        self.adm = dict(host=host)
        self.slices = None  # the scheduler's _restore_slices, once (run)


def _steps_of(d0: int, cuts) -> int:
    n, d = 0, d0
    for t in cuts:
        while d < t:
            d += min(t - d, CHUNK_T)
            n += 1
    return n


def cuts_of(P: int, d0: int) -> list:
    """The scheduler's snapshot cuts of a request of P tokens restored at d0 (agentx_scheduler._plan_snapshots under
    the served flags: SNAPSHOT_ALIGN=window, SNAPSHOT_MIN_GAIN=512, NEAR_END=3072 with MIN_GAIN 16,384; one 4,096
    prefill bucket; branch cuts not modelled)."""
    S = BLOCK * ((P - SNAP_MARGIN) // BLOCK) if P > SNAP_MARGIN else 0
    if S <= d0 or S < BLOCK:
        return []
    M = d0 + TW * ((S - d0) // TW)
    M = M if M > d0 else S
    if M - d0 < SNAP_MIN_GAIN:
        return []
    cuts = [M]
    t = M - NEAR_END
    if M - d0 >= NEAR_MIN_GAIN and t > d0 and _steps_of(d0, [t, M]) <= _steps_of(d0, [M]):
        cuts = [t, M]
    return cuts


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


def rule_profile(rule: dict | None) -> SimpleNamespace:
    """The served prefill pools' fields the restore code reads, with the rule's (None: today's drain, restore_agree
    off; else X ms, no read-backs: the stub ranks have no device)."""
    return SimpleNamespace(host_codec=True, restore_agree=rule is not None,
                           restore_agree_wait_ms=float(rule["X"]) if rule is not None else 0.0, restore_agree_verify=0)


def next_rows(S, segs, g: int, rids) -> int:
    """The rows requests `rids` get in group g's next window step as compose_windows would build it with this step's
    progress applied (predict_windows' walk; the requests whose restore is ready by then in it): a postponement's
    deferred rows."""
    W, Tw = S.W, S.window
    adv = {id(s): n for s, gg, n in segs if gg == g}
    nxt = S.step_no + 1
    w = rows = 0
    for s in S.running[g]:
        if w >= W:
            break
        if not s.in_prefill or S.restoring.get(s.rid, 0) > nxt:
            continue
        d = s.done_prompt + adv.get(id(s), 0)
        if d >= len(s.prompt):
            continue
        cuts = [x for x in s.cuts if x > d]
        end = cuts[0] if cuts else len(s.prompt)
        n = min(end - d, (W - w) * Tw)
        if s.rid in rids:
            rows += n
        w += -(-n // Tw)
    return rows


def stub_rank(rank: int, model: RankModel, running: list, rule: dict | None, log=None):
    """A PDPrefillScheduler with only its restore and composition state, set up by the real _async_restore_setup and
    _restore_agree_setup with `rule_profile(rule)` (RANK_ENV in the environment); `running` (the groups' queues) is
    shared by the pool's stubs."""
    from .pd_prefill_sched import PDPrefillScheduler

    S = PDPrefillScheduler.__new__(PDPrefillScheduler)
    S.profile = rule_profile(rule)
    S.G, S.rank, S.own, S.log, S.step_no, S.live = G, rank, rank // TP, log or (lambda *_: None), 0, {}
    S.W, S.window, S.T = W, TW, W * TW
    S.running = running
    S.sampling = lambda s, k: None
    S.eng = SimpleNamespace(host_stager=lambda: model, host=SimpleNamespace(chunk=CHUNK), kv_shards=SHARDS)
    S.host_layout = dict(chunk=CHUNK, shards=SHARDS)
    S.exporter_async = None
    S.tries = [SimpleNamespace(host=_Host()) for _ in range(G)]
    S.agree = lambda flags: flags  # replaced per step by the pool's MIN (run)
    with _env(**RANK_ENV):
        S._async_restore_setup()
        S._restore_agree_setup()
    assert S.stager is model and S.restore_own
    assert (S.restore_agree is not None) == (rule is not None), S.restore_agree_refused
    S._ra_clock = lambda: model.now / 1e3
    S._restore_slices = lambda s: s.slices  # PDPrefillScheduler._restore_slices's value, computed once per request
    return S


def replicated(S) -> tuple:
    """A rank's replicated restore state (batches without their per-rank mark, holder bit and verify records)."""
    c = S.restore_counters
    keys = sorted(k for k in c if k not in ("forced_slices", "forced_steps", "carried_slices", "verified_batches",
                                            "verified_blocks"))
    return (tuple((g, tuple((b[0], b[2], tuple(sorted((k, tuple(v)) for k, v in b[3].items())), tuple(b[5]), b[6])
                            for b in q)) for g, q in sorted(S._rq_batches.items())),
            tuple(sorted(S._rq_backlog.items())), tuple(sorted(S.restoring.items())),
            tuple(tuple(tr.host.restoring) for tr in S.tries), tuple((k, c[k]) for k in keys))


# ---------------------------------------------------------------------------------------------- a served job
def _job_dir(job: str) -> Path:
    p = Path(job)
    return p if p.is_dir() else ART / job / "01-command"


def profiling_window(job: str) -> tuple:
    if job == "j773" and WINDOWS_J773.exists():
        w = json.loads(WINDOWS_J773.read_text())["j773"]
        return float(w["t0"]), float(w["t1"])
    a, b = [], []
    with open(_job_dir(job) / "agentx_run/agentx/profile_export.jsonl") as fh:
        for line in fh:
            if "profiling" not in line:
                continue
            m = json.loads(line).get("metadata", {})
            if m.get("benchmark_phase") == "profiling" and not m.get("was_cancelled"):
                a.append(m["request_start_ns"] / 1e9)
                b.append(m["request_end_ns"] / 1e9)
    return min(a), max(b)


def load_job(job: str) -> dict:
    """Per pool: the step sequence (traced and idle steps with their end times), the observed fields, the
    admissions per step; the loaded window."""
    d = _job_dir(job)
    t0, t1 = profiling_window(job)
    tr = {p: {} for p in POOLS}
    rs = {p: {} for p in POOLS}
    with open(d / "state_samples.jsonl") as fh:
        for line in fh:
            o = json.loads(line)
            for p, v in (o.get("prefill") or {}).items():
                if p in tr:
                    for e in v.get("step_trace") or ():
                        tr[p][e["step"]] = e
                    for e in v.get("rank_spread") or ():
                        rs[p][e["step"]] = e
    reqs = []
    with open(d / "service/service/requests.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            pl = r.get("place") or {}
            if (r.get("type") != "request" or r.get("kind") != "chat" or not r.get("t_admit")
                    or pl.get("pool") not in tr):
                continue
            reqs.append((float(r["t_admit"]), int(r["rid"]), pl["pool"], int(pl["group"]), int(r["prompt_tokens"]),
                         int(r.get("cached_tokens") or 0), int(pl.get("host") or 0)))
    reqs.sort()
    ts_, tm_ = 0, 0.0  # the leaders' drain-tail rate (ms per slice the drain waited for)
    for p in POOLS:
        for e in tr[p].values():
            if (e.get("restore_tail_slices") or 0) > 0 and e.get("plane_tail_ms") is not None:
                ts_ += e["restore_tail_slices"]
                tm_ += e["plane_tail_ms"]
    out = {}
    for p in POOLS:
        T = tr[p]
        traced = sorted(s for s in T if t0 - LEAD_S <= T[s]["t"] <= t1)
        s0, s1 = traced[0], traced[-1]
        t_end, steps = {}, list(range(s0, s1 + 1))
        prev = None
        for s in traced:  # idle steps between traced ones: interpolated end times
            if prev is not None and s > prev + 1:
                for k in range(prev + 1, s):
                    t_end[k] = T[prev]["t"] + (T[s]["t"] - T[prev]["t"]) * (k - prev) / (s - prev)
            t_end[s] = T[s]["t"]
            prev = s
        ts = [t_end[s] for s in steps]
        adm = collections.defaultdict(list)
        for ta, rid, pool, g, P, cached, host in reqs:
            if pool != p or ta < t_end[s0] - 1.0:
                continue
            i = bisect.bisect_left(ts, ta)
            if i < len(steps):
                adm[steps[i]].append((rid, g, P, cached, host))
        period = {s: 1e3 * (t_end[s] - t_end[s - 1]) for s in steps[1:]}
        out[p] = dict(steps=steps[1:], t=t_end, traced={s: T[s] for s in traced}, rimax={
            s: float((rs[p].get(s) or {}).get("restore_issue_max") or 0.0) for s in traced}, period=period,
            adm=dict(adm))
    return dict(job=job, pools=out, window=(t0 + SKIP_S, t1 - TAIL_S), t0=t0, t1=t1,
                tau_tail=round(tm_ / ts_, 2) if ts_ else 10.0)


SPLITS = ("admitted", "even")


def _spill_split(spill: int, adm: list, how: str = "admitted") -> list:
    """The pool's spill blocks of a step per group (the trace has the pool's total only): "admitted" by the groups'
    admitted compute tokens (else evenly); "even" a quarter each. j785's heavy steps (>= 1,000 spill blocks) fit
    "even" with tau_s 10 (the slowest rank's drain 37.4 / 26.5 ms at k_in 1.5 against 38.0 / 31.9 observed), where
    "admitted" with tau_s 20 gives 102.5 / 65.2; j773's lie between the two (81.1 / 100.1 observed)."""
    if how == "even":
        return [spill / G] * G
    w = [0.0] * G
    for _, g, P, cached, _ in adm:
        w[g] += max(0, P - cached)
    tot = sum(w)
    return [spill * x / tot for x in w] if tot > 0 else [spill / G] * G


# ---------------------------------------------------------------------------------------------- the replay
class Violation(AssertionError):
    pass


def run(J: dict, pool: str, rule: dict | None, *, tau: float = 10.0, tau_s: float = 20.0, k_in: float = 2.5,
        sigma: float = 0.4, seed: int = 173, control: str | None = None, strict: bool = True,
        split: str = "admitted") -> dict:
    """One pool of a loaded job under today's drain (rule None) or the agreed rule (dict X: its wait cap in ms).
    Returns per step the slowest rank's drain, the rows, the deferred rows and the postponements, and the checks'
    counts (strict: the first failure raises Violation). split: the spill blocks' split over the groups
    (_spill_split)."""
    from .pd_prefill_sched import PDPrefillScheduler

    P = J["pools"][pool]
    running = [[] for _ in range(G)]
    models = [RankModel(tau, tau_s, k_in) for _ in range(NR)]
    orig_release = PDPrefillScheduler._restores_release
    patched = None
    if control == "early_release":  # the negative control: a postponed batch's held entries are not held again
        def patched(self, nxt):
            for tr in self.tries:
                tr.host.release_restores()
            for g, q in self._rq_batches.items():
                while q and q[0][0] <= nxt:
                    b = q.popleft()
                    if self.restore_agree is not None and b[6]:
                        self._ra_released(b)
                left = sum(b[2] for b in q)
                self._rq_backlog[g] = min(max(0, self._rq_backlog[g] - self.restore_step_slices), left)
                self.tries[g].host.restoring.extend(he for b in q if not b[6] for he in b[3].get(g, ()))
    ranks = [stub_rank(r, models[r], running, rule) for r in range(NR)]
    if patched is not None:
        for R in ranks:
            R._restores_release = patched.__get__(R)
    ends = [dict() for _ in range(NR)]  # rank -> rid -> its slices' end on the rank's stager
    rng = random.Random(seed)
    viol = collections.Counter()
    out = dict(steps={}, viol=viol)
    clock = 0.0

    def fail(kind, msg):
        viol[kind] += 1
        if strict:
            raise Violation(f"{J['job']} {pool} {kind}: {msg}")

    for s in P["steps"]:
        obs = P["traced"].get(s)
        per = P["period"][s]
        base = max(0.0, per - P["rimax"].get(s, 0.0)) if obs is not None else per
        T0 = clock
        for r, m in enumerate(models):
            m.f = math.exp(sigma * rng.gauss(0.0, 1.0) - sigma * sigma / 2) if sigma else 1.0
            m.advance(T0)
        adm = P["adm"].get(s, ())
        held0 = [{g: len(tr.host.restoring) for g, tr in enumerate(R.tries)} for R in ranks]
        for R in ranks:
            R.step_no = s
            R.restoring = {rid: x for rid, x in R.restoring.items() if x > s and rid in R.live}
        rids = []
        for rid, g, Pt, cached, host in adm:
            seq = _Seq(rid, g, Pt, cached, host)
            seq.slices = PDPrefillScheduler._restore_slices(ranks[0], seq) if host > 0 else 0
            running[g].append(seq)
            for r, R in enumerate(ranks):
                R.live[rid] = seq
                if host > 0:
                    if R.own == g:
                        R.stager.add(R._restore_slices(seq), group=g)
                        ends[r][rid] = R.stager.added
                    R.tries[g].host.restoring.append(rid)
            if host > 0:
                rids.append(rid)
        for r, R in enumerate(ranks):
            R._plan_restores(rids, held0[r])
        spill = int((obs or {}).get("spill_blocks") or 0)
        if spill:
            for g, b in enumerate(_spill_split(spill, adm, split)):
                k = -(-int(round(b / SHARDS)) // CHUNK) if b > 0 else 0
                for r in range(g * TP, g * TP + TP):
                    models[r].spill(k)
        segs = ranks[0].compose_windows()[3] if obs is not None else []
        for sq, g, n in segs:  # (a): a window reads a restored request only once every rank of its group issued it
            if sq.host > 0:
                for r in range(g * TP, g * TP + TP):
                    if models[r].issued < ends[r].get(sq.rid, 0):
                        fail("read_before_issue", f"step {s} rid {sq.rid} group {g} rank {r}")
        td = T0 + base
        for m in models:
            m.now, m.wait = td, 0.0
            m.pieces(td)
        held = [[set(tr.host.restoring) for tr in R.tries] for R in ranks]
        for R in ranks:
            R._restores_issued(segs if segs else None)
        deferred, postponed = 0, 0
        if rule is not None and segs:
            pend = [R._ra_pending for R in ranks]
            groups = pend[0][1]
            if any(p[1] != groups for p in pend):
                fail("mismatch", f"step {s}: the ranks' agreed groups differ")
            agreed = [min(v) for v in zip(*(p[2] for p in pend))] if groups else []
            if groups and 0 in agreed:
                for g, f in zip(groups, agreed):
                    if not f:
                        due = {rid for b in ranks[0]._rq_batches[g] if b[0] <= s + 1 for rid in b[5]}
                        deferred += next_rows(ranks[0], segs, g, due)
            for R, p in zip(ranks, pend):
                if control == "bypass":
                    R.agree = (lambda own: (lambda flags: list(own)))(p[2])
                else:
                    R.agree = (lambda v, mine: (lambda flags: (_same(flags, mine), list(v))[1]))(agreed, p[2])
                st = SimpleNamespace(ra=None)
                R._sx_restore_agree(st)
                postponed = max(postponed, st.ra[0] if st.ra else 0)
        for r, R in enumerate(ranks):  # (b): a released host entry was issued on every rank of its group
            for g, tr in enumerate(R.tries):
                for rid in held[r][g] - set(tr.host.restoring):
                    for q in range(g * TP, g * TP + TP):
                        if models[q].issued < ends[q].get(rid, 0):
                            fail("release_before_issue", f"step {s} rank {r} rid {rid} group {g} (rank {q})")
                            break
        st0 = replicated(ranks[0])
        for r in range(1, NR):  # (c): every rank's replicated state is the same
            if replicated(ranks[r]) != st0:
                fail("mismatch", f"step {s}: rank {r}'s replicated restore state differs from rank 0's")
                break
        drain = max(m.wait for m in models)
        rows = sum(n for _, _, n in segs)
        out["steps"][s] = dict(drain=drain, rows=rows, deferred=deferred, postponed=postponed,
                               wait=[round(m.wait, 3) for m in models])
        clock = T0 + base + drain
        done = []
        for sq, g, n in segs:
            sq.done_prompt += n
            while sq.cuts and sq.cuts[0] <= sq.done_prompt:
                sq.cuts.pop(0)
            if sq.done_prompt >= len(sq.prompt):
                sq.in_prefill = False
                running[g].remove(sq)
                done.append(sq.rid)
        for R in ranks:
            for rid in done:
                R.live.pop(rid, None)
    out["counters"] = dict(ranks[0].restore_counters)
    out["rank_counters"] = [dict(R._ra_rank) for R in ranks] if rule is not None else None
    return out


def _same(flags, mine):
    if list(flags) != list(mine):
        raise Violation(f"a rank sent flags {flags} to the agree, its bounded drain set {mine}")


# ---------------------------------------------------------------------------------------------- metrics and verdict
def observed(J: dict, pool: str) -> dict:
    P, (a, b) = J["pools"][pool], J["window"]
    L = [s for s, e in P["traced"].items() if a <= e["t"] <= b and s - 1 in P["t"]]
    light = [s for s in L if (P["traced"][s].get("spill_blocks") or 0) < LIGHT]
    n = max(1, len(light))
    heavy = [s for s in L if (P["traced"][s].get("spill_blocks") or 0) >= LIGHT]
    return dict(steps=len(L), light=len(light), drain=sum(P["rimax"][s] for s in light) / n,
                heavy=len(heavy), heavy_drain=sum(P["rimax"][s] for s in heavy) / max(1, len(heavy)),
                share10=100.0 * sum(P["rimax"][s] > 10 for s in light) / n,
                rows=sum(P["traced"][s]["rows"] for s in L) / max(1, len(L)),
                light_rows=sum(P["traced"][s]["rows"] for s in light) / n,
                period=sum(P["period"][s] for s in light) / n, light_steps=light, all_steps=L)


def summarize(J: dict, pool: str, res: dict, today: dict | None = None) -> dict:
    """Light-step metrics of one run (and, given today's run, the saving against it); heavy_drain: the heavy steps'
    (>= 1,000 spill blocks, not judged by the frozen lines), cut_all: the drain cut over every loaded step."""
    ob = observed(J, pool)
    light, allst = ob["light_steps"], ob["all_steps"]
    n = max(1, len(light))
    S = res["steps"]
    heavy = sorted(set(allst) - set(light))
    out = dict(drain=sum(S[s]["drain"] for s in light) / n, share10=100.0 * sum(S[s]["drain"] > 10 for s in light) / n,
               heavy_drain=sum(S[s]["drain"] for s in heavy) / max(1, len(heavy)), n_all=len(allst),
               rows=sum(S[s]["rows"] for s in allst) / max(1, len(allst)),
               light_rows=sum(S[s]["rows"] for s in light) / n,
               deferred=sum(S[s]["deferred"] for s in light) / n, viol=dict(res["viol"]), n_light=len(light))
    c = res["counters"]
    if "restored_requests" in c:
        rr = max(1, c["restored_requests"])
        pd_ = c["postponed_distinct"]
        out.update(postponed_share=100.0 * pd_ / rr, extra_delay=(c["postponed_extra_steps"] / pd_) if pd_ else 0.0,
                   chained=(100.0 * c["chained_batches"] / c["released_postponed"]) if c["released_postponed"] else 0.0,
                   postponed_batches=c["postponed_batches"], restored_requests=c["restored_requests"],
                   agrees=c["agrees"])
        rk = res.get("rank_counters") or []
        out["switch_zero_ranks"] = [r for r, x in enumerate(rk) if x["agree_n"] <= 0]
        out["capped_drains"] = sum(x["agree_capped"] for x in rk)
    if today is not None:
        cut = sum(today["steps"][s]["drain"] - S[s]["drain"] for s in light) / n
        price = ob["period"] / CAP  # ms of a light step per row (frozen: deferred rows x period / 16,384)
        rows_today = sum(today["steps"][s]["rows"] for s in allst) / max(1, len(allst))
        out.update(drain_cut=cut, net=cut - out["deferred"] * price,
                   cut_all=sum(today["steps"][s]["drain"] - S[s]["drain"] for s in allst) / max(1, len(allst)),
                   deferred_pct=100.0 * out["deferred"] / max(1.0, out["light_rows"]),
                   rows_delta_pct=100.0 * (out["rows"] - rows_today) / max(1.0, rows_today))
    return out


RULES = [("today", None)] + [(f"X={x}", dict(X=x)) for x in (0, 5, 10, 25, 50)]


def evaluate(J: dict, params: dict, rules=RULES) -> dict:
    out = {}
    for pool in POOLS:
        res_today = run(J, pool, None, **params)
        out[pool] = {"today": summarize(J, pool, res_today), "observed": {
            k: v for k, v in observed(J, pool).items() if k not in ("light_steps", "all_steps")}}
        for name, rule in rules:
            if rule is None:
                continue
            out[pool][name] = summarize(J, pool, run(J, pool, rule, **params), res_today)
    return out


def pooled(ev: dict, name: str, key: str) -> float:
    n = [ev[p][name]["n_light"] for p in POOLS]
    return sum(ev[p][name][key] * k for p, k in zip(POOLS, n)) / max(1, sum(n))


def calibrate(J: dict, grid=None, split: str = "admitted") -> list:
    """Today's rule with tau fixed at the job's measured drain-tail rate (J["tau_tail"]: the leaders' plane_tail_ms
    per restore_tail_slices) over a (k_in, tau_s, sigma) grid: each set's light-step drain mean and share over 10 ms
    per pool against the frozen lines (score: |log ratio| / log 1.35 + |share diff| / 4, summed over the pools)."""
    fz, tau = FROZEN[J["job"]], J["tau_tail"]
    grid = grid or [(k, ts, sg) for k in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0) for ts in (10.0, 20.0, 30.0)
                    for sg in (0.3, 0.6, 0.9)]
    rows = []
    for k_in, tau_s, sg in grid:
        sc, per = 0.0, []
        for i, pool in enumerate(POOLS):
            m = summarize(J, pool, run(J, pool, None, tau=tau, tau_s=tau_s, k_in=k_in, sigma=sg, split=split))
            sc += abs(math.log(max(1e-3, m["drain"]) / fz["drain"][i])) / math.log(1.35) + abs(
                m["share10"] - fz["share10"][i]) / 4.0
            per.append((round(m["drain"], 1), round(m["share10"], 1), round(m["rows"])))
        rows.append(dict(tau=tau, k_in=k_in, tau_s=tau_s, sigma=sg, split=split, score=round(sc, 3), pools=per))
    return sorted(rows, key=lambda r: r["score"])


def valid(J: dict, ev: dict) -> dict:
    fz, out = FROZEN[J["job"]], {}
    for i, pool in enumerate(POOLS):
        t = ev[pool]["today"]
        out[pool] = dict(drain=(round(t["drain"], 1), fz["drain"][i], abs(t["drain"] / fz["drain"][i] - 1) <= 0.35),
                         share10=(round(t["share10"], 1), fz["share10"][i],
                                  abs(t["share10"] - fz["share10"][i]) <= 4.0),
                         rows=(round(t["rows"]), fz["rows"][i], abs(t["rows"] / fz["rows"][i] - 1) <= 0.03))
    out["valid"] = all(v[2] for p in POOLS for v in out[p].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--tau", type=float, default=None, help="drain ms per slice (default: the job's tail rate)")
    ap.add_argument("--tau-s", type=float, default=20.0)
    ap.add_argument("--k-in", type=float, default=2.5)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--spill-split", default="admitted", choices=SPLITS, help="the spill blocks' split over groups")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    J = load_job(a.job)
    res = dict(job=a.job)
    params = dict(tau=a.tau if a.tau is not None else J["tau_tail"], tau_s=a.tau_s, k_in=a.k_in, sigma=a.sigma,
                  split=a.spill_split)
    if a.calibrate:
        cal = calibrate(J, split=a.spill_split)
        res["calibration"] = cal[:8]
        for r in cal[:8]:
            print("calibration", r)
        params = {k: cal[0][k] for k in ("tau", "k_in", "tau_s", "sigma", "split")}
    res["params"] = params
    ev = evaluate(J, params)
    res["eval"], res["valid"] = ev, valid(J, ev)
    print(json.dumps(res["valid"]))
    for pool in POOLS:
        for name, m in ev[pool].items():
            print(a.job, pool, name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()})
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
