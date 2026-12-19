"""Plan 118 stage 0 (CPU only): job 685's decode pool replayed through the three host-path cuts, on host-only engines.
An estimate from saved artifacts, not a device result.

Fixture (data/j685_decode_requests.json.gz, `extract` from j685's requests.jsonl and state_final.json): every request
the decode pool imported (tokens > 1: 3,575) as [group, t_announce, t_first, tokens, c1, c_d, max_new, cancelled]
(times in s from the first announce; t_announce = the first token's time less the export -> import time), and the
pool's counters (the replay's check: 3,575 imports, 67,778 chunks).

Model (the served lookahead order, service/pd_decode_lookahead.py; one replay per regime, one step per iteration):
- schedule(N): the requests whose final round ran in step N - 1 join their group; cancelled requests leave;
- prepare(N) while step N - 1 runs: B = the rung's peek over the composition's largest group, C = the context bucket
  of max(seq_len + 2L) (every row may still commit L tokens); patched (PrepPatcher, the chain's prepare) on one engine,
  today's prepare on a twin engine (same allocator calls, so the same block ids);
- read-back of N - 1: every live row commits 1..4 tokens (mean 2.32, plan 100's AL); a request that reached its
  token count finishes (a dead row of the prepared step N) or, when j685 cancelled it, leaves at schedule(N + 1);
- launch(N): the live rows at the rung's B and C = bucket(max(seq_len + L)): hit, or the patcher's launch class
  (mask_only / own_patch / b_shift / rebuild); today's launch rebuilds every miss (timed with `_chain_launch`'s
  static builders: the MoE mask before R0, then slots, block tables and the chain mask);
- late(N): j685's announces up to the step's time (PERIOD_S per step) queue FIFO per group; admission while
  running + importing < cap (max_seqs); the round is PDDecodeScheduler._plan_round (4 chunks per chip per step, then
  one final); book(N): PDDecodeScheduler._peek_next_round for every group as its own (the early-staged round).

Checks per step: the patched prepare's and every launch's device inputs equal a fresh build bit for bit
(decode_lookahead.check_static), the patched prepare equals today's prepare name for name, and the step in flight's
inputs are untouched until its read-back. Times: one thread, perf_counter around each call.

Regimes: b24 (B24, cap 24: j685), b16 (B16, cap 16), rungs ((16, 24), hold 64, cap 24: plan 100), pick ((16, 24),
hold 1: a repick every step, the most B shifts).

Also: plan 118's decode record parse (pd_rank.pd_record_parser with the profile's record_msgspec) against
parse_pd_records on j685-shaped decode payloads of 300-650 KB.

Usage: python -m merlin.serving.qwen3_8_flash_next.service.tests.prep_patch_replay [--extract <j685 01-command dir>]
       [--regimes b24,b16,rungs,pick] [--own 0] [--max-steps N] [--out summary.json]
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import json
import os
import random
import statistics as st
import time
from types import SimpleNamespace

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "j685_decode_requests.json.gz")
FIELDS = ["group", "t_announce", "t_first", "tokens", "c1", "c_d", "max_new", "cancelled"]
PERIOD_S = 0.0946  # j685's served decode period (its requests' implied step at AL 2.32: mean 94.6 ms)
COMMIT = ((1, 0.35), (2, 0.20), (3, 0.23), (4, 0.22))  # tokens committed per row and step: mean 2.32
PER_STEP, CHUNK_BYTES, FINAL_BYTES = 4, 14484992, 15341640  # j685's async hand-off (per importing core)
REGIMES = dict(b24=((24,), 1, 24), b16=((16,), 1, 16), rungs=((16, 24), 64, 24), pick=((16, 24), 1, 24))
NUM_BLOCKS = 120000  # per KV shard of a group (the replay's tables only: no KV)
GO = dict(prep_ms=0.6, fresh_ms=(2.0, 4.0), stage_hit=0.70, msgspec_x=1.8)


def extract(job_dir: str) -> dict:
    """The fixture from a P/D E2E job's saved outputs (01-command)."""
    rows = []
    for ln in open(os.path.join(job_dir, "service", "service", "requests.jsonl")):
        r = json.loads(ln)
        kv = (r.get("place") or {}).get("kv") or {}
        if r.get("tokens", 0) <= 1 or kv.get("chip_d") is None:
            continue
        t1 = r["t_first_token"]
        rows.append([kv["chip_d"], t1 - (kv.get("exported_to_imported_ms") or 0.0) / 1e3, t1, r["tokens"], kv["c1"],
                     kv["c_d"], r["max_new_tokens"], int(r.get("finish_reason") == "cancelled")])
    c0, t0 = min(x[0] for x in rows), min(x[1] for x in rows)
    for x in rows:
        x[0] -= c0
        x[1], x[2] = round(x[1] - t0, 4), round(x[2] - t0, 4)
    rows.sort(key=lambda x: (x[1], x[0]))
    fin = json.load(open(os.path.join(job_dir, "state_final.json")))
    pd = fin["replicas"][0]["stats"]["pools"]["decode"]["pd"]
    return dict(source=os.path.basename(os.path.dirname(os.path.normpath(job_dir))), fields=FIELDS, requests=rows,
                counters={k: pd[k] for k in ("imported", "finished", "cancelled", "decode_steps", "async_rounds",
                                             "async_chunks", "async_finals")})


def load(path: str = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def n_chunks(c1: int, c_d: int, S: int = 2) -> int:
    """ImportStager.begin's chunk count with the comp-slot pre-chunks (j685: 18.96 per import)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

    return (import_chunks(0, c_d, S) if c_d > 0 else 0) + import_chunks(c_d, c1, S)


class Rungs:
    """Plan 100's DecodeRungs (6f36b2df, service/decode_rungs.py): grows at once to the rung the step's largest group
    needs; shrinks only after `hold` consecutive steps fit a lower rung (to the largest rung those steps needed).
    peek at prepare (the composition), step at launch (the live rows)."""

    def __init__(self, ladder, hold: int):
        self.ladder, self.hold = tuple(sorted(ladder)), hold
        self.rung, self.fit, self.fit_need = self.ladder[0], 0, 0

    def need(self, nmax: int) -> int:
        return next(b for b in self.ladder if b >= max(1, nmax))

    def _next(self, nmax: int):
        need = self.need(nmax)
        if need >= self.rung:
            return need, 0, 0
        fit, fit_need = self.fit + 1, max(self.fit_need, need)
        return (fit_need, 0, 0) if fit >= self.hold else (self.rung, fit, fit_need)

    def peek(self, nmax: int) -> int:
        return self._next(nmax)[0]

    def step(self, nmax: int) -> int:
        self.rung, self.fit, self.fit_need = self._next(nmax)
        return self.rung


def _engines(own: int):
    """(patched, plain) host-only engines at the served decode geometry (test_decode_prep_patch.patch_engine), with
    the served H2D reuse (the chain's 1 MiB banks) and the KV sink."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_prep_patch import patch_engine

    qsa_sh.SINK_BLOCK = 1
    ep = patch_engine(own=own, num_blocks=NUM_BLOCKS)
    ef = patch_engine(own=own, num_blocks=NUM_BLOCKS)
    LA.set_prep_patch(ep, True, check=0)
    LA.set_prep_patch(ef, False)
    return ep, ef


def _plain_launch_build(eng, live, B: int, L: int, C: int):
    """Today's launch-time static inputs after a prepared-step miss (Engine._chain_launch with static=None, H2D reuse
    on): the MoE mask before Region 0, then slots, block tables and the chain mask. -> (pre-R0 s, total s)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as E

    banks = eng.__dict__.get("_h2d_reuse_banks")
    if banks is None:
        banks = eng._h2d_reuse_banks = ({}, {})
    parity = eng.__dict__.get("_h2d_reuse_parity", 0)
    eng._h2d_reuse_parity = parity ^ 1
    eng._h2d_reuse_ctx, eng._h2d_reuse_max = (banks[parity], {}), E.H2D_REUSE_MAX_BYTES
    reqs = list(live[eng.own])
    try:
        t0 = time.perf_counter()
        eng._moe_live([len(b) * L for b in live], B * L, "decode")
        t1 = time.perf_counter()
        eng._decode_slots(reqs, B, L)
        eng._decode_static_kv(reqs, B, L, C)
        eng._moe_live([len(b) for b in live], B, "mtp_decode")
        t2 = time.perf_counter()
    finally:
        eng._h2d_reuse_ctx = None
    return t1 - t0, t2 - t0


class _Run:
    """A running request on both engines."""

    __slots__ = ("rp", "rf", "left", "cancel", "gone", "i")

    def __init__(self, rp, rf, left: int, cancel: bool, i: int):
        self.rp, self.rf, self.left, self.cancel, self.gone, self.i = rp, rf, left, cancel, False, i


def _bucket(cs, n: int) -> int:
    return next(c for c in cs if c >= n)


def _q(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def _brief(v, scale=1e3) -> dict:
    return dict(n=len(v), mean=round(scale * st.fmean(v), 4) if v else None,
                p50=round(scale * _q(v, 0.5), 4) if v else None, p90=round(scale * _q(v, 0.9), 4) if v else None)


def replay(fx: dict, regime: str, own: int = 0, max_steps: int = 0, seed: int = 118, check: bool = True,
           log=print) -> dict:
    """One regime (module docstring). Returns the report (counts, classes, timings, staging hits, mismatches)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
    from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler as PDS

    ladder, hold, cap = REGIMES[regime]
    ep, ef = _engines(own)
    pp = LA._patcher(ep)
    G, L = ep.n_groups, ep.ecfg.mtp_k + 1
    span = max(L, 2 * ep.ecfg.mtp_k)
    cs = sorted(ep.ecfg.context_buckets)
    rng = random.Random(seed)
    toks, wts = zip(*COMMIT)
    R = fx["requests"]
    n = len(R)
    sch = SimpleNamespace(G=G, stager=SimpleNamespace(per_step=PER_STEP), importing=[[] for _ in range(G)],
                          step_no=0, eng=SimpleNamespace(own=own))
    queue = [collections.deque() for _ in range(G)]
    running = [[] for _ in range(G)]
    ru = Rungs(ladder, hold)
    pred = [None] * G  # per group: the round _peek_next_round predicted at the previous book
    T = dict(pp_prep=[], plain_prep=[], plain_fresh=[], pp_launch=[], pp_launch_pre=[], plain_launch=[],
             plain_launch_pre=[])
    cls = collections.Counter()
    plain_miss = 0
    bad, mism = [], []
    sh = dict(rounds=0, hits=0, bytes=0, hit_bytes=0, no_pred=0, differ=0, wasted=0, chunks=0, finals=0)
    sh_g = [[0, 0] for _ in range(G)]
    steps = launches = joins = finishes = cancels = b_shifts = c_shifts = 0
    i = 0
    t_base = R[0][1]
    inflight = None  # the patched engine's step in flight: (records used, their bytes)
    inflight_ids = set()
    release_after = []
    gc.collect()
    gc.disable()
    t_wall = time.perf_counter()
    try:
        while (i < n or any(queue) or any(sch.importing) or any(running)) and not (max_steps and launches >= max_steps):
            steps += 1
            if not (any(queue) or any(sch.importing) or any(running)) and i < n:  # idle: jump to the next announce
                steps = max(steps, int((R[i][1] - t_base) / PERIOD_S) + 1)
                inflight, inflight_ids, pred = None, set(), [None] * G
                pp.inflight = ()
            sch.step_no = steps
            now = t_base + steps * PERIOD_S
            # ---- schedule(N): cancelled requests leave (released: their seats and comp slots), joins
            for g in range(G):
                for x in running[g]:
                    if x.gone:
                        ep.release(x.rp)
                        ef.release(x.rf)
                running[g] = [x for x in running[g] if not x.gone]
                keep = []
                for s in sch.importing[g]:
                    if s.join_at is not None and s.join_at <= steps:
                        row = R[s.i]
                        rp, rf = ep.new_request(group=g), ef.new_request(group=g)
                        for e, r in ((ep, rp), (ef, rf)):
                            e.state.allocs[g].ensure_blocks(r, row[4] + row[6] + span)
                            r.seq_len = row[4]
                        running[g].append(_Run(rp, rf, row[3] - 1, bool(row[7]), s.i))
                        joins += 1
                    else:
                        keep.append(s)
                sch.importing[g] = keep
            composed = [list(running[g]) for g in range(G)]
            prep_p = prep_f = None
            if any(composed):
                nmax = max(len(b) for b in composed)
                Bp = ru.peek(nmax)
                Cp = _bucket(cs, max(x.rp.seq_len + L + (L if id(x) in inflight_ids else 0)
                                     for b in composed for x in b))
                bp = [[x.rp for x in b] for b in composed]
                bf = [[x.rf for x in b] for b in composed]
                t0 = time.perf_counter()
                prep_p = LA.prepare(ep, bp, B=Bp, C=Cp)
                t1 = time.perf_counter()
                h0 = LA.stats(ef).get("prep_cache_hit", 0)
                prep_f = LA.prepare(ef, bf, B=Bp, C=Cp)
                t2 = time.perf_counter()
                T["pp_prep"].append(t1 - t0)
                T["plain_prep"].append(t2 - t1)
                if LA.stats(ef).get("prep_cache_hit", 0) == h0:
                    T["plain_fresh"].append(t2 - t1)
                if check:
                    got = LA.check_static(ep, bp, Bp, L, Cp, (prep_p["own"], prep_p["mask"]), device=True)
                    if got:
                        bad.append(dict(step=steps, where="prepare", what=got[:2]))
                    a, b = prep_p["inputs"], prep_f["inputs"]
                    diff = sorted(k for k in set(a) | set(b) if k not in a or k not in b or not LA._same(a[k], b[k]))
                    if diff:
                        mism.append(dict(step=steps, names=diff))
            # ---- read-back of N - 1: the step in flight's inputs untouched; commits; finishes
            if inflight is not None:
                used_, before = inflight
                if check and LA._ref_bytes(used_) != before:
                    bad.append(dict(step=steps - 1, where="in-flight", what="inputs overwritten before read-back"))
                pp.inflight = ()
                inflight = None
            dead_ids = set()
            for g in range(G):
                for x in running[g]:
                    if id(x) not in inflight_ids:
                        continue
                    a = rng.choices(toks, wts)[0]
                    x.rp.seq_len += a
                    x.rf.seq_len += a
                    x.left -= a
                    if x.left <= 0:
                        if x.cancel:
                            x.gone = True  # its cancel: it leaves at the next schedule (no dead row)
                            cancels += 1
                        else:
                            dead_ids.add(id(x))
                            finishes += 1
            # ---- launch(N): the live rows
            live = [[x for x in b if id(x) not in dead_ids] for b in composed] if any(composed) else None
            inflight_ids = set()
            if live is not None and any(live):
                launches += 1
                nmax = max(len(b) for b in live)
                Bl = ru.step(nmax)
                Cl = _bucket(cs, max(x.rp.seq_len + L for b in live for x in b))
                b_shifts += Bl != Bp
                c_shifts += Cl != Cp
                lp = [[x.rp for x in b] for b in live]
                lf = [[x.rf for x in b] for b in live]
                ep._hold, ef._hold = [], []
                # the patched engine: decode_lookahead.launch's static inputs (no forward); pre-R0: the key check
                # and the eager part (masks, g1), then the inputs deferred to their first reader region
                t0 = time.perf_counter()
                extra = (0.0, 0.0)
                if prep_p["key"] == LA._key(ep, lp, Bl, Cl) and pp.valid(prep_p["own"], prep_p["mask"]):
                    used, c = (prep_p["own"], prep_p["mask"]), "hit"
                    t1 = time.perf_counter()
                else:
                    ep._hold.extend(prep_p["hold"])
                    s0 = dict(LA.stats(ep))
                    _, deferred, used = pp.at_launch(ep, lp, Bl, Cl, prep_p)
                    t1 = time.perf_counter()
                    for _, fn in deferred or ():
                        fn()
                    c = next(k for k in ("pp_mask_only", "pp_own_patch", "pp_b_shift", "pp_rebuild")
                             if LA.stats(ep).get(k, 0) != s0.get(k, 0))[3:]
                pp.launched(ep, used, lp, Bl, Cl)
                t2 = time.perf_counter()
                if used is None:  # rebuild (another C): today's launch path on this engine
                    extra = _plain_launch_build(ep, lp, Bl, L, Cl)
                cls[c] += 1
                T["pp_launch"].append(t2 - t0 + extra[1])
                T["pp_launch_pre"].append(t1 - t0 + extra[0])
                if used is not None:
                    if check:
                        got = LA.check_static(ep, lp, Bl, L, Cl, used, device=True)
                        if got:
                            bad.append(dict(step=steps, where=f"launch {c}", what=got[:2]))
                    inflight = (used, LA._ref_bytes(used))
                # today's engine: a miss rebuilds at launch
                t0 = time.perf_counter()
                pre = tot = 0.0
                if prep_f["key"] != LA._key(ef, lf, Bl, Cl):
                    plain_miss += 1
                    pre, tot = _plain_launch_build(ef, lf, Bl, L, Cl)
                t1 = time.perf_counter()
                T["plain_launch"].append(t1 - t0)
                T["plain_launch_pre"].append(t1 - t0 - (tot - pre))
                inflight_ids = {id(x) for b in live for x in b}
            # finished at the last read-back: released after this launch (served: the flush after the launch)
            for g in range(G):
                for x in running[g]:
                    if id(x) in dead_ids:
                        release_after.append(x)
                running[g] = [x for x in running[g] if id(x) not in dead_ids]
            for x in release_after:
                ep.release(x.rp)
                ef.release(x.rf)
            release_after = []
            # ---- late(N): announces, admission, the round; book(N): the predicted next round per group
            while i < n and R[i][1] <= now:
                queue[R[i][0]].append(i)
                i += 1
            for g in range(G):
                while queue[g] and len(running[g]) + len(sch.importing[g]) < cap:
                    j = queue[g].popleft()
                    sch.importing[g].append(SimpleNamespace(job=SimpleNamespace(n_chunks=n_chunks(R[j][4], R[j][5])),
                                                            issued=0, join_at=None, i=j))
            rnd = PDS._plan_round(sch)
            for g, (work, fin) in enumerate(rnd):
                key = (tuple((id(j), k) for j, k in work), tuple(id(j) for j in fin))
                nb = len(work) * CHUNK_BYTES + len(fin) * FINAL_BYTES
                sh["chunks"] += len(work)
                sh["finals"] += len(fin)
                if work or fin:
                    sh["rounds"] += 1
                    sh["bytes"] += nb
                    sh_g[g][0] += 1
                    if pred[g] == key:
                        sh["hits"] += 1
                        sh["hit_bytes"] += nb
                        sh_g[g][1] += 1
                    elif pred[g] is None:
                        sh["no_pred"] += 1
                    else:
                        sh["differ"] += 1
                elif pred[g] is not None:
                    sh["wasted"] += 1
            for g in range(G):
                sch.eng.own = g
                p = PDS._peek_next_round(sch)
                pred[g] = (tuple((id(j), k) for j, k in p[0][1]), tuple(id(j) for j in p[0][2])) if p else None
            sch.eng.own = own
            if launches and launches % 2000 == 0 and live:
                log(f"  {regime}: {launches} launches, {time.perf_counter() - t_wall:.0f} s, classes {dict(cls)}")
                gc.collect()
    finally:
        gc.enable()
    s = LA.stats(ep)
    rep = dict(regime=regime, own=own, ladder=list(ladder), hold=hold, cap=cap, steps=steps, launches=launches,
               joins=joins, finishes=finishes, cancels=cancels, b_shifts=b_shifts, c_shifts=c_shifts,
               wall_s=round(time.perf_counter() - t_wall, 1), bitwise_fails=len(bad), bad=bad[:5],
               patched_vs_today_mismatch=len(mism), mism=mism[:5],
               classes=dict(cls), class_share={k: round(v / max(launches, 1), 4) for k, v in cls.items()},
               plain_launch_miss=plain_miss, plain_launch_miss_share=round(plain_miss / max(launches, 1), 4),
               times_ms={k: _brief(v) for k, v in T.items()},
               plain_prep_rebuild_share=round(len(T["plain_fresh"]) / max(len(T["plain_prep"]), 1), 4),
               pp_stats={k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k.startswith("pp_")},
               staging=dict(sh, hit_rate=round(sh["hits"] / max(sh["rounds"], 1), 4),
                            hit_rate_bytes=round(sh["hit_bytes"] / max(sh["bytes"], 1), 4),
                            per_group=[round(h / max(r, 1), 3) for r, h in sh_g]))
    # per launch (the patched step's own CPU work on the launch path: hits cost 0)
    rep["pp_launch_ms_per_launch"] = round(1e3 * sum(T["pp_launch"]) / max(launches, 1), 4)
    rep["plain_launch_ms_per_launch"] = round(1e3 * sum(T["plain_launch"]) / max(launches, 1), 4)
    rep["pp_pre_r0_ms_per_launch"] = round(1e3 * sum(T["pp_launch_pre"]) / max(launches, 1), 4)
    rep["plain_pre_r0_ms_per_launch"] = round(1e3 * sum(T["plain_launch_pre"]) / max(launches, 1), 4)
    return rep


def parse_bench(n: int = 40) -> dict:
    """plan 118 item 3: the decode rank's parser with record_msgspec (the 200M pools') against parse_pd_records on
    j685-shaped decode payloads (bench_pd_decode.decode_payloads: 300 / 355 / 480 / 650 KB)."""
    from merlin.serving.qwen3_8_flash_next.service import pd_rank as RK
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_runtime import _same
    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_decode import decode_payloads

    fast = RK.pd_record_parser("decode", True)
    out = []
    for p in decode_payloads():
        ref, got = RK.parse_pd_records(p), fast(p)
        _same(ref, got)  # equal values of identical types (raises otherwise)
        ta, tb = [], []
        for _ in range(n):
            t0 = time.perf_counter()
            RK.parse_pd_records(p)
            t1 = time.perf_counter()
            fast(p)
            t2 = time.perf_counter()
            ta.append(t1 - t0)
            tb.append(t2 - t1)
        a, b = st.median(ta), st.median(tb)
        out.append(dict(kb=round(len(p) / 1e3, 1), records=len(ref), json_ms=round(1e3 * a, 3),
                        msgspec_ms=round(1e3 * b, 3), x=round(a / b, 2), equal=True))
    return dict(payloads=out, min_x=min(x["x"] for x in out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default="", help="write the fixture from a job's 01-command dir, then exit")
    ap.add_argument("--regimes", default="b24,b16,rungs,pick")
    ap.add_argument("--own", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="launches per regime (0: the whole trace)")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-parse", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.extract:
        fx = extract(a.extract)
        with gzip.open(FIXTURE, "wt") as f:
            json.dump(fx, f, separators=(",", ":"))
        print(f"{FIXTURE}: {len(fx['requests'])} requests, counters {fx['counters']}")
        return 0
    import torch

    torch.set_num_threads(1)
    fx = load()
    total = sum(n_chunks(r[4], r[5]) for r in fx["requests"])
    print(f"fixture {fx['source']}: {len(fx['requests'])} requests, {total} chunks (j685 counters "
          f"{fx['counters']['async_chunks']} chunks, {fx['counters']['imported']} imports)")
    S = dict(fixture=dict(source=fx["source"], requests=len(fx["requests"]), chunks=total, counters=fx["counters"]),
             go=GO, regimes={})
    for reg in a.regimes.split(","):
        rep = replay(fx, reg, own=a.own, max_steps=a.max_steps, check=not a.no_check)
        S["regimes"][reg] = rep
        tm = rep["times_ms"]
        print(f"{reg}: {rep['launches']} launches ({rep['steps']} steps), bitwise fails {rep['bitwise_fails']}, "
              f"patched != today {rep['patched_vs_today_mismatch']}; prepare ms patched {tm['pp_prep']['mean']} "
              f"(p90 {tm['pp_prep']['p90']}) vs today {tm['plain_prep']['mean']} (fresh {tm['plain_fresh']['mean']}, "
              f"{rep['plain_prep_rebuild_share']:.1%} rebuilt); launch classes {rep['class_share']}; today's launch "
              f"misses {rep['plain_launch_miss_share']:.1%}; launch-path ms/launch patched "
              f"{rep['pp_launch_ms_per_launch']} vs today {rep['plain_launch_ms_per_launch']} (pre-R0 "
              f"{rep['pp_pre_r0_ms_per_launch']} vs {rep['plain_pre_r0_ms_per_launch']}); early-stage hit "
              f"{rep['staging']['hit_rate']:.1%} ({rep['staging']['hit_rate_bytes']:.1%} of bytes)")
    if not a.no_parse:
        S["parse"] = parse_bench()
        for x in S["parse"]["payloads"]:
            print(f"parse {x['kb']} KB ({x['records']} records): json {x['json_ms']} ms, msgspec {x['msgspec_ms']} "
                  f"ms, {x['x']}x")
    regs = list(S["regimes"].values())
    S["go_check"] = dict(
        bitwise=all(r["bitwise_fails"] == 0 and r["patched_vs_today_mismatch"] == 0 for r in regs),
        prep_ms=max(r["times_ms"]["pp_prep"]["mean"] for r in regs) <= GO["prep_ms"],
        stage_hit=min(r["staging"]["hit_rate"] for r in regs) >= GO["stage_hit"],
        msgspec_x=(S.get("parse") or {}).get("min_x", 0) >= GO["msgspec_x"] if not a.no_parse else None)
    print("GO check:", S["go_check"])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(S, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
