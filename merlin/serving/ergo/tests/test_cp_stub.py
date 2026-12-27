"""The scheduler on a CP layout with a KV split gate (v1cpsg-style: cp 8 = 4 DP groups x a TP pair, replicated pages
then split stripes), SP prefill and a small host tier, against the stub model with ONE memory per page id (CP page ids
are shared across groups) and SP's all-gathered local windows. Records run the fr gate's restart pattern concurrently
(each restart: prompt + the oracle's prefix, a prefix hit ending mid-page) with cold churn; every StepBatch also goes
through DeltaCodec (the peers' view, ERGO_STEP_DELTA). j397's device fr failed on such restarts; this pins the
scheduler and the codec side (both exact here)."""

from __future__ import annotations

import collections
import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import Scheduler
from merlin.serving.ergo.service.stub import PAGE, ErgoStubRunner, expected


class SPStub(ErgoStubRunner):
    """SP prefill as on the device: the pieces' local K / V are all-gathered and every group writes all of them into
    its own ring (each piece's table covers the step's whole window); global pages are shared ids (one memory)."""

    def __init__(self, groups: int, total_ids: int, local_pages: int, max_seqs: int):
        super().__init__(groups, 1, local_pages, max_seqs)
        shared, psum = [[None] * PAGE for _ in range(total_ids)], {}
        self.g, self.psum = [shared] * groups, [psum] * groups
        self.prefill_s = self.decode_s = 0.0

    def step(self, batch):
        for g, ops in enumerate(batch.ops):
            for op in ops:
                if op[0] == "lsync":  # sp_resume: owner window -> helper rings (in every group's list; idempotent)
                    for dst, moves in op[2].items():
                        for sp_, dp_ in moves:
                            self.l[dst][dp_] = list(self.l[op[1]][sp_])
                else:
                    self._ops(g, [op])
        batch = replace(batch, ops=[[] for _ in batch.ops])
        by = collections.defaultdict(list)
        for s in batch.seqs:
            by[s.rid].append(s)
        for pcs in by.values():
            if len({s.group for s in pcs}) < 2:
                continue
            for s in pcs:
                for q in range(s.start, s.end):
                    self.g[0][s.gpages[q // PAGE]][q % PAGE] = s.tokens[q - s.start]
                    self.psum[0].pop(s.gpages[q // PAGE], None)
                    for h in pcs:
                        self.l[h.group][h.lpages[q // PAGE - h.lbase]][q % PAGE] = s.tokens[q - s.start]
        return super().step(batch)


def _fr_run(knobs: dict, seed: int, records: int = 6, T: int = 96, churn: int = 4, host: int = 96, sched=None):
    if sched is None:
        prof = replace(S.get("C32"), host_pages=host, **knobs)
        sched = Scheduler(prof, 4, 400, 127, host_pages=host, max_seqs=8, cp=8, split_from=96, split_rep=200)
    run = SPStub(4, sched.smap.total_ids(), 127, 8)
    rng = random.Random(seed)
    recs = []
    for i in range(records):
        p = [rng.randrange(3, 30000) for _ in range(rng.randrange(1500, 20000))]
        recs.append(dict(prompt=p, ref=expected(p, T), pos=0, bad=[]))
    live, nxt, cold = {}, [0], [0]

    def submit(rc):
        n = min(32, T - rc["pos"])
        sched.add(nxt[0], rc["prompt"] + rc["ref"][:rc["pos"]], n, ignore_eos=True)
        live[nxt[0]] = (rc, rc["pos"], n, [])
        nxt[0] += 1

    for rc in recs:
        submit(rc)
    steps = 0
    while live:
        b = sched.schedule()
        assert b is not None, ("stuck", len(sched.waiting))
        steps += 1
        for rid, tok, fin in sched.complete(b, run.step(b)):
            if rid not in live:
                continue
            live[rid][3].append(tok)
            if fin:
                rc, pos, n, got = live.pop(rid)
                if got != rc["ref"][pos:pos + n]:
                    rc["bad"].append(pos)
                rc["pos"] = min(T, pos + rng.randrange(1, n + 1))  # the next restart: a "flip" mid-chunk
                if rc["pos"] < T:
                    submit(rc)
                if cold[0] < churn:  # cold churn evicts cached pages (host tier spills / fills)
                    cold[0] += 1
                    sched.add(nxt[0], [rng.randrange(3, 30000) for _ in range(rng.randrange(20000, 40000))], 1,
                              ignore_eos=True)
                    nxt[0] += 1
        for kv in sched.kv:
            kv.check()
    return recs, sched, steps


@pytest.mark.parametrize("knobs", [
    dict(sp_oldest=True, admit_skip_s=120, admit_age_s=120, admit_hit_first=True, admit_dedup=True),  # j397
    dict(sp_oldest=True, admit_skip_s=600, admit_hit_first=True, admit_dedup=True, sp_resume_min=2048),  # j412
])
def test_cp_split_fr_restarts_exact(knobs):
    recs, sched, steps = _fr_run(dict(knobs, sp_prefill=True), seed=7)
    assert all(not rc["bad"] for rc in recs), [rc["bad"] for rc in recs]
    st = sched.state()["kv"]
    assert sum(g["hits"] for g in st) > 10 and sum(g["spills"] for g in st) > 0, st
    assert sched.stats.get("sp_prefills", 0) > 0 and steps > 100
    if knobs.get("sp_resume_min"):
        assert sched.stats.get("sp_resumes", 0) > 0, sched.stats


def test_cp_out_of_pages_preempts_not_crash():
    """CP layout: every free global page leaked mid-run -> the next allocation preempts (requeue with its generated
    tokens) instead of raising; outputs stay exact once the pages come back."""
    prof = replace(S.get("C32"), host_pages=96, sp_prefill=True, sp_oldest=True, prefix_cache=True)
    sched = Scheduler(prof, 4, 400, 127, host_pages=96, max_seqs=8, cp=8, split_from=96, split_rep=200)
    run = SPStub(4, sched.smap.total_ids(), 127, 8)
    rng = random.Random(5)
    ps = [[rng.randrange(3, 30000) for _ in range(rng.randrange(2000, 9000))] for _ in range(6)]
    for rid, p in enumerate(ps):
        sched.add(rid, p, 200, ignore_eos=True)
    outs, stolen, steps = {}, None, 0
    gp = sched.gpool
    while True:
        b = sched.schedule()
        if b is None:
            break
        steps += 1
        for rid, tok, fin in sched.complete(b, run.step(b)):
            outs.setdefault(rid, []).append(tok)
        if steps == 30:
            stolen = []
            for f in gp.free:
                while f:
                    q = f.pop()
                    gp.ref[q] = 1
                    stolen.append(q)
        if stolen and sched.stats.get("preempted", 0) >= 1:
            for q in stolen:
                gp.ref[q] = 0
                gp.free[gp.smap.key_of(q)].append(q)
            stolen = []
    assert sched.stats.get("preempted", 0) >= 1, sched.stats
    for rid, p in enumerate(ps):
        assert outs[rid] == expected(p, 200), rid  # before + after the preemption
    assert sched.idle()


def test_c32s4_many_short_requests_split_every_prefill():
    """C32S4's local pages carry 120 short requests, 4 at a time per group: exact outputs, no preemption, and every
    prefill that is split over the groups finds the local pages it needs (at 16 slots most of them do not)."""
    import random

    prof = replace(S.get("C32S4"), host_pages=96)
    split = []

    class Count(Scheduler):
        def _sp_start(self, r):
            split.append(super()._sp_start(r))
            return split[-1]

    slots, local = prof.max_seqs, prof.local_pages - 1  # one page is the engine's scratch page
    sched = Count(prof, 4, 400, local, host_pages=96, max_seqs=slots, cp=8, split_from=96, split_rep=200)
    runner = SPStub(4, sched.smap.total_ids(), local, slots)
    rng = random.Random(1)
    prompts = [[rng.randrange(3, 30000) for _ in range(rng.randrange(200, 1500))] for _ in range(120)]
    for i, p in enumerate(prompts):
        sched.add(i, p, 8 + i % 40, ignore_eos=True)
    outs = {}
    while (b := sched.schedule()) is not None:
        for rid, tok, _ in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
    assert not sched.waiting and not sched.stats.get("preempted", 0)
    assert all(outs[i] == expected(p, 8 + i % 40) for i, p in enumerate(prompts))
    assert len(split) >= 100 and all(split), (len(split), sum(split))
