"""Plan 4 (i15): pipelined decode steps. `ReplicaScheduler.plan_next` plans decode step n+1 before step n's ids are
known; the worker launches it with its tokens gathered on device from step n's output (`Plan.src`), then collects step
n. These tests drive the scheduler like the worker's pipelined loop against an emulated device whose greedy id depends
only on (request, position) and check that every request's emitted tokens and finish reason equal the synchronous
loop's, that every fed token is the one the synchronous loop would feed, and the EOS / max_tokens / cancel / wave-end /
partial-batch semantics (zombie rows: a row that ended at step n rides step n+1 and its token is dropped).

CPU only: python3 -m pytest -q tests/test_plan4_pipeline.py
"""

from __future__ import annotations

import random

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler

EOS = S.EOS_IDS
POISON = -7


def sched(cap=8, strict=True):
    e = S.engine_config(world=32, tp=8)
    return ReplicaScheduler(e, EOS, chunk=S.CHUNK, max_rows=cap, warmed=S.warm_shapes(e), strict=strict)


def tok_of(rid, pos, eos_at=None, eos_p=0.0):
    """The emulated model: the greedy id generated at position `pos` of request `rid` (EOS at eos_at[rid] or with
    probability eos_p)."""
    if eos_at and eos_at.get(rid) == pos:
        return EOS[rid % len(EOS)]
    r = random.Random(rid * 1_000_003 + pos)
    return r.choice(EOS) if r.random() < eos_p else r.randrange(1000, 150000)


def add(rid, n_prompt, max_tokens, ignore_eos=True):
    rnd = random.Random(rid)
    return ("add", rid, [rnd.randrange(1000, 150000) for _ in range(n_prompt)], max_tokens, ignore_eos)


class Device:
    """Emulated engine: ids of a launched plan; checks every fed (position, token) against the request's history."""

    def __init__(self, eos_at=None, eos_p=0.0):
        self.eos_at, self.eos_p = eos_at or {}, eos_p
        self.launched_while_inflight = 0

    def ids(self, plan, fed):
        if plan.kind == "prefill":
            return [None if it is None else (tok_of(q.rid, len(q.prompt) - 1, self.eos_at, self.eos_p)
                                             if it.start + len(it.ids) == len(q.prompt) else POISON)
                    for q, it in zip(plan.seqs, plan.items)]
        out = []
        for grp, rows, toks in zip(plan.seqs, plan.items, fed):
            res = []
            for q, r, t in zip(grp, rows, toks):
                L = len(q.prompt)
                want = q.prompt[-1] if r.pos == L - 1 else tok_of(q.rid, r.pos - 1, self.eos_at, self.eos_p)
                assert r.pos >= L - 1 and t == want, ("fed token / position", q.rid, r, t, want)
                res.append(tok_of(q.rid, r.pos, self.eos_at, self.eos_p))
            out.append(res)
        return out


def drive(s, events_at, dev, pipe, max_steps=200000):
    """The worker's loop (worker.serve) on one replica: plan (or take the in-flight pipelined step), plan_next +
    launch while the step runs, events, collect, apply_tokens, apply_events. -> (outs, stats of the loop)."""
    outs, step, nxt = [], 0, None
    pending = dict(events_at)
    s.apply_events(pending.pop(-1, []))
    prev_ids = None  # the collected ids of the previous step (the device's output the fed tokens are gathered from)
    loop = dict(pipelined=0, sync_decode=0, prefill=0)
    while step < max_steps:
        if nxt is not None:
            plan, src_plan = nxt
            nxt = None
            # on-device gather: row i of group g feeds the previous step's id at src[g][i]
            for g in range(len(plan.items)):
                for i, j in enumerate(plan.src[g]):
                    assert src_plan.seqs[g][j] is plan.seqs[g][i] and src_plan.items[g][j].pos + 1 == plan.items[g][i].pos
                    assert plan.items[g][i].token == -1
            fed = [[prev_ids[g][j] for j in plan.src[g]] for g in range(len(plan.items))]
            loop["pipelined"] += 1
        else:
            plan = s.plan()
            fed = None if plan is None or plan.kind == "prefill" else [[r.token for r in rows] for rows in plan.items]
            if plan is not None:
                loop["prefill" if plan.kind == "prefill" else "sync_decode"] += 1
        events = pending.pop(step, [])
        if plan is None and not events:
            if not pending:
                break
            step = min(pending)
            continue
        if pipe and plan is not None and plan.kind == "decode":
            np_ = s.plan_next(plan)
            if np_ is not None:
                assert np_.kind == "decode" and np_.shape[1] == plan.shape[1]
                nxt = (np_, plan)
        if plan is not None:
            ids = dev.ids(plan, fed)
            prev_ids = ids
            outs.extend(s.apply_tokens(plan, ids))
        outs.extend(("freed", rid, None) for rid in s.apply_events(events))
        step += 1
    assert nxt is None
    return outs, loop


def streams(outs):
    """rid -> (emitted tokens, finish reason) and every rid emits nothing after its finish."""
    out, fin = {}, {}
    for rid, tok, f in outs:
        if tok is None:  # ("freed", rid, None)
            continue
        assert rid not in fin, f"request {rid} emitted after it finished"
        out.setdefault(rid, []).append(tok)
        if f is not None:
            fin[rid] = f
    return {rid: (toks, fin.get(rid)) for rid, toks in out.items()}


def traffic(seed, n_waves=6, cap=8, eos=True):
    rnd = random.Random(seed)
    events, rid = {}, 0
    for w in range(n_waves):
        evs = []
        for _ in range(rnd.randrange(1, 4 * cap + 1)):
            rid += 1
            evs.append(add(rid, rnd.randrange(1, 300), rnd.randrange(1, 60), ignore_eos=not eos or rnd.random() < 0.3))
        events[w * 400] = evs
    return events


def test_pipelined_equals_synchronous_random_traffic():
    for seed, cap in ((1, 8), (2, 16), (3, 8), (4, 16)):
        ev = traffic(seed, cap=cap)
        a, b = sched(cap), sched(cap)
        oa, la = drive(a, ev, Device(eos_p=0.03), pipe=False)
        ob, lb = drive(b, ev, Device(eos_p=0.03), pipe=True)
        assert streams(oa) == streams(ob) and len(streams(oa)) == sum(len(v) for v in ev.values())
        assert la["pipelined"] == 0 and lb["pipelined"] > 0 and lb["pipelined"] == b.stats.steps_pipelined
        assert a.stats.finished == b.stats.finished and a.idle() and b.idle()
        assert a.stats.zombie_rows == 0 and b.stats.zombie_rows > 0  # EOS rows ride one step as zombies
        assert all(sorted(f) == list(range(1, S.SLOTS)) for f in b.free)  # every slot freed


def test_max_tokens_rows_never_ride_as_zombies():
    """ignore_eos traffic (the benchmark's): rows end at max_tokens, known on the host -> no zombie row; only the
    first decode step of a wave and bucket changes are synchronous."""
    ev = traffic(5, cap=16, eos=False)
    s = sched(16)
    o, loop = drive(s, ev, Device(), pipe=True)
    assert s.stats.zombie_rows == 0 and s.idle()
    assert loop["sync_decode"] >= s.stats.waves and loop["pipelined"] > 10 * loop["sync_decode"]
    ref = sched(16)
    o2, _ = drive(ref, ev, Device(), pipe=False)
    assert streams(o) == streams(o2)
    assert s.stats.steps_decode == ref.stats.steps_decode  # no extra (zombie-only) steps


def test_eos_one_step_early_drops_the_zombie_token_and_frees_the_slot():
    s = sched()
    s.apply_events([add(1, 20, 10, ignore_eos=False), add(2, 20, 10, ignore_eos=False)])
    dev = Device(eos_at={1: 21})  # request 1: tokens at pos 19, 20, then EOS at pos 21 (its 3rd token)
    o, loop = drive(s, {}, dev, pipe=True)
    st = streams(o)
    assert st[1] == ([tok_of(1, 19), tok_of(1, 20), EOS[1]], "stop")
    assert len(st[2][0]) == 10 and st[2][1] == "length"
    assert s.stats.zombie_rows == 1 and s.idle() and all(sorted(f) == list(range(1, S.SLOTS)) for f in s.free)
    # synchronous reference: the same streams
    r = sched()
    r.apply_events([add(1, 20, 10, ignore_eos=False), add(2, 20, 10, ignore_eos=False)])
    o2, _ = drive(r, {}, Device(eos_at={1: 21}), pipe=False)
    assert streams(o2) == st


def test_eos_on_the_last_row_ends_the_wave_with_one_zombie_step():
    """Every row ends on EOS at step n: step n+1 (already launched) carries zombies only; the next wave's prefill is
    planned only after it is collected, and its slots are reused from position 0."""
    s = sched()
    ev = {0: [add(1, 30, 50, ignore_eos=False)], 3: [add(2, 40, 4)]}
    o, loop = drive(s, ev, Device(eos_at={1: 31}), pipe=True)
    st = streams(o)
    assert st[1] == ([tok_of(1, 29), tok_of(1, 30), EOS[1]], "stop") and st[2][1] == "length" and len(st[2][0]) == 4
    assert s.stats.zombie_rows == 1 and s.idle()


def test_cancel_while_the_next_step_is_in_flight():
    s = sched()
    s.apply_events([add(1, 50, 100), add(2, 50, 100), add(3, 50, 100)])
    dev = Device()
    p = s.plan()
    s.apply_tokens(p, dev.ids(p, None))  # prefill
    p = s.plan()
    assert p.kind == "decode"
    n1 = s.plan_next(p)  # step 2 launched before step 1 is collected
    assert [len(r) for r in n1.items] == [1, 1, 1, 0] and n1.src == [[0], [0], [0], []]
    out = s.apply_tokens(p, dev.ids(p, [[r.token for r in rows] for rows in p.items]))
    assert len(out) == 3
    assert s.apply_events([("cancel", 2)]) == [2]  # arrives while step 2 is in flight
    assert 1 in s.free[1]  # its slot is free at once (reused only by a later wave)
    n2 = s.plan_next(n1)  # step 3: request 2 no longer planned
    assert [len(r) for r in n2.items] == [1, 0, 1, 0]
    ids1 = dev.ids(n1, [[out[0][1]], [out[1][1]], [out[2][1]], []])
    out = s.apply_tokens(n1, ids1)
    assert [o[0] for o in out] == [1, 3] and s.stats.zombie_rows == 1  # request 2's token dropped
    assert s.stats.cancelled == 1


def test_max_tokens_reached_at_step_n_is_not_planned_into_step_n1():
    s = sched()
    s.apply_events([add(1, 10, 2), add(2, 10, 5)])
    dev = Device()
    p = s.plan()
    s.apply_tokens(p, dev.ids(p, None))
    p = s.plan()  # first decode: n_out 0 -> 1
    n1 = s.plan_next(p)
    assert [len(r) for r in n1.items] == [1, 1, 0, 0]  # request 1 (max 2) still needs a second token
    s.apply_tokens(p, dev.ids(p, [[r.token for r in rows] for rows in p.items]))
    n2 = s.plan_next(n1)  # request 1 reaches max_tokens with n1's token: not in n2
    assert [len(r) for r in n2.items] == [0, 1, 0, 0] and n2.src == [[], [0], [], []]
    assert n2.items[1][0].pos == 10 - 1 + 2  # L - 1, then two more positions


def test_partial_batches_and_bucket_change_fall_back_to_sync():
    """Cap 16 with uneven groups: once no group holds more than 8 rows the bucket drops 16 -> 8; plan_next returns
    None at that boundary (the embed_fb region is warmed only at (B, B)) and the step is planned synchronously."""
    s = sched(16)
    evs = [add(i, 20, 3 if i <= 12 else 9) for i in range(1, 41)]  # 40 requests: groups of 10; 12 end early
    o, loop = drive(s, {0: evs}, Device(), pipe=True)
    shapes_b = s.stats.max_rows_per_group
    assert shapes_b == 10 and s.idle()
    ref = sched(16)
    o2, _ = drive(ref, {0: evs}, Device(), pipe=False)
    assert streams(o) == streams(o2)
    assert loop["sync_decode"] == 2  # the wave's first decode step and the 16 -> 8 bucket change


def test_plan_next_rows_keep_order_and_positions():
    s = sched(16)
    s.apply_events([add(i, 5 + i, 50) for i in range(1, 30)])
    dev = Device()
    while (p := s.plan()).kind == "prefill":
        s.apply_tokens(p, dev.ids(p, None))
    n1 = s.plan_next(p)
    for g in range(4):
        assert n1.seqs[g] == p.seqs[g] and n1.src[g] == list(range(len(p.seqs[g])))
        assert [r.pos for r in n1.items[g]] == [r.pos + 1 for r in p.items[g]]
        assert [r.slot for r in n1.items[g]] == [r.slot for r in p.items[g]]
    assert n1.shape == p.shape or n1.shape[1] == p.shape[1]


def test_determinism_pipeline_compares_valid_rows_only():
    """j15: at B 8 / tp 8 with 7 valid rows, tp rank 7's single local row is the padding row (scratch slot 0, whose
    state the synchronous run's padding rows changed); the pipeline self-test compares valid rows only."""
    from merlin.serving.glm5_flash.service.selftest import valid_local_rows

    assert [valid_local_rows(r, 8, 8, 7) for r in range(8)] == [1] * 7 + [0]
    assert [valid_local_rows(r, 8, 8, 8) for r in range(8)] == [1] * 8
    assert [valid_local_rows(r, 8, 16, 10) for r in range(8)] == [2] * 5 + [0] * 3  # rows 10-15 padded
    assert [valid_local_rows(r, 8, 16, 11) for r in range(16)] == ([2] * 5 + [1] + [0] * 2) * 2  # rank 8 = group 1
    assert [valid_local_rows(r, 1, 8, 7) for r in range(4)] == [7] * 4  # the CPU stub's tp 1


def test_pipelined_launch_runs_the_block_path_with_the_planned_steps_validity(monkeypatch):
    """Integration plan 12 (plans 2 + 7 + 4): `pipeline.decode_launch_fb` runs the decode layers through
    `Engine._layers` (plan 7's block regions when DECODE_BLOCKS) with plan 2's decode validity column of the PLANNED
    step's batches (zombie rows count as rows; only the bucket's empty rows are 0), the same column
    `Engine.decode_launch` builds for those batches."""
    from collections import deque

    import torch

    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.engine import pipeline as P
    from merlin.serving.glm5_flash.service.scheduler import DecodeRow

    ecfg = S.engine_config(world=32, tp=8)
    eng = object.__new__(E.Engine)
    eng.ecfg, eng.dp, eng.group, eng.tp, eng.world, eng.dev = ecfg, ecfg.dp, 1, 8, 32, "cpu"
    eng._stage = {}
    eng.cfg = type("C", (), {"hc_mult": 4, "rms_norm_eps": 1e-5})()
    eng.w_head = None
    eng._compiled = lambda name, fn: (lambda *a: (torch.zeros(2), torch.zeros(2, dtype=torch.int32)))
    eng._throttle = lambda pend, out: None
    eng._launch_head = lambda streams, rows, pend: torch.zeros(1, dtype=torch.int32)
    seen = []
    monkeypatch.setattr(E, "DECODE_BLOCKS", True)
    monkeypatch.setattr(E, "PAD_ROWS_MASKED", True)
    monkeypatch.setattr(E.Engine, "_layers_decode_blocks", lambda self, s, meta, pend: (seen.append(meta), s)[1])
    counts = [10, 7, 16, 3][: ecfg.dp] + [0] * max(0, ecfg.dp - 4)
    batches = [[DecodeRow(s + 1, 100, -1) for s in range(n)] for n in counts]
    prev = E.StepHandle("decode", torch.zeros(eng.world * 16, dtype=torch.int32), 16,
                        (None, None, None, deque()), ("decode", 16, 8192), counts)
    h = P.decode_launch_fb(eng, batches, prev, [list(range(n)) for n in counts])
    assert len(seen) == 1, "the pipelined step must run the decode block path"
    B = h.n
    want = torch.cat([torch.arange(B) < n for n in counts]).to(torch.float32).view(-1, 1)
    assert torch.equal(seen[0]["keep_all"], want)
    assert torch.equal(seen[0]["keep_all"], eng._decode_keep(B, counts)["keep_all"])
