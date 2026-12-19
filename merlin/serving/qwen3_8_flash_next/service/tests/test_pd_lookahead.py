"""Plan 68 (service/pd_decode_lookahead.py): the P/D decode pool's one-step-lookahead loop against the synchronous loop
(PDDecodeScheduler.step) on the fake decode engine, replaying job 243's decode trace.

The trace (data/j243_decode_trace.json.gz, from j243's requests.jsonl: AGENTX_PD16, async hand-off, synthetic
acceptance) gives every request's decode group, session, prompt / cached / output lengths, finish reason and its
receive, first-token and cancel times. `replay_records` turns it into the decode pool's records per step: "new" (pinned
to the request's j243 decode group), "import" a step after its announce (c0 = the announced retention depth: a
session's later turns share its earlier prompt), "cancel" at the cancel's step (before, during or after the import,
or of a request that never reached the pool). Lengths are scaled down (the fake model sums every attended KV row on
the host) and output is capped; a replayed step stands for 12 of j243's 88 ms periods (PERIOD_MS: the scaled requests
are shorter) so that the pool stays as full: joins, staged import rounds, cancels while importing and while running,
y1 finishes, retention matches, admission waits and requests that finish while the next step is composed (dead rows)
all occur many times.

Both loops run the same records per step (one exchange per step in both). The checks: the engine's decode inputs step
by step (every row's request, depth, next token, drafts, slot, blocks, sampling rows and forced count), the import
stager's calls, the allocator's allocations and releases in order, every frontend event and the scheduler's counters
are the synchronous loop's; with real acceptance every request of the rank's own group that ran to its length streams
exactly the fake model's tokens (its KV and state were imported, decoded and retained correctly). The lookahead side
also shows that no step fell back to the synchronous order and that requests did ride a step as dead rows.
"""

from __future__ import annotations

import gzip
import json
import os
import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd_decode_lookahead as PDLA
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler
from merlin.serving.qwen3_8_flash_next.service.step_loop import run_lookahead

from .pd_fake_engine import (BASIS, M31, FakeImportStager, build_record, chain, fake_accept, fake_pool_profiles,
                             make_engine, model_token, pd_expected, uniform)

TRACE = os.path.join(os.path.dirname(__file__), "data", "j243_decode_trace.json.gz")
EOS = frozenset(range(1000, 3000))  # 1% of the fake model's ids: j243's EOS finishes stop early here too
PERIOD_MS = 88.0 * 12  # j243's time per replayed step (its served period, 12x: the scaled requests are shorter)


def load_trace():
    with gzip.open(TRACE, "rt") as f:
        doc = json.load(f)
    keys = ("rid", "group", "session", "prompt", "cached", "max_new", "tokens", "reason", "t_recv", "t_first",
            "t_cancel")
    return [dict(zip(keys, row)) for row in doc["requests"]]


def _scale(n: int) -> int:
    return 8 + n // 400


def build_requests(trace, cap: int = 96, sampled_every: int = 7, period_ms: float | None = None):
    """Per request: its prompt (a session's turn shares its earlier turn's prompt up to the scaled cached length),
    max_new, eos and sampling, and its steps of new / cancel (period_ms of j243's time per step)."""
    period_ms = period_ms or PERIOD_MS
    last = {}
    out = []
    for t in sorted(trace, key=lambda t: t["rid"]):
        g = random.Random(f"prompt:{t['rid']}")
        n = min(_scale(t["prompt"]), 600)
        prev = last.get(t["session"]) if t["session"] >= 0 else None
        shared = min(len(prev), _scale(t["cached"])) if prev and t["cached"] else 0
        prompt = (prev[:shared] if shared else []) + [g.randint(100, 150_000) for _ in range(max(n - shared, 4))]
        if t["session"] >= 0:
            last[t["session"]] = prompt
        cancelled = t["reason"] == 1
        req = dict(rid=t["rid"], request_id=f"j243-{t['rid']}", prompt=prompt, ignore_eos=t["reason"] != 2,
                   eos=sorted(EOS) if t["reason"] == 2 else [7], pd=dict(chip=t["group"]),
                   # a request cancelled while it ran still runs when its cancel comes
                   max_new=max(1, min(t["max_new"], 1000 if cancelled else cap)))
        if sampled_every and t["rid"] % sampled_every == 3:
            req.update(temperature=1.0, top_k=20, top_p=0.95, seed=t["rid"] if t["rid"] % 2 else None)
        step = (lambda ms: None if ms is None else 1 + int(ms / period_ms))
        first, cancel = step(t["t_first"]), step(t["t_cancel"])
        new = None if first is None else max(1, first - 2)
        if cancelled and first is None:  # cancelled before its first token: unknown to the pool, queued or importing
            new = (None, cancel - 1, cancel - 3)[t["rid"] % 3]
            new = None if new is None or new < 1 else new
        out.append(dict(rec=req, new=new, cancel=cancel))
    return out


class ReplayRecords:
    """The decode pool's records per exchange (one per step): new at its step, import once its announce is seen
    (c0 = the announced depth; y1 and the draft from the fake model, as FakePDPrefillEngine), cancel at its step."""

    def __init__(self, reqs):
        self.by_step = {}
        for q in reqs:
            if q["new"] is not None:
                self.by_step.setdefault(q["new"], []).append(("new", q))
            if q["cancel"] is not None:
                self.by_step.setdefault(max(q["cancel"], (q["new"] or 0) + 1) if q["new"] else q["cancel"],
                                        []).append(("cancel", q))
        self.end = max(self.by_step)
        self.step = 0
        self.announced = {}  # rid -> c_d (the frontend's "announced" events)
        self.waiting = []  # (rid, q) announced or not yet: imports to send

    def on_event(self, kind, items):
        if kind == "announced":
            for rid, _chip, c_d in items:
                self.announced[rid] = c_d

    def __call__(self, idle=False):
        self.step += 1
        recs, keep = [], []
        for q in self.waiting:
            rid = q["rec"]["rid"]
            if rid in self.announced:
                recs.append(import_record(q["rec"], self.announced.pop(rid)))
            else:
                keep.append(q)
        self.waiting = keep
        for kind, q in self.by_step.get(self.step, ()):
            if kind == "new":
                recs.append(dict(op="new", **q["rec"]))
                self.waiting.append(q)
            else:
                recs.append(dict(op="cancel", rid=q["rec"]["rid"]))
        return recs

    def done(self) -> bool:
        return self.step >= self.end and not self.waiting


def prefill_state(prompt, skey=None):
    """The fake model after `prompt`: (vals [(v_p, token)], key, y1, d1) (FakePDPrefillEngine's y1 and draft)."""
    c, s, last, vals = BASIS, 0, None, []
    for t in prompt:
        if last is not None:
            s = (s + (last & M31)) & M31
        c = chain(c, t)
        last = c
        vals.append((c, t))
    y1 = model_token(c, s, uniform(skey, 0) if skey else None, 0)
    d1 = model_token(chain(c, y1), (s + (c & M31)) & M31, None, 1)
    return vals, c, y1, d1 if fake_accept(c, 0) else d1 ^ 1


def _skey(rec):
    if not rec.get("temperature"):
        return None
    return f"s{rec['seed']}" if rec.get("seed") is not None else f"r{rec['rid']}"


def import_record(rec, c0):
    _, _, y1, d1 = prefill_state(rec["prompt"], _skey(rec))
    return dict(op="import", rid=rec["rid"], c0=c0, c1=len(rec["prompt"]), y1=y1, drafts=[d1])


class ReplayStager:
    """The scheduler's `stager` (pd_rank.AsyncImport's protocol) over FakeImportStager: a request's record is built
    from its prompt with the fake model (the prefill pool's export of [c0, c1)); every call is logged."""

    def __init__(self, eng, per_step, log):
        self.eng, self.st, self.log = eng, FakeImportStager(eng, per_step), log
        self.per_step, self.chunk_bytes, self.final_bytes = per_step, self.st.chunk_bytes, self.st.final_bytes
        self.staging_bytes = self.st.staging_bytes

    def begin(self, s, rec, group, prefix):
        vals, key, y1, d1 = prefill_state(s.prompt, _skey(dict(temperature=s.temperature, seed=s.seed, rid=s.rid)))
        assert (rec["y1"], rec["drafts"]) == (y1, [d1])
        r = SimpleNamespace(rid=s.rid, next_tok=y1, drafts=[d1], ngram_ctx=list(s.prompt[-2:]))
        meta, arrays = build_record(dict(tp_rank=self.eng.tp_rank, kv_shards=self.eng.kv_shards, tp=self.eng.tp), r,
                                    rec["c0"], rec["c1"], lambda _r, p: vals[p], key, None)
        job = self.st.begin(meta, arrays, group, rid=s.rid, prefix=prefix)
        self.log.append(("begin", s.rid, group, rec["c0"], rec["c1"], tuple(job.r.blocks), job.r.slot,
                         tuple(job.r.slots)))
        return job.r, job

    def issue(self, group, work, finals, parity):
        if group != self.eng.own:
            return None, 0
        self.log.append(("issue", group, tuple((j.r.rid, c) for j, c in work), tuple(j.r.rid for j in finals),
                         parity))
        return self.st.issue(work, finals, parity)

    def drain(self):
        self.log.append(("drain",))
        self.st.drain()


def _rows(batches, sampling, accept):
    return tuple(tuple((r.rid, r.seq_len, r.next_tok, tuple(r.drafts), r.slot, len(r.blocks),
                        None if sampling is None or sampling[g][b] is None else tuple(sampling[g][b]),
                        None if accept is None else accept[g][b]) for b, r in enumerate(reqs))
                 for g, reqs in enumerate(batches))


def run_replay(reqs, lookahead: bool, accept_mode: str, dp: int = 8, decode_seqs: int = 8, background=None,
               own_first: bool = False):
    """One pool rank (tp 1: it owns DP group 0's KV) serving the replay. Returns the logs and the end state.
    background(src): the lookahead loop's once-per-step hook (pd_rank's), when given. own_first: plan 141's
    own-group-first read-back on the lookahead side (ple_native.set_own_first)."""
    _, dec = fake_pool_profiles(tp=1, dp=dp, kv_shards=1, decode_seqs=decode_seqs, decode_blocks=301,
                                ctx=(1024, 2048))
    eng, ecfg = make_engine(dec, "decode", 0, dp, collective=lambda x: x)
    if own_first:
        from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN

        PN.set_own_first(eng, True)
    calls, events, steps = [], [], []
    stager = ReplayStager(eng, 2, calls)
    fe = ReplayRecords(reqs)
    tokens, reasons = {}, {}

    def emit(kind, items, t):
        events.append((kind, items))
        fe.on_event(kind, items)
        if kind == "tokens":
            for rid, toks, reason in items:
                assert rid not in reasons, (rid, "tokens after its end")
                tokens.setdefault(rid, []).extend(toks)
                if reason is not None:
                    reasons[rid] = reason
        elif kind == "cancelled":
            for rid in items:
                assert rid not in reasons, (rid, "cancelled after its end")
                reasons[rid] = "cancelled"

    sched = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=decode_seqs, emit=emit, stager=stager,
                              accept_mode=accept_mode, clock=lambda: 0.0)
    for al in eng.allocs:  # allocations (import bookkeeping) and releases in order
        def wrap(al=al):
            new, rel = al.new_request, al.release

            def new_request(*a, **k):
                r = new(*a, **k)
                calls.append(("alloc", al.group, r.rid, r.slot, tuple(r.blocks)))
                return r

            def release(r):
                calls.append(("release", r.rid, r.slot))
                return rel(r)

            al.new_request, al.release = new_request, release
        wrap()
    if lookahead:
        launch = eng.decode_launch

        def decode_launch(batches, sampling=None, accept=None, prep=None, B=None, C=None):
            eng.commit_rest()  # own-first: the inputs as the launch reads them (everything before ran without)
            steps.append(_rows(batches, sampling, accept))
            return launch(batches, sampling=sampling, accept=accept, prep=prep, B=B, C=C)

        eng.decode_launch = decode_launch
        src = PDLA.PDDecodeLookahead(sched)
        run_lookahead(src, fe, stop=lambda: fe.done() and sched.idle(),
                      background=None if background is None else (lambda: background(src)))
        extra = dict(overlap=dict(src.overlap), counters=dict(src.counters), prep=dict(eng.lookahead_stats),
                     stats=src.stats())
    else:
        step = eng.decode_step

        def decode_step(batches, B=None, C=None, trace=False, sampling=None, accept=None, between=None):
            steps.append(_rows(batches, sampling, accept))
            return step(batches, B=B, C=C, trace=trace, sampling=sampling, accept=accept, between=between)

        eng.decode_step = decode_step
        while not (fe.done() and sched.idle()):
            sched.step(fe())
        extra = {}
    return dict(steps=steps, calls=calls, events=events, tokens=tokens, reasons=reasons,
                counters=dict(sched.counters), spec=dict(sched.spec), spec_g=[dict(x) for x in sched.spec_g],
                syn=None if sched.syn is None else (sched.syn.steps, sched.syn.committed), extra=extra,
                own=eng.own, n_steps=fe.step)


def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    return (min(len(a), len(b)), None, None) if len(a) != len(b) else None


@pytest.fixture(scope="module")
def replay_requests():
    return build_requests(load_trace())


@pytest.mark.parametrize("accept_mode", ["synthetic", "real"])
def test_j243_replay_lookahead_is_the_synchronous_loop(replay_requests, accept_mode, monkeypatch):
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")  # j243's announce mode (rids in prefill order)
    if accept_mode == "synthetic":
        monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", json.dumps({"2": 2.06}))
    sync = run_replay(replay_requests, False, accept_mode)
    la = run_replay(replay_requests, True, accept_mode)
    assert _first_diff(la["steps"], sync["steps"]) is None, _first_diff(la["steps"], sync["steps"])
    assert _first_diff(la["calls"], sync["calls"]) is None, _first_diff(la["calls"], sync["calls"])
    assert _first_diff(la["events"], sync["events"]) is None, _first_diff(la["events"], sync["events"])
    for k in ("tokens", "reasons", "counters", "spec", "spec_g", "syn"):
        assert la[k] == sync[k], k
    ex = la["extra"]
    assert ex["overlap"]["fallback"] == 0 and ex["overlap"]["ahead"] >= len(la["steps"]), ex
    assert ex["prep"]["launches"] == len(la["steps"]) and ex["prep"]["unprepared"] == 0, ex
    # the trace's mechanics happened, many times each (one rank: only group 0's import rounds issue here)
    c, n, lc = sync["counters"], len(sync["steps"]), ex["counters"]
    why = list(sync["reasons"].values())
    assert n > 3000 and lc["dead_rows"] > 1000 and lc["deferred_cancels"] >= 20 and lc["early_cancels"] >= 20, lc
    assert c["admit_waits"] > 1000 and c["cd_hits"] > 1000 and c["cancelled"] > 200 and why.count("cancelled") > 200
    assert c["async_rounds"] > 1000 and c["async_finals"] > 3000 and c["import_steps"] > 1000, c
    assert why.count("eos") >= 3 and why.count("length") > 3000
    assert sum(1 for x in sync["calls"] if x[0] == "drain") > 500  # import-only steps: the rounds drained
    if accept_mode == "real":  # every own-group request that ran to its length: the fake model's exact stream
        own = {q["rec"]["rid"]: q["rec"] for q in replay_requests if q["rec"]["pd"]["chip"] == sync["own"]}
        full = [rid for rid, why in sync["reasons"].items() if why == "length" and rid in own]
        assert len(full) > 200
        for rid in full:
            rec = own[rid]
            assert la["tokens"][rid] == pd_expected(rec["prompt"], rec["max_new"], _skey(rec)), rid
    else:
        al = sync["syn"][1] / sync["syn"][0]
        assert abs(al / 2.06 - 1) < 0.01, al


@pytest.mark.parametrize("accept_mode", ["synthetic", "real"])
def test_j243_replay_own_first_is_the_synchronous_loop(replay_requests, accept_mode, monkeypatch):
    """Plan 141 own-first in the served loop: every read-back commits the own group and hands out the other groups'
    ids (their commits wait for the next launch, or for finish_step when no launch follows). Everything the loop does
    between the read-back and the launch (clip and finishes, syn.settle, dead rows, writable spans, the own group's
    sampling) sees only that, and the whole replay stays the synchronous loop's: inputs, allocator calls, events,
    tokens and counters."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    if accept_mode == "synthetic":
        monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", json.dumps({"2": 2.06}))
    sync = run_replay(replay_requests, False, accept_mode)
    la = run_replay(replay_requests, True, accept_mode, own_first=True)
    assert _first_diff(la["steps"], sync["steps"]) is None, _first_diff(la["steps"], sync["steps"])
    assert _first_diff(la["calls"], sync["calls"]) is None, _first_diff(la["calls"], sync["calls"])
    assert _first_diff(la["events"], sync["events"]) is None, _first_diff(la["events"], sync["events"])
    for k in ("tokens", "reasons", "counters", "spec", "spec_g", "syn"):
        assert la[k] == sync[k], k
    ex = la["extra"]
    of = ex["stats"]["own_first"]
    assert ex["overlap"]["fallback"] == 0 and of["deferred"] + of["in_order"] == len(la["steps"]), of
    assert of["deferred"] > len(la["steps"]) // 2, (of, len(la["steps"]))  # most read-backs deferred


def test_lookahead_source_needs_the_chain_the_halves_and_the_async_handoff(monkeypatch):
    _, dec = fake_pool_profiles(tp=1, dp=2, kv_shards=1)
    eng, ecfg = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
    stager = ReplayStager(eng, 2, [])
    sync = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="real")
    asy = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="real", stager=stager)
    assert PDLA.lookahead_source(asy) is None  # the fake has no decode chain configured
    ecfg.decode_chain = "block"
    assert isinstance(PDLA.lookahead_source(asy), PDLA.PDDecodeLookahead)
    assert PDLA.lookahead_source(sync) is None  # the synchronous hand-off keeps the synchronous loop
    assert not PDLA.engine_can(SimpleNamespace(ecfg=ecfg, decode_launch=None, decode_complete=None))


def test_pd_lookahead_defers_handle_release_and_skips_duplicate_assert_writable():
    """PDDecodeLookahead keeps step N's device handle alive until finish_step (after step N+1's decode_launch),
    preserves step N's exact flight/launch trace metadata, and skips duplicate assert_writable when the engine's
    _decode_begin already enforces it."""
    from merlin.serving.qwen3_8_flash_next.service.flight import FlightRecorder, FlightSlot

    _, dec = fake_pool_profiles(tp=1, dp=2, kv_shards=1, decode_seqs=4, decode_blocks=128, ctx=(1024,))
    eng, ecfg = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
    ecfg.decode_chain = "block12_fast0"
    eng.flight = FlightRecorder(FlightSlot())
    stager = ReplayStager(eng, 2, [])
    sched = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, stager=stager, accept_mode="real",
                              clock=lambda: 1.25)
    la = PDLA.PDDecodeLookahead(sched)

    # Admit and join 1 request on group 0 through the normal lookahead schedule.
    req_rec = dict(rid=1, request_id="r1", prompt=[10, 20, 30, 40, 50, 60, 70, 80], max_new=32,
                   ignore_eos=True, eos=[7], pd=dict(chip=0))
    p0, _ = la.schedule_step([dict(op="new", **req_rec)])
    la.launch_step(p0, side=lambda p: la.book_step(p), flush=lambda: None)
    p0b, _ = la.schedule_step([import_record(req_rec, 0)])
    la.launch_step(p0b, side=lambda p: la.book_step(p), flush=lambda: la.finish_step(p0, None))
    # Drain import chunks so request joins.
    cur = p0b
    for _ in range(4):
        nxt, _ = la.schedule_step([])
        if nxt is not None and nxt.has_dec:
            p1 = nxt
            break
        la.launch_step(nxt, side=lambda p: la.book_step(p), flush=lambda: la.finish_step(cur, None))
        cur = nxt
    else:
        raise AssertionError("request never joined")

    # Track assert_writable calls: FakePDDecodeEngine._decode_read itself calls assert_writable once per req,
    # so _decode_begin_checks_writable=True gives 1 call/step (engine only) vs False giving 2 calls/step (duplicate).
    aw_count = [0]
    for g in range(sched.G):
        al = eng.alloc(g)
        orig_aw = al.assert_writable
        al.assert_writable = lambda *a, _o=orig_aw: (aw_count.__setitem__(0, aw_count[0] + 1), _o(*a))[1]

    eng._decode_begin_checks_writable = True
    la.prepare_step(p1)
    la.launch_step(p1, side=lambda p: None, flush=lambda: la.finish_step(cur, None))
    assert aw_count[0] == 1  # skipped duplicate loop in launch_step (engine's _decode_read called it once)

    # Stamp p1's flight slot & launches before readback_step(p1), then verify deferred release across p2's launch.
    eng.flight.shape(4, 1024)
    eng.flight.launch("decode_chain", 11, "R11_p1")
    eng.flight.wait_begin("decode_chain", "readback")
    eng.launches += 10  # +2 inside FakePDDecodeEngine._decode_commit -> 12 launches for p1
    p2, _ = la.schedule_step([])
    la.prepare_step(p2)
    la.readback_step(p1)
    assert p1.h is not None  # handle release deferred past next decode_launch!

    h_alive_at_p2_launch = []
    orig_launch = eng.decode_launch

    def spy_launch(*a, **k):
        h_alive_at_p2_launch.append(p1.h is not None)
        out = orig_launch(*a, **k)
        eng.flight.launch("decode_chain", 0, "R00_p2")
        eng.flight.wait_begin("decode_chain", "other")
        eng.launches += 12
        return out

    eng.decode_launch = spy_launch
    eng._decode_begin_checks_writable = False
    la.launch_step(p2, side=lambda p: None, flush=lambda: la.finish_step(p1, None))
    assert h_alive_at_p2_launch == [True]
    assert aw_count[0] == 3  # +1 in launch_step fallback + 1 in FakePDDecodeEngine._decode_read
    assert p1.h is None  # freed inside finish_step right after p2 launched
    assert sched.counters["generation_tokens"] > 0 and sched.spec["verify_steps"] == 1
    assert len(sched.step_trace) == 1
    tr = sched.step_trace[-1]
    assert tr["step"] == p1.step and tr["last_region"] == "R11_p1" and tr["last_wait"] == "decode_chain:readback"
    assert tr["launches"] == 12  # exact p1 launch count (10 + 2), not clobbered by p2's +12!
