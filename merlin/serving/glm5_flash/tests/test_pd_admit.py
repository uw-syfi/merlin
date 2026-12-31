"""glm-agentx-uc-c32 plan 41: the P/D decode pool's backfill admission (pd_sched.DecodeScheduler admit "backfill", on
in AGENTX_UC_C32_PD_D) and its model in the GLM simulator (sim/pd_runner.py d_admit "backfill"), on CPU.

The rule (pd_sched's module docstring): EASY backfilling with one reservation. The oldest queued request that fits no
group while a seat is free reserves the group that clears first for it; the requests behind it are seated in any other
group they fit, in the reserved one only where they do not move its predicted clearance later; the holder is seated as
soon as it fits anywhere. Tested without an engine, driven as the simulator drives the pool schedulers:
- nothing blocked: the same seats (group, slot, base, order) as FIFO;
- a deep head that fits nowhere: the requests behind it are seated in the same pass, and it reserves the group that
  clears first; in that group a placement that would delay it is refused, one that ends first or that sits outside the
  room it will need (the top of a free range) is taken;
- the holder bound: under lockstep progress (every live request commits one token per iteration, imports instant: the
  model is exact) every holder is seated within its predicted clearance at its reservation, and no seat in its group
  ever moves that clearance later;
- a cancelled holder's reservation ends; with no free seat anywhere nothing is seated and the order is kept;
- rank agreement: schedulers fed the same events take the same seats and make the same reservations;
- the telemetry (stats.admit) reaches /state's replicas[].admit through the leader's stats message;
- conformance: the simulator's model and the served scheduler, fed the same arrivals and progress, make the same
  admission decisions (seats, bases, reservations, queue order) and count the same telemetry;
- the simulator on the pinned corpus (slow): the knob off is calibration 007's D1 (seed 42 v0) bit for bit, on without
  the margin planner-admit's frozen what-if bit for bit, on as served this plan's committed re-pricing.
"""

from __future__ import annotations

import dataclasses
import heapq
import json
import os
import random
from pathlib import Path

import pytest

from merlin.serving.glm5_flash.service import pd_roles, pd_sched, pd_xfer
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import ReplicaScheduler, Seq, arena_span

PD, PDD = "AGENTX_UC_C32", "AGENTX_UC_C32_PD_D"
D64 = "AGENTX_UC_C64_PD_D"
SPEC = {"mode": "real", "al": 2.0}
GRAN = 2048 * S.AGENTX_UC_ARENA_CP  # one CP stripe of logical tokens (the decode arena's allocation granule)
CORPUS = Path(os.environ.get("GLM_AGENTX_CORPUS", "/home/ec2-user/agentx-data/traces_uncapped.jsonl"))


def _ecfg():
    return dataclasses.replace(S.engine_config(world=4, tp=1, prof=S.PROFILES[PDD]), mtp_k=3)


def _sched(admit="backfill", cls=pd_sched.DecodeScheduler, **kw):
    """The decode pool's scheduler on AGENTX_UC_C32_PD_D's form: 4 DP groups x 6 seats, the 90-page CP-8 arena."""
    prof = S.PROFILES[PDD]
    return cls(_ecfg(), S.EOS_IDS, chunk=prof.chunk, max_rows=prof.rows_per_group, spec=SPEC, admit=admit, **kw)


def _ev(rid, L, m, pg=0, place=None):
    """("pd_import", ...) of an L-token prompt prefilled to L - 2 (its prompt-tail pair) with m output tokens."""
    return ("pd_import", rid, [7] * L, m, True, (rid, pg, 1, 0, L - 2, 0, 7, True, 0), None) + (
        (place,) if place is not None else ())


def _span_L(stripes, m):
    """The prompt length whose arena span (with m output tokens) is exactly `stripes` stripes."""
    L = stripes * GRAN - m - 2 * 4 - 8
    assert arena_span(L, m, 3, GRAN) == stripes * GRAN
    return L


def _seq_at(n):
    q = Seq(1, [7] * 3, 10, True)
    q.pre = q.pos = n
    return q


def _info(plan, c=1):
    """Verify results committing c tokens per live request (a = c - 1; a prompt-tail pair its planned a: 1 token)."""
    sp = plan.spec
    return [[((sp["a_in"][g][i] if sp["use"][g][i] else c - 1),) + (5, 6, 7, 8) for i in range(len(sp["live"][g]))]
            for g in range(len(sp["live"]))]


def _step(s, c=1):
    """One synchronous verify iteration (nothing in flight at its admission pass) -> emitted, or None (no plan)."""
    plan = s.plan()
    return None if plan is None else s.apply_spec(plan, _info(plan, c))


def _seats(s):
    """(rid, group, base) of the seats since the last call (take_seated), imported at once."""
    out = []
    for rid, g, _slot, base, _n in s.take_seated():
        s.imported(rid)
        out.append((rid, g, base))
    return out


def _workload(rng, n, deep=0.15, out=(20, 400)):
    """n requests (rid, L, max_tokens, prefill group): ~deep of them 450k-760k tokens (28-47 stripes), the rest 2k-120k
    (1-8 stripes)."""
    return [(rid, rng.randint(450_000, 760_000) if rng.random() < deep else rng.randint(2_000, 120_000),
             rng.randint(*out), rng.randrange(4)) for rid in range(1, n + 1)]


def _deep_layout(s, lefts=((100, 400), (150, 410), (90, 380), (200, 390))):
    """Group g: a 200k request on stripes [1, 14), a 600k one on [14, 51) (lefts[g] tokens to go each), [51, 90) free:
    no group has the 43 contiguous stripes a 700k request needs until its 600k request ends."""
    for g, (a, b) in enumerate(lefts):
        s.apply_events([_ev(10 + g, 200_000, a, place=g), _ev(20 + g, 600_000, b, place=g)])
    _seats(s)


# ------------------------------------------------------------------------------------------- the setting and wiring
def test_backfill_is_the_pd_decode_profiles_and_off_elsewhere():
    assert S.PROFILES[PDD].decode_admit == "backfill" == S.AGENTX_UC_PD_D_ADMIT
    assert all(p.decode_admit == "fifo" for name, p in S.PROFILES.items()
               if name not in (PDD, D64) + S.K1_PROFILES + S.K2_PROFILES)
    assert S.PROFILES[D64].decode_admit == "backfill"  # AGENTX_UC_C64_K3's decode pool
    assert S.Profile.__dataclass_fields__["decode_admit"].default == "fifo"
    assert pd_sched.pool_options("decode", S.PROFILES[PDD]) == {"admit": "backfill"}
    assert pd_sched.pool_options("prefill", S.PROFILES["AGENTX_UC_C32_PD_P"]) == {}
    assert pd_sched.pool_options(None, S.PROFILES[PD]) == {}
    assert _sched().admit == "backfill" and _sched("fifo").admit == "fifo"
    assert pd_sched.DecodeScheduler(_ecfg(), S.EOS_IDS, spec=SPEC).admit == "fifo"  # (the class default)
    with pytest.raises(ValueError):
        _sched("lifo")
    import test_pd_runtime as T  # (the in-process pools build their schedulers as worker.serve: pool_options)

    ar = pd_xfer.Arena.create(1 << 20, "pd_admit_test")
    try:
        rank = T._Rank("decode", PDD, 4, 1, 3, 0, [ar], [])
        assert rank.sched.admit == "backfill" and rank.sched.stats.admit["rule"] == "backfill" and rank.sched.stream
    finally:
        ar.close()


def test_margin_is_the_streamed_imports_iterations():
    """The no-delay test's margin: the request's import pieces (pd_xfer's, its most loaded TP rank's pages on the
    CP-8 arena at tp = cp = 8, the served layout) x (k + 1) tokens."""
    assert pd_sched.IMPORT_PIECE_PAGES == pd_xfer.GATHER_PAGES and pd_sched.ARENA_PAGE == pd_xfer.PAGE
    s = _sched()
    for n in (1, 2047, 2048, 2049, 16384, 16385, 32769, 100_000, 699_998, 1_048_000):
        k = -(-n // pd_xfer.PAGE)
        most = max(len(pd_xfer.own_pages(k, 8, 8, t)) for t in range(8))
        assert s._margin(_seq_at(n)) == (-(-most // pd_xfer.GATHER_PAGES) + 2) * 4, n


# ------------------------------------------------------------------------------------------- nothing blocked: FIFO
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_seats_are_fifos_when_nothing_blocks(seed):
    """Spans of at most 4 stripes (6 seats x 4 < 89 free stripes per group): a request never fits nowhere while a seat
    is free, so the rule seats exactly as FIFO (group, slot, base and order), reserves nothing and bypasses nothing."""
    rng = random.Random(seed)
    logs = {a: [] for a in ("fifo", "backfill")}
    sch = {a: _sched(a, near=pd_roles.near_groups(32, 8), load=lambda q, a=a: logs[a].append(
        (q.rid, q.group, q.slot, q.base))) for a in logs}
    rid, it = 0, 0
    while it < 400 or any(s.by_rid for s in sch.values()):
        evs = []
        for _ in range(rng.choice((0, 0, 1, 2, 5)) if it < 400 else 0):
            rid += 1
            m = rng.randint(4, 60)
            evs.append(_ev(rid, rng.randint(3, 4 * GRAN - m - 16), m, pg=rng.randrange(4)))
        c = rng.randint(1, 4)
        for s in sch.values():
            s.apply_events(evs)
            _step(s, c)
        assert logs["fifo"] == logs["backfill"]
        it += 1
    a, b = (sch[k].stats.admit for k in ("fifo", "backfill"))
    assert len(logs["fifo"]) == rid > 400
    assert a["blocked_iters"] == b["blocked_iters"] == 0 and b["resv"] == b["bypass"] == 0
    assert a["queue_wait_iters"] == b["queue_wait_iters"] and a["queue_wait_iters"]["n"] == rid
    assert a["queue_wait_iters"]["max"] > 0  # (the seats were the limit at times: those waits are FIFO's too)


@pytest.mark.parametrize("name", [
    "test_decode_admission_seats_at_l_minus_2_least_loaded_near_lowest_slot",
    "test_decode_admission_waits_for_nothing_in_flight_and_drains_to_join",
    "test_decode_row_bucket_rule_is_an_input",
    "test_decode_rows_follow_the_live_count_after_a_mid_slot_finish",
    "test_packed_rows_on_the_stub_engine_stream_the_stub_tokens",
    "test_pick_group_is_the_admissions_one_choice",
    "test_decode_cancel_and_finish_free_seats_and_pages",
    "test_pool_schedulers_run_a_session_without_an_engine",
    "test_streamed_decode_seats_in_flight_and_drains_only_for_the_join",
])
def test_the_decode_pool_tests_hold_under_the_rule(name, monkeypatch):
    """test_pd_runtime's decode-pool scheduler tests (written on FIFO's admission) pass unchanged with admit
    "backfill": nothing blocks in them, so the rule seats as FIFO."""
    import inspect

    import test_pd_runtime as T

    real = T._d_sched
    monkeypatch.setattr(T, "_d_sched", lambda *a, **kw: real(*a, **{"admit": "backfill", **kw}))
    made = []
    init = pd_sched.DecodeScheduler.__init__

    def spy(self, *a, **kw):
        init(self, *a, **kw)
        made.append(self.admit)

    monkeypatch.setattr(pd_sched.DecodeScheduler, "__init__", spy)
    fn = getattr(T, name)
    fn(**({"monkeypatch": monkeypatch} if "monkeypatch" in inspect.signature(fn).parameters else {}))
    assert made and set(made) == {"backfill"}


# ------------------------------------------------------------------------------------ a deep head: the reservation
def test_a_deep_head_reserves_the_group_that_clears_first_and_the_rest_go_past_it():
    """FIFO holds the short requests behind a 700k one that fits no group; the rule seats them in the same pass and the
    deep one reserves the group whose requests end first (group 2: its 600k request ends after 380 tokens), where it
    is seated as soon as that request ends."""
    out = {}
    for admit in ("fifo", "backfill"):
        s = _sched(admit, load=lambda q: None)
        _deep_layout(s)
        assert all(s.space[g] == [[51 * GRAN, 90 * GRAN]] for g in range(4))
        s.apply_events([_ev(1, 700_000, 300), _ev(2, 20_000, 50), _ev(3, 20_000, 5000, pg=2)])
        out[admit] = s
    f, b = out["fifo"], out["backfill"]
    need = arena_span(700_000, 300, 3, GRAN)
    assert need == 43 * GRAN
    assert [x.rid for x in f.waiting] == [1, 2, 3] and f.resv is None and f.stats.admit["blocked_iters"] == 1
    assert [x.rid for x in b.waiting] == [1] and b.resv == pd_sched.Reservation(1, 2, need, 0)
    assert [b._clears(g, need) for g in range(4)] == [400.0, 410.0, 380.0, 390.0]
    assert {r: b.by_rid[r].group for r in (2, 3)} == {2: 0, 3: 1}  # the least loaded of the groups they fit
    ad = b.stats.admit
    assert (ad["resv"], ad["bypass"], ad["bypass_resv"], ad["blocked_iters"]) == (1, 2, 0, 1)
    for it in range(1, 400):  # the holder is scanned first on every pass
        _step(b)
        if b.resv is None:
            break
    assert it == 380 and b.by_rid[1].group == 2 and b.by_rid[1].base == GRAN and 1 not in [x.rid for x in b.waiting]
    assert ad["resv_kept"] == 1 and ad["holder_wait_iters"] == dict(n=1, p50=380, p90=380, max=380)


def _crowd(s, rid0, groups=(1, 2, 3), left=5000):
    """Fill `groups` with 6 one-stripe requests each (no free seat there), each `left` tokens from its end."""
    s.apply_events([_ev(rid0 + 6 * i + j, 3000, left, place=g) for i, g in enumerate(groups) for j in range(6)])
    _seats(s)


def test_the_reserved_group_takes_only_placements_that_do_not_delay_its_holder():
    """Group 0 is the only one with free seats: A on stripes [1, 31) ends in 100 tokens, a 20-stripe hole [31, 51), B
    on [51, 90) ends in 10,000. The holder needs 45 stripes: after A ends, [1, 51) holds it (clearance 100).
    - Y (20 tokens + its import's margin <= 100: it ends first) is taken at the hole's start;
    - X (5,000 tokens: still there at 100) is refused at the hole's start (A's stripes and the rest of the hole would
      not join) and taken at its top [48, 51), outside the room the holder needs;
    - Z (7 stripes, 5,000 tokens) fits the hole but delays the holder anywhere in it: refused, it waits.
    The holder is seated when A ends, in [1, 46); X stays where it was; Z, blocked in that pass, reserves next."""
    s = _sched(load=lambda q: None)
    _crowd(s, 100)
    s.apply_events([_ev(1, _span_L(30, 100), 100, place=0), _ev(2, _span_L(20, 1), 1, place=0),
                    _ev(3, _span_L(39, 10_000), 10_000, place=0)])
    assert [(s.by_rid[r].base // GRAN, s.by_rid[r].alloc // GRAN) for r in (1, 2, 3)] == [(1, 30), (31, 20), (51, 39)]
    s.apply_events([("cancel", 2)])
    assert s.space[0] == [[31 * GRAN, 51 * GRAN]]
    s.apply_events([_ev(9, _span_L(45, 300), 300)])
    assert s.resv == pd_sched.Reservation(9, 0, 45 * GRAN, 0) and s._clears(0, 45 * GRAN) == 100.0
    assert 20 + s._margin(_seq_at(20_000 - 2)) <= 100
    s.apply_events([_ev(10, 20_000, 20), _ev(11, _span_L(3, 5000), 5000), _ev(12, _span_L(7, 5000), 5000)])
    assert (s.by_rid[10].group, s.by_rid[10].base // GRAN) == (0, 31)  # it ends first: the first fit
    assert (s.by_rid[11].group, s.by_rid[11].base // GRAN) == (0, 48)  # outside the holder's room: the top
    assert [x.rid for x in s.waiting] == [9, 12] and s.by_rid[12].group == -1  # it would delay the holder: waits
    assert s._clears(0, 45 * GRAN) == 100.0 and s.space[0] == [[33 * GRAN, 48 * GRAN]]
    ad = s.stats.admit
    assert (ad["resv"], ad["bypass"], ad["bypass_resv"]) == (1, 2, 2)
    for it in range(1, 200):
        _step(s)
        if 9 not in [x.rid for x in s.waiting]:
            break
    assert it == 100 and (s.by_rid[9].group, s.by_rid[9].base // GRAN) == (0, 1) and s.by_rid[11].base == 48 * GRAN
    assert ad["holder_wait_iters"] == dict(n=1, p50=100, p90=100, max=100) and ad["resv_kept"] == 1
    assert s.resv.rid == 12 and ad["resv"] == 2  # (Z fits nowhere in the pass that seated the holder: the next one)


def _margin_layout_sim(margin):
    """test_the_margin_counts_the_streamed_import's state on the simulator's DecodeSched (its _admit_d_runtime)."""
    PDR, r = _sim_runner("backfill", margin)
    ds = r.dpool.sched

    def q(rid, L, m, pg=0):
        return dict(rid=rid, ctx=L, out=0, want=m, imp_s=0.0, t_ready=0.0,
                    h=dict(group=pg, pages=PDR.rank_pages(L - 2), n=L - 2, arena=0, at=0, bytes=0, t_ready=0.0))

    for g in (1, 2, 3):  # (as _crowd: six one-stripe requests, 5,000 tokens to go)
        for j in range(6):
            x = dict(q(100 + 6 * g + j, 3000, 5000), base=ds.fit(g, GRAN), need=GRAN)
            ds.take(g, x["base"], GRAN)
            ds.live[g].append(x)
    for rid, st, m in ((1, 30, 100), (3, 39, 10_000)):  # A on [1, 31), B on [51, 90)
        base = GRAN if rid == 1 else 51 * GRAN
        x = dict(q(rid, _span_L(st, m), m), base=base, need=st * GRAN)
        ds.take(0, base, st * GRAN)
        ds.live[0].append(x)
    assert ds.space[0] == [[31 * GRAN, 51 * GRAN]]
    for x in (q(9, _span_L(45, 300), 300), q(10, _span_L(3, 95), 95)):
        ds.seq += 1
        heapq.heappush(ds.ready, (0.0, ds.seq, x))
    r._admit_d_runtime()
    return ds


def test_the_margin_counts_the_streamed_import():
    """The holder's clearance in group 0 is 100 tokens (test_the_reserved_group_takes_only_placements_...'s layout). W
    ends 5 tokens before it by its output alone (95), but not once its streamed import's iterations are counted (its
    margin, x (k + 1) tokens each): it is not taken at the hole's start, inside the room the holder needs, but at the
    hole's top. The simulator's model places it alike, and without its margin (d_backfill_margin false, planner-
    admit's frozen what-if) at the hole's start."""
    s = _sched(load=lambda q: None)
    _crowd(s, 100)
    s.apply_events([_ev(1, _span_L(30, 100), 100, place=0), _ev(2, _span_L(20, 1), 1, place=0),
                    _ev(3, _span_L(39, 10_000), 10_000, place=0)])
    s.apply_events([("cancel", 2)])
    s.apply_events([_ev(9, _span_L(45, 300), 300)])
    L = _span_L(3, 95)
    assert s._clears(0, 45 * GRAN) == 100.0 and 95 <= 100 < 95 + s._margin(_seq_at(L - 2))
    s.apply_events([_ev(10, L, 95)])
    assert (s.by_rid[10].group, s.by_rid[10].base) == (0, 48 * GRAN)
    for margin, base in ((True, 48), (False, 31)):
        ds = _margin_layout_sim(margin)
        assert ds.resv[:3] == (9, 0, 45 * GRAN) and [x["rid"] for x in ds.imp[0]] == [10], margin
        assert ds.imp[0][0]["base"] == base * GRAN, margin


# ------------------------------------------------------------------------------------------------ the holder bound
class _Probe(pd_sched.DecodeScheduler):
    """DecodeScheduler recording each reservation with its predicted clearance when made and each holder's seat
    iteration, and checking at every other seat in the reserved group that the clearance did not move later."""

    @property
    def resv(self):
        return self.__dict__.get("_resv")

    @resv.setter
    def resv(self, r):
        if r is not None:
            self.__dict__.setdefault("made", []).append((r, self._clears(r.group, r.need)))
        self.__dict__["_resv"] = r

    def _seat(self, i, s, g, base, need):
        r = self.resv
        before = self._clears(r.group, r.need) if r is not None and r.rid != s.rid and g == r.group else None
        super()._seat(i, s, g, base, need)
        if r is not None and r.rid == s.rid:
            self.__dict__.setdefault("held", {})[s.rid] = self.stats.steps_decode
        if before is not None:
            after = self._clears(r.group, r.need)
            self.__dict__.setdefault("into", []).append((before, after))
            assert after <= before, ("a seat in the reserved group delayed its holder", s.rid, before, after)


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_holder_bound_under_lockstep_progress(seed):
    """Every live request commits one token per iteration and imports are instant (the `load` callback), so `_clears`
    predicts exactly: every holder is seated within its predicted clearance at its reservation (the requests seated
    past it in its group included), no seat in the reserved group moves that clearance later, and the queue drains
    (no request starves)."""
    rng = random.Random(seed)
    s = _sched(cls=_Probe, load=lambda q: None, near=pd_roles.near_groups(32, 8))
    work = _workload(rng, 160)
    it = 0
    while work or s.by_rid:
        evs = [_ev(rid, L, m, pg) for rid, L, m, pg in work[:rng.choice((0,) * 5 + (1, 1, 2))]]
        del work[:len(evs)]
        s.apply_events(evs)
        _step(s)
        it += 1
        assert it < 200_000
    made, held, into = (s.__dict__.get(k, d) for k, d in (("made", []), ("held", {}), ("into", [])))
    assert len(made) >= 5 and len(held) == len(made)  # (every holder was seated)
    for r, c0 in made:
        assert held[r.rid] - r.at <= c0, (r, c0, held[r.rid])
    assert into and all(after <= before for before, after in into)
    ad = s.stats.admit
    assert ad["resv"] == len(made) and ad["bypass_resv"] == len(into) and ad["bypass"] > ad["bypass_resv"]
    assert ad["holder_wait_iters"]["n"] == len(made) and ad["queue_wait_iters"]["n"] == 160


# ----------------------------------------------------------------------------------- cancel, no seat, rank agreement
def test_cancelling_the_holder_ends_its_reservation():
    s = _sched(load=lambda q: None)
    _deep_layout(s, ((100, 400), (101, 401), (102, 402), (103, 403)))
    s.apply_events([_ev(1, 700_000, 300), _ev(2, 700_000, 300), _ev(3, 20_000, 50)])
    assert s.resv.rid == 1 and [x.rid for x in s.waiting] == [1, 2] and s.by_rid[3].group == 0
    s.apply_events([("cancel", 3)])  # a seated bypass request: its seat and pages free, the reservation stays
    assert s.resv.rid == 1 and 3 not in s.by_rid and s.space[0] == [[51 * GRAN, 90 * GRAN]]
    s.apply_events([("cancel", 2)])  # a queued request behind the holder
    assert s.resv.rid == 1 and [x.rid for x in s.waiting] == [1]
    s.apply_events([("cancel", 1)])  # the holder: its reservation ends with it
    assert s.resv is None and not s.waiting and 1 not in s.queued_at
    s.apply_events([_ev(4, 700_000, 300), _ev(5, 650_000, 300)])  # the next one that fits nowhere reserves anew
    assert s.resv.rid == 4 and [x.rid for x in s.waiting] == [4, 5]
    ad = s.stats.admit
    assert (ad["resv"], ad["resv_kept"], ad["bypass"], ad["holder_wait_iters"]) == (2, 0, 1, {})


def test_no_free_seat_anywhere_seats_nothing_and_keeps_the_order():
    s = _sched(load=lambda q: None)
    _crowd(s, 100, groups=(0, 1, 2, 3))
    s.apply_events([_ev(1, 700_000, 30), _ev(2, 3000, 30), _ev(3, 3000, 30)])
    assert [x.rid for x in s.waiting] == [1, 2, 3] and s.resv is None and not s._seatable()
    assert s.stats.admit["blocked_iters"] == 0  # (no free seat: not FIFO's convoy condition)
    _step(s)  # (every crowd request has 5,000 tokens to go: still no seat)
    assert [x.rid for x in s.waiting] == [1, 2, 3] and s.resv is None


def test_seatable_follows_the_rule_and_the_pipeline_drains_for_a_bypass():
    """Without the streamed import a seat waits for nothing in flight: the pipelined loop drains when any queued
    request could be seated under the rule (FIFO: only the head), and the seat happens once nothing is in flight."""
    for admit in ("fifo", "backfill"):
        s = _sched(admit)
        _deep_layout(s)
        p1 = s.plan()
        p2 = s.plan_spec_next(p1)
        assert p2 is not None and s.inflight == 2
        s.apply_events([_ev(1, 700_000, 300), _ev(2, 20_000, 50)])
        assert [x.rid for x in s.waiting] == [1, 2] and s.resv is None  # (iterations in flight: no pass)
        assert s._seatable() is (admit == "backfill") and s.resv is None  # (dry: nothing changed)
        s.apply_spec(p1, _info(p1))
        p3 = s.plan_spec_next(p2)
        assert (p3 is None) is (admit == "backfill")
        s.apply_spec(p2, _info(p2))
        if p3 is not None:
            s.apply_spec(p3, _info(p3))
        assert [x.rid for x in s.waiting] == ([1] if admit == "backfill" else [1, 2])
        assert s.stats.import_drains == (admit == "backfill")


@pytest.mark.parametrize("seed", [31, 32])
def test_ranks_agree_on_every_decision(seed):
    """Two ranks' schedulers fed the same event batches and the same tokens (cancels at every stage included) take the
    same seats in the same order, make the same reservations and count the same telemetry: no clock, no rank input."""
    rng = random.Random(seed)
    logs = [[], []]
    ranks = [_sched(load=lambda q, k=k: logs[k].append((q.rid, q.group, q.slot, q.base)),
                    near=pd_roles.near_groups(32, 8)) for k in range(2)]
    work = _workload(rng, 140, deep=0.2)
    while work or ranks[0].by_rid:
        evs = [_ev(rid, L, m, pg) for rid, L, m, pg in work[:rng.choice((0, 0, 0, 1, 2))]]
        del work[:len(evs)]
        live = sorted(ranks[0].by_rid)
        if live and rng.random() < 0.05:
            evs.append(("cancel", rng.choice(live)))
        c = rng.randint(1, 4)
        for s in ranks:
            s.apply_events(evs)
            _step(s, c)
        a, b = ranks
        assert a.resv == b.resv and [x.rid for x in a.waiting] == [x.rid for x in b.waiting] and logs[0] == logs[1]
    assert ranks[0].stats.__dict__ == ranks[1].stats.__dict__ and ranks[0].stats.admit["resv"] > 0


# ------------------------------------------------------------------------------------------------------ telemetry
def test_telemetry_reaches_state_through_the_leaders_stats():
    """stats.admit rides the leader's "stats" message (worker.Leader.send_stats sends every SchedStats field) to
    /state's replicas[].admit (frontend._replica_state); a colocated replica has none. Strict JSON (final_state)."""
    pytest.importorskip("aiohttp")
    from merlin.serving.glm5_flash.service import worker
    from merlin.serving.glm5_flash.service.frontend import _replica_state

    s = _sched(load=lambda q: None)
    _deep_layout(s)
    s.apply_events([_ev(1, 700_000, 300), _ev(2, 20_000, 50)])
    for _ in range(120):
        _step(s)
    sent = []
    lead = worker.Leader(types_link(sent), s, lambda *_: None)
    lead.send_stats()
    ((kind, st),) = sent
    assert kind == "stats" and st["admit"] == s.stats.admit

    class R:
        stats, active, info = st, 0, {}

    adm = _replica_state(R)["admit"]
    assert adm == s.stats.admit and adm["rule"] == "backfill" and (adm["resv"], adm["bypass"]) == (1, 1)
    assert set(adm) == {"rule", "blocked_iters", "bypass", "bypass_resv", "resv", "resv_kept", "queue_wait_iters",
                        "holder_wait_iters"}
    assert adm["queue_wait_iters"]["n"] == 9 and adm["blocked_iters"] == 121 and adm["holder_wait_iters"] == {}
    json.dumps(adm, allow_nan=False)
    colo = ReplicaScheduler(_ecfg(), S.EOS_IDS, max_rows=6, continuous=True)

    class C:
        stats, active, info = dict(colo.stats.__dict__), 0, {}

    assert "admit" not in _replica_state(C)


def types_link(sent):
    class Link:
        def send(self, m):
            sent.append(m)

    return Link()


def test_waits_keep_the_last_samples():
    w = pd_sched._Waits()
    for x in range(10):
        out = w.add(9 - x)
    assert out == dict(n=10, p50=5, p90=9, max=9)
    for x in range(pd_sched.WAIT_SAMPLES):
        out = w.add(1000 + x)
    assert out["n"] == pd_sched.WAIT_SAMPLES == len(w.order) and w.sorted[0] == 1000 and out["max"] == 999 + 4096


# ----------------------------------------------------------------------------- conformance: the simulator's model
def _sim_runner(admit, margin=True):
    from merlin.serving.glm5_flash.sim import pd_runner as PDR
    from merlin.serving.glm5_flash.sim.cost_model import Glm5CostConfig, Glm5CostModel

    pd = PDR.pd_preset("pd_d1", "007").with_overrides(dict(d_admit=admit, d_backfill_margin=margin))
    return PDR, PDR.PDSimRunner(S.PROFILES[PD], cost_model=Glm5CostModel(Glm5CostConfig.agentx_c006("pd_cp")), pd=pd)


@pytest.mark.parametrize("admit", ["fifo", "backfill"])
@pytest.mark.parametrize("seed", [41, 42, 43])
def test_sim_model_makes_the_served_admission_decisions(admit, seed):
    """The simulator's decode admission (PDSimRunner._admit_d_runtime on its DecodeSched) and the served
    DecodeScheduler, fed the same arrivals (requests, prefill groups, order) and the same lockstep progress (every live
    request 3 tokens per iteration, its prompt-tail pair 1; imports instant), seat the same requests in the same order
    in the same groups at the same arena bases and hold the same reservation and queue order after every pass, and
    count the same telemetry. The NUMA tie table is the served one (pd_roles.near_groups at 32 ranks, TP8)."""
    PDR, r = _sim_runner(admit)
    ds, rt = r.dpool.sched, PDR.RUNTIME_HANDOFF
    near = pd_roles.near_groups(32, 8)
    assert all(near(pg) == frozenset(g for g in range(4) if rt["d_group_node"][g] == rt["p_group_node"][pg])
               for pg in range(4))
    D = _sched(admit, near=near)
    assert (D.dp, D.max_rows, D.arena, D.gran, D.mtp) == (ds.dp, ds.rows, ds.arena, ds.gran, ds.k) == (
        4, 6, 90 * GRAN, GRAN, 3) and all(len(f) == 6 for f in D.free)
    order = []
    mark = r._mark
    r._mark = lambda rid, key, t: (order.append(rid) if key == "seat" else None, mark(rid, key, t))[1]

    def admit_sim():
        r._admit_d_runtime()
        at = {q["rid"]: (g, q["base"]) for g in range(ds.dp) for q in ds.imp[g]}
        seats = [(rid,) + at[rid] for rid in order]
        order.clear()
        for g, qi in enumerate(ds.imp):  # (instant imports: each joins the next iteration with its tail pair)
            while qi:
                q = qi.popleft()
                q["tail"] = True
                ds.live[g].append(q)
        return seats

    def check(seats_d, seats_s):
        assert seats_d == seats_s
        assert [x.rid for x in D.waiting] == [q["rid"] for q in ds.queue]
        assert (None if D.resv is None else tuple(D.resv[:3])) == (None if ds.resv is None else ds.resv[:3])

    rng = random.Random(seed)
    work, c, held = _workload(rng, 150, deep=0.2), 3, 0
    while work or D.by_rid:
        arr = work[:rng.choice((0, 0, 1, 1, 2, 3))]
        del work[:len(arr)]
        for rid, L, m, pg in arr:
            q = dict(rid=rid, ctx=L, out=0, want=m, imp_s=0.0, t_ready=0.0,
                     h=dict(group=pg, pages=PDR.rank_pages(L - 2), n=L - 2, arena=0, at=0, bytes=0, t_ready=0.0))
            ds.seq += 1
            heapq.heappush(ds.ready, (0.0, ds.seq, q))
        D.apply_events([_ev(rid, L, m, pg) for rid, L, m, pg in arr])
        check(_seats(D), admit_sim())
        held += D.resv is not None
        if _step(D, c) is None:
            assert not any(ds.live)
            continue
        r.d_iters += 1
        for g in range(ds.dp):  # (the simulator's step_decode commits)
            for q in list(ds.live[g]):
                q["out"] += min(1 if q.pop("tail", False) else c, q["want"] - q["out"])
                if q["out"] >= q["want"]:
                    ds.live[g].remove(q)
                    ds.release(g, q["base"], q["need"])
        check(_seats(D), admit_sim())
    assert not any(ds.live) and not ds.queue and D.stats.admit["queue_wait_iters"]["n"] == 150
    tel = r.pd_stats()["d_admit"]
    for k in ("blocked_iters", "bypass", "bypass_resv", "resv", "resv_kept", "queue_wait_iters"):
        assert tel[k] == D.stats.admit[k], k
    assert tel["holder_wait_iters"] == (D.stats.admit["holder_wait_iters"] or dict(n=0)) and tel["rule"] == admit
    if admit == "backfill":  # (the rule was exercised: reservations held, seats in the reserved group)
        assert held and tel["resv"] >= 3 and tel["bypass_resv"] >= 1
    else:
        assert tel["resv"] == tel["bypass"] == 0 and tel["blocked_iters"] > 0


# --------------------------------------------------------------------------- the simulator on the pinned corpus
D1_V0 = 5547.617540322582  # calibration 007's D1, seed 42 v0 (calibration-007.json; planner-admit's R_v0)
FROZEN_V0 = 5679.029838709679  # plan 41's frozen what-if, seed 42 v0 (planner-admit's resnd_v0: no margin)


def _replay(tmp_path, args):
    from merlin.serving.glm5_flash.sim import replay as R

    if not CORPUS.is_file():
        pytest.skip(f"the pinned corpus is not at {CORPUS} (GLM_AGENTX_CORPUS)")
    out = tmp_path / "r.json"
    assert R.main(["--profile", PD, "--trace", "agentx-corpus", "--corpus", str(CORPUS), "--entries", "48", "--window",
                   "900", "--seed", "42", "--variant", "0", "--salt", "conv", "--calibration", "007", "--keep-host",
                   "--deployment", "pd", "--pd-preset", "pd_d1", "--cost-preset", "agentx_c006_pd_cp", *args,
                   "--json-out", str(out)]) == 0
    return json.loads(out.read_text())["baseline"]


@pytest.mark.slow
def test_sim_backfill_off_is_d1_and_on_is_the_frozen_what_if(tmp_path):
    """Seed 42 v0 at calibration 007: d_admit "fifo" (the default) is calibration 007's D1 bit for bit; "backfill" as
    served (the import margin) and without the margin (planner-admit's frozen what-if, admit3_on_063d1160.diff:
    d_admit "reserve" + d_resv_rule "nodelay") both read the frozen 5,679.0 bit for bit (the margin decides nothing
    at this sample; of the 11 paired samples it moves only v1, +3.99 -> +4.30%)."""
    off = _replay(tmp_path, [])
    assert off["tput_per_chip"] == D1_V0 and off["pd"]["d_admit"]["rule"] == "fifo"
    assert off["pd"]["d_admit"]["resv"] == 0 and off["pd"]["d_admit"]["blocked_iters"] == 1778
    for over in (["--pd", "d_admit=backfill"], ["--pd", "d_admit=backfill", "--pd", "d_backfill_margin=false"]):
        on = _replay(tmp_path, over)
        assert on["tput_per_chip"] == FROZEN_V0, over
        tel = on["pd"]["d_admit"]
        assert (tel["rule"], tel["resv"], tel["bypass"], tel["bypass_resv"], tel["blocked_iters"]) == (
            "backfill", 40, 102, 20, 693), over  # (the what-if's 40 reservations)
