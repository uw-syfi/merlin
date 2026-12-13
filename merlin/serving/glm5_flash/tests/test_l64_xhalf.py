"""The latency layout's cross-half wavefront prefill (C1, `EngineConfig.prefill_xhalf`) on the CPU (no device, no
model).

(a) The scheduler (xhalf, two prefill halves) plans a two-chunk prompt on half 0's group 0 as ONE prefill step: chunk 1
    at group 0, chunk 2 at group 1 with `follow` (same slot, the sequential chunk 2's tokens and nxt); the step's shape
    is the sequential chunk 2's (warmed); after it the request decodes. One-chunk and three-chunk prompts, a busy
    partner group and xhalf off keep the sequential chunks.
(b) `engine.r_xfer_kda` / `r_xfer_dsa` across a simulated launch of 2 halves x 2 groups x 8 ranks (the all_reduce
    replaced by the sum of every rank's contribution): the destination group's slot equals the source group's slot
    bit for bit (KDA: TP rank t of half 1 takes TP rank t's state; DSA: rows [0, P) from TP rank 0, -0.0 entries kept),
    rows >= P and every other rank / slot untouched.
(c) `Engine._layers_mhc_in_attn` launches one transfer per layer, after the attention region on the source half and
    before it on the destination half (the same world-collective order on both); `Engine.prefill_launch` runs each
    half at its own chunk's shape under the step's (the scheduler's) shape and records that the request's state now
    sits on half 1, which the first decode step's handoff reads; `Engine._xhalf_pair` accepts only one follow item
    continuing its half-0 partner's full first chunk.
(d) The startup case xhalf_prefill (`selftest.xhalf_check`) on two fake halves (threads, a barrier per collective):
    passes when the wavefront's transfer is exact, fails when a transfer drops the KDA state.

    python3 -m pytest -q merlin/serving/glm5_flash/tests/test_l64_xhalf.py

Ported from glm5-trn2 d1ffbab1 tests/test_c1mtp_p6_xhalf.py.
"""

from __future__ import annotations

import threading
from collections import deque

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.scheduler import PrefillChunk, ReplicaScheduler, xhalf_items

T = 4096


def _c1_cfg():
    return S.engine_config(prof=S.PROFILES["C1"])


def _sched(xhalf=True, cap=1):
    e = _c1_cfg()
    return ReplicaScheduler(e, S.EOS_IDS, chunk=T, max_rows=1, warmed=set(S.warm_shapes(e)), strict=True,
                            wave_capacity=cap, xhalf=xhalf)


def _prompt(n):
    return [1000 + (7919 * i) % 150000 for i in range(n)]


# ------------------------------------------------------------------------------------------- (a) the scheduler
def test_derived_from_the_layout():
    import dataclasses

    e = _c1_cfg()
    assert e.prefill_xhalf and (e.halves, e.l64_rows) == (2, 1)  # two prefill halves, one decode row
    assert not dataclasses.replace(e, decode_buckets=(2,)).prefill_xhalf  # a multi-row latency decode
    for name in ("C2", "C4", "C8", "R1"):
        assert not S.engine_config(prof=S.PROFILES[name]).prefill_xhalf, name


def test_stub_runs_without_xhalf(monkeypatch):
    monkeypatch.setenv(S.STUB_FLAG, "1")
    assert not S.engine_config(prof=S.PROFILES["C1"]).prefill_xhalf


@pytest.mark.parametrize("L", [4098, 7900, 8192])
def test_pair_two_chunks(L):
    sc = _sched()
    p = _prompt(L)
    sc.apply_events([("add", 7, p, 16, True)])
    plan = sc.plan()
    e = _c1_cfg()
    assert plan.kind == "prefill" and plan.shape == ("prefill",) + e.prefill_shape([(T, L - 1 - T)])
    assert plan.shape in set(S.warm_shapes(e))
    c1, c2 = plan.items[0], plan.items[1]
    s = plan.seqs[0]
    assert plan.seqs[1] is None and all(it is None for it in plan.items[2:])
    assert c1 == PrefillChunk(s.slot, 0, p[:T], p[T], 0, False)
    assert c2 == PrefillChunk(s.slot, T, p[T:L - 1], p[L - 1], 0, True)
    assert not plan.need_ids and sc.stats.xhalf_steps == 1
    sc.apply_tokens(plan, [123] + [None] * 7)
    assert s.pos == s.pre == L - 1 and s.last == p[-1]
    nxt = sc.plan()
    assert nxt.kind == "decode" and nxt.items[0][0].pos == L - 1 and nxt.items[0][0].token == p[-1]


def test_same_items_as_sequential():
    """The paired step's two chunks are exactly the sequential scheduler's two chunks (+ follow)."""
    p = _prompt(7900)
    a, b = _sched(True), _sched(False)
    for sc in (a, b):
        sc.apply_events([("add", 1, p, 4, True)])
    pa = a.plan()
    seq = []
    for _ in range(2):
        pb = b.plan()
        assert pb.kind == "prefill"
        seq.append(pb.items[0])
        b.apply_tokens(pb, [0] * 8)
    assert pa.items[0] == seq[0] and pa.items[1] == seq[1]._replace(follow=True)
    assert b.plan().kind == "decode"
    e = _c1_cfg()
    items = xhalf_items(e, seq[0].slot, 7899, p)
    assert items[0] == pa.items[0] and items[1] == pa.items[1]
    s1, s2 = xhalf_items(e, seq[0].slot, 7899, p, paired=False)
    assert s1[0] == seq[0] and s2[0] == seq[1]


@pytest.mark.parametrize("L", [100, 4097, 8194, 9000])
def test_no_pair(L):
    sc = _sched()
    sc.apply_events([("add", 1, _prompt(L), 4, True)])
    plan = sc.plan()
    assert plan.kind == "prefill" and plan.items[1] is None and sc.stats.xhalf_steps == 0


def test_no_pair_when_partner_busy():
    sc = _sched(cap=2)  # two requests at a time, one per half
    sc.apply_events([("add", 1, _prompt(7900), 4, True), ("add", 2, _prompt(7000), 4, True)])
    plan = sc.plan()
    assert plan.items[0] is not None and plan.items[1] is not None
    assert not any(it.follow for it in plan.items if it)


def test_off():
    sc = _sched(xhalf=False)
    sc.apply_events([("add", 1, _prompt(7900), 4, True)])
    plan = sc.plan()
    assert plan.items[1] is None and plan.shape == ("prefill", T, T)


# ------------------------------------------------------------------------------------------- (b) the transfer regions
torch = pytest.importorskip("torch")
from merlin.serving.glm5_flash.neuron.engine import engine as E  # noqa: E402


def _run_world(fn, ranks):
    """Run region fn(rank_args) for every simulated rank with `_launch_allsum` as the sum over ranks: pass 1 records
    each rank's contributions, pass 2 (on the real pools) returns the sums (from a -0.0 start: v + -0.0 == v)."""
    contrib = {r: [] for r in ranks}
    orig = E._launch_allsum
    try:
        cur = {}

        def rec(t):
            contrib[cur["r"]].append(t.clone())
            return t
        E._launch_allsum = rec
        for r, a in ranks.items():
            cur["r"] = r
            fn(*[x.clone() if isinstance(x, torch.Tensor) else x for x in a])
        r0 = next(iter(ranks))
        sums = []
        for k in range(len(contrib[r0])):
            acc = torch.full_like(contrib[r0][k], -0.0)
            for r in ranks:
                acc = acc + contrib[r][k]
            sums.append(acc)
        it = {}

        def give(t):
            k = it["k"]
            it["k"] = k + 1
            return sums[k]
        E._launch_allsum = give
        for r, a in ranks.items():
            it["k"] = 0
            fn(*a)
    finally:
        E._launch_allsum = orig


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def test_xfer_kda_exact():
    g = torch.Generator().manual_seed(3)
    S_, Hl, d = 3, 8, 16
    ranks, pools = {}, {}
    for half in (0, 1):
        for grp in (0, 1):
            for t in range(8):
                r = half * 16 + grp * 8 + t
                conv = torch.randn(S_, 3, 3 * Hl * d, generator=g).to(torch.bfloat16)
                ssm = torch.randn(S_, Hl, d, d, generator=g)
                ssm[2, 0, 0, :4] = -0.0
                pools[r] = (conv, ssm)
                srct = torch.zeros(8)
                if half == 0 and grp == 0:
                    srct[t] = 1.0
                dst = torch.tensor([1.0 if half == 1 and grp == 0 else 0.0])
                ranks[r] = (conv, ssm, torch.tensor([2], dtype=torch.int32), srct, dst,
                            torch.tensor([t], dtype=torch.int64))
    before = {r: (c.clone(), s.clone()) for r, (c, s) in pools.items()}
    _run_world(E.r_xfer_kda, ranks)
    for r, (c, s) in pools.items():
        half, grp, t = r // 16, (r // 8) % 2, r % 8
        if half == 1 and grp == 0:
            src = before[grp * 8 + t]
            assert torch.equal(_bits(c[2]), _bits(src[0][2])) and torch.equal(_bits(s[2]), _bits(src[1][2]))
            assert torch.equal(c[[0, 1]], before[r][0][[0, 1]]) and torch.equal(s[[0, 1]], before[r][1][[0, 1]])
        else:
            assert torch.equal(_bits(c), _bits(before[r][0])) and torch.equal(_bits(s), _bits(before[r][1]))


def test_xfer_dsa_exact():
    g = torch.Generator().manual_seed(4)
    S_, Cm, P = 3, 40, 24
    ranks, pools = {}, {}
    i32 = lambda v: torch.tensor([v], dtype=torch.int32)  # noqa: E731
    for half in (0, 1):
        for grp in (0, 1):
            for t in range(8):
                r = half * 16 + grp * 8 + t
                ps = [torch.randn(S_, Cm, dd, generator=g).to(torch.bfloat16) for dd in (12, 6, 6)]
                ps[0][1, :3, 0] = -0.0
                pools[r] = ps
                src = torch.tensor([1.0 if half == 0 and grp == 0 and t == 0 else 0.0])
                dst = torch.tensor([1.0 if half == 1 and grp == 0 else 0.0])
                ranks[r] = (*ps, i32(1), i32(0), i32(P), src, dst, P)
    before = {r: [p.clone() for p in ps] for r, ps in pools.items()}
    _run_world(E.r_xfer_dsa, ranks)
    for r, ps in pools.items():
        half, grp = r // 16, (r // 8) % 2
        for k, p in enumerate(ps):
            if half == 1 and grp == 0:
                assert torch.equal(_bits(p[1, :P]), _bits(before[0][k][1, :P]))
                assert torch.equal(_bits(p[1, P:]), _bits(before[r][k][1, P:]))
                assert torch.equal(_bits(p[[0, 2]]), _bits(before[r][k][[0, 2]]))
            else:
                assert torch.equal(_bits(p), _bits(before[r][k]))


# ------------------------------------------------------------------------------------------- (c) the engine
class _Cfg:
    rms_norm_eps = 1e-5
    hc_mult = 4

    @staticmethod
    def is_dsa(L):
        return L % 4 == 3


def _fake_engine(half, group=0, tp_rank=0):
    eng = E.Engine.__new__(E.Engine)
    eng.ecfg = _c1_cfg()
    eng.cfg = _Cfg()
    eng.layers = list(range(8))
    eng.w = {L: {"ffn": {}} for L in eng.layers}
    eng.lat = eng.ik = eng.ig = eng.pk = eng.conv = eng.ssm = {L: None for L in eng.layers}
    eng.half, eng.halves, eng.group, eng.tp, eng.tp_rank, eng.dp, eng.world = half, 2, group, 8, tp_rank, 4, 32
    eng.dev, eng._stage, eng.w_head = torch.device("cpu"), {}, None
    calls = []

    def compiled(name, fn):
        def f(*a):
            calls.append(name)
            if name.endswith("_mhc") or name.endswith("_mhc2"):
                return (None, None, None)
            return (None, None) if name == "head" else None
        return f
    eng._compiled = compiled
    eng._throttle = lambda pend, out: None
    return eng, calls


@pytest.mark.parametrize("lead", [True, False])
def test_transfer_order(lead):
    eng, calls = _fake_engine(0 if lead else 1)
    xh = dict(lead=lead, flags=dict(srct=None, src=None, dst=None, tpi=None), slot=None, zero=None, n_p=None, P=T,
              outs=[])
    eng._layers_mhc_in_attn(None, {"slots": None, "start": None, "n_valid": None, "B": 1, "T": T, "C": T,
                                   "slot0": None, "start0": None, "n0": None, "xhalf": xh}, deque())
    x = [c for c in calls if c.startswith("xfer")]
    assert x == ["xfer_dsa" if _Cfg.is_dsa(L) else "xfer_kda" for L in eng.layers]
    per = [calls[3 * i:3 * i + 3] for i in range(len(eng.layers))]  # each layer: [attn, xfer, ffn] / [xfer, attn, ffn]
    for L, c in zip(eng.layers, per):
        xn = "xfer_dsa" if _Cfg.is_dsa(L) else "xfer_kda"
        if lead:
            assert c[1] == xn and "attn" in c[0] and c[2] == "ffn_core", c
        else:
            assert c[0] == xn and "attn" in c[1] and c[2] == "ffn_core", c
    assert calls[3 * len(eng.layers):] == ["hc_post"]


@pytest.mark.parametrize("half,group,tp_rank", [(0, 0, 0), (0, 0, 5), (1, 0, 3), (0, 2, 0), (1, 1, 0)])
def test_prefill_launch_runs_each_half_at_its_shape(half, group, tp_rank):
    """A paired step: half 0 runs chunk 1 at (4096, 4096), half 1 chunk 2 at its own (4096, C); the handle carries the
    step's shape; the transfer flags mark half 0's group-0 ranks as sources (TP rank 0 for the DSA rows) and half 1's
    group-0 ranks as destinations; the request's (group 0, slot) state is recorded on half 1 (group 1)."""
    eng, calls = _fake_engine(half, group, tp_rank)
    eng.l64, eng.mtp_pre, eng._l64_dirty = object(), None, set()
    seen = {}

    def layers(streams, mode, meta, pend):
        seen.update(T=meta["T"], C=meta["C"], xh=meta.get("xhalf"))
        return streams
    eng._layers = layers
    e = eng.ecfg
    n = 7899
    items = xhalf_items(e, 2, n)
    h = eng.prefill_launch(items)
    want = ("prefill",) + e.prefill_shape([(0, T), (T, n - T)])
    assert tuple(h.shape) == want and h.groups == [True, True] + [False] * 6
    assert eng._l64_dirty == {(0, 2)} and eng._l64_src == {(0, 2): 1}
    if group != 0:  # an idle group of the half (its ranks still launch the half's transfers)
        assert seen["T"] == T and seen["xh"]["flags"]["dst"].item() == 0.0 and seen["xh"]["flags"]["src"].item() == 0
        assert not seen["xh"]["flags"]["srct"].any()
        return
    xh = seen["xh"]
    assert (seen["T"], seen["C"]) == ((T,) + e.prefill_shape([(0, T)])[1:] if half == 0 else (T, want[2]))
    assert xh["lead"] == (half == 0) and xh["P"] == T and xh["slot"].tolist() == [2] and xh["n_p"].tolist() == [T]
    f = xh["flags"]
    assert f["srct"].tolist() == ([1.0 if t == tp_rank else 0.0 for t in range(8)] if half == 0 else [0.0] * 8)
    assert f["src"].item() == float(half == 0 and tp_rank == 0) and f["dst"].item() == float(half == 1)
    assert f["tpi"].tolist() == [tp_rank]
    eng.prefill_launch(xhalf_items(e, 2, n, paired=False)[0])  # a later sequential chunk 1 of the slot: half 0 again
    assert eng._l64_src == {}


def test_first_decode_hands_off_from_half_one():
    eng, _ = _fake_engine(0)
    got = []

    class _Stop(Exception):
        pass

    class L64:
        def handoff(self, pools, grank0, g, sp, sl, pend):
            got.append((grank0, g, sp, sl))

        def launch_rows(self, *a, **k):
            raise _Stop

    eng.l64, eng.l64spec, eng.mtp_pre = L64(), None, None
    eng._l64_dirty, eng._l64_src = {(0, 2)}, {(0, 2): 1}
    from merlin.serving.glm5_flash.service.scheduler import DecodeRow

    with pytest.raises(_Stop):
        eng.decode_launch([[DecodeRow(2, 7899, 5)]] + [[] for _ in range(7)])
    assert got == [(32, 0, 2, 2)]  # half 1's ranks [32, 64), its DP group 0, slot 2 -> latency slot 2


def test_pair_validation():
    eng, _ = _fake_engine(0)
    e = eng.ecfg
    p = _prompt(7900)
    items = xhalf_items(e, 1, 7899, p)
    assert eng._xhalf_pair(items) == (0, T, 1)
    assert eng._xhalf_pair(xhalf_items(e, 1, 7899, p, paired=False)[1]) is None
    bad = list(items)
    bad[1] = bad[1]._replace(slot=2)
    with pytest.raises(ValueError):
        eng._xhalf_pair(bad)
    bad = list(items)
    bad[2], bad[3] = items[0], items[1]
    with pytest.raises(ValueError):
        eng._xhalf_pair(bad)
    bad = list(items)
    bad[0] = bad[0]._replace(ids=bad[0].ids[:100])
    with pytest.raises(ValueError):
        eng._xhalf_pair(bad)


# ------------------------------------------------------------------------------------------- (d) the self-test case
class _Half:
    """One fake rank (TP rank 0 of DP group 0) of prefill half `half`: a KDA layer 0 (conv / ssm) and a DSA layer 1
    (lat / ik / ig / pk); a chunk's state = a running function of its tokens, its head id = a hash of the state. A
    follow item (half 1) first takes the slot's state from half 0 (the transfer; `drop_kda`: the KDA state is not
    transferred, as a broken region would). Every launch and handoff passes a barrier (the collectives)."""

    def __init__(self, half, shared, drop_kda=False):
        self.half, self.shared, self.drop, self.world = half, shared, drop_kda, 32
        self.ecfg = _c1_cfg()
        self.cfg = type("Cfg", (), {"is_dsa": staticmethod(lambda L: L == 1)})()
        self.layers, self.group, self.tp_rank, self.rank = [0, 1], 0, 0, 0
        S_, Cm = 3, S.CMAX
        self.conv, self.ssm = {0: torch.zeros(S_, 3, 8)}, {0: torch.zeros(S_, 2, 4, 4)}
        self.lat, self.ik = {1: torch.zeros(S_, Cm, 4)}, {1: torch.zeros(S_, Cm, 2)}
        self.ig, self.pk = {1: torch.zeros(S_, Cm, 2)}, {1: torch.zeros(S_, Cm // 4, 2)}
        self.w = {0: {"ffn": {}}, 1: {"ffn": {"slot_ids": torch.arange(9.0)}}}
        self._l64_dirty, self._l64_src = set(), {}
        self.l64 = _L64(self)

    def _state(self, slot):
        return float(self.ssm[0][slot].sum()) + float(self.lat[1][slot].sum())

    def prefill_launch(self, items):
        bar = self.shared["bar"]
        for v, it in enumerate(items):
            if it is not None:
                if it.follow:
                    self._l64_src[(v - 1, it.slot)] = v
                else:
                    self._l64_dirty.add((v, it.slot))
        mine = items[self.half::2][0]
        if self.half == 1:
            bar.wait()  # (half 0's layers ran before the transfers half 1 reads)
        if mine is not None:
            s, a, n = mine.slot, mine.start, len(mine.ids)
            if a == 0:
                self.conv[0][s] = 0
                self.ssm[0][s] = 0
            elif mine.follow:
                src = self.shared[0]
                if not self.drop:
                    self.conv[0][s], self.ssm[0][s] = src.conv[0][s], src.ssm[0][s]
                for d, sp in ((self.lat, src.lat), (self.ik, src.ik), (self.ig, src.ig)):
                    d[1][s, :a] = sp[1][s, :a]
            x = torch.tensor(mine.ids[:8], dtype=torch.float32)
            self.ssm[0][s] = self.ssm[0][s] * 0.5 + x.sum() / 1000
            self.conv[0][s, 0, :len(x)] = x
            self.lat[1][s, a:a + n] = torch.tensor(mine.ids, dtype=torch.float32)[:, None] / 7
            self.ik[1][s, a:a + n], self.ig[1][s, a:a + n] = 1.0, 2.0
            self.pk[1][s, :(a + n) // 4] = 3.0
        if self.half == 0:
            bar.wait()
        out = None if mine is None else int(self._state(mine.slot) * 1000) % 150000
        return dict(out=out, groups=[it is not None for it in items])

    def collect(self, h):
        bar = self.shared["bar"]
        box = self.shared["ids"]
        box[self.half] = h["out"]
        bar.wait()
        ids = [box[v % 2] if g else None for v, g in enumerate(h["groups"])]
        bar.wait()
        return ids


class _L64:
    def __init__(self, eng):
        self.eng, self.layers, self.cfg, self.pool_mtp = eng, eng.layers, eng.cfg, None
        self.pools = {0: (torch.zeros(3, 3, 8), torch.zeros(3, 2, 4, 4)),
                      1: tuple(torch.zeros(3, S.CMAX // m, d) for m, d in ((1, 4), (1, 2), (1, 2), (4, 2)))}

    def kslot(self, s, j):
        return s

    def handoff(self, pools, grank0, g, sp, sl, pend):
        self.eng.shared["bar"].wait()
        src = self.eng.shared[grank0 // 32]
        for i, t in enumerate((src.conv[0], src.ssm[0])):
            self.pools[0][i][sl] = t[sp]
        for i, t in enumerate((src.lat[1], src.ik[1], src.ig[1], src.pk[1])):
            self.pools[1][i][sl] = t[sp]
        self.eng.shared["bar"].wait()


def _run_check(drop_kda):
    from merlin.serving.glm5_flash.service import selftest

    world = {"bar": threading.Barrier(2), "ids": [None, None], "gather": [None, None]}
    engs = [_Half(h, world, drop_kda) for h in (0, 1)]
    world[0], world[1] = engs
    out = [None, None]

    def gather(v):  # every rank's value, in launch rank order (ranks 1..31 of each half: copies of rank 0's)
        h = 0 if v[2] == 0 else 1
        world["gather"][h] = v
        world["bar"].wait()
        allv = [world["gather"][0]] * 32 + [world["gather"][1]] * 32
        world["bar"].wait()
        return allv

    def run(h):
        out[h] = selftest.xhalf_check(engs[h], engs[h].ecfg, gather)

    th = threading.Thread(target=run, args=(1,))
    th.start()
    run(0)
    th.join(timeout=60)
    assert not th.is_alive()
    return out, engs


def test_xhalf_check_passes():
    out, engs = _run_check(False)
    for bad, d in out:
        assert bad == 0, d
        assert d["first_token_seq"] == d["first_token_xhalf"] and d["engine_state_equal"] and d["l64_state_equal"]
        assert d["placement_equal"]
    for e in engs:  # the case leaves no pending handoff of its slots
        assert not e._l64_dirty and not e._l64_src


def test_xhalf_check_catches_a_lost_transfer():
    out, _ = _run_check(True)
    for bad, d in out:
        assert bad == 1 and not d["l64_state_equal"], d
