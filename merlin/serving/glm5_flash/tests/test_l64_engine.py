"""The latency decode layout's engine plumbing on the CPU (no device, no model; engine/l64.py and the "l64" hooks of
engine.py / pipeline.py): the latency slot map, row flattening / padding / handoff of freshly prefilled rows, the
pipelined feedback index, `collect`'s per-group split, the prefill halves (each half prefills its own groups; the
cross-half id exchange), `L64Decode.launch_rows`' per-row inputs and regions, and the cross-rank sums (the R > 1
all_reduce layout keeps every row's reduction order independent of its position, mates and R).

    python3 -m pytest -q merlin/serving/glm5_flash/tests/test_l64_engine.py

Ported from glm5-trn2 00974375 tests/test_c2c4_l64_rows.py and tests/test_c4p2_l64_sum.py.
"""

from __future__ import annotations

from collections import deque

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.engine import engine as E  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import l64 as L  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import pipeline as PL  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import DecodeRow, PrefillChunk  # noqa: E402


def _ecfg(rows: int, slots: int) -> EngineConfig:
    """A latency-layout engine half: TP8 x DP4 on 32 of the launch's 64 ranks."""
    return EngineConfig(world=32, tp=8, slots=slots, cmax=S.CMAX, prefill_buckets=S.PREFILL_BUCKETS,
                        decode_buckets=(rows,), context_buckets=S.CONTEXT_BUCKETS, decode_layout="l64")


class FakeL64:
    def __init__(self):
        self.calls, self.handoffs = [], []
        self.last_streams = None

    def handoff(self, pools, grank0, g, slot_p, slot_l, pend):
        self.handoffs.append((grank0, g, slot_p, slot_l))

    def launch_rows(self, ids, rows, pend, keep=None, fb=None):
        self.calls.append(dict(ids=None if ids is None else ids.tolist(), rows=list(rows),
                               fb=None if fb is None else fb[1].tolist()))
        src = ids if fb is None else torch.cat([fb[0], torch.zeros(1, dtype=fb[0].dtype)])[fb[1].long()]
        return src + 1, src


def _engine(rows: int = 4, slots: int = 2):
    e = _ecfg(rows, slots)
    eng = object.__new__(E.Engine)
    eng.ecfg, eng.dev, eng._stage, eng.layers, eng.tp, eng.dp = e, torch.device("cpu"), {}, [], e.tp, e.dp
    eng.l64, eng._l64_dirty = FakeL64(), set()
    eng.world, eng.halves, eng.half = e.world, e.halves, 0
    return eng


def test_config():
    e = _ecfg(4, 2)
    assert e.dp == 4 and e.halves == 2 and e.pgroups == 8 and e.l64_rows == 4  # halves: 64 launch ranks / 32
    d = EngineConfig()
    assert (d.decode_layout, d.halves, d.pgroups) == ("dp", 1, d.dp)
    # the latency layout's prefill halves never decode, so their MoE shards load no decode copy slots
    assert d.dp_decode and not e.dp_decode


def test_slot_map():
    eng = _engine(4, 2)
    assert eng._l64_slots() == 5
    assert [eng.l64_slot(g, 1) for g in range(4)] == [1, 2, 3, 4] and eng.l64_slot(3, 0) == 0
    c1 = _engine(1, 3)
    assert c1._l64_slots() == 3 and c1.l64_slot(0, 2) == 2  # 1 row: the engine's slot numbers


def test_launch_flatten_pad_handoff_collect():
    eng = _engine(4, 2)
    eng._l64_dirty |= {(1, 1), (3, 1)}
    b = [[DecodeRow(1, 8000, 11)], [DecodeRow(1, 8100, 12)], [], [DecodeRow(1, 7000, 13)]] + [[]] * 4
    h = eng.decode_launch(b)
    c = eng.l64.calls[-1]
    assert c["ids"] == [11, 12, 13, 0] and c["rows"] == [(1, 8000), (2, 8100), (4, 7000)]
    # scheduler group 1 = DP group 0 of half 1 (launch ranks 32..63), group 3 = DP group 1 of half 1
    assert sorted(eng.l64.handoffs) == [(32, 0, 1, 2), (32, 1, 1, 4)] and not eng._l64_dirty
    assert h.shape == ("decode", 4, 8192) and h.groups == [1, 1, 0, 1, 0, 0, 0, 0]  # the 4-row bucket
    # pipelined: group 1's request ended; the rows of groups 0 and 3 fed from h's ids on device
    b2 = [[DecodeRow(1, 8001, -1)], [], [], [DecodeRow(1, 7001, -1)]] + [[]] * 4
    h2 = PL.decode_launch_fb(eng, b2, h, [[0], [], [], [0]] + [[]] * 4)
    assert eng.l64.calls[-1]["fb"] == [0, 2, 4, 4]  # prev rows (g0, g1, g3) -> indices 0, 1, 2; pads -> 4
    assert eng.collect(h) == [[12], [13], [], [14]] + [[]] * 4
    assert eng.collect(h2) == [[13], [], [], [15]] + [[]] * 4
    with pytest.raises(ValueError):  # more rows than the latency bucket
        eng.decode_launch([[DecodeRow(1, 1, 1)] * 2, [DecodeRow(1, 1, 1)] * 2, [DecodeRow(1, 1, 1)]] + [[]] * 5)


def test_one_row_feeds_the_previous_id():
    eng = _engine(1, 3)
    h = eng.decode_launch([[DecodeRow(2, 8000, 11)]] + [[]] * 7)
    assert eng.l64.calls[-1] == dict(ids=[11], rows=[(2, 8000)], fb=None) and h.shape == ("decode", 1, 8192)
    PL.decode_launch_fb(eng, [[DecodeRow(2, 8001, -1)]] + [[]] * 7, h, [[0]] + [[]] * 7)
    assert eng.l64.calls[-1] == dict(ids=[12], rows=[(2, 8001)], fb=None)  # h's on-device id, no gather
    assert eng.collect(h) == [[12]] + [[]] * 7


def _decoder(S_=5):
    d = object.__new__(L.L64Decode)
    d.dev, d.S, d.cmax, d.buckets, d._stage, d._slots = torch.device("cpu"), S_, 9216, (2048, 4096, 8704, 9216), {}, {}
    d.k, d.mtp, d.ksnap = 0, False, 1
    d.nv = torch.tensor([1], dtype=torch.int32)
    d.tpm = torch.tensor([1.0])
    d.segs = [("KKK", (0, 1, 2)), ("DK", (3, 4))]
    d.seg1 = ("KKKDK", (0, 1, 2, 3, 4))
    d.w, d.pools, d.w_head = {i: {} for i in range(5)}, {i: () for i in range(5)}, None
    d.cfg = type("Cfg", (), {"rms_norm_eps": 1e-6, "hc_mult": 4})()
    seen = []

    def fake_f(name, fn):
        def call(*a):
            seen.append((name, a))
            if name == "head":
                return torch.zeros(3, dtype=torch.int32)
            if name.startswith("step_"):
                return torch.zeros(len(a[0]), dtype=torch.int32), None
            return torch.zeros(1)
        return call

    d._f = fake_f
    return d, seen


def test_launch_rows_inputs(monkeypatch):
    """Per-row slots / positions / validity (padding rows on slot 0, n_valid 0), the context bucket from the largest
    position, the same block regions for every row count, the TP mask for the all_reduce sums."""
    monkeypatch.setattr(L.rt, "wait", lambda t: None)
    d, seen = _decoder()
    keep = []
    d.launch_rows(torch.tensor([5, 6, 7], dtype=torch.int32), [(2, 8000), (4, 8600)], deque(), keep=keep)
    slots, nv, start = keep
    assert slots.tolist() == [2, 4, 0] and nv.tolist() == [1, 1, 0] and start.tolist() == [8000, 8600, 0]
    assert [n for n, _ in seen] == ["embed", "blk_KKK", "blk_DK", "head"]
    blk = [a for n, a in seen if n.startswith("blk_")]
    assert [a[-4] for a in blk] == [0, 8704] and all(a[-1] is d.tpm for a in blk)  # Cb only for the DSA block


def test_one_row_is_one_launch(monkeypatch):
    monkeypatch.setattr(L.rt, "wait", lambda t: None)
    d, seen = _decoder()
    keep = []
    d.launch_rows(torch.tensor([5], dtype=torch.int32), [(1, 9000)], deque(), keep=keep)
    assert [n for n, _ in seen] == ["step_KKKDK"] and seen[0][1][-3] == 9216
    assert keep[0].tolist() == [1] and keep[2].tolist() == [9000]
    with pytest.raises(AssertionError):
        d.launch_rows(torch.tensor([5, 6], dtype=torch.int32), [(5, 100)], deque())  # slot past the pools


# ------------------------------------------------------------------------------------------- the prefill halves
def _split_engine(monkeypatch, half: int, rank: int = 0, group: int = 0):
    eng = _engine(4, 2)
    eng.half, eng.rank, eng.group, eng.tp_rank = half, rank, group, rank % eng.tp
    eng.cfg = type("Cfg", (), {"hc_mult": 4})()
    eng.w_head = None
    seen = []

    def compiled(name, fn):
        def call(*a):
            seen.append((name, a))
            if name == "combine":
                return a[1]
            if name == "head":
                return None, torch.tensor([100 * eng.half + 10 * g for g in range(eng.dp) for _ in range(eng.tp)],
                                          dtype=torch.int32)
            return torch.zeros(1)
        return call

    eng._compiled = compiled
    monkeypatch.setattr(eng, "_layers", lambda streams, mode, meta, pend: (seen.append(("layers", meta)), streams)[1])
    monkeypatch.setattr(eng, "_prefill_keep", lambda T, ns: (seen.append(("ns", ns)), {})[1])
    monkeypatch.setattr(eng, "_own_rows", lambda T, C=None: None)
    return eng, seen


def test_prefill_split_halves(monkeypatch):
    """Each half prefills only its own scheduler groups (v % 2 == half), the step's shape is the whole list's, the
    latency layout marks every prefilled (v, slot) dirty, and an idle half launches nothing."""
    items = [PrefillChunk(1, 0, [5] * 4000), PrefillChunk(1, 4096, [6] * 3000), None, PrefillChunk(1, 0, [7] * 10)]
    items += [None] * 4
    for half, want_ns in ((0, [4000, 0, 0, 0]), (1, [3000, 10, 0, 0])):
        eng, seen = _split_engine(monkeypatch, half)
        h = eng.prefill_launch(items)
        whole = eng.ecfg.prefill_shape([(0, 4000), (4096, 3000), (0, 10)])  # the whole list's, on both halves
        assert h.shape == ("prefill",) + whole and h.groups == [True, True, False, True] + [False] * 4
        assert [a for n, a in seen if n == "ns"] == [want_ns]
        assert eng._l64_dirty == {(0, 1), (1, 1), (3, 1)}
    eng, seen = _split_engine(monkeypatch, 1)
    h = eng.prefill_launch([PrefillChunk(1, 0, [5] * 100)] + [None] * 7)  # half 1 idle
    assert h.out is None and h.streams is None and not [n for n, _ in seen if n != "ns"]
    with pytest.raises(AssertionError):
        eng.prefill_launch(items[:4])  # a dp-only list


def test_prefill_split_collect(monkeypatch):
    """`collect` of a split prefill: rank 0 of each half contributes its groups' ids (+1) to the all_reduce; idle
    groups -> None; a half that did not launch still joins the all_reduce; need_ids False skips the exchange."""
    import torch.distributed as dist

    contrib = []
    total = torch.zeros(8, dtype=torch.int64)

    def fake_all_reduce(t):
        contrib.append(t.clone())
        t.copy_(total)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    groups = [True, True, False, True] + [False] * 4
    shape = ("prefill", 4096, 8192)
    eng, _ = _split_engine(monkeypatch, 0)  # half 0, rank 0: groups v = 0, 2, 4, 6 (only v 0 active)
    out = torch.tensor([10 * g for g in range(4) for _ in range(8)], dtype=torch.int32)
    h = E.StepHandle("prefill", out, 1, ("k",), shape, groups, None)
    total[:] = torch.tensor([1, 101, 0, 111, 0, 0, 0, 0])
    assert eng.collect(h) == [0, 100, None, 110, None, None, None, None] and h.keep is None
    assert contrib[-1].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    eng, _ = _split_engine(monkeypatch, 1)  # half 1, rank 0: v 1 (its group 0) and v 3 (its group 1)
    out = torch.tensor([100 + 10 * g for g in range(4) for _ in range(8)], dtype=torch.int32)
    eng.collect(E.StepHandle("prefill", out, 1, ("k",), shape, groups, None))
    assert contrib[-1].tolist() == [0, 101, 0, 111, 0, 0, 0, 0]
    eng, _ = _split_engine(monkeypatch, 1, rank=5)  # not its half's rank 0: reads its ids, contributes nothing
    eng.collect(E.StepHandle("prefill", out, 1, ("k",), shape, groups, None))
    assert contrib[-1].tolist() == [0] * 8
    eng.collect(E.StepHandle("prefill", None, 1, None, shape, [True] + [False] * 7, None))  # an idle half
    assert contrib[-1].tolist() == [0] * 8
    n0 = len(contrib)
    h = E.StepHandle("prefill", out, 1, ("k",), shape, groups, None)
    h.need_ids = False
    assert eng.collect(h) == [None] * 8 and len(contrib) == n0 and h.keep is None


def test_dp_engine_unchanged():
    """A "dp" engine has no latency layout and one prefill half (the hooks above are inert)."""
    assert E.Engine.l64 is None and E.Engine.halves == 1 and E.Engine.half == 0
    assert E.StepHandle("decode", None, 1, None, None, []).need_ids


# ------------------------------------------------------------------------------------------- cross-rank sums
@pytest.mark.parametrize("R", [1, 2, 4, 8, 16])
def test_layout_round_trip(R):
    p = torch.randn(R, L.D)
    x = L._ar_layout(p)
    assert x.is_contiguous() and x.numel() == R * L.D
    assert torch.equal(L._ar_unlayout(x, R), p)


@pytest.mark.parametrize("R", [2, 4, 8])
def test_chunks_hold_whole_column_blocks(R):
    """Every split of the flat buffer into k <= 128 equal (power-of-2) chunks: chunk c holds columns
    [c * 4096 / k, (c + 1) * 4096 / k) of EVERY row, so an element's chunk depends on its column only."""
    p = torch.arange(R * L.D, dtype=torch.float32).view(R, L.D)
    flat = L._ar_layout(p).reshape(-1)
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        w = L.D // k
        for c in range(k):
            ch = flat[c * R * w:(c + 1) * R * w]
            assert torch.equal(torch.sort(ch).values, torch.sort(p[:, c * w:(c + 1) * w].reshape(-1)).values)


def test_fake_rsum_matches_gsum(monkeypatch):
    monkeypatch.setitem(L._W, "fake", True)
    p = torch.randn(4, L.D)
    for n in (L.WORLD, L.TP):
        assert torch.allclose(L._rsum(p, n, torch.ones(1)), L._gsum(p, n), rtol=1e-6, atol=0)  # n x p (fake world)
        assert torch.equal(L._xsum(p, n, None), L._gsum(p, n))
    assert not L.gather_on() and not L._gather(1)


def test_r_block_routes_sums(monkeypatch):
    """R > 1 (a TP mask given): the all_reduce sums; without one (the fake world's 1 row) AG + local sums; in a real
    world 1 row hands the raw partials to the mHC boundary kernels."""
    seen = []
    monkeypatch.setitem(L._W, "fake", True)
    monkeypatch.setattr(L, "_gsum", lambda part, n=L.WORLD: seen.append(("ag", n)) or part)
    monkeypatch.setattr(L, "_rsum", lambda part, n, tpm: seen.append(("ar", n)) or part)
    monkeypatch.setattr(L.mhc, "hc_pre_norm", lambda s, *a, **k: (s, None))
    monkeypatch.setattr(L.mhc, "hc_post_pre_norm", lambda y, s, cf, *a, **k: (s, y, cf))
    monkeypatch.setattr(L.mhc, "hc_post_cf", lambda y, s2, cf2: s2)
    monkeypatch.setattr(L, "_ffn_partial", lambda hn, w: hn)
    from merlin.serving.glm5_flash.neuron.ops import kda
    from merlin.serving.glm5_flash.neuron.ops import kda_hl2 as K

    monkeypatch.setattr(kda, "decode_fused_args", lambda *a: ())
    monkeypatch.setattr(kda, "sum_parts", lambda parts: parts)
    monkeypatch.setattr(K, "ip_kernel", lambda: {kda.DECODE_PROGS: lambda *a: (torch.zeros(2, L.D), None, None)})
    s = torch.zeros(2, L.D)
    w = {"hc": {"attn": None, "in_norm": None, "ffn": None, "post_norm": None}, "attn": None, "ffn": None}
    L.r_block("KK", s, [w, w], [(None, None)] * 2, None, None, None, 0, "bf16", 1e-6)
    assert seen == [("ag", L.TP), ("ag", L.WORLD)] * 2
    seen.clear()
    L.r_block("K", s, [w], [(None, None)], None, None, None, 0, "bf16", 1e-6, torch.ones(1))
    assert seen == [("ar", L.TP), ("ar", L.WORLD)]
    monkeypatch.setitem(L._W, "fake", False)
    assert L._site_sum(torch.ones(1, L.D), L.TP) is not None and L._gather(1) and not L._gather(2)
