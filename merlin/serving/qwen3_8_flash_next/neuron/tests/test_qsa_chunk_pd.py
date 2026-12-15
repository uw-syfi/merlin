"""Plan 70's chunk-major QSA prefill pieces (ops/qsa_chunk_pd.py, ops/qsa_front_pd_nki.py) and the job-1 bench's arm
plumbing (bench/bench_qsa_chunk_pd.py), on CPU, kv_shards 2 (PD_PREFILL_4C's attention TP4: 2 KV heads x 2 shards):

- `front_pd_self_test` on the simulated kernels (K_SW = K_S per window and the host's fp32 scores, K_B2 = the padded
  K_B and the host count, K_C2 act / dve = K_C on adversarial ties), and it fails on a broken tie bound / G* width;
  `tie_col_bound` keeps exactly K_C's first `quota` ties;
- the bench's front arms on the 4 ranks of a TP group (threads: the "kv" and TP all-gathers), at a context where the
  served select "nki_pf" routes to K_A': F2 (`prefill_front_chunk`, kv_once) equals F0 (program.py's served window
  front: 4 x `prefill_front(defer_kv=True)`, `write_kv`, the cats) bit for bit on q, gate, the group bias, valid, the
  pools, and (the probes F0q / F2q) q_idx and the scores, on layouts (i) "chunk" and (ii) "segments";
- the bench's back proxy on the simulated union kernels: one kernel set over the aligned chunk (windows 10-row tile
  aligned, gap rows) gives every real row the window sets' o / m / l bit for bit, and the full arms B0 / B1
  (`prefill_back` union_pd + merge + o_proj over the "kv" pair) give the same output rows;
- the bench's host helpers (layouts, chunk assembly, comparisons, digests) and its summary (kill / GO lines,
  repeatability, rank-pair scores);
- K_SW, K_B2 and K_C2 lower with every DMA at oob_mode error at T 2048 and NL 8k / 16k / 32k.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_chunk_pd.py -q -n 2
"""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_qsa_chunk_pd as B  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_pd_nki as PK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_front_nki as FK  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_sharded import (  # noqa: E402
    ThreadGroup, _run_threads, random_qsa_weights)

TP, KS = 4, 2
_SIM_LOCK = threading.Lock()  # the simulator's backend is process-global: one simulated launch at a time


def _np(t):
    import ml_dtypes

    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.contiguous().numpy()


class Sim:
    """`wrap_nki(nki.jit(kernel))[grid](*torch tensors)` in the NKI CPU simulator (torch tensors out, bf16 kept; a
    tuple of outputs as a tuple)."""

    def __init__(self, kernel):
        self.k = nki.simulate(nki.jit(kernel))

    @staticmethod
    def _t(out):
        out = np.asarray(out)
        if out.dtype.name == "bfloat16":
            return torch.from_numpy(out.astype(np.float32)).to(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(out))

    def __getitem__(self, grid):
        def call(*args):
            with _SIM_LOCK:
                out = self.k[grid](*[_np(a) for a in args])
            return tuple(self._t(o) for o in out) if isinstance(out, (tuple, list)) else self._t(out)
        return call


@pytest.fixture(scope="module", autouse=True)
def ks2():
    SH.configure(2)
    yield
    SH.configure(4)


@pytest.fixture(scope="module")
def sim():
    front = {"local": Sim(FK.qsa_front_local512), "local_pf": Sim(FK.qsa_front_local512pf),
             "count": Sim(FK.qsa_front_count), "bias": Sim(FK.qsa_front_bias), "scores": Sim(FK.qsa_front_scores)}
    pd = {"scores_win": Sim(PK.qsa_front_scores_win), "count_ks2": Sim(PK.qsa_front_count_ks2),
          "bias_act": Sim(PK.qsa_front_bias_lean_act), "bias_dve": Sim(PK.qsa_front_bias_lean_dve)}
    return front, pd


@pytest.fixture
def sim_kernels(sim, monkeypatch):
    monkeypatch.setattr(SH, "_JIT_FRONT", sim[0])
    monkeypatch.setattr(CK, "_JIT_PD", sim[1])


@pytest.fixture
def union_sims(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_union_pd import SIMS

    monkeypatch.setattr(UP, "_JIT", SIMS)


# ----------------------------------------------------------------------------- the kernels (plan 53's checks)
@pytest.mark.parametrize("T,W,NL", [(256, 4, 1024), (512, 4, 4096)])
def test_self_test(sim_kernels, T, W, NL):
    res = CK.front_pd_self_test("cpu", NL, T=T, window=T // W, forms=("act", "dve"), strict=False,
                                log=lambda m: None)
    assert all(res[k] == "pass" for k in ("K_SW", "K_B2", "K_C", "K_C2_act", "K_C2_dve")), res
    assert res["stats"]["tied_quota_rows"] > T // 4 and res["stats"]["on_rows"] < T, res["stats"]


def test_self_test_sensitive(sim_kernels, monkeypatch):
    orig = CK.tie_col_bound
    monkeypatch.setattr(CK, "tie_col_bound", lambda g, on, s: orig(g, on, s) + on.float())  # one tie too many
    monkeypatch.setattr(PK, "GID4_BITS", 16)  # G* of the rows that are not on: 32767, not K_B's 65535
    res = CK.front_pd_self_test("cpu", 4096, T=512, window=128, forms=("act", "dve"), strict=False,
                                log=lambda m: None)
    assert res["K_SW"] == "pass" and all(res[k].startswith("FAIL") for k in ("K_B2", "K_C2_act", "K_C2_dve")), res
    with pytest.raises(RuntimeError, match="K_B2"):
        CK.front_pd_self_test("cpu", 4096, T=512, window=128, strict=True, log=lambda m: None)


def test_tie_col_bound():
    """The column bound keeps exactly the first `quota` ties in local order (K_C's rule) whenever the quota counts
    this shard's ties with true gid <= G* (G* a tied gid of either shard)."""
    g = torch.Generator().manual_seed(5)
    NL = 4096
    for s in range(KS):
        sh = torch.tensor([s])
        gid = SH.local_group_ids(NL, sh, "cpu")
        for _ in range(200):
            tied = torch.rand(NL, generator=g) < float(torch.rand(1, generator=g)) * 0.2
            other = SH.local_group_ids(NL, torch.tensor([1 - s]), "cpu")[torch.rand(NL, generator=g) < 0.1]
            pool = torch.cat([gid[tied], other])
            if pool.numel() == 0:
                continue
            gs = pool[torch.randint(0, pool.numel(), (1,), generator=g)].float().view(1, 1)
            quota = int((gid[tied] <= gs).sum())
            lstar = int(CK.tie_col_bound(gs, torch.ones(1, 1, dtype=torch.bool), sh))
            first = tied & (torch.cumsum(tied.long(), 0) <= quota)
            byc = tied & (torch.arange(NL) <= lstar)
            assert torch.equal(first, byc), (s, quota, lstar)
        assert int(CK.tie_col_bound(torch.full((1, 1), 65535.0), torch.zeros(1, 1, dtype=torch.bool), sh)) == -1


def test_chunk_front_ok():
    assert CK.chunk_front_ok(2048, 512, 16384) and CK.chunk_front_ok(2048, 512, 32768)
    assert CK.chunk_front_ok(512, 128, 2048)
    assert not CK.chunk_front_ok(2048, 500, 16384) and not CK.chunk_front_ok(2048, 512, 1000)


# ----------------------------------------------------------------------------- front arms: F2 == F0, 4 ranks
FT, FTW, FC = 512, 128, 16384  # 4 windows of 128 rows; NL = 2048 local groups: "nki_pf" routes to K_A' (>= PF_MIN_C)
FLB = FC // (Q.BLOCK_SIZE * KS)


def _caches(seed=11):
    """Per rank (2 h + s) pools: comp / raw by shard, k / v by rank; the NULL block random too."""
    nb = B.NREQ * FLB + 1
    out = []
    for r in range(TP):
        s = r % KS
        gs, gr = torch.Generator().manual_seed(seed + s), torch.Generator().manual_seed(seed + 100 + r)
        c = Q.new_cache(nb, 1)
        for k, g in (("comp", gs), ("raw", gs), ("k", gr), ("v", gr)):
            c[k].copy_(torch.randn(c[k].shape, generator=g).to(torch.bfloat16))
        out.append(c)
    return out


def test_pf_route_takes_ka_prime():
    assert SH.pf_route(SH.SELECT_LOCAL["nki_pf"], FC // 8) == "local_pf"


@pytest.mark.parametrize("layout", ["chunk", "segments"])
def test_chunk_front_equals_window_front(sim_kernels, layout):
    w = random_qsa_weights(3)
    ranks = [Q.shard_qsa_weights(w, r, TP) for r in range(TP)]
    tab = Q.make_rope_table(FC + 2048)
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(FT, 2560, generator=g) * 0.5).to(torch.bfloat16)
    tables = torch.stack([torch.randperm(B.NREQ * FLB, generator=g)[:FLB] + 1 for _ in range(B.NREQ)]).to(torch.int32)
    pos, se, req = B.front_layout(layout, FC, FT, FTW)
    bt = torch.stack([tables[r] for r in req])
    base = _caches()
    out = {}
    for arm in ("F0", "F2", "F0q", "F2q"):
        caches = [{k: v.clone() for k, v in c.items()} for c in base]
        kv, tp = [ThreadGroup(KS), ThreadGroup(KS)], ThreadGroup(TP)

        def body(r, arm=arm, caches=caches, kv=kv, tp=tp):
            h, s = r // KS, r % KS
            ag = lambda t: kv[h].all_gather(s, t)  # noqa: E731
            ag_tp = lambda t: tp.all_gather(r, t)  # noqa: E731
            args = (x, ranks[r], caches[r], tab, pos, se, bt, torch.tensor([s]), torch.tensor([r]))
            if arm == "F0":
                return list(B.front_window(*args, S=SH, ag=ag, ag_tp=ag_tp, window=FTW))
            if arm == "F0q":
                return list(B.front_window_probe(*args, S=SH, Q=Q, ag=ag, ag_tp=ag_tp, window=FTW))
            return list(B.front_chunk(*args, CK=CK, ag=ag, ag_tp=ag_tp, window=FTW, probe=arm == "F2q"))

        out[arm] = (_run_threads(range(TP), body, [*kv, tp]), caches)
    ref, ref_c = out["F0"]
    names = ("q", "gate", "groups", "valid", "q_idx", "scores")
    for arm in ("F2", "F0q", "F2q"):
        got, got_c = out[arm]
        for r in range(TP):
            for k in range(4 if arm == "F2" else 6):
                want = ref[r][k] if k < 4 else out["F0q"][0][r][k]
                assert torch.equal(got[r][k], want), (layout, arm, r, names[k], int((got[r][k] != want).sum()))
            for k in ("k", "v", "raw", "comp"):  # the NULL block is scratch (duplicate writes): not compared
                assert torch.equal(got_c[r][k][1:], ref_c[r][k][1:]), (layout, arm, r, k)
    sel = [(ref[r][2][0] == 0).sum(-1) for r in range(TP)]
    assert all(int(s.max()) > 0 and int(s.min()) > 0 for s in sel), layout
    assert torch.equal(out["F0q"][0][0][4], out["F0q"][0][2][4])  # q_idx: replicated indexer, the same on all ranks


def test_front_pieces_equal_window_front(sim_kernels):
    """Job 2's pieces arms (`front_pieces` through the traced piece functions the device compiles, one per region) on
    the 4 ranks: F0p's and F2p's group bias = F0's bit for bit, with the launch names the timing table attributes."""
    w = random_qsa_weights(3)
    ranks = [Q.shard_qsa_weights(w, r, TP) for r in range(TP)]
    tab = Q.make_rope_table(FC + 2048)
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(FT, 2560, generator=g) * 0.5).to(torch.bfloat16)
    tables = torch.stack([torch.randperm(B.NREQ * FLB, generator=g)[:FLB] + 1 for _ in range(B.NREQ)]).to(torch.int32)
    pos, se, req = B.front_layout("chunk", FC, FT, FTW)
    bt = torch.stack([tables[r] for r in req])
    base = _caches()
    out = {}
    for arm in ("F0", "F0p", "F2p"):
        caches = [{k: v.clone() for k, v in c.items()} for c in base]
        kv, tp = [ThreadGroup(KS), ThreadGroup(KS)], ThreadGroup(TP)
        calls = []

        def body(r, arm=arm, caches=caches, kv=kv, tp=tp, calls=calls):
            h, s = r // KS, r % KS
            ag = lambda t: kv[h].all_gather(s, t)  # noqa: E731
            ag_tp = lambda t: tp.all_gather(r, t)  # noqa: E731
            args = (x, ranks[r], caches[r], tab, pos, se, bt, torch.tensor([s]), torch.tensor([r]))
            if arm == "F0":
                return B.front_window(*args, S=SH, ag=ag, ag_tp=ag_tp, window=FTW)[2]
            fns = B.piece_fns(SH, Q, CK, ag, ag_tp, FTW)
            if r == 0:  # record the launch order (each piece = one device region)
                fns = {k: (lambda *a, k=k, f=f: (calls.append(k), f(*a))[1]) for k, f in fns.items()}
            return B.front_pieces(fns, arm, *args, FTW)

        out[arm] = _run_threads(range(TP), body, [*kv, tp])
        if arm != "F0":
            names = [n[:-1] if n in ("ka2", "ag2", "st2") else n for n in calls]
            assert names == B.piece_names(arm, FT // FTW), (arm, calls)
    for arm in ("F0p", "F2p"):
        for r in range(TP):
            assert torch.equal(out[arm][r], out["F0"][r]), (arm, r, int((out[arm][r] != out["F0"][r]).sum()))


def test_arm_spans_and_piece_table():
    # 2 calls x (arm a: 3 launches, arm b: 1); ns starts, ms device
    ex = []
    for c in range(2):
        t = c * 1e8
        ex += [(t, 1.0, None), (t + 1.5e6, 2.0, None), (t + 4.0e6, 0.5, None), (t + 5e6, 3.0, None)]
    sp = B.arm_spans(ex, [3, 1], 2)
    assert sp[0] == {"span_ms": 4.5, "gap_ms": 1.0} and sp[1] == {"span_ms": 3.0, "gap_ms": 0.0}
    with pytest.raises(ValueError):
        B.arm_spans(ex[:-1], [3, 1], 2)
    W = 4
    n0, n2 = B.piece_names("F0p", W), B.piece_names("F2p", W)
    assert len(n0) == 2 + 6 * W and n0[0] == "proj" and n0[-1] == "cat" and n2 == ["proj", *B.F2P]
    f0 = {"proj": 2.4, "ks": 0.5, "ka": 0.4, "ag": 0.1, "kb": 0.38, "st": 0.12, "kc": 0.3, "cat": 0.3}
    f2 = {"proj": 2.4, "ksw": 1.9, "ka": 1.3, "ag": 0.12, "kb2": 0.2, "st": 0.15, "kc2": 0.8}
    ranks = [{"rank": r, "timing": {"fpieces_C262144": {
        "F0p": {"median_ms": 0, "launches": [f0[n] + 0.01 * r for n in n0], "span_ms": 30.0, "gap_ms": 5.0},
        "F2p": {"median_ms": 0, "launches": [f2[n] for n in n2]}}}} for r in range(4)]
    pt = B.piece_table(ranks, 262144, W)
    assert pt["F0p"]["ks"] == pytest.approx(4 * 0.515) and pt["F2p"]["ksw"] == pytest.approx(1.9)
    assert pt["saving"]["scores"] == pytest.approx(4 * 0.515 - 1.9) and pt["saving"]["cat"] == pytest.approx(0.315)
    assert pt["saving_total"] == pytest.approx(pt["F0p_total"] - pt["F2p_total"])
    S = B.summarize(ranks, (262144,), require_go=False)
    assert not S["fail"] and S["go"] is None and S["fpieces"]["262144"]["gaps"]["fpieces_C262144.F0p"]["gap_ms"] == 5.0
    assert any("GO context" in f for f in B.summarize(ranks, (262144,))["fail"])
    ranks[1]["cases"] = {"262144": {"fpieces": {"F2p_vs_F0p_groups": 3}}}
    assert any("F2p" in f for f in B.summarize(ranks, (262144,), require_go=False)["fail"])


# ----------------------------------------------------------------------------- back proxy: aligned tiles
BC, BTW, BW = 16384, 32, 4  # windows of 32 rows + 8 gap rows = 4 tiles each (the bench's 512 + 8 = 52 tiles)


def _pools(C, nblk_extra=40, seed=3):
    g = torch.Generator().manual_seed(seed)
    LB = C // (Q.BLOCK_SIZE * KS)
    nblk = LB + nblk_extra
    k = torch.randn(nblk, 32, 1, 256, generator=g).to(torch.bfloat16)
    v = torch.randn(nblk, 32, 1, 256, generator=g).to(torch.bfloat16)
    bt = (torch.randperm(nblk - 1, generator=g)[:LB] + 1).to(torch.int32)
    return k, v, bt


def test_back_inputs_layout():
    bi = B.back_inputs(BC, 1, 0, BW, BTW, 8, hl=2, d=8)
    Tc = BW * (BTW + 8)
    assert bi["pos_c"].shape == (Tc,) and bool((bi["pos_c"].diff() == 1).all()) and int(bi["pos_c"][-1]) < BC
    real = B.chunk_rows(BW, BTW, 8)
    gap = torch.ones(Tc, dtype=torch.bool)
    gap[real] = False
    assert torch.equal(bi["pos_c"][real].view(BW, BTW), bi["pos_w"])
    assert torch.equal(bi["gb_c"][real].view(BW, BTW, -1), bi["gb_w"]) and torch.equal(bi["q_c"][real].view(
        BW, BTW, 2, 8), bi["q_w"])
    assert bool((bi["gb_c"][gap] == SH.GROUP_BIAS).all()) and bool((bi["q_c"][gap] == 0).all())
    assert all(int(r * (BTW + 8)) % B.TR == 0 for r in range(BW))  # every window starts a tile
    sel = (bi["gb_w"] == 0).sum(-1)
    assert int(sel.min()) > 0


def test_aligned_chunk_rows_bitwise(union_sims):
    """One union kernel set over the aligned chunk = the window sets, every real row's o / m / l bit for bit (the
    simulated kernels at the engine's build)."""
    k, v, bt = _pools(BC)
    sh = torch.tensor([1])
    bi = B.back_inputs(BC, 1, 0, BW, BTW, 8)
    ag = lambda t: torch.cat([t] * KS, 0)  # noqa: E731 - single-rank stand-ins (shapes only)
    rs = lambda t: t[: t.shape[0] // KS] * 1.0  # noqa: E731
    dw = B.dump_window(bi["q_w"], bi["gb_w"], k, v, bi["pos_w"], bt, sh, S=SH, ag=ag, rs=rs)
    dc = B.dump_chunk(bi["q_c"], bi["gb_c"], k, v, bi["pos_c"], bt, sh, S=SH, ag=ag, rs=rs)[:3]
    res = B.compare_rows([tuple(dw[4 * i:4 * i + 3]) for i in range(BW)], dc, BTW, 8)
    assert res["rows_differ"] == 0, res
    # the rows are real work: every row attends to something (l > 0 on some head)
    o, m, l = B.row_views(*dc)
    assert bool((l[B.chunk_rows(BW, BTW, 8)] > 0).any(-1).all())
    # the repeatability views cut the sink rows
    vw = B.dump_views(*dc, BW * (BTW + 8), BC // 8)
    assert vw["o"].shape[0] == UP.prep_geometry(BW * (BTW + 8), BC // 8)[1]


def test_back_arms_equal(union_sims):
    """The bench's B0 (4 x `prefill_back` union_pd) and B1 (one over the aligned chunk) on the 2 ranks of a KV head
    (threads: the q gather, the merge's all-gather and reduce-scatter), C 32,768 (the smallest union bucket): the
    dumps' o / m / l and merged attention (before gate / o_proj) bit for bit on every real row; the outputs equal
    within bf16 rounding (on CPU torch's bf16 GEMM is not row-bitwise across M: the device's is what job 1 checks)."""
    C = 32768
    k, v, bt = _pools(C)
    o_w = (torch.randn(2560, 6 * 256, generator=torch.Generator().manual_seed(4)) * 0.02).to(torch.bfloat16)
    ins = [B.back_inputs(C, s, s, BW, BTW, 8) for s in range(KS)]
    out = {}
    for arm in ("B0", "B1"):
        g = ThreadGroup(KS)

        def body(s, arm=arm, g=g):
            ag = lambda t: g.all_gather(s, t)  # noqa: E731
            rs = lambda t: g.reduce_scatter(s, t)  # noqa: E731
            bi, sh = ins[s], torch.tensor([s])
            if arm == "B0":
                return B.back_window(bi["q_w"], bi["gate_w"], bi["gb_w"], k, v, bi["pos_w"], bt, sh, o_w, S=SH,
                                     ag=ag, rs=rs)
            return B.back_chunk(bi["q_c"], bi["gate_c"], bi["gb_c"], k, v, bi["pos_c"], bt, sh, o_w, S=SH, ag=ag,
                                rs=rs)

        out[arm] = _run_threads(range(KS), body, [g])
    dumps = {}
    for arm in ("B0d", "B1d"):
        g = ThreadGroup(KS)

        def dbody(s, arm=arm, g=g):
            ag = lambda t: g.all_gather(s, t)  # noqa: E731
            rs = lambda t: g.reduce_scatter(s, t)  # noqa: E731
            bi, sh = ins[s], torch.tensor([s])
            if arm == "B0d":
                return B.dump_window(bi["q_w"], bi["gb_w"], k, v, bi["pos_w"], bt, sh, S=SH, ag=ag, rs=rs)
            return B.dump_chunk(bi["q_c"], bi["gb_c"], k, v, bi["pos_c"], bt, sh, S=SH, ag=ag, rs=rs)

        dumps[arm] = _run_threads(range(KS), dbody, [g])
    real = B.chunk_rows(BW, BTW, 8)
    for s in range(KS):
        z0, z1 = dumps["B0d"][s], dumps["B1d"][s]
        assert B.compare_rows([tuple(z0[4 * i:4 * i + 3]) for i in range(BW)], z1[:3], BTW, 8)["rows_differ"] == 0
        attn_w = torch.cat([z0[4 * i + 3] for i in range(BW)], 0)
        assert B.compare_ay(attn_w.flatten(1), z1[3].flatten(1), BW, BTW, 8)["total"] == 0, s
        y0, y1 = out["B0"][s].float(), out["B1"][s][real].float()
        assert bool(torch.isfinite(y0).all()) and float((y0 - y1).abs().max()) <= 1e-2 * float(y0.abs().max()), s
        # B0's output rows are the dumps' attention through gate / o_proj at the window's M
        for i in range(BW):
            y = Q.qsa_output(z0[4 * i + 3], ins[s]["gate_w"][i], o_w)
            assert torch.equal(y, out["B0"][s][i * BTW:(i + 1) * BTW]), (s, i)


# ----------------------------------------------------------------------------- host helpers and the summary
def test_front_layouts():
    for name in ("chunk", "segments"):
        pos, se, req = B.front_layout(name, 131072)
        assert pos.shape == (2048,) and se.shape == (4,) and int(pos.max()) < 131072
        for w in range(4):
            p = pos[w * 512:(w + 1) * 512]
            assert bool((p.diff() == 1).all()) and int(se[w]) == int(p[-1]) + 1
    pos, se, req = B.front_layout("chunk", 131072)
    assert req == [0] * 4 and bool((pos.diff() == 1).all()) and int(pos[0]) % 4 == 2  # groups straddle windows
    assert B.front_layout("segments", 131072)[2] == [0, 1, 2, 3]


def test_compare_helpers_catch_a_planted_difference():
    g = torch.Generator().manual_seed(1)
    W, Tw, gap = 2, 20, 10
    dc = (torch.randn((W * (Tw + gap)) // 10, 120 * 256, generator=g), torch.randn((W * (Tw + gap)) // 10, 120,
                                                                                  generator=g),
          torch.rand((W * (Tw + gap)) // 10, 120, generator=g))
    oc, mc, lc = B.row_views(*dc)

    def win(w):
        r0 = w * (Tw + gap)
        sink = torch.full((10, 12), 7.0)  # rows past Tw (the window's pad rows / sinks): ignored
        return (torch.cat([oc[r0:r0 + Tw], torch.zeros(10, 12, 256)]).reshape(-1, 120 * 256),
                torch.cat([mc[r0:r0 + Tw], sink]).reshape(-1, 120), torch.cat([lc[r0:r0 + Tw], sink]).reshape(-1, 120))

    dw = [win(0), win(1)]
    assert B.compare_rows(dw, dc, Tw, gap)["rows_differ"] == 0
    dw[1][1].view(-1, 12)[13, 5] = torch.nextafter(dw[1][1].view(-1, 12)[13, 5], torch.tensor(1e9))
    res = B.compare_rows(dw, dc, Tw, gap)
    assert res["rows_differ"] == 1 and res["w1"]["m"] == 1 and res["w1"]["first"] == 13 and res["w1"]["tiles"] == [1]
    ay_c = torch.randn(W * (Tw + gap), 16, generator=g).to(torch.bfloat16)
    ay_w = ay_c[B.chunk_rows(W, Tw, gap)].clone()
    assert B.compare_ay(ay_w, ay_c, W, Tw, gap)["total"] == 0
    ay_w[Tw + 3, 2] += 1
    assert B.compare_ay(ay_w, ay_c, W, Tw, gap) == {"w0": 0, "w1": 1, "total": 1}
    assert B.digest(ay_w) != B.digest(ay_c[B.chunk_rows(W, Tw, gap)]) and len(B.digest(ay_w)) == 24
    z = torch.zeros(3)
    assert B.ndiff(z, -z) == 3 and B.ndiff(z, z.clone()) == 0 and B.ndiff(z, torch.zeros(4)) == -1


def _rank_row(r, f0, f2, b0, b1, rep_distinct=1, scores="s0"):
    tm = {}
    for C, (a0, a2, c0, c1) in {131072: (f0, f2, b0, b1), 262144: (f0 + 2, f2 + 1, b0 + 4, b1 + 1)}.items():
        tm[f"front_C{C}_chunk"] = {"F0": {"median_ms": a0, "mode": "device"}, "F2": {"median_ms": a2, "mode": "device"}}
        tm[f"back_C{C}"] = {"B0": {"median_ms": c0, "mode": "device"}, "B1": {"median_ms": c1, "mode": "device"}}
    tm["pieces_C131072"] = {"attn_nodma": {"median_ms": 4.8, "mode": "device"},
                            "attn_gather": {"median_ms": 2.6, "mode": "device"}}
    runs = [dict(run=i, h={"ay": "a" if i == 0 or rep_distinct == 1 else "b"}) for i in range(8)]
    cases = {"131072": dict(front={"chunk_F2": dict(q=0, gate=0, groups=0, valid=0, pool_k=0), "chunk_F0_sel": [3, 9]},
                            back=dict(split=False, ay={"w0": 0, "total": 0}, rows={"rows_differ": 0},
                                      attn={"w0": 0, "total": 0}),
                            rep={"B0": runs, "B1": [dict(run=i, h={"ay": "c"}) for i in range(8)]},
                            probe=dict(digests=dict(scores=scores, q_idx="q"), F2q_vs_F0q=dict(q_idx=0, scores=0)))}
    return dict(rank=r, timing=tm, cases=cases, self_test={"32768": {"K_SW": "pass", "K_B2": "pass"}},
                self_test_ok=True, errors=[], hbm={})


def test_summary_go_and_kill_lines():
    ctx = (131072, 262144)
    ranks = [_rank_row(r, 11.2, 8.0, 10.8, 8.9) for r in range(4)]
    S = B.summarize(ranks, ctx)
    t = S["timing"]["131072"]
    assert t["front"]["median"] == pytest.approx(3.2) and t["back"]["median"] == pytest.approx(1.9)
    assert t["sum"] == pytest.approx(5.1) and S["timing"]["262144"]["sum"] == pytest.approx(9.1)
    assert t["d"]["median"] == pytest.approx(2.2)
    assert S["go"] is True and not S["kills"] and not S["fail"], S
    assert S["rep"]["131072"]["B1"]["repeatable"] and S["rep"]["131072"]["B0"]["repeatable"]
    assert S["probe"]["131072"]["pairs_equal"] == {"r0_r2": True, "r1_r3": True}
    # plan 53's verdict: no front saving; B0 not repeatable on one rank; rank 2's scores differ from rank 0's
    ranks = [_rank_row(r, 11.2, 10.9, 10.8, 8.9, rep_distinct=2 if r == 1 else 1, scores="x" if r == 2 else "s0")
             for r in range(4)]
    S = B.summarize(ranks, ctx)
    assert any(k.startswith("front half") for k in S["kills"]) and any(k.startswith("STOP") for k in S["kills"])
    assert S["go"] is False
    assert not S["rep"]["131072"]["B0"]["repeatable"] and S["rep"]["131072"]["B0"]["r1"]["distinct"] == 2
    assert S["probe"]["131072"]["pairs_equal"] == {"r0_r2": False, "r1_r3": True}
    # an output difference after o_proj only (the attention bitwise) is flagged; before it, or unchecked, it fails
    ranks = [_rank_row(r, 11.2, 8.0, 10.8, 8.9) for r in range(4)]
    ranks[3]["cases"]["131072"]["back"]["ay"] = {"w2": 5, "total": 5}
    S = B.summarize(ranks, ctx)
    assert not S["fail"] and S["bitwise"]["back_ok"] and S["go"] is True and S["bitwise"]["ay_after_oproj_only"]
    ranks[3]["cases"]["131072"]["back"]["attn"] = {"w2": 3, "total": 3}
    S = B.summarize(ranks, ctx)
    assert S["fail"] and not S["bitwise"]["back_ok"] and S["go"] is False
    del ranks[3]["cases"]["131072"]["back"]["attn"]
    assert not B.summarize(ranks, ctx)["bitwise"]["back_ok"]
    ranks[3]["cases"]["131072"]["back"]["ay"] = {"w2": 0, "total": 0}
    ranks[2]["cases"]["131072"]["back"]["rows"] = {"rows_differ": 4}
    assert not B.summarize(ranks, ctx)["bitwise"]["back_ok"]
    ranks = [_rank_row(r, 11.2, 8.0, 10.8, 8.9) for r in range(4)]
    for d in ranks:
        d["timing"] = {k: v for k, v in d["timing"].items() if "262144" not in k}
    assert any("GO context" in f for f in B.summarize(ranks, ctx)["fail"])


# ----------------------------------------------------------------------------- lowering
def _lower_mlir(fn, args, d):
    """Trace `fn` on the LNC2 grid and lower it to MLIR in the fresh dir d (cwd too) -> the module's text."""
    import sys
    from dataclasses import replace

    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit()(fn)[2]._to_subclass(CompileKernel, _invocation_frame=sys._getframe(0))
        opts = replace(k._compile_opts(), artifacts_dir=str(d), output_path=str(d / "kernel.neff"))
        compile_kernel_to_nir(k, inputs=k._bind_args(args, {}), compile_opts=opts,
                              frontend=k._frontend_cls(enable_backend_opt=k._enable_backend_opt), enable_cache=False)
        return (d / "module.mlir").read_text()
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize("NL", [8192, 16384, 32768])
@pytest.mark.parametrize("name", ["qsa_front_scores_win", "qsa_front_count_ks2", "qsa_front_bias_lean_act"])
def test_no_dma_skips_out_of_bounds(name, NL, tmp_path):
    """Every DMA of K_SW / K_B2 / K_C2 lowers at oob_mode error at the bench's shapes (T 2048 = 4 x 512; C 64k /
    131k / 262k): a store that relies on oob_mode.skip faults the device's sequencer later in the process (plan 45)."""
    import ml_dtypes

    bf, f32, T, W = ml_dtypes.bfloat16, np.float32, 2048, 4
    args = {"qsa_front_scores_win": (np.zeros((T, 4 * 128), bf), np.zeros((W, NL, 128), bf)),
            "qsa_front_count_ks2": (np.zeros((2 * T, 512), f32), np.zeros((1, 1), np.int32)),
            "qsa_front_bias_lean_act": (np.zeros((T, NL), f32), np.zeros((T, 8), f32))}[name]
    mlir = _lower_mlir(getattr(PK, name), args, tmp_path)
    assert mlir.count("oob_is_err=true") > 0, name
    assert mlir.count("oob_is_err=false") == 0, (name, NL, mlir.count("oob_is_err=false"))
