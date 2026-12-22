"""Plan 104: K_PREP_V2 split between the two TP ranks of a kv_shard (`union_prep_pair_trim`), on the CPU.

Each rank runs K_PREP_V2's fast pass on its KV head's half of the windows (the T/2, W/2 shape) and packs the 16 rec
rows per tile K_PLAN_V2 reads on a fast-path tile, ucnt and the half's overflow mask; one TP all-gather; then every
rank merges its shard's two packets and re-runs the exact fallback for the groups either half flagged. These tests run
the real NKI kernels on both LNC2 programs (`_nki_cpu_verifier`) on 4 thread ranks (both shards) and check, bit for bit
against the full call: ucnt, every rec row K_PLAN_V2 reads, and K_PLAN_V2 + K_ATTN_V2's (o, m, l), clean, with a
Sort-2 overflow tile in each half, and with one in a single half (the partner re-runs a group its own fast pass never
flagged). The device proof is the start-up self-test (`prep_pair_self_test`).
"""

from __future__ import annotations

import types

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import config as eng_cfg
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as eng_prog
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import make_v2_cpu_kernels
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_prefill_v27 import ThreadGroup, _run_threads

if torch.get_num_threads() > 2:
    torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def _ks2_layout():
    prev = SH.KV_SHARDS
    SH.configure(2)
    try:
        yield
    finally:
        SH.configure(prev)


def test_prep_pair_active_engines():
    """The pair split applies to the V2.7 union back's engines with two KV heads per TP group; others keep the full
    K_PREP_V2."""
    pd = dict(prefill_varlen="window", kv_shards=2, tp=4,
              impls={"qsa_front": "chunk_v27", "qsa_back": "chunk_v27", "qsa_prefill_attn": "union_v27"})
    assert V2.prep_pair_active(types.SimpleNamespace(**pd))
    for change in (dict(prefill_varlen="off"), dict(kv_shards=1, tp=2), dict(tp=8),
                   dict(impls={"qsa_front": "chunk", "qsa_back": "chunk", "qsa_prefill_attn": "union_pd"})):
        assert not V2.prep_pair_active(types.SimpleNamespace(**{**pd, **change})), change


def _pair_case(overflow: bool, shard: int = 0):
    """T=512, W=4 windows of 128 rows (NTw_p 13: two 8-tile groups per window), NL 8192 (RT 48, K_OUT 5136)."""
    T, W, window, NL = 512, 4, 128, 8192
    LB, NBLK = NL // 8, 256
    lbt = torch.stack([(torch.arange(LB, dtype=torch.int32) * 3 + w * 11) % (NBLK - 1) + 1 for w in range(W)], dim=0)
    starts = [20002, 33002, 47002, 60002]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int32) for st in starts], dim=0)
    seq_end = torch.tensor([starts[0] + window, starts[1] + 100, starts[2] + window, starts[3] + 61],
                           dtype=torch.int32)
    lg_all = torch.arange(NL, dtype=torch.int32)
    gid_own = ((lg_all >> 3) << 4) | (shard * 8) | (lg_all & 7)
    gid_oth = ((lg_all >> 3) << 4) | ((1 - shard) * 8) | (lg_all & 7)
    sel = torch.full((T, 512), -1, dtype=torch.int32)
    for r in range(T):
        off = (r % 7) * 37 + (r // 10) * 5
        sel[r, :300] = gid_own[off:off + 300]
        sel[r, 300:400] = gid_oth[off:off + 100]
    if overflow:  # Sort-2 overflow (u10 ~ 2,300 > K2_FAST_V2): window 1 tile 0 (half 0), window 2 tile 3 (half 1)
        sites = {"half0": ((1, 0),), "half1": ((2, 3),)}.get(overflow, ((1, 0), (2, 3)))
        for w, tj in sites:
            r0 = w * window + tj * 10
            for r in range(10):
                sel[r0 + r, :320] = gid_own[r * 220:r * 220 + 320]
    sh = torch.tensor([[shard]], dtype=torch.int32)
    return dict(T=T, W=W, window=window, NL=NL, NBLK=NBLK, lbt=lbt, positions=positions, seq_end=seq_end, sel=sel,
                sh=sh, shard=shard)


def test_prep_pair_inputs_overflow_in_each_half():
    """The start-up self-test's inputs: clean tiles stay on the fast path; the overflow case overflows one tile per
    half (reference ucnt), every partial window masks its tail."""
    T, window, NL = 4096, 512, 16384
    W = T // window
    NTw_p = V2.v2_geometry(T, W)[2]
    for shard in (0, 1):
        for ov in (False, True):
            inp = V2.prep_pair_inputs(T, window, NL, shard, overflow=ov, n_blk=64)
            _, uc = V2.union_prep_v2_ref(inp["sel_gid"], inp["lbt"], inp["pos"].view(-1), inp["se"].view(-1), shard)
            u = uc.reshape(-1)
            if ov:
                assert int(u[1 * NTw_p]) > 2048 and int(u[(W - 2) * NTw_p + 3]) > 2048, (shard, u.max())
            else:
                assert int(u.max()) <= 2048, (shard, int(u.max()))
            assert float(u.float().mean()) > 500
            assert int(inp["lbt"].max()) < 64 and int(inp["lbt"].min()) >= 1
            assert int(inp["pos"].max()) < NL * 8


def test_e2e_tp4_v27_back_pair_bitwise():
    """The served V2.7 back (`prefill_back_v27`: q gather, union kernels, a2a merge + gate, o_proj) on 4 TP ranks
    after the real V2.7 front, at a pair shape (W = 4, union bucket C = 65,536, a partial window in each half): the
    pair split (the fast-pass packet over the TP all-gather + the exact fallback on both ranks) is bit for bit the
    back with the full K_PREP_V2."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27
    from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import make_v27_cpu_kernels

    T, window, C = 512, 128, 65536
    W, TP, S_SH = T // window, 4, 2
    assert V2.prep_pair_trim_ok(T, W) and C >= SH.UNION_PD_MIN_C
    LB = C // (Q.BLOCK_SIZE * S_SH)
    D_MODEL, D_HEAD = 2560, Q.HEAD_DIM
    g = torch.Generator().manual_seed(104104)
    lin = lambda o, i, s=1.0: (torch.randn(o, i, generator=g) * (s / i ** 0.5)).to(torch.bfloat16)
    ln = lambda n: (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)
    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * D_HEAD, D_MODEL), "k_proj": lin(Q.NUM_KV_HEADS * D_HEAD, D_MODEL),
        "v_proj": lin(Q.NUM_KV_HEADS * D_HEAD, D_MODEL), "o_proj": lin(D_MODEL, Q.NUM_HEADS * D_HEAD),
        "q_norm": ln(D_HEAD), "k_norm": ln(D_HEAD),
        "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D_MODEL, 2.0), "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    NBLK = W * LB + 16
    caches = []
    for _ in range(TP):
        c_ = {"k": (torch.randn(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, generator=g) * 0.2).to(torch.bfloat16),
              "v": (torch.randn(NBLK, Q.BLOCK_SIZE, 1, D_HEAD, generator=g) * 0.2).to(torch.bfloat16),
              "comp": (torch.randn(NBLK, Q.BLOCK_SIZE // Q.RATIO, 128, generator=g) * 0.2).to(torch.bfloat16),
              "raw": (torch.randn(NBLK, Q.BLOCK_SIZE, 128, generator=g) * 0.2).to(torch.bfloat16)}
        for t_ in c_.values():
            t_[0].zero_()
        caches.append(c_)
    bt = torch.stack([torch.arange(1 + w * LB, 1 + (w + 1) * LB, dtype=torch.int32) for w in range(W)], dim=0)
    starts, n_valids = [1000, 20002, 40002, 64000], [128, 100, 128, 61]
    positions = torch.cat([torch.arange(st, st + window, dtype=torch.int64) for st in starts], dim=0)
    seq_end = torch.tensor([st + n for st, n in zip(starts, n_valids)], dtype=torch.int64)
    x = (torch.randn(T, D_MODEL, generator=g) * 0.3).to(torch.bfloat16)
    rope_tab = Q.make_rope_table(C + window)
    rank_ws = [Q.shard_qsa_weights(w_full, r, TP) for r in range(TP)]
    kv_groups = [ThreadGroup(2), ThreadGroup(2)]
    tp_group = ThreadGroup(TP)
    kernels = make_v27_cpu_kernels()

    def run_rank(r: int):
        h, s = r // S_SH, r % S_SH
        sh, tr = torch.tensor([s], dtype=torch.int64), torch.tensor([r], dtype=torch.int64)
        ag_kv = lambda t: kv_groups[h].all_gather(s, t)
        ag_tp = lambda t: tp_group.all_gather(r, t)
        q, gate, sel_gid, valid = V27.prefill_front_v27(
            x, rank_ws[r], caches[r], rope_tab, positions, seq_end, bt, sh, ag=ag_kv, ag_tp=ag_tp, tp_rank=tr,
            window=window, kernels=kernels)
        kw = dict(ag=ag_kv, rs=lambda t: kv_groups[h].reduce_scatter(s, t), a2a=lambda t: kv_groups[h].all_to_all(s, t),
                  window=window, seq_end=seq_end, kernels=kernels)
        args = (q, gate, sel_gid, valid, caches[r], positions, bt, sh, rank_ws[r]["o_proj"])
        y_a = V27.prefill_back_v27(*args, **kw)
        y_t = V27.prefill_back_v27(*args, pair=(tr, ag_tp), **kw)
        return y_a, y_t

    outs = _run_threads(range(TP), run_rank, kv_groups + [tp_group])
    for r in range(TP):
        y_a, y_t = outs[r]
        assert V2.bits_equal(y_a, y_t), f"rank {r}: trim pair back differs"
        assert float(y_a.float().abs().max()) > 0


# --------------------------------------------------------------------------------------------- plan 104 trim
def test_prep_pair_trim_shapes():
    from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import load_v2_pair_nki_module

    assert V2.prep_pair_trim_ok(4096, 8) and V2.prep_pair_trim_ok(2048, 4) and V2.prep_pair_trim_ok(512, 4)
    assert not V2.prep_pair_trim_ok(4096, 2) and not V2.prep_pair_trim_ok(4096, 6) and not V2.prep_pair_trim_ok(512, 1)
    # the packet: 16 rows per tile (K2_FAST_V2 / 128) of the half's 208 tiles, then its ucnt row and its mask row
    NTPh = V2.v2_geometry(4096, 8)[3] // 2
    assert NTPh == 208 and V2.pair_pkt_rows(4096, 8, 16384) == 208 * 16 + 2
    V2P = load_v2_pair_nki_module()
    for nl in (2048, 8192, 16384, 32768):
        assert V2P.pair_pkt_geometry(NTPh, nl)[2] == V2.pair_pkt_rows(4096, 8, nl), nl
    for r in range(4):  # tp_rank = 2 * KV head + shard: half = KV head, slots = this shard's two TP all-gather slots
        h, slots = V2.pair_slots(torch.tensor([r]))
        assert h.dtype == torch.int32 and slots.dtype == torch.int32
        assert h.tolist() == [[r // 2]] and slots.tolist() == [[r % 2], [r % 2 + 2]], r


def _trim_prep_all(cases_by_shard: dict, kern):
    """union_prep_pair_trim as the 4 TP ranks run it (rank r: KV head r // 2, shard r % 2, its shard's inputs), the TP
    all-gather simulated with four threads."""
    g = ThreadGroup(4)

    def body(r):
        c = cases_by_shard[r % 2]
        tr = torch.tensor([r], dtype=torch.int64)
        return V2.union_prep_pair_trim(c["sel"], c["lbt"], c["positions"].view(-1, 1), c["seq_end"].view(-1, 1),
                                       c["sh"], tr, lambda x: g.all_gather(r, x), kernels=kern)

    return _run_threads(range(4), body, [g])


@pytest.mark.parametrize("ov", [(False, False), (True, True), ("half0", "half1")],
                         ids=["clean", "overflow", "single_half"])
def test_prep_pair_trim_bitwise_vs_full_cpu(ov):
    """Each shard its own selection (a slot mix-up between shards shows); single_half: shard 0's overflow tile in half 0
    only, shard 1's in half 1 only, so on each shard one rank re-runs a fallback group its own fast pass never saw."""
    kern = make_v2_cpu_kernels()
    cs = {s: _pair_case(ov[s], shard=s) for s in (0, 1)}
    T, W = cs[0]["T"], cs[0]["W"]
    NTw_p = V2.v2_geometry(T, W)[2]
    full = {}
    for s, c in cs.items():
        full[s] = kern["union_prep"](c["sel"], c["lbt"], c["positions"].view(T, 1), c["seq_end"].view(W, 1), c["sh"])
        u = full[s][1].reshape(-1)
        ov_h = [int((u[:2 * NTw_p] > 2048).sum()), int((u[2 * NTw_p:] > 2048).sum())]
        want = {False: [0, 0], True: [1, 1], "half0": [1, 0], "half1": [0, 1]}[ov[s]]
        assert ov_h == want, (s, ov_h)
    assert not torch.equal(full[0][1], full[1][1])  # the shards' tiles differ
    res = _trim_prep_all(cs, kern)
    for r in range(4):
        rec_f, uc_f = full[r % 2]
        rec_t, uc_t = res[r]
        assert rec_t.shape == rec_f.shape and uc_t.shape == uc_f.shape
        cmp = V2.compare_prep(rec_f, uc_f, rec_t, uc_t)
        assert cmp["uc_bad"] == 0 and cmp["rec_bad_rows"] == 0 and cmp["rec_rows"] > 0, (r, cmp)


def test_union_kernel_outputs_v2_trim_dispatch():
    """`pair=(tp_rank, gather)` reaches union_prep_fast (full inputs + the half) and union_prep_fb (the
    gathered packets + this shard's slots) at a trim shape, and keeps the full call elsewhere."""
    calls = {}

    def prep_out(sg, lb):
        T_, W_ = sg.shape[0], lb.shape[0]
        NTP = V2.v2_geometry(T_, W_)[3]
        RT = V2.v2_prep_geometry(T_, W_, lb.shape[1] * 8)[2]
        return torch.zeros(NTP * RT, 384, dtype=torch.int32), torch.ones(NTP, 1, dtype=torch.int32)

    def fake_prep(sg, lb, po, se, sh):
        calls.setdefault("full", []).append(tuple(sg.shape))
        return prep_out(sg, lb)

    def fake_fast(sg, lb, po, se, sh, h):
        calls.setdefault("fast", []).append((tuple(sg.shape), int(h.reshape(-1)[0])))
        return torch.full((5, 384), 10 * int(h.reshape(-1)[0]) + int(sh.reshape(-1)[0]), dtype=torch.int32)

    def fake_fb(sg, lb, po, se, sh, pkt_g, slots):
        calls.setdefault("fb", []).append((int(sh.reshape(-1)[0]), pkt_g[::5, 0].tolist(), slots.reshape(-1).tolist()))
        return prep_out(sg, lb)

    kern = {"union_prep": fake_prep, "union_prep_fast": fake_fast, "union_prep_fb": fake_fb,
            "union_plan": lambda rec, uc, pb: (rec, uc, pb, None),
            "union_attn": lambda *a: (torch.zeros(1), torch.zeros(1), torch.zeros(1))}
    T, W, Tw, NL = 512, 4, 128, 8192
    positions = torch.cat([torch.arange(w * 2000, w * 2000 + Tw) for w in range(W)])
    lbt = torch.ones(W, NL // 8, dtype=torch.int32)
    sel = torch.zeros(1, T, 512, dtype=torch.int32)
    q12 = torch.zeros(T, V2.HQ, V2.D, dtype=torch.bfloat16)
    pool = torch.zeros(1)
    g = ThreadGroup(4)

    def body(r):
        return V2.union_kernel_outputs_v2(q12, pool, pool, lbt, positions, None, sel, torch.tensor([r % 2]), W,
                                          kernels=kern, pair=(torch.tensor([r]), lambda x: g.all_gather(r, x)))

    _run_threads(range(4), body, [g])
    assert "full" not in calls, calls
    assert sorted(calls["fast"]) == [((T, 512), 0)] * 2 + [((T, 512), 1)] * 2, calls["fast"]
    # every rank gets the 4 packets in tp-rank order (KV head 10 h + shard) and its shard's slots [s, s + 2]
    assert sorted(calls["fb"]) == [(0, [0, 1, 10, 11], [0, 2])] * 2 + [(1, [0, 1, 10, 11], [1, 3])] * 2, calls["fb"]
    calls.clear()
    V2.union_kernel_outputs_v2(q12[:256], pool, pool, lbt[:2], positions[:256], None, sel[:, :256], torch.tensor([0]),
                               2, kernels=kern, pair=(torch.tensor([0]), None))  # W 2: not a trim shape
    assert calls == {"full": [(256, 512)]}, calls
    calls.clear()
    V2.union_kernel_outputs_v2(q12, pool, pool, lbt, positions, None, sel, torch.tensor([0]), W, kernels=kern)
    assert calls == {"full": [(T, 512)]}, calls  # no pair: the full call


def test_prep_pair_trim_self_test_tp4_cpu():
    """The engine's start-up self-test on 4 thread ranks (q gather over the KV head's
    ranks, the packets over the TP group), with the served union composition and the single-half overflow case: it
    passes on the real exchange and reports the mismatch when every slot holds the rank's own packet."""
    T, window, NL = 512, 128, 8192
    kern = make_v2_cpu_kernels()
    kv_g = [ThreadGroup(2), ThreadGroup(2)]  # KV head h: ranks 2h, 2h + 1 (member = shard)
    tp_g = ThreadGroup(4)
    cases = ("clean", "overflow", "ov_half0")

    def run(ranks, mutant: bool, cs):
        def body(r):
            h, s = r // 2, r % 2
            gx = (lambda x: torch.cat([x] * 4, 0)) if mutant else (lambda x: tp_g.all_gather(r, x))
            return V2.prep_pair_self_test("cpu", T, window, NL, s, r, gx, q_gather=lambda x: kv_g[h].all_gather(s, x),
                                          log=lambda m: None, strict=False, kernels=kern, cases=cs)

        return _run_threads(ranks, body, kv_g + [tp_g])

    good = run(range(4), False, cases)
    for r in range(4):
        rep = good[r]
        assert rep["mode"] == "trim" and rep["union_composition"], rep
        for case in cases:
            assert rep[case]["ok"] and rep[case]["union"]["ok"], (r, case, rep[case])
        assert rep["overflow"]["u_max"] > 2048 >= rep["clean"]["u_max"], rep
        assert rep["ov_half0"]["u_max"] > 2048, rep
    bad = run((0, 1), True, ("clean",))  # KV head 0's two ranks (the mutant needs no partner)
    for r in (0, 1):
        b = bad[r]["clean"]
        assert not b["ok"] and not b["union"]["ok"] and b["uc_bad"] > 0, (r, b)
    with pytest.raises(ValueError, match="not a pair shape"):
        V2.prep_pair_self_test("cpu", 256, 128, NL, 0, 0, None)  # W = 2


def test_program_wiring_prep_pair_trim(monkeypatch):
    """The V2.7 back stage's `pair` on the 200M prefill kernel set: (tp_rank, the TP all-gather), no own group."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import PD_PREFILL_200M_IMPLS

    imp_v27 = dict(eng_cfg.PD_PREFILL_IMPLS, **dict(PD_PREFILL_200M_IMPLS))
    ecfg = eng_cfg.EngineConfig(
        layers=(3,), world=16, tp=4, ep=16, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", kv_shards=2,
        prefill_varlen="window", prefill_window=512, prefill_buckets=(4096,),
        context_buckets=(2048, 16384, 65536, 131072, 262144),
        impls=imp_v27, granularity="layer", union_pad_rows=True,  # the 200M prefill pools' pad-row mask
    )
    cfg = types.SimpleNamespace(hidden_size=2560, hc_count=4, rms_norm_eps=1e-6)
    dummy_w = {"layers": {3: {"kind": "qsa"}}}
    seen = []

    def fake_back(*a, **kw):
        seen.append(kw.get("pair"))
        return torch.zeros(1)

    monkeypatch.setattr(eng_prog.qsa_v27, "prefill_back_v27", fake_back)

    class _Env(dict):
        def __missing__(self, k):
            return k

    assert V2.prep_pair_active(ecfg)
    st = eng_prog.build_stages(ecfg, cfg, dummy_w, "prefill")
    back = next(s for s in st if s.name == "L3.qsa_back")
    env = _Env({"w.L3.qsa": {"o_proj": torch.zeros(1)}, "tp_rank": torch.tensor([3])})
    back.fn(env)
    assert "tp_rank" in back.reads and "seq_end" in back.reads
    pair = seen[-1]
    assert len(pair) == 2 and pair[0] is env["tp_rank"] and pair[1] is eng_prog._ag_tp, pair
