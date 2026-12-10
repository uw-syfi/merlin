"""Issue 127 (issue 19 option A, TP16 x DP2): the single-chip TP16 / CP16 kernel pack, on the NKI CPU simulator.

(a) KDA decode at Hl 4 (Hp 2 heads per program; synthetic shards): stage B's `recurrence_b` with the o selector SELD
    on NC = 64 partitions (it was allocated on 128 and the o_acc matmul's contraction mismatched URB's 64 rows) and the
    plan 7 C gate copies spread over Hp x B (4 conv halves at B 32): the copy path against the compiled-torch stand-in
    from the kernel's own yin (the fused decode suite's `tight` bound), stage A bitwise the copy path, ip_q and the
    GR32 probe arm (`kda_decode_fused_tkg_ip_q_gr32`, 32-row groups on 128 partitions) within `DECODE_IN_PLACE_TOL` of
    stage A over two chained steps, the MTP quad chain (ip_q and GR32) against four sequential ip_q steps, and the
    resident SBUF of every traced stage B call equal to `sbuf_plan(..., gr=)`; B 8 / 16 / 32;
(b) KDA prefill (`kda_prefill_tkg2`, impl "nki") at Hl 4, T 1024 / 2048 / 4096 against the compiled-torch stand-in and
    the fp32 reference (the bounds of test_kda_prefill_tkg2);
(c) the CP select kernels at B 32, cp 16 (`dsa.CP_SELECT_B32` "kernel": one launch of 16 rows per program; "split":
    2 x 16-row launches), Pl 1024 .. 16384 (C 64k .. 1M; C 32k is Pl 512: every visible pool, the torch path): the
    local select + compaction and the merge bitwise equal to their torch contracts (`cp_local_select_ref`,
    `cp_merge_select_ref`) on random scores, few-level exact ties straddling the 512th, +-0.0, rows with 0 / 511 /
    512 / 513 / all visible pools on all 16 ranks; the route (`cp_select_uses_kernel`) unchanged at B <= 16 and with
    the flag off;
(d) DSA at Hl 4: the decode attention kernel with the statistics (`dsa_decode_tkg_lse`) at B 32 against the fp32
    token-set reference (o and the log-sum-exp), and the row-packed union prefill kernel (`dsa_prefill_attn_union_t`)
    at Hl 4 bit for bit the union kernel and within 4e-3 of the fp32 reference.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_tp16_kernels.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402

HL = 4  # TP16: 64 / 16 heads per rank, Hp = 2 per LNC2 program
NCH = 4  # MTP k = 3 verify chains


def _rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _bits_equal(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.contiguous().view(torch.uint8).equal(
        b.contiguous().view(torch.uint8))


# --------------------------------------------------------------------------------------------- (a) KDA decode, Hl 4

needs_kda = pytest.mark.skipif(K._FUSED_K_IP is None, reason="nki / libtorch_neuronx_lite not importable")


def _shard(saturate=False):
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import synthetic_shard

    w = synthetic_shard(Hl=HL, saturate=saturate)
    w.update(K.decode_layouts(w))
    return w


def _decode_inputs(B: int, S: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 4096, generator=g).to(torch.bfloat16)
    conv = (torch.randn(S, 3, 3 * HL * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm = torch.randn(S, HL, 128, 128, generator=g) * 0.05
    slots = (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)
    return x, conv, ssm, slots


@needs_kda
@pytest.mark.parametrize("B", [8, 16, 32])
def test_hl4_copy_path_against_compiled_torch(B):
    from merlin.serving.glm5_flash.neuron.tests import test_kda_decode_fused_nki as TT

    w = _shard()
    x, conv, ssm, slots = _decode_inputs(B, B + 3, seed=B)
    _, _, score, d = TT.fused_vs_reference(x, w, conv, ssm, slots)
    assert TT.tight(d), d


@needs_kda
@pytest.mark.parametrize("B", [8, 16, 32])
@pytest.mark.parametrize("arm", ["ip_q", "ip_q_gr32"])
def test_hl4_stage_b_within_tolerance_of_stage_a(B, arm):
    """Two chained steps on the same pools: stage A (`retained="a"`) bitwise the copy path (`kda_decode` + the pool
    writes); ip_q / GR32 (stage B's batched heads) with the conv pool and yin bitwise stage A's, the state and the
    partial within DECODE_IN_PLACE_TOL, the slots outside the batch unchanged, the state changed."""
    w = _shard()
    S = B + 3
    x0, cp, sp, sl = _decode_inputs(B, S, seed=40 + B)
    x1 = _decode_inputs(B, S, seed=50 + B)[0]
    rest = [s for s in range(S) if s not in set(sl.tolist())]
    cc, sc, ca, sa, cb, sb = cp.clone(), sp.clone(), cp.clone(), sp.clone(), cp.clone(), sp.clone()
    tol = K.DECODE_IN_PLACE_TOL
    with torch.no_grad():
        for step, x in enumerate((x0, x1)):
            p, c2, s2, yin = K.kda_decode(x, w, cc, sc, sl, with_yin=True)
            cc[sl.long()], sc[sl.long()] = c2, s2
            pa, ya = K.kda_decode_in_place(x, w, ca, sa, sl, with_yin=True, retained="a")
            assert _bits_equal(pa, p) and _bits_equal(ya, yin) and _bits_equal(ca, cc) and _bits_equal(sa, sc), step
            part, yq, yinx = K.ip_kernel(arm)[K.DECODE_PROGS](*K.decode_fused_args(x, w, cb, sb, sl))
            pb = K.sum_parts(part)
            d = dict(step=step, conv=_bits_equal(cb, ca), yin=_bits_equal(torch.cat([yq, yinx], 1), ya),
                     ssm=_rel(sb, sa), part=_rel(pb, pa), untouched=_bits_equal(cb[rest], cp[rest])
                     and _bits_equal(sb[rest], sp[rest]), changed=not _bits_equal(sb[sl.long()], sp[sl.long()]))
            assert d["conv"] and d["yin"] and d["untouched"] and d["changed"], d
            assert d["ssm"] <= tol["ssm"] and d["part"] <= tol["partial"], d


@needs_kda
@pytest.mark.parametrize("B", [8, 16, 32])
@pytest.mark.parametrize("gr32", [False, True])
def test_hl4_quad_equals_four_sequential_steps(B, gr32, monkeypatch):
    """The MTP k = 3 verify chain kernel (`kda_decode_in_place_chain(n=4)`: ip_q_quad, or the GR32 arm) against four
    sequential served ip_q steps on working copies of the input slots (`test_kda_quad`'s check): each row's partial
    and post-row state within 1e-5 rel, the conv snapshots bitwise, the input slots and every other slot unchanged."""
    if gr32:
        monkeypatch.setattr(K, "_FUSED_K_IP_QUAD", K._make_fused_decode_kernel_ip_p20(
            "kda_decode_fused_tkg_ip_q_quad_gr32"))
    monkeypatch.setattr(K, "CHAIN_SMALL_B", 0)
    w = _shard()
    n = B // NCH
    S = (NCH + 1) * n + 2
    x, cp, sp, _ = _decode_inputs(B, S, seed=170 + B)
    ins = [1 + (NCH + 1) * i for i in range(n)]
    outs = [ins[i] + 1 + r for i in range(n) for r in range(NCH)]
    sl = torch.tensor([ins[b // NCH] for b in range(B)], dtype=torch.int32)
    so = torch.tensor(outs, dtype=torch.int32)
    with torch.no_grad():
        cc, sc = cp.clone(), sp.clone()
        p_q = K.kda_decode_in_place_chain(x, w, cc, sc, sl, so, NCH)
        cr, sr = cp.clone(), sp.clone()
        work = torch.tensor([ins[i] + NCH for i in range(n)], dtype=torch.int32)
        cr[work.long()], sr[work.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
        ps, snaps = [], []
        for r in range(NCH):
            ps.append(K.kda_decode_in_place(x[r::NCH].contiguous(), w, cr, sr, work))
            snaps.append((cr[work.long()].clone(), sr[work.long()].clone()))
    d = {}
    for r in range(NCH):
        o = torch.tensor(outs[r::NCH]).long()
        d[f"part{r}"] = _rel(p_q[r::NCH], ps[r])
        d[f"ssm{r}"] = _rel(sc[o], snaps[r][1])
        d[f"conv{r}"] = _bits_equal(cc[o], snaps[r][0])
    ins_t = torch.tensor(ins)
    d["inputs_kept"] = _bits_equal(cc[ins_t], cp[ins_t]) and _bits_equal(sc[ins_t], sp[ins_t])
    rest = [s for s in range(S) if s not in set(outs)]
    d["rest_kept"] = _bits_equal(cc[rest], cp[rest]) and _bits_equal(sc[rest], sp[rest])
    assert max(d[f"{k}{r}"] for k in ("part", "ssm") for r in range(NCH)) <= 1e-5, d
    assert all(d[f"conv{r}"] for r in range(NCH)) and d["inputs_kept"] and d["rest_kept"], d


@needs_kda
@pytest.mark.parametrize("B", [8, 16, 32])
@pytest.mark.parametrize("arm,gr", [("ip_q", 16), ("ip_q_gr32", 32)])
def test_hl4_resident_sbuf(B, arm, gr):
    """Every SBUF allocation of a traced Hl 4 stage B call equals `sbuf_plan(B, Hl=4, stage="B", q="TCG", gr=gr)`."""
    import nki.language as nl

    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    allocs = []
    real = nl.ndarray

    def spy(shape, dtype=None, buffer=None, **kw):
        t = real(shape, dtype=dtype, buffer=buffer, **kw)
        if "sbuf" in str(buffer):
            n = 1
            for s in shape[1:]:
                n *= int(s)
            allocs.append(n * {"float32": 4, "int32": 4, "bfloat16": 2}[str(t.dtype).split(".")[-1]])
        return t

    w = _shard()
    x, conv, ssm, slots = _decode_inputs(B, B + 3, seed=7)
    args = K.decode_fused_args(x, w, conv, ssm, slots)
    try:
        nl.ndarray = spy
        K.ip_kernel(arm)[K.DECODE_PROGS](*args)
    finally:
        nl.ndarray = real
    plan = sum(KF.sbuf_plan(B, Hl=HL, stage="B", q="TCG", gr=gr).values())
    assert sum(allocs) / 2 == plan, (sum(allocs) / 2, plan)


def test_gr32_needs_two_heads_per_program():
    """GR32 packs 2 x 32 rows per head: only Hp <= 2 fits 128 partitions (the kernel asserts it at TP8's Hp 4)."""
    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF

    assert 2 * KF.GR32 * (HL // 2) == 128 and 2 * KF.GR * 4 == 128
    plan16, plan32 = (sum(KF.sbuf_plan(32, Hl=HL, stage="B", q="TCG", gr=g).values()) for g in (KF.GR, KF.GR32))
    assert plan32 > plan16  # SELD (gr x NC fp32) grows 4x; MS / KC / WC are the same bytes at B 32


# --------------------------------------------------------------------------------------------- (b) KDA prefill, Hl 4


@pytest.mark.parametrize("T,nv", [(1024, 1000), (2048, 1500), (4096, 3096)])
def test_hl4_prefill_tkg2_against_references(T, nv):
    from merlin.serving.glm5_flash.neuron.tests import test_kda_prefill_nki as TP
    from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import compiled_torch_prefill

    if K._FUSED_K_IP is None:
        pytest.skip("nki not importable")
    w = TP.synthetic_shard(Hl=HL, saturate=False)
    g = torch.Generator().manual_seed(T)
    x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16)
    conv, ssm = TP.state(HL, 3)
    n = torch.tensor(nv, dtype=torch.int32)
    o, c, s = K.kda_prefill(x, w, conv, ssm, n, impl="nki")
    ot, ct, st = compiled_torch_prefill(x, w, conv, ssm, n)
    orf, crf, srf = K.kda_prefill_reference(x, w, conv, ssm, n)
    e = dict(out_vs_ct=_rel(o[:nv], ot[:nv]), ssm_vs_ct=_rel(s, st), out_vs_fp32=_rel(o[:nv], orf[:nv]),
             ssm_vs_fp32=_rel(s, srf), conv_vs_fp32=_rel(c.float(), crf))
    assert e["out_vs_ct"] <= 1e-3 and e["ssm_vs_ct"] <= 1e-5 and torch.equal(c, ct), e
    assert e["out_vs_fp32"] <= TP.TOL and e["ssm_vs_fp32"] <= TP.TOL and e["conv_vs_fp32"] <= TP.TOL_CONV, e
    assert bool(o.isfinite().all() and s.isfinite().all())


# --------------------------------------------------------------------------------------------- (c) CP select, B 32

needs_sel = pytest.mark.skipif(dsa._CP_SELECT is None, reason="nki / libtorch_neuronx_lite not importable")
CP, B32, TOPK = 16, 32, 512


def _sel_tests():
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_select_nki as T

    return T


def _local_case(Pl: int, kind: str, seed: int):
    T = _sel_tests()
    g = torch.Generator().manual_seed(seed)
    if kind == "randn":
        sc = torch.randn(B32, Pl, generator=g) * 3.0
    elif kind == "ties":  # few levels: thousands of exact ties straddling the 512th
        sc = torch.randint(0, 3, (B32, Pl), generator=g).float() * 0.5 - 0.5
    else:  # +-0.0 and a negative k-th value
        sc = -torch.randn(B32, Pl, generator=g).abs()
        sc[:, ::3] = -0.0
        sc[:, 1::3] = 0.0
    ranks = [(b * 3) % CP for b in range(B32)]  # every rank
    nl_ = [Pl, 511, 512, 513, 0, Pl - 7, 600, 1, Pl // 2, 777, Pl, 3 * Pl // 4]
    nlocs = [min(nl_[b % len(nl_)], Pl) for b in range(B32)]
    nvis = [T._nvis_for_local(n, r, CP) for n, r in zip(nlocs, ranks)]
    return sc, T._rows(nvis, ranks, CP)


@needs_sel
@pytest.mark.parametrize("mode", ["kernel", "split"])
@pytest.mark.parametrize("Pl,kind", [(1024, "randn"), (4096, "ties"), (8192, "zeros"), (16384, "randn"),
                                     (16384, "ties")])
def test_local_select_b32_cp16(mode, Pl, kind, monkeypatch):
    monkeypatch.setattr(dsa, "CP_SELECT_B32", mode)
    assert dsa.cp_select_uses_kernel(B32, Pl, CP)
    sc, (base_r, start) = _local_case(Pl, kind, seed=Pl + len(kind))
    sel, pick = dsa._cp_select_call(0, sc, base_r, start, cp=CP, debug=1)
    e_sel, e_pick = dsa.cp_local_select_ref(sc, base_r, start, CP, debug=1)
    assert _bits_equal(sel, e_sel) and _bits_equal(pick, e_pick), [
        (b, int((pick[b] != e_pick[b]).sum()), int((sel[b] != e_sel[b]).sum())) for b in range(B32)]
    assert int(pick.sum(1).max()) <= TOPK


@needs_sel
@pytest.mark.parametrize("mode", ["kernel", "split"])
@pytest.mark.parametrize("Pl,kind", [(1024, "randn"), (2048, "ties"), (16384, "zeros")])
def test_merge_select_b32_cp16(mode, Pl, kind, monkeypatch):
    """Candidates from the reference local select of all 16 ranks of a global score row (exact ties across ranks,
    +-0.0; rows with < 512, exactly 512, 513 valid candidates and none): keep and keep_all bitwise the reference for
    rows on every rank; the composition equals `select_pools` of the whole row."""
    T = _sel_tests()
    monkeypatch.setattr(dsa, "CP_SELECT_B32", mode)
    g = torch.Generator().manual_seed(Pl + 3)
    P = CP * Pl
    if kind == "randn":
        sc = torch.randn(B32, P, generator=g)
    elif kind == "ties":
        sc = torch.randint(0, 3, (B32, P), generator=g).float() * 0.25
    else:
        sc = torch.randn(B32, P, generator=g)
        sc[:, ::5] = -0.0
        sc[:, 1::5] = 0.0
    nv_ = [P, 512, 511, 513, 0, P - 3, 2000, 700, 9000, 5, P, 1234, 515, 4096, 3000, P // 2]
    nvis = [min(nv_[b % len(nv_)], P) for b in range(B32)]
    cands = T._candidates(sc, nvis, CP)
    flat = cands.reshape(-1).contiguous()
    for r in (0, 7):
        base_r = T._base_r((torch.arange(B32) + r) % CP, CP)
        keep, kall = dsa._cp_select_call(1, flat, base_r, cp=CP, debug=1)
        e_keep, e_all = dsa.cp_merge_select_ref(flat, base_r, CP, debug=1)
        assert _bits_equal(kall, e_all), (r, [int((kall[b] != e_all[b]).sum()) for b in range(B32)])
        assert _bits_equal(keep, e_keep), r
    ref = dsa.select_pools(sc.view(B32, 1, P), torch.tensor(nvis, dtype=torch.int32).view(B32, 1) * 4 - 1)[:, 0]
    gj = cands[:, :, 1].permute(1, 0, 2).reshape(B32, -1)
    for b in range(B32):
        got = torch.zeros(P, dtype=torch.bool)
        got[gj[b][e_all[b] > 0].long()] = True
        assert torch.equal(got, ref[b]), b


def test_cp_select_b32_route(monkeypatch):
    """Off by default (B > 16 runs the torch functions, as before); B <= 16 routes unchanged in every mode; "kernel"
    up to Pl 16384 (the local kernel's SBUF bound), "split" up to CP_SELECT_MAX_POOLS; odd B > 16 never."""
    def route(B, Pl, cp):
        return dsa.cp_select_uses_kernel(B, Pl, cp, select="nki")

    assert dsa.CP_SELECT_B32 == os.environ.get("GLM_DSA_CP_SELECT_B32", "0")
    small = [(B, Pl, cp) for B in (1, 3, 8, 9, 16) for Pl in (512, 1024, 16384, 32768) for cp in (8, 16)]
    monkeypatch.setattr(dsa, "CP_SELECT_B32", "0")
    base = [route(*a) for a in small]
    assert not route(32, 16384, 16) and not route(32, 1024, 8)
    for mode in ("kernel", "split"):
        monkeypatch.setattr(dsa, "CP_SELECT_B32", mode)
        assert [route(*a) for a in small] == base
        assert route(32, 16384, 16) and route(32, 1024, 16) and route(18, 4096, 16)
        assert not route(32, 512, 16) and not route(31, 4096, 16) and not route(34, 4096, 16)
        assert route(32, 32768, 8) == (mode == "split")


# --------------------------------------------------------------------------------------------- (d) DSA at Hl 4


@pytest.mark.skipif(dsa._DECODE_ATTN is None, reason="nki / libtorch_neuronx_lite not importable")
def test_hl4_decode_lse_b32():
    """`dsa_decode_tkg_lse` (the CP decode's attention entry, here on the rank's own Hl = 4 heads) at B 32: o_lat
    and the log-sum-exp over the exact token set within 5e-3 / 1e-4 of the fp32 reference."""
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_decode_nki as TD

    B, S, C = 32, 17, 9216
    g = torch.Generator().manual_seed(127)
    q_lat_8, lat, slots, pos, m = TD.decode_case(B, S, C, C, 127, extra_pos=(0, 1, 2, 3, 2046, 2047, 9215))
    q_lat = (torch.randn(B, HL, dsa.KV_LORA, generator=g) * 0.06).to(torch.bfloat16)
    sel, _ = dsa.compact_pools(m)
    o, st = dsa.decode_attn_lse(dsa.decode_kernel_args(q_lat, lat, slots, sel, pos))
    ref = TD.token_set_reference(q_lat, lat, slots, m, pos)
    assert o.shape == (B, HL, dsa.KV_LORA) and _rel(o.float(), ref) <= 5e-3
    st = st.view(2, B, HL)
    lse = torch.log(st[1]) - st[0]
    lse_ref = torch.empty(B, HL)
    for b in range(B):
        s, p = int(slots[b]), int(pos[b])
        pools = m[b].nonzero().flatten().tolist()
        toks = [4 * j + i for j in pools for i in range(4)] + list(range((p + 1) // 4 * 4, p + 1))
        lse_ref[b] = torch.logsumexp(q_lat[b].float() @ lat[s, toks].float().t(), -1)
    assert float((lse - lse_ref).abs().max()) <= 1e-4 * float(lse_ref.abs().max()) + 1e-4


@pytest.mark.parametrize("T,C,start,row_tp", [(256, 8192, 6016, 1), (512, 8192, 6001, 2)])
def test_hl4_prefill_union_t(T, C, start, row_tp):
    """The row-packed union prefill kernel at Hl 4: bit for bit the PR #67 union kernel on the same keys / mask, and
    within 4e-3 of the fp32 reference."""
    pytest.importorskip("nki")
    from merlin.serving.glm5_flash.neuron.ops.dsa_prefill_long_nki import (dsa_prefill_attn_union,
                                                                            dsa_prefill_attn_union_t)
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_arena as TA

    sel, selg, pos = TA._union_inputs(T, C, start, seed=T + start, row_tp=row_tp)
    base, ntok = 2048, 2048 + C + 2048
    q, lat, _, _ = TA._kernel_inputs(T, C, start, base, ntok, Hl=HL, seed=T)
    bs = torch.tensor([base], dtype=torch.int32)
    lat_sb = lat.view(ntok // dsa.ARENA_PAGE, dsa.ARENA_PAGE * 512)
    ids_t, mc, aux, trips = dsa.arena_union_prep(selg, pos, bs, C, row_tp)
    o_u = TA._np_kernel(dsa_prefill_attn_union, lse=False)(q, lat_sb, mc, aux, trips, ids_t, n_sb=C // 2048,
                                                           row_tp=row_tp)
    sel_p, ids2, mid2, aux2, trips2 = dsa.arena_union_prep_t(dsa.pack_rows_t(selg), pos, bs, C, row_tp)
    o_t = TA._np_kernel(dsa_prefill_attn_union_t, lse=False)(q, lat_sb, sel_p, aux2, trips2, ids2, mid2,
                                                             n_sb=C // 2048, row_tp=row_tp)
    assert o_t.shape == (T, HL, 512) and torch.equal(o_t, o_u)
    assert _rel(o_t.float(), TA._reference(q, lat, sel, pos, base, C)) <= 4e-3
