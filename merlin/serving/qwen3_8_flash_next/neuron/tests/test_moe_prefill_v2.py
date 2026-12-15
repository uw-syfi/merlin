"""Comprehensive CPU tests for Track 2C Clean-Slate Prefill MoE V2
(`ops/moe_prefill_v2_nki.py`, `ops/moe_prep_v2_nki.py`, `ops/moe_prefill_v2.py`, and engine hooks).

Covers:
  1. Single-AG packed FP8+route packet (`pack_x8_routes_ref` / `unpack_x8_routes_ref`): zero BF16 NaN/Inf
     bit patterns, bit-exact E4M3 + scale A + int32 IDs, weight max abs error < 2e-5 (< TOL_W).
  2. Exact kernel loop replay (`_replay_v2`) of M2 / S1 / HotRes / Zero / Phase-2 across 18+ routing regimes
     (uniform, skew, hot, all, none, padded, sparse1/3, Zipfian, real j148 layers, odd/even bucket counts,
     world=1 and world=16): verifies every (t, e) computed exactly once, every out row written once by one
     program, in-bounds junk/stage indices, and 100% identical LNC2 trip counts across Core 0 & Core 1.
  3. Bitwise equality between host builder `v2_tables` and K2_v2 emulation `prep_v2_tables_ref` (both packed
     and rec modes, with moe_live dead tails).
  4. End-to-end numerical replay through partition-major `v2_pc_forms` and unified BF16 `buf` against
     `routed_v2_reference`, `es_dr`'s `routed_pc_reference`, and checkpoint FP32 `routed_fp8_reference`.
  5. DMA byte & compute block savings verification against `esplit` on skewed/hot/real j148 routing.
  6. Static AST & source safety audit enforcing Neuron SDK 2.33 guardrails (B01-B15: zero oob_mode.skip,
     zero nc_n_gather, zero nl.power, <= 8 PSUM banks, distinct qualnames + SRC_TAG, Plan 62 core_barriers).
  7. Engine integration: `FLASHNEXT_PREFILL_MOE=v2` opt-in switch (default untouched), `fused_device_weights`
     v2 partition-major layout roundtrip, `program.py` single-AG / single-RS region graph (strictly B05 / j298
     safe), and 8-rank multi-threaded world-block execution.
  8. Optional NKI simulator + neuronx-cc lowering + BIRSim tests (auto-skipped on CPU-only host without nki).
"""

from __future__ import annotations

import ast
import gzip
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import config as CFG_MOD
from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as PG
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as V2
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_prefill_seq_parallel import Group

NPROG = 2
PMAX = 128
OPS_DIR = Path(__file__).resolve().parents[1] / "ops"
J148_PATH = Path(__file__).resolve().parents[1] / "bench" / "probe_pd" / "routes_j148_real_u16.bin.gz"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _edge_rows(T: int, H: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g)
    x[1] = 0.0
    x[2] *= 1e-30
    x[3] *= 3e4
    x[4, 7] = 900.0
    x[5] = torch.where(torch.rand(H, generator=g) < 0.5, 1e-3, -2.0)
    return x.bfloat16()


def _zipf_routing(T: int, EL: int, es: int, alpha: float = 1.05, seed: int = 11):
    rng = np.random.default_rng(seed)
    p = 1.0 / (np.arange(1, M.N_EXPERTS + 1) ** alpha)
    p /= p.sum()
    scores = np.log(p)[None, :] - np.log(-np.log(rng.uniform(1e-9, 1.0, size=(T, M.N_EXPERTS))))
    ids = torch.from_numpy(np.argpartition(-scores, M.TOP_K, axis=1)[:, :M.TOP_K].astype(np.int64))
    g = torch.Generator().manual_seed(seed + 1)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), dim=-1)
    return tw, ids


def _j148_routing(layer: int, T: int = 8192):
    with gzip.open(J148_PATH, "rb") as f:
        arr = np.frombuffer(f.read(), dtype=np.uint16).reshape(48, 416, 10)
    reps = (T + 415) // 416
    ids = torch.from_numpy(np.tile(arr[layer], (reps, 1))[:T].astype(np.int64))
    g = torch.Generator().manual_seed(100 + layer)
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g), dim=-1)
    return tw, ids


def _custom_bucket_routing(T: int, EL: int, counts: list[int], es: int = 0):
    """Build synthetic local routing giving exact per-expert token counts (tests odd/even M2, S1, HotRes edge cases)."""
    assert len(counts) == EL and all(0 <= c <= T for c in counts)
    aff = torch.zeros(T, EL, dtype=torch.float32)
    g = torch.Generator().manual_seed(sum(counts) + 17)
    for e, c in enumerate(counts):
        if c == 0:
            continue
        rows = torch.randperm(T, generator=g)[:c]
        aff[rows, e] = torch.rand(c, generator=g) * 0.4 + 0.05
    # Cap at TOP_K per token
    nloc = (aff != 0).sum(1)
    assert int(nloc.max()) <= M.TOP_K, "counts produced > TOP_K local experts on a token"
    return aff


# ==================================================================================================== 1. Packed packet
def test_pack_x8_routes_roundtrip_and_no_nan():
    """Single-AG packet [T, 1328] BF16: bit-exact E4M3 + A + int32 ids, weight error < 2e-5, ZERO NaN/Inf patterns."""
    T, H = 512, M.HIDDEN
    x = _edge_rows(T, H, seed=13)
    g = torch.Generator().manual_seed(19)
    tid = torch.stack([torch.randperm(M.N_EXPERTS, generator=g)[:M.TOP_K] for _ in range(T)])
    tid[0, 0] = 0
    tid[0, 1] = 255
    tid[0, 2] = 256
    tid[0, 3] = 511
    tw = torch.softmax(torch.randn(T, M.TOP_K, generator=g) * 2.0, dim=-1)
    tw[1] = 0.0

    pkt = V2.pack_x8_routes_ref(x, tw, tid)
    assert pkt.dtype == torch.bfloat16
    assert tuple(pkt.shape) == (T, V2.pkt_cols(H)) == (T, 1328)
    assert pkt.shape[1] * 2 % 32 == 0  # 32-byte aligned rows

    # ZERO BF16 NaN / Inf bit patterns in ANY column of the entire packet!
    bits = pkt.view(torch.int16).int() & 0xFFFF
    assert not bool(((bits & 0x7F80) == 0x7F80).any()), "BF16 NaN/Inf pattern found in packed dispatch tensor!"

    q, A, ids_out, w_out = V2.unpack_x8_routes_ref(pkt, H)
    q_ref, A_ref = P.x8_decode(P.x8_payload_ref(x), H)
    assert torch.equal(q, q_ref)
    assert torch.equal(A, A_ref)
    assert torch.equal(ids_out, tid)
    w_err = float((w_out - tw).abs().max())
    assert w_err < 2e-5, f"weight unpack error {w_err} too large"
    assert bool((w_out[1] == 0.0).all())


# ==================================================================================================== 2. Exact replay
def _replay_v2(tabs: dict, aff: torch.Tensor, world: int = 1):
    """Exact lockstep replay of moe_prefill_v2_nki._prefill_v2 over both LNC2 programs."""
    T, EL = aff.shape
    m = aff != 0
    nloc = m.sum(1)
    multi = nloc >= 2
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn
    cpos = torch.cumsum(m.long(), 1) - m.long()

    NMB = tabs["sdim"].shape[1]
    L = V2.v2_layout(T, EL, world, NMB)
    TT, STAGE_BASE, ZR, KX = L["TT"], L["STAGE_BASE"], L["ZR"], L["K"]
    MAX_M2, MAX_S1, MAX_HOT, MAX_BLK = L["MAX_M2"], L["MAX_S1"], L["MAX_HOT"], L["MAX_BLK"]
    B_M2, B_S1 = L["B_M2"], L["B_S1"]
    NZR, NG, NMTG = L["NZR"], L["NG"], L["NMTG"]

    jr = E.junk_rows(T, world)
    orow = E.out_rows(torch.arange(T), T, world)
    orow_inv = {int(v): t for t, v in enumerate(orow.tolist())}

    m2_e, s1_e, hot_meta, blk = tabs["m2_e"], tabs["s1_e"], tabs["hot_meta"], tabs["blk"]
    tt, zt, mt, cnt = tabs["tt"], tabs["zt"], tabs["mt"], tabs["cnt"]
    assert tuple(m2_e.shape) == (NPROG * MAX_M2, 1)
    assert tuple(s1_e.shape) == (NPROG * MAX_S1, 1)
    assert tuple(hot_meta.shape) == (MAX_HOT, 3)
    assert tuple(blk.shape) == (NPROG * MAX_BLK, PMAX, 2)
    assert tuple(tt.shape) == (TT + NPROG * PMAX + 1, 2)
    assert tuple(zt.shape) == (NPROG * NZR, PMAX)
    assert tuple(mt.shape) == (NPROG * NG * NMTG, PMAX, 2)
    assert tuple(cnt.shape) == (1, V2.CNT_FIXED + KX)
    assert int(cnt[0, 13]) == int(mn.sum())
    assert hot_meta.eq(0).all() and cnt[0, 8:12].eq(0).all()

    # Tail rows of tt
    for p in range(NPROG):
        assert tt[TT + p * PMAX:TT + (p + 1) * PMAX, 0].eq(0).all()
        assert torch.equal(tt[TT + p * PMAX:TT + (p + 1) * PMAX, 1], jr[p].to(torch.int32))
    assert tt[TT + NPROG * PMAX].tolist() == [ZR, 0]

    seen = {}
    out_w = {}
    trip_trace = [[], []]  # verify identical sequence of loop trips on Core 0 and Core 1
    jr_l = jr.tolist()
    jr_sets = [set(jr_l[p]) for p in range(NPROG)]
    jr_all = jr_sets[0] | jr_sets[1]
    tt_f32 = tt[:, 0].view(torch.float32).tolist()
    tt_i0 = tt[:, 0].tolist()
    tt_i1 = tt[:, 1].tolist()
    blk_l = blk.tolist()
    m2_e_l = m2_e[:, 0].tolist()
    s1_e_l = s1_e[:, 0].tolist()
    hot_l = hot_meta.tolist()
    zt_l = zt.tolist()
    mt_l = mt.tolist()
    cnt_l = cnt[0].tolist()
    aff_l = aff.tolist()
    nloc_l = nloc.tolist()
    orow_l = orow.tolist()
    moff_l = moff.tolist()
    cpos_l = cpos.tolist()

    def write_buf_out(r: int, p: int, what):
        if r in jr_sets[p]:
            return
        assert r not in jr_all, f"Core {p} wrote into other core's junk row {r}!"
        assert r in orow_inv, f"out write to invalid row {r}"
        out_w.setdefault(orow_inv[r], set()).add((p, what))

    def exec_block(p: int, e: int, blk_row: int):
        assert 0 <= e < EL and 0 <= blk_row < NPROG * MAX_BLK
        b_row = blk_l[blk_row]
        jrp = jr_l[p]
        for q in range(PMAX):
            xr, tr = b_row[q]
            assert 0 <= tr <= TT + NPROG * PMAX and 0 <= xr < T
            a_f = tt_f32[tr]
            dst = tt_i1[tr]
            assert 0 <= dst < ZR, f"dst {dst} OOB (ZR={ZR})"
            if tr >= TT:
                assert tr == TT + p * PMAX + q and xr == 0 and a_f == 0.0 and dst == jrp[q]
                write_buf_out(dst, p, "junk")
                continue
            t = xr
            assert tr == t * (EL + 1) + e
            assert a_f == aff_l[t][e] != 0.0
            assert (t, e) not in seen, f"duplicate compute for (t={t}, e={e})"
            if nloc_l[t] == 1:
                assert dst == orow_l[t]
                write_buf_out(dst, p, ("S", t, e))
                seen[(t, e)] = ("S", None, p)
            else:
                assert nloc_l[t] >= 2
                exp_slot = STAGE_BASE + moff_l[t] + cpos_l[t][e]
                assert dst == min(exp_slot, ZR - 1)
                seen[(t, e)] = ("M", dst, p)

    for p in range(NPROG):
        # Bucket 1: M2 (V2.2 compact: m2_body(cnt[1]+cnt[2]) with clamped prefetch + m2_tail1(cnt[3]))
        has_m, body_m, t2_m, t1_m = cnt_l[0:4]
        trip_trace[p].append(("m2_v22", has_m, body_m + t2_m, t1_m))
        if has_m:
            assert has_m == 1 and (t2_m + t1_m) == 1
            up = [0, 1]
            bp = [0, 2]
            slots_m = [None, None]

            def load_m2_sim(s):
                assert 0 <= up[s] < MAX_M2 and 0 <= bp[s] <= 2 * MAX_M2 - 2
                slots_m[s] = (m2_e_l[p * MAX_M2 + up[s]], bp[s])
                up[s] = min(up[s] + 2, MAX_M2 - 1)
                bp[s] = min(bp[s] + 4, 2 * MAX_M2 - 2)

            def exec_m2_slot(s):
                e, b0 = slots_m[s]
                exec_block(p, e, p * MAX_BLK + B_M2 + b0)
                exec_block(p, e, p * MAX_BLK + B_M2 + b0 + 1)

            load_m2_sim(0)
            for _ in range(body_m + t2_m):
                load_m2_sim(1)
                exec_m2_slot(0)
                load_m2_sim(0)
                exec_m2_slot(1)
            if t1_m:
                exec_m2_slot(0)

        # Bucket 2: S1 (V2.2 compact: s1_body(cnt[5]+cnt[6]) with clamped prefetch + s1_tail1(cnt[7]))
        has_s, body_s, t2_s, t1_s = cnt_l[4:8]
        trip_trace[p].append(("s1_v22", has_s, body_s + t2_s, t1_s))
        if has_s:
            assert has_s == 1 and (t2_s + t1_s) == 1
            up = [0, 1]
            slots_s = [None, None]

            def load_s1_sim(s):
                assert 0 <= up[s] < MAX_S1
                slots_s[s] = (s1_e_l[p * MAX_S1 + up[s]], up[s])
                up[s] = min(up[s] + 2, MAX_S1 - 1)

            def exec_s1_slot(s):
                e, u0 = slots_s[s]
                exec_block(p, e, p * MAX_BLK + B_S1 + u0)

            load_s1_sim(0)
            for _ in range(body_s + t2_s):
                load_s1_sim(1)
                exec_s1_slot(0)
                load_s1_sim(0)
                exec_s1_slot(1)
            if t1_s:
                exec_s1_slot(0)

        # V2.3 pure 2-bucket (M2 + S1): HotRes disabled (cnt[8:12] == 0)
        assert cnt_l[8:12] == [0, 0, 0, 0]

        # Zero loop (compact V2.0/V2.2 single loop)
        nz = cnt_l[12]
        trip_trace[p].append(("zero", nz))
        assert nz <= NZR
        for i in range(nz):
            for r in zt_l[p * NZR + i]:
                write_buf_out(r, p, "zero")

        # Phase 2 (compact V2.0/V2.2 single loop per class)
        lo = 1
        jrp = jr_l[p]
        for g, kg in enumerate(L["KGS"]):
            nt = cnt_l[V2.CNT_FIXED + g]
            trip_trace[p].append(("p2", g, nt))
            assert nt <= NMTG
            for c in range(nt):
                m_row = mt_l[(p * NG + g) * NMTG + c]
                for q in range(PMAX):
                    o, ti_ = m_row[q]
                    if ti_ == TT + NPROG * PMAX:
                        assert o == jrp[q]
                        write_buf_out(o, p, "p2_pad")
                        continue
                    t, rem = divmod(ti_, EL + 1)
                    assert rem == EL and o == orow_l[t]
                    s0, nl_ = tt_i0[ti_], tt_i1[ti_]
                    assert lo < nl_ <= kg and nl_ == nloc_l[t]
                    assert s0 == STAGE_BASE + moff_l[t]
                    write_buf_out(o, p, ("p2", tuple(range(s0, s0 + nl_))))
            lo = kg

    # Lockstep invariant: Core 0 and Core 1 executed the EXACT SAME sequence of loop trips!
    assert trip_trace[0] == trip_trace[1], f"LNC2 lockstep mismatch!\nCore 0: {trip_trace[0]}\nCore 1: {trip_trace[1]}"
    return seen, out_w


REPLAY_CASES = [
    (256, "uniform", 1), (256, "none", 1), (256, "sparse3", 1), (256, "sparse1", 1),
    (512, "uniform", 1), (512, "all", 1), (512, "all", 16), (512, "padded", 16),
    (1024, "skew", 1), (1024, "hot", 1), (1024, "padded", 16),
    (2048, "uniform", 16), (2048, "hot", 16),
    (8192, "uniform", 16), (8192, "skew", 16), (8192, "hot", 16),
]


@pytest.mark.parametrize("T,case,world", REPLAY_CASES)
def test_v2_tables_replay_and_lockstep(T, case, world):
    EL, es = 32, 16
    tw, tid = E.self_test_routing(T, EL, es, case, seed=7)
    aff = E.local_affinities(tw, tid, es, EL)
    tabs, st = V2.v2_tables(aff, world=world)
    seen, out_w = _replay_v2(tabs, aff, world=world)

    m = aff != 0
    nloc = m.sum(1)
    assert set(seen) == {(int(t), int(e)) for t, e in m.nonzero().tolist()}
    m_slots = [sl for kind, sl, _ in seen.values() if kind == "M"]
    assert len(set(m_slots)) == len(m_slots), "stage slot collision!"

    # Every token row written by exactly one program, as exactly one kind
    want_m = {}
    for (tt_, _), (kd, sl, _) in seen.items():
        if kd == "M":
            want_m.setdefault(tt_, []).append(sl)
    want_m = {t: tuple(sorted(v)) for t, v in want_m.items()}
    for t in range(T):
        w = out_w.get(t, set())
        assert len({p for p, _ in w}) == 1, (t, w)
        n = int(nloc[t])
        whats = [what for _, what in w]
        if n == 0:
            assert whats == ["zero"]
        elif n == 1:
            assert len(whats) == 1 and whats[0][0] == "S"
        else:
            assert len(whats) == 1 and whats[0][0] == "p2" and whats[0][1] == want_m[t]


@pytest.mark.parametrize("layer", [0, 1, 15, 31, 40])
def test_v2_tables_real_j148_and_zipf(layer):
    """Replay V2 tables on real AgentX j148 routing + Zipfian routing at T=8192 EP16."""
    T, EL = 8192, 32
    tw, tid = _j148_routing(layer, T)
    for rank in (0, 8):
        aff = E.local_affinities(tw, tid, rank * EL, EL)
        tabs, st = V2.v2_tables(aff, world=16)
        seen, out_w = _replay_v2(tabs, aff, world=16)
        assert len(seen) == int((aff != 0).sum())
        assert len(out_w) == T

    tw_z, tid_z = _zipf_routing(2048, EL, 0, alpha=1.05, seed=layer)
    aff_z = E.local_affinities(tw_z, tid_z, 0, EL)
    tabs_z, _ = V2.v2_tables(aff_z, world=16)
    seen_z, out_wz = _replay_v2(tabs_z, aff_z, world=16)
    assert len(seen_z) == int((aff_z != 0).sum()) and len(out_wz) == 2048


@pytest.mark.parametrize("counts", [
    # Edge cases exercising EVERY combination of odd/even M2, S1, HotRes, and k_h in {2,3,4,5,7}
    [0] * 32,                                                           # all empty
    [50] + [0] * 31,                                                    # 1 S1 expert
    [150] + [0] * 31,                                                   # 1 M2 expert (odd -> split to 2 S1!)
    [150, 200] + [0] * 30,                                              # 2 M2 experts (n_m2_c=1, tail1!)
    [150, 200, 300] + [0] * 29,                                         # 3 M2 (odd -> 2 M2 + split b=3 to 3 S1!)
    [150, 200, 220, 240] + [0] * 28,                                    # 4 M2 (n_m2_c=2, tail2!)
    [150, 200, 220, 240, 250, 255] + [0] * 26,                          # 6 M2 (n_m2_c=3, body=1+tail1!)
    [500] + [0] * 31,                                                   # 1 HotRes (b=4 -> k_h=2, tail1!)
    [600, 700] + [0] * 30,                                              # 2 HotRes (b=5,6 -> k_h=2,3, tail2!)
    [500, 650, 900] + [0] * 29,                                         # b=4,6,8 -> sum(b_half)=9 odd (splits e=2!)
    [500, 500, 820] + [0] * 29,                                         # b=4,4,7 -> sum(b_half)=7 odd + b_odd=1 on split!
    [400, 520, 660, 800] + [130, 140, 260] + [10, 20] + [0] * 23,       # mixed multi-pair M2 + split + S1!
])
def test_v2_bucket_boundary_edge_cases(counts):
    aff = _custom_bucket_routing(1024, 32, counts)
    tabs, st = V2.v2_tables(aff, world=16)
    seen, out_w = _replay_v2(tabs, aff, world=16)
    assert len(seen) == int((aff != 0).sum()) and len(out_w) == 1024


# ==================================================================================================== 3. Bitwise K2_v2
@pytest.mark.parametrize("T,EL,case,world,es,packed,dead_tail", [
    (256, 32, "none", 1, 16, True, False),
    (512, 32, "all", 1, 16, True, False),
    (512, 32, "uniform", 16, 0, True, True),
    (1024, 32, "skew", 16, 16, True, True),
    (1024, 32, "hot", 16, 64, False, False),
    (2048, 32, "padded", 16, 32, True, False),
    (8192, 32, "uniform", 16, 256, True, True),
    (8192, 32, "hot", 16, 96, True, False),
])
def test_prep_v2_tables_ref_bitwise_matches_v2_tables(T, EL, case, world, es, packed, dead_tail):
    """K2_v2 host emulation `prep_v2_tables_ref` matches `v2_tables` BIT-FOR-BIT across all 8 tables."""
    x = _edge_rows(T, M.HIDDEN, seed=T + es)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=T + 3)
    live = (torch.arange(T) < T // 3 + 19).float() if dead_tail else torch.ones(T, dtype=torch.float32)

    if packed:
        src = V2.pack_x8_routes_ref(x, tw, tid)
        _, _, _, w_unp = V2.unpack_x8_routes_ref(src, M.HIDDEN)
        tw_eff = w_unp * live[:, None]
    else:
        src = P.pack_records(tw, tid)
        tw_eff = tw.float() * live[:, None]

    aff = E.local_affinities(tw_eff, tid, es, EL)
    nmb_ = V2.nmb(T, EL) if case != "all" else E.stage_buckets(T, EL)[-1]
    want, _ = V2.v2_tables(aff, world=world, nmb_=nmb_)
    got = V2.prep_v2_tables_ref(src, live, es, EL, world=world, nmb_=nmb_, packed=packed)
    diff = P.tables_equal(got, want, names=V2.TABLE_NAMES)
    assert all(v is None for v in diff.values()), f"K2_v2 ref != v2_tables: {diff}"


# ==================================================================================================== 4. Numerical E2E
def _emulate_v2_kernel(x_in, w_gu_v2, c_gu, w_dn_v2, c_dn, tabs, H, I, x_mode="fp8", wlay="v2"):
    """Full CPU execution of moe_prefill_v2_nki using its partition-major weights and tables into unified BF16 buf."""
    EL = w_gu_v2.shape[0]
    KH, KD = H // PMAX, I // PMAX
    # Unpack weights exactly as the NKI DMA pattern loads them into SBUF!
    if wlay == "v2":
        wg = w_gu_v2.view(torch.uint8).reshape(EL, PMAX, KH, 2 * I).permute(0, 2, 1, 3).reshape(EL, H, 2 * I)
        wg = wg.view(FD.F8)
        wd = w_dn_v2.view(torch.uint8).reshape(EL, PMAX, KD, H).permute(0, 2, 1, 3).reshape(EL, I, H)
        wd = wd.view(FD.F8)
    else:
        wg = w_gu_v2.view(EL, H, 2 * I)
        wd = w_dn_v2.view(EL, I, H)

    T = x_in.shape[0]
    if x_mode == "fp8":
        q_x, A_x, _, _ = V2.unpack_x8_routes_ref(x_in, H)
    else:
        q_x = A_x = None

    NMB = tabs["sdim"].shape[1]
    ZR = T + (NPROG + NMB) * PMAX
    buf = torch.full((ZR + 1, H), 123.0, dtype=torch.bfloat16)  # poison to catch any unwritten row!

    m2_e, s1_e, hot_meta, blk = tabs["m2_e"], tabs["s1_e"], tabs["hot_meta"], tabs["blk"]
    tt, zt, mt, cnt = tabs["tt"], tabs["zt"], tabs["mt"], tabs["cnt"]
    MAX_M2, MAX_S1, MAX_BLK = m2_e.shape[0] // NPROG, s1_e.shape[0] // NPROG, blk.shape[0] // NPROG
    B_M2, B_S1 = 0, 2 * MAX_M2
    NZR = zt.shape[0] // NPROG
    K = cnt.shape[1] - V2.CNT_FIXED
    KGS = E.k_groups(K)
    NG = len(KGS)
    NMTG = (mt.shape[0] // NPROG) // NG

    def run_blk(e: int, r: int):
        xs = blk[r, :, 0].long()
        ts = blk[r, :, 1].long()
        aff_b = tt[ts, 0].view(torch.float32)
        dst_b = tt[ts, 1].long()
        if x_mode == "fp8":
            # Exact v2_fp8 kernel math: uses packed FP8 q_x + scale A_x directly (no BF16 round-trip!)
            G = (q_x[xs] @ wg[e].float()) * (c_gu[e].float().repeat_interleave(PMAX)[None, :] * A_x[xs, None])
            h = torch.nn.functional.silu(G[:, :I]) * G[:, I:]
            B, iB = FD.token_scale(h.abs().amax(-1, keepdim=True))
            ye = (FD.q8(h * iB) @ wd[e].float()) * (
                (aff_b[:, None] * B) * c_dn[e].float().repeat_interleave(PMAX)[None, :])
        else:
            ye = FD.expert_pcb_tok(x_in[xs], wg[e].float().t(), c_gu[e], wd[e].float().t(), c_dn[e], aff_b)
        buf[dst_b] = ye.bfloat16()

    for p in range(NPROG):
        # M2
        if int(cnt[0, 0]):
            n_m2 = 2 * int(cnt[0, 1]) + 2 * int(cnt[0, 2]) + int(cnt[0, 3])
            for u in range(n_m2):
                e = int(m2_e[p * MAX_M2 + u, 0])
                run_blk(e, p * MAX_BLK + B_M2 + 2 * u + 0)
                run_blk(e, p * MAX_BLK + B_M2 + 2 * u + 1)
        # S1
        if int(cnt[0, 4]):
            n_s1 = 2 * int(cnt[0, 5]) + 2 * int(cnt[0, 6]) + int(cnt[0, 7])
            for u in range(n_s1):
                e = int(s1_e[p * MAX_S1 + u, 0])
                run_blk(e, p * MAX_BLK + B_S1 + u)
        # V2.3 pure 2-bucket: HotRes disabled
        assert int(cnt[0, 8:12].sum()) == 0 and hot_meta.eq(0).all()
        # Zero tiles
        for i in range(int(cnt[0, 12])):
            buf[zt[p * NZR + i].long()] = 0.0

    buf[ZR] = 0.0
    # Phase 2: BF16 stage reads -> FP32 accumulation -> BF16 out
    for p in range(NPROG):
        for g, kg in enumerate(KGS):
            for c in range(int(cnt[0, V2.CNT_FIXED + g])):
                row = (p * NG + g) * NMTG + c
                orows = mt[row, :, 0].long()
                trows = mt[row, :, 1].long()
                s0 = tt[trows, 0].long()
                nl_ = tt[trows, 1].long()
                acc = torch.zeros(PMAX, H, dtype=torch.float32)
                for i in range(kg):
                    idx_i = torch.where(i < nl_, s0 + i, torch.full_like(s0, ZR))
                    acc += buf[idx_i].float()
                buf[orows] = acc.bfloat16()
    return buf


@pytest.mark.parametrize("case,world,x_mode,wlay", [
    ("uniform", 1, "fp8", "v2"),
    ("skew", 16, "fp8", "v2"),
    ("hot", 16, "fp8", "v2"),
    ("all", 16, "fp8", "v2"),
    ("padded", 16, "fp8", "v2"),
    ("none", 1, "fp8", "v2"),
    ("sparse3", 1, "fp8", "v2"),
    ("skew", 16, "bf16", "v2"),
    ("hot", 16, "fp8", "r1"),
])
def test_v2_end_to_end_numerical_emulation(case, world, x_mode, wlay):
    T, EL, es = 512, 8, 16
    H, I = M.HIDDEN, M.INTER
    w = _fp8_experts(EL, H, I, seed=42)
    pc = FD.pc_weights(w)
    wg, cg, wd, cd = V2.v2_pc_forms(pc, wlay=wlay)
    x = _edge_rows(T, H, seed=55)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=55)

    x_in = V2.pack_x8_routes_ref(x, tw, tid) if x_mode == "fp8" else x
    # Effective weights after pack/unpack (matching K1_v2 -> K2_v2)
    tw_eff = V2.unpack_x8_routes_ref(x_in, H)[3] if x_mode == "fp8" else tw
    aff = E.local_affinities(tw_eff, tid, es, EL)
    tabs, _ = V2.v2_tables(aff, world=world)
    buf = _emulate_v2_kernel(x_in, wg, cg, wd, cd, tabs, H, I, x_mode=x_mode, wlay=wlay)
    got = E.routed_rows(buf[:T + 256], T, world).float()

    ref_v2 = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    ref_es = E.routed_pc_reference(x, tw, tid, pc, es, mode="dr").bfloat16().float()
    ref_fp32 = M.routed_fp8_reference(x, tw, tid, w, es)

    dead = ref_v2.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        # <= 1e-4 allows 1-ULP BF16 rounding ties from FP32 multiply-order/GEMM blocking (>99.99% bit-exact)
        assert _rel(got, ref_v2) < 1e-4, f"V2 kernel emulation drifted from routed_v2_reference: {_rel(got, ref_v2)}"
        assert float((got == ref_v2).float().mean()) > 0.999
        assert _rel(got, ref_es) < 4e-3, f"V2 vs es_dr FP32-stage: {_rel(got, ref_es)}"
        assert _rel(got, ref_fp32) < 0.08, f"V2 vs checkpoint FP32: {_rel(got, ref_fp32)}"


# ==================================================================================================== 5. DMA & compute savings
def test_v2_dma_and_block_reduction_vs_esplit():
    """Verify V2.3 achieves >= 1.5x fewer blocks, >= 1.4x fewer weight loads, >= 1.5x less DMA on skewed/hot/real j148."""
    T, EL = 8192, 32
    H, I = M.HIDDEN, M.INTER
    for case in ("skew", "hot"):
        tw, tid = E.self_test_routing(T, EL, 0, case, seed=1)
        aff = E.local_affinities(tw, tid, 0, EL)
        _, st_es = E.esplit_tables(aff, world=16)
        _, st_v2 = V2.v2_tables(aff, world=16)
        b_es = E.stats_bytes(st_es, H, I)[0]["total"]
        b_v2 = V2.v2_stats_bytes(st_v2, H, I, x_mode="fp8")[0]["total"]
        es_blks = st_es["positions"] * 2
        v2_blks = st_v2["blocks_per_core"]
        assert es_blks / v2_blks >= 1.5, (case, es_blks, v2_blks)
        assert st_es["positions"] / st_v2["weight_loads_per_core"] >= 1.4, (case, st_es["positions"], st_v2["weight_loads_per_core"])
        assert b_es / b_v2 >= 1.5, (case, b_es, b_v2)

    # Real AgentX j148 layer 15 (hot layer)
    tw15, tid15 = _j148_routing(15, T)
    worst_es_mb, worst_v2_mb = 0.0, 0.0
    for r in range(16):
        aff = E.local_affinities(tw15, tid15, r * EL, EL)
        _, st_es = E.esplit_tables(aff, world=16)
        _, st_v2 = V2.v2_tables(aff, world=16)
        worst_es_mb = max(worst_es_mb, E.stats_bytes(st_es, H, I)[0]["total"] / 1e6)
        worst_v2_mb = max(worst_v2_mb, V2.v2_stats_bytes(st_v2, H, I, x_mode="fp8")[0]["total"] / 1e6)
    assert worst_es_mb / worst_v2_mb >= 1.5, (worst_es_mb, worst_v2_mb)


# ==================================================================================================== 6. Static SDK 2.33 audit
def test_nki_kernels_sdk233_static_safety_audit():
    """Enforce Neuron SDK 2.33 / Trainium2 safety rules on both new NKI kernel source files."""
    prefill_src = (OPS_DIR / "moe_prefill_v2_nki.py").read_text()
    prep_src = (OPS_DIR / "moe_prep_v2_nki.py").read_text()

    for name, src in (("moe_prefill_v2_nki.py", prefill_src), ("moe_prep_v2_nki.py", prep_src)):
        # Syntax check via AST parse & inspect actual code AST nodes (not docstrings/comments)
        tree = ast.parse(src, filename=name)
        assert tree is not None
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        # B07: ZERO oob_mode.skip anywhere in code!
        assert "skip" not in attrs, f"{name} uses oob_mode.skip (B07)!"
        # B01/B02: ZERO nc_n_gather in code!
        assert "nc_n_gather" not in attrs and "nc_n_gather" not in names, f"{name} uses nc_n_gather (B01/B02)!"
        # B14: ZERO nl.power / abs_max in code!
        assert "power" not in attrs and "abs_max" not in attrs, f"{name} uses forbidden op (B14)!"
        # B03: SRC_TAG hashed into __qualname__!
        assert "SRC_TAG" in names and "__qualname__" in attrs, f"{name} missing B03 cache-key tag!"
        # No /dev/shm usage anywhere
        assert "/dev/shm" not in src, f"{name} touches /dev/shm!"

    # B08: moe_prefill_v2_nki must have ZERO `if p ==` program-divergent branches!
    assert not re.search(r"\bif\s+p\s*==", prefill_src), "moe_prefill_v2_nki has program-divergent branch!"
    # Plan 62 hand-off core_barriers in moe_prep_v2_nki
    for buf_name in ("cnt", "tt", "hot_meta"):
        assert f"core_barrier(data={buf_name}" in prep_src, f"missing Plan 62 hand-off barrier on {buf_name}"
    # B04: verify fresh() allocates 2 + 3 + 3 = 8 PSUM banks, disjoint transpose vs matmul
    assert 'cur["x"] = [nl.ndarray((PMAX, WT_X), dtype=fp8, buffer=nl.psum) for _ in range(2)]' in prefill_src
    assert 'cur["gu"] = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(3)]' in prefill_src
    assert 'cur["dn"] = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(3)]' in prefill_src
    # BIR compactness guard (prevents j344/j349 composed neuronx-cc segfault from loop/GEMM bloat):
    prefill_tree = ast.parse(prefill_src, filename="moe_prefill_v2_nki.py")
    n_fori = sum(1 for n in ast.walk(prefill_tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fori_loop")
    n_pair = sum(1 for n in ast.walk(prefill_tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "compute_pair")
    n_single = sum(1 for n in ast.walk(prefill_tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "compute_single")
    assert n_fori <= 9, f"too many fori_loop sites ({n_fori}) -> BIR bloat risk!"
    assert 2 * n_pair + n_single <= 9, f"too many inlined GEMM sites ({2 * n_pair + n_single}) -> BIR bloat risk!"


# ==================================================================================================== 7. Engine integration
def test_opt_in_env_switch_preserves_default(monkeypatch):
    monkeypatch.delenv(CFG_MOD.PREFILL_MOE_ENV, raising=False)
    monkeypatch.delenv(CFG_MOD.MOE_X8_ENV, raising=False)
    assert CFG_MOD.pd_prefill_impls()["moe_routed"] == "fp8_esplit_pd"

    monkeypatch.setenv(CFG_MOD.PREFILL_MOE_ENV, "v2")
    assert CFG_MOD.pd_prefill_impls()["moe_routed"] == V2.IMPL

    monkeypatch.setenv(CFG_MOD.PREFILL_MOE_ENV, "v2_bf16")
    assert CFG_MOD.pd_prefill_impls()["moe_routed"] == V2.IMPL_BF16

    monkeypatch.setenv(CFG_MOD.PREFILL_MOE_ENV, "bogus")
    with pytest.raises(ValueError):
        CFG_MOD.pd_prefill_impls()


def test_v2_weight_layout_matches_decode_v2_operands():
    EL, H, I = 8, M.HIDDEN, M.INTER
    w = _fp8_experts(EL, H, I, seed=77)
    w["gate"] = torch.randn(M.N_EXPERTS, H).bfloat16()
    w["expert_start"] = 0
    pc = FD.pc_weights(w)
    op_v2 = MF.v2_operands(MF.fused_operands(w, pc))
    wg, cg, wd, cd = V2.v2_pc_forms(pc, wlay="v2")
    assert torch.equal(wg.view(torch.uint8), op_v2["w_gu"].view(torch.uint8))
    assert torch.equal(wd.view(torch.uint8), op_v2["w_dn"].view(torch.uint8))
    assert torch.equal(cg, op_v2["c_gu"]) and torch.equal(cd, op_v2["c_dn"])
    # Also check decode_pd.fused_device_weights(v2_layout=True)
    m = dict(w, sh_gate=torch.zeros(H, 128).bfloat16(), sh_up=torch.zeros(H, 128).bfloat16(),
             sh_down=torch.zeros(128, H).bfloat16(), sh_gate_w=torch.zeros(1, H).bfloat16())
    d = decode_pd.fused_device_weights(m, "cpu", keep_host=False, v2_layout=True)
    assert torch.equal(d["f_w_gu"].view(torch.uint8), wg.view(torch.uint8))
    assert torch.equal(d["f_w_dn"].view(torch.uint8), wd.view(torch.uint8))


def test_program_single_ag_and_single_rs_b05_safe():
    """Verify fp8_prefill_v2 produces EXACTLY ONE all_gather before experts and ONE reduce_scatter after experts,
    with ZERO collective-1 outputs live across collective-2 (strictly B05 / j298 safe!)."""
    cfg = SimpleNamespace(hidden_size=256, hc_count=4, rms_norm_eps=1e-6)
    ecfg = CFG_MOD.EngineConfig(
        layers=(0, 1), tp=4, ep=8, world=8, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", prefill_buckets=(128,),
        context_buckets=(2048,), granularity="layer",
        impls=dict(CFG_MOD.DEFAULT_IMPLS, moe_routed=V2.IMPL, moe_shared="torch_own"),
    )
    assert V2.uses(ecfg) and not V2.uses_bf16(ecfg)
    b = PG._Builder(ecfg, cfg, "prefill")
    b.moe_prefill("L0", 0, 1)
    b.moe_prefill("L1", 1, 1)

    expected_kinds = ["moe_router", "all_gather", "moe_map", "moe_experts", "reduce_scatter",
                      "moe_shared", "moe_epilogue"]
    assert [s.kind for s in b.st] == expected_kinds * 2

    regs = PG.group_regions(b.st, "layer", final_outputs=("L0.my", "L1.my"))
    assert len(regs) == 2 and regs[0].sig == regs[1].sig
    V2.check_regions(regs)

    # Strict B05 / j298 check on region 0:
    # Only ONE all_gather, and its output ("L0.moe.pkt") is NEVER read at or after reduce_scatter!
    r0 = regs[0].stages
    ag_idx = [i for i, s in enumerate(r0) if s.kind == "all_gather"]
    rs_idx = [i for i, s in enumerate(r0) if s.kind == "reduce_scatter"]
    assert len(ag_idx) == 1 and len(rs_idx) == 1 and ag_idx[0] < rs_idx[0]
    ag_outs = set(r0[ag_idx[0]].writes)
    after_rs_reads = {rd for s in r0[rs_idx[0]:] for rd in s.reads}
    assert not (ag_outs & after_rs_reads), f"B05 violation! AG outputs live past RS: {ag_outs & after_rs_reads}"

    with pytest.raises(ValueError, match="V2 MoE kernels"):
        V2.check_regions(PG.group_regions(b.st, "step", final_outputs=("L1.my",)))


def test_v2_world_block_8ranks_threads(monkeypatch):
    """8 ranks in threads running program.py's fp8_prefill_v2 stages end-to-end match reference bit-for-bit."""
    WORLD, TP, EL, H, I, IS, S = 8, 4, 8, 256, 128, 128, 32
    T = WORLD * S
    BF = torch.bfloat16
    cfg = SimpleNamespace(hidden_size=H, hc_count=4, rms_norm_eps=1e-6)
    ecfg = CFG_MOD.EngineConfig(
        layers=(0,), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", prefill_buckets=(S * TP,),
        context_buckets=(2048,), granularity="layer",
        impls=dict(CFG_MOD.DEFAULT_IMPLS, moe_routed=V2.IMPL, moe_shared="torch_own"),
    )
    gate = torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(12)).to(BF)
    gate[:WORLD * EL] *= 4
    ws = []
    for r in range(WORLD):
        m = _fp8_experts(EL, H, I, seed=200 + r)
        g = torch.Generator().manual_seed(13)
        m.update(gate=gate, expert_start=r * EL,
                 sh_gate=(torch.randn(H, IS, generator=g) / H ** 0.5).to(BF),
                 sh_up=(torch.randn(H, IS, generator=g) / H ** 0.5).to(BF),
                 sh_down=(torch.randn(IS, H, generator=g) / IS ** 0.5).to(BF),
                 sh_gate_w=torch.randn(1, H, generator=g).to(BF))
        h = decode_pd.fused_host_operands(m)
        op2 = h["op"]
        w = {k: v for k, v in m.items() if k not in decode_pd.DROP_KEYS}
        w.update({f"f_{k}": v for k, v in op2.items()})
        ws.append((w, h["wpc"]))

    wpc_of = {r * EL: ws[r][1] for r in range(WORLD)}
    router = M.IMPLS["moe_router"]["torch_topk_first"]

    def stub_route_pack(x_own, w, variant="k1_v2"):
        tw, tid, _ = router(x_own, w["f_gate_t"].t())
        return V2.pack_x8_routes_ref(x_own, tw, tid)

    def stub_tables_v2(pkt, live, w, world, variant="k2_v2"):
        es = int(w["f_e0"].reshape(-1)[0])
        tabs = V2.prep_v2_tables_ref(pkt, live, es, EL, world=world, nmb_=V2.nmb(T, EL), packed=True)
        return tuple(tabs[n] for n in V2.TABLE_NAMES)

    def stub_experts_v2(pkt, w, tabs, variant="v2_fp8_r1", flat_out=False):
        tab_d = dict(zip(V2.TABLE_NAMES, tabs))
        buf = _emulate_v2_kernel(pkt, w["f_w_gu"], w["f_c_gu"], w["f_w_dn"], w["f_c_dn"],
                                 tab_d, H, I, x_mode="fp8", wlay="r1")
        return buf[:T] if flat_out else buf[:T + 256]

    monkeypatch.setattr(V2, "route_pack", stub_route_pack)
    monkeypatch.setattr(V2, "tables_v2", stub_tables_v2)
    monkeypatch.setattr(V2, "experts_v2", stub_experts_v2)

    x = torch.randn(T, H, generator=torch.Generator().manual_seed(9)).to(BF)
    x[3] = 0
    live = torch.ones(T)
    live[T - 3 * S // 2:] = 0.0

    world_g = Group(range(WORLD))
    tls = threading.local()
    monkeypatch.setattr(PG, "_all_gather", lambda t, scope="tp": world_g.all_gather(tls.rank, t))
    monkeypatch.setattr(PG, "_reduce_scatter", lambda t, scope="world": world_g.reduce_scatter(tls.rank, t))
    b = PG._Builder(ecfg, cfg, "prefill")
    b.moe_prefill("L0", 0, 1)
    out, errs = {}, []

    def rank_main(r):
        tls.rank = r
        try:
            env = {"L0.mx": x[r * S:(r + 1) * S].clone(), "w.L0.moe": ws[r][0], "moe_live": live.clone(),
                   "positions": torch.arange(S * TP), "tp_rank": torch.tensor([r % TP])}
            for s in b.st:
                s.fn(env)
            out[r] = env
        except Exception as e:  # noqa: BLE001
            errs.append((r, repr(e)))
            world_g.bar.abort()

    th = [threading.Thread(target=rank_main, args=(r,)) for r in range(WORLD)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errs, errs

    tw_all, tid_all, _ = router(x, gate)
    pkt_all = V2.pack_x8_routes_ref(x, tw_all, tid_all)
    _, _, _, tw_unp = V2.unpack_x8_routes_ref(pkt_all, H)
    tw_eff = tw_unp * live[:, None]
    parts = [V2.routed_v2_reference(x, tw_eff, tid_all, wpc_of[r * EL], r * EL).to(BF) for r in range(WORLD)]
    routed = parts[0].clone()
    for pt in parts[1:]:
        routed = routed + pt
    sh = M.IMPLS["shared_expert"]["torch_own"]
    for r in range(WORLD):
        sl = slice(r * S, (r + 1) * S)
        w = ws[r][0]
        assert torch.equal(out[r]["L0.my_r"], routed[sl]), r
        s_ = sh(x[sl], w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"])
        assert torch.equal(out[r]["L0.my"], (routed[sl].float() + s_.float()).to(BF)), r
    dead = (live == 0).nonzero().flatten()
    assert len(dead) and float(routed[dead].float().abs().max()) == 0.0


def test_registration_and_bench_script_smoke(tmp_path):
    """Verify V2 impl registration and standalone 16-core bench script import, AST safety, synthetic helpers, and summarize."""
    import json
    import subprocess
    import sys

    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_moe_prefill_v2 as BENCH

    assert V2.IMPL in M.IMPLS["routed_experts"] and V2.IMPL_BF16 in M.IMPLS["routed_experts"]
    bench_src = Path(BENCH.__file__).read_text()
    tree = ast.parse(bench_src, filename=BENCH.__file__)
    assert tree is not None
    # Strictly forbid /dev/shm and DGE notifications in actual strings/code (docstrings may warn against them)
    assert "NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1" not in [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and not n.value.startswith("Track 2C")
    ]
    assert "/dev/shm" not in [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and not n.value.startswith("Track 2C")
    ]

    # Synthetic weights & routing helpers
    h = BENCH.synthetic_moe_host(1, rank=0, world=16)
    assert tuple(h["w_gu"].shape) == (32, M.HIDDEN, 2, M.INTER)
    x_small = torch.randn(256, M.HIDDEN).bfloat16()
    for kind in ("uniform", "skew", "hot", "j148"):
        xu, tw, tid = BENCH.make_routing_set(kind, 1, x_small, h["gate"], 0, 32)
        assert xu.shape == (256, M.HIDDEN) and tw.shape == (256, 10) and tid.shape == (256, 10)

    # Summarize round-trip on mock v2_rows.jsonl
    rows = [
        dict(name="selftest_k1_v2", part="selftest", key="L1 uniform", ok=True),
        dict(name="k1_v2", part="time", set="one", max_us=35.0, med_us=34.0),
        dict(name="k1_old", part="time", set="one", max_us=30.0, med_us=29.0),
        dict(name="ag_pkt", part="time", set="one", max_us=155.0, med_us=150.0),
        dict(name="ag_x", part="time", set="one", max_us=300.0, med_us=295.0),
        dict(name="ag_rec", part="time", set="one", max_us=50.0, med_us=48.0),
        dict(name="rs_buf", part="time", set="one", max_us=300.0, med_us=295.0),
        dict(name="rs_xt", part="time", set="one", max_us=300.0, med_us=295.0),
        dict(name="k2_v2", part="time", set="L1 j148", max_us=75.0, med_us=72.0),
        dict(name="k2_old", part="time", set="L1 j148", max_us=130.0, med_us=125.0),
        dict(name="es_dr", part="time", set="L1 j148", max_us=2000.0, med_us=1500.0),
        dict(name="v2_fp8", part="time", set="L1 j148", max_us=830.0, med_us=700.0),
        dict(name="composed_es_dr", part="time", set="L1 j148", max_us=2810.0, med_us=2300.0),
        dict(name="composed_v2", part="time", set="L1 j148", max_us=1395.0, med_us=1250.0),
    ]
    (tmp_path / BENCH.ROWS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    S = BENCH.summarize(tmp_path)
    assert S["selftest_ok"] is True
    assert S["per_set"]["L1 j148"]["kernel_speedup"] == round(2000.0 / 830.0, 3)
    assert S["per_set"]["L1 j148"]["composed_48L_v2_ms"] == round(48 * 1395.0 / 1e3, 2)
    assert S["per_set"]["L1 j148"]["est_48L_v2_ms"] == round(48 * (35 + 155 + 75 + 830 + 300) / 1e3, 2)

    # CLI --help + --summarize check
    cp = subprocess.run([sys.executable, "-m",
                         "merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v2",
                         "--summarize", str(tmp_path)],
                        capture_output=True, text=True, check=True)
    assert "V2_MOE_SUMMARY" in cp.stdout


# ==================================================================================================== 8. Optional NKI sim/lowering
def _has_nki() -> bool:
    try:
        import nki  # noqa: F401
        return True
    except ImportError:
        return False


def _sim_v2_raw(fn, args):
    """Run an LNC2 NKI kernel in nki.simulate, returning the raw numpy array or tuple of numpy arrays
    (does NOT iterate over rows when the kernel returns a single ndarray!)."""
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    nki = pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    _, a = TE._np_args(args)
    return nki.simulate(nki.jit(fn))[NPROG](*a)


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("variant,T,case,world", [
    ("v2_fp8", 256, "uniform", 1),
    ("v2_fp8", 512, "skew", 16),
    ("v2_fp8", 512, "hot", 16),
    ("v2_fp8", 256, "all", 1),
    ("v2_fp8", 256, "none", 1),
    ("v2_fp8", 1024, "none", 16),
    ("v2_bf16", 256, "uniform", 1),
    ("v2_fp8_r1", 256, "uniform", 1),
])
def test_v2_nki_simulator(variant, T, case, world):
    """Run moe_prefill_v2_nki directly in the NKI CPU simulator (in Neuron task image)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2_nki as KV2

    EL, es = 8, 16
    w = _fp8_experts(EL, M.HIDDEN, M.INTER, seed=T + 91)
    pc = FD.pc_weights(w)
    x = _edge_rows(T, M.HIDDEN, seed=T + 91)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=T + 91)
    x_in = V2.pack_x8_routes_ref(x, tw, tid) if V2.XMODE[variant] == "fp8" else x
    tw_eff = V2.unpack_x8_routes_ref(x_in, M.HIDDEN)[3] if V2.XMODE[variant] == "fp8" else tw
    tabs, _ = V2.v2_tables(E.local_affinities(tw_eff, tid, es, EL), world=world)
    forms = V2.v2_pc_forms(pc, wlay=V2.WLAY[variant])
    raw = _sim_v2_raw(KV2.V2_VARIANTS[variant], (x_in, *forms, *V2.table_args(tabs)))
    buf = torch.from_numpy(np.asarray(raw, dtype=np.float32))
    assert buf.ndim == 2 and buf.shape[1] == M.HIDDEN, f"unexpected buf shape {tuple(buf.shape)}"
    got = E.routed_rows(buf[:T + 256], T, world)
    ref = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        assert _rel(got, ref) < 5e-3


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_v2_nki_simulator_v23_all_paths():
    """Exercise EVERY V2.3 loop path in nki.simulate (multi-pair M2 body+tail1, split pair->S1 body+tail1, Zero, P2) with default v2_fp8_r1."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2_nki as KV2

    T, EL, es, world = 2048, 8, 0, 16
    # Counts: b_e = [13, 14, 8, 3, 2, 2, 1, 0] -> b_half = [6, 7, 4, 1, 1, 1, 0, 0] (sum=20 even!)
    # Replace last 2 with 3 -> b_e = [13, 14, 8, 3, 2, 3, 1, 0] -> b_half=[6,7,4,1,1,1,0,0]; use 1600,1700,900,300,200,150,80,0:
    # b_e = [13, 14, 8, 3, 2, 2, 1, 0] -> n_m2_c=10 (even), n_s1_c=2; make sum(b_half) odd with 770 (b=7, b_half=3) -> sum=19 -> splits e=5!
    counts = [1600, 1700, 770, 300, 200, 150, 80, 0]
    aff = _custom_bucket_routing(T, EL, counts, es=es)
    # Build topk_w / topk_ids from dense local affinities
    tw = torch.zeros(T, M.TOP_K, dtype=torch.float32)
    tid = torch.full((T, M.TOP_K), EL, dtype=torch.int64)  # non-local dummy expert
    for t in range(T):
        nz = (aff[t] > 0).nonzero().flatten()
        n = min(len(nz), M.TOP_K)
        if n:
            tid[t, :n] = nz[:n] + es
            tw[t, :n] = aff[t, nz[:n]]

    w = _fp8_experts(EL, M.HIDDEN, M.INTER, seed=173)
    pc = FD.pc_weights(w)
    x = _edge_rows(T, M.HIDDEN, seed=173)
    x_in = V2.pack_x8_routes_ref(x, tw, tid)
    tw_eff = V2.unpack_x8_routes_ref(x_in, M.HIDDEN)[3]
    tabs, st = V2.v2_tables(E.local_affinities(tw_eff, tid, es, EL), world=world)
    assert st["n_hot"] == 0 and st["n_m2_c"] == 9 and st["n_s1_c"] >= 3 and st["zero_tiles"] >= 1
    forms = V2.v2_pc_forms(pc, wlay="r1")
    raw = _sim_v2_raw(KV2.V2_VARIANTS["v2_fp8_r1"], (x_in, *forms, *V2.table_args(tabs)))
    buf = torch.from_numpy(np.asarray(raw, dtype=np.float32))
    assert buf.ndim == 2 and buf.shape[1] == M.HIDDEN
    got = E.routed_rows(buf[:T + 256], T, world)
    ref = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    assert _rel(got, ref) < 5e-3


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_k1_v2_nki_simulator():
    """Run K1_v2 (packed FP8 + top-10 routes) directly in nki.simulate and verify zero NaN/Inf + exact packing."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2

    S, H = 256, M.HIDDEN
    x = _edge_rows(S, H, seed=31)
    gate = (torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(32)) * 0.1).bfloat16()
    gt = P.gate_t(gate)
    raw = _sim_v2_raw(KPV2.ROUTE_VARIANTS["k1_v2"], (x, gt))
    pkt = torch.from_numpy(np.asarray(raw).view(np.uint16).copy()).view(torch.bfloat16)
    assert tuple(pkt.shape) == (S, V2.pkt_cols(H))
    bits = pkt.view(torch.uint16).to(torch.int32)
    assert int(((bits & 0x7F80) == 0x7F80).sum()) == 0
    qx, ax, ids, ws = V2.unpack_x8_routes_ref(pkt, H)
    tw_ref, tid_ref, _ = M.moe_router_torch_topk_first(x.float(), gate.float())
    ref_pkt = V2.pack_x8_routes_ref(x, tw_ref, tid_ref)
    rqx, rax, _, _ = V2.unpack_x8_routes_ref(ref_pkt, H)
    assert torch.equal(qx, rqx) and torch.equal(ax, rax)
    same = (ids == tid_ref).all(1)
    assert float(same.float().mean()) > 0.95
    assert float((ws[same] - tw_ref[same].float()).abs().max()) < V2.TOL_W


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("packed", [True, False])
def test_k2_v2_nki_simulator(packed):
    """Run K2_v2 (packed and rec modes) directly in nki.simulate and assert bitwise equality to v2_tables."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2

    T, EL, es, world = 512, 32, 16, 16
    x = _edge_rows(T, M.HIDDEN, seed=41)
    tw, tid = E.self_test_routing(T, EL, es, "skew", seed=41)
    live = (torch.arange(T) < 400).float().view(T, 1)
    if packed:
        src = V2.pack_x8_routes_ref(x, tw, tid)
        _, _, _, w_unp = V2.unpack_x8_routes_ref(src, M.HIDDEN)
        tw_eff = w_unp * live
        fn = KPV2.PREP_VARIANTS["k2_v2"]
    else:
        src = P.pack_records(tw, tid)
        tw_eff = tw.float() * live
        fn = KPV2.PREP_VARIANTS["k2_v2_rec"]
    nmb_ = V2.nmb(T, EL)
    want, _ = V2.v2_tables(E.local_affinities(tw_eff, tid, es, EL), world=world, nmb_=nmb_)
    e0 = torch.tensor([[es]], dtype=torch.int32)
    sdim = torch.zeros(1, nmb_, dtype=torch.int32)
    wd_sh = torch.zeros(world, EL, dtype=torch.int32)
    outs = _sim_v2_raw(fn, (src, live, e0, sdim, wd_sh))
    got = {n: torch.from_numpy(np.asarray(outs[i], dtype=np.int32).copy()) for i, n in enumerate(V2.TABLE_NAMES[:8])}
    diff = P.tables_equal(got, want, names=V2.TABLE_NAMES[:8])
    assert all(v is None for v in diff.values()), f"K2_v2 simulator != v2_tables: {diff}"


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_v2_nki_lowering_and_oob(tmp_path, monkeypatch):
    """Compile v2_fp8, v2_bf16, k1_v2, k2_v2 at served shape (T=8192, EL=32) with neuronx-cc; assert zero oob_is_err=false."""
    import ml_dtypes
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2_nki as KV2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    T, EL, H, I = 8192, 32, M.HIDDEN, M.INTER
    PW = V2.pkt_cols(H)
    tw, tid = E.self_test_routing(T, EL, 0, "uniform", seed=1)
    tabs, _ = V2.v2_tables(E.local_affinities(tw, tid, 0, EL), world=16, nmb_=V2.nmb(T, EL))
    pkt = np.zeros((T, PW), ml_dtypes.bfloat16)
    x_bf = np.zeros((T, H), ml_dtypes.bfloat16)
    wg = np.zeros((EL, H * 2 * I), np.uint8).view(ml_dtypes.float8_e4m3)
    wd = np.zeros((EL, I * H), np.uint8).view(ml_dtypes.float8_e4m3)
    cg = np.ones((EL, 2 * I // PMAX), np.float32)
    cd = np.ones((EL, H // PMAX), np.float32)
    tab_np = [v.numpy() for v in V2.table_args(tabs)]

    d_v2 = tmp_path / "v2"
    d_v2.mkdir(parents=True, exist_ok=True)
    _, mlir = TE._lower(KV2.V2_VARIANTS["v2_fp8"], [pkt, wg, cg, wd, cd] + tab_np, d_v2, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0

    d_v2r1 = tmp_path / "v2_r1"
    d_v2r1.mkdir(parents=True, exist_ok=True)
    _, mlir_r1 = TE._lower(KV2.V2_VARIANTS["v2_fp8_r1"], [pkt, wg, cg, wd, cd] + tab_np, d_v2r1, monkeypatch)
    assert mlir_r1.count("oob_is_err=true") > 0 and mlir_r1.count("oob_is_err=false") == 0

    d_v2b = tmp_path / "v2_bf16_r1"
    d_v2b.mkdir(parents=True, exist_ok=True)
    _, mlir_b = TE._lower(KV2.V2_VARIANTS["v2_bf16_r1"], [x_bf, wg, cg, wd, cd] + tab_np, d_v2b, monkeypatch)
    assert mlir_b.count("oob_is_err=true") > 0 and mlir_b.count("oob_is_err=false") == 0

    d_k1 = tmp_path / "k1"
    d_k1.mkdir(parents=True, exist_ok=True)
    x_own = np.zeros((512, H), ml_dtypes.bfloat16)
    gt = np.zeros((H, M.N_EXPERTS), ml_dtypes.bfloat16)
    _, mlir1 = TE._lower(KPV2.ROUTE_VARIANTS["k1_v2"], [x_own, gt], d_k1, monkeypatch)
    assert mlir1.count("oob_is_err=true") > 0 and mlir1.count("oob_is_err=false") == 0

    d_k2 = tmp_path / "k2"
    d_k2.mkdir(parents=True, exist_ok=True)
    live = np.ones((T, 1), np.float32)
    e0 = np.array([[0]], np.int32)
    sdim = np.zeros((1, V2.nmb(T, EL)), np.int32)
    wd_sh = np.zeros((16, EL), np.int32)
    _, mlir2 = TE._lower(KPV2.PREP_VARIANTS["k2_v2"], [pkt, live, e0, sdim, wd_sh], d_k2, monkeypatch)
    assert mlir2.count("oob_is_err=true") > 0 and mlir2.count("oob_is_err=false") == 0


# ==================================================================================================== 9. Track B2 V2.4 & EP32
@pytest.mark.parametrize("T,EL,world,case,dead_tail", [
    (16384, 16, 32, "uniform", False),
    (16384, 16, 32, "hot", False),
    (16384, 16, 32, "skew", True),
    (16384, 16, 32, "none", False),
    (16384, 8, 32, "uniform", False),
    (16384, 8, 32, "hot", True),
    (8192, 32, 16, "hot", True),
])
def test_ep32_and_v24_tables_bitwise(T, EL, world, case, dead_tail):
    """Bitwise equality of `v2_tables` vs `prep_v2_tables_ref` across EP32 (T=16384, EL=16 & EL=8) and EP16,
    for V2.3 baseline, V2.4 `flat_out + skip_zt`, and V2.4 `m4 + flat_out + skip_zt` (with n_m4_c always EVEN!)."""
    es = 2 * EL
    x = _edge_rows(T, M.HIDDEN, seed=T + EL + 5)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=T + EL + 7)
    live = (torch.arange(T) < (T * 3 // 4 + 13)).float() if dead_tail else torch.ones(T, dtype=torch.float32)
    pkt = V2.pack_x8_routes_ref(x, tw, tid)
    _, _, _, w_unp = V2.unpack_x8_routes_ref(pkt, M.HIDDEN)
    aff = E.local_affinities(w_unp * live[:, None], tid, es, EL)
    nmb_ = V2.nmb(T, EL)

    assert V2.v2_layout(T, EL, world, nmb_, m4=True)["MAX_M2"] == EL // 2 + 4
    wloads_2b, wloads_m4 = None, None
    for flat_out, skip_zt, m4 in (
        (False, False, False), (True, True, False), (True, True, True), (False, True, True),
    ):
        want, st = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_out, skip_zt=skip_zt, m4=m4)
        got = V2.prep_v2_tables_ref(pkt, live, es, EL, world=world, nmb_=nmb_, packed=True,
                                    flat_out=flat_out, skip_zt=skip_zt, m4=m4)
        diff = P.tables_equal(got, want, names=V2.TABLE_NAMES)
        assert all(v is None for v in diff.values()), (T, EL, world, case, flat_out, skip_zt, m4, diff)
        if skip_zt:
            assert int(want["cnt"][0, 12]) == 0
        if m4:
            # Guaranteed EVEN n_m4_c -> zero m4_tail1 (cnt[0, 11] == 0)!
            assert int(want["cnt"][0, 11]) == 0 and st["n_m4_c"] % 2 == 0
            assert st["n_m2_c"] <= EL // 2 + 3 < V2.v2_layout(T, EL, world, nmb_, m4=True)["MAX_M2"]
            wloads_m4 = st["weight_loads_per_core"]
        elif not flat_out:
            wloads_2b = st["weight_loads_per_core"]
    # Verify 1408-col padded packet with explicit route_off matches bit-for-bit (both flat_out=True and ct!)
    pkt1408 = V2.pack_x8_routes_ref(x, tw, tid, pw_override=1408)
    for flat_1408 in (True, False):
        want1408, _ = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_1408, skip_zt=True, m4=True)
        got1408 = V2.prep_v2_tables_ref(pkt1408, live, es, EL, world=world, nmb_=nmb_, packed=True,
                                        flat_out=flat_1408, skip_zt=True, m4=True, route_off=M.HIDDEN // 2 + 2)
        diff1408 = P.tables_equal(got1408, want1408, names=V2.TABLE_NAMES)
        assert all(v is None for v in diff1408.values()), (flat_1408, diff1408)
    if case == "hot":
        assert wloads_m4 < wloads_2b, f"M4 should cut weight loads on hot routing: {wloads_m4} vs {wloads_2b}"


def _emulate_v24_kernel(x_in, w_gu_v2, c_gu, w_dn_v2, c_dn, tabs, H, I, x_mode="fp8", wlay="r1",
                        m4=False, static_pre=True):
    """Exact CPU emulation of moe_prefill_v24_nki._prefill_v24 (M4 + M2 + S1, static_pre, Phase-2)."""
    EL = w_gu_v2.shape[0]
    KH, KD = H // PMAX, I // PMAX
    if wlay == "v2":
        wg = w_gu_v2.view(torch.uint8).reshape(EL, PMAX, KH, 2 * I).permute(0, 2, 1, 3).reshape(EL, H, 2 * I).view(FD.F8)
        wd = w_dn_v2.view(torch.uint8).reshape(EL, PMAX, KD, H).permute(0, 2, 1, 3).reshape(EL, I, H).view(FD.F8)
    else:
        wg = w_gu_v2.view(EL, H, 2 * I)
        wd = w_dn_v2.view(EL, I, H)

    T = x_in.shape[0]
    q_x, A_x = (V2.unpack_x8_routes_ref(x_in, H)[:2] if x_mode == "fp8" else (None, None))
    NMB = tabs["sdim"].shape[1]
    ZR = T + (NPROG + NMB) * PMAX
    buf = torch.full((ZR + 1, H), 123.0, dtype=torch.bfloat16)
    if static_pre:
        buf[:T + NPROG * PMAX] = 0.0
    buf[ZR] = 0.0

    m2_e, s1_e, hot_meta, blk = tabs["m2_e"], tabs["s1_e"], tabs["hot_meta"], tabs["blk"]
    tt, zt, mt, cnt = tabs["tt"], tabs["zt"], tabs["mt"], tabs["cnt"]
    MAX_M2, MAX_S1, MAX_HOT, MAX_BLK = (m2_e.shape[0] // NPROG, s1_e.shape[0] // NPROG,
                                        hot_meta.shape[0] // NPROG, blk.shape[0] // NPROG)
    B_M4 = 0
    B_M2 = 4 * MAX_HOT if m4 else 0
    B_S1 = B_M2 + 2 * MAX_M2
    NZR = zt.shape[0] // NPROG
    K = cnt.shape[1] - V2.CNT_FIXED
    KGS = E.k_groups(K)
    NG = len(KGS)
    NMTG = (mt.shape[0] // NPROG) // NG

    def run_blk(e: int, r: int):
        xs = blk[r, :, 0].long()
        ts = blk[r, :, 1].long()
        aff_b = tt[ts, 0].view(torch.float32)
        dst_b = tt[ts, 1].long()
        if x_mode == "fp8":
            G = (q_x[xs] @ wg[e].float()) * (c_gu[e].float().repeat_interleave(PMAX)[None, :] * A_x[xs, None])
            h = torch.nn.functional.silu(G[:, :I]) * G[:, I:]
            B, iB = FD.token_scale(h.abs().amax(-1, keepdim=True))
            ye = (FD.q8(h * iB) @ wd[e].float()) * (
                (aff_b[:, None] * B) * c_dn[e].float().repeat_interleave(PMAX)[None, :])
        else:
            ye = FD.expert_pcb_tok(x_in[xs], wg[e].float().t(), c_gu[e], wd[e].float().t(), c_dn[e], aff_b)
        buf[dst_b] = ye.bfloat16()

    for p in range(NPROG):
        if m4 and int(cnt[0, 8]):
            assert int(cnt[0, 11]) == 0
            n_m4 = 2 * int(cnt[0, 9]) + 2 * int(cnt[0, 10])
            for u in range(n_m4):
                e = int(hot_meta[p * MAX_HOT + u, 0])
                for q in range(4):
                    run_blk(e, p * MAX_BLK + B_M4 + 4 * u + q)
        if int(cnt[0, 0]):
            n_m2 = 2 * int(cnt[0, 1]) + 2 * int(cnt[0, 2]) + int(cnt[0, 3])
            for u in range(n_m2):
                e = int(m2_e[p * MAX_M2 + u, 0])
                run_blk(e, p * MAX_BLK + B_M2 + 2 * u + 0)
                run_blk(e, p * MAX_BLK + B_M2 + 2 * u + 1)
        if int(cnt[0, 4]):
            n_s1 = 2 * int(cnt[0, 5]) + 2 * int(cnt[0, 6]) + int(cnt[0, 7])
            for u in range(n_s1):
                e = int(s1_e[p * MAX_S1 + u, 0])
                run_blk(e, p * MAX_BLK + B_S1 + u)
        if not static_pre:
            for i in range(int(cnt[0, 12])):
                buf[zt[p * NZR + i].long()] = 0.0

    for p in range(NPROG):
        for g, kg in enumerate(KGS):
            for c in range(int(cnt[0, V2.CNT_FIXED + g])):
                row = (p * NG + g) * NMTG + c
                orows = mt[row, :, 0].long()
                trows = mt[row, :, 1].long()
                s0 = tt[trows, 0].long()
                nl_ = tt[trows, 1].long()
                acc = torch.zeros(PMAX, H, dtype=torch.float32)
                for i in range(kg):
                    idx_i = torch.where(i < nl_, s0 + i, torch.full_like(s0, ZR))
                    acc += buf[idx_i].float()
                buf[orows] = acc.bfloat16()
    return buf


@pytest.mark.parametrize("case,world,m4,flat_out,static_pre,x_mode", [
    ("uniform", 16, False, True, True, "fp8"),
    ("hot", 16, True, True, True, "fp8"),
    ("skew", 32, True, True, True, "fp8"),
    ("hot", 32, True, False, True, "fp8"),
    ("all", 16, True, True, True, "fp8"),
    ("padded", 16, True, True, True, "fp8"),
    ("none", 32, True, False, True, "fp8"),
    ("sparse3", 16, True, True, True, "fp8"),
    ("hot", 16, True, True, True, "bf16"),
    ("skew", 16, False, False, False, "fp8"),
])
def test_v24_end_to_end_numerical_emulation(case, world, m4, flat_out, static_pre, x_mode):
    T = 1024 if world == 32 else 512
    EL, es = 8, 16
    H, I = M.HIDDEN, M.INTER
    w = _fp8_experts(EL, H, I, seed=142 + world)
    pc = FD.pc_weights(w)
    wg, cg, wd, cd = V2.v2_pc_forms(pc, wlay="r1")
    x = _edge_rows(T, H, seed=155 + world)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=155 + world)
    x_in = V2.pack_x8_routes_ref(x, tw, tid, pw_override=1408 if (world == 16 and flat_out) else None) if x_mode == "fp8" else x
    tw_eff = V2.unpack_x8_routes_ref(x_in, H)[3] if x_mode == "fp8" else tw
    aff = E.local_affinities(tw_eff, tid, es, EL)
    nmb_ = V2.nmb(T, EL) if case != "all" else E.stage_buckets(T, EL)[-1]
    tabs, _ = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_out, skip_zt=static_pre, m4=m4)
    buf = _emulate_v24_kernel(x_in, wg, cg, wd, cd, tabs, H, I, x_mode=x_mode, wlay="r1",
                              m4=m4, static_pre=static_pre)
    got = buf[:T] if flat_out else E.routed_rows(buf[:T + 256], T, world)
    ref = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        assert _rel(got, ref) < 3e-3


def test_v24_p1408_packet_and_shared_own_add():
    T, H, IS = 512, M.HIDDEN, 640
    x = _edge_rows(T, H, seed=211)
    tw, tid = E.self_test_routing(T, 16, 0, "skew", seed=212)
    pkt1408 = V2.pack_x8_routes_ref(x, tw, tid, pw_override=1408)
    assert tuple(pkt1408.shape) == (T, 1408)
    assert bool((pkt1408[:, V2.pkt_cols(H):].view(torch.uint16) == 0).all())
    bits = pkt1408.view(torch.int16).int() & 0xFFFF
    assert not bool(((bits & 0x7F80) == 0x7F80).any())
    pkt0 = V2.pack_x8_routes_ref(x, tw, tid)
    assert torch.equal(pkt1408[:, :V2.pkt_cols(H)], pkt0)

    # Shared expert CPU fallback + IMPLS registration
    g = torch.Generator().manual_seed(213)
    sg = (torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16()
    su = (torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16()
    sd = (torch.randn(IS, H, generator=g) / IS ** 0.5).bfloat16()
    sgw = (torch.randn(1, H, generator=g) / H ** 0.5).bfloat16()
    routed = torch.randn(T, H, generator=g).bfloat16()
    ref_sh = M.shared_expert_torch(x, sg, su, sd, sgw)
    ref_add = (routed.float() + ref_sh.float()).to(torch.bfloat16)
    got_sh = V2.shared_own_nki(x, sg, su, sd, sgw)
    got_add = V2.shared_own_add(x, routed, sg, su, sd, sgw)
    assert torch.equal(got_sh, ref_sh) and torch.equal(got_add, ref_add)
    fn_reg = M.IMPLS["shared_expert"]["nki_own"]
    assert getattr(fn_reg, "own_rows", False) is True and getattr(fn_reg, "nki_own_add", False) is True
    assert V2.IMPL_V24 in M.IMPLS["routed_experts"]


def test_v24_env_switch_and_program_b05(monkeypatch):
    monkeypatch.delenv(CFG_MOD.PREFILL_MOE_ENV, raising=False)
    monkeypatch.delenv(CFG_MOD.MOE_X8_ENV, raising=False)
    assert CFG_MOD.pd_prefill_impls()["moe_routed"] == "fp8_esplit_pd"
    assert CFG_MOD.pd_prefill_impls()["moe_shared"] == "torch_own"

    monkeypatch.setenv(CFG_MOD.PREFILL_MOE_ENV, "v24")
    im = CFG_MOD.pd_prefill_impls()
    # V2.5 keeps torch_own (beat nki_own by 6-9 us on j513/j514)
    assert im["moe_routed"] == V2.IMPL_V24 and im["moe_shared"] == "torch_own"

    cfg = SimpleNamespace(hidden_size=256, hc_count=4, rms_norm_eps=1e-6)
    for world in (16, 32):
        ecfg = CFG_MOD.EngineConfig(
            layers=(0, 1), tp=4, ep=world, world=world, dp_mode="split",
            tp_collective="reduce_scatter_all_gather", prefill_buckets=(2048,),
            context_buckets=(2048,), granularity="layer",
            impls=dict(CFG_MOD.DEFAULT_IMPLS, moe_routed=V2.IMPL_V24, moe_shared="torch_own"),
        )
        assert V2.uses_v24(ecfg) and V2.uses(ecfg)
        b = PG._Builder(ecfg, cfg, "prefill")
        b.moe_prefill("L0", 0, 1)
        b.moe_prefill("L1", 1, 1)
        expected = ["moe_router", "all_gather", "moe_map", "moe_experts", "reduce_scatter", "moe_shared", "moe_epilogue"]
        assert [s.kind for s in b.st] == expected * 2
        regs = PG.group_regions(b.st, "layer", final_outputs=("L0.my", "L1.my"))
        V2.check_regions(regs)
        r0 = regs[0].stages
        ag_idx = [i for i, s in enumerate(r0) if s.kind == "all_gather"]
        rs_idx = [i for i, s in enumerate(r0) if s.kind == "reduce_scatter"]
        assert len(ag_idx) == 1 and len(rs_idx) == 1 and ag_idx[0] < rs_idx[0]
        assert not (set(r0[ag_idx[0]].writes) & {rd for s in r0[rs_idx[0]:] for rd in s.reads})

    # Opt-in nki_own still fuses moe_epilogue into moe_shared (6 stages/layer)
    ecfg_nki = CFG_MOD.EngineConfig(
        layers=(0,), tp=4, ep=16, world=16, dp_mode="split",
        tp_collective="reduce_scatter_all_gather", prefill_buckets=(2048,),
        context_buckets=(2048,), granularity="layer",
        impls=dict(CFG_MOD.DEFAULT_IMPLS, moe_routed=V2.IMPL_V24, moe_shared="nki_own"),
    )
    b_nki = PG._Builder(ecfg_nki, cfg, "prefill")
    b_nki.moe_prefill("L0", 0, 1)
    assert [s.kind for s in b_nki.st] == ["moe_router", "all_gather", "moe_map", "moe_experts", "reduce_scatter", "moe_shared"]


def test_v24_nki_sdk233_static_audit_and_bir_budget():
    v24_src = (OPS_DIR / "moe_prefill_v24_nki.py").read_text()
    prep_src = (OPS_DIR / "moe_prep_v2_nki.py").read_text()
    tree = ast.parse(v24_src, filename="moe_prefill_v24_nki.py")
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "skip" not in attrs
    assert "nc_n_gather" not in attrs and "nc_n_gather" not in names
    assert "power" not in attrs and "abs_max" not in attrs
    assert "SRC_TAG" in names and "__qualname__" in attrs
    assert "/dev/shm" not in v24_src
    assert not re.search(r"\bif\s+p\s*==", v24_src)
    n_fori = sum(1 for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fori_loop")
    n_pair = sum(1 for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "compute_pair")
    n_single = sum(1 for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "compute_single")
    assert n_fori <= 12, f"V2.4 BIR bloat risk: {n_fori} fori_loops"
    assert 2 * n_pair + n_single <= 18, f"V2.4 BIR bloat risk: {2 * n_pair + n_single} GEMM sites"
    assert '"dn": 0' in v24_src
    # Verify EP32 SBUF OOM fix + V2.5 tight MAX_M2 & fused build_blk_pair in moe_prep_v2_nki.py
    assert "NB_SRB = 1 if TH > 4096 else 2" in prep_src and "NB_DSB = 1 if TH > 8192 else 2" in prep_src
    assert "def build_blk_pair(" in prep_src and "MAX_M2 = (EL // 2 + 4) if m4 else MAX_M2_FULL" in prep_src


def test_bench_moe_prefill_v24_smoke(tmp_path):
    import json
    import subprocess
    import sys

    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_moe_prefill_v24 as B24

    src = Path(B24.__file__).read_text()
    tree = ast.parse(src, filename=B24.__file__)
    strs = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and not n.value.startswith("Track B2")]
    assert not any("/dev/shm" in s or "NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1" in s for s in strs)

    h = B24._add_synthetic_shared({"gate": torch.zeros(M.N_EXPERTS, M.HIDDEN)}, 1)
    assert tuple(h["sh_gate"].shape) == (M.HIDDEN, B24.I_SHARED)

    rows = [
        dict(name="selftest_k1_v24", part="selftest", key="L1", ok=True),
        dict(name="ag_pkt", part="time", set="one", max_us=340.0, med_us=335.0),
        dict(name="rs_exact", part="time", set="one", max_us=510.0, med_us=500.0),
        dict(name="v2_fp8_r1", part="time", set="L15 text", max_us=2250.0, med_us=1900.0),
        dict(name="v24_pre_r1", part="time", set="L15 text", max_us=1550.0, med_us=1300.0),
        dict(name="v24_m4_pre_r1", part="time", set="L15 text", max_us=1420.0, med_us=1200.0),
        dict(name="v25_m4_pre_r1", part="time", set="L15 text", max_us=1350.0, med_us=1150.0),
        dict(name="composed_v2", part="time", set="L15 text", max_us=3300.0, med_us=2950.0),
        dict(name="composed_v24_pre", part="time", set="L15 text", max_us=2400.0, med_us=2150.0),
        dict(name="composed_v24_m4_pre", part="time", set="L15 text", max_us=2280.0, med_us=2050.0),
        dict(name="composed_v25_opt", part="time", set="L15 text", max_us=2150.0, med_us=1950.0),
    ]
    (tmp_path / B24.ROWS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    S = B24.summarize(tmp_path)
    assert S["selftest_ok"] is True
    assert S["per_set"]["L15 text"]["save_composed_v24_pre_48L_ms"] == round(48 * 900.0 / 1e3, 2)
    assert S["per_set"]["L15 text"]["save_composed_v25_opt_48L_ms"] == round(48 * 1150.0 / 1e3, 2)
    cp = subprocess.run([sys.executable, "-m",
                         "merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v24",
                         "--summarize", str(tmp_path)],
                        capture_output=True, text=True, check=True)
    assert "V24_MOE_SUMMARY" in cp.stdout


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("variant,T,case,world,flat_out,m4,pw", [
    ("v24_pre_r1", 256, "uniform", 16, True, False, None),
    ("v24_m4_pre_r1", 1024, "hot", 16, True, True, None),
    ("v25_base_r1", 256, "uniform", 16, False, False, None),
    ("v25_base_pre_r1", 256, "uniform", 16, True, False, None),
    ("v25_m4_pre_r1", 1024, "hot", 16, True, True, 1408),
    ("v25_m4_pre_r1", 512, "skew", 32, False, True, None),
    ("v25_kouter_pre_r1", 256, "uniform", 16, True, False, None),
    ("v24_bf16_pre_r1", 256, "uniform", 16, True, False, None),
])
def test_v24_experts_nki_simulator(variant, T, case, world, flat_out, m4, pw):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24

    EL, es = 8, 16
    w = _fp8_experts(EL, M.HIDDEN, M.INTER, seed=T + 191)
    pc = FD.pc_weights(w)
    x = _edge_rows(T, M.HIDDEN, seed=T + 191)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=T + 191)
    x_in = V2.pack_x8_routes_ref(x, tw, tid, pw_override=pw) if V2.XMODE[variant] == "fp8" else x
    tw_eff = V2.unpack_x8_routes_ref(x_in, M.HIDDEN)[3] if V2.XMODE[variant] == "fp8" else tw
    skip_zt = V2.V24_ZMODE[variant] == "static_pre"
    tabs, _ = V2.v2_tables(E.local_affinities(tw_eff, tid, es, EL), world=world,
                           flat_out=flat_out, skip_zt=skip_zt, m4=m4)
    forms = V2.v2_pc_forms(pc, wlay=V2.WLAY[variant])
    raw = _sim_v2_raw(KV24.V24_VARIANTS[variant], (x_in, *forms, *V2.table_args(tabs)))
    buf = torch.from_numpy(np.asarray(raw, dtype=np.float32))
    got = buf[:T] if flat_out else E.routed_rows(buf[:T + 256], T, world)
    ref = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        assert _rel(got, ref) < 5e-3


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
def test_v24_k1_k2_shared_nki_simulator():
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2

    S, H, IS = 256, M.HIDDEN, 640
    x = _edge_rows(S, H, seed=301)
    gate = (torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(302)) * 0.1).bfloat16()
    gt = P.gate_t(gate)
    p0 = torch.from_numpy(np.asarray(_sim_v2_raw(KPV2.ROUTE_VARIANTS["k1_v2"], (x, gt))).view(np.uint16).copy())
    p24 = torch.from_numpy(np.asarray(_sim_v2_raw(KPV2.ROUTE_VARIANTS["k1_v24"], (x, gt))).view(np.uint16).copy())
    assert torch.equal(p0, p24)
    p1408 = torch.from_numpy(
        np.asarray(_sim_v2_raw(KPV2.ROUTE_VARIANTS["k1_v24_p1408"], (x, gt))).view(np.uint16).copy())
    assert p1408.shape == (S, 1408) and torch.equal(p1408[:, :p0.shape[1]], p0) and bool((p1408[:, p0.shape[1]:] == 0).all())

    # K2_v24_pre & K2_v24_m4_pre bitwise vs v2_tables
    T, EL, es, world = 512, 16, 16, 16
    x2 = _edge_rows(T, H, seed=303)
    tw, tid = E.self_test_routing(T, EL, es, "hot", seed=303)
    live = (torch.arange(T) < 420).float().view(T, 1)
    src = V2.pack_x8_routes_ref(x2, tw, tid)
    _, _, _, w_unp = V2.unpack_x8_routes_ref(src, H)
    aff = E.local_affinities(w_unp * live, tid, es, EL)
    nmb_ = V2.nmb(T, EL)
    e0 = torch.tensor([[es]], dtype=torch.int32)
    sdim = torch.zeros(1, nmb_, dtype=torch.int32)
    wd_sh = torch.zeros(world, EL, dtype=torch.int32)
    src1408 = V2.pack_x8_routes_ref(x2, tw, tid, pw_override=1408)
    for kname, src_in, flat_o, m4 in (
        ("k2_v24_pre", src, True, False),
        ("k2_v24_pre_ct", src, False, False),
        ("k2_v24_m4_pre", src, True, True),
        ("k2_v24_m4_pre_ct", src, False, True),
        ("k2_v24_m4_p1408", src1408, True, True),
        ("k2_v24_m4_p1408_ct", src1408, False, True),
    ):
        want, _ = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_o, skip_zt=True, m4=m4)
        outs = _sim_v2_raw(KPV2.PREP_VARIANTS[kname], (src_in, live, e0, sdim, wd_sh))
        got = {n: torch.from_numpy(np.asarray(outs[i], dtype=np.int32).copy()) for i, n in enumerate(V2.TABLE_NAMES[:8])}
        diff = P.tables_equal(got, want, names=V2.TABLE_NAMES[:8])
        assert all(v is None for v in diff.values()), (kname, diff)

    # shared_own_add NKI simulator
    g = torch.Generator().manual_seed(305)
    sg = (torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16()
    su = (torch.randn(H, IS, generator=g) / H ** 0.5).bfloat16()
    sd = (torch.randn(IS, H, generator=g) / IS ** 0.5).bfloat16()
    sgw = (torch.randn(1, H, generator=g) / H ** 0.5).bfloat16()
    routed = torch.randn(S, H, generator=g).bfloat16()
    raw_sh = _sim_v2_raw(KV24.SHARED_VARIANTS["shared_own_add"], (x, routed, sg, su, sd, sgw))
    got_sh = torch.from_numpy(np.asarray(raw_sh, dtype=np.float32))
    ref_sh = (routed.float() + M.shared_expert_torch(x, sg, su, sd, sgw).float())
    assert bool(torch.isfinite(got_sh).all()) and _rel(got_sh, ref_sh) < 5e-3


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("T,EL,world", [(8192, 32, 16), (16384, 16, 32)], ids=["EP16_T8192", "EP32_T16384"])
def test_v24_and_ep32_nki_lowering_and_oob(T, EL, world, tmp_path, monkeypatch):
    """Compile V2.4 + EP32 kernels at served shapes (EP16 T=8192 EL=32 AND EP32 T=16384 EL=16); assert 0 oob_is_err=false."""
    import ml_dtypes
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    H, I, IS = M.HIDDEN, M.INTER, 640
    PW = V2.pkt_cols(H)
    pkt = np.zeros((T, PW), ml_dtypes.bfloat16)
    wg = np.zeros((EL, H * 2 * I), np.uint8).view(ml_dtypes.float8_e4m3)
    wd = np.zeros((EL, I * H), np.uint8).view(ml_dtypes.float8_e4m3)
    cg = np.ones((EL, 2 * I // PMAX), np.float32)
    cd = np.ones((EL, H // PMAX), np.float32)
    tw, tid = E.self_test_routing(T, EL, 0, "uniform", seed=1)
    live = np.ones((T, 1), np.float32)
    e0 = np.array([[0]], np.int32)
    sdim = np.zeros((1, V2.nmb(T, EL)), np.int32)
    wd_sh = np.zeros((world, EL), np.int32)

    pkt1408 = np.zeros((T, 1408), ml_dtypes.bfloat16)
    for kname, p_in in (
        ("k2_v2", pkt), ("k2_v24_pre", pkt), ("k2_v24_pre_ct", pkt), ("k2_v24_m4_pre", pkt),
        ("k2_v24_m4_pre_ct", pkt), ("k2_v24_m4_p1408", pkt1408), ("k2_v24_m4_p1408_ct", pkt1408),
    ):
        d = tmp_path / f"{kname}_{T}"
        d.mkdir(parents=True, exist_ok=True)
        _, mlir = TE._lower(KPV2.PREP_VARIANTS[kname], [p_in, live, e0, sdim, wd_sh], d, monkeypatch)
        assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0

    for vname, m4, p_in in (
        ("v25_base_pre_r1", False, pkt), ("v25_m4_pre_r1", True, pkt),
        ("v25_m4_kouter_pre_r1", True, pkt1408 if world == 16 else pkt),
    ):
        tabs, _ = V2.v2_tables(E.local_affinities(tw, tid, 0, EL), world=world, nmb_=V2.nmb(T, EL),
                               flat_out=(world != 16), skip_zt=True, m4=m4)
        tab_np = [v.numpy() for v in V2.table_args(tabs)]
        d = tmp_path / f"{vname}_{T}"
        d.mkdir(parents=True, exist_ok=True)
        _, mlir = TE._lower(KV24.V24_VARIANTS[vname], [p_in, wg, cg, wd, cd] + tab_np, d, monkeypatch)
        assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0

    if world == 16:
        for k1name in ("k1_v24", "k1_v24_p1408"):
            d_k1 = tmp_path / k1name
            d_k1.mkdir(parents=True, exist_ok=True)
            _, mlir1 = TE._lower(KPV2.ROUTE_VARIANTS[k1name],
                                 [np.zeros((512, H), ml_dtypes.bfloat16), np.zeros((H, M.N_EXPERTS), ml_dtypes.bfloat16)],
                                 d_k1, monkeypatch)
            assert mlir1.count("oob_is_err=true") > 0 and mlir1.count("oob_is_err=false") == 0

        d_sh = tmp_path / "shared_own_add"
        d_sh.mkdir(parents=True, exist_ok=True)
        _, mlirs = TE._lower(KV24.SHARED_VARIANTS["shared_own_add"],
                             [np.zeros((512, H), ml_dtypes.bfloat16), np.zeros((512, H), ml_dtypes.bfloat16),
                              np.zeros((H, IS), ml_dtypes.bfloat16), np.zeros((H, IS), ml_dtypes.bfloat16),
                              np.zeros((IS, H), ml_dtypes.bfloat16), np.zeros((1, H), ml_dtypes.bfloat16)],
                             d_sh, monkeypatch)
        assert mlirs.count("oob_is_err=false") == 0
