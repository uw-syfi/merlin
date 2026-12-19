"""CPU tests of the P/D prefill routed MoE `fp8_prefill_v24` (`ops/moe_prefill_v2.py` with the K1 / K2 kernels of
`ops/moe_prep_v2_nki.py` and the V2.4 / V2.5 experts kernels of `ops/moe_prefill_v24_nki.py`; the served V2.6 arm
`v26_p2_m4` has its own tests in test_moe_prefill_v26.py).

Covers:
  1. The single-AG packed FP8+route packet (`pack_x8_routes_ref` / `unpack_x8_routes_ref`): zero BF16 NaN/Inf
     bit patterns, bit-exact E4M3 + scale A + int32 IDs, weight max abs error < 2e-5 (< TOL_W).
  2. Static AST & source safety audits enforcing Neuron SDK 2.33 guardrails (B01-B15) on the kernel sources.
  3. The partition-major `v2_pc_forms` layout against the decode's v2 operands.
  4. Bitwise equality between the host builder `v2_tables` and K2's emulation `prep_v2_tables_ref` (EP16 / EP32,
     M4, flat and chunk-tail outputs, moe_live dead tails); the V2.4 experts emulation against
     `routed_v2_reference`; program.py's world block (one AG, one RS, B05 / j298 safe, the opts' kernels).
  5. T=4096 window config, profiles and the coarse prefill regions (j231 `check_regions`, B05 liveness).
  6. Optional NKI simulator + neuronx-cc lowering tests (auto-skipped on a CPU-only host without nki).
"""

from __future__ import annotations

import ast
import os
import re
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

NPROG = 2
PMAX = 128
OPS_DIR = Path(__file__).resolve().parents[1] / "ops"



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


# ==================================================================================================== 2. SDK 2.33 audit
def test_moe_prep_v2_nki_sdk233_static_safety_audit():
    """Enforce Neuron SDK 2.33 / Trainium2 safety rules on the K1 / K2 kernel source (moe_prep_v2_nki.py)."""
    name = "moe_prep_v2_nki.py"
    prep_src = (OPS_DIR / name).read_text()
    # Syntax check via AST parse & inspect actual code AST nodes (not docstrings/comments)
    tree = ast.parse(prep_src, filename=name)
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
    assert "/dev/shm" not in prep_src, f"{name} touches /dev/shm!"
    # Plan 62 hand-off core_barriers in moe_prep_v2_nki
    for buf_name in ("cnt", "tt", "hot_meta"):
        assert f"core_barrier(data={buf_name}" in prep_src, f"missing Plan 62 hand-off barrier on {buf_name}"


# ==================================================================================================== 3. Weight layout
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


# ==================================================================================================== 4. NKI simulator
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
def test_k1_v24_nki_simulator():
    """Run the served K1 `k1_v24` (packed FP8 + top-10 routes) directly in nki.simulate and verify zero NaN/Inf +
    exact packing against the host packet."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2

    S, H = 256, M.HIDDEN
    x = _edge_rows(S, H, seed=31)
    gate = (torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(32)) * 0.1).bfloat16()
    gt = P.gate_t(gate)
    raw = _sim_v2_raw(KPV2.ROUTE_VARIANTS["k1_v24"], (x, gt))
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


# ==================================================================================================== 5. V2.4 tables
@pytest.mark.parametrize("T,EL,world,case,dead_tail", [
    (16384, 16, 32, "uniform", False),
    (16384, 16, 32, "hot", False),
    (16384, 16, 32, "skew", True),
    (16384, 16, 32, "none", False),
    (16384, 8, 32, "uniform", False),
    (16384, 8, 32, "hot", True),
    (8192, 32, 16, "hot", True),
    (16384, 32, 16, "uniform", False),
    (16384, 32, 16, "hot", True),
    (16384, 32, 16, "skew", True),
    (16384, 32, 16, "none", False),
])
def test_ep32_and_v24_tables_bitwise(T, EL, world, case, dead_tail):
    """Bitwise equality of `v2_tables` vs `prep_v2_tables_ref` across EP32 (T=16384, EL=16 & EL=8) and EP16, for
    the K2 kernels the engine runs: `k2_v24_pre_ct` / `k2_v24_pre` (skip_zt, chunk-tail / flat) and
    `k2_v24_m4_pre` / `k2_v24_m4_pre_ct` (m4 + skip_zt, with n_m4_c always EVEN!)."""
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
        (False, True, False), (True, True, False), (True, True, True), (False, True, True),
    ):
        want, st = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_out, skip_zt=skip_zt, m4=m4)
        got = V2.prep_v2_tables_ref(pkt, live, es, EL, world=world, nmb_=nmb_,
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
    if case == "hot":
        assert wloads_m4 < wloads_2b, f"M4 should cut weight loads on hot routing: {wloads_m4} vs {wloads_2b}"


def _emulate_v24_kernel(x_in, w_gu, c_gu, w_dn, c_dn, tabs, H, I, m4=False):
    """Exact CPU emulation of moe_prefill_v24_nki._prefill_v24 with the served specs' x_mode "fp8", wlay "r1" and
    zero_mode "static_pre" (M4 + M2 + S1, Phase-2)."""
    EL = w_gu.shape[0]
    wg = w_gu.view(EL, H, 2 * I)
    wd = w_dn.view(EL, I, H)

    T = x_in.shape[0]
    q_x, A_x = V2.unpack_x8_routes_ref(x_in, H)[:2]
    NMB = tabs["sdim"].shape[1]
    ZR = T + (NPROG + NMB) * PMAX
    buf = torch.full((ZR + 1, H), 123.0, dtype=torch.bfloat16)
    buf[:T + NPROG * PMAX] = 0.0
    buf[ZR] = 0.0

    m2_e, s1_e, hot_meta, blk = tabs["m2_e"], tabs["s1_e"], tabs["hot_meta"], tabs["blk"]
    tt, mt, cnt = tabs["tt"], tabs["mt"], tabs["cnt"]
    MAX_M2, MAX_S1, MAX_HOT, MAX_BLK = (m2_e.shape[0] // NPROG, s1_e.shape[0] // NPROG,
                                        hot_meta.shape[0] // NPROG, blk.shape[0] // NPROG)
    B_M4 = 0
    B_M2 = 4 * MAX_HOT if m4 else 0
    B_S1 = B_M2 + 2 * MAX_M2
    K = cnt.shape[1] - V2.CNT_FIXED
    KGS = E.k_groups(K)
    NG = len(KGS)
    NMTG = (mt.shape[0] // NPROG) // NG

    def run_blk(e: int, r: int):
        xs = blk[r, :, 0].long()
        ts = blk[r, :, 1].long()
        aff_b = tt[ts, 0].view(torch.float32)
        dst_b = tt[ts, 1].long()
        G = (q_x[xs] @ wg[e].float()) * (c_gu[e].float().repeat_interleave(PMAX)[None, :] * A_x[xs, None])
        h = torch.nn.functional.silu(G[:, :I]) * G[:, I:]
        B, iB = FD.token_scale(h.abs().amax(-1, keepdim=True))
        ye = (FD.q8(h * iB) @ wd[e].float()) * (
            (aff_b[:, None] * B) * c_dn[e].float().repeat_interleave(PMAX)[None, :])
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


@pytest.mark.parametrize("case,world,m4,flat_out", [
    ("uniform", 16, False, True),
    ("hot", 16, True, True),
    ("skew", 32, True, True),
    ("hot", 32, True, False),
    ("all", 16, True, True),
    ("padded", 16, True, True),
    ("none", 32, True, False),
    ("sparse3", 16, True, True),
    ("skew", 16, False, False),
    ("hot", 16, True, False),
])
def test_v24_end_to_end_numerical_emulation(case, world, m4, flat_out):
    T = 1024 if world == 32 else 512
    EL, es = 8, 16
    H, I = M.HIDDEN, M.INTER
    w = _fp8_experts(EL, H, I, seed=142 + world)
    pc = FD.pc_weights(w)
    wg, cg, wd, cd = V2.v2_pc_forms(pc, wlay="r1")
    x = _edge_rows(T, H, seed=155 + world)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=155 + world)
    x_in = V2.pack_x8_routes_ref(x, tw, tid)
    tw_eff = V2.unpack_x8_routes_ref(x_in, H)[3]
    aff = E.local_affinities(tw_eff, tid, es, EL)
    nmb_ = V2.nmb(T, EL) if case != "all" else E.stage_buckets(T, EL)[-1]
    tabs, _ = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_out, skip_zt=True, m4=m4)
    buf = _emulate_v24_kernel(x_in, wg, cg, wd, cd, tabs, H, I, m4=m4)
    got = buf[:T] if flat_out else E.routed_rows(buf[:T + 256], T, world)
    ref = V2.routed_v2_reference(x, tw_eff, tid, pc, es)
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if not bool(dead.all()):
        assert _rel(got, ref) < 3e-3


def test_v24_registration_and_program_b05():
    """fp8_prefill_v24 is the one routed impl the glue registers (with torch_own's shared expert: V2.5 beat nki_own
    by 6-9 us on j513/j514); program.py's world block has one AG before the experts and one RS after, with the
    gathered packet dead before the RS (B05), at EP16 and EP32; a step-granularity region is refused."""
    assert V2.IMPLS == {V2.IMPL_V24: V2.routed_prefill_v24}
    assert M.IMPLS["routed_experts"][V2.IMPL_V24] is V2.routed_prefill_v24
    for flag in ("fp8_native", "prefill_v2", "prefill_v2_x8", "prefill_v24"):
        assert getattr(V2.routed_prefill_v24, flag) is True, flag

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
        assert len(regs) == 2 and regs[0].sig == regs[1].sig
        V2.check_regions(regs)
        r0 = regs[0].stages
        ag_idx = [i for i, s in enumerate(r0) if s.kind == "all_gather"]
        rs_idx = [i for i, s in enumerate(r0) if s.kind == "reduce_scatter"]
        assert len(ag_idx) == 1 and len(rs_idx) == 1 and ag_idx[0] < rs_idx[0]
        assert not (set(r0[ag_idx[0]].writes) & {rd for s in r0[rs_idx[0]:] for rd in s.reads})
        with pytest.raises(ValueError, match="V2 MoE kernels"):
            V2.check_regions(PG.group_regions(b.st, "step", final_outputs=("L1.my",)))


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


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("variant,T,case,world,flat_out,m4", [
    ("v25_ovl_pre_r1", 256, "uniform", 16, True, False),
    ("v25_ovl_pre_r1", 512, "skew", 16, False, False),
])
def test_v24_experts_nki_simulator(variant, T, case, world, flat_out, m4):
    """The V2.5 experts kernel the engine self-tests the served V2.6 arm against (`V26_CONTROL`), in nki.simulate,
    against `routed_v2_reference`."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24

    assert variant == V2.V26_CONTROL
    EL, es = 8, 16
    w = _fp8_experts(EL, M.HIDDEN, M.INTER, seed=T + 191)
    pc = FD.pc_weights(w)
    x = _edge_rows(T, M.HIDDEN, seed=T + 191)
    tw, tid = E.self_test_routing(T, EL, es, case, seed=T + 191)
    x_in = V2.pack_x8_routes_ref(x, tw, tid)
    tw_eff = V2.unpack_x8_routes_ref(x_in, M.HIDDEN)[3]
    tabs, _ = V2.v2_tables(E.local_affinities(tw_eff, tid, es, EL), world=world,
                           flat_out=flat_out, skip_zt=True, m4=m4)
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
def test_k2_v24_nki_simulator():
    """The K2 kernels the engine runs (served `k2_v24_m4_pre_ct`, flat `k2_v24_m4_pre` at world != 16, and the
    V2.6 self-test's control tables `k2_v24_pre_ct` / `k2_v24_pre`) in nki.simulate, bitwise vs `v2_tables`."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2

    H = M.HIDDEN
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
    for kname, flat_o, m4 in (
        ("k2_v24_pre", True, False),
        ("k2_v24_pre_ct", False, False),
        ("k2_v24_m4_pre", True, True),
        ("k2_v24_m4_pre_ct", False, True),
    ):
        want, _ = V2.v2_tables(aff, world=world, nmb_=nmb_, flat_out=flat_o, skip_zt=True, m4=m4)
        outs = _sim_v2_raw(KPV2.PREP_VARIANTS[kname], (src, live, e0, sdim, wd_sh))
        got = {n: torch.from_numpy(np.asarray(outs[i], dtype=np.int32).copy()) for i, n in enumerate(V2.TABLE_NAMES[:8])}
        diff = P.tables_equal(got, want, names=V2.TABLE_NAMES[:8])
        assert all(v is None for v in diff.values()), (kname, diff)


@pytest.mark.skipif(not _has_nki(), reason="nki not installed on CPU-only host")
@pytest.mark.parametrize("T,EL,world", [(8192, 32, 16), (16384, 32, 16), (16384, 16, 32)],
                         ids=["EP16_T8192", "EP16_T16384", "EP32_T16384"])
def test_v24_and_ep32_nki_lowering_and_oob(T, EL, world, tmp_path, monkeypatch):
    """Lower K1 `k1_v24`, the K2 kernels and the V2.5 control experts kernel at served shapes (EP16 T=8192, EP16
    T=16384 S=1024, EP32 T=16384): every access oob_is_err=true, 0 oob_is_err=false."""
    import ml_dtypes
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE

    H, I = M.HIDDEN, M.INTER
    S_OWN = T // world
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

    for kname in ("k2_v24_pre", "k2_v24_pre_ct", "k2_v24_m4_pre", "k2_v24_m4_pre_ct"):
        d = tmp_path / f"{kname}_{T}_{EL}"
        d.mkdir(parents=True, exist_ok=True)
        _, mlir = TE._lower(KPV2.PREP_VARIANTS[kname], [pkt, live, e0, sdim, wd_sh], d, monkeypatch)
        assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0

    vname = V2.V26_CONTROL  # v25_ovl_pre_r1 (non-M4 tables)
    tabs, _ = V2.v2_tables(E.local_affinities(tw, tid, 0, EL), world=world, nmb_=V2.nmb(T, EL),
                           flat_out=(world != 16), skip_zt=True, m4=False)
    tab_np = [v.numpy() for v in V2.table_args(tabs)]
    d = tmp_path / f"{vname}_{T}_{EL}"
    d.mkdir(parents=True, exist_ok=True)
    _, mlir = TE._lower(KV24.V24_VARIANTS[vname], [pkt, wg, cg, wd, cd] + tab_np, d, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0

    if world == 16:
        d_k1 = tmp_path / f"k1_v24_{S_OWN}"
        d_k1.mkdir(parents=True, exist_ok=True)
        _, mlir1 = TE._lower(KPV2.ROUTE_VARIANTS["k1_v24"],
                             [np.zeros((S_OWN, H), ml_dtypes.bfloat16),
                              np.zeros((H, M.N_EXPERTS), ml_dtypes.bfloat16)],
                             d_k1, monkeypatch)
        assert mlir1.count("oob_is_err=true") > 0 and mlir1.count("oob_is_err=false") == 0


# ==================================================================================================== 6. T=4096 regions
def test_r3_t4096_config_profiles_and_coarse_prefill_regions():
    """Verify T=4096 (W=8) window config, profiles, the coarse prefill granularity `gdn_layer` (and `layer`), j231
    `check_regions` and B05 collective liveness across every region of 48L+MTP."""
    from merlin.serving.qwen3_8_flash_next.service import profiles as PROF

    # 1. Window mode config allows T = 4096 (2 windows/rank at tp=4, Tw=512) and rejects non-multiples; the served
    # pools' kernel set (PD_PREFILL_200M_IMPLS) at region granularity "gdn_layer"
    assert "PD_PREFILL_4C_MTP_FP8KV_T4096" in PROF.PROFILES
    assert "AGENTX_PD16_200M_B24_K3_T4096" in PROF.PROFILES
    p4k = PROF.PROFILES["PD_PREFILL_4C_MTP_FP8KV_T4096"]
    assert p4k.prefill_buckets == (4096,) and p4k.max_batch_tokens == 16384
    assert p4k.num_blocks == 31000 and p4k.num_slots == 24 and p4k.snapshot_bank == 64 and p4k.host_kv_thp is True
    ecfg_4k = CFG_MOD.EngineConfig(**p4k.engine_kwargs())
    assert ecfg_4k.prefill_buckets == (4096,) and ecfg_4k.granularity == "gdn_layer"
    assert ecfg_4k.impls["moe_routed"] == V2.IMPL_V24 and ecfg_4k.impls["gdn_prefill"] == "nki_wy_fused"

    dep_4k = PROF.PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    pps = dep_4k.pool_profiles()
    assert len(pps) == 3 and pps[0][1].prefill_buckets == (4096,) and pps[1][1].prefill_buckets == (4096,)

    # Reject non-multiple of tp * Tw = 2048
    with pytest.raises(ValueError, match="multiple"):
        CFG_MOD.EngineConfig(**(p4k.engine_kwargs() | {"prefill_buckets": (2560,)}))

    # 2. Full 48-layer + MTP + MTP_FRONT_KEY coarse-region structure, check_regions (j231), and B05 liveness audit!
    cfg = SimpleNamespace(
        hidden_size=2560, hc_count=4, rms_norm_eps=1e-6,
        gdn_num_k_heads=16, gdn_num_v_heads=48, gdn_k_dim=128, gdn_v_dim=128, gdn_conv_kernel=4,
        eos_token_id=248044, ngram_size=3, heads_per_ngram=8, ple_conv_dilation=2, ple_conv_state_len=4,
    )
    weights = {
        "layers": {
            i: ({"kind": "qsa"} if (i + 1) % 4 == 0 else ({"kind": "gdn", "ple": {}} if i == 1 else {"kind": "gdn"}))
            for i in range(48)
        },
        "mtp": {"kind": "qsa"},
    }
    st_tgt = PG.build_stages(ecfg_4k, cfg, weights, "prefill")
    st_mtp = PG.build_mtp_stages(ecfg_4k, cfg, weights, "mtp_prefill")
    st_mfront = PG.build_mtp_stages(ecfg_4k, cfg, weights, "mtp_prefill", front_only=True)

    coll_kinds = {"all_gather", "reduce_scatter", "all_reduce", "all_to_all"}
    expected_counts = {  # (target, MTP, MTP front-only) regions; a28bb868 with j754's env builds the same
        "layer": (111, 7, 2),
        "gdn_layer": (75, 7, 2),
    }
    for g, (exp_t, exp_m, exp_mf) in expected_counts.items():
        regs_t = PG.group_regions(st_tgt, g, final_outputs=("next_ids", "L47.out"))
        regs_m = PG.group_regions(st_mtp, g, final_outputs=("mtp.next_ids",))
        regs_mf = PG.group_regions(st_mfront, g, final_outputs=("mtp.next_ids",))
        assert (len(regs_t), len(regs_m), len(regs_mf)) == (exp_t, exp_m, exp_mf), (
            g, len(regs_t), len(regs_m), len(regs_mf))
        V2.check_regions(regs_t)
        V2.check_regions(regs_m)
        V2.check_regions(regs_mf)
        # Preserve split-DP final head seg 0 | seg 1 cut and MTP split_front NCC_ISCH907 cut!
        assert any(s.name == "lm_head.ag" for s in regs_t[-1].stages)
        assert not any(s.name == "lm_head" for s in regs_t[-1].stages)
        assert len(regs_mf) == 2 and any(s.name == "Lmtp.qsa_front" for s in regs_mf[1].stages)
        # Strict B05 collective liveness check on EVERY region: no collective output read at/after a later collective!
        for r in regs_t + regs_m + regs_mf:
            c_pos = [idx for idx, s in enumerate(r.stages) if s.kind in coll_kinds]
            for j in range(len(c_pos) - 1):
                outs_c = set(r.stages[c_pos[j]].writes)
                later_reads = {rd for s in r.stages[c_pos[j + 1]:] for rd in s.reads}
                assert not (outs_c & later_reads), f"B05 violation in {g} region {r.name}: {outs_c & later_reads}"


# The served opts (engine/config.moe_v24_opts): the chunk-tail output at EP16 (the served pools), flat elsewhere.
SERVED_OPTS = {
    16: dict(m4=True, flat_out=False, flat_ag=True, ovl=True, k1="k1_v24", k2="k2_v24_m4_pre_ct",
             k2_d="k2_v24_m4_pre_ct_d", exp="v26_p2_m4", v26="p2_m4"),
    32: dict(m4=True, flat_out=True, flat_ag=True, ovl=True, k1="k1_v24", k2="k2_v24_m4_pre",
             k2_d="k2_v24_m4_pre_d", exp="v26_p2_m4", v26="p2_m4"),
}


def test_v24_program_wiring_and_control_kernel_invariants(monkeypatch):
    """program.py's fp8_prefill_v24 world block follows `engine/config.moe_v24_opts` (here the served opts at EP16
    and EP32): the K1 / K2 / experts variants, the flat (1D) packet all-gather, the flat or chunk-tail experts output
    and the RS tail slice; every opts kernel name is a K2 spec / served V2.6 arm; the V2.5 control kernel
    `v25_ovl_pre_r1` keeps its registration and AST invariants (no `oob_mode.skip`, no SBUF allocs inside
    `fori_loop` bodies)."""
    # 1. Every served opts kernel name exists
    prep_tree = ast.parse((OPS_DIR / "moe_prep_v2_nki.py").read_text(), filename="moe_prep_v2_nki.py")
    prep_node = next(
        n.value for n in prep_tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PREP_SPECS" for t in n.targets)
    )
    prep_keys = {ast.literal_eval(k) for k in prep_node.keys}
    for opts in SERVED_OPTS.values():
        assert opts["k2"] in prep_keys and opts["k2_d"] in prep_keys
        assert opts["exp"] in V2.V26_SERVED and opts["k1"] == "k1_v24"

    # 2. program.py wiring: k1/k2/exp variants, flat_ag 1D reshape, and world_block tail == (not flat_out)
    cfg = SimpleNamespace(hidden_size=16, hc_count=4, rms_norm_eps=1e-6)
    seen = {}
    monkeypatch.setattr(V2, "route_pack", lambda xo, w, variant: (
        seen.__setitem__("k1", variant) or torch.arange(xo.shape[0] * 32, dtype=xo.dtype).reshape(xo.shape[0], 32)))
    monkeypatch.setattr(V2, "tables_v2", lambda pkt, lv, w, world, variant: (
        seen.update(k2=variant, pkt_shape=tuple(pkt.shape)) or tuple(torch.zeros(1) for _ in V2.TABLE_NAMES)))
    monkeypatch.setattr(V2, "experts_v2", lambda pkt, w, tabs, variant, flat_out=False: (
        seen.update(exp=variant, flat_out=flat_out)
        or torch.zeros(pkt.shape[0] + (0 if flat_out else 256), 16, dtype=pkt.dtype)))
    monkeypatch.setattr(PG, "_all_gather", lambda t, scope="tp": (
        seen.__setitem__("ag_shape", tuple(t.shape))
        or (t.repeat(seen["world"]) if t.ndim == 1 else t.repeat(seen["world"], 1))))
    monkeypatch.setattr(PG, "_reduce_scatter", lambda t, scope="world": (
        seen.__setitem__("rs_rows", t.shape[0]) or t[:t.shape[0] // seen["world"]]))

    for world, opts in SERVED_OPTS.items():
        monkeypatch.setattr(CFG_MOD, "moe_v24_opts", lambda world_, env=None, opts=opts: dict(opts))
        seen.clear()
        seen["world"] = world
        ecfg = CFG_MOD.EngineConfig(
            layers=(0,), tp=4, ep=world, world=world, dp_mode="split",
            tp_collective="reduce_scatter_all_gather", prefill_buckets=(2048,),
            context_buckets=(2048,), granularity="layer",
            impls=dict(CFG_MOD.DEFAULT_IMPLS, moe_routed=V2.IMPL_V24, moe_shared="torch_own"),
        )
        b = PG._Builder(ecfg, cfg, "prefill")
        b.moe_prefill("L0", 0, 1)
        S = 16
        env = {"L0.mx": torch.zeros(S, 16, dtype=torch.bfloat16), "w.L0.moe": {},
               "moe_live": torch.ones(world * S), "positions": torch.arange(S * 4)}
        for s in b.st[:5]:
            s.fn(env)
        assert seen["k1"] == opts["k1"] and seen["k2"] == opts["k2"] and seen["exp"] == opts["exp"]
        assert seen["flat_out"] is opts["flat_out"]
        assert seen["ag_shape"] == ((S * 32,) if opts["flat_ag"] else (S, 32))
        assert seen["pkt_shape"] == (world * S, 32)
        assert seen["rs_rows"] == world * S + (0 if opts["flat_out"] else 256)
        assert env["L0.my_r"].shape == (S, 16)
        # Verify tail slicing flag directly on the reduce_scatter stage
        env["L0.moe.part"] = torch.zeros(world * (S + 1), 16, dtype=torch.bfloat16)
        b.st[4].fn(env)
        assert env["L0.my_r"].shape == ((S + 1, 16) if opts["flat_out"] else (S, 16))

    # 3. The V2.5 control kernel's registration & AST invariants on moe_prefill_v24_nki.py
    name = V2.V26_CONTROL
    assert name == "v25_ovl_pre_r1" and name in V2.VARIANTS and name in V2.CORRECT
    assert V2.XMODE[name] == "fp8" and V2.WLAY[name] == "r1"
    assert V2.V24_M4[name] is False and V2.V24_ZMODE[name] == "static_pre"
    v24_src = (OPS_DIR / "moe_prefill_v24_nki.py").read_text()
    tree = ast.parse(v24_src, filename="moe_prefill_v24_nki.py")
    assert "skip" not in {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    specs_node = next(
        n.value for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "V24_SPECS" for t in n.targets)
    )
    specs = {
        ast.literal_eval(k): {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
        for k, v in zip(specs_node.keys, specs_node.values)
    }
    assert specs[name] == dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False,
                               m4=False, k_outer=False, decouple_dst=True, p2_pipe=True, ovl=True)
    pf_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_prefill_v24")
    loop_bodies = {"bucket_m4", "m4_body", "bucket_m2", "m2_body", "m2_tail1",
                   "bucket_s1", "s1_body", "s1_tail1", "zero_body", "p2_body"}
    for c in ast.walk(pf_fn):
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "fori_loop":
            assert isinstance(c.args[2], ast.Name) and c.args[2].id in loop_bodies
    for fn in (n for n in ast.walk(pf_fn) if isinstance(n, ast.FunctionDef) and n.name in loop_bodies):
        for c in ast.walk(fn):
            if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "ndarray"
                    and any(kw.arg == "buffer" and isinstance(kw.value, ast.Attribute) and kw.value.attr == "sbuf"
                            for kw in c.keywords)):
                raise AssertionError(f"SBUF allocation inside fori_loop body {fn.name}")
    if _has_nki():
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24

        qnames = [fn.__qualname__ for fn in KV24.V24_VARIANTS.values()]
        assert len(qnames) == len(set(qnames))
        assert name in KV24.V24_VARIANTS
