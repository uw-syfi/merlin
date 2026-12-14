"""The PD prefill engine's routed-expert arm "fp8_esplit_pd" (plan 55): plan 54's expert-split kernel fed by plan 55's
device router and table prep, inside plan 48's sequence-parallel MoE world block (engine/program.py `moe_prefill`,
moe_shared "torch_own": the routed BF16 rows go to the reduce-scatter, the whole shared expert runs on the rank's own
rows after it).

Per layer, its own region (one layer's three NKI kernels per region: NCC_INLA001, and j231's two same-shaped kernel
sets in one NEFF sharing output storage), exchange (a):
  ag       the world all-gather of the rank's own S rows -> rows [T, H] (as today)
  router   K1 (moe_prep.route_records) on the own rows -> records [S, 20] fp32 (top-10 ids as floats, weights)
  rec_ag   the records' world all-gather -> [T, 20]; the weights x moe_live (a pad row gets no routed work: K2 drops
           zero-weight assignments, so pad rows never enter an expert's rows or the stage)
  map      K2 (moe_prep.prep_tables) -> the esplit tables of the rank's E_L experts, stage NMB = `nmb(T, E_L)`
  experts  es_dr (moe_esplit) on rows -> [T + 256, H] BF16 in the chunk-tail layout (`moe_esplit.out_layout`)
  rs       the reduce-scatter of the whole buffer -> [S + 256 / world, H]; the rank's rows are the first S
           (program.world_block tail=True)
Weights: decode_pd.fused_device_weights (the x8pc operands f_gate_t / f_e0 / f_w_gu / f_c_gu / f_w_dn / f_c_dn, the
checkpoint's block-scaled expert bytes dropped: same HBM as fp8_ws_dq's).

j240 (bench_moe_prep, plan 55 J1, ranks in lockstep): this composed block 2,341-3,098 us against fp8_ws_dq + the XLA
router + RS 4,587-5,572 (0.48-0.61) at T = 8192 EP16, layers 1 / 40, random / text rows.

Stage NMB (the multi-expert tokens' fp32 stage, 128 rows a block): `moe_esplit.stage_buckets`'s skewed bucket,
T / 32 + 8 (264 at T = 8192: 33,792 rows, the stage 348 MB fp32). A layer whose multi-expert assignments on one rank
pass 128 NMB - 10 (> 4 local experts per token over all T rows) clamps in bounds and computes those rows wrong
(flagged in cnt[0, 2]); j240's routes needed 72 at most (text and random, layers 1 / 40, every rank).

The arm has no moe_block form (`routed_esplit_pd` raises): moe_shared own_rows engines are prefill-only.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

IMPL = "fp8_esplit_pd"
TABLES = E.TABLE_NAMES  # hdr idx tt zt mt cnt sdim
TOP_K = 10
# engine-start self-test tolerances
TOL_W = 1e-4     # K1 weights vs the XLA router's, max abs
TIE_REL = 2e-5   # a K1 id differing from the XLA router's passes only as an XLA-side tie (host fp32 logit gap)
# es_dr vs its host emulation: rel < ES_TOL, every row < ES_ROW_TOL. j237: rank 8's experts (layer 1, T 512 padded)
# gave rel 5.3e-3 against es_self_test's default 5e-3 (row max 1.8e-2; j240 the same, deterministic). The dr mode
# re-quantizes h to E4M3 per token, so any silu difference flips roundings: on the host a 2^-12 relative silu
# perturbation alone moves the emulation by 4.0e-3 at rank 8 (3.0e-3 at rank 0), 2^-10 by 6.5e-3 (5.3e-3).
ES_TOL, ES_ROW_TOL = 1e-2, 0.1
# the arm's world block vs fp8_ws_dq's on the same own rows (each rank's S rows after the reduce-scatter): j240's
# composed vs base 0.058-0.063 (x8pc vs block-scaled numerics: es_dr vs the fp32 reference ~0.06, ws_dq ~0.003)
LAYER_TOL = 0.065


def uses(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == IMPL


def nmb(T: int, EL: int) -> int:
    return E.stage_buckets(T, EL)[1]


# ------------------------------------------------------------------------------------------ the world block's pieces
def route(x_own, w: dict):
    """K1: own rows [S, H] BF16 -> records [S, 20] fp32."""
    return P.route_records(x_own.contiguous(), w["f_gate_t"])


def live_records(rec, live):
    """Gathered records [T, 20] with the weights times moe_live [T] (0.0: no routed work for the row)."""
    return torch.cat([rec[:, :TOP_K], rec[:, TOP_K:] * live.to(rec.dtype)[:, None]], 1)


def tables(rec, w: dict, world: int) -> tuple:
    """K2: gathered records [T, 20] -> the esplit tables (TABLES order; sdim the shape-only stage operand)."""
    T, EL = rec.shape[0], w["f_w_gu"].shape[0]
    L = P.layout(T, EL, world, nmb(T, EL))  # moe_prep.shape_args' operands, made in the graph on the device
    sdim = torch.zeros(1, L["NMB"], dtype=torch.int32, device=rec.device)
    wd = torch.zeros(L["W"], L["EL"], dtype=torch.int32, device=rec.device)
    o = P.prep_tables(rec, w["f_e0"], sdim, wd)
    return tuple(o[n] for n in TABLES[:6]) + (sdim,)


def experts(rows, w: dict, tabs) -> torch.Tensor:
    """es_dr on the gathered rows [T, H] -> [T + 256, H] BF16 in the chunk-tail layout."""
    kern = E._KERNELS["es_dr"][E.NPROG]
    return kern(rows.contiguous(), w["f_w_gu"], w["f_c_gu"], w["f_w_dn"], w["f_c_dn"], *tabs)[0]


def check_layout(T: int, world: int, EL: int) -> None:
    """The shapes the arm takes (moe_prep.layout raises otherwise): T % 256 == 0, T / 256 and T / world powers of
    two, E_L % 8 == 0."""
    P.layout(T, EL, world, nmb(T, EL))


def check_regions(regions) -> None:
    """One layer's esplit kernels per region (j231: two same-shaped NKI kernel sets in one NEFF can share output
    storage; the self-test runs the one-layer form)."""
    for r in regions:
        n = sum(s.name.endswith(".moe.experts") for s in r.stages)
        if n > 1:
            raise ValueError(f"moe_routed {IMPL!r}: region {r.name} holds {n} layers' esplit kernels; the arm runs "
                             "one layer per region (granularity op / mixer / layer)")


# ------------------------------------------------------------------------------------------ registration
def routed_esplit_pd(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """The routed_experts registry entry: the arm runs only as the prefill world block's kernel stages
    (engine/program.py `moe_prefill`, sequence parallel, moe_shared own_rows; those engines build no decode program),
    never through moe_block."""
    raise NotImplementedError(f"moe_routed {IMPL!r} runs only in the prefill world block (program.moe_prefill)")


routed_esplit_pd.fp8_native = True
routed_esplit_pd.esplit_pd = True  # engine/program.py moe_prefill: the world block's kernel stages
IMPLS = {IMPL: routed_esplit_pd}
M.IMPLS["routed_experts"].update(IMPLS)


# ------------------------------------------------------------------------------------------ engine-start self-test
def _tie_check(x, gate, tid, rid) -> tuple:
    """(rows whose ids differ and are not an XLA-side tie, the largest relative host-logit gap at the differing
    positions, rows whose ids differ): host fp32 logits of the BF16 rows and gate."""
    rows = (tid != rid).any(1).nonzero().flatten()
    if not len(rows):
        return 0, 0.0, 0
    lg = x[rows].float() @ gate.float().t()
    a, b = lg.gather(1, tid[rows].long()), lg.gather(1, rid[rows].long())
    gap = (a - b).abs().max(1).values / b.abs().max(1).values.clamp_min(1e-30)
    return int((gap > TIE_REL).sum()), float(gap.max()), int(len(rows))


def self_test(w_dev: dict, device, world: int, rank: int, T: int, ag, rs, ar, log=print) -> dict:
    """Device checks of the arm before serving, on every rank (all must call it: collectives), on the first converted
    layer (decode_pd._HOST_TEST: its host operands, the checkpoint's block-scaled bytes, the gate) and its device
    operands w_dev; ag / rs / ar: the world all-gather / reduce-scatter / all-reduce (program.py's):
      k1     K1 on S = T / world random own rows vs the XLA router (torch_topk_first) on the device: top-10 ids in order
             (a differing row only as an XLA-side tie, host fp32 logit gap <= TIE_REL), weights <= TOL_W;
      k2     K2 on the records of T random rows routed on the host, rows from T / 4 + 17 on dead (moe_live 0.0): every
             table bitwise equal to moe_prep.prep_tables_ref;
      es_dr  moe_esplit.es_self_test at T uniform and 512 padded: rel < ES_TOL, rows < ES_ROW_TOL (and vs fp32 < 0.1);
      layer  the arm's world block (this module's pieces, the serving region's form) vs fp8_ws_dq's (XLA router ->
             ws_dq -> reduce-scatter) on random own rows: each rank's S rows rel <= LAYER_TOL.
    A failure on any rank raises on every rank (a world all-reduce of the failure count)."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as WS

    h = decode_pd._HOST_TEST
    assert h, "fp8_esplit_pd self-test: no host operands (weights.py keeps the first converted layer's)"
    t0 = time.time()
    gate, es = h["gate"], int(h["es"])
    EL, H = h["wpc"]["w_gu_pc"].shape[0], h["wpc"]["w_gu_pc"].shape[1]
    S = T // world
    check_layout(T, world, EL)
    res, fails = dict(T=T, world=world, nmb=nmb(T, EL)), []
    router = M.IMPLS["moe_router"]["torch_topk_first"]
    gate_d = gate.to(device)

    def guard(name, fn):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001 - every rank reaches the agreement below
            tb = traceback.extract_tb(e.__traceback__)[-4:]
            res[name] = dict(error=f"{type(e).__name__}: {str(e)[:900]}",
                             at=[f"{Path(f.filename).name}:{f.lineno} {f.line}" for f in tb])
            fails.append(name)

    # k1: own rows
    def k1():
        x = torch.randn(S, H, generator=torch.Generator().manual_seed(11 + rank)).to(torch.bfloat16)
        xd = x.to(device)
        rec = rt.compile(route)(xd, w_dev).cpu()
        tw, tid, _ = rt.compile(lambda a, g: router(a, g))(xd, gate_d)
        tw, tid = tw.cpu().float(), tid.cpu().long()  # to the host first: no eager dtype cast on the device
        rid = rec[:, :TOP_K].long()
        non_tie, gap, differ = _tie_check(x, gate, rid, tid)
        same = rid == tid
        wmax = float((rec[:, TOP_K:] - tw).abs()[same.all(1)].max()) if bool(same.all(1).any()) else 0.0
        r = dict(rows=S, rows_differ=differ, non_tie=non_tie, gap_max=gap, w_maxabs=wmax)
        if non_tie or wmax > TOL_W or not bool(torch.isfinite(rec).all()):
            raise RuntimeError(f"K1 vs the XLA router: {r}")
        return r

    # k2: gathered records of T rows (host routes), a dead tail
    def k2():
        x = torch.randn(T, H, generator=torch.Generator().manual_seed(12)).to(torch.bfloat16)
        tw, tid, _ = router(x.float(), gate.float())
        live = (torch.arange(T) < T // 4 + 17).float()
        rec = P.pack_records(tw.float() * live[:, None], tid)
        ref = P.prep_tables_ref(rec, es, EL, world, nmb(T, EL))
        dev = rt.compile(lambda r_, w: tables(r_, w, world))(rec.to(device), w_dev)
        diff = P.tables_equal(dict(zip(TABLES, dev)), ref, names=TABLES[:6])
        bad = {n: v for n, v in diff.items() if v is not None}
        r = dict(rows=T, live=int(live.sum()), tables_differ=bad, stage_rows=int(ref["cnt"][0, 2]))
        if bad:
            raise RuntimeError(f"K2 vs prep_tables_ref: {r}")
        return r

    def es_dr():
        wq = {k: h["ref"][k] for k in decode_pd.DROP_KEYS} | {"expert_start": es}
        out = E.es_self_test(wq, h["wpc"], device, "es_dr", [(T, "uniform"), (512, "padded")], log=lambda *_: None,
                             tol_emul=ES_TOL, row_tol_emul=ES_ROW_TOL)
        return [{k: r[k] for k in ("T", "case", "rel", "row_rel_max", "rel_fp32")} for r in out]

    def layer():
        x = torch.randn(S, H, generator=torch.Generator().manual_seed(13 + rank)).to(torch.bfloat16).to(device)
        live = torch.ones(T, dtype=torch.float32).to(device)
        wq = M.to_device({k: h["ref"][k] for k in decode_pd.DROP_KEYS} | {"expert_start": es}, device)

        def arm(x_own, lv, w):
            rows = ag(x_own)
            tabs = tables(live_records(ag(route(x_own, w)), lv), w, world)
            return rs(experts(rows, w, tabs))[:x_own.shape[0]]

        def base(x_own, lv, g, w):
            rows = ag(x_own)
            tw, tid, _ = router(rows, g)
            return rs(WS.routed_fp8_ws_dq(rows, tw * lv[:, None], tid, w, None, es).to(rows.dtype))

        # to the host, then fp32 (j245: an eager .float() of a device tensor raised "Expected self.dtype() ==
        # dst.dtype()" on every rank)
        ya = rt.compile(arm)(x, live, w_dev).cpu().float()
        yb = rt.compile(base)(x, live, gate_d, wq).cpu().float()
        rel = float((ya - yb).norm() / yb.norm().clamp_min(1e-30))
        r = dict(rows=int(ya.shape[0]), rel=rel, finite=bool(torch.isfinite(ya).all()))
        if not (r["finite"] and r["rows"] == S and rel <= LAYER_TOL):
            raise RuntimeError(f"the arm's world block vs fp8_ws_dq's: {r} (limit {LAYER_TOL})")
        return r

    guard("k1", k1)
    guard("k2", k2)
    guard("es_dr", es_dr)
    guard("layer", layer)  # collectives: every rank runs it, whatever failed before
    n = rt.compile(lambda t: ar(t))(torch.tensor([float(len(fails))]).to(device)).cpu()
    res.update(secs=round(time.time() - t0, 1), fails=fails, ranks_failed_sum=float(n[0]))
    if float(n[0]) > 0:
        raise RuntimeError(f"moe_routed {IMPL!r} self-test failed on {float(n[0]):.0f} check(s) over the world; "
                           f"rank {rank}: {res}")
    log(f"moe_routed {IMPL!r} self-test passed: " + ", ".join(
        f"{k} {res[k]}" for k in ("k1", "k2", "es_dr", "layer")))
    return res
