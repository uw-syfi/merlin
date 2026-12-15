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

Arm "fp8_esplit_pd8" (plan 72, IMPL8; the served default stays IMPL): the same block with FP8 dispatch and K2 v2, in
the order that lets K2 run under the rows' all-gather:
  router   K1 v2 (moe_prep_nki "k1x8") on the own rows -> K1's records and the rows' FP8 payload [S, H / 2 + 2] BF16
           (each row's E4M3 bytes of x / A, then A's fp32 bits: es_dr's own x-side quantization, done once by the
           row's owner; `moe_prep.x8_payload_ref`)
  rec_ag   the records' all-gather (x moe_live), issued first
  ag       the payload's all-gather -> rows8 [T, H / 2 + 2] (21 MB at T 8192 instead of 42), made to follow the
           records' (`after_records`: neuronx-cc otherwise issues it first on its one CC stream)
  map      K2 v2 (X8_PREP) on the records: needs only rec_ag, so neuronx-cc may run it under the payload's gather
  experts  es_dr8 on rows8: es_dr's x side reads A and the E4M3 bytes instead of quantizing BF16 rows
  rs       as above
Outputs are bitwise the arm's (the engine-start self-test `self_test_x8` checks every piece and the whole block
against it on every rank).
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
IMPL8 = "fp8_esplit_pd8"  # plan 72: FP8 dispatch + K2 v2 (not served by default)
X8_PREP = "k2v2"  # IMPL8's table prep (moe_prep_nki.PREP_VARIANTS)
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
# Plan 62: the self-test's "skew" check reruns the arm's world block with K2's program 0 delayed before its count row
# (moe_prep_nki "k2_d", ~3 ms) and requires the served block's bytes: with K2's hand-off barriers (cnt, tt) es_dr's
# program 1 cannot read a stale count row whatever the skew; without them it would run other trip counts (an LNC2
# hang or other rows).
SKEW_SELF_TEST = True


def uses(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") in (IMPL, IMPL8)


def uses_x8(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == IMPL8


def nmb(T: int, EL: int) -> int:
    return E.stage_buckets(T, EL)[1]


# ------------------------------------------------------------------------------------------ the world block's pieces
def route(x_own, w: dict):
    """K1: own rows [S, H] BF16 -> records [S, 20] fp32."""
    return P.route_records(x_own.contiguous(), w["f_gate_t"])


def live_records(rec, live):
    """Gathered records [T, 20] with the weights times moe_live [T] (0.0: no routed work for the row)."""
    return torch.cat([rec[:, :TOP_K], rec[:, TOP_K:] * live.to(rec.dtype)[:, None]], 1)


def tables(rec, w: dict, world: int, variant: str = "k2") -> tuple:
    """K2: gathered records [T, 20] -> the esplit tables (TABLES order; sdim the shape-only stage operand); variant: a
    moe_prep_nki.PREP_VARIANTS name (the served "k2"; the self-test's skew check "k2_d")."""
    T, EL = rec.shape[0], w["f_w_gu"].shape[0]
    L = P.layout(T, EL, world, nmb(T, EL))  # moe_prep.shape_args' operands, made in the graph on the device
    sdim = torch.zeros(1, L["NMB"], dtype=torch.int32, device=rec.device)
    wd = torch.zeros(L["W"], L["EL"], dtype=torch.int32, device=rec.device)
    o = P.prep_tables(rec, w["f_e0"], sdim, wd, variant=variant)
    return tuple(o[n] for n in TABLES[:6]) + (sdim,)


def experts(rows, w: dict, tabs) -> torch.Tensor:
    """es_dr on the gathered rows [T, H] -> [T + 256, H] BF16 in the chunk-tail layout."""
    kern = E._KERNELS["es_dr"][E.NPROG]
    return kern(rows.contiguous(), w["f_w_gu"], w["f_c_gu"], w["f_w_dn"], w["f_c_dn"], *tabs)[0]


# ------------------------------------------------------------------------------------------ IMPL8's pieces (plan 72)
def route8(x_own, w: dict) -> tuple:
    """K1 v2: own rows [S, H] BF16 -> (records [S, 20] fp32 (K1's), the FP8 payload [S, H / 2 + 2] BF16)."""
    return P.route_records_x8(x_own.contiguous(), w["f_gate_t"])


def after_records(pay_own, rec):
    """The payload [S, H / 2 + 2] BF16 bit for bit, made to depend on the gathered records rec [T, 20] (K1's, before
    moe_live): neuronx-cc issues a region's collectives on one CC stream in an order of its own, and with K1 v2's two
    outputs ready together it put the payload's all-gather first (the compile-only probe): the records' gather, and
    K2 v2 behind it, would wait for the payload's. Row 0 of the payload XOR (rec[0, 0]'s fp32 sign bit) - an
    expert id as a float, >= 0, so 0 - in an int16 view, by an index_put: the payload's gather can start only after
    the records' (K2 v2 runs under it) and its bytes are the payload's. Compiled (the probe, world 2): the records'
    gather first on Pool's CC stream, one DMA copy of the payload under it (1.3 MB at S 512), the row update, then
    the payload's gather, then K2 v2's instructions; slice_scatter instead lowered to a pad + select pass over the
    whole payload."""
    d = (rec[0:1, 0:1].contiguous().view(torch.int32) >> 31).to(torch.int16)
    pb = pay_own.contiguous().view(torch.int16)
    i0 = torch.zeros(1, dtype=torch.long, device=pb.device)
    return pb.index_put((i0,), pb[0:1] ^ d).view(torch.bfloat16)


def tables8(rec, w: dict, world: int) -> tuple:
    """K2 v2 (X8_PREP): the arm's tables, bitwise (`tables`)."""
    return tables(rec, w, world, X8_PREP)


def experts8(rows8, w: dict, tabs) -> torch.Tensor:
    """es_dr8 on the gathered payload [T, H / 2 + 2] -> es_dr's [T + 256, H] BF16, bitwise."""
    kern = E._KERNELS["es_dr8"][E.NPROG]
    return kern(rows8.contiguous(), w["f_w_gu"], w["f_c_gu"], w["f_w_dn"], w["f_c_dn"], *tabs)[0]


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
            raise ValueError(f"moe_routed {IMPL!r} / {IMPL8!r}: region {r.name} holds {n} layers' esplit kernels; "
                             "the arm runs one layer per region (granularity op / mixer / layer)")


# ------------------------------------------------------------------------------------------ registration
def routed_esplit_pd(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """The routed_experts registry entry: the arm runs only as the prefill world block's kernel stages
    (engine/program.py `moe_prefill`, sequence parallel, moe_shared own_rows; those engines build no decode program),
    never through moe_block."""
    raise NotImplementedError(f"moe_routed {IMPL!r} runs only in the prefill world block (program.moe_prefill)")


routed_esplit_pd.fp8_native = True
routed_esplit_pd.esplit_pd = True  # engine/program.py moe_prefill: the world block's kernel stages


def routed_esplit_pd8(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """IMPL8's registry entry (plan 72): as `routed_esplit_pd`, the prefill world block's stages only."""
    raise NotImplementedError(f"moe_routed {IMPL8!r} runs only in the prefill world block (program.moe_prefill)")


routed_esplit_pd8.fp8_native = True
routed_esplit_pd8.esplit_pd = True
routed_esplit_pd8.esplit_x8 = True  # program.esplit_pd_stages: FP8 dispatch, records gathered first
IMPLS = {IMPL: routed_esplit_pd, IMPL8: routed_esplit_pd8}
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
             ws_dq -> reduce-scatter) on random own rows: each rank's S rows rel <= LAYER_TOL;
      skew   (SKEW_SELF_TEST, plan 62) the arm's world block again with K2's program 0 delayed ("k2_d"): bitwise
             the layer check's output.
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

        def arm(x_own, lv, w, variant="k2"):
            rows = ag(x_own)
            tabs = tables(live_records(ag(route(x_own, w)), lv), w, world, variant)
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
        if SKEW_SELF_TEST:
            ys = rt.compile(lambda x_own, lv, w: arm(x_own, lv, w, "k2_d"))(x, live, w_dev).cpu().float()
            r["skew_bitwise"] = bool(torch.equal(ys, ya))
            if not r["skew_bitwise"]:
                raise RuntimeError(f"the arm's world block with K2's program 0 delayed (k2_d) differs from the "
                                   f"served block's: {int((ys != ya).any(1).sum())} rows (plan 62 hand-off)")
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


# ------------------------------------------------------------------------------------------ IMPL8's self-test (plan 72)
def _x8_rows(n: int, H: int, seed: int) -> torch.Tensor:
    """Random BF16 rows with a zero row (A = 0), a large row and a tiny row (the scale's range)."""
    x = torch.randn(n, H, generator=torch.Generator().manual_seed(seed))
    x[1] = 0
    x[2] *= 3e4
    x[3] *= 1e-20
    return x.to(torch.bfloat16)


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.cpu().contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def self_test_x8(w_dev: dict, device, world: int, rank: int, T: int, ag, rs, ar, log=print) -> dict:
    """IMPL8's device checks before serving, on every rank (collectives), at the served shapes (T world rows, its
    S = T / world own rows), each bitwise against IMPL's path (whose own checks `self_test` runs first):
      k1x8   K1 v2 on S own rows: records == K1's; payload == moe_prep.x8_payload_ref of the rows (host);
      k2v2   K2 v2's tables == K2's (device) == moe_prep.prep_tables_ref, on T records: random host routes with a dead
             tail, and every row on one hot local expert;
      es_dr8 es_dr8 on the payload of T rows == es_dr on the BF16 rows (the same tables), out bytes;
      layer8 IMPL8's world block (the served stage form: K1 v2 -> records' gather -> payload's gather -> K2 v2 ->
             es_dr8 -> reduce-scatter) == IMPL's on the same own rows, each rank's S rows;
      skew8  (SKEW_SELF_TEST) layer8 with K2 v2's program 0 delayed before its count row: the same bytes.
    A failure on any rank raises on every rank (a world all-reduce of the failure count)."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd

    h = decode_pd._HOST_TEST
    assert h, "fp8_esplit_pd8 self-test: no host operands (weights.py keeps the first converted layer's)"
    t0 = time.time()
    gate, es = h["gate"], int(h["es"])
    EL, H = h["wpc"]["w_gu_pc"].shape[0], h["wpc"]["w_gu_pc"].shape[1]
    S = T // world
    check_layout(T, world, EL)
    res, fails = dict(T=T, world=world, prep=X8_PREP), []
    router = M.IMPLS["moe_router"]["torch_topk_first"]

    def guard(name, fn):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001 - every rank reaches the agreement below
            tb = traceback.extract_tb(e.__traceback__)[-4:]
            res[name] = dict(error=f"{type(e).__name__}: {str(e)[:900]}",
                             at=[f"{Path(f.filename).name}:{f.lineno} {f.line}" for f in tb])
            fails.append(name)

    def k1x8():
        x = _x8_rows(S, H, 21 + rank)
        xd = x.to(device)
        rec8, pay8 = (t.cpu() for t in rt.compile(route8)(xd, w_dev))
        rec = rt.compile(route)(xd, w_dev).cpu()
        ref = P.x8_payload_ref(x)
        r = dict(rows=S, rec_rows_differ=int((_bits(rec8) != _bits(rec)).any(1).sum()),
                 pay_rows_differ=int((_bits(pay8) != _bits(ref)).any(1).sum()))
        if r["rec_rows_differ"] or r["pay_rows_differ"] or tuple(pay8.shape) != (S, P.x8_cols(H)):
            raise RuntimeError(f"K1 v2 vs K1 / x8_payload_ref: {r}")
        return r

    def k2v2():
        out = []
        for case in ("random_dead_tail", "hot"):
            if case == "hot":
                tw, tid = E.self_test_routing(T, EL, es, "hot", seed=5)
                rec = P.pack_records(tw.float(), tid)
            else:
                x = torch.randn(T, H, generator=torch.Generator().manual_seed(22)).to(torch.bfloat16)
                tw, tid, _ = router(x.float(), gate.float())
                live = (torch.arange(T) < T // 4 + 17).float()
                rec = P.pack_records(tw.float() * live[:, None], tid)
            ref = P.prep_tables_ref(rec, es, EL, world, nmb(T, EL))
            dev8 = rt.compile(lambda r_, w: tables8(r_, w, world))(rec.to(device), w_dev)
            dev = rt.compile(lambda r_, w: tables(r_, w, world))(rec.to(device), w_dev)
            d_ref = {n: v for n, v in P.tables_equal(dict(zip(TABLES, dev8)), ref, names=TABLES[:6]).items()
                     if v is not None}
            d_k2 = {n: v for n, v in P.tables_equal(dict(zip(TABLES, dev8)), dict(zip(TABLES, dev)),
                                                     names=TABLES[:6]).items() if v is not None}
            r = dict(case=case, rows=T, vs_ref=d_ref, vs_k2=d_k2, stage_rows=int(ref["cnt"][0, 2]),
                     trips=int(ref["cnt"][0, 0]) + 1)
            if d_ref or d_k2:
                raise RuntimeError(f"K2 v2 vs K2 / prep_tables_ref: {r}")
            out.append(r)
        return out

    def es_dr8():
        x = _x8_rows(T, H, 23)
        tw, tid, _ = router(x.float(), gate.float())
        tabs = P.prep_tables_ref(P.pack_records(tw.float(), tid), es, EL, world, nmb(T, EL))
        targs = [tabs[n].to(device) for n in TABLES]
        y8 = rt.compile(lambda p_, w, *t: experts8(p_, w, t))(P.x8_payload_ref(x).to(device), w_dev, *targs).cpu()
        y = rt.compile(lambda x_, w, *t: experts(x_, w, t))(x.to(device), w_dev, *targs).cpu()
        r = dict(rows=T, out_rows_differ=int((_bits(y8) != _bits(y)).any(1).sum()), stage_rows=int(tabs["cnt"][0, 2]))
        if r["out_rows_differ"]:
            raise RuntimeError(f"es_dr8 vs es_dr: {r}")
        return r

    def layer8():
        x = _x8_rows(S, H, 24 + rank).to(device)
        live = torch.ones(T, dtype=torch.float32).to(device)

        def arm(x_own, lv, w):
            rows = ag(x_own)
            tabs = tables(live_records(ag(route(x_own, w)), lv), w, world)
            return rs(experts(rows, w, tabs))[:x_own.shape[0]]

        def arm8(x_own, lv, w, prep=X8_PREP):  # program.esplit_pd_stages' x8 order
            rec_own, pay_own = route8(x_own, w)
            rec_g = ag(rec_own)
            rec = live_records(rec_g, lv)
            rows8 = ag(after_records(pay_own, rec_g))
            tabs = tables(rec, w, world, prep)
            return rs(experts8(rows8, w, tabs))[:x_own.shape[0]]

        ya = rt.compile(arm)(x, live, w_dev).cpu()
        y8 = rt.compile(arm8)(x, live, w_dev).cpu()
        r = dict(rows=int(y8.shape[0]), rows_differ=int((_bits(y8) != _bits(ya)).any(1).sum()),
                 finite=bool(torch.isfinite(y8.float()).all()))
        if r["rows_differ"] or r["rows"] != S or not r["finite"]:
            raise RuntimeError(f"IMPL8's world block vs IMPL's: {r}")
        if SKEW_SELF_TEST:
            ys = rt.compile(lambda x_own, lv, w: arm8(x_own, lv, w, X8_PREP + "_d"))(x, live, w_dev).cpu()
            r["skew_rows_differ"] = int((_bits(ys) != _bits(y8)).any(1).sum())
            if r["skew_rows_differ"]:
                raise RuntimeError(f"IMPL8's world block with K2 v2's program 0 delayed differs: {r}")
        return r

    guard("k1x8", k1x8)
    guard("k2v2", k2v2)
    guard("es_dr8", es_dr8)
    guard("layer8", layer8)  # collectives: every rank runs it, whatever failed before
    n = rt.compile(lambda t: ar(t))(torch.tensor([float(len(fails))]).to(device)).cpu()
    res.update(secs=round(time.time() - t0, 1), fails=fails, ranks_failed_sum=float(n[0]))
    if float(n[0]) > 0:
        raise RuntimeError(f"moe_routed {IMPL8!r} self-test failed on {float(n[0]):.0f} check(s) over the world; "
                           f"rank {rank}: {res}")
    log(f"moe_routed {IMPL8!r} self-test passed (bitwise vs {IMPL!r}): " + ", ".join(
        f"{k} {res[k]}" for k in ("k1x8", "k2v2", "es_dr8", "layer8")))
    return res
