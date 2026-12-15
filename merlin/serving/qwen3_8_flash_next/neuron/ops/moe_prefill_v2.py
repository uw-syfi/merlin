"""Clean-slate FP8 Prefill MoE V2 host tables, emulation, device wrappers, and PD arm (Track 2C).

Registered `moe.IMPLS["routed_experts"]` entries (opt-in via `FLASHNEXT_PREFILL_MOE=v2` / `v2_bf16`):
  - `"fp8_prefill_v2"` (`IMPL`): single-AG packed FP8 dispatch + unified 2-bucket (`M2` + `S1`) V2.3 kernel:
      1. `K1_v2` (`route_pack`) on rank's own `S` rows -> ONE packed `[S, 1328]` BF16 tensor
         (`H` E4M3 bytes + `A` fp32 + 10 int32 expert IDs + 10 `w_hi` BF16 + 10 `w_lo` BF16 + pad).
      2. ONE world `all_gather` -> `pkt [T, 1328]` BF16 (21.76 MB at T=8192 vs 42.66 MB + 2 collectives in
         `fp8_esplit_pd`; strictly respects B05 / j298 since NO tensor from `all_gather` lives past `reduce_scatter`!).
      3. `K2_v2` (`tables_v2`) on `pkt` + `moe_live` -> unified V2.3 tables (`m2_e, s1_e, hot_meta, blk, tt, zt, mt, cnt, sdim`),
         compacting only 37 lists (5 groups of 8) with Plan 62 hand-off barriers.
      4. `moe_prefill_v2` (`experts_v2`, default `v2_fp8_r1`) on `pkt` + native contiguous `r1` FP8 weights ->
         unified BF16 buffer `buf [ZR + 1, H]`, returning contiguous prefix `buf[:T + 256]` (chunk-tail layout).
      5. ONE world `reduce_scatter(buf[:T + 256])[:S]` -> rank's own `S` routed rows (strictly after `pkt` is dead!).
  - `"fp8_prefill_v2_bf16"` (`IMPL_BF16`): BF16 `x` dispatch + `K1` + `K2_v2_rec` + `v2_bf16_r1` (A/B control).

`v2_tables(aff, ...)` builds the exact unified tables on CPU and matches `prep_v2_tables_ref` (K2_v2 emulation)
bitwise on every routing distribution.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

NPROG = 2
PMAX = 128
TOP_K = M.TOP_K
ROUTE_BF16 = 4 * TOP_K
FP = 256
CNT_FIXED = 14

IMPL = "fp8_prefill_v2"
IMPL_BF16 = "fp8_prefill_v2_bf16"
IMPL_V24 = "fp8_prefill_v24"
TABLE_NAMES = ("m2_e", "s1_e", "hot_meta", "blk", "tt", "zt", "mt", "cnt", "sdim")

TOL_W = 1e-4
TIE_REL = 2e-5
V2_TOL, V2_ROW_TOL = 1e-2, 0.1
LAYER_TOL = 0.065
SKEW_SELF_TEST = True

try:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2_nki as KV2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v24_nki as KV24
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_v2_nki as KPV2
    XMODE = {**KV2.V2_XMODE, **KV24.V24_XMODE}
    WLAY = {**KV2.V2_WLAY, **KV24.V24_WLAY}
    ABLATE = {**KV2.V2_ABLATE, **KV24.V24_ABLATE}
    V24_M4 = dict(KV24.V24_M4)
    V24_ZMODE = dict(KV24.V24_ZMODE)
except ImportError:
    KV2 = KV24 = KPV2 = None
    ABLATE = {
        "v2_fp8": None, "v2_bf16": None, "v2_fp8_r1": None, "v2_bf16_r1": None,
        "v2_dma": "dma", "v2_dma_w": "dma_w", "v2_pe": "pe",
        "v24_r1": None, "v24_pre_r1": None, "v24_m4_r1": None, "v24_m4_pre_r1": None,
        "v24_pre_v2": None, "v24_bf16_pre_r1": None,
        "v24_dma": "dma", "v24_dma_w": "dma_w", "v24_pe": "pe",
        "v24_pre_dma": "dma", "v24_pre_pe": "pe", "v24_m4_pre_dma": "dma", "v24_m4_pre_pe": "pe",
        "v25_base_r1": None, "v25_base_pre_r1": None, "v25_m4_r1": None, "v25_m4_pre_r1": None,
        "v25_kouter_pre_r1": None, "v25_m4_kouter_pre_r1": None,
        "v25_m4_pre_dma": "dma", "v25_m4_pre_pe": "pe",
    }
    XMODE = {n: "bf16" if "bf16" in n else "fp8" for n in ABLATE}
    WLAY = {n: "v2" if n in ("v2_fp8", "v2_bf16", "v24_pre_v2") else "r1" for n in ABLATE}
    V24_M4 = {n: ("_m4_" in n) for n in ABLATE if n.startswith(("v24_", "v25_"))}
    V24_ZMODE = {n: ("static_pre" if "_pre_" in n else "swdge_s2") for n in ABLATE if n.startswith(("v24_", "v25_"))}

VARIANTS = tuple(ABLATE)
CORRECT = tuple(n for n in VARIANTS if ABLATE[n] is None)


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    if KV2 is None or KPV2 is None:
        return {}
    all_fns = {**KV2.V2_VARIANTS, **KPV2.ROUTE_VARIANTS, **KPV2.PREP_VARIANTS}
    if KV24 is not None:
        all_fns.update(KV24.V24_VARIANTS)
        all_fns.update(KV24.SHARED_VARIANTS)
    return {n: wrap_nki(nki.jit(fn)) for n, fn in all_fns.items()}


_KERNELS = _make_kernels()


# ==================================================================================================== layout
def pkt_cols(H: int) -> int:
    """Packed BF16 dispatch packet width: H E4M3 bytes + A fp32 + 10 int32 ids + 10 w_hi + 10 w_lo, 16-BF16 aligned."""
    raw = H // 2 + 2 + ROUTE_BF16
    return ((raw + 15) // 16) * 16


def nmb(T: int, EL: int) -> int:
    return E.stage_buckets(T, EL)[1]


def v2_layout(T: int, EL: int, world: int = 1, nmb_: int | None = None, m4: bool = False) -> dict:
    """Static shapes and constants of V2/V2.4 tables and K2_v2/K2_v24 (matches moe_prep_v2_nki._prep_v2)."""
    K_ = E.k_max(EL)
    KGS = E.k_groups(K_)
    NG = len(KGS)
    C, J = E.out_layout(T, world)
    NC = T // (NPROG * PMAX)
    if T % (NPROG * PMAX) or EL % 8 or (C & (C - 1)) or (NC & (NC - 1)):
        raise ValueError(f"V2 needs T / 256 and T / world powers of two, E_L % 8 == 0: {T}, {EL}, {world}")
    NL = EL + 1 + NG
    if NL > 8 * 16:
        raise ValueError(f"{NL} lists exceed 128")
    NMB = nmb_ or E.stage_buckets(T, EL)[0]
    TH = T // NPROG
    LHW = TH + 2 * FP
    MAX_M2_FULL = max(EL // 2, (T * K_ + (PMAX - 1) * EL) // (4 * PMAX) + 2)
    MAX_M4 = max(2, MAX_M2_FULL // 2 + 2) if m4 else 1
    MAX_M2 = (EL // 2 + 4) if m4 else MAX_M2_FULL
    MAX_S1 = EL // 2 + 1
    MAX_HOT = MAX_M4
    B_M4 = 0
    B_M2 = 4 * MAX_M4 if m4 else 0
    B_S1 = B_M2 + 2 * MAX_M2
    MAX_BLK = B_S1 + MAX_S1
    STAGE_BASE = T + NPROG * PMAX
    ZR = STAGE_BASE + NMB * PMAX
    return dict(
        T=T, EL=EL, W=world, C=C, J=J, K=K_, KGS=KGS, NG=NG, NC=NC, TH=TH,
        NL=NL, NGRP=-(-NL // 8), LHW=LHW, CNT_OFF=NL * NPROG * LHW, LHN=NL * NPROG * LHW + NPROG * PMAX,
        NMB=NMB, STAGE_BASE=STAGE_BASE, ZR=ZR, TT=T * (EL + 1), LZ=EL, CL0=EL + 1,
        MAX_M4=MAX_M4, MAX_M2=MAX_M2, MAX_S1=MAX_S1, MAX_HOT=MAX_HOT, B_M4=B_M4, B_M2=B_M2, B_S1=B_S1,
        MAX_BLK=MAX_BLK, NZR=NC, NMTG=NC, NMT=NG * NC, m4=m4,
    )


def _loop_quad(n: int) -> tuple[int, int, int, int]:
    """(has, body, tail2, tail1) for an N-item double-buffered loop with ZERO null units."""
    if n <= 0:
        return 0, 0, 0, 0
    return 1, (n - 1) // 2, 1 if n % 2 == 0 else 0, 1 if n % 2 == 1 else 0


# ==================================================================================================== packed FP8+routes
def pack_x8_routes_ref(x: torch.Tensor, topk_w: torch.Tensor, topk_ids: torch.Tensor,
                       pw_override: int | None = None) -> torch.Tensor:
    """Host emulation of K1_v2 / K1_v24 (`_route_pack_v2`): packs x [T, H] BF16 + topk_w [T, 10] + topk_ids [T, 10]
    into ONE [T, PW] BF16 tensor with ZERO BF16 NaN/Inf bit patterns."""
    T, H = x.shape
    PW = pkt_cols(H) if pw_override is None else int(pw_override)
    assert PW >= pkt_cols(H) and PW % 16 == 0, (PW, pkt_cols(H))
    ROUTE_OFF = H // 2 + 2
    pay = P.x8_payload_ref(x)  # [T, H // 2 + 2] BF16
    pkt = torch.zeros(T, PW, dtype=torch.bfloat16)
    pkt[:, :ROUTE_OFF] = pay
    # 10 expert ids as uint32/int32 at cols ROUTE_OFF .. ROUTE_OFF + 20 (exact; high16 == 0, low16 in 0..511)
    id_u16 = topk_ids.to(torch.int32).contiguous().view(torch.int16).view(T, 2 * TOP_K)
    pkt.view(torch.int16)[:, ROUTE_OFF:ROUTE_OFF + 2 * TOP_K] = id_u16
    # (w_hi, w_lo) BF16 pair
    wf = topk_w.float()
    whi = wf.to(torch.bfloat16)
    wlo = (wf - whi.float()).to(torch.bfloat16)
    pkt[:, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K] = whi
    pkt[:, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K] = wlo
    return pkt.contiguous()


def unpack_x8_routes_ref(pkt: torch.Tensor, H: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpacks pkt [T, PW >= pkt_cols(H)] BF16 -> (q_f32 [T, H], A_f32 [T], ids_i64 [T, 10], w_f32 [T, 10])."""
    T, PW = pkt.shape
    ROUTE_OFF = H // 2 + 2
    assert PW >= pkt_cols(H) and PW % 16 == 0, (PW, pkt_cols(H))
    p_cpu = pkt.cpu().contiguous()
    q, A = P.x8_decode(p_cpu[:, :ROUTE_OFF], H)
    ids = p_cpu.view(torch.int16)[:, ROUTE_OFF:ROUTE_OFF + 2 * TOP_K].contiguous().view(torch.int32).long()
    whi = p_cpu[:, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K].float()
    wlo = p_cpu[:, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K].float()
    return q, A, ids, whi + wlo


# ==================================================================================================== host tables
def v2_tables(aff: torch.Tensor, nprog: int = NPROG, nmb_: int | None = None,
              world: int = 1, flat_out: bool = False, skip_zt: bool = False,
              m4: bool = False) -> tuple[dict, dict]:
    """Build unified V2.3 (`M2+S1`) or V2.4 (`M4+M2+S1`, `flat_out`, `skip_zt`) tables from dense local affinities
    aff [T, E_L] (CPU). Bitwise identical to `prep_v2_tables_ref` (K2_v2 / K2_v24 emulation)."""
    t0 = time.perf_counter()
    aff = aff.float().cpu()
    T, EL = aff.shape
    if nprog != NPROG:
        raise ValueError("V2 tables are for LNC2 (nprog == 2)")
    m = aff != 0
    nloc = m.sum(1)
    multi = nloc >= 2
    single = nloc == 1
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn
    MR = int(mn.sum())
    KX = E.k_max(EL)
    buckets = E.stage_buckets(T, EL)
    NMB = nmb_ or next((b for b in buckets if b * PMAX >= MR + KX), buckets[-1])
    L = v2_layout(T, EL, world, NMB, m4=m4)
    TT, STAGE_BASE, ZR = L["TT"], L["STAGE_BASE"], L["ZR"]
    MAX_M4, MAX_M2, MAX_S1, MAX_HOT, MAX_BLK = L["MAX_M4"], L["MAX_M2"], L["MAX_S1"], L["MAX_HOT"], L["MAX_BLK"]
    B_M4, B_M2, B_S1 = L["B_M4"], L["B_M2"], L["B_S1"]
    NZR, NG, NMTG = L["NZR"], L["NG"], L["NMTG"]

    order = E.row_order(T)
    if flat_out:
        jr = (T + torch.arange(NPROG * PMAX, dtype=torch.int32)).view(NPROG, PMAX)
        orow = torch.arange(T, dtype=torch.int64)
    else:
        jr = E.junk_rows(T, world).to(torch.int32)
        orow = E.out_rows(torch.arange(T), T, world)
    qv = torch.arange(PMAX, dtype=torch.int32)

    # 1. Unified token table tt: (aff_f32_bits, dst_row_in_buf)
    cpos = torch.cumsum(m.long(), 1) - m.long()
    start = torch.clamp(STAGE_BASE + moff, max=ZR - KX)
    slot_m = torch.where(m & multi.view(T, 1), torch.clamp(STAGE_BASE + moff.view(T, 1) + cpos, max=ZR - 1), 0)
    slot_s = torch.where(m & single.view(T, 1), orow.view(T, 1).expand(T, EL), 0)
    dst_row = slot_m + slot_s

    tt = torch.zeros(TT + NPROG * PMAX + 1, 2, dtype=torch.int32)
    tv = tt[:TT].view(T, EL + 1, 2)
    tv[:, :EL, 0] = aff.view(torch.int32)
    tv[:, :EL, 1] = dst_row.to(torch.int32)
    tv[:, EL, 0] = start.to(torch.int32)
    tv[:, EL, 1] = nloc.to(torch.int32)
    for p in range(NPROG):
        tt[TT + p * PMAX:TT + (p + 1) * PMAX, 1] = jr[p]
    tt[TT + NPROG * PMAX] = torch.tensor([ZR, 0], dtype=torch.int32)

    # 2. Per-expert unified token lists (ascending in row_order) -> blocks of 128
    m_ord = m[order]
    exp_rows = [order[m_ord[:, e].nonzero().flatten()] for e in range(EL)]
    exp_blks = [[r[i:i + PMAX] for i in range(0, len(r), PMAX)] for r in exp_rows]
    be = [len(bs) for bs in exp_blks]

    # 3. Bucket classification (EXACT match to K2_v2 / K2_v24):
    if m4:
        bq = [b // 4 for b in be]
        cap4 = sum(bq) & ~3  # multiple of 4 -> n_m4_c EVEN, zero m4_tail1!
        m4_cnt_e = []
        acc4 = 0
        for q in bq:
            take = min(q, max(0, cap4 - acc4))
            m4_cnt_e.append(take)
            acc4 += take
        m4_quads = [(e, j) for e in range(EL) for j in range(m4_cnt_e[e])]
        b_rem = [be[e] - 4 * m4_cnt_e[e] for e in range(EL)]
    else:
        m4_cnt_e = [0] * EL
        m4_quads = []
        b_rem = be

    m2_pairs = [(e, j) for e in range(EL) for j in range(b_rem[e] // 2)]
    split_e = m2_pairs.pop()[0] if len(m2_pairs) % 2 == 1 else None
    m2_cnt_e = [b_rem[e] // 2 - (1 if e == split_e else 0) for e in range(EL)]
    s1_items = [(e, bi) for e in range(EL) for bi in range(4 * m4_cnt_e[e] + 2 * m2_cnt_e[e], be[e])]

    # Allocate tables with in-bounds pad defaults
    m2_e = torch.zeros(NPROG * MAX_M2, 1, dtype=torch.int32)
    s1_e = torch.zeros(NPROG * MAX_S1, 1, dtype=torch.int32)
    hot_meta = torch.zeros(NPROG * MAX_M4, 1, dtype=torch.int32) if m4 else torch.zeros(MAX_HOT, 3, dtype=torch.int32)
    blk = torch.zeros(NPROG * MAX_BLK, PMAX, 2, dtype=torch.int32)
    for p in range(NPROG):
        blk[p * MAX_BLK:(p + 1) * MAX_BLK, :, 1] = (TT + p * PMAX + qv).view(1, PMAX)

    def fill_blk(p, row_in_p, e, rows_t):
        n = len(rows_t)
        rr = p * MAX_BLK + row_in_p
        blk[rr, :n, 0] = rows_t.to(torch.int32)
        blk[rr, :n, 1] = (rows_t * (EL + 1) + e).to(torch.int32)

    # Fill M4 (when m4=True): unit k -> program k % 2, slot k // 2 (4 consecutive blocks of expert e)
    n_m4_c = len(m4_quads) // NPROG
    for k, (e, j) in enumerate(m4_quads):
        p, u = k % NPROG, k // NPROG
        hot_meta[p * MAX_M4 + u, 0] = e
        for bj in range(4):
            fill_blk(p, B_M4 + 4 * u + bj, e, exp_blks[e][4 * j + bj])

    # Fill M2: unit k -> program k % 2, slot k // 2 (2 consecutive blocks starting at 4*m4_cnt_e[e])
    n_m2_c = len(m2_pairs) // NPROG
    for k, (e, j) in enumerate(m2_pairs):
        p, u = k % NPROG, k // NPROG
        m2_e[p * MAX_M2 + u, 0] = e
        b0_e = 4 * m4_cnt_e[e] + 2 * j
        fill_blk(p, B_M2 + 2 * u + 0, e, exp_blks[e][b0_e])
        fill_blk(p, B_M2 + 2 * u + 1, e, exp_blks[e][b0_e + 1])

    # Fill S1: item k -> program k % 2, slot k // 2
    n_s1_c = -(-len(s1_items) // NPROG)
    for k, (e, bi) in enumerate(s1_items):
        p, u = k % NPROG, k // NPROG
        s1_e[p * MAX_S1 + u, 0] = e
        fill_blk(p, B_S1 + u, e, exp_blks[e][bi])

    # 4. Zero tiles
    zero = order[(nloc == 0)[order]]
    ntz = -(-len(zero) // PMAX)
    n_zero_tiles = -(-len(zero) // (NPROG * PMAX))
    zt = jr.repeat_interleave(NZR, 0).clone()
    zrows = [0] * NPROG
    for g in range(ntz):
        p, i = g % NPROG, g // NPROG
        v = zero[g * PMAX:(g + 1) * PMAX]
        if not skip_zt:
            zt[p * NZR + i, :len(v)] = orow[v].to(torch.int32)
        zrows[p] += len(v)

    # 5. Phase-2 tiles
    mt = torch.zeros(NPROG * NG * NMTG, PMAX, 2, dtype=torch.int32)
    for p in range(NPROG):
        mt[p * NG * NMTG:(p + 1) * NG * NMTG, :, 0] = jr[p].view(1, PMAX)
        mt[p * NG * NMTG:(p + 1) * NG * NMTG, :, 1] = TT + NPROG * PMAX
    cnt = torch.zeros(1, CNT_FIXED + KX, dtype=torch.int32)
    cnt[0, 0:4] = torch.tensor(_loop_quad(n_m2_c), dtype=torch.int32)
    cnt[0, 4:8] = torch.tensor(_loop_quad(n_s1_c), dtype=torch.int32)
    cnt[0, 8:12] = torch.tensor(_loop_quad(n_m4_c), dtype=torch.int32) if m4 else 0
    cnt[0, 12] = 0 if skip_zt else n_zero_tiles
    cnt[0, 13] = MR

    p2_tokens, p2_gathers = [0, 0], [0, 0]
    lo = 1
    for g, kg in enumerate(L["KGS"]):
        cls = order[(multi & (nloc > lo) & (nloc <= kg))[order]]
        lo = kg
        nt = -(-len(cls) // (NPROG * PMAX))
        cnt[0, CNT_FIXED + g] = nt
        for p in range(NPROG):
            mine = cls[p::NPROG]
            p2_tokens[p] += len(mine)
            p2_gathers[p] += nt * kg
            for c in range(nt):
                v = mine[c * PMAX:(c + 1) * PMAX]
                if len(v) == 0:
                    continue
                r = (p * NG + g) * NMTG + c
                mt[r, :len(v), 0] = orow[v].to(torch.int32)
                mt[r, :len(v), 1] = (v * (EL + 1) + EL).to(torch.int32)

    tabs = dict(m2_e=m2_e, s1_e=s1_e, hot_meta=hot_meta, blk=blk, tt=tt, zt=zt, mt=mt, cnt=cnt,
                sdim=torch.zeros(1, NMB, dtype=torch.int32))
    blocks_per_core = 4 * n_m4_c + 2 * n_m2_c + n_s1_c
    weight_loads_per_core = n_m4_c + n_m2_c + n_s1_c
    st = dict(
        n_m4_c=n_m4_c, n_m2_c=n_m2_c, n_s1_c=n_s1_c, n_hot=0, hot_blks_per_core=0,
        blocks_per_core=blocks_per_core, weight_loads_per_core=weight_loads_per_core,
        real_blocks_total=sum(be), null_s1_blocks=NPROG * n_s1_c - len(s1_items),
        active_experts=sum(1 for b in be if b > 0), split_e=split_e,
        zero_rows=zrows, zero_tiles=(0 if skip_zt else n_zero_tiles), phase2_tokens=p2_tokens,
        phase2_gathers=p2_gathers, phase2_tiles=int(cnt[0, CNT_FIXED:].sum()),
        stage_rows=MR, stage_blocks=-(-MR // PMAX), stage_nmb=NMB,
        stage_overflow=MR + KX > NMB * PMAX, local_assignments=int(m.sum()),
        multi_tokens=int(multi.sum()), tokens_with_local=int((nloc > 0).sum()),
        max_expert_rows=max((len(r) for r in exp_rows), default=0), world=world,
        flat_out=flat_out, m4=m4,
        build_ms=round(1e3 * (time.perf_counter() - t0), 2),
    )
    return tabs, st


def prep_v2_tables_ref(src_in: torch.Tensor, live: torch.Tensor, expert_start: int, EL: int,
                       world: int = 1, nmb_: int | None = None, packed: bool = True,
                       aux: bool = False, flat_out: bool = False, skip_zt: bool = False,
                       m4: bool = False, route_off: int | None = None):
    """Exact step-by-step host emulation of K2_v2 / K2_v24 (`moe_prep_v2_nki._prep_v2`) -> tables dict
    (must equal `v2_tables` bitwise!)."""
    T = src_in.shape[0]
    live_f = live.float().cpu().reshape(T)
    if packed:
        PW = src_in.shape[1]
        roff = (PW - ROUTE_BF16 - 6) if route_off is None else int(route_off)
        H = (roff - 2) * 2
        _, _, ids_i, w_raw = unpack_x8_routes_ref(src_in, H)
        ids = ids_i.float()
        w = w_raw * live_f[:, None]
    else:
        rec = src_in.float().cpu()
        ids = rec[:, :TOP_K]
        w = rec[:, TOP_K:] * live_f[:, None]

    L = v2_layout(T, EL, world, nmb_, m4=m4)
    TH, NC, KX = L["TH"], L["NC"], L["K"]
    STAGE_BASE, ZR, TT = L["STAGE_BASE"], L["ZR"], L["TT"]
    MAX_M4, MAX_M2, MAX_S1, MAX_HOT, MAX_BLK = L["MAX_M4"], L["MAX_M2"], L["MAX_S1"], L["MAX_HOT"], L["MAX_BLK"]
    B_M4, B_M2, B_S1 = L["B_M4"], L["B_M2"], L["B_S1"]
    NZR, NG, NMTG = L["NZR"], L["NG"], L["NMTG"]

    # Phase A
    lid = ids - float(expert_start)
    loc = ((lid * (EL - 1 - lid)) >= 0) & (w != 0)
    nloc = loc.sum(1)
    multi, single, zero = nloc >= 2, nloc == 1, nloc == 0
    lidm = torch.where(loc, lid, torch.full_like(lid, -1.0))
    Wd = torch.zeros(T, EL)
    for s in range(TOP_K):
        hit = lidm[:, s:s + 1] == torch.arange(EL).float().view(1, EL)
        Wd = torch.where(hit, w[:, s:s + 1].expand(T, EL), Wd)
    Ms = Wd != 0
    Mm = Ms & multi.view(T, 1)
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn
    MR = int(mn.sum())
    cpos = torch.cumsum(Ms.long(), 1) - Ms.long()
    start = torch.clamp(STAGE_BASE + moff, max=ZR - KX)
    orow = torch.arange(T, dtype=torch.int64) if flat_out else P._out_rows(torch.arange(T), L)
    slot_m = torch.clamp((STAGE_BASE + moff.view(T, 1) + cpos) * Mm.long(), max=ZR - 1)
    slot_s = orow.view(T, 1).expand(T, EL) * (Ms & single.view(T, 1)).long()
    tt = torch.zeros(TT + NPROG * PMAX + 1, 2, dtype=torch.int32)
    tv = tt[:TT].view(T, EL + 1, 2)
    tv[:, :EL, 0] = Wd.view(torch.int32)
    tv[:, :EL, 1] = (slot_m + slot_s).to(torch.int32)
    tv[:, EL, 0] = start.to(torch.int32)
    tv[:, EL, 1] = nloc.to(torch.int32)
    jr = (T + torch.arange(NPROG * PMAX)).view(NPROG, PMAX) if flat_out else E.junk_rows(T, world)
    for p in range(NPROG):
        tt[TT + p * PMAX:TT + (p + 1) * PMAX, 1] = jr[p].to(torch.int32)
    tt[TT + NPROG * PMAX] = torch.tensor([ZR, 0], dtype=torch.int32)

    # Phase B: NL = EL + 1 + NG lists
    lists = torch.zeros(T, L["NL"], dtype=torch.bool)
    lists[:, 0:EL] = Ms
    lists[:, L["LZ"]] = zero
    lo = 1
    for g, kg in enumerate(L["KGS"]):
        lists[:, L["CL0"] + g] = (nloc > lo) & (nloc <= kg)
        lo = kg
    order = E.row_order(T)
    LH = torch.zeros(L["LHN"], dtype=torch.int64)
    cnt_h = torch.zeros(NPROG, L["NL"], dtype=torch.int64)
    for h in range(NPROG):
        lh = lists[order[h * TH:(h + 1) * TH]]
        for l in range(L["NL"]):
            r = lh[:, l].nonzero().flatten() + h * TH
            b = (l * NPROG + h) * L["LHW"] + FP
            LH[b:b + len(r)] = r
            cnt_h[h, l] = len(r)
            LH[L["CNT_OFF"] + h * PMAX + P.col_of(l)] = len(r)

    # Phase C: unified schedule (M2 + S1 or M4 + M2 + S1)
    n0, ntot = cnt_h[0], cnt_h.sum(0)
    n_e = ntot[:EL]
    b_e = (n_e + PMAX - 1) // PMAX
    if m4:
        b_q = b_e >> 2
        pref_m4_raw = torch.cumsum(b_q, 0)
        n_m4_raw = int(pref_m4_raw[-1])
        n_m4 = n_m4_raw - (n_m4_raw & 3)
        prev_m4_raw = pref_m4_raw - b_q
        m4_end = torch.clamp(pref_m4_raw, max=n_m4)
        m4_start = torch.clamp(prev_m4_raw, max=n_m4)
        m4_cnt = m4_end - m4_start
        m2_b0 = 4 * m4_cnt
        b_src = b_e - m2_b0
    else:
        n_m4 = 0
        m4_cnt = torch.zeros_like(b_e)
        m4_start = torch.zeros_like(b_e)
        m4_end = torch.zeros_like(b_e)
        m2_b0 = torch.zeros_like(b_e)
        b_src = b_e

    b_half = b_src >> 1
    has_m2 = (b_half >= 1).long()
    pref_m2_raw = torch.cumsum(b_half, 0)
    n_m2_raw = int(pref_m2_raw[-1])
    is_split = ((has_m2 == 1) & (pref_m2_raw == n_m2_raw) & ((n_m2_raw & 1) == 1)).long()
    m2_cnt = b_half - is_split
    m2_end = torch.cumsum(m2_cnt, 0)
    m2_start = m2_end - m2_cnt
    n_m2 = int(m2_end[-1])

    s1_cnt = (b_src & 1) + 2 * is_split
    s1_end = torch.cumsum(s1_cnt, 0)
    s1_start = s1_end - s1_cnt
    n_s1 = int(s1_end[-1])
    s1_b0 = m2_b0 + 2 * m2_cnt

    jq = torch.arange(PMAX)
    m2_e = torch.zeros(NPROG * MAX_M2, 1, dtype=torch.int32)
    s1_e = torch.zeros(NPROG * MAX_S1, 1, dtype=torch.int32)
    hot_meta = torch.zeros(NPROG * MAX_M4, 1, dtype=torch.int32) if m4 else torch.zeros(MAX_HOT, 3, dtype=torch.int32)
    blk = torch.zeros(NPROG * MAX_BLK, PMAX, 2, dtype=torch.int32)
    zt = torch.zeros(NPROG * NZR, PMAX, dtype=torch.int32)
    mt = torch.zeros(NPROG * NG * NMTG, PMAX, 2, dtype=torch.int32)

    def make_blk(ec, valid, pos0, p):
        rho = P._gather_select(LH, ec, pos0, n0[ec], PMAX, L)
        t = P._rho_to_t(rho, L)
        b = torch.clamp(n_e[ec] - pos0, min=0, max=PMAX) * valid.long()
        v = jq.view(1, -1) < b.view(-1, 1)
        xr = torch.where(v, t, 0).to(torch.int32)
        tr = torch.where(v, t * (EL + 1) + ec.view(-1, 1), TT + p * PMAX + jq.view(1, -1)).to(torch.int32)
        return torch.stack([xr, tr], dim=-1)

    def out_row_t(t):
        return t if flat_out else P._out_rows(t, L)

    for p in range(NPROG):
        if m4:
            k4 = 2 * torch.arange(MAX_M4) + p
            e4 = torch.clamp((m4_end.view(1, EL) <= k4.view(-1, 1)).sum(1), max=EL - 1)
            v4 = k4 < n_m4
            hot_meta[p * MAX_M4:(p + 1) * MAX_M4, 0] = torch.where(v4, e4, 0).to(torch.int32)
            pos4 = (k4 - m4_start[e4]) * (4 * PMAX)
            for bj in range(4):
                blk[p * MAX_BLK + B_M4 + bj:p * MAX_BLK + B_M4 + 4 * MAX_M4:4] = make_blk(e4, v4, pos4 + bj * PMAX, p)

        # M2
        km = 2 * torch.arange(MAX_M2) + p
        em = torch.clamp((m2_end.view(1, EL) <= km.view(-1, 1)).sum(1), max=EL - 1)
        vm = km < n_m2
        m2_e[p * MAX_M2:(p + 1) * MAX_M2, 0] = torch.where(vm, em, 0).to(torch.int32)
        pos_m = (m2_b0[em] + 2 * (km - m2_start[em])) * PMAX
        b0_t = make_blk(em, vm, pos_m, p)
        b1_t = make_blk(em, vm, pos_m + PMAX, p)
        blk[p * MAX_BLK + B_M2:p * MAX_BLK + B_M2 + 2 * MAX_M2:2] = b0_t
        blk[p * MAX_BLK + B_M2 + 1:p * MAX_BLK + B_M2 + 2 * MAX_M2:2] = b1_t

        # S1
        ks = 2 * torch.arange(MAX_S1) + p
        es_ = torch.clamp((s1_end.view(1, EL) <= ks.view(-1, 1)).sum(1), max=EL - 1)
        vs = ks < n_s1
        s1_e[p * MAX_S1:(p + 1) * MAX_S1, 0] = torch.where(vs, es_, 0).to(torch.int32)
        pos_s = PMAX * (s1_b0[es_] + (ks - s1_start[es_]))
        blk[p * MAX_BLK + B_S1:p * MAX_BLK + B_S1 + MAX_S1] = make_blk(es_, vs, pos_s, p)

        # Zero tiles
        if skip_zt:
            zt[p * NZR:(p + 1) * NZR] = jr[p].to(torch.int32).view(1, -1).expand(NZR, PMAX)
        else:
            gz = 2 * torch.arange(NZR) + p
            lz = torch.full_like(gz, L["LZ"])
            rho = P._gather_select(LH, lz, PMAX * gz, n0[lz], PMAX, L)
            t = P._rho_to_t(rho, L)
            vz = jq.view(1, -1) < torch.clamp(ntot[lz] - PMAX * gz, min=0, max=PMAX).view(-1, 1)
            zt[p * NZR:(p + 1) * NZR] = torch.where(vz, out_row_t(t), jr[p].view(1, -1)).to(torch.int32)

        # Phase-2 tiles
        gc = torch.arange(NG * NMTG)
        lc = L["CL0"] + gc // NMTG
        posc = 2 * PMAX * (gc % NMTG)
        rho = P._gather_select(LH, lc, posc, n0[lc], 2 * PMAX, L)[:, p::2]
        t = P._rho_to_t(rho, L)
        vc = (posc.view(-1, 1) + 2 * jq.view(1, -1) + p) < ntot[lc].view(-1, 1)
        r0 = p * NG * NMTG
        mt[r0:r0 + NG * NMTG, :, 0] = torch.where(vc, out_row_t(t), jr[p].view(1, -1)).to(torch.int32)
        mt[r0:r0 + NG * NMTG, :, 1] = torch.where(vc, t * (EL + 1) + EL, TT + NPROG * PMAX).to(torch.int32)

    cnt = torch.zeros(1, CNT_FIXED + KX, dtype=torch.int32)
    cnt[0, 0:4] = torch.tensor(_loop_quad(n_m2 // 2), dtype=torch.int32)
    cnt[0, 4:8] = torch.tensor(_loop_quad(-(-n_s1 // 2)), dtype=torch.int32)
    cnt[0, 8:12] = torch.tensor(_loop_quad(n_m4 // 2), dtype=torch.int32) if m4 else 0
    cnt[0, 12] = 0 if skip_zt else -(-int(ntot[L["LZ"]]) // (NPROG * PMAX))
    cnt[0, 13] = MR
    for g in range(NG):
        cnt[0, CNT_FIXED + g] = -(-int(ntot[L["CL0"] + g]) // (NPROG * PMAX))

    tabs = dict(m2_e=m2_e, s1_e=s1_e, hot_meta=hot_meta, blk=blk, tt=tt, zt=zt, mt=mt, cnt=cnt,
                sdim=torch.zeros(1, L["NMB"], dtype=torch.int32))
    if aux:
        return tabs, dict(LH=LH, counts=cnt_h, layout=L)
    return tabs


def v2_stats_bytes(st: dict, H: int, I: int, x_mode: str = "fp8", nprog: int = NPROG) -> list[dict]:
    """Per-program HBM DMA bytes moved by moe_prefill_v2 (weights, x gathers, unified BF16 writes, zero rows,
    BF16 phase-2 reads + BF16 out writes)."""
    x_row_b = (H + 4) if x_mode == "fp8" else 2 * H
    out = []
    for p in range(nprog):
        b = dict(
            weights=st["weight_loads_per_core"] * 3 * H * I,
            x_rows=st["blocks_per_core"] * PMAX * x_row_b,
            blk_writes=st["blocks_per_core"] * PMAX * 2 * H,
            zero_rows=st["zero_tiles"] * PMAX * 2 * H,
            phase2=(st["phase2_gathers"][p] + st["phase2_tiles"]) * PMAX * 2 * H,
        )
        b["total"] = sum(b.values())
        out.append(b)
    return out


# ==================================================================================================== weights & emulation
def v2_pc_forms(w_pc: dict, wlay: str = "r1") -> tuple:
    """Host/device x8pc weights -> (w_gu [EL, H*2I], c_gu [EL, 2I/128], w_dn [EL, IH], c_dn [EL, H/128]).
    wlay='r1' (default): native contiguous K-major layout (zero re-layout; fastest on Trainium2!).
    wlay='v2': optional partition-major contiguous per SBUF partition (matches moe_decode_fused.v2_operands)."""
    EL, H, _, I = w_pc["w_gu_pc"].shape
    wg = w_pc["w_gu_pc"].reshape(EL, H * 2 * I).contiguous()
    wd = w_pc["w_down_pc"].reshape(EL, I * H).contiguous()
    cg = w_pc["c_gu"].float().contiguous()
    cd = w_pc["c_dn"].float().contiguous()
    if wlay == "r1":
        return wg, cg, wd, cd
    KH, KD = H // PMAX, I // PMAX

    def _lay(w, k, n):
        u = w.view(torch.uint8) if w.dtype == torch.float8_e4m3fn else w
        u = u.reshape(EL, k, PMAX, n).permute(0, 2, 1, 3).reshape(EL, PMAX * k * n).contiguous()
        return u.view(w.dtype) if w.dtype == torch.float8_e4m3fn else u

    return _lay(wg, KH, 2 * I), cg, _lay(wd, KD, H), cd


def v2_pc_device(w_host: dict, device, wlay: str = "r1") -> tuple[tuple, dict]:
    """(device (w_gu, c_gu, w_dn, c_dn), host pc_weights) for one rank's FP8 experts."""
    pc = FD.pc_weights(w_host)
    forms = tuple(t.to(device) for t in v2_pc_forms(pc, wlay=wlay))
    return forms, pc


def routed_v2_reference(x: torch.Tensor, topk_w: torch.Tensor, topk_ids: torch.Tensor,
                        wpc: dict, expert_start: int) -> torch.Tensor:
    """Host emulation of moe_prefill_v2's BF16-stage x8pc numerics: each local expert computes
    `fp8_dynamic.expert_pcb_tok`, rounds its output to BF16 (as written to unified BF16 `buf`), multi-expert
    tokens are summed in FP32 and cast once to BF16. Rows without a local expert are exact 0. Returns fp32 [T, H]."""
    EL, H, _, I = wpc["w_gu_pc"].shape
    aff = E.local_affinities(topk_w.float(), topk_ids, expert_start, EL)
    out = torch.zeros(x.shape[0], H, dtype=torch.float32)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        qg = wpc["w_gu_pc"][e].float().permute(1, 2, 0).reshape(2 * I, H)
        ye = FD.expert_pcb_tok(x[r], qg, wpc["c_gu"][e], wpc["w_down_pc"][e].float().t(),
                               wpc["c_dn"][e], aff[r, e])
        out[r] += ye.bfloat16().float()
    return out.bfloat16().float()


def table_args(tabs: dict, device=None) -> list:
    return [tabs[n] if device is None else tabs[n].to(device) for n in TABLE_NAMES]


# ==================================================================================================== PD engine hooks
def uses(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") in (IMPL, IMPL_BF16, IMPL_V24)


def uses_bf16(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == IMPL_BF16


def uses_v24(ecfg) -> bool:
    return ecfg.impls.get("moe_routed") == IMPL_V24


def check_layout(T: int, world: int, EL: int, m4: bool = False) -> None:
    v2_layout(T, EL, world, nmb(T, EL), m4=m4)


def check_regions(regions) -> None:
    """Enforce one layer's V2/V2.4 prefill MoE kernels per compiled region (j231)."""
    for r in regions:
        n = sum(s.name.endswith(".moe.experts") for s in r.stages)
        if n > 1:
            raise ValueError(f"moe_routed {IMPL!r}: region {r.name} holds {n} layers' V2 MoE kernels; "
                             "runs one layer per region (granularity op / mixer / layer)")


def route_pack(x_own: torch.Tensor, w: dict, variant: str = "k1_v2") -> torch.Tensor:
    """K1_v2 / K1_v24: rank's own rows [S, H] BF16 -> packed FP8+routes packet [S, PW] BF16."""
    return _KERNELS[variant][NPROG](x_own.contiguous(), w["f_gate_t"])


def tables_v2(pkt_or_rec: torch.Tensor, live: torch.Tensor, w: dict, world: int,
              variant: str = "k2_v2") -> tuple:
    """K2_v2 / K2_v24: gathered packet (or rec) + moe_live [T] -> unified tables tuple (TABLE_NAMES order)."""
    T, EL = pkt_or_rec.shape[0], w["f_w_gu"].shape[0]
    m4 = "_m4" in variant
    L = v2_layout(T, EL, world, nmb(T, EL), m4=m4)
    sdim = torch.zeros(1, L["NMB"], dtype=torch.int32, device=pkt_or_rec.device)
    wd = torch.zeros(L["W"], L["EL"], dtype=torch.int32, device=pkt_or_rec.device)
    o = _KERNELS[variant][NPROG](pkt_or_rec.contiguous(), live.float().reshape(T, 1).contiguous(),
                                 w["f_e0"], sdim, wd)
    return tuple(o[:8]) + (sdim,)


def experts_v2(x_in: torch.Tensor, w: dict, tabs, variant: str = "v2_fp8_r1",
               flat_out: bool = False) -> torch.Tensor:
    """moe_prefill_v2 / v24 on gathered pkt (or BF16 rows) -> buf[:T] (flat_out=True) or buf[:T + 256] (chunk-tail)."""
    T = x_in.shape[0]
    buf = _KERNELS[variant][NPROG](x_in.contiguous(), w["f_w_gu"], w["f_c_gu"], w["f_w_dn"], w["f_c_dn"], *tabs)
    return buf[:T] if flat_out else buf[:T + NPROG * PMAX]


def shared_own_add(x_own: torch.Tensor, routed: torch.Tensor,
                   sh_gate: torch.Tensor, sh_up: torch.Tensor,
                   sh_down: torch.Tensor, sh_gate_w: torch.Tensor) -> torch.Tensor:
    """Pure-BF16 LNC2 NKI fused shared expert + routed residual add on rank's own S rows."""
    if "shared_own_add" not in _KERNELS:
        sh = M.shared_expert_torch(x_own, sh_gate, sh_up, sh_down, sh_gate_w)
        return (routed.float() + sh.float()).to(x_own.dtype)
    return _KERNELS["shared_own_add"][NPROG](
        x_own.contiguous(), routed.contiguous(), sh_gate.contiguous(),
        sh_up.contiguous(), sh_down.contiguous(), sh_gate_w.contiguous(),
    )


def shared_own_nki(x_own: torch.Tensor, sh_gate: torch.Tensor, sh_up: torch.Tensor,
                   sh_down: torch.Tensor, sh_gate_w: torch.Tensor) -> torch.Tensor:
    """Pure-BF16 LNC2 NKI shared expert on rank's own S rows (opt-in `moe_shared='nki_own'`)."""
    if "shared_own" not in _KERNELS:
        return M.shared_expert_torch(x_own, sh_gate, sh_up, sh_down, sh_gate_w)
    return _KERNELS["shared_own"][NPROG](
        x_own.contiguous(), sh_gate.contiguous(), sh_up.contiguous(),
        sh_down.contiguous(), sh_gate_w.contiguous(),
    )


shared_own_nki.own_rows = True
shared_own_nki.nki_own_add = True
M.IMPLS["shared_expert"]["nki_own"] = shared_own_nki


def routed_prefill_v2(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    raise NotImplementedError(f"moe_routed {IMPL!r} runs only in the prefill world block (program.moe_prefill)")


routed_prefill_v2.fp8_native = True
routed_prefill_v2.prefill_v2 = True
routed_prefill_v2.prefill_v2_x8 = True


def routed_prefill_v2_bf16(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    raise NotImplementedError(f"moe_routed {IMPL_BF16!r} runs only in the prefill world block (program.moe_prefill)")


routed_prefill_v2_bf16.fp8_native = True
routed_prefill_v2_bf16.prefill_v2 = True
routed_prefill_v2_bf16.prefill_v2_x8 = False


def routed_prefill_v24(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    raise NotImplementedError(f"moe_routed {IMPL_V24!r} runs only in the prefill world block (program.moe_prefill)")


routed_prefill_v24.fp8_native = True
routed_prefill_v24.prefill_v2 = True
routed_prefill_v24.prefill_v2_x8 = True
routed_prefill_v24.prefill_v24 = True

IMPLS = {IMPL: routed_prefill_v2, IMPL_BF16: routed_prefill_v2_bf16, IMPL_V24: routed_prefill_v24}
M.IMPLS["routed_experts"].update(IMPLS)


# ==================================================================================================== device self-test
def v2_self_test(w_host: dict, pc_host: dict, device, variant: str, cases, run=None, log=print,
                 tol_emul: float = V2_TOL, tol_fp32: float = 0.1, row_tol_emul: float = V2_ROW_TOL) -> list:
    """Device accuracy check of `moe_prefill_v2` variant against BF16-stage x8pc emulation + fp32 ref."""
    if run is None:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        def run(fn, *args):
            return rt.compile(fn)(*args).cpu()

    EL, H = w_host["w_gu"].shape[0], w_host["w_gu"].shape[1]
    es = int(w_host["expert_start"])
    keys = ("w_gu", "w_gu_s", "w_down", "w_down_s")
    wd = [t.to(device) for t in v2_pc_forms(pc_host, wlay=WLAY[variant])]
    kern = _KERNELS[variant][NPROG]
    x8 = XMODE[variant] == "fp8"
    m4_v = V24_M4.get(variant, False)
    skip_zt_v = V24_ZMODE.get(variant) == "static_pre"

    def launch(x_, *rest):
        return kern(x_, *rest)[:x_.shape[0]]

    res = []
    for i, c in enumerate(cases):
        t0 = time.time()
        if len(c) == 5:
            T, case, x, tw, tid = c
        else:
            T, case = c
            x = torch.randn(T, H, generator=torch.Generator().manual_seed(400 + i)).to(torch.bfloat16)
            tw, tid = E.self_test_routing(T, EL, es, case, seed=i)
        tabs, st = v2_tables(E.local_affinities(tw.float(), tid, es, EL), skip_zt=skip_zt_v, m4=m4_v)
        xin = pack_x8_routes_ref(x, tw, tid) if x8 else x
        ye = routed_v2_reference(x, tw, tid, pc_host, es)
        yc = M.routed_fp8_reference(x, tw, tid, {k: w_host[k].cpu() for k in keys}, es)
        yn = run(launch, xin.to(device), *wd, *table_args(tabs, device)).float()
        r = E.check_rows(f"prefill_v2 {variant!r} vs emulation", T, case, yn, ye, tol_emul, row_tol_emul)
        r32 = E.check_rows(f"prefill_v2 {variant!r} vs fp32", T, case, yn, yc, tol_fp32, 5 * tol_fp32)
        r.update(rel_fp32=r32["rel"], row_rel_max_fp32=r32["row_rel_max"], secs=round(time.time() - t0, 1),
                 blocks_per_core=st["blocks_per_core"], weight_loads_per_core=st["weight_loads_per_core"],
                 n_m4_c=st["n_m4_c"], n_m2_c=st["n_m2_c"], n_s1_c=st["n_s1_c"], n_hot=st["n_hot"])
        res.append(r)
    log(f"prefill_v2 {variant!r} self-test passed: " + ", ".join(
        f"T={r['T']} {r['case']} rel {r['rel']:.2e} (fp32 {r['rel_fp32']:.2e})" for r in res))
    return res


def self_test(w_dev: dict, device, world: int, rank: int, T: int, ag, rs, ar, log=print,
              v24: bool = False) -> dict:
    """Engine-start device self-test for `fp8_prefill_v2` / `fp8_prefill_v24` on every rank:
    K1, K2, experts, full world block (single-AG + RS) vs fp8_ws_dq + Plan 62 skew test."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as EPD
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as WS

    h = decode_pd._HOST_TEST
    assert h, "fp8_prefill_v2 self-test: no host operands"
    t0 = time.time()
    gate, es = h["gate"], int(h["es"])
    EL, H = h["wpc"]["w_gu_pc"].shape[0], h["wpc"]["w_gu_pc"].shape[1]
    S = T // world
    use_m4 = bool(v24 and world != 16)
    flat_v = bool(v24 and world != 16)
    check_layout(T, world, EL, m4=use_m4)
    k1_var = "k1_v24" if v24 else "k1_v2"
    k2_var = ("k2_v24_m4_pre" if use_m4 else "k2_v24_pre_ct") if v24 else "k2_v2"
    k2_d_var = ("k2_v24_m4_pre_d" if use_m4 else "k2_v24_pre_ct_d") if v24 else "k2_v2_d"
    exp_var = ("v25_m4_pre_r1" if use_m4 else "v25_base_pre_r1") if v24 else "v2_fp8_r1"
    impl_lbl = IMPL_V24 if v24 else IMPL
    res, fails = dict(T=T, world=world, nmb=nmb(T, EL), v24=v24, m4=use_m4, flat_out=flat_v), []
    router = M.IMPLS["moe_router"]["torch_topk_first"]
    gate_d = gate.to(device)

    def guard(name, fn):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            tb = traceback.extract_tb(e.__traceback__)[-4:]
            res[name] = dict(error=f"{type(e).__name__}: {str(e)[:900]}",
                             at=[f"{Path(f.filename).name}:{f.lineno} {f.line}" for f in tb])
            fails.append(name)

    def k1_v2():
        x = EPD._x8_rows(S, H, 31 + rank)
        xd = x.to(device)
        pkt = rt.compile(lambda a, w: route_pack(a, w, variant=k1_var))(xd, w_dev).cpu()
        tw, tid, _ = rt.compile(lambda a, g: router(a, g))(xd, gate_d)
        tw, tid = tw.cpu().float(), tid.cpu().long()
        q, A, rid, rw = unpack_x8_routes_ref(pkt, H)
        q_ref, A_ref = P.x8_decode(P.x8_payload_ref(x), H)
        non_tie, gap, differ = EPD._tie_check(x, gate, rid, tid)
        same = (rid == tid).all(1)
        wmax = float((rw - tw).abs()[same].max()) if bool(same.any()) else 0.0
        x8_bad = int((q != q_ref).any(1).sum() + (A != A_ref).sum())
        r = dict(rows=S, rows_differ=differ, non_tie=non_tie, gap_max=gap, w_maxabs=wmax, x8_bad=x8_bad)
        if non_tie or wmax > TOL_W or x8_bad or not bool(torch.isfinite(rw).all()):
            raise RuntimeError(f"{k1_var} check failed: {r}")
        return r

    def k2_v2():
        x = torch.randn(T, H, generator=torch.Generator().manual_seed(32)).to(torch.bfloat16)
        tw, tid, _ = router(x.float(), gate.float())
        live = (torch.arange(T) < T // 4 + 17).float()
        pkt = pack_x8_routes_ref(x, tw, tid)
        ref = prep_v2_tables_ref(pkt, live, es, EL, world, nmb(T, EL), packed=True,
                                 flat_out=flat_v, skip_zt=v24, m4=use_m4)
        dev = rt.compile(lambda p_, lv, w: tables_v2(p_, lv, w, world, variant=k2_var))(
            pkt.to(device), live.to(device), w_dev)
        diff = P.tables_equal(dict(zip(TABLE_NAMES, dev)), ref, names=TABLE_NAMES[:8])
        bad = {n: v for n, v in diff.items() if v is not None}
        r = dict(rows=T, live=int(live.sum()), tables_differ=bad, stage_rows=int(ref["cnt"][0, 13]))
        if bad:
            raise RuntimeError(f"{k2_var} vs prep_v2_tables_ref: {r}")
        return r

    def v2_kern():
        wq = {k: h["ref"][k] for k in decode_pd.DROP_KEYS} | {"expert_start": es}
        out = v2_self_test(wq, h["wpc"], device, exp_var, [(T, "uniform"), (T, "hot"), (512, "padded")],
                           log=lambda *_: None)
        return [{k: r[k] for k in ("T", "case", "rel", "row_rel_max", "rel_fp32")} for r in out]

    def layer():
        x = torch.randn(S, H, generator=torch.Generator().manual_seed(33 + rank)).to(torch.bfloat16).to(device)
        live = torch.ones(T, dtype=torch.float32).to(device)
        wq = M.to_device({k: h["ref"][k] for k in decode_pd.DROP_KEYS} | {"expert_start": es}, device)

        def arm(x_own, lv, w, variant=k2_var, use_k1=k1_var, use_flat=flat_v):
            pkt = ag(route_pack(x_own, w, variant=use_k1))
            tabs = tables_v2(pkt, lv, w, world, variant)
            y_e = experts_v2(pkt, w, tabs, variant=exp_var, flat_out=use_flat)
            y_r = rs(y_e)
            return y_r if use_flat else y_r[:x_own.shape[0]]

        def base(x_own, lv, g, w):
            rows = ag(x_own)
            tw, tid, _ = router(rows, g)
            return rs(WS.routed_fp8_ws_dq(rows, tw * lv[:, None], tid, w, None, es).to(rows.dtype))

        ya = rt.compile(arm)(x, live, w_dev).cpu().float()
        yb = rt.compile(base)(x, live, gate_d, wq).cpu().float()
        ys = (rt.compile(lambda x_own, lv, w: arm(x_own, lv, w, k2_d_var))(x, live, w_dev).cpu().float()
              if SKEW_SELF_TEST else None)
        rel = float((ya - yb).norm() / yb.norm().clamp_min(1e-30))
        r = dict(rows=int(ya.shape[0]), rel=rel, finite=bool(torch.isfinite(ya).all()))
        if not (r["finite"] and r["rows"] == S and rel <= LAYER_TOL):
            raise RuntimeError(f"{impl_lbl} world block vs fp8_ws_dq: {r} (limit {LAYER_TOL})")
        if ys is not None:
            r["skew_bitwise"] = bool(torch.equal(ys, ya))
            if not r["skew_bitwise"]:
                raise RuntimeError(f"{impl_lbl} with delayed {k2_d_var} differs (Plan 62 hand-off)")
        return r

    guard("k1_v2", k1_v2)
    guard("k2_v2", k2_v2)
    guard("v2_fp8", v2_kern)
    guard("layer", layer)
    n = rt.compile(lambda t: ar(t))(torch.tensor([float(len(fails))]).to(device)).cpu()
    res.update(secs=round(time.time() - t0, 1), fails=fails, ranks_failed_sum=float(n[0]))
    if float(n[0]) > 0:
        raise RuntimeError(f"moe_routed {impl_lbl!r} self-test failed on {float(n[0]):.0f} check(s); rank {rank}: {res}")
    log(f"moe_routed {impl_lbl!r} self-test passed: " + ", ".join(
        f"{k} {res[k]}" for k in ("k1_v2", "k2_v2", "v2_fp8", "layer")))
    return res
