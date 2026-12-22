"""Plan 55: the prefill MoE's router and esplit tables on the device (host side).

Per layer at the EP call site (T gathered rows, world W ranks, E_L local experts per rank):
    rec_own = K1(x_own)                    # moe_prep_nki route: the rank's own T / W rows -> route records
    rec = all_gather(rec_own)              # exchange (a): [T, 20] fp32 (40 KB per rank at T / W = 512)
    tables = K2(rec, e0)                   # moe_prep_nki prep: plan 54's esplit tables for the rank's experts
    out = esplit(x, w, *tables)            # moe_esplit_nki: [T + 256, H] BF16 in the chunk-tail layout of W
    routed = reduce_scatter(out)[:T / W]   # the whole buffer: no slice copy before the collective
Every row's routing is computed once (by the rank that owns the row) and broadcast, so the tables of every rank are
built from the same records.

Records (`pack_records`): rec [T, 20] fp32, row t = (its 10 expert ids as floats, in the router's order; its 10
weights). K1's ids equal `moe.moe_router_torch_topk_first`'s bitwise (BF16 x and gate, the K tiles in natural
order into fp32 PSUM; top-10 by max8 / match_replace8); its weights are the softmax of the 10 logits (ScalarE exp).

K2's algorithm (`prep_tables_ref` emulates it step by step on the host and must equal `moe_esplit.esplit_tables`;
the device kernel must equal `prep_tables_ref` bitwise):
- Phase A (program p, its token half: t = p T / 2 + q NC + c on partition q, NC = T / 256): local slots (lid =
  id - e0 in [0, E_L), weight != 0), local-expert counts nloc, dense affinities (a predicated copy per slot), the
  stage rows (token-major: 256 + moff(t) + cpos(t, e), moff from the counts of both halves), the token table rows,
  and the list masks: S_e, M_e (E_L each), zero, the NG phase-2 classes; list l at column 16 (l % 8) + l // 8 of a
  [128, 128] tile per c, PE-transposed per c (rows in the order rho = p T / 2 + 128 c + q, `moe_esplit.row_order`),
  rows moved to partitions 16 k; nonzero_with_count per group of 8 lists -> the half-lists (ascending rho) and
  their counts in the shared scratch LH.
- One core barrier.
- Phase C (program p, its rows of every table): the unit schedule from the counts (units per expert = the larger
  of its S / M block counts, in expert order; unit k at position k // 2 of program k % 2), each position's block of
  128 entries gathered from the two half-lists (two 128-wide element gathers, a select at the half boundary), rho
  -> t, the pad entries; the zero tiles and the phase-2 tiles the same way; the count row.
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E

NPROG = 2
PMAX = 128
TOP_K = M.TOP_K
REC = 2 * TOP_K  # record columns: ids (as fp32), weights
FP = 256  # pad entries before and after each half-list row of LH (the element gathers stay inside it)

try:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K
except ImportError:  # CPU-only host without nki
    K = None


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    if K is None:
        return {}
    return {n: wrap_nki(nki.jit(fn)) for n, fn in {**K.ROUTE_VARIANTS, **K.PREP_VARIANTS}.items()}


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def col_of(l: int) -> int:
    """List l's column in K2's mask tile (and its partition after the transpose): 16 (l % 8) + l // 8, so the 8
    lists of group g = l // 8 sit at partitions 16 k + g (k = l % 8), one per GpSimd core."""
    return 16 * (l % 8) + l // 8


def layout(T: int, EL: int, world: int = 1, nmb: int | None = None) -> dict:
    """K2's static sizes and constants (the kernel derives the same from its operands' shapes)."""
    sz = E.table_rows(T, EL)
    K_ = E.k_max(EL)
    KGS = E.k_groups(K_)
    C, J = E.out_layout(T, world)
    NC = T // (NPROG * PMAX)
    if T % (NPROG * PMAX) or EL % 8 or (C & (C - 1)) or (NC & (NC - 1)):
        raise ValueError(f"K2 needs T / 256 and T / world powers of two, E_L % 8 == 0: {T}, {EL}, {world}")
    NL = 2 * EL + 1 + len(KGS)
    if NL > 16 * 8:
        raise ValueError(f"{NL} lists exceed the 128 columns")
    NMB = nmb or E.stage_buckets(T, EL)[0]
    TH = T // NPROG
    LHW = TH + 2 * FP
    return dict(T=T, EL=EL, W=world, C=C, J=J, K=K_, KGS=KGS, NC=T // (NPROG * PMAX), TH=TH, NL=NL,
                NGRP=-(-NL // 8), LHW=LHW, CNT_OFF=NL * NPROG * LHW, LHN=NL * NPROG * LHW + NPROG * PMAX, NMB=NMB,
                ZR=(NPROG + NMB) * PMAX, S0=0, M0=EL, Z=2 * EL, CL0=2 * EL + 1, **sz)


def pack_records(topk_w: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """(weights [T, 10], ids [T, 10]) -> rec [T, 20] fp32 (ids as floats: exact below 2^24)."""
    return torch.cat([topk_ids.float(), topk_w.float()], 1).contiguous()


def unpack_records(rec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return rec[:, TOP_K:].float(), rec[:, :TOP_K].long()


def shape_args(L: dict, device=None) -> tuple:
    """K2's shape-only operands: sdim [1, NMB] (the stage's slot blocks, also esplit's), wd [W, E_L]."""
    out = (torch.zeros(1, L["NMB"], dtype=torch.int32), torch.zeros(L["W"], L["EL"], dtype=torch.int32))
    return tuple(t.to(device) for t in out) if device is not None else out


# ---------------------------------------------------------------------------------------------------- reference
def _rho_to_t(rho: torch.Tensor, L: dict) -> torch.Tensor:
    """K2's fp32 arithmetic: rho -> t (garbage in, garbage out; the callers mask it)."""
    r = rho.double()
    hh = (r >= L["TH"]).double()
    r = r - hh * L["TH"]
    m = torch.remainder(r, PMAX)
    return (hh * L["TH"] + m * L["NC"] + (r - m) / PMAX).long()


def _out_rows(t: torch.Tensor, L: dict) -> torch.Tensor:
    return t + (t - torch.remainder(t, L["C"])) // L["C"] * L["J"]


def _gather_select(LH: torch.Tensor, l: torch.Tensor, pos0: torch.Tensor, n0: torch.Tensor, width: int,
                   L: dict) -> torch.Tensor:
    """K2's block read: entries pos0 .. pos0 + width - 1 of list l (the concatenation of its two half-lists) by two
    element gathers of `width` from LH and a select at the half boundary. l, pos0, n0: [n] -> [n, width] rho."""
    base = l * NPROG * L["LHW"] + FP
    off0 = base + torch.clamp(pos0, max=L["TH"])
    off1 = base + L["LHW"] + torch.clamp(pos0 - n0, min=-FP, max=L["TH"])
    j = torch.arange(width)
    g0 = LH[off0.view(-1, 1) + j]
    g1 = LH[off1.view(-1, 1) + j]
    return torch.where(j.view(1, -1) < (n0 - pos0).view(-1, 1), g0, g1)


def prep_tables_ref(rec: torch.Tensor, expert_start: int, EL: int, world: int = 1, nmb: int | None = None,
                    aux: bool = False):
    """The device prep's tables from the records (host emulation of K2, CPU): dict hdr, idx, tt, zt, mt, cnt, sdim
    (`moe_esplit.TABLE_NAMES`), equal to `moe_esplit.esplit_tables` of the same routes; aux: also LH (the shared
    scratch the kernel leaves: zero pads, half-lists padded with 0, counts per mask column)."""
    rec = rec.float().cpu()
    T = rec.shape[0]
    L = layout(T, EL, world, nmb)
    TH, NC, KX, ZR, TT, Up, NZR, NG, NMTG = (L[k] for k in ("TH", "NC", "K", "ZR", "TT", "Up", "NZR", "NG", "NMTG"))
    ids, w = rec[:, :TOP_K], rec[:, TOP_K:]
    # ---- phase A (both halves; each program computes its own)
    lid = ids - float(expert_start)
    loc = ((lid * (EL - 1 - lid)) >= 0) & (w != 0)
    nloc = loc.sum(1)
    multi, single, zero = nloc >= 2, nloc == 1, nloc == 0
    lidm = torch.where(loc, lid, torch.full_like(lid, -1.0))
    Wd = torch.zeros(T, EL)
    for s in range(TOP_K):  # predicated copy per slot (a token's local ids are distinct)
        hit = lidm[:, s:s + 1] == torch.arange(EL).float().view(1, EL)
        Wd = torch.where(hit, w[:, s:s + 1].expand(T, EL), Wd)
    Ms = Wd != 0
    Mm = Ms & multi.view(T, 1)
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn
    MR = int(mn.sum())
    cpos = torch.cumsum(Ms.long(), 1) - Ms.long()
    start = torch.clamp(NPROG * PMAX + moff, max=ZR - KX)
    slot = torch.clamp((NPROG * PMAX + moff.view(T, 1) + cpos) * Mm.long(), max=ZR - 1)
    tt = torch.zeros(TT + NPROG * PMAX + 1, 2, dtype=torch.int32)
    tv = tt[:TT].view(T, EL + 1, 2)
    tv[:, :EL, 0] = Wd.view(torch.int32)
    tv[:, :EL, 1] = slot.to(torch.int32)
    tv[:, EL, 0] = start.to(torch.int32)
    tv[:, EL, 1] = nloc.to(torch.int32)
    tt[TT:TT + NPROG * PMAX, 1] = torch.arange(NPROG * PMAX, dtype=torch.int32)
    tt[TT + NPROG * PMAX] = torch.tensor([ZR, 0], dtype=torch.int32)
    lists = torch.zeros(T, L["NL"], dtype=torch.bool)
    lists[:, L["S0"]:L["S0"] + EL] = Ms & single.view(T, 1)
    lists[:, L["M0"]:L["M0"] + EL] = Mm
    lists[:, L["Z"]] = zero
    lo = 1
    for g, kg in enumerate(L["KGS"]):
        lists[:, L["CL0"] + g] = (nloc > lo) & (nloc <= kg)
        lo = kg
    order = E.row_order(T)  # rho -> t
    LH = torch.zeros(L["LHN"], dtype=torch.int64)  # the kernel writes every entry (pads 0)
    cnt_h = torch.zeros(NPROG, L["NL"], dtype=torch.int64)
    for h in range(NPROG):
        lh = lists[order[h * TH:(h + 1) * TH]]  # [TH, NL] in rho order
        for l in range(L["NL"]):
            r = lh[:, l].nonzero().flatten() + h * TH
            b = (l * NPROG + h) * L["LHW"] + FP
            LH[b:b + len(r)] = r
            cnt_h[h, l] = len(r)
            LH[L["CNT_OFF"] + h * PMAX + col_of(l)] = len(r)
    # ---- phase C
    n0, ntot = cnt_h[0], cnt_h.sum(0)
    nS, nM = ntot[L["S0"]:L["S0"] + EL], ntot[L["M0"]:L["M0"] + EL]
    ne = torch.maximum(-(-nS // PMAX), -(-nM // PMAX))
    Uend = torch.cumsum(ne, 0)
    U0 = Uend - ne
    U = int(Uend[-1])
    npos = max(2, 2 * -(-U // 4))
    jr = E.junk_rows(T, world)
    jq = torch.arange(PMAX)
    hdr = torch.zeros(NPROG * Up, 1, dtype=torch.int32)
    idx = torch.zeros(NPROG * Up, PMAX, E.IDXC, dtype=torch.int32)
    zt = torch.zeros(NPROG * NZR, PMAX, dtype=torch.int32)
    mt = torch.zeros(NPROG * NG * NMTG, PMAX, 2, dtype=torch.int32)
    for p in range(NPROG):
        k = 2 * torch.arange(Up) + p
        e = (Uend.view(1, EL) <= k.view(-1, 1)).sum(1)
        valid = k < U
        ec = torch.clamp(e, max=EL - 1)
        i = k - U0[ec]
        pos0 = PMAX * i
        hdr[p * Up:(p + 1) * Up, 0] = torch.where(valid, ec, 0).to(torch.int32)
        for kd, l0 in ((0, L["S0"]), (1, L["M0"])):
            l = l0 + ec
            rho = _gather_select(LH, l, pos0, n0[l], PMAX, L)
            t = _rho_to_t(rho, L)
            b = torch.clamp(ntot[l] - pos0, min=0, max=PMAX) * valid
            v = jq.view(1, -1) < b.view(-1, 1)
            idx[p * Up:(p + 1) * Up, :, kd] = torch.where(v, t, 0).to(torch.int32)
            idx[p * Up:(p + 1) * Up, :, 3 + kd] = torch.where(v, t * (EL + 1) + ec.view(-1, 1),
                                                              TT + p * PMAX + jq.view(1, -1)).to(torch.int32)
            if kd == 0:
                idx[p * Up:(p + 1) * Up, :, 2] = torch.where(v, _out_rows(t, L), jr[p].view(1, -1)).to(torch.int32)
        # zero tiles: tile g = 2 r + p
        g = 2 * torch.arange(NZR) + p
        l = torch.full_like(g, L["Z"])
        rho = _gather_select(LH, l, PMAX * g, n0[l], PMAX, L)
        t = _rho_to_t(rho, L)
        v = jq.view(1, -1) < torch.clamp(ntot[l] - PMAX * g, min=0, max=PMAX).view(-1, 1)
        zt[p * NZR:(p + 1) * NZR] = torch.where(v, _out_rows(t, L), jr[p].view(1, -1)).to(torch.int32)
        # phase-2 tiles: class g, tile c = entries 256 c + 2 q + p
        gc = torch.arange(NG * NMTG)
        l = L["CL0"] + gc // NMTG
        pos0 = 2 * PMAX * (gc % NMTG)
        rho = _gather_select(LH, l, pos0, n0[l], 2 * PMAX, L)[:, p::2]
        t = _rho_to_t(rho, L)
        v = (pos0.view(-1, 1) + 2 * jq.view(1, -1) + p) < ntot[l].view(-1, 1)
        r0 = p * NG * NMTG
        mt[r0:r0 + NG * NMTG, :, 0] = torch.where(v, _out_rows(t, L), jr[p].view(1, -1)).to(torch.int32)
        mt[r0:r0 + NG * NMTG, :, 1] = torch.where(v, t * (EL + 1) + EL, TT + NPROG * PMAX).to(torch.int32)
    ntz = -(-int(ntot[L["Z"]]) // PMAX)
    cnt = torch.zeros(1, 3 + KX, dtype=torch.int32)
    cnt[0, 0], cnt[0, 1], cnt[0, 2] = npos // 2 - 1, max(npos, -(-ntz // 2)) - npos, MR
    for g in range(NG):
        cnt[0, 3 + g] = -(-int(ntot[L["CL0"] + g]) // (2 * PMAX))
    tabs = dict(hdr=hdr, idx=idx, tt=tt, zt=zt, mt=mt, cnt=cnt, sdim=torch.zeros(1, L["NMB"], dtype=torch.int32))
    if aux:
        return tabs, dict(LH=LH, counts=cnt_h, layout=L)
    return tabs


def tables_equal(a: dict, b: dict, names=E.TABLE_NAMES) -> dict:
    """Per table: None if bitwise equal, else (rows that differ, first differing row index)."""
    out = {}
    for n in names:
        x, y = a[n].cpu(), b[n].cpu()
        if x.shape != y.shape or x.dtype != y.dtype:
            out[n] = f"shape/dtype {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"
            continue
        d = (x.reshape(x.shape[0], -1) != y.reshape(y.shape[0], -1)).any(1)
        out[n] = None if not bool(d.any()) else (int(d.sum()), int(d.nonzero()[0]))
    return out


# ---------------------------------------------------------------------------------------------------- device
def gate_t(gate: torch.Tensor) -> torch.Tensor:
    """The router weight [E, H] -> K1's operand [H, E] BF16."""
    return gate.t().contiguous().to(torch.bfloat16)


def route_records(x: torch.Tensor, gt: torch.Tensor, variant: str = "k1") -> torch.Tensor:
    """K1 on rows x [R, H] BF16 (R % 256 == 0) -> rec [R, 20] fp32."""
    return _KERNELS[variant][NPROG](x, gt)


def route_records_x8(x: torch.Tensor, gt: torch.Tensor) -> tuple:
    """K1 v2 (plan 72) on rows x [R, H] BF16 -> (rec [R, 20] fp32, the rows' FP8 dispatch payload [R, H / 2 + 2]
    BF16: `x8_payload_ref`'s bytes)."""
    rec, pay = _KERNELS["k1x8"][NPROG](x, gt)
    return rec, pay


# ---------------------------------------------------------------------------------------------------- FP8 dispatch
def x8_cols(H: int) -> int:
    """The payload row in BF16 columns: H E4M3 bytes, then A's fp32 bits (moe_prep_nki.x8_cols)."""
    return H // 2 + 2


def x8_payload_ref(x: torch.Tensor) -> torch.Tensor:
    """Host emulation of K1 v2's payload (plan 72): per row A = `fp8_dynamic.token_scale`(amax |x|) (a power of two),
    the E4M3 bytes of x / A (es_dr's x side: x / A exact in BF16, one E4M3 rounding), then A's fp32 bits; as a BF16
    view [R, H / 2 + 2] (a collective moves the bytes as they are). The E4M3 values stay within +-240, where the
    host's float8_e4m3fn and Trainium's e4m3 share their encoding."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD

    xf = x.float()
    A, iA = FD.token_scale(xf.abs().amax(-1, keepdim=True))
    q = (xf * iA).to(torch.bfloat16).float().to(FD.F8)
    raw = torch.cat([q.contiguous().view(torch.uint8), A.float().contiguous().view(torch.uint8)], 1)
    return raw.contiguous().view(torch.bfloat16)


def x8_decode(pay: torch.Tensor, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Payload [R, H / 2 + 2] -> (the E4M3 values of x / A as fp32 [R, H], A fp32 [R]) (host checks)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD

    raw = pay.cpu().contiguous().view(torch.uint8)
    assert raw.shape[1] == H + 4, (tuple(pay.shape), H)
    q = raw[:, :H].contiguous().view(FD.F8).float()
    A = raw[:, H:].contiguous().view(torch.float32)[:, 0]
    return q, A


def prep_tables(rec: torch.Tensor, e0: torch.Tensor, sdim: torch.Tensor, wd: torch.Tensor,
                variant: str = "k2") -> dict:
    """K2 on gathered records rec [T, 20] fp32, e0 [1, 1] int32 (the rank's first expert) -> the esplit tables (+
    "LH", the shared scratch)."""
    o = _KERNELS[variant][NPROG](rec, e0, sdim, wd)
    tabs = dict(zip(("hdr", "idx", "tt", "zt", "mt", "cnt", "LH"), o))
    tabs["sdim"] = sdim
    return tabs
