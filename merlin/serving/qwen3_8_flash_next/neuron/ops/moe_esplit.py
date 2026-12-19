"""Expert-split FP8 prefill experts with the combine in the kernel (plan 54): impls "fp8_es_*" for the bench (the
tables are built on the host, so they are not registered in `moe.IMPLS`; serving them needs a device-side table
prep, plan 55).

`esplit_tables` builds the kernel's tables (`moe_esplit_nki`) from the dense local routing weights on the host
(torch, CPU): the reference that plan 55's device prep (`moe_prep`, after the router and the routes' all-gather)
matches bitwise. The bench builds them outside the timed region and times the builder separately, for information.
- Row order: every list (an expert's S / M rows, the zero rows, the phase-2 classes) is ascending in `row_order`
  (the device prep's natural order: program halves, [128, T / 256] per half, transposed per column).
- Blocks: each local expert's rows split by kind, S rows (tokens with one local expert) and M rows (tokens with
  more), 128 rows a block. Pad entries (past a block's rows, null blocks, positions past the units) read x row 0
  with affinity 0 and write to the program's junk rows (out and stage), so every DMA stays in bounds.
- Units: (S block i, M block i) of one expert, i < max(#S blocks, #M blocks); the shorter kind's missing block is
  a null block.
- Positions: unit k runs at position k // nprog on program k % nprog (A at even positions, B at odd), so both
  programs and both slots get the same number of units (+-1); the position count is rounded up to even (null
  units, at most 2 nprog - 1). Every position loads its unit's expert (no reload skip: the kernel's trip is one
  basic block, `moe_esplit_nki`), so the unit order does not matter.
- LNC2 lockstep (j207): the kernel's loops are driven by the one count row only (trips, zero tiles after the loop,
  phase-2 tiles per class); a program with fewer zero / phase-2 tiles gets junk tiles (its junk rows of out).
- Combine:
  - S blocks scatter BF16(y) to their out rows (`out_layout`: the chunk-tail layout of a reduce-scatter over
    `world` ranks, so the collective takes out whole);
  - M blocks scatter fp32 y to token-major stage rows 256 + moff(t) + j (t's j-th local expert); a row's affinity
    and stage row come from the token table tt (row t (E_L + 1) + e);
  - phase 2: the multi-expert tokens by class (2, 3, 5, K local experts), each class's tiles of 256 dealt in pairs
    to the programs; a tile reads its tokens' (256 + moff, nloc) from tt, sums the k stage rows (the zero row past
    the token's own) and writes BF16 to the out row;
  - zero rows: tiles of 128 alternate between the programs, one per loop position (junk tiles past a program's
    own), the rest after the loop.
- The stage's slot blocks NMB: static per call (`stage_buckets`, the smallest that fits by default); a stage overflow
  (stage rows + K > 128 NMB) clamps the stage rows in bounds and is flagged by cnt[0, 2] (the rows in use).

`routed_esplit` runs a variant on the LNC2 grid and returns the kernel's BF16 rows in x's row order (world 1:
out[:T]), with no combine outside the kernel. Numerics on the `fp8_dynamic.pc_weights` forms (w_gu_pc / c_gu / w_down_pc / c_dn,
`pc_device`): "dr" = x8pc (`fp8_dynamic.expert_pcb_tok`), "p16" = `expert_p16`. A token's experts are summed in
fp32 in unit order, not in ascending expert order.
"""

from __future__ import annotations

import time

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

NPROG = 2
PMAX = 128
NB = 2  # row blocks per unit: S, M
HD = 1  # header columns: the unit's expert (rows p Up + u: program p's position u)
IDXC = 5  # idx columns: x rows of block 0, of block 1, out rows of block 0, token-table rows of block 0, of block 1

try:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K
    MODE, ABLATE = K.ESPLIT_MODE, K.ESPLIT_ABLATE
except ImportError:  # CPU-only host without nki
    K = None
    ABLATE = {"es_dr": None, "es_dr_sa": None, "es_p16": None, "es_dma": "dma", "es_dma_w": "dma_w", "es_pe": "pe",
              "es_when": "when", "es_dr8": None}
    MODE = {v: {"es_p16": "p16", "es_dr8": "dr8"}.get(v, "dr") for v in ABLATE}
# es_dr8 (plan 72): es_dr on K1 v2's gathered FP8 payload (moe_prep.x8_payload_ref) in place of BF16 rows, the same
# bytes out; it takes no BF16 x, so it is kept out of the BF16-row variant lists below
X8_VARIANTS = tuple(v for v in ABLATE if MODE[v] == "dr8")
VARIANTS = tuple(v for v in ABLATE if v not in X8_VARIANTS)
CORRECT = tuple(v for v in VARIANTS if ABLATE[v] is None)  # (the "when" ablation computes es_dr's result too)
TABLE_NAMES = ("hdr", "idx", "tt", "zt", "mt", "cnt", "sdim")


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    if K is None:
        return {}
    return {n: wrap_nki(nki.jit(fn)) for n, fn in K.ESPLIT_VARIANTS.items()}


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


# ---------------------------------------------------------------------------------------------------- tables
def k_max(EL: int) -> int:
    return min(M.TOP_K, EL)


def k_groups(K: int) -> tuple:
    """`moe_esplit_nki.k_groups`: the phase-2 classes (2, 3, 5, K)."""
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


def out_layout(T: int, world: int = 1) -> tuple[int, int]:
    """The chunk-tail layout of out [T + 256, H] for a reduce-scatter over `world` ranks: chunk c (rank c's rows,
    C = T / world of them) holds token rows c C .. c C + C - 1 at out rows c (C + J) .., then J = 256 / world junk
    rows, so the reduce-scatter takes the whole buffer (rank c gets its C rows, then J junk rows; no slice copy
    before the collective). world 1: out[:T] in token order, junk rows T .. T + 255. -> (C, J)."""
    if world < 1 or T % world or (NPROG * PMAX) % world:
        raise ValueError(f"T {T} and {NPROG * PMAX} must be divisible by world {world}")
    return T // world, NPROG * PMAX // world


def out_rows(t: torch.Tensor, T: int, world: int = 1) -> torch.Tensor:
    """Token rows -> out rows (`out_layout`)."""
    C, J = out_layout(T, world)
    return t + J * torch.div(t, C, rounding_mode="floor")


def junk_rows(T: int, world: int = 1) -> torch.Tensor:
    """[NPROG, 128] int64: each program's 128 junk rows of out (the 256 chunk-tail rows ascending, halves)."""
    C, J = out_layout(T, world)
    rows = (torch.arange(world).view(world, 1) * (C + J) + C + torch.arange(J).view(1, J)).flatten()
    return rows.view(NPROG, PMAX)


def routed_rows(out: torch.Tensor, T: int, world: int = 1) -> torch.Tensor:
    """The kernel's out [T + 256, H] -> its T token rows in token order (host checks)."""
    return out.index_select(0, out_rows(torch.arange(T), T, world).to(out.device))


def row_order(T: int) -> torch.Tensor:
    """[T] int64: the tokens in the lists' order rho (the device prep's natural row order: program h's half of the
    tokens as [128 q, T / 256 c] with t = h T / 2 + q T / 256 + c, transposed per c: rho = h T / 2 + 128 c + q).
    Every list of the tables (units' S / M rows, zero rows, phase-2 classes) is ascending in rho."""
    NC = T // (NPROG * PMAX)
    h, c, q = torch.meshgrid(torch.arange(NPROG), torch.arange(NC), torch.arange(PMAX), indexing="ij")
    return (h * (T // NPROG) + q * NC + c).flatten()


def table_rows(T: int, EL: int, nprog: int = NPROG) -> dict:
    """Static table sizes for T rows (worst case over routings): unit positions Up, zero tiles NZR, phase-2 tiles
    NMTG per class (NG classes), rows of the token table TT (+ 257 tail rows)."""
    if T % (nprog * PMAX):
        raise ValueError(f"T {T} must be a multiple of {nprog * PMAX}")
    units = T * k_max(EL) // PMAX + EL  # >= sum_e max(ceil(S_e / 128), ceil(M_e / 128))
    Up = 2 * -(-units // (2 * nprog)) + 2
    nz = T // (nprog * PMAX)
    NG = len(k_groups(k_max(EL)))
    return dict(Up=Up, NZR=Up + nz + 1, NG=NG, NMTG=nz, NMT=NG * nz, TT=T * (EL + 1))


def stage_buckets(T: int, EL: int) -> tuple:
    """The stage's slot-block counts NMB for T rows (token-major slots: the multi-expert tokens' local assignments,
    128 a block, + room for a phase-2 read of K rows): typical routings, skewed ones, the worst case (every token
    with K local experts)."""
    return (T // 128 + 8, T // 32 + 8, T * k_max(EL) // PMAX + 8)


def units_of(aff: torch.Tensor, order: torch.Tensor | None = None) -> list:
    """Dense local routing weights [T, E_L] -> the units [(e, S rows or None, M rows or None), ...] in expert order;
    rows ascending in `order` (`row_order`; default token order), 128 a block."""
    T = aff.shape[0]
    order = torch.arange(T) if order is None else order
    m = (aff != 0)[order]
    multi = m.sum(1) >= 2
    units = []
    for e in range(aff.shape[1]):
        r = m[:, e].nonzero().flatten()
        S, Mr = order[r[~multi[r]]], order[r[multi[r]]]
        sb = [S[i:i + PMAX] for i in range(0, len(S), PMAX)]
        mb = [Mr[i:i + PMAX] for i in range(0, len(Mr), PMAX)]
        units += [(e, sb[i] if i < len(sb) else None, mb[i] if i < len(mb) else None)
                  for i in range(max(len(sb), len(mb)))]
    return units


def esplit_tables(aff: torch.Tensor, nprog: int = NPROG, sizes: dict | None = None, nmb: int | None = None,
                  world: int = 1) -> tuple[dict, dict]:
    """Kernel tables for dense local routing weights aff [T, E_L] (fp32, 0 = not routed; CPU) -> (tables, stats);
    the layouts are `moe_esplit_nki`'s, and `moe_prep`'s device prep emits the same bytes. out rows in the
    `out_layout` of `world`; every list ascending in `row_order`. stats per program: units (real), null units,
    blocks (real), null blocks in real units, pad rows, weight loads (every position), S / M rows and blocks, junk S
    / M writes, zero tiles (junk), phase-2 tiles (junk) and gathers; the trips, the stage's blocks; the builder's
    time. A pad entry (past a block's rows, a null block, a position past the units): x row 0, the program's junk
    out row of its partition q (`junk_rows`), token-table row TT + 128 p + q (affinity 0, junk stage row 128 p + q).

    - Units (`units_of`, expert order); unit k at position k // nprog of program k % nprog; hdr[p Up + u] its expert
      (0 past the units).
    - idx[p Up + u, q, :] = (S x row, M x row, S out row, S token-table row, M token-table row): token-table row
      t (E_L + 1) + e.
    - tt[t (E_L + 1) + e] = (affinity bits (fp32), stage row if t has >= 2 local experts and routes to e else 0);
      tt[t (E_L + 1) + E_L] = (256 + moff(t), nloc(t)); tail TT + r = (0, r) for r < 256, TT + 256 = (ZR, 0). Stage
      rows, token-major: t's local experts (ascending) at 256 + moff(t) + j, moff = the exclusive prefix (token order)
      of the local-expert counts of the tokens with >= 2; clamped (only if the stage overflows: stage rows + K >
      128 NMB, flagged by cnt[0, 2] = the stage rows).
    - Zero rows (tokens without a local expert), tiles of 128: tile g on program g % nprog as its tile g // nprog.
    - Phase 2: the multi-expert tokens by class g (local-expert count in (k_{g-1}, k_g], k = `k_groups`); program
      p's tile c of class g = the class's entries 256 c + 2 q + p, at mt row (p NG + g) NMTG + c: (out row,
      token-table row t (E_L + 1) + E_L; pads TT + 256).
    - cnt (joint): trips - 1, zero tiles after the loop, the stage rows, tiles per class."""
    t_0 = time.perf_counter()
    aff = aff.float().cpu()
    T, EL = aff.shape
    KX = k_max(EL)
    KGS = k_groups(KX)
    sz = sizes or table_rows(T, EL, nprog)
    Up, NZR, NG, NMTG, TT = sz["Up"], sz["NZR"], sz["NG"], sz["NMTG"], sz["TT"]
    if nprog != NPROG:
        raise ValueError("the layouts are for the LNC2 grid")
    order = row_order(T)
    jr = junk_rows(T, world).to(torch.int32)
    qv = torch.arange(PMAX, dtype=torch.int32)
    m = aff != 0
    nloc = m.sum(1)
    multi = nloc >= 2
    units = units_of(aff, order)
    n_pos = max(2, 2 * -(-len(units) // (2 * nprog)))  # even, >= 2 (the last trip runs after the loop)
    ntrip = n_pos // 2
    if n_pos > Up:
        raise ValueError(f"tables exceed their static rows: {n_pos} positions, sizes {sz}")
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn  # exclusive prefix (token order)
    MR = int(mn.sum())  # stage slot rows in use
    buckets = stage_buckets(T, EL)
    NMB = nmb or next((b for b in buckets if b * PMAX >= MR + KX), buckets[-1])
    ZR = (nprog + NMB) * PMAX
    cpos = torch.cumsum(m.long(), 1) - m.long()
    start = torch.clamp(nprog * PMAX + moff, max=ZR - KX)  # = 256 + moff unless the stage overflows
    slot = torch.where(m & multi.view(T, 1), torch.clamp(nprog * PMAX + moff.view(T, 1) + cpos, max=ZR - 1), 0)

    # token table
    tt = torch.zeros(TT + 2 * PMAX + 1, 2, dtype=torch.int32)
    tv = tt[:TT].view(T, EL + 1, 2)
    tv[:, :EL, 0] = aff.view(torch.int32)
    tv[:, :EL, 1] = slot.to(torch.int32)
    tv[:, EL, 0] = start.to(torch.int32)
    tv[:, EL, 1] = nloc.to(torch.int32)
    tt[TT:TT + 2 * PMAX, 1] = torch.arange(2 * PMAX, dtype=torch.int32)
    tt[TT + 2 * PMAX] = torch.tensor([ZR, 0], dtype=torch.int32)

    st = {k: [0] * nprog for k in ("units", "null_units", "blocks", "null_blocks", "pad_rows", "weight_loads",
                                   "s_rows", "m_rows", "s_blocks", "m_blocks", "junk_s_writes", "junk_m_writes",
                                   "junk_zero_tiles", "junk_phase2_tiles", "experts")}
    hdr = torch.zeros(nprog * Up, HD, dtype=torch.int32)
    idx = torch.zeros(nprog * Up, PMAX, IDXC, dtype=torch.int32)
    for p in range(nprog):  # pads: x row 0, junk out rows, the junk token-table rows
        idx[p * Up:(p + 1) * Up, :, 2] = jr[p].view(1, PMAX)
        idx[p * Up:(p + 1) * Up, :, 3] = (TT + p * PMAX + qv).view(1, PMAX)
        idx[p * Up:(p + 1) * Up, :, 4] = (TT + p * PMAX + qv).view(1, PMAX)
    seen = [set() for _ in range(nprog)]
    for u in range(n_pos):
        for p in range(nprog):
            k = u * nprog + p
            st["weight_loads"][p] += 1
            if k >= len(units):
                st["null_units"][p] += 1
                st["junk_s_writes"][p] += 1
                st["junk_m_writes"][p] += 1
                continue
            e, S, Mr = units[k]
            rr = p * Up + u
            hdr[rr, 0] = e
            st["units"][p] += 1
            seen[p].add(e)
            for j, rows in enumerate((S, Mr)):
                if rows is None:
                    st["null_blocks"][p] += 1
                    st["junk_s_writes" if j == 0 else "junk_m_writes"][p] += 1
                    continue
                n = len(rows)
                st["blocks"][p] += 1
                st["pad_rows"][p] += PMAX - n
                idx[rr, :n, j] = rows.to(torch.int32)
                idx[rr, :n, 3 + j] = (rows * (EL + 1) + e).to(torch.int32)
                if j == 0:
                    idx[rr, :n, 2] = out_rows(rows, T, world).to(torch.int32)
                    st["s_rows"][p] += n
                    st["s_blocks"][p] += 1
                else:
                    st["m_rows"][p] += n
                    st["m_blocks"][p] += 1
    st["experts"] = [len(v) for v in seen]

    # zero rows: tile g on program g % nprog
    zero = order[(nloc == 0)[order]]
    ntz = -(-len(zero) // PMAX)
    zt = jr.repeat_interleave(NZR, 0).clone()  # [nprog NZR, 128]: junk rows
    nzt = [len(range(p, ntz, nprog)) for p in range(nprog)]
    zrows = [0] * nprog
    for g in range(ntz):
        p, i = g % nprog, g // nprog
        v = zero[g * PMAX:(g + 1) * PMAX]
        zt[p * NZR + i, :len(v)] = out_rows(v, T, world).to(torch.int32)
        zrows[p] += len(v)
    NZ = max(n_pos, max(nzt))
    if NZ > NZR:
        raise ValueError(f"zero tiles {NZ} exceed their static rows {NZR}")
    for p in range(nprog):
        st["junk_zero_tiles"][p] = NZ - nzt[p]

    # phase 2: classes, pair tiles, static regions
    mt = torch.zeros(nprog * NG * NMTG, PMAX, 2, dtype=torch.int32)
    for p in range(nprog):
        mt[p * NG * NMTG:(p + 1) * NG * NMTG, :, 0] = jr[p].view(1, PMAX)
        mt[p * NG * NMTG:(p + 1) * NG * NMTG, :, 1] = TT + 2 * PMAX
    cnt = torch.zeros(1, 3 + KX, dtype=torch.int32)
    ph = {"phase2_tokens": [0] * nprog, "phase2_gathers": [0] * nprog}
    lo = 1
    for g, kg in enumerate(KGS):
        cls = order[(multi & (nloc > lo) & (nloc <= kg))[order]]
        lo = kg
        nt = -(-len(cls) // (nprog * PMAX))
        if nt > NMTG:
            raise ValueError(f"class {g}: {nt} tiles exceed {NMTG}")
        cnt[0, 3 + g] = nt
        for p in range(nprog):
            mine = cls[p::nprog]
            ph["phase2_tokens"][p] += len(mine)
            ph["phase2_gathers"][p] += nt * kg
            for c in range(nt):
                v = mine[c * PMAX:(c + 1) * PMAX]
                if len(v) == 0:
                    st["junk_phase2_tiles"][p] += 1
                    continue
                r = (p * NG + g) * NMTG + c
                mt[r, :len(v), 0] = out_rows(v, T, world).to(torch.int32)
                mt[r, :len(v), 1] = (v * (EL + 1) + EL).to(torch.int32)
    cnt[0, 0], cnt[0, 1], cnt[0, 2] = ntrip - 1, NZ - n_pos, MR
    tabs = dict(hdr=hdr, idx=idx, tt=tt, zt=zt, mt=mt, cnt=cnt, sdim=torch.zeros(1, NMB, dtype=torch.int32))
    st.update(ph, ntrip=ntrip, positions=n_pos, zero_rows=zrows,
              zero_tiles=NZ, phase2_tiles=int(cnt[0, 3:].sum()), stage_rows=MR, stage_blocks=-(-MR // PMAX),
              stage_nmb=NMB, stage_overflow=MR + KX > NMB * PMAX, local_assignments=int(m.sum()),
              multi_tokens=int(multi.sum()), tokens_with_local=int((nloc > 0).sum()),
              max_expert_rows=int(m.sum(0).max()) if EL else 0,
              split_experts=len(set.intersection(*seen)) if nprog > 1 else 0, world=world,
              build_ms=round(1e3 * (time.perf_counter() - t_0), 2))
    return tabs, st


def stats_bytes(st: dict, H: int, I: int, nprog: int = NPROG) -> list[dict]:
    """Per program, the bytes the kernel moves (derived from the table stats; tables and scales left out): FP8
    weights (every position), BF16 x rows (2 blocks per position, pads and null blocks included), BF16 out rows of
    every block 0 (S, junk included), fp32 stage rows of every block 1 (M, junk included), zero tiles (junk
    included), phase 2 (k fp32 gathers + one BF16 out row per tile row, junk tiles included)."""
    out = []
    n = st["positions"]
    for p in range(nprog):
        b = dict(weights=n * 3 * H * I, x_rows=n * NB * PMAX * 2 * H, s_writes=n * PMAX * 2 * H,
                 m_writes=n * PMAX * 4 * H, zero_rows=st["zero_tiles"] * PMAX * 2 * H,
                 phase2=st["phase2_gathers"][p] * PMAX * 4 * H + st["phase2_tiles"] * PMAX * 2 * H)
        b["total"] = sum(b.values())
        out.append(b)
    return out


# ---------------------------------------------------------------------------------------------------- wrapper
def pc_forms(w: dict):
    EL = w["w_gu_pc"].shape[0]
    return (w["w_gu_pc"].reshape(EL, -1), w["c_gu"].float().contiguous(), w["w_down_pc"].reshape(EL, -1),
            w["c_dn"].float().contiguous())


def pc_device(w_host: dict, device) -> tuple[dict, dict]:
    """(the x8pc weight forms of a rank on `device`, the host forms): `fp8_dynamic.pc_weights` of its host FP8
    experts."""
    pc = FD.pc_weights(w_host)
    return {k: v.to(device) for k, v in pc.items()}, pc


def local_affinities(topk_w, topk_ids, expert_start: int, EL: int) -> torch.Tensor:
    wl, lid, _ = M.local_routing(topk_w, topk_ids, expert_start, EL)
    return M.dense_affinities(wl, lid, EL)


def table_args(variant: str, tabs: dict, device=None) -> list:
    return [tabs[n] if device is None else tabs[n].to(device) for n in TABLE_NAMES]


def routed_esplit(x, topk_w, topk_ids, w, expert_start=0, variant: str = "es_dr"):
    """Routed experts by the esplit kernel `variant`: x [T, H] BF16 -> [T, H] BF16 (the kernel's out[:T], a
    contiguous view). The tables are built on the host (`esplit_tables`), so this runs outside a traced region."""
    kern = _KERNELS.get(variant)
    if kern is None:
        raise RuntimeError("routed_esplit needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    T, EL = x.shape[0], w["w_gu_pc"].shape[0]
    aff = local_affinities(topk_w.float().cpu(), topk_ids.cpu(), int(expert_start), EL)
    tabs, _ = esplit_tables(aff)
    return kern[NPROG](x.contiguous(), *pc_forms(w), *table_args(variant, tabs, x.device))[0][:T]


def _make_impl(variant: str):
    def impl(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
        return routed_esplit(x, topk_w, topk_ids, w, expert_start, variant)

    impl.fp8_native = True
    impl.__name__ = f"routed_esplit_{variant}"
    return impl


IMPLS = {f"fp8_{v}": _make_impl(v) for v in CORRECT}  # bench only (host tables): not in moe.IMPLS


# ---------------------------------------------------------------------------------------------------- references
def expert_p16(x: torch.Tensor, qg: torch.Tensor, cg: torch.Tensor, qd: torch.Tensor, cd: torch.Tensor,
               aff: torch.Tensor) -> torch.Tensor:
    """One expert in the p16 kernel's numerics (mode "p16", plan 52): weight-only FP8 on the x8pc weight forms (one
    scale per 128-row output block), BF16 x and h. x [n, H] (BF16 values), q' / c as `fp8_dynamic.expert_pcb_tok`,
    aff [n]. fp32 products and accumulation; the kernel's order: g = silu(G c_g), h = BF16((U c_u) g), y = (D aff)
    c_dn. Returns fp32 [n, H] (affinity applied)."""
    xf = x.float()
    G = (xf @ qg.float().t()) * cg.float().repeat_interleave(128)
    I = qg.shape[0] // 2
    h = (G[:, I:] * torch.nn.functional.silu(G[:, :I])).bfloat16().float()
    return ((h @ qd.float().t()) * aff.float().view(-1, 1)) * cd.float().repeat_interleave(128)


def routed_pc_reference(x, topk_w, topk_ids, wpc: dict, expert_start: int, mode: str = "dr") -> torch.Tensor:
    """Host emulation of a variant's numerics on the `pc_weights` forms: mode "dr" `fp8_dynamic.expert_pcb_tok`
    (= `fp8_dynamic.routed_pc_reference`), "p16" `expert_p16`, per routed local expert on its rows. Rows without a
    local expert are exactly 0. fp32 [T, H]."""
    if mode in ("dr", "dr8"):
        return FD.routed_pc_reference(x, topk_w, topk_ids, wpc, expert_start)
    EL, H, _, I = wpc["w_gu_pc"].shape
    aff = local_affinities(topk_w.float(), topk_ids, expert_start, EL)
    out = torch.zeros(x.shape[0], H)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        qg = wpc["w_gu_pc"][e].float().permute(1, 2, 0).reshape(2 * I, H)
        out[r] += expert_p16(x[r], qg, wpc["c_gu"][e], wpc["w_down_pc"][e].float().t(), wpc["c_dn"][e], aff[r, e])
    return out


# ---------------------------------------------------------------------------------------------------- checks
def check_rows(name, T, case, yn, yc, tol, row_tol):
    """rel / per-row rel of yn against yc (fp32 [T, H]); rows where yc is 0 must be exactly 0."""
    err, ref = (yn - yc).norm(dim=1), yc.norm(dim=1)
    live = ref > 0
    r = dict(T=T, case=case, finite=bool(torch.isfinite(yn).all()),
             rel=float((yn - yc).norm() / yc.norm().clamp_min(1e-30)),
             row_rel_max=float((err[live] / ref[live]).max()) if bool(live.any()) else 0.0,
             zero_rows_exact=bool((yn[~live] == 0).all()))
    ok = r["finite"] and r["zero_rows_exact"] and (not bool(live.any()) or (r["rel"] < tol
                                                                             and r["row_rel_max"] < row_tol))
    if not ok:
        i = int((err / ref.clamp_min(1e-30)).argmax())
        raise RuntimeError(f"{name} self-test failed: {r}; row {i}: new {yn[i, :6].tolist()} reference "
                           f"{yc[i, :6].tolist()}")
    return r


def self_test_routing(T: int, EL: int, es: int, case: str, seed: int = 0):
    """Global top-k (fp32 weights, int64 ids) of the checks: `moe.fp8_self_test_routing`'s "uniform", "none", "all"
    (10 local experts per token); "skew": every row's first slot on one of 3 hot local experts (~T/3 rows each);
    "padded": rows from T/4 + 17 on are one repeated pad token whose 10 ids include local experts 3 and 7 (an
    engine-padded chunk); "sparse<n>": only rows 0 .. n - 1 hold a local expert, one each, all distinct; "hot":
    local expert 3 in every row (one expert with all T rows: split across both programs, many units of one expert
    in a slot). (plan 27's `moe_xmajor_fp8.prefill_routing` plus "hot".)"""
    if case in ("uniform", "none", "all"):
        return M.fp8_self_test_routing(T, EL, es, case, seed=seed)
    if case.startswith("sparse"):
        n = int(case[6:])
        tw, tid = M.fp8_self_test_routing(T, EL, es, "none", seed=seed)
        tid[:n, 0] = es + (torch.arange(n) * 7 + 3) % EL
        return tw, tid
    tw, tid = M.fp8_self_test_routing(T, EL, es, "uniform", seed=seed)
    g = torch.Generator().manual_seed(seed + 7)
    if case == "skew":
        hot = es + torch.tensor([1, 2, 5])[torch.randint(0, 3, (T,), generator=g)]
        clash = (tid[:, 1:] == hot.view(T, 1)).any(1)
        tid[:, 0] = torch.where(clash, tid[:, 0], hot)
    elif case == "padded":
        n_valid = T // 4 + 17
        other = torch.tensor([e for e in range(M.N_EXPERTS) if not es <= e < es + EL])
        pad = torch.cat([torch.tensor([es + 3, es + 7]), other[torch.randperm(len(other), generator=g)[:M.TOP_K - 2]]])
        tid[n_valid:] = pad
        tw[n_valid:] = tw[n_valid]
    elif case == "hot":
        has = (tid == es + 3).any(1)
        tid[~has, 0] = es + 3
    else:
        raise ValueError(case)
    return tw, tid


def es_self_test(w_host: dict, pc_host: dict, device, variant: str, cases, run=None, log=print,
                 tol_emul: float = 5e-3, tol_fp32: float = 0.1, row_tol_emul: float | None = None) -> list:
    """Device check of an esplit variant on the rank's real weights: vs the host emulation of its numerics
    (`routed_pc_reference`: rel < tol_emul, every row < row_tol_emul, default 20 tol_emul; differences: fp32
    summation order of a token's experts, the ScalarE silu, the rare E4M3 / BF16 ties they move) and vs the fp32
    reference on the checkpoint bytes (`moe.routed_fp8_reference`, rel < tol_fp32). Rows without a local expert
    exactly 0. cases: (T, case) or (T, case, x, topk_w, topk_ids) (e.g. text rows with the real router)."""
    if run is None:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        def run(fn, *args):
            return rt.compile(fn)(*args).cpu()

    EL, H = w_host["w_gu"].shape[0], w_host["w_gu"].shape[1]
    es = int(w_host["expert_start"])
    keys = ("w_gu", "w_gu_s", "w_down", "w_down_s")
    wd = [pc_host[k].to(device) for k in ("w_gu_pc", "c_gu", "w_down_pc", "c_dn")]
    wd = list(pc_forms(dict(zip(("w_gu_pc", "c_gu", "w_down_pc", "c_dn"), wd))))
    kern = _KERNELS[variant]

    def new(x, *rest):
        return kern[NPROG](x, *rest)[0][:x.shape[0]]

    res = []
    for i, c in enumerate(cases):
        t0 = time.time()
        if len(c) == 5:
            T, case, x, tw, tid = c
        else:
            T, case = c
            x = torch.randn(T, H, generator=torch.Generator().manual_seed(300 + i)).to(torch.bfloat16)
            tw, tid = self_test_routing(T, EL, es, case, seed=i)
        tabs, st = esplit_tables(local_affinities(tw.float(), tid, es, EL))
        nt = torch.get_num_threads()
        torch.set_num_threads(min(nt, 4))
        try:
            ye32 = routed_pc_reference(x, tw, tid, pc_host, es, MODE[variant])
            yc = M.routed_fp8_reference(x, tw, tid, {k: w_host[k].cpu() for k in keys}, es)
        finally:
            torch.set_num_threads(nt)
        yn = run(new, x.to(device), *wd, *table_args(variant, tabs, device)).float()
        r = check_rows(f"esplit {variant!r} vs emulation", T, case, yn, ye32.bfloat16().float(), tol_emul,
                       20 * tol_emul if row_tol_emul is None else row_tol_emul)
        r32 = check_rows(f"esplit {variant!r} vs fp32", T, case, yn, yc, tol_fp32, 5 * tol_fp32)
        r.update(rel_fp32=r32["rel"], row_rel_max_fp32=r32["row_rel_max"], secs=round(time.time() - t0, 1),
                 **{k: st[k] for k in ("ntrip", "units", "null_units", "null_blocks", "split_experts",
                                       "multi_tokens", "stage_blocks", "stage_nmb")})
        res.append(r)
    log(f"esplit {variant!r} self-test passed: " + ", ".join(
        f"T={r['T']} {r['case']} rel {r['rel']:.2e} (fp32 {r['rel_fp32']:.2e})" for r in res))
    return res
