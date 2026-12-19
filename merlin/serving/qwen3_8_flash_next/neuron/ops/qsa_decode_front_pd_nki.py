"""Plan 58 + V2: PD_DECODE_8C's sharded QSA decode front selection (kv_shards 2) as two NKI kernels, K_F and K_S, in
place of today's three launches (`qsa_decode_scores`, the radix select `qsa_topk512v`, the counting threshold) and
their ~35 XLA glue ops (`qsa_sharded.decode_masked_nki` + `select_masked4`). Plain functions: `qsa_decode_front_pd`
applies `nki.jit` and launches every entry on the LNC2 grid (`[2]`). Every masked value is bit-for-bit identical to
`qsa_decode_scores`, and the selected top-512 `(val, gid)` and `(group, valid)` sets are bit-for-bit identical to
today's, exact lowest-id tie-breaking included.

K_F `qsa_dec_front_l{5,4,3,1}(q_idx, comp, lbt, gid, pos)` -> cand [2, R, 512] fp32: plane 0 the values, plane 1 the
    gids (fp32) of the rank's exact local top-512 set of each row (gid = id + (S - 1)(id & -8) + 8 s), ready for the
    "kv" all-gather.
      q_idx [R, 4, 128] bf16      the rows' indexer queries
      comp  [NBLK, 8, 128]        the rank's compressed-key pool (bf16 or float8_e4m3, viewed [NBLK, 1024])
      lbt   [R, NLB] int32        local block tables (NLB = C / 64, a multiple of 128), clamped into the pool here
      gid   [>= 8 NLB] fp32       the rank's resident gid table (`qsa_sharded.gid_table`); gid[0] = 8 s gives the shard
      pos   [R] int32             the rows' positions
    L rows per sequence (static, the entry): rows L b .. L b + L - 1 share sequence b's block table; the kernel reads
    the table of row L b only. Program p owns sequences [p R / (2L), (p + 1) R / (2L)): equal static trip counts on
    both LNC2 programs.
    1. scores (`_scores`, bit-exact with `qsa_decode_scores`): per (sequence, 128-block chunk) one SWDGE gather of 128
       block rows (ring of 24 for FP8 / 16 for BF16); for FP8, ScalarE E4M3 -> BF16 cast runs decoupled 1 chunk ahead
       into a 3-slot `src_b` ring while TensorE runs 8 transposes + 8 matmuls and VectorE evicts PSUM (zero ScalarE
       contention, zero cast -> transpose stall); `CB = 16` fits up to 16 chunks per PSUM bank for L = 1 (4x fewer
       epilogues); epilogue on VectorE in today's exact op order into double-buffered `M` -> HBM `H` on `sync` queue.
    2. selection (`_select`, bf16 prefilter + short/pad fast path + synced exact fallback):
       - per 8-row Layout-A tile (double-buffered `xa` load from `H` on `sync`): ScalarE fp32 -> bf16 truncation,
         GpSimd `nisa.topk(n=NL, k=768, sorted=True)` -> candidate ids in private HBM; direct in-SBUF B01/B02-safe
         `nc_n_gather` from `xa` (width n = NL / 16 <= 2,048, P = 128) + 4-byte TensorE `E` reduce -> exact fp32
         `cv_all [Rp, 768]` (no second scan of `H`!);
       - `_pf_select_tiebreak` (16 low-bit passes over 768 cols + exact in-candidate lowest-id tie-breaking across
         `cb_all`, all Rp rows in parallel, zero TensorE round-trips — resolves any <= 256-way tie at rank 512 with
         zero fallback!) + exact short/padding-row certificate (nvl <= 512 -> cols 0..511);
       - B02-safe (P = 128) compaction 768 -> 512, bit-exact short-row blend, gid pack -> `cand`;
       - single LNC2-synchronized 0/1 `nl.fori_loop` fallback (`pf_fallback_loops`, B08-safe) rerunning exact 32-round
         `_exact_select` only if any row on either core was uncertified or cut (e.g. exact ties at rank 512).
K_S `qsa_dec_count_emit(cand, cand_all, pos, gid)` -> (groups [R, 513] int32, vmask [R, 2052] bf16): the decode
    attention kernel's inputs, `select_masked4`'s (groups, valid) bit for bit.
      cand     [2, R, 512] fp32  this rank's K_F output (its own candidates)
      cand_all [4, R, 512] fp32  the "kv" all-gather of cand over the 2 shards (shard s at planes 2 s, 2 s + 1)
    Count (`qsa_sharded_count_nki`'s radix-16 digits: 4 + 4 + 4 passes) over the 1,024 real candidates of each row
    (today: 2,048 with 1,024 `count_pad` fillers, 32 rows of which 8 copies): row b of the program on the 8
    partitions s 4 RP + m RP + b (m: 128-candidate quarter), the per-row totals by one TensorE matmul with the 0/1
    "same row" matrix; thr / on / G* exact integers, so identical to today's. Emission on the own shard's partitions
    m RP + b (where the count left each row's thr / on / G*): gvalid = (lv > thr) | (lv == thr & on & gid <= G*),
    local id = ((gid >> 4) << 3) | (gid & 7), groups = gvalid ? id : 0, the open group's local id in column 512,
    vmask 4 x gvalid per slot and the open group's causal tail (owner only). 8 RP <= 128: a program's rows run in
    one pass up to RP = 16 (R <= 32), else in equal chunks of <= 16 rows (B12 / B16 verify: 2 x 9 / 2 x 12), each
    chunk the same instructions on its rows (every value of a row stays on that row's partitions: per-row exact).

Ablation entries (plan 58 bench, rule D1: each writes a live sink): `qsa_dec_front_l3_scores` (K_F's scores only:
the masked values [R, NL] to HBM) and `qsa_dec_front_sel` (K_F's select + pack only, from masked values in HBM).
`qsa_dec_front_l{5,4,3,1}_dbg` also return the masked values [R, NL] (the self-test's P1 check against
`qsa_decode_scores`).

Device-safety forms (qsa_sharded_decode_nki's + SDK 2.33 B01/B02/B07/B08/B14): runtime offsets only on HBM sources
(indirect_dim 0, one row per partition), offset tiles are dedicated int32 SBUF tensors written by tensor_copy, block
ids clamped in SBUF, every DMA at oob_mode error, no dma_transpose, no runtime-offset write; single-pass matmuls and
transposes in whole-bank PSUM tiles; bit ops write their source's dtype; every `nc_n_gather` runs at width <= 2,048
(B01) and P = 128 (B02); HBM scratch writes and reshaped reads share the `sync` queue; no GpSimd broadcast
tensor_tensor (rule D2).
"""

import math

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .qsa_decode_select_nki import (H_COL, K2, KC2, KMIN_COL, LOW_BITS, PPR, RT, _values, _values_consts,
                                    pf_fallback_loops, pf_flag)
from .qsa_sharded_decode_nki import BLK_W, GPB, IDX_DIM, IDX_HEADS, NEG, RING, SCALE, TIE_EPS

PMAX = 128
K = 512                  # qsa_sharded.K_SEL
KC = K // PPR            # 32: ids per partition of a layout-A row
S = 2                    # kv shards (PD_DECODE_8C)
LOG_8S = 4               # log2(8 S): local id = ((gid >> 4) << 3) | (gid & 7)
CB = 16                  # max 128-block chunks per PSUM bank group (L=1 -> 16, L=3/4 -> 4, L=5 -> 2; <= 512 fp32 cols)
RING_FP8 = 24            # FP8 chunk gathers in flight (1 KiB/part each -> 24 KiB < BF16's 32 KiB)
CB_RING = 3              # cast FP8 -> BF16 chunk buffers (decouples ScalarE cast from TensorE transpose)
KT_BUFS = 3              # transposed chunk buffers
# K_S
QP = 4                   # 128-candidate quarters of a shard's 512 candidates (partitions per row and shard)
F = K // QP              # 128 candidates per partition
KSEL = 512.0
GBIG = 2.0 ** 17         # qsa_sharded._GID_BIG
R16 = 4
NJ = 16
GID_BITS = 16            # G* digits: every gid < 2^16 (C <= 262,144 at kv_shards 2); G* is the same at any width
                         # covering the gids (the need-th smallest tied gid), unused when not on


def _prog():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, pid


def _bcast_s8(gid, P):
    """[P, 1] fp32 8 s = gid[0] on every partition (stride-0 HBM read)."""
    s8 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s8, src=gid.ap(pattern=[[0, P], [1, 1]], offset=0), dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.scalar)
    return s8


# ============================================================================================= K_F: scores
def _scores(q_idx, comp, lbt, gid, pos, L, H, hrow0, dbg, r0, Rp):
    """Masked values of the program's rows [r0, r0 + Rp) (Rp / L sequences) -> H rows [hrow0, hrow0 + Rp)
    ([rows, NL] fp32, local group lg = p NTG + t at column lg); dbg: also to that HBM tensor's rows [r0, r0 + Rp)."""
    R, NLB = lbt.shape
    NR = comp.shape[0]
    NC = NLB // PMAX
    NTG = NC * GPB
    NL = NTG * PMAX
    Sp = Rp // L
    ncol = L * IDX_HEADS
    NQ = Rp * IDX_HEADS
    cb_max = 1 << (max(1, 512 // (GPB * ncol)).bit_length() - 1)  # largest power-of-2 chunks fitting one 512-col PSUM bank
    cb = min(CB, cb_max, NC)
    kernel_assert(NC % cb == 0 and cb * GPB * ncol <= 512,
                  f"qsa_dec_front: L={L}, NC={NC}, cb={cb}, ncol={ncol} does not fit one PSUM bank")
    nbg = NC // cb
    GW = cb * GPB                   # groups per partition of one bank group
    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    cdt = fp8 if comp.dtype != bf16 else bf16
    comp_in = comp if comp.dtype in (bf16, fp8) else comp.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    sync, hw = nisa.engine.sync, nisa.dge_mode.hwdge
    comp_rows = comp_in.reshape((NR, BLK_W))

    # block ids [p, s, c] = lbt[r0 + L s, p NC + c], clamped into the pool (int32, exact)
    lb_sb = nl.ndarray((PMAX, Sp, NC), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lb_sb, src=lbt.ap(pattern=[[NC, PMAX], [L * NLB, Sp], [1, NC]], offset=r0 * NLB),
                  dge_mode=hw, engine=sync)
    nisa.tensor_scalar(dst=lb_sb, data=lb_sb, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1,
                       engine=vec)
    gid_sb = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_sb, src=gid.ap(pattern=[[NTG, PMAX], [1, NTG]], offset=0), dge_mode=hw, engine=act)
    tie = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie, data=gid_sb, op0=nl.multiply, operand0=TIE_EPS, engine=vec)
    # og [p, r] = (pos + 1) >> 2 of each row on every partition (stride-0 read; int32 shift, exact fp32 copy)
    pos_sb = nl.ndarray((PMAX, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_sb, src=pos.ap(pattern=[[0, PMAX], [1, Rp]], offset=r0), dge_mode=hw, engine=sync)
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.add, operand0=1, engine=vec)
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.right_shift, operand0=2, engine=vec)
    og_sb = nl.ndarray((PMAX, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=og_sb, src=pos_sb, engine=vec)

    # q^T [128 d, (row, head)] (bit-exact TensorE transpose; chunked in <=128-row tiles for NQ > 128, e.g. R=72..128)
    qT = nl.ndarray((PMAX, NQ), dtype=bf16, buffer=nl.sbuf)
    qs = nl.ndarray((PMAX, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    for q0 in range(0, NQ, PMAX):
        qn = min(PMAX, NQ - q0)
        nisa.dma_copy(dst=qs[0:qn, :],
                      src=q_idx.ap(pattern=[[IDX_DIM, qn], [1, IDX_DIM]], offset=(r0 * IDX_HEADS + q0) * IDX_DIM),
                      dge_mode=hw, engine=act)
        pq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pq[:, 0:qn], data=qs[0:qn, :], engine=tens)
        nisa.tensor_copy(dst=qT[:, q0:q0 + qn], src=pq[:, 0:qn], engine=vec)

    items = [(s, c) for s in range(Sp) for c in range(NC)]
    n_items = len(items)
    nring = min(RING_FP8 if cdt != bf16 else RING, n_items)
    bufs = [nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf) for _ in range(nring)]
    vi_ring = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(nring)]
    src_b_ring = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(CB_RING)] if cdt != bf16 else None
    kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(KT_BUFS)]
    vis = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
    negm = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
    m_bufs = [nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf) for _ in range(min(2, Sp))]
    r_tmp = nl.ndarray((PMAX, GW * ncol), dtype=f32, buffer=nl.sbuf)
    sm_tmp = nl.ndarray((PMAX, GW * L), dtype=f32, buffer=nl.sbuf)
    x_tmp = nl.ndarray((PMAX, L, GW), dtype=f32, buffer=nl.sbuf)
    state = {}

    def gather(k):
        s, c = items[k]
        vi = vi_ring[k % nring]
        nisa.tensor_copy(dst=vi, src=lb_sb[:, s, c:c + 1], engine=vec)
        nisa.dma_copy(dst=bufs[k % nring],
                      src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0, vector_offset=vi,
                                       indirect_dim=0))

    def cast(k):
        # Trainium E4M3 -> BF16 (exact) on ScalarE, issued 1 chunk ahead of TensorE transposes
        nisa.activation(dst=src_b_ring[k % CB_RING], op=nl.copy, data=bufs[k % nring])
        if k + nring < n_items:
            gather(k + nring)  # bufs[k % nring] is free once its cast is issued

    def transposes(k):
        src = src_b_ring[k % CB_RING] if cdt != bf16 else bufs[k % nring]
        dst = kT[k % KT_BUFS]
        pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)    # 8 transposes: one PSUM bank
        for j in range(GPB):
            nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
        # For FP8, ScalarE is dedicated to cast(k+2), so evict PSUM on VectorE (eliminates ScalarE contention!).
        # For BF16, keep 3 of 4 evictions on ScalarE (VectorE runs epilogue).
        evict_eng = vec if cdt != bf16 else (act if k % 4 != 3 else vec)
        nisa.tensor_copy(dst=dst, src=pt, engine=evict_eng)
        if cdt == bf16 and k + nring < n_items:
            gather(k + nring)  # the buffer is free once its transposes are issued (WAR tracked by the compiler)

    def seq_masks(s):
        """vis [p, l, t] = 1.0 iff gid < og (row L s + l), negm = (vis - 1) 1e30 (`qsa_decode_scores`' ops)."""
        nisa.tensor_tensor(dst=vis, data1=gid_sb.expand_dim(1).broadcast(1, L),
                           data2=og_sb[:, s * L:(s + 1) * L].expand_dim(2).broadcast(2, NTG), op=nl.less, engine=vec)
        nisa.tensor_scalar(dst=negm, data=vis, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG,
                           engine=vec)

    def epilogue(s, g, ps):
        """Bank group g of sequence s: today's per-element op sequence on the L rows' [128, GW, 4]."""
        M = m_bufs[s % len(m_bufs)]
        t0 = g * GW
        nisa.tensor_scalar(dst=r_tmp, data=ps.reshape((PMAX, GW * ncol)), op0=nl.maximum, operand0=0.0, engine=vec)
        nisa.tensor_reduce(dst=sm_tmp, op=nl.add, data=r_tmp.reshape((PMAX, GW * L, IDX_HEADS)), axis=2)
        nisa.tensor_scalar(dst=x_tmp, data=sm_tmp.reshape((PMAX, GW, L)).permute((0, 2, 1)), op0=nl.multiply,
                           operand0=SCALE, engine=vec)
        nisa.tensor_tensor(dst=x_tmp, data1=x_tmp, data2=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L),
                           op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=x_tmp, data1=x_tmp, data2=vis[:, :, t0:t0 + GW], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=M[:, :, t0:t0 + GW], data1=x_tmp, data2=negm[:, :, t0:t0 + GW], op=nl.add, engine=vec)
        if g == nbg - 1:  # the sequence's L rows -> HBM ([rows, NL], lg = p NTG + t), on sync queue (matches _select)
            nisa.dma_copy(dst=H.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(hrow0 + s * L) * NL), src=M,
                          dge_mode=hw, engine=sync)
            if dbg is not None:
                nisa.dma_copy(dst=dbg.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(r0 + s * L) * NL),
                              src=M, dge_mode=hw, engine=act)

    def matmuls(k):
        s, c = items[k]
        g, cc = c // cb, c % cb
        if c == 0:
            seq_masks(s)
        if cc == 0:
            state["ps"] = nl.ndarray((PMAX, GW, ncol), dtype=f32, buffer=nl.psum)  # one bank (<= 512 fp32)
        ps = state["ps"]
        src = kT[k % KT_BUFS]
        for j in range(GPB):
            nisa.nc_matmul(dst=ps[:, cc * GPB + j, :], stationary=src[:, j, :],
                           moving=qT[:, s * ncol:(s + 1) * ncol], accumulate=False)
        if cc == cb - 1:
            epilogue(s, g, ps)

    for k in range(nring):
        gather(k)
    if cdt != bf16:
        cast(0)
        if n_items > 1:
            cast(1)
    transposes(0)
    for k in range(n_items):
        if cdt != bf16 and k + 2 < n_items:
            cast(k + 2)
        if k + 1 < n_items:
            transposes(k + 1)
        matmuls(k)


# ============================================================================================= K_F: select
def _block_consts():
    """`qsa_topk512v`'s block constants: g_sb [128, 128] bf16 (same 16-partition row group), l_sb (and p < q)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    gq = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=gq, pattern=[[1, RT], [0, PPR]], offset=0, channel_multiplier=0)       # q // 16
    gp = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=gp, pattern=[[0, 1]], offset=0, channel_multiplier=1)                  # p
    nisa.tensor_scalar(dst=gp, data=gp, op0=nl.right_shift, operand0=4, engine=vec)      # p // 16
    d = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)               # q - p
    gqf, gpf, df = (nl.ndarray(sh, dtype=f32, buffer=nl.sbuf) for sh in ((PMAX, PMAX), (PMAX, 1), (PMAX, PMAX)))
    nisa.tensor_copy(dst=gqf, src=gq, engine=vec)
    nisa.tensor_copy(dst=gpf, src=gp, engine=vec)
    nisa.tensor_copy(dst=df, src=d, engine=vec)
    g_sb = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g_sb, data=gqf, op0=nl.equal, operand0=gpf, engine=vec)
    lt = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lt, data=df, op0=nl.greater, operand0=0.0, engine=vec)
    l_sb = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=l_sb, data1=g_sb, data2=lt, op=nl.multiply, engine=vec)
    return g_sb, l_sb


def _pf_gather_consts():
    """Minimal constants for direct Layout-A candidate value gather: pm [128, 1] fp32 = p % 16,
    E [128, 8] bf16 = (p // 16 == r)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    pi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
    pm = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pm, src=pi, engine=vec)
    e = nl.ndarray((PMAX, RT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=e, pattern=[[-PPR, RT]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=e, data=e, op0=nl.right_shift, operand0=4, engine=vec)
    ef = nl.ndarray((PMAX, RT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ef, src=e, engine=vec)
    E = nl.ndarray((PMAX, RT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=E, data=ef, op0=nl.equal, operand0=0.0, engine=vec)
    return pm, E


class _Tile:
    """One layout-A tile of `rows` <= 8 rows (P = 16 rows partitions): its values and threshold-search state."""

    def __init__(self, Hv, hrow, grow, rows, n, cdt, junk, xa=None):
        f32, i32 = nl.float32, nl.int32
        self.grow, self.rows, self.P = grow, rows, rows * PPR
        P = self.P
        self.xa = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf) if xa is None else xa
        nisa.dma_copy(dst=self.xa[0:P, :], src=Hv[hrow * PPR:hrow * PPR + P, :], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync)
        self.junk = junk
        self.cnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
        self.tot = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
        self.q = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        self.thr = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        self.msk = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)


def _count(t, b):
    """Round b's compare-and-count over the tile (b = 31: x >= +0.0, the sign round)."""
    P = t.P
    rhs = 0.0 if b == 31 else t.thr[0:P, :].view(nl.float32)
    nisa.tensor_scalar_reduce(dst=t.junk[0:P, :], data=t.xa[0:P, :], op0=nl.greater_equal, operand0=rhs,
                              reduce_op=nl.add, reduce_res=t.cnt[0:P, :])


def _update(t, b, g_sb, kf):
    """Round b's row total (TensorE) and threshold-pattern update (`_radix`'s ops)."""
    P = t.P
    nisa.nc_matmul(dst=t.tot[0:P, :], stationary=g_sb[0:P, 0:P], moving=t.cnt[0:P, :], accumulate=False)
    if b == 31:
        nisa.tensor_scalar(dst=t.q[0:P, :], data=t.tot[0:P, :], op0=nl.greater_equal, operand0=kf,
                           op1=nl.subtract, operand1=1.0)
        nisa.tensor_scalar(dst=t.thr[0:P, :], data=t.q[0:P, :], op0=nl.bitwise_xor, operand0=1 << 30)
        return
    nisa.tensor_scalar(dst=t.msk[0:P, :], data=t.tot[0:P, :], op0=nl.less, operand0=kf,
                       op1=nl.multiply, operand1=float(1 << b))
    if b > 0:
        nisa.scalar_tensor_tensor(dst=t.thr[0:P, :], data=t.msk[0:P, :], op0=nl.bitwise_xor,
                                  operand0=1 << (b - 1), op1=nl.bitwise_xor, operand1=t.thr[0:P, :])
    else:
        nisa.tensor_tensor(dst=t.q[0:P, :], data1=t.msk[0:P, :], data2=t.thr[0:P, :], op=nl.bitwise_xor)


def _thresholds(tiles, g_sb, kf):
    """The 512th largest value of every row of every tile (`_radix` step 1, 32 rounds), the tiles' rounds
    interleaved: count A, count B, update A, count A', update B, count B', ..."""
    rounds = list(range(31, -1, -1))
    for t in tiles:
        _count(t, rounds[0])
    for i, b in enumerate(rounds):
        for t in tiles:
            _update(t, b, g_sb, kf)
            if i + 1 < len(rounds):
                _count(t, rounds[i + 1])


def _finish(t, cand, R, g_sb, l_sb, g_bf, vc, s8, ws, n, log_n, NG, cdt):
    """`_radix` steps 2-3 on one tile (mask, GpSimd top-k, ids), `_values`, then the gids; both to cand."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    P, kf = t.P, float(K)
    xa = t.xa
    tf = t.q[0:P, :].view(f32)
    gt, ecum, eq, sel, selb, tv, ti, hi, lo = ws["gt"], ws["ecum"], ws["eq"], ws["sel"], ws["selb"], ws["tv"], \
        ws["ti"], ws["hi"], ws["lo"]
    gcnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=gt[0:P, :], data=xa[0:P, :], op0=nl.greater, operand0=tf, reduce_op=nl.add,
                              reduce_res=gcnt[0:P, :])
    nisa.tensor_scalar_cumulative(dst=ecum[0:P, :], src=xa[0:P, :], op0=nl.equal, op1=nl.add, imm0=tf)
    ecnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ecnt[0:P, :], src=ecum[0:P, n - 1:n])
    gtot = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
    eoff = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=gtot[0:P, :], stationary=g_sb[0:P, 0:P], moving=gcnt[0:P, :], accumulate=False)
    nisa.nc_matmul(dst=eoff[0:P, :], stationary=l_sb[0:P, 0:P], moving=ecnt[0:P, :], accumulate=False)
    allowed = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=allowed[0:P, :], data=gtot[0:P, :], op0=nl.subtract, operand0=kf, reverse0=True)
    nisa.tensor_tensor(dst=allowed[0:P, :], data1=allowed[0:P, :], data2=eoff[0:P, :], op=nl.subtract)
    nisa.tensor_scalar(dst=eq[0:P, :], data=xa[0:P, :], op0=nl.equal, operand0=tf)
    nisa.scalar_tensor_tensor(dst=sel[0:P, :], data=ecum[0:P, :], op0=nl.less_equal, operand0=allowed[0:P, :],
                              op1=nl.multiply, operand1=eq[0:P, :])
    nisa.tensor_tensor(dst=selb[0:P, :], data1=sel[0:P, :], data2=gt[0:P, :], op=nl.add)
    nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=selb[0:P, :], n=NG)
    si = ti[0:P, 0:KC].view(i32)
    nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                       operand1=log_n)
    nisa.tensor_scalar(dst=lo[0:P, :], data=si, op0=nl.right_shift, operand0=4)
    nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo[0:P, :], op=nl.bitwise_or)
    # values: cand plane 0 rows [grow, grow + rows) (`_values` writes vout[r0:r0 + rows, :])
    _values(cand.reshape((2 * R, K)), xa, hi, g_bf, vc, t.grow, t.rows, n, log_n, K)
    # gids: id + (S - 1)(id & -8) + 8 s (int32 -> exact fp32), in the ids' slot order -> plane 1
    m8 = ws["m8"]
    nisa.tensor_scalar(dst=m8[0:P, :], data=hi[0:P, :], op0=nl.bitwise_and, operand0=-8, engine=vec)
    m8f, idf = ws["m8f"], ws["idf"]
    nisa.tensor_copy(dst=m8f[0:P, :], src=m8[0:P, :], engine=vec)
    nisa.tensor_copy(dst=idf[0:P, :], src=hi[0:P, :], engine=vec)
    gidf = ws["gidf"]
    nisa.scalar_tensor_tensor(dst=gidf[0:P, :], data=m8f[0:P, :], op0=nl.multiply, operand0=float(S - 1),
                              op1=nl.add, operand1=idf[0:P, :])
    nisa.tensor_scalar(dst=gidf[0:P, :], data=gidf[0:P, :], op0=nl.add, operand0=s8[0:P, :], engine=vec)
    cv = cand.reshape((2 * R * PPR, KC))
    nisa.dma_copy(dst=cv[(R + t.grow) * PPR:(R + t.grow) * PPR + P, :], src=gidf[0:P, :])


def _exact_select(Hv, hrow0, grow0, Rp, NL, cand, R, s8):
    """Exact 32-round fp32 radix fallback over Hv[hrow0 .. hrow0 + Rp) -> cand rows [grow0, grow0 + Rp)."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    n = NL // PPR
    log_n = n.bit_length() - 1
    g_sb, l_sb = _block_consts()
    g_bf = g_sb
    cdt = bf16 if n <= 256 else f32  # `_radix`: per-partition counts exact in bf16 up to 256, else fp32
    if cdt != bf16:
        g32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        l32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=g32, src=g_sb)
        nisa.tensor_copy(dst=l32, src=l_sb)
        g_sb, l_sb = g32, l32
    vc = _values_consts(K)
    junk = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # throwaway compare-count scratch shared across tiles
    ws = {name: nl.ndarray(shape, dtype=dt, buffer=nl.sbuf) for name, shape, dt in (
        ("gt", (PMAX, n), f32), ("ecum", (PMAX, n), f32), ("eq", (PMAX, n), f32), ("sel", (PMAX, n), f32),
        ("selb", (PMAX, n), bf16), ("tv", (PMAX, K), bf16), ("ti", (PMAX, K), u32), ("hi", (PMAX, KC), i32),
        ("lo", (PMAX, KC), i32), ("m8", (PMAX, KC), i32), ("m8f", (PMAX, KC), f32), ("idf", (PMAX, KC), f32),
        ("gidf", (PMAX, KC), f32))}
    wave = 4 * RT
    xa_pool = [nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf) for _ in range(min(4, (Rp + RT - 1) // RT))]
    for w0 in range(0, Rp, wave):
        wlen = min(wave, Rp - w0)
        tiles = [_Tile(Hv, hrow0 + w0 + a, grow0 + w0 + a, min(RT, wlen - a), n, cdt, junk, xa=xa_pool[i])
                 for i, a in enumerate(range(0, wlen, RT))]
        _thresholds(tiles, g_sb, float(K))
        for t in tiles:
            _finish(t, cand, R, g_sb, l_sb, g_bf, vc, s8, ws, n, log_n, NL, cdt)


def _pf_select_tiebreak(cv_all, cb_all, Rp, k, NL, sel_dtype):
    """Exact certified low-16-bit refinement + in-candidate lowest-id tie-break on sorted bf16 prefilter output:
    cv_all [128, 768] fp32, cb_all [128, 768] int32 (active 0:Rp; sorted result j at col 48 (j % 16) + j // 16) ->
    (sel [128, 768] sel_dtype with exactly k ones on certified rows, ok [128, 1] fp32 = 1 iff H normal & H > kmin
    & #(sel) == k). Resolves any <= 256-way exact fp32 tie at rank k without triggering the full-NL fallback!"""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    P = Rp

    # 1. Certificate: H normal and H > kmin (guarantees every element >= t, all ties included, is inside cv_all)
    hb = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hb, data=cv_all[0:P, H_COL:H_COL + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    kb2 = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kb2, data=cv_all[0:P, KMIN_COL:KMIN_COL + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    ok = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ok[0:P, :], data1=hb.view(f32), data2=kb2.view(f32), op=nl.greater, engine=vec)
    ex = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)  # H's biased exponent: 0 for +-0 and denormals
    nisa.tensor_scalar(dst=ex, data=hb, op0=nl.bitwise_and, operand0=0x7F800000, op1=nl.right_shift,
                       operand1=23, engine=vec)
    exf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exf, src=ex, engine=vec)
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=exf, op0=nl.greater, operand0=0.0,
                              op1=nl.multiply, operand1=ok[0:P, :])

    # 2. Low 16 bits of the k-th largest fp32 threshold t
    xm = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xm, data=hb.view(f32), op0=nl.less, operand0=0.0, op1=nl.multiply,
                       operand1=float((1 << LOW_BITS) - 1), engine=vec)
    thr = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=thr, data1=hb, data2=xm, op=nl.bitwise_xor, engine=vec)
    nisa.tensor_scalar(dst=thr, data=thr, op0=nl.bitwise_xor, operand0=1 << (LOW_BITS - 1), engine=vec)
    junk = nl.ndarray((P, K2), dtype=bf16, buffer=nl.sbuf)
    cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    msk = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    q = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    for b in range(LOW_BITS - 1, -1, -1):
        nisa.tensor_scalar_reduce(dst=junk, data=cv_all[0:P, :], op0=nl.greater_equal,
                                  operand0=thr.view(f32), reduce_op=nl.add, reduce_res=cnt)
        nisa.tensor_scalar(dst=msk, data=cnt, op0=nl.less, operand0=float(k),
                           op1=nl.multiply, operand1=float(1 << b), engine=vec)
        if b > 0:
            nisa.scalar_tensor_tensor(dst=thr, data=msk, op0=nl.bitwise_xor, operand0=1 << (b - 1),
                                      op1=nl.bitwise_xor, operand1=thr)
        else:
            nisa.tensor_tensor(dst=q, data1=msk, data2=thr, op=nl.bitwise_xor, engine=vec)
    tf = q.view(f32)

    # 3. Exact lowest-id tie-breaking among the 768 candidates (every cb_all in [0, NL) is distinct and fp32-exact)
    gt_m = nl.ndarray((P, K2), dtype=bf16, buffer=nl.sbuf)
    cgt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=gt_m, data=cv_all[0:P, :], op0=nl.greater, operand0=tf,
                              reduce_op=nl.add, reduce_res=cgt)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(k), reverse0=True, engine=vec)
    eq_m = nl.ndarray((P, K2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq_m, data=cv_all[0:P, :], op0=nl.equal, operand0=tf, engine=vec)
    cidf = nl.ndarray((P, K2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cidf, src=cb_all[0:P, :], engine=vec)
    cid_big = float(1 << 20)
    tlid = nl.ndarray((P, K2), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tlid, data=cidf, op0=nl.subtract, operand0=cid_big, op1=nl.multiply, operand1=eq_m)
    nisa.tensor_scalar(dst=tlid, data=tlid, op0=nl.add, operand0=cid_big, engine=vec)
    lstar = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lstar, value=0.0, engine=vec)
    cand_id = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    cnt_t = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    inc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    log_nl = NL.bit_length() - 1
    for bit in range(log_nl - 1, -1, -1):
        nisa.tensor_scalar(dst=cand_id, data=lstar, op0=nl.add, operand0=float(1 << bit), engine=vec)
        nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand_id,
                                  reduce_op=nl.add, reduce_res=cnt_t)
        nisa.tensor_scalar(dst=inc, data=cnt_t, op0=nl.less, operand0=need, op1=nl.multiply,
                           operand1=float(1 << bit), engine=vec)
        nisa.tensor_tensor(dst=lstar, data1=lstar, data2=inc, op=nl.add, engine=vec)
    kt = nl.ndarray((P, K2), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=kt, data=tlid, op0=nl.less_equal, operand0=lstar, op1=nl.multiply, operand1=eq_m)
    sel = nl.ndarray((PMAX, K2), dtype=sel_dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sel[0:P, :], data1=gt_m, data2=kt, op=nl.add, engine=vec)
    csel = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=csel, op=nl.add, data=sel[0:P, :], axis=1)
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=csel, op0=nl.equal, operand0=float(k),
                              op1=nl.multiply, operand1=ok[0:P, :])
    return sel, ok


def _pf_compact_b02(sel, cv_all, cb_all, Rp, sel_h, pos_h):
    """B02-safe (P = 128 nc_n_gather) & same-queue-safe compaction: sel [128, 768] bf16 0/1 (active 0:Rp) ->
    (vals [128, 512] fp32, ids [128, 512] int32) gathered from cv_all / cb_all [128, 768]."""
    i32, u32, f32, bf16 = nl.int32, nl.uint32, nl.float32, nl.bfloat16
    vec, act, hw = nisa.engine.vector, nisa.engine.scalar, nisa.dge_mode.hwdge
    sel_a = sel_h.reshape((Rp * PPR, KC2))
    pos_r = pos_h.reshape((Rp, K))
    nisa.dma_copy(dst=sel_h[0:Rp, :], src=sel[0:Rp, :], dge_mode=hw, engine=act)
    sa = nl.ndarray((PMAX, KC2), dtype=bf16, buffer=nl.sbuf)
    tv = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K), dtype=u32, buffer=nl.sbuf)
    cs = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    pl = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    ph = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    for a in range(0, Rp, RT):
        P = min(RT, Rp - a) * PPR
        nisa.dma_copy(dst=sa[0:P, :], src=sel_a[a * PPR:a * PPR + P, :], dge_mode=hw, engine=act)
        nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=sa[0:P, :], n=K2)
        s2 = ti[0:P, 0:KC].view(i32)
        nisa.tensor_scalar(dst=cs[0:P, :], data=s2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        nisa.tensor_scalar(dst=pl[0:P, :], data=s2, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.scalar_tensor_tensor(dst=ph[0:P, :], data=cs[0:P, :], op0=nl.multiply, operand0=KC2, op1=nl.add,
                                  operand1=pl[0:P, :])
        nisa.dma_copy(dst=pos_h[a * PPR:a * PPR + P, :], src=ph[0:P, :], dge_mode=hw, engine=act)
    pb = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pb, value=0, engine=vec)
    nisa.dma_copy(dst=pb[0:Rp, :], src=pos_r[0:Rp, :], dge_mode=hw, engine=act)
    vals = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=vals, data=cv_all, indices=pb.view(u32))
    ids = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=ids, data=cb_all, indices=pb.view(u32))
    return vals, ids


def _select(H, hrow0, grow0, Rp, NL, cand, R, gid, fallback=True, ok_out=None):
    """Exact local top-512 + values + gids of H[hrow0 .. hrow0 + Rp) ([H_rows, NL] fp32 masked values) ->
    cand rows [grow0, grow0 + Rp) (exact set of (val, gid) pairs per row, ties resolved to lowest column id)."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    vec, sync, act, hw = nisa.engine.vector, nisa.engine.sync, nisa.engine.scalar, nisa.dge_mode.hwdge
    n = NL // PPR
    log_n = n.bit_length() - 1
    kernel_assert(n == 1 << log_n and NL >= K, f"select needs NL / 16 a power of 2 and NL >= 512, got {NL}")
    kernel_assert(Rp <= 8 * RT, f"select takes <= {8 * RT} rows per program, got {Rp}")
    Hv = H.reshape((H.shape[0] * PPR, n))
    s8 = _bcast_s8(gid, PMAX)

    if NL < K2:
        _exact_select(Hv, hrow0, grow0, Rp, NL, cand, R, s8)
        if ok_out is not None:
            o1 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=o1, value=1.0, engine=vec)
            nisa.dma_copy(dst=ok_out[grow0:grow0 + Rp, :], src=o1, dge_mode=hw, engine=act)
        return

    pm, E = _pf_gather_consts()
    ones = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=vec)
    first512_ids = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=first512_ids, pattern=[[1, K]], offset=0, channel_multiplier=0)

    # Program-local private HBM scratches (strict per-buffer queue ownership: sync owns H/cv_h; scalar owns cid/sel/pos)
    cid_h = nl.ndarray((Rp * PPR, KC2), dtype=i32, buffer=nl.private_hbm)
    cid_r = cid_h.reshape((Rp, K2))
    cv_h = nl.ndarray((Rp, K2), dtype=f32, buffer=nl.private_hbm)
    sel_h = nl.ndarray((Rp, K2), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((Rp * PPR, KC), dtype=i32, buffer=nl.private_hbm)

    # ---- Phase 1: per 8-row tile bf16 top-768 + direct in-SBUF Layout-A exact fp32 value gather
    n_tiles = (Rp + RT - 1) // RT
    nbuf = min(2, n_tiles)
    xa_bufs = [nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf) for _ in range(nbuf)]
    ka_bufs = [nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf) for _ in range(nbuf)]
    if Rp % RT != 0:
        # Clean tail partitions P..127 so B02-safe P = 128 nc_n_gather never reads uninitialized SBUF
        nisa.memset(dst=xa_bufs[(n_tiles - 1) % nbuf], value=0.0, engine=vec)

    tv = nl.ndarray((PMAX, K2), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K2), dtype=u32, buffer=nl.sbuf)
    hi = nl.ndarray((PMAX, KC2), dtype=i32, buffer=nl.sbuf)
    lo = nl.ndarray((PMAX, KC2), dtype=i32, buffer=nl.sbuf)
    idi = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    fi = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=fi, value=0, engine=vec)
    G = nl.ndarray((PMAX, K2), dtype=f32, buffer=nl.sbuf)
    ci = nl.ndarray((PMAX, K2), dtype=f32, buffer=nl.sbuf)
    Mi = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    Gm = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    by = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    Bb = nl.ndarray((PMAX, K2), dtype=bf16, buffer=nl.sbuf)
    acc = nl.ndarray((RT, K2), dtype=i32, buffer=nl.sbuf)
    part = nl.ndarray((RT, K2), dtype=i32, buffer=nl.sbuf)

    cv_all = nl.ndarray((PMAX, K2), dtype=f32, buffer=nl.sbuf)
    cb_all = nl.ndarray((PMAX, K2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=cv_all, value=0.0, engine=vec)
    nisa.memset(dst=cb_all, value=0, engine=vec)

    def load_xa(t):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        nisa.dma_copy(dst=xa_bufs[t % nbuf][0:P, :], src=Hv[(hrow0 + a) * PPR:(hrow0 + a) * PPR + P, :],
                      dge_mode=hw, engine=sync)

    def trunc_ka(t):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        xa = xa_bufs[t % nbuf]
        nisa.activation(dst=ka_bufs[t % nbuf][0:P, :],
                        data=xa.ap(pattern=[[2 * n, P], [2, n]], offset=1, dtype=bf16), op=nl.copy)

    for t in range(nbuf):
        load_xa(t)
    # Overlap first512_v prefetch (sync) with tile 0's topk so Phase 2 waits 0 cycles for it
    first512_v = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=first512_v, src=H.ap(pattern=[[NL, Rp], [1, K]], offset=hrow0 * NL), dge_mode=hw, engine=sync)
    trunc_ka(0)

    for t in range(n_tiles):
        a = t * RT
        rows = min(RT, Rp - a)
        P = rows * PPR
        xa = xa_bufs[t % nbuf]
        ka = ka_bufs[t % nbuf]
        nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=ka[0:P, :], n=NL, sorted=True)
        if t + 1 < n_tiles:
            trunc_ka(t + 1)  # ScalarE overlaps with GpSimd topk / VectorE decode
        si = ti[0:P, 0:KC2].view(i32)
        nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=log_n, engine=vec)
        nisa.tensor_scalar(dst=lo[0:P, :], data=si, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo[0:P, :], op=nl.bitwise_or, engine=vec)
        # cid_h / cid_r owned exclusively by scalar HWDGE queue (overlaps with H / cv_h on sync queue!)
        nisa.dma_copy(dst=cid_h[a * PPR:a * PPR + P, :], src=hi[0:P, :], dge_mode=hw, engine=act)
        for r in range(rows):
            nisa.dma_copy(dst=idi[r * PPR:(r + 1) * PPR, :],
                          src=cid_r.ap(pattern=[[0, PPR], [1, K2]], offset=(a + r) * K2),
                          dge_mode=hw, engine=act)
        nisa.tensor_scalar(dst=fi[0:P, :], data=idi[0:P, :], op0=nl.bitwise_and, operand0=n - 1, engine=vec)
        # B01-safe (n <= 2,048) & B02-safe (full P = 128 partitions) single in-SBUF gather from xa
        nisa.nc_n_gather(dst=G, data=xa, indices=fi.view(u32))
        if t + nbuf < n_tiles:
            load_xa(t + nbuf)  # xa is free once nc_n_gather finishes (sync queue, parallel with cid/idi on scalar!)
        nisa.tensor_scalar(dst=idi[0:P, :], data=idi[0:P, :], op0=nl.right_shift, operand0=log_n, engine=vec)
        nisa.tensor_copy(dst=ci[0:P, :], src=idi[0:P, :], engine=vec)
        nisa.tensor_scalar(dst=Mi[0:P, :], data=ci[0:P, :], op0=nl.equal, operand0=pm[0:P, :], op1=nl.multiply,
                           operand1=-1.0, engine=vec)
        nisa.tensor_tensor(dst=Gm[0:P, :], data1=G[0:P, :].view(i32), data2=Mi[0:P, :], op=nl.bitwise_and, engine=vec)
        for d, sh in enumerate((24, 16, 8, 0)):
            nisa.tensor_scalar(dst=by[0:P, :], data=Gm[0:P, :], op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                               operand1=255, engine=vec)
            nisa.tensor_copy(dst=Bb[0:P, :], src=by[0:P, :], engine=vec)
            for c0, c1 in ((0, 512), (512, K2)):
                ps = nl.ndarray((RT, c1 - c0), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=E[0:P, 0:RT], moving=Bb[0:P, c0:c1], accumulate=False)
                if d == 0:
                    nisa.tensor_copy(dst=acc[0:rows, c0:c1], src=ps[0:rows, :], engine=vec)
                else:
                    nisa.tensor_copy(dst=part[0:rows, c0:c1], src=ps[0:rows, :], engine=vec)
                    nisa.scalar_tensor_tensor(dst=acc[0:rows, c0:c1], data=acc[0:rows, c0:c1], op0=nl.left_shift,
                                              operand0=8, op1=nl.bitwise_or, operand1=part[0:rows, c0:c1])
        nisa.dma_copy(dst=cv_h[a:a + rows, :], src=acc[0:rows, :].view(f32), dge_mode=hw, engine=sync)

    # Load all Rp rows at SBUF partition 0 on each buffer's own queue (parallel sync + scalar!)
    nisa.dma_copy(dst=cb_all[0:Rp, :], src=cid_r[0:Rp, :], dge_mode=hw, engine=act)
    nisa.dma_copy(dst=cv_all[0:Rp, :], src=cv_h[0:Rp, :], dge_mode=hw, engine=sync)

    # ---- Phase 2: 16-bit refinement + in-candidate lowest-id tie-break + short/pad fast path + B02-safe compaction
    sel, ok = _pf_select_tiebreak(cv_all, cb_all, Rp, K, NL, bf16)

    # Short/padding-row exact fast path (few / pos0 / pad: nvl <= 512 -> exact top-512 is literally cols 0..511)
    kmin_neg = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kmin_neg, data=cv_all[0:Rp, KMIN_COL:KMIN_COL + 1], op0=nl.equal, operand0=NEG, engine=vec)
    jnk_768 = nl.ndarray((Rp, K2), dtype=bf16, buffer=nl.sbuf)
    c_gt_all = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_768, data=cv_all[0:Rp, :], op0=nl.greater, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_gt_all)
    jnk_512 = nl.ndarray((Rp, K), dtype=bf16, buffer=nl.sbuf)
    c_gt_512 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_512, data=first512_v, op0=nl.greater, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_gt_512)
    c_ge_512 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_512, data=first512_v, op0=nl.greater_equal, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_ge_512)
    short = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=short, data=c_gt_all, op0=nl.less_equal, operand0=float(K),
                              op1=nl.multiply, operand1=kmin_neg)
    eq_cnt = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq_cnt, data1=c_gt_512, data2=c_gt_all, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=short, data1=short, data2=eq_cnt, op=nl.multiply, engine=vec)
    nisa.scalar_tensor_tensor(dst=short, data=c_ge_512, op0=nl.equal, operand0=float(K),
                              op1=nl.multiply, operand1=short)
    nisa.tensor_tensor(dst=ok[0:Rp, :], data1=ok[0:Rp, :], data2=short, op=nl.maximum, engine=vec)

    if ok_out is not None:
        nisa.dma_copy(dst=ok_out[grow0:grow0 + Rp, :], src=ok[0:Rp, :], dge_mode=hw, engine=act)

    vals, ids = _pf_compact_b02(sel, cv_all, cb_all, Rp, sel_h, pos_h)

    short_i = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=short_i, data=short, op0=nl.multiply, operand0=-1.0, engine=vec)
    not_short_i = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=not_short_i, data=short_i, op0=nl.bitwise_xor, operand0=-1, engine=vec)
    v_s = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    v_l = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    v_fin = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=v_s, data1=first512_v.view(i32), data2=short_i.broadcast(1, K), op=nl.bitwise_and,
                       engine=vec)
    nisa.tensor_tensor(dst=v_l, data1=vals[0:Rp, :].view(i32), data2=not_short_i.broadcast(1, K), op=nl.bitwise_and,
                       engine=vec)
    nisa.tensor_tensor(dst=v_fin, data1=v_s, data2=v_l, op=nl.bitwise_or, engine=vec)
    i_s = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    i_l = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    id_fin = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=i_s, data1=first512_ids, data2=short_i.broadcast(1, K), op=nl.bitwise_and, engine=vec)
    nisa.tensor_tensor(dst=i_l, data1=ids[0:Rp, :], data2=not_short_i.broadcast(1, K), op=nl.bitwise_and, engine=vec)
    nisa.tensor_tensor(dst=id_fin, data1=i_s, data2=i_l, op=nl.bitwise_or, engine=vec)

    m8 = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=id_fin, op0=nl.bitwise_and, operand0=-8, engine=vec)
    m8f = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m8f, src=m8, engine=vec)
    idf = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idf, src=id_fin, engine=vec)
    gidf = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gidf, data=m8f, op0=nl.multiply, operand0=float(S - 1), op1=nl.add, operand1=idf)
    nisa.tensor_scalar(dst=gidf, data=gidf, op0=nl.add, operand0=s8[0:Rp, :], engine=vec)
    nisa.dma_copy(dst=cand.ap(pattern=[[K, Rp], [1, K]], offset=grow0 * K), src=v_fin.view(f32),
                  dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=cand.ap(pattern=[[K, Rp], [1, K]], offset=(R + grow0) * K), src=gidf,
                  dge_mode=hw, engine=act)

    # ---- Phase 3: LNC2-synchronized single 0/1 fallback loop (only if >= 257 tie at H == kmin)
    if fallback:
        fl = pf_flag(ok, Rp, ones)

        def fix_exact(_):
            _exact_select(Hv, hrow0, grow0, Rp, NL, cand, R, s8)

        pf_fallback_loops([fl], [fix_exact], 1)


def _front(q_idx, comp, lbt, gid, pos, L, dbg):
    R, NLB = lbt.shape
    nprog, pid = _prog()
    kernel_assert(tuple(q_idx.shape) == (R, IDX_HEADS, IDX_DIM) and NLB % PMAX == 0 and tuple(pos.shape) == (R,),
                  f"qsa_dec_front: q_idx {tuple(q_idx.shape)}, lbt {tuple(lbt.shape)}, pos {tuple(pos.shape)}")
    kernel_assert(R % (L * nprog) == 0, f"qsa_dec_front: {R} rows are not {nprog} programs x sequences of {L}")
    Rp = R // nprog
    r0 = pid * Rp
    NL = NLB * GPB
    kernel_assert(gid.shape[0] >= NL, f"qsa_dec_front: gid table {gid.shape[0]} < {NL} local groups")
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    masked = nl.ndarray((R, NL), dtype=nl.float32, buffer=nl.shared_hbm) if dbg else None
    H = nl.ndarray((Rp, NL), dtype=nl.float32, buffer=nl.private_hbm)    # per-program scratch
    _scores(q_idx, comp, lbt, gid, pos, L, H, 0, masked, r0, Rp)
    _select(H, 0, r0, Rp, NL, cand, R, gid)
    return (cand, masked) if dbg else cand


# ---- K_F entry points (distinct functions: the NKI NEFF cache keys the entry's qualname and source)
def qsa_dec_front_l3(q_idx, comp, lbt, gid, pos):
    """K_F, 3 rows per sequence (verify / MTP pass 1) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 3, False)


def qsa_dec_front_l4(q_idx, comp, lbt, gid, pos):
    """K_F, 4 rows per sequence (MTP k = 3 verify / pass 1) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 4, False)


def qsa_dec_front_l5(q_idx, comp, lbt, gid, pos):
    """K_F, 5 rows per sequence (MTP k = 4 verify / pass 1) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 5, False)


def qsa_dec_front_l1(q_idx, comp, lbt, gid, pos):
    """K_F, 1 row per sequence (MTP pass 2..k) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 1, False)


def qsa_dec_front_l3_dbg(q_idx, comp, lbt, gid, pos):
    """K_F (L = 3) + the masked values [R, NL] (the self-test's P1 check)."""
    return _front(q_idx, comp, lbt, gid, pos, 3, True)


def qsa_dec_front_l4_dbg(q_idx, comp, lbt, gid, pos):
    """K_F (L = 4) + the masked values [R, NL]."""
    return _front(q_idx, comp, lbt, gid, pos, 4, True)


def qsa_dec_front_l5_dbg(q_idx, comp, lbt, gid, pos):
    """K_F (L = 5) + the masked values [R, NL]."""
    return _front(q_idx, comp, lbt, gid, pos, 5, True)


def qsa_dec_front_l1_dbg(q_idx, comp, lbt, gid, pos):
    """K_F (L = 1) + the masked values [R, NL]."""
    return _front(q_idx, comp, lbt, gid, pos, 1, True)


def qsa_dec_front_l3_scores(q_idx, comp, lbt, gid, pos):
    """Ablation N1a: K_F's scores only (L = 3); live sink: the masked values [R, NL] (the HBM write K_F's select reads
    back)."""
    R, NLB = lbt.shape
    nprog, pid = _prog()
    Rp = R // nprog
    masked = nl.ndarray((R, NLB * GPB), dtype=nl.float32, buffer=nl.shared_hbm)
    _scores(q_idx, comp, lbt, gid, pos, 3, masked, pid * Rp, None, pid * Rp, Rp)
    return masked


def qsa_dec_front_sel(masked, gid):
    """Ablation N1b: K_F's select + pack only, from masked values [R, NL] fp32 in HBM; live sink: cand."""
    R, NL = masked.shape
    nprog, pid = _prog()
    kernel_assert(R % nprog == 0, f"qsa_dec_front_sel: {R} rows over {nprog} programs")
    Rp = R // nprog
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    _select(masked, pid * Rp, pid * Rp, Rp, NL, cand, R, gid)
    return cand


def qsa_dec_front_sel_probe(masked, gid):
    """Test-only probe of `_select` without fallback: returns (cand [2, R, 512], ok [R, 1] fp32) so tests can
    directly assert ok == 1 (0 fallback trips) on tie-cut and short/pad rows."""
    R, NL = masked.shape
    nprog, pid = _prog()
    kernel_assert(R % nprog == 0, f"qsa_dec_front_sel_probe: {R} rows over {nprog} programs")
    Rp = R // nprog
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    ok_out = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    _select(masked, pid * Rp, pid * Rp, Rp, NL, cand, R, gid, fallback=False, ok_out=ok_out)
    return cand, ok_out


# ============================================================================================= K_S (V3)
# 3-bit Radix-8 / 2-bit Radix-4 exact FP32 threshold search directly on `vs` (1 + 11 = 12 rounds via native 1D
# `tensor_scalar_reduce` -> zero hi/lo bit-unpacking, zero 3D broadcast `masks`, always-even `nc_matmul` width in
# {2, 4, 8}; (25, 24, 23) aligns with the IEEE-754 exponent LSB so NO probe is ever NaN on any finite FP32 input!).
# Phase 3 (`gid` tie-break) runs in a 0/1 `nl.fori_loop` guarded by `any((eq_tot > need) & on)` (0 trips on >99.99% of
# serving steps, 100% bit-exact on exact FP32 ties). Single-chunk dynamic QP in {4, 2, 1} covers every R <= 128 in 1
# pass (`R<=32: QP=4, F=128`; `R<=64: QP=2, F=256`; `R<=128: QP=1, F=512`), plus dense `[RP, 512]` compaction (`1`
# `nc_n_gather` + `2` contiguous `[RP, 512]`/`[RP, 2048]` output DMAs instead of `4 x 128`-part gathers + `64` DMAs).
VAL_DIGITS = ((29, 2), (26, 3), (23, 3), (20, 3), (17, 3), (14, 3), (11, 3), (8, 3), (5, 3), (2, 3), (0, 2))
GID_DIGITS = ((14, 2), (11, 3), (8, 3), (5, 3), (2, 3), (0, 2))
def qsa_dec_count_emit(cand, cand_all, pos, gid):
    """K_S V3 (uncompacted): exact bitwise `select_masked4` groups / vmask via single-chunk 3-bit Radix-8 direct FP32
    threshold search + 0/1 `nl.fori_loop` `gid` tie-break skip."""
    return _count_emit_entry(cand, cand_all, pos, gid, compact=False, force_gid=False)


def qsa_dec_count_emit_compact(cand, cand_all, pos, gid):
    """K_S' V3 (front-compacted): V3 threshold + 0/1 `gid` tie-break skip + dense `[RP, 512]` compaction (double-
    buffered 8-lane `nonzero_with_count` + single `[RP, 512]` `nc_n_gather` + contiguous output DMAs), front-packing
    own-shard valid groups in ascending slot order into `[0..n_valid)` while leaving slot `512` & tail unchanged."""
    return _count_emit_entry(cand, cand_all, pos, gid, compact=True, force_gid=False)


def qsa_dec_count_emit_compact_force_gid(cand, cand_all, pos, gid):
    """Ablation entry for K_S' V3: forces the 0/1 `gid` tie-break loop to execute (`reg_tie = 1`) for silicon A/B."""
    return _count_emit_entry(cand, cand_all, pos, gid, compact=True, force_gid=True)


def _count_emit_entry(cand, cand_all, pos, gid, *, compact: bool, force_gid: bool = False):
    _, R, Kc = cand.shape
    nprog, pid = _prog()
    kernel_assert(Kc == K and tuple(cand_all.shape) == (2 * S, R, K) and tuple(pos.shape) == (R,),
                  f"qsa_dec_count_emit: cand {tuple(cand.shape)}, cand_all {tuple(cand_all.shape)}, pos "
                  f"{tuple(pos.shape)}")
    kernel_assert(R % nprog == 0, f"qsa_dec_count_emit: {R} rows over {nprog} programs")
    RP = R // nprog
    kernel_assert(S * RP <= PMAX, f"qsa_dec_count_emit: RP={RP} exceeds {PMAX // S} rows per program")
    # Pick largest QP in {4, 2, 1} fitting all RP rows into one single chunk (P = S * QP * RP <= 128):
    # R <= 32 -> QP=4 (F=128, bf16 exact); R <= 64 -> QP=2 (F=256, bf16 exact); R <= 128 -> QP=1 (F=512, f32 exact).
    if S * 4 * RP <= PMAX:
        qp = 4
    elif S * 2 * RP <= PMAX:
        qp = 2
    else:
        qp = 1
    f_w = K // qp                   # candidates per partition (128, 256, or 512)
    PO = qp * RP                    # own-shard partitions m * RP + b (<= 64)
    P = S * PO                      # total partitions s * PO + m * RP + b (<= 128)
    r_prog = pid * RP

    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    cdt = bf16 if f_w <= 256 else f32  # bf16 counts are exact up to 256; F=512 uses f32
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    sync = nisa.engine.sync
    queues = (sync, nisa.engine.scalar)

    groups = nl.ndarray((R, K + 1), dtype=i32, buffer=nl.shared_hbm)
    vmask = nl.ndarray((R, (K + 1) * 4), dtype=bf16, buffer=nl.shared_hbm)

    # ---- 0. Block-ones row-sum matrix `ones [P, P]` (ones[p, q] = 1 iff p % RP == q % RP) & compaction slot ramp
    nk = S * qp
    di = nl.ndarray((P, nk), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=di, pattern=[[-RP, nk]], offset=0, channel_multiplier=1)
    dfl = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dfl, src=di, engine=vec)
    inr = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inr, data=dfl, op0=nl.greater_equal, operand0=0.0, engine=vec)
    nisa.scalar_tensor_tensor(dst=inr, data=dfl, op0=nl.less, operand0=float(RP), op1=nl.multiply, operand1=inr)
    nisa.tensor_tensor(dst=inr, data1=inr, data2=dfl, op=nl.multiply, engine=vec)
    brow = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=brow, op=nl.add, data=inr, axis=1)
    bq = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=bq, pattern=[[0, nk], [1, RP]], offset=0, channel_multiplier=0)
    bqf = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bqf, src=bq, engine=vec)
    ones = nl.ndarray((P, P), dtype=cdt, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ones, data=bqf, op0=nl.equal, operand0=brow, engine=vec)

    # ---- 1. Load cand_all values (planes 0, 2 ONLY — gids deferred to 0/1 tie loop!) + own cand (values & gids)
    vs = nl.ndarray((P, f_w), dtype=f32, buffer=nl.sbuf)
    vos = nl.ndarray((PO, f_w), dtype=f32, buffer=nl.sbuf)
    gos = nl.ndarray((PO, f_w), dtype=f32, buffer=nl.sbuf)
    nd = 0
    for s in range(S):
        for m in range(qp):
            p0 = s * PO + m * RP
            nisa.dma_copy(dst=vs[p0:p0 + RP, :],
                          src=cand_all.ap(pattern=[[K, RP], [1, f_w]], offset=((2 * s) * R + r_prog) * K + m * f_w),
                          engine=queues[nd % 2], dge_mode=hw)
            nd += 1
    for m in range(qp):
        for j, dst in enumerate((vos, gos)):
            nisa.dma_copy(dst=dst[m * RP:(m + 1) * RP, :],
                          src=cand.ap(pattern=[[K, RP], [1, f_w]], offset=(j * R + r_prog) * K + m * f_w),
                          engine=queues[nd % 2], dge_mode=hw)
            nd += 1

    # ---- 2. Exact 32-bit FP32 512th-largest threshold via 1 sign round + 11 Radix-8/Radix-4 rounds directly on `vs`
    junk = nl.ndarray((P, f_w), dtype=f32, buffer=nl.sbuf)
    cnt = nl.ndarray((P, 8), dtype=cdt, buffer=nl.sbuf)
    nisa.memset(dst=cnt, value=0.0, engine=vec)
    cnt_j = nl.ndarray((P, 1), dtype=cdt, buffer=nl.sbuf)
    j3 = nl.ndarray((P, 3), dtype=f32, buffer=nl.sbuf)
    j7 = nl.ndarray((P, 7), dtype=f32, buffer=nl.sbuf)
    dg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    dg_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    q_sign = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    base_k = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    prb_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=base_k, value=0, engine=vec)

    # Round 0 (bit 31: sign): q_sign = 0 if #{v >= +0.0} >= 512 (maps -0.0 -> +0.0) else -1 (0xFFFFFFFF)
    nisa.tensor_scalar_reduce(dst=junk, data=vs, op0=nl.greater_equal, operand0=0.0,
                              reduce_op=nl.add, reduce_res=cnt_j)
    nisa.tensor_copy(dst=cnt[:, 0:1], src=cnt_j, engine=vec)
    tot_s = nl.ndarray((P, 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_s, stationary=ones, moving=cnt[:, 0:2], accumulate=False)
    q_sf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=q_sf, data=tot_s[:, 0:1], op0=nl.greater_equal, operand0=KSEL,
                       op1=nl.subtract, operand1=1.0, engine=vec)
    nisa.tensor_copy(dst=q_sign, src=q_sf, engine=vec)

    # Rounds 1..11: bits 30..0 in 2/3-bit digits aligned at bit 23 (IEEE-754 exponent LSB -> zero NaN probes ever!)
    for sh, w in VAL_DIGITS:
        nj = (1 << w) - 1
        nj_m = nj + (nj & 1)  # 4 for w=2, 8 for w=3 (always even for nc_matmul!)
        for j in range(1, nj + 1):
            nisa.scalar_tensor_tensor(dst=prb_i, data=base_k, op0=nl.bitwise_or, operand0=j << sh,
                                      op1=nl.bitwise_xor, operand1=q_sign)
            nisa.tensor_scalar_reduce(dst=junk, data=vs, op0=nl.greater_equal, operand0=prb_i.view(f32),
                                      reduce_op=nl.add, reduce_res=cnt_j)
            nisa.tensor_copy(dst=cnt[:, j - 1:j], src=cnt_j, engine=vec)
        tot_v = nl.ndarray((P, nj_m), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=tot_v, stationary=ones, moving=cnt[:, 0:nj_m], accumulate=False)
        nisa.tensor_scalar_reduce(dst=j3 if nj == 3 else j7, data=tot_v[:, 0:nj], op0=nl.greater_equal, operand0=KSEL,
                                  reduce_op=nl.add, reduce_res=dg)
        nisa.tensor_copy(dst=dg_i, src=dg, engine=vec)
        if sh > 0:
            nisa.scalar_tensor_tensor(dst=base_k, data=dg_i, op0=nl.left_shift, operand0=sh,
                                      op1=nl.bitwise_or, operand1=base_k)
        else:
            nisa.tensor_tensor(dst=base_k, data1=base_k, data2=dg_i, op=nl.bitwise_or, engine=vec)

    thr_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=thr_i, data1=base_k, data2=q_sign, op=nl.bitwise_xor, engine=vec)
    thr = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=thr, data=thr_i.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)

    # ---- 3. Exact tie detection + 0/1 `nl.fori_loop` `gid` tie-break (0 trips when all rows have `eq_tot <= need`)
    nisa.tensor_scalar_reduce(dst=junk, data=vs, op0=nl.greater, operand0=thr, reduce_op=nl.add, reduce_res=cnt_j)
    nisa.tensor_copy(dst=cnt[:, 0:1], src=cnt_j, engine=vec)
    nisa.tensor_scalar_reduce(dst=junk, data=vs, op0=nl.equal, operand0=thr, reduce_op=nl.add, reduce_res=cnt_j)
    nisa.tensor_copy(dst=cnt[:, 1:2], src=cnt_j, engine=vec)
    ge_tot = nl.ndarray((P, 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ge_tot, stationary=ones, moving=cnt[:, 0:2], accumulate=False)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=ge_tot[:, 0:1], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=KSEL,
                       engine=vec)

    gs_out = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=gs_out, value=GBIG, engine=vec)  # exact when eq_tot == need (all tied candidates selected) or !on
    if force_gid:
        need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=need_tie_i, value=1, engine=vec)
    else:
        row_tie = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=row_tie, data1=ge_tot[:, 1:2], data2=need, op=nl.greater, engine=vec)
        nisa.tensor_tensor(dst=row_tie, data1=row_tie, data2=on, op=nl.multiply, engine=vec)
        ps_tie = nl.ndarray((1, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_tie, data=row_tie, engine=tens)
        tie_row = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tie_row, src=ps_tie, engine=vec)
        tie_any = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tie_any, op=nl.maximum, data=tie_row, axis=1)
        if nprog > 1:
            # B08: LNC2 programs MUST take identical dynamic nl.fori_loop trip counts (divergent 0/1 deadlocks NRT!)
            tie_peer = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=tie_any, dst=tie_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            tie_sync = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tie_sync, data1=tie_any, data2=tie_peer, op=nl.maximum, engine=vec)
            tie_any = tie_sync
        need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=need_tie_i, src=tie_any, engine=vec)
    reg_tie = nisa.register_alloc()
    nisa.register_load(dst=reg_tie, src=need_tie_i)

    # Hoist & initialize all Phase-3 SBUF buffers outside the 0/1 fori_loop (NCC_IGCA040 safe)
    gs_sb = nl.ndarray((P, f_w), dtype=f32, buffer=nl.sbuf)
    tgm = nl.ndarray((P, f_w), dtype=f32, buffer=nl.sbuf)
    eq_on = nl.ndarray((P, f_w), dtype=f32, buffer=nl.sbuf)
    gsm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    prb_g = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    for t_g in (gs_sb, tgm, eq_on, gsm, prb_g):
        nisa.memset(dst=t_g, value=0.0, engine=vec)

    def body_gid(_):
        for s in range(S):
            for m in range(qp):
                p0 = s * PO + m * RP
                nisa.dma_copy(dst=gs_sb[p0:p0 + RP, :],
                              src=cand_all.ap(pattern=[[K, RP], [1, f_w]],
                                              offset=((2 * s + 1) * R + r_prog) * K + m * f_w),
                              engine=queues[(s * qp + m) % 2], dge_mode=hw)
        nisa.tensor_scalar(dst=tgm, data=gs_sb, op0=nl.subtract, operand0=GBIG, engine=vec)
        nisa.tensor_scalar(dst=eq_on, data=vs, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on, engine=vec)
        nisa.tensor_tensor(dst=tgm, data1=tgm, data2=eq_on, op=nl.multiply, engine=vec)
        nisa.memset(dst=gsm, value=-GBIG, engine=vec)
        for sh, w in GID_DIGITS:
            nj = (1 << w) - 1
            nj_m = nj + (nj & 1)  # 4 for w=2, 8 for w=3 (always even for nc_matmul!)
            for j in range(1, nj + 1):
                nisa.tensor_scalar(dst=prb_g, data=gsm, op0=nl.add, operand0=float(j << sh), engine=vec)
                nisa.tensor_scalar_reduce(dst=junk, data=tgm, op0=nl.less, operand0=prb_g,
                                          reduce_op=nl.add, reduce_res=cnt_j)
                nisa.tensor_copy(dst=cnt[:, j - 1:j], src=cnt_j, engine=vec)
            tot_g = nl.ndarray((P, nj_m), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=tot_g, stationary=ones, moving=cnt[:, 0:nj_m], accumulate=False)
            nisa.tensor_scalar_reduce(dst=j3 if nj == 3 else j7, data=tot_g[:, 0:nj], op0=nl.less, operand0=need,
                                      reduce_op=nl.add, reduce_res=dg)
            nisa.scalar_tensor_tensor(dst=gsm, data=dg, op0=nl.multiply, operand0=float(1 << sh),
                                      op1=nl.add, operand1=gsm)
        nisa.tensor_scalar(dst=gs_out, data=gsm, op0=nl.add, operand0=GBIG, engine=vec)

    nl.fori_loop(0, reg_tie, body_gid)

    # ---- 4. Emission on own shard's partitions [0:PO] (partition start 0: MLIR aligned for every R)
    thr_o, on_o, gs_o = thr[0:PO, :], on[0:PO, :], gs_out[0:PO, :]
    le = nl.ndarray((PO, f_w), dtype=f32, buffer=nl.sbuf)                    # gid <= G* (when on)
    nisa.tensor_scalar(dst=le, data=gos, op0=nl.less_equal, operand0=gs_o, op1=nl.multiply, operand1=on_o, engine=vec)
    tq = nl.ndarray((PO, f_w), dtype=f32, buffer=nl.sbuf)                    # lv == thr & on & gid <= G*
    nisa.scalar_tensor_tensor(dst=tq, data=vos, op0=nl.equal, operand0=thr_o, op1=nl.multiply, operand1=le)
    gv = nl.ndarray((PO, f_w), dtype=f32, buffer=nl.sbuf)                    # gvalid (exclusive terms: 0 / 1)
    nisa.scalar_tensor_tensor(dst=gv, data=vos, op0=nl.greater, operand0=thr_o, op1=nl.add, operand1=tq)
    gi = nl.ndarray((PO, f_w), dtype=i32, buffer=nl.sbuf)                    # gid (exact integer)
    nisa.tensor_copy(dst=gi, src=gos, engine=vec)
    li = nl.ndarray((PO, f_w), dtype=i32, buffer=nl.sbuf)                    # local id = ((gid >> 4) << 3) | (gid & 7)
    nisa.tensor_scalar(dst=li, data=gi, op0=nl.right_shift, operand0=LOG_8S, op1=nl.left_shift, operand1=3, engine=vec)
    nisa.tensor_scalar(dst=gi, data=gi, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gi, op=nl.bitwise_or, engine=vec)
    gm1 = nl.ndarray((PO, f_w), dtype=i32, buffer=nl.sbuf)                   # -1 where gvalid, else 0
    nisa.tensor_scalar(dst=gm1, data=gv, op0=nl.multiply, operand0=-1.0, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gm1, op=nl.bitwise_and, engine=vec)

    if not compact:
        vm = nl.ndarray((PO, 4 * f_w), dtype=bf16, buffer=nl.sbuf)           # 4 tokens per slot
        nisa.tensor_copy(dst=vm.reshape((PO, f_w, 4)), src=gv.expand_dim(2).broadcast(2, 4), engine=vec)
        for m in range(qp):
            nisa.dma_copy(dst=groups.ap(pattern=[[K + 1, RP], [1, f_w]], offset=r_prog * (K + 1) + m * f_w),
                          src=li[m * RP:(m + 1) * RP, :], engine=queues[m % 2], dge_mode=hw)
            nisa.dma_copy(dst=vmask.ap(pattern=[[(K + 1) * 4, RP], [1, 4 * f_w]],
                                       offset=r_prog * (K + 1) * 4 + m * 4 * f_w),
                          src=vm[m * RP:(m + 1) * RP, :], engine=queues[(m + 1) % 2], dge_mode=hw)
    else:
        # Dense `[RP, 512]` compaction:
        # 1) Stage `gv` -> `gv_h` on `sync` (`q_gv`) and (if qp > 1) `li` -> `li_h` -> `li_all [RP, 512]` on `scalar`
        #    (`q_li`); for qp == 1 (`R > 64`), `li` is ALREADY contiguous `[RP, 512]` in SBUF (zero `li_h` spill!).
        # 2) Double-buffered 8-lane GpSimd `nonzero_with_count` (`gv_h -> gv_16[sl]` on `q_gv`, `idx_cnt[sl] -> idx_h`
        #    on `q_li` -> zero queue contention, exact per-queue FIFO RAW!).
        # 3) ONE dense `[RP, 512]` `nc_n_gather` (instead of `4 x 128`-part gathers with 120 dummy rows!), ONE dense
        #    `[RP, 2048]` VectorE epilogue, and TWO single contiguous `[RP, 512]` / `[RP, 2048]` output DMAs!
        q_gv, q_li = queues[0], queues[1]
        gv_h = nl.ndarray((RP, K), dtype=f32, buffer=nl.private_hbm)
        for m in range(qp):
            nisa.dma_copy(dst=gv_h.ap(pattern=[[K, RP], [1, f_w]], offset=m * f_w),
                          src=gv[m * RP:(m + 1) * RP, :], engine=q_gv, dge_mode=hw)
        if qp == 1:
            li_all = li
        else:
            li_h = nl.ndarray((RP, K), dtype=i32, buffer=nl.private_hbm)
            for m in range(qp):
                nisa.dma_copy(dst=li_h.ap(pattern=[[K, RP], [1, f_w]], offset=m * f_w),
                              src=li[m * RP:(m + 1) * RP, :], engine=q_li, dge_mode=hw)
            li_all = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=li_all, src=li_h, engine=q_li, dge_mode=hw)

        gv_16 = [nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        idx_cnt = [nl.ndarray((PMAX, K + 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
        for s_b in range(2):
            nisa.memset(dst=gv_16[s_b], value=0.0, engine=vec)
        idx_h = nl.ndarray((RP, K + 1), dtype=i32, buffer=nl.private_hbm)
        batches = [(rb0, min(8, RP - rb0)) for rb0 in range(0, RP, 8)]

        def _load_gv(bi):
            rb0, nb = batches[bi]
            sl = bi % 2
            for k in range(nb):
                nisa.dma_copy(dst=gv_16[sl][16 * k:16 * k + 1, :],
                              src=gv_h.ap(pattern=[[K, 1], [1, K]], offset=(rb0 + k) * K), engine=q_gv, dge_mode=hw)

        _load_gv(0)
        for bi, (rb0, nb) in enumerate(batches):
            if bi + 1 < len(batches):
                _load_gv(bi + 1)
            sl = bi % 2
            nisa.memset(dst=idx_cnt[sl], value=0, engine=vec)
            nisa.nonzero_with_count(dst=idx_cnt[sl], src=gv_16[sl], index_offset=0, padding_val=0)
            for k in range(nb):
                nisa.dma_copy(dst=idx_h.ap(pattern=[[K + 1, 1], [1, K + 1]], offset=(rb0 + k) * (K + 1)),
                              src=idx_cnt[sl][16 * k:16 * k + 1, :], engine=q_li, dge_mode=hw)

        idx_all = nl.ndarray((RP, K + 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx_all, src=idx_h, engine=q_li, dge_mode=hw)
        idx_512 = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx_512, src=idx_all[:, 0:K], engine=vec)
        li_c = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=li_c, data=li_all, indices=idx_512.view(u32))
        cnt_f = nl.ndarray((RP, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt_f, src=idx_all[:, K:K + 1], engine=vec)
        slot_i32 = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=slot_i32, pattern=[[1, K]], offset=0, channel_multiplier=0)
        slot_i = nl.ndarray((RP, K), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=slot_i, src=slot_i32, engine=vec)
        gv_c = nl.ndarray((RP, K), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gv_c, data=slot_i, op0=nl.less, operand0=cnt_f, engine=vec)
        gm1_c = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gm1_c, data=gv_c, op0=nl.multiply, operand0=-1.0, engine=vec)
        li_out = nl.ndarray((RP, K), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=li_out, data1=li_c, data2=gm1_c, op=nl.bitwise_and, engine=vec)
        vm_c = nl.ndarray((RP, 4 * K), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vm_c.reshape((RP, K, 4)), src=gv_c.expand_dim(2).broadcast(2, 4), engine=vec)
        nisa.dma_copy(dst=groups.ap(pattern=[[K + 1, RP], [1, K]], offset=r_prog * (K + 1)),
                      src=li_out, engine=q_gv, dge_mode=hw)
        nisa.dma_copy(dst=vmask.ap(pattern=[[(K + 1) * 4, RP], [1, 4 * K]], offset=r_prog * (K + 1) * 4),
                      src=vm_c, engine=q_li, dge_mode=hw)

    # ---- 5. Open group og = (p + 1) >> 2 (all RP rows at once): local id in col 512, causal tail in 2048..2051
    p1 = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=p1, src=pos.ap(pattern=[[1, RP], [1, 1]], offset=r_prog))
    nisa.tensor_scalar(dst=p1, data=p1, op0=nl.add, operand0=1, engine=vec)
    og = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=og, data=p1, op0=nl.right_shift, operand0=2, engine=vec)
    ogl = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ogl, data=og, op0=nl.right_shift, operand0=S.bit_length() - 1, op1=nl.bitwise_and,
                       operand1=-GPB, engine=vec)
    o7 = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o7, data=og, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=ogl, data1=ogl, data2=o7, op=nl.bitwise_or, engine=vec)
    nisa.dma_copy(dst=groups.ap(pattern=[[K + 1, RP], [1, 1]], offset=r_prog * (K + 1) + K), src=ogl)
    ow = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)                  # og's owner shard x 8
    nisa.tensor_scalar(dst=ow, data=og, op0=nl.right_shift, operand0=3, op1=nl.bitwise_and, operand1=S - 1, engine=vec)
    nisa.tensor_scalar(dst=ow, data=ow, op0=nl.left_shift, operand0=3, engine=vec)
    owf = nl.ndarray((RP, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=owf, src=ow, engine=vec)
    s8 = _bcast_s8(gid, RP)
    nisa.tensor_tensor(dst=owf, data1=owf, data2=s8, op=nl.equal, engine=vec)  # 1.0 iff this shard owns og
    nisa.tensor_scalar(dst=p1, data=p1, op0=nl.bitwise_and, operand0=3, engine=vec)
    tl = nl.ndarray((RP, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tl, src=p1, engine=vec)
    nisa.tensor_tensor(dst=tl, data1=tl, data2=owf, op=nl.multiply, engine=vec)  # own tail tokens, else 0
    t4i = nl.ndarray((RP, 4), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=t4i, pattern=[[1, 4]], offset=0, channel_multiplier=0)
    t4 = nl.ndarray((RP, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t4, src=t4i, engine=vec)
    tv4 = nl.ndarray((RP, 4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tv4, data=t4, op0=nl.less, operand0=tl, engine=vec)
    nisa.dma_copy(dst=vmask.ap(pattern=[[(K + 1) * 4, RP], [1, 4]], offset=r_prog * (K + 1) * 4 + K * 4), src=tv4)
    return groups, vmask


# ============================================================================================= K_F V4 (_select ladder)
# Straight-line V4 `_select` levers (zero extra `nl.fori_loop`, zero mid-kernel `sendrecv`, 100% orthogonal to `_scores`):
#   S-A: 3-replica STRIDE=32 Radix-4 low-16-bit (16 -> 8 rounds) + straight-line Radix-4 `lstar` (14 -> 7 rounds @ 131k)
#   S-B: in-SBUF `g_bf @ D` `idi` broadcast (kills all 32 stride-0 HBM DMAs) + double-buffered Phase 1 (`G[2]/idi[2]`)
#   S-C: 2-byte `lo16` `E` matmul reduce via `tv` (upper 16 bits from `topk`) + exact per-row subnormal / `-0.0` guard
#   S-D: Static DMA (`dge_mode.none`) + Sync HWDGE (`v3_st_sp`, zero ScalarE HWDGE contention) + dual-queue compact
#   K2 = 640 vs 768 (`KC2 = 40` vs `48`, 128- vs 256-tie headroom; fallback stays 100% exact via `_exact_select`).
K2_V4_768 = K2
K2_V4_640 = 640
K2_V4_576 = 576


def _r3_steps(span: int) -> tuple[int, ...]:
    """Exact ceil(span/3) step sequence for 2-probe Radix-3 search over `[0, span)` (`3 * step >= prev_span`)."""
    steps = []
    s = span
    while s > 1:
        s = (s + 2) // 3
        steps.append(s)
    return tuple(steps)


R3_STEPS_16 = _r3_steps(1 << LOW_BITS)       # 11 rounds for 16-bit [0..65535]
R3_STEPS_EXP = _r3_steps(256)                # 6 rounds for IEEE-754 8-bit exponent [0..255]
R3_STEPS_MANT = _r3_steps(1 << 23)           # 15 rounds for IEEE-754 23-bit mantissa [0..8388607]


def _dma_q(dst, src, q: str):
    """Explicit DMA dispatch: 'st' = static (dge_mode.none), 'sp' = Sync HWDGE, 'aq' = Scalar HWDGE."""
    oob_err = nisa.oob_mode.error
    if q == "st":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none, oob_mode=oob_err)
    elif q == "sp":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync, oob_mode=oob_err)
    elif q == "aq":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar, oob_mode=oob_err)
    else:
        raise ValueError(f"unknown DMA queue {q!r}")


def _bcast_s8_q(gid, P, q: str):
    """[P, 1] fp32 8 s = gid[0] on every partition via explicit DMA queue `q`."""
    s8 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    _dma_q(s8, gid.ap(pattern=[[0, P], [1, 1]], offset=0), q)
    return s8


def _pf_idi_consts(k2: int):
    """Constants for in-SBUF Layout-A candidate id broadcast (S-B): g_bf [128, 128] bf16 (same 16-partition row group)
    and bm [128, k2] bf16 (p % 16 == c at column c * (k2 // 16) + j)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    kc2 = k2 // PPR
    gq = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=gq, pattern=[[1, RT], [0, PPR]], offset=0, channel_multiplier=0)
    gp = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=gp, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=gp, data=gp, op0=nl.right_shift, operand0=4, engine=vec)
    gqf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    gpf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gqf, src=gq, engine=vec)
    nisa.tensor_copy(dst=gpf, src=gp, engine=vec)
    g_bf = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g_bf, data=gqf, op0=nl.equal, operand0=gpf, engine=vec)
    t = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=t, pattern=[[-1, PPR], [0, kc2]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
    tf = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tf, src=t, engine=vec)
    bm = nl.ndarray((PMAX, k2), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bm, data=tf, op0=nl.equal, operand0=0.0, engine=vec)
    return g_bf, bm


def _pf_select_tiebreak_v4(cv_all, cb_all, Rp, k, NL, sel_dtype, k2: int = K2, *, use_r3_large: bool = True):
    """S-A: 100% straight-line (ZERO `nl.fori_loop`, ZERO `sendrecv`) certified low-16-bit refinement + in-candidate
    lowest-id tie-break:
      - `P <= 32` (`R <= 64`): 3-replica `STRIDE=32` Radix-4 (`16 -> 8` lo16 + `14/15 -> 7/8` `lstar` rounds).
      - `32 < P <= 64` (`R = 96, 128`, when `use_r3_large=True`): 2-replica `STRIDE=64` Radix-3 (`16 -> 11` lo16 +
        `14/15 -> 9/10` `lstar` rounds — cuts 10 dependent `tsr` passes at `R=96`/`128` with 32-part alignment!)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    P = Rp
    kc2 = k2 // PPR
    h_col = (PPR - 1) * kc2 + (k // PPR) - 1
    kmin_col = k2 - 1

    # 1. Certificate: H normal and H > kmin
    hb = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hb, data=cv_all[0:P, h_col:h_col + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    kb2 = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kb2, data=cv_all[0:P, kmin_col:kmin_col + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    ok = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ok[0:P, :], data1=hb.view(f32), data2=kb2.view(f32), op=nl.greater, engine=vec)
    ex = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ex, data=hb, op0=nl.bitwise_and, operand0=0x7F800000, op1=nl.right_shift,
                       operand1=23, engine=vec)
    exf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exf, src=ex, engine=vec)
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=exf, op0=nl.greater, operand0=0.0,
                              op1=nl.multiply, operand1=ok[0:P, :])

    # 2. Low 16 bits of the k-th largest fp32 threshold t
    xm = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xm, data=hb.view(f32), op0=nl.less, operand0=0.0, op1=nl.multiply,
                       operand1=float((1 << LOW_BITS) - 1), engine=vec)
    q0 = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=q0, data1=hb, data2=xm, op=nl.bitwise_xor, engine=vec)
    q = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)

    STRIDE = 32
    STRIDE2 = 64
    use_r4 = P <= STRIDE
    use_r3 = (not use_r4) and use_r3_large and (P <= STRIDE2)
    if use_r4:
        P3 = 3 * STRIDE
        buf3 = nl.ndarray((P3, k2), dtype=f32, buffer=nl.sbuf)
        junk3 = nl.ndarray((P3, k2), dtype=bf16, buffer=nl.sbuf)
        cnt3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        prb3_i = nl.ndarray((P3, 1), dtype=i32, buffer=nl.sbuf)
        if P < STRIDE:
            nisa.memset(dst=buf3, value=0.0, engine=vec)
            nisa.memset(dst=prb3_i, value=0, engine=vec)
        for j in range(3):
            nisa.tensor_copy(dst=buf3[j * STRIDE:j * STRIDE + P, :], src=cv_all[0:P, :], engine=vec)
        base = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=base, value=0, engine=vec)
        d1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        d2 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        d3 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        dgi = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        for sh in (14, 12, 10, 8, 6, 4, 2, 0):
            for j in (1, 2, 3):
                p0 = (j - 1) * STRIDE
                nisa.scalar_tensor_tensor(dst=prb3_i[p0:p0 + P, :], data=base, op0=nl.bitwise_or, operand0=j << sh,
                                          op1=nl.bitwise_xor, operand1=q0)
            nisa.tensor_scalar_reduce(dst=junk3, data=buf3, op0=nl.greater_equal, operand0=prb3_i.view(f32),
                                      reduce_op=nl.add, reduce_res=cnt3)
            nisa.tensor_scalar(dst=d1, data=cnt3[0:P, :], op0=nl.greater_equal, operand0=float(k), engine=vec)
            nisa.tensor_scalar(dst=d2, data=cnt3[STRIDE:STRIDE + P, :], op0=nl.greater_equal, operand0=float(k),
                               engine=vec)
            nisa.tensor_scalar(dst=d3, data=cnt3[2 * STRIDE:2 * STRIDE + P, :], op0=nl.greater_equal, operand0=float(k),
                               engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d3, op=nl.add, engine=vec)
            nisa.tensor_copy(dst=dgi, src=d1, engine=vec)
            if sh > 0:
                nisa.scalar_tensor_tensor(dst=base, data=dgi, op0=nl.left_shift, operand0=sh,
                                          op1=nl.bitwise_or, operand1=base)
            else:
                nisa.tensor_tensor(dst=base, data1=base, data2=dgi, op=nl.bitwise_or, engine=vec)
        nisa.tensor_tensor(dst=q, data1=base, data2=q0, op=nl.bitwise_xor, engine=vec)
    elif use_r3:
        P2 = 2 * STRIDE2
        buf2 = nl.ndarray((P2, k2), dtype=f32, buffer=nl.sbuf)
        junk2 = nl.ndarray((P2, k2), dtype=bf16, buffer=nl.sbuf)
        cnt2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        prb2_i = nl.ndarray((P2, 1), dtype=i32, buffer=nl.sbuf)
        if P < STRIDE2:
            nisa.memset(dst=buf2, value=0.0, engine=vec)
            nisa.memset(dst=prb2_i, value=0, engine=vec)
        for j in range(2):
            nisa.tensor_copy(dst=buf2[j * STRIDE2:j * STRIDE2 + P, :], src=cv_all[0:P, :], engine=vec)
        base_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=base_f, value=0.0, engine=vec)
        prb_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        prb_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        d1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        d2 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        for step in R3_STEPS_16:
            for j in (1, 2):
                p0 = (j - 1) * STRIDE2
                nisa.tensor_scalar(dst=prb_f, data=base_f, op0=nl.add, operand0=float(j * step),
                                   op1=nl.minimum, operand1=65535.0, engine=vec)
                nisa.tensor_copy(dst=prb_i, src=prb_f, engine=vec)
                nisa.tensor_tensor(dst=prb2_i[p0:p0 + P, :], data1=prb_i, data2=q0, op=nl.bitwise_xor, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk2, data=buf2, op0=nl.greater_equal, operand0=prb2_i.view(f32),
                                      reduce_op=nl.add, reduce_res=cnt2)
            nisa.tensor_scalar(dst=d1, data=cnt2[0:P, :], op0=nl.greater_equal, operand0=float(k), engine=vec)
            nisa.tensor_scalar(dst=d2, data=cnt2[STRIDE2:STRIDE2 + P, :], op0=nl.greater_equal, operand0=float(k),
                               engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=base_f, data=d1, op0=nl.multiply, operand0=float(step),
                                      op1=nl.add, operand1=base_f)
            nisa.tensor_scalar(dst=base_f, data=base_f, op0=nl.minimum, operand0=65535.0, engine=vec)
        nisa.tensor_copy(dst=prb_i, src=base_f, engine=vec)
        nisa.tensor_tensor(dst=q, data1=prb_i, data2=q0, op=nl.bitwise_xor, engine=vec)
    else:
        thr = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=thr, data=q0, op0=nl.bitwise_xor, operand0=1 << (LOW_BITS - 1), engine=vec)
        junk = nl.ndarray((P, k2), dtype=bf16, buffer=nl.sbuf)
        cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        msk = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        for b in range(LOW_BITS - 1, -1, -1):
            nisa.tensor_scalar_reduce(dst=junk, data=cv_all[0:P, :], op0=nl.greater_equal,
                                      operand0=thr.view(f32), reduce_op=nl.add, reduce_res=cnt)
            nisa.tensor_scalar(dst=msk, data=cnt, op0=nl.less, operand0=float(k),
                               op1=nl.multiply, operand1=float(1 << b), engine=vec)
            if b > 0:
                nisa.scalar_tensor_tensor(dst=thr, data=msk, op0=nl.bitwise_xor, operand0=1 << (b - 1),
                                          op1=nl.bitwise_xor, operand1=thr)
            else:
                nisa.tensor_tensor(dst=q, data1=msk, data2=thr, op=nl.bitwise_xor, engine=vec)
    tf = q.view(f32)

    # 3. Straight-line exact lowest-id tie-breaking (Radix-4 when P <= 32, Radix-3 when 32 < P <= 64)
    gt_m = nl.ndarray((P, k2), dtype=bf16, buffer=nl.sbuf)
    cgt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=gt_m, data=cv_all[0:P, :], op0=nl.greater, operand0=tf,
                              reduce_op=nl.add, reduce_res=cgt)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(k), reverse0=True, engine=vec)
    eq_m = nl.ndarray((P, k2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq_m, data=cv_all[0:P, :], op0=nl.equal, operand0=tf, engine=vec)
    cidf = nl.ndarray((P, k2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cidf, src=cb_all[0:P, :], engine=vec)
    cid_big = float(1 << 20)
    tlid = nl.ndarray((P, k2), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tlid, data=cidf, op0=nl.subtract, operand0=cid_big, op1=nl.multiply, operand1=eq_m)
    nisa.tensor_scalar(dst=tlid, data=tlid, op0=nl.add, operand0=cid_big, engine=vec)
    lstar = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lstar, value=0.0, engine=vec)
    log_nl = NL.bit_length() - 1
    if use_r4:
        prb3_f = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        need3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        lt3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        if P < STRIDE:
            nisa.memset(dst=prb3_f, value=0.0, engine=vec)
            nisa.memset(dst=need3, value=0.0, engine=vec)
        for j in range(3):
            nisa.tensor_copy(dst=buf3[j * STRIDE:j * STRIDE + P, :], src=tlid, engine=vec)
            nisa.tensor_copy(dst=need3[j * STRIDE:j * STRIDE + P, :], src=need, engine=vec)
        top_sh = ((log_nl + 1) // 2 - 1) * 2
        for sh in range(top_sh, -1, -2):
            for j in (1, 2, 3):
                p0 = (j - 1) * STRIDE
                nisa.tensor_scalar(dst=prb3_f[p0:p0 + P, :], data=lstar, op0=nl.add, operand0=float(j << sh),
                                   engine=vec)
            nisa.tensor_scalar_reduce(dst=junk3, data=buf3, op0=nl.less, operand0=prb3_f,
                                      reduce_op=nl.add, reduce_res=cnt3)
            nisa.tensor_tensor(dst=lt3, data1=cnt3, data2=need3, op=nl.less, engine=vec)
            nisa.tensor_copy(dst=d1, src=lt3[0:P, :], engine=vec)
            nisa.tensor_copy(dst=d2, src=lt3[STRIDE:STRIDE + P, :], engine=vec)
            nisa.tensor_copy(dst=d3, src=lt3[2 * STRIDE:2 * STRIDE + P, :], engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d3, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=lstar, data=d1, op0=nl.multiply, operand0=float(1 << sh),
                                      op1=nl.add, operand1=lstar)
    elif use_r3:
        prb2_f = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        need2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        lt2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        if P < STRIDE2:
            nisa.memset(dst=prb2_f, value=0.0, engine=vec)
            nisa.memset(dst=need2, value=0.0, engine=vec)
        for j in range(2):
            nisa.tensor_copy(dst=buf2[j * STRIDE2:j * STRIDE2 + P, :], src=tlid, engine=vec)
            nisa.tensor_copy(dst=need2[j * STRIDE2:j * STRIDE2 + P, :], src=need, engine=vec)
        nl_max = float(NL - 1)
        for step in _r3_steps(NL):
            for j in (1, 2):
                p0 = (j - 1) * STRIDE2
                nisa.tensor_scalar(dst=prb2_f[p0:p0 + P, :], data=lstar, op0=nl.add, operand0=float(j * step),
                                   op1=nl.minimum, operand1=nl_max, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk2, data=buf2, op0=nl.less, operand0=prb2_f,
                                      reduce_op=nl.add, reduce_res=cnt2)
            nisa.tensor_tensor(dst=lt2, data1=cnt2, data2=need2, op=nl.less, engine=vec)
            nisa.tensor_copy(dst=d1, src=lt2[0:P, :], engine=vec)
            nisa.tensor_copy(dst=d2, src=lt2[STRIDE2:STRIDE2 + P, :], engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=lstar, data=d1, op0=nl.multiply, operand0=float(step),
                                      op1=nl.add, operand1=lstar)
            nisa.tensor_scalar(dst=lstar, data=lstar, op0=nl.minimum, operand0=nl_max, engine=vec)
    else:
        cand_id = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        cnt_t = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        inc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        for bit in range(log_nl - 1, -1, -1):
            nisa.tensor_scalar(dst=cand_id, data=lstar, op0=nl.add, operand0=float(1 << bit), engine=vec)
            nisa.tensor_scalar_reduce(dst=junk, data=tlid, op0=nl.less, operand0=cand_id,
                                      reduce_op=nl.add, reduce_res=cnt_t)
            nisa.tensor_scalar(dst=inc, data=cnt_t, op0=nl.less, operand0=need, op1=nl.multiply,
                               operand1=float(1 << bit), engine=vec)
            nisa.tensor_tensor(dst=lstar, data1=lstar, data2=inc, op=nl.add, engine=vec)

    kt = nl.ndarray((P, k2), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=kt, data=tlid, op0=nl.less_equal, operand0=lstar, op1=nl.multiply, operand1=eq_m)
    sel = nl.ndarray((PMAX, k2), dtype=sel_dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sel[0:P, :], data1=gt_m, data2=kt, op=nl.add, engine=vec)
    csel = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=csel, op=nl.add, data=sel[0:P, :], axis=1)
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=csel, op0=nl.equal, operand0=float(k),
                              op1=nl.multiply, operand1=ok[0:P, :])
    return sel, ok


def _pf_compact_b02_v4(sel, cv_all, cb_all, Rp, sel_h, pos_h, *, k2: int = K2, use_static: bool = False):
    """B02-safe (P = 128) compaction generalized to `k2` in {640, 768}; when `use_static=True`, double-buffers `sa[2]`
    with strict per-buffer queue ownership (`sel_h/sel_a` on static `'st'`, `pos_h/pos_r` on Sync `'sp'`)."""
    i32, u32, f32, bf16 = nl.int32, nl.uint32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    kc2 = k2 // PPR
    q_sel = "st" if use_static else "aq"
    q_pos = "sp" if use_static else "aq"
    sel_a = sel_h.reshape((Rp * PPR, kc2))
    pos_r = pos_h.reshape((Rp, K))
    _dma_q(sel_h[0:Rp, :], sel[0:Rp, :], q_sel)
    n_tiles = (Rp + RT - 1) // RT
    nb = min(2, n_tiles) if use_static else 1
    sa_bufs = [nl.ndarray((PMAX, kc2), dtype=bf16, buffer=nl.sbuf) for _ in range(nb)]
    tv = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K), dtype=u32, buffer=nl.sbuf)
    cs = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    pl = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    ph = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)

    def _load_sa(t):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        _dma_q(sa_bufs[t % nb][0:P, :], sel_a[a * PPR:a * PPR + P, :], q_sel)

    for t in range(nb):
        _load_sa(t)
    for t in range(n_tiles):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=sa_bufs[t % nb][0:P, :], n=k2)
        if t + nb < n_tiles:
            _load_sa(t + nb)
        s2 = ti[0:P, 0:KC].view(i32)
        nisa.tensor_scalar(dst=cs[0:P, :], data=s2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        nisa.tensor_scalar(dst=pl[0:P, :], data=s2, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.scalar_tensor_tensor(dst=ph[0:P, :], data=cs[0:P, :], op0=nl.multiply, operand0=kc2, op1=nl.add,
                                  operand1=pl[0:P, :])
        _dma_q(pos_h[a * PPR:a * PPR + P, :], ph[0:P, :], q_pos)
    pb = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pb, value=0, engine=vec)
    _dma_q(pb[0:Rp, :], pos_r[0:Rp, :], q_pos)
    vals = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=vals, data=cv_all, indices=pb.view(u32))
    ids = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=ids, data=cb_all, indices=pb.view(u32))
    return vals, ids


def _values_sbuf_full(xa, hi, g_bf, vc, n: int, log_n: int):
    """B01+B02-safe full-tile (`P = 128`, `rows = RT = 8`) exact fp32 value gather matching `_values` -> `acc [8, 512]` i32."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    bm, pm, E, ws = vc
    dg, dgb, D, ida, idi, fi = ws["dg"], ws["dgb"], ws["D"], ws["ida"], ws["idi"], ws["fi"]
    G, ci, Mi, by, Bb, acc, part = ws["G"], ws["ci"], ws["Mi"], ws["by"], ws["Bb"], ws["acc"], ws["part"]
    digits = (7, 0) if (n * PPR) <= (1 << 14) else (14, 7, 0)
    for d, sh in enumerate(digits):
        nisa.tensor_scalar(dst=dg, data=hi, op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                           operand1=127, engine=vec)
        nisa.tensor_copy(dst=dgb, src=dg, engine=vec)
        nisa.tensor_tensor(dst=D.reshape((PMAX, PPR, KC)), data1=bm.reshape((PMAX, PPR, KC)),
                           data2=dgb.expand_dim(1).broadcast(1, PPR), op=nl.multiply, engine=vec)
        ps = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=g_bf, moving=D, accumulate=False)
        if d == 0:
            nisa.tensor_copy(dst=ida, src=ps, engine=vec)
        else:
            nisa.scalar_tensor_tensor(dst=ida, data=ida, op0=nl.multiply, operand0=128.0, op1=nl.add, operand1=ps)
    nisa.tensor_copy(dst=idi, src=ida, engine=vec)
    nisa.tensor_scalar(dst=fi, data=idi, op0=nl.bitwise_and, operand0=n - 1, engine=vec)
    nisa.nc_n_gather(dst=G, data=xa, indices=fi.view(u32))
    nisa.tensor_scalar(dst=idi, data=idi, op0=nl.right_shift, operand0=log_n, engine=vec)
    nisa.tensor_copy(dst=ci, src=idi, engine=vec)
    nisa.tensor_scalar(dst=Mi, data=ci, op0=nl.equal, operand0=pm, op1=nl.multiply, operand1=-1.0, engine=vec)
    nisa.tensor_tensor(dst=idi, data1=G.view(i32), data2=Mi, op=nl.bitwise_and, engine=vec)
    for d, sh in enumerate((24, 16, 8, 0)):
        nisa.tensor_scalar(dst=by, data=idi, op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                           operand1=255, engine=vec)
        nisa.tensor_copy(dst=Bb, src=by, engine=vec)
        ps = nl.ndarray((RT, K), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=E, moving=Bb, accumulate=False)
        if d == 0:
            nisa.tensor_copy(dst=acc, src=ps, engine=vec)
        else:
            nisa.tensor_copy(dst=part, src=ps, engine=vec)
            nisa.scalar_tensor_tensor(dst=acc, data=acc, op0=nl.left_shift, operand0=8,
                                      op1=nl.bitwise_or, operand1=part)
    return acc


def _exact_tile_dyn(Hv, H_rows: int, hrow0: int, grow0: int, NL: int, cand, R: int, s8, fl_cur, idx_ramp, n_full: int):
    """Single-body dynamic per-8-row-tile exact 32-round radix fallback (pops the lowest-index failing tile from
    `fl_cur [1, n_full]`, runs exact radix select on those 8 rows ONLY, and writes `cand` via B07-clamped Sync HWDGE)."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    vec, sync, hw, oob_err = nisa.engine.vector, nisa.engine.sync, nisa.dge_mode.hwdge, nisa.oob_mode.error
    n = NL // PPR
    log_n = n.bit_length() - 1

    # Pop lowest-index active tile in `fl_cur`: tile_f = min(idx_ramp + (1 - fl_cur) * n_full)
    inv_fl = nl.ndarray((1, n_full), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inv_fl, data=fl_cur, op0=nl.multiply, operand0=-float(n_full),
                       op1=nl.add, operand1=float(n_full), engine=vec)
    masked_idx = nl.ndarray((1, n_full), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=masked_idx, data1=idx_ramp, data2=inv_fl, op=nl.add, engine=vec)
    tile_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_f, op=nl.minimum, data=masked_idx, axis=1)
    nisa.tensor_scalar(dst=tile_f, data=tile_f, op0=nl.maximum, operand0=0.0,
                       op1=nl.minimum, operand1=float(n_full - 1), engine=vec)
    eq_t = nl.ndarray((1, n_full), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq_t, data=idx_ramp, op0=nl.equal, operand0=tile_f, engine=vec)
    nisa.tensor_tensor(dst=fl_cur, data1=fl_cur, data2=eq_t, op=nl.subtract, engine=vec)
    nisa.tensor_scalar(dst=fl_cur, data=fl_cur, op0=nl.maximum, operand0=0.0, engine=vec)

    # B07-clamped dim-0 scalar offsets (offset=0 on all 3 DMAs -> exact in-bounds dynamic indexing)
    off_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    off_hv = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off_f, data=tile_f, op0=nl.multiply, operand0=float(PMAX),
                       op1=nl.add, operand1=float(hrow0 * PPR), engine=vec)
    nisa.tensor_scalar(dst=off_f, data=off_f, op0=nl.maximum, operand0=0.0,
                       op1=nl.minimum, operand1=float(H_rows * PPR - PMAX), engine=vec)
    nisa.tensor_copy(dst=off_hv, src=off_f, engine=vec)

    off_c0 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off_f, data=tile_f, op0=nl.multiply, operand0=float(RT),
                       op1=nl.add, operand1=float(grow0), engine=vec)
    nisa.tensor_scalar(dst=off_f, data=off_f, op0=nl.maximum, operand0=0.0,
                       op1=nl.minimum, operand1=float(R - RT), engine=vec)
    nisa.tensor_copy(dst=off_c0, src=off_f, engine=vec)

    off_c1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off_f, data=tile_f, op0=nl.multiply, operand0=float(PMAX),
                       op1=nl.add, operand1=float((R + grow0) * PPR), engine=vec)
    nisa.tensor_scalar(dst=off_f, data=off_f, op0=nl.maximum, operand0=float(R * PPR),
                       op1=nl.minimum, operand1=float(2 * R * PPR - PMAX), engine=vec)
    nisa.tensor_copy(dst=off_c1, src=off_f, engine=vec)

    # Load this 8-row tile (P = 128) on Sync HWDGE and run exact 32-round radix threshold + compaction
    xa = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xa, src=Hv.ap(pattern=[[n, PMAX], [1, n]], offset=0, scalar_offset=off_hv, indirect_dim=0),
                  dge_mode=hw, engine=sync, oob_mode=oob_err)
    g_sb, l_sb = _block_consts()
    g_bf = g_sb
    cdt = bf16 if n <= 256 else f32
    if cdt != bf16:
        g32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        l32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=g32, src=g_sb, engine=vec)
        nisa.tensor_copy(dst=l32, src=l_sb, engine=vec)
        g_sb, l_sb = g32, l32
    vc = _values_consts(K)
    junk = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    cnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
    tot = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
    q = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    thr = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    msk = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    kf = float(K)
    for b in range(31, -1, -1):
        rhs = 0.0 if b == 31 else thr.view(f32)
        nisa.tensor_scalar_reduce(dst=junk, data=xa, op0=nl.greater_equal, operand0=rhs, reduce_op=nl.add,
                                  reduce_res=cnt)
        nisa.nc_matmul(dst=tot, stationary=g_sb, moving=cnt, accumulate=False)
        if b == 31:
            nisa.tensor_scalar(dst=q, data=tot, op0=nl.greater_equal, operand0=kf,
                               op1=nl.subtract, operand1=1.0, engine=vec)
            nisa.tensor_scalar(dst=thr, data=q, op0=nl.bitwise_xor, operand0=1 << 30, engine=vec)
        else:
            nisa.tensor_scalar(dst=msk, data=tot, op0=nl.less, operand0=kf,
                               op1=nl.multiply, operand1=float(1 << b), engine=vec)
            if b > 0:
                nisa.scalar_tensor_tensor(dst=thr, data=msk, op0=nl.bitwise_xor,
                                          operand0=1 << (b - 1), op1=nl.bitwise_xor, operand1=thr)
            else:
                nisa.tensor_tensor(dst=q, data1=msk, data2=thr, op=nl.bitwise_xor, engine=vec)

    tf = q.view(f32)
    gt = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    ecum = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    eq = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    sel = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    selb = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    tv = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K), dtype=u32, buffer=nl.sbuf)
    hi = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    lo = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    gcnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=gt, data=xa, op0=nl.greater, operand0=tf, reduce_op=nl.add, reduce_res=gcnt)
    nisa.tensor_scalar_cumulative(dst=ecum, src=xa, op0=nl.equal, op1=nl.add, imm0=tf)
    ecnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ecnt, src=ecum[:, n - 1:n], engine=vec)
    gtot = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
    eoff = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=gtot, stationary=g_sb, moving=gcnt, accumulate=False)
    nisa.nc_matmul(dst=eoff, stationary=l_sb, moving=ecnt, accumulate=False)
    allowed = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=allowed, data=gtot, op0=nl.subtract, operand0=kf, reverse0=True, engine=vec)
    nisa.tensor_tensor(dst=allowed, data1=allowed, data2=eoff, op=nl.subtract, engine=vec)
    nisa.tensor_scalar(dst=eq, data=xa, op0=nl.equal, operand0=tf, engine=vec)
    nisa.scalar_tensor_tensor(dst=sel, data=ecum, op0=nl.less_equal, operand0=allowed, op1=nl.multiply, operand1=eq)
    nisa.tensor_tensor(dst=selb, data1=sel, data2=gt, op=nl.add, engine=vec)
    nisa.topk(val_dst=tv, idx_dst=ti, src=selb, n=NL)
    si = ti[:, 0:KC].view(i32)
    nisa.tensor_scalar(dst=hi, data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                       operand1=log_n, engine=vec)
    nisa.tensor_scalar(dst=lo, data=si, op0=nl.right_shift, operand0=4, engine=vec)
    nisa.tensor_tensor(dst=hi, data1=hi, data2=lo, op=nl.bitwise_or, engine=vec)

    acc_v = _values_sbuf_full(xa, hi, g_bf, vc, n, log_n)
    cand_2d = cand.reshape((2 * R, K))
    nisa.dma_copy(dst=cand_2d.ap(pattern=[[K, RT], [1, K]], offset=0, scalar_offset=off_c0, indirect_dim=0),
                  src=acc_v.view(f32), dge_mode=hw, engine=sync, oob_mode=oob_err)

    m8 = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=hi, op0=nl.bitwise_and, operand0=-8, engine=vec)
    m8f = nl.ndarray((PMAX, KC), dtype=f32, buffer=nl.sbuf)
    idf = nl.ndarray((PMAX, KC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m8f, src=m8, engine=vec)
    nisa.tensor_copy(dst=idf, src=hi, engine=vec)
    gidf = nl.ndarray((PMAX, KC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gidf, data=m8f, op0=nl.multiply, operand0=float(S - 1), op1=nl.add, operand1=idf)
    nisa.tensor_scalar(dst=gidf, data=gidf, op0=nl.add, operand0=s8, engine=vec)
    cand_a = cand.reshape((2 * R * PPR, KC))
    nisa.dma_copy(dst=cand_a.ap(pattern=[[KC, PMAX], [1, KC]], offset=0, scalar_offset=off_c1, indirect_dim=0),
                  src=gidf, dge_mode=hw, engine=sync, oob_mode=oob_err)


def _select_v4(H, hrow0, grow0, Rp, NL, cand, R, gid, *, use_sbuf_idi: bool = False, use_lo16: bool = False,
               use_static: bool = False, k2: int = K2, fallback: bool = True, ok_out=None,
               per_tile_fb: bool = True, dbl_p1: bool = True, use_r3_large: bool = True):
    """V4 straight-line exact local top-512 selection ladder (`k2 in {768, 640, 576}`):
    100% bit-exact with `_select`; supports double-buffered Phase 1 (`dbl_p1=True`, decoupled from `use_sbuf_idi`),
    2-replica Radix-3 for `32 < Rp <= 64` (`use_r3_large=True`), and single-body dynamic per-8-row-tile fallback
    (`per_tile_fb=True`, 6x cheaper at `R=96` when 1 tile hits a >k2-512 tie spike)."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    kc2 = k2 // PPR
    kmin_col = k2 - 1
    chunks_k2 = ((0, 512), (512, k2))
    n = NL // PPR
    log_n = n.bit_length() - 1
    kernel_assert(n == 1 << log_n and NL >= K, f"select_v4 needs NL / 16 a power of 2 and NL >= 512, got {NL}")
    kernel_assert(Rp <= 8 * RT, f"select_v4 takes <= {8 * RT} rows per program, got {Rp}")
    kernel_assert(k2 >= K and k2 % PPR == 0 and (k2 - 512) % 2 == 0, f"select_v4: invalid k2={k2}")
    H_rows = H.shape[0]
    Hv = H.reshape((H_rows * PPR, n))

    # Strict per-buffer queue ownership: H ALWAYS on 'sp' (matches _scores sync writes -> exact FIFO RAW!).
    # When dynamic per-tile fallback is active, keep `cand` writes on 'sp' so fast-path & fallback share one queue.
    n_full = Rp // RT
    tail_rows = Rp % RT
    use_dyn_tile = per_tile_fb and fallback and (n_full >= 2)
    q_h = "sp"
    q_cv = "sp"
    q_cid = "st" if use_static else "aq"
    q_c0 = "sp" if use_dyn_tile else ("st" if use_static else "sp")
    q_c1 = "sp" if use_dyn_tile else ("sp" if use_static else "aq")
    q_s8 = "st" if use_static else "aq"
    s8 = _bcast_s8_q(gid, PMAX, q_s8)

    if NL < k2:
        _exact_select(Hv, hrow0, grow0, Rp, NL, cand, R, s8)
        if ok_out is not None:
            o1 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=o1, value=1.0, engine=vec)
            _dma_q(ok_out[grow0:grow0 + Rp, :], o1, q_cid)
        return

    pm, E = _pf_gather_consts()
    g_bf, bm = _pf_idi_consts(k2) if use_sbuf_idi else (None, None)
    ones = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=vec)
    first512_ids = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=first512_ids, pattern=[[1, K]], offset=0, channel_multiplier=0)

    # Program-local private HBM scratches (each owned exclusively by one queue)
    cid_h = nl.ndarray((Rp * PPR, kc2), dtype=i32, buffer=nl.private_hbm)
    cid_r = cid_h.reshape((Rp, k2))
    tv_h = nl.ndarray((Rp * PPR, kc2), dtype=bf16, buffer=nl.private_hbm) if use_lo16 else None
    tv_r = tv_h.reshape((Rp, k2)) if use_lo16 else None
    sub_h = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.private_hbm) if use_lo16 else None
    cv_h = nl.ndarray((Rp, k2), dtype=i32 if use_lo16 else f32, buffer=nl.private_hbm)
    sel_h = nl.ndarray((Rp, k2), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((Rp * PPR, KC), dtype=i32, buffer=nl.private_hbm)

    # ---- Phase 1: per 8-row tile bf16 top-k2 + exact fp32 value gather
    n_tiles = (Rp + RT - 1) // RT
    nbuf = min(2, n_tiles)
    xa_bufs = [nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf) for _ in range(nbuf)]
    ka_bufs = [nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf) for _ in range(nbuf)]

    # Double-buffer ONLY `idi_b` & `G_b` (consumed by `_reduce_tile`) so tile t+1's GpSimd `topk`/gather overlaps
    # tile t's TensorE/VectorE reduce even when `use_sbuf_idi=False`, without duplicating `tv`/`ti`/`hi`/`fi` SBUF!
    ovl_p1 = (use_sbuf_idi or dbl_p1) and n_tiles > 1
    np_buf = nbuf if ovl_p1 else 1
    tv = nl.ndarray((PMAX, k2), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, k2), dtype=u32, buffer=nl.sbuf)
    hi = nl.ndarray((PMAX, kc2), dtype=i32, buffer=nl.sbuf)
    lo_b = nl.ndarray((PMAX, kc2), dtype=i32, buffer=nl.sbuf)
    tv_kc = nl.ndarray((PMAX, kc2), dtype=bf16, buffer=nl.sbuf) if use_lo16 else None
    idi_b = [nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf) for _ in range(np_buf)]
    fi = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=fi, value=0, engine=vec)
    G_b = [nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf) for _ in range(np_buf)]

    if use_sbuf_idi:
        dg = nl.ndarray((PMAX, kc2), dtype=i32, buffer=nl.sbuf)
        dgb = nl.ndarray((PMAX, kc2), dtype=bf16, buffer=nl.sbuf)
        D = nl.ndarray((PMAX, k2), dtype=bf16, buffer=nl.sbuf)
        ida = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
        id_tmp = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
        idi_digits = (7, 0) if NL <= (1 << 14) else (14, 7, 0)

    ci = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
    Mi = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    Gm = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    by = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    Bb = nl.ndarray((PMAX, k2), dtype=bf16, buffer=nl.sbuf)
    acc = nl.ndarray((RT, k2), dtype=i32, buffer=nl.sbuf)
    part = nl.ndarray((RT, k2), dtype=i32, buffer=nl.sbuf)
    if use_lo16:
        ex_b = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
        ex_f = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
        ex_z = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
        hi_m = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
        hi_mf = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
        sub_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sub_p_bf = nl.ndarray((PMAX, 2), dtype=bf16, buffer=nl.sbuf)
        sub_t = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)

    cv_all = nl.ndarray((PMAX, k2), dtype=f32, buffer=nl.sbuf)
    cb_all = nl.ndarray((PMAX, k2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=cv_all, value=0.0, engine=vec)
    nisa.memset(dst=cb_all, value=0, engine=vec)

    def load_xa(t):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        if t == n_tiles - 1 and Rp % RT != 0:
            # Clean tail partitions P..127 right before loading last partial tile (B02-safe P = 128 gather)
            nisa.memset(dst=xa_bufs[t % nbuf], value=0.0, engine=vec)
        _dma_q(xa_bufs[t % nbuf][0:P, :], Hv[(hrow0 + a) * PPR:(hrow0 + a) * PPR + P, :], q_h)

    def trunc_ka(t):
        a = t * RT
        P = min(RT, Rp - a) * PPR
        xa = xa_bufs[t % nbuf]
        nisa.activation(dst=ka_bufs[t % nbuf][0:P, :],
                        data=xa.ap(pattern=[[2 * n, P], [2, n]], offset=1, dtype=bf16), op=nl.copy)

    def _gather_tile(t):
        a = t * RT
        rows = min(RT, Rp - a)
        P = rows * PPR
        sl = t % np_buf
        xa = xa_bufs[t % nbuf]
        ka = ka_bufs[t % nbuf]
        idi, G = idi_b[sl], G_b[sl]
        nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=ka[0:P, :], n=NL, sorted=True)
        if t + 1 < n_tiles:
            trunc_ka(t + 1)
        if use_lo16:
            nisa.tensor_copy(dst=tv_kc[0:P, :], src=tv[0:P, 0:kc2], engine=vec)
            _dma_q(tv_h[a * PPR:a * PPR + P, :], tv_kc[0:P, :], q_cid)
        si = ti[0:P, 0:kc2].view(i32)
        nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=log_n, engine=vec)
        nisa.tensor_scalar(dst=lo_b[0:P, :], data=si, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo_b[0:P, :], op=nl.bitwise_or, engine=vec)
        _dma_q(cid_h[a * PPR:a * PPR + P, :], hi[0:P, :], q_cid)
        if use_sbuf_idi:
            # S-B: broadcast hi [P, kc2] -> idi [P, k2] 100% in SBUF (ZERO stride-0 HBM reads / cid_h RAW stall!)
            for d, sh in enumerate(idi_digits):
                nisa.tensor_scalar(dst=dg[0:P, :], data=hi[0:P, :], op0=nl.right_shift, operand0=sh,
                                   op1=nl.bitwise_and, operand1=127, engine=vec)
                nisa.tensor_copy(dst=dgb[0:P, :], src=dg[0:P, :], engine=vec)
                nisa.tensor_tensor(dst=D[0:P, :].reshape((P, PPR, kc2)),
                                   data1=bm[0:P, :].reshape((P, PPR, kc2)),
                                   data2=dgb[0:P, :].expand_dim(1).broadcast(1, PPR), op=nl.multiply, engine=vec)
                for c0, c1 in chunks_k2:
                    ps_id = nl.ndarray((P, c1 - c0), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps_id, stationary=g_bf[0:P, 0:P], moving=D[0:P, c0:c1], accumulate=False)
                    if d == 0:
                        nisa.tensor_copy(dst=ida[0:P, c0:c1], src=ps_id, engine=vec)
                    else:
                        nisa.tensor_copy(dst=id_tmp[0:P, c0:c1], src=ps_id, engine=vec)
                        nisa.scalar_tensor_tensor(dst=ida[0:P, c0:c1], data=ida[0:P, c0:c1], op0=nl.multiply,
                                                  operand0=128.0, op1=nl.add, operand1=id_tmp[0:P, c0:c1])
            nisa.tensor_copy(dst=idi[0:P, :], src=ida[0:P, :], engine=vec)
        else:
            for r in range(rows):
                _dma_q(idi[r * PPR:(r + 1) * PPR, :],
                       cid_r.ap(pattern=[[0, PPR], [1, k2]], offset=(a + r) * k2), q_cid)
        nisa.tensor_scalar(dst=fi[0:P, :], data=idi[0:P, :], op0=nl.bitwise_and, operand0=n - 1, engine=vec)
        nisa.nc_n_gather(dst=G, data=xa, indices=fi.view(u32))
        if t + nbuf < n_tiles:
            load_xa(t + nbuf)

    def _reduce_tile(t):
        a = t * RT
        rows = min(RT, Rp - a)
        P = rows * PPR
        sl = t % np_buf
        idi, G = idi_b[sl], G_b[sl]
        nisa.tensor_scalar(dst=idi[0:P, :], data=idi[0:P, :], op0=nl.right_shift, operand0=log_n, engine=vec)
        nisa.tensor_copy(dst=ci[0:P, :], src=idi[0:P, :], engine=vec)
        nisa.tensor_scalar(dst=Mi[0:P, :], data=ci[0:P, :], op0=nl.equal, operand0=pm[0:P, :], op1=nl.multiply,
                           operand1=-1.0, engine=vec)
        nisa.tensor_tensor(dst=Gm[0:P, :], data1=G[0:P, :].view(i32), data2=Mi[0:P, :], op=nl.bitwise_and, engine=vec)
        if use_lo16:
            # S-C exact IEEE-754 guard: trigger per-row fallback iff owner has exp == 0 and (sign | bits[22:16]) != 0
            nisa.tensor_scalar(dst=ex_b[0:P, :], data=Gm[0:P, :], op0=nl.bitwise_and, operand0=0x7F800000, engine=vec)
            nisa.tensor_copy(dst=ex_f[0:P, :], src=ex_b[0:P, :], engine=vec)
            nisa.tensor_scalar(dst=ex_z[0:P, :], data=ex_f[0:P, :], op0=nl.equal, operand0=0.0, engine=vec)
            nisa.tensor_scalar(dst=hi_m[0:P, :], data=Gm[0:P, :], op0=nl.right_shift, operand0=16,
                               op1=nl.bitwise_and, operand1=0x807F, engine=vec)
            nisa.tensor_copy(dst=hi_mf[0:P, :], src=hi_m[0:P, :], engine=vec)
            nisa.scalar_tensor_tensor(dst=ex_z[0:P, :], data=hi_mf[0:P, :], op0=nl.not_equal, operand0=0.0,
                                      op1=nl.multiply, operand1=ex_z[0:P, :])
            nisa.tensor_reduce(dst=sub_p[0:P, :], op=nl.maximum, data=ex_z[0:P, :], axis=1)
            nisa.memset(dst=sub_p_bf[0:P, :], value=0.0, engine=vec)
            nisa.tensor_copy(dst=sub_p_bf[0:P, 0:1], src=sub_p[0:P, :], engine=vec)
            ps_sub = nl.ndarray((RT, 2), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_sub, stationary=E[0:P, 0:RT], moving=sub_p_bf[0:P, :], accumulate=False)
            nisa.tensor_copy(dst=sub_t[0:rows, :], src=ps_sub[0:rows, 0:1], engine=vec)
            _dma_q(sub_h[a:a + rows, :], sub_t[0:rows, :], q_cid)
            byte_shifts = (8, 0)
        else:
            byte_shifts = (24, 16, 8, 0)
        for d, sh in enumerate(byte_shifts):
            nisa.tensor_scalar(dst=by[0:P, :], data=Gm[0:P, :], op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                               operand1=255, engine=vec)
            nisa.tensor_copy(dst=Bb[0:P, :], src=by[0:P, :], engine=vec)
            for c0, c1 in chunks_k2:
                ps = nl.ndarray((RT, c1 - c0), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=E[0:P, 0:RT], moving=Bb[0:P, c0:c1], accumulate=False)
                if d == 0:
                    nisa.tensor_copy(dst=acc[0:rows, c0:c1], src=ps[0:rows, :], engine=vec)
                else:
                    nisa.tensor_copy(dst=part[0:rows, c0:c1], src=ps[0:rows, :], engine=vec)
                    nisa.scalar_tensor_tensor(dst=acc[0:rows, c0:c1], data=acc[0:rows, c0:c1], op0=nl.left_shift,
                                              operand0=8, op1=nl.bitwise_or, operand1=part[0:rows, c0:c1])
        if use_lo16:
            _dma_q(cv_h[a:a + rows, :], acc[0:rows, :], q_cv)
        else:
            _dma_q(cv_h[a:a + rows, :], acc[0:rows, :].view(f32), q_cv)

    for t in range(nbuf):
        load_xa(t)
    first512_v = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    _dma_q(first512_v, H.ap(pattern=[[NL, Rp], [1, K]], offset=hrow0 * NL), q_h)
    trunc_ka(0)

    if ovl_p1:
        _gather_tile(0)
        for t in range(n_tiles):
            if t + 1 < n_tiles:
                _gather_tile(t + 1)
            _reduce_tile(t)
    else:
        for t in range(n_tiles):
            _gather_tile(t)
            _reduce_tile(t)

    # Load all Rp rows at SBUF partition 0 on each buffer's own queue
    _dma_q(cb_all[0:Rp, :], cid_r[0:Rp, :], q_cid)
    if use_lo16:
        tv_all = nl.ndarray((Rp, k2), dtype=bf16, buffer=nl.sbuf)
        sub_rp = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        lo_all = nl.ndarray((Rp, k2), dtype=i32, buffer=nl.sbuf)
        _dma_q(tv_all, tv_r[0:Rp, :], q_cid)
        _dma_q(sub_rp, sub_h[0:Rp, :], q_cid)
        _dma_q(lo_all, cv_h[0:Rp, :], q_cv)
        hi_f32 = nl.ndarray((Rp, k2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi_f32, src=tv_all, engine=vec)
        cv_i = nl.ndarray((Rp, k2), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=cv_i, data1=hi_f32.view(i32), data2=lo_all, op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=cv_all[0:Rp, :], src=cv_i.view(f32), engine=vec)
    else:
        _dma_q(cv_all[0:Rp, :], cv_h[0:Rp, :], q_cv)

    # ---- Phase 2: straight-line Radix-4/Radix-3 refinement & tie-break + short/pad fast path + B02-safe compaction
    sel, ok = _pf_select_tiebreak_v4(cv_all, cb_all, Rp, K, NL, bf16, k2=k2, use_r3_large=use_r3_large)
    if use_lo16:
        no_sub = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=no_sub, data=sub_rp, op0=nl.equal, operand0=0.0, engine=vec)
        nisa.tensor_tensor(dst=ok[0:Rp, :], data1=ok[0:Rp, :], data2=no_sub, op=nl.multiply, engine=vec)

    # Short/padding-row exact fast path (nvl <= 512 -> exact top-512 is literally cols 0..511 from first512_v)
    kmin_neg = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kmin_neg, data=cv_all[0:Rp, kmin_col:kmin_col + 1], op0=nl.equal, operand0=NEG, engine=vec)
    jnk_k2 = nl.ndarray((Rp, k2), dtype=bf16, buffer=nl.sbuf)
    c_gt_all = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_k2, data=cv_all[0:Rp, :], op0=nl.greater, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_gt_all)
    jnk_512 = nl.ndarray((Rp, K), dtype=bf16, buffer=nl.sbuf)
    c_gt_512 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_512, data=first512_v, op0=nl.greater, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_gt_512)
    c_ge_512 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=jnk_512, data=first512_v, op0=nl.greater_equal, operand0=NEG,
                              reduce_op=nl.add, reduce_res=c_ge_512)
    short = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=short, data=c_gt_all, op0=nl.less_equal, operand0=float(K),
                              op1=nl.multiply, operand1=kmin_neg)
    eq_cnt = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq_cnt, data1=c_gt_512, data2=c_gt_all, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=short, data1=short, data2=eq_cnt, op=nl.multiply, engine=vec)
    nisa.scalar_tensor_tensor(dst=short, data=c_ge_512, op0=nl.equal, operand0=float(K),
                              op1=nl.multiply, operand1=short)
    nisa.tensor_tensor(dst=ok[0:Rp, :], data1=ok[0:Rp, :], data2=short, op=nl.maximum, engine=vec)

    if ok_out is not None:
        _dma_q(ok_out[grow0:grow0 + Rp, :], ok[0:Rp, :], q_cid)

    vals, ids = _pf_compact_b02_v4(sel, cv_all, cb_all, Rp, sel_h, pos_h, k2=k2, use_static=use_static)

    short_i = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=short_i, data=short, op0=nl.multiply, operand0=-1.0, engine=vec)
    not_short_i = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=not_short_i, data=short_i, op0=nl.bitwise_xor, operand0=-1, engine=vec)
    v_s = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    v_l = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    v_fin = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=v_s, data1=first512_v.view(i32), data2=short_i.broadcast(1, K), op=nl.bitwise_and,
                       engine=vec)
    nisa.tensor_tensor(dst=v_l, data1=vals[0:Rp, :].view(i32), data2=not_short_i.broadcast(1, K), op=nl.bitwise_and,
                       engine=vec)
    nisa.tensor_tensor(dst=v_fin, data1=v_s, data2=v_l, op=nl.bitwise_or, engine=vec)
    i_s = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    i_l = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    id_fin = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=i_s, data1=first512_ids, data2=short_i.broadcast(1, K), op=nl.bitwise_and, engine=vec)
    nisa.tensor_tensor(dst=i_l, data1=ids[0:Rp, :], data2=not_short_i.broadcast(1, K), op=nl.bitwise_and, engine=vec)
    nisa.tensor_tensor(dst=id_fin, data1=i_s, data2=i_l, op=nl.bitwise_or, engine=vec)

    m8 = nl.ndarray((Rp, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m8, data=id_fin, op0=nl.bitwise_and, operand0=-8, engine=vec)
    m8f = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m8f, src=m8, engine=vec)
    idf = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idf, src=id_fin, engine=vec)
    gidf = nl.ndarray((Rp, K), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gidf, data=m8f, op0=nl.multiply, operand0=float(S - 1), op1=nl.add, operand1=idf)
    nisa.tensor_scalar(dst=gidf, data=gidf, op0=nl.add, operand0=s8[0:Rp, :], engine=vec)
    _dma_q(cand.ap(pattern=[[K, Rp], [1, K]], offset=grow0 * K), v_fin.view(f32), q_c0)
    _dma_q(cand.ap(pattern=[[K, Rp], [1, K]], offset=(R + grow0) * K), gidf, q_c1)

    # ---- Phase 3: LNC2-synchronized exact fallback (per-8-row-tile dynamic loop when `use_dyn_tile`, else whole-Rp)
    if fallback:
        if use_dyn_tile:
            # 32-partition-aligned per-tile fail vector `fl_mine [1, n_tiles]` via `nc_transpose` from partition 0!
            bad = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=bad, value=0.0, engine=vec)
            nisa.tensor_scalar(dst=bad[0:Rp, :], data=ok[0:Rp, :], op0=nl.multiply, operand0=-1.0,
                               op1=nl.add, operand1=1.0, engine=vec)
            ps_b = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_b, data=bad, engine=tens)
            bad_row = nl.ndarray((1, n_tiles, RT), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=bad_row.reshape((1, n_tiles * RT)), src=ps_b[:, 0:n_tiles * RT], engine=vec)
            fl_sync = nl.ndarray((1, n_tiles), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=fl_sync, op=nl.maximum, data=bad_row, axis=2)
            nprog, pid = _prog()
            if nprog > 1:
                fl_peer = nl.ndarray((1, n_tiles), dtype=f32, buffer=nl.sbuf)
                nisa.sendrecv(src=fl_sync, dst=fl_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
                nisa.tensor_tensor(dst=fl_sync, data1=fl_sync, data2=fl_peer, op=nl.maximum, engine=vec)

            fl_cur = nl.ndarray((1, n_full), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fl_cur, src=fl_sync[:, 0:n_full], engine=vec)
            nfail_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=nfail_f, op=nl.add, data=fl_cur, axis=1)
            nfail_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=nfail_i, src=nfail_f, engine=vec)
            reg_nfail = nisa.register_alloc()
            nisa.register_load(dst=reg_nfail, src=nfail_i)

            idx_ramp_i = nl.ndarray((1, n_full), dtype=i32, buffer=nl.sbuf)
            nisa.iota(dst=idx_ramp_i, pattern=[[1, n_full]], offset=0, channel_multiplier=0)
            idx_ramp = nl.ndarray((1, n_full), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idx_ramp, src=idx_ramp_i, engine=vec)

            def fix_tile(_):
                _exact_tile_dyn(Hv, H_rows, hrow0, grow0, NL, cand, R, s8, fl_cur, idx_ramp, n_full)

            nl.fori_loop(0, reg_nfail, fix_tile)

            if tail_rows > 0:
                tail_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tail_i, src=fl_sync[:, n_full:n_full + 1], engine=vec)
                reg_tail = nisa.register_alloc()
                nisa.register_load(dst=reg_tail, src=tail_i)

                def fix_tail(_):
                    _exact_select(Hv, hrow0 + n_full * RT, grow0 + n_full * RT, tail_rows, NL, cand, R, s8)

                nl.fori_loop(0, reg_tail, fix_tail)
        else:
            fl = pf_flag(ok, Rp, ones)

            def fix_exact(_):
                _exact_select(Hv, hrow0, grow0, Rp, NL, cand, R, s8)

            pf_fallback_loops([fl], [fix_exact], 1)


def _front_v4(q_idx, comp, lbt, gid, pos, L, *, use_sbuf_idi: bool, use_lo16: bool, use_static: bool, k2: int,
              dbg: bool = False, per_tile_fb: bool = True, dbl_p1: bool = True, use_r3_large: bool = True):
    R, NLB = lbt.shape
    nprog, pid = _prog()
    kernel_assert(tuple(q_idx.shape) == (R, IDX_HEADS, IDX_DIM) and NLB % PMAX == 0 and tuple(pos.shape) == (R,),
                  f"qsa_dec_front_v4: q_idx {tuple(q_idx.shape)}, lbt {tuple(lbt.shape)}, pos {tuple(pos.shape)}")
    kernel_assert(R % (L * nprog) == 0, f"qsa_dec_front_v4: {R} rows are not {nprog} programs x sequences of {L}")
    Rp = R // nprog
    r0 = pid * Rp
    NL = NLB * GPB
    kernel_assert(gid.shape[0] >= NL, f"qsa_dec_front_v4: gid table {gid.shape[0]} < {NL} local groups")
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    masked = nl.ndarray((R, NL), dtype=nl.float32, buffer=nl.shared_hbm) if dbg else None
    H = nl.ndarray((Rp, NL), dtype=nl.float32, buffer=nl.private_hbm)
    _scores(q_idx, comp, lbt, gid, pos, L, H, 0, masked, r0, Rp)
    _select_v4(H, 0, r0, Rp, NL, cand, R, gid, use_sbuf_idi=use_sbuf_idi, use_lo16=use_lo16,
               use_static=use_static, k2=k2, per_tile_fb=per_tile_fb, dbl_p1=dbl_p1, use_r3_large=use_r3_large)
    return (cand, masked) if dbg else cand


def _sel_v4_entry(masked, gid, *, use_sbuf_idi: bool, use_lo16: bool, use_static: bool, k2: int,
                  fallback: bool = True, per_tile_fb: bool = True, dbl_p1: bool = True, use_r3_large: bool = True):
    R, NL = masked.shape
    nprog, pid = _prog()
    kernel_assert(R % nprog == 0, f"qsa_dec_front_sel_v4: {R} rows over {nprog} programs")
    Rp = R // nprog
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    ok_out = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm) if not fallback else None
    _select_v4(masked, pid * Rp, pid * Rp, Rp, NL, cand, R, gid, use_sbuf_idi=use_sbuf_idi, use_lo16=use_lo16,
               use_static=use_static, k2=k2, fallback=fallback, ok_out=ok_out,
               per_tile_fb=per_tile_fb, dbl_p1=dbl_p1, use_r3_large=use_r3_large)
    return (cand, ok_out) if not fallback else cand


# Distinct top-level K_F V4 ladder entry points (B03-safe unique qualname & entry source)
def qsa_dec_front_l4_v4_sa(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 ladder arm S-A: straight-line Radix-4 low-16-bit + Radix-4 lstar."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=False, use_static=False, k2=K2)


def qsa_dec_front_l4_v4_sab(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 ladder arm S-A+S-B: + in-SBUF idi broadcast + double-buffered Phase 1."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=True, use_lo16=False, use_static=False, k2=K2)


def qsa_dec_front_l4_v4_sabc(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 ladder arm S-A+S-B+S-C: + 2-byte lo16 via tv + exact subnormal/-0.0 guard."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=True, use_lo16=True, use_static=False, k2=K2)


def qsa_dec_front_l4_v4_sabcd_768(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 ladder arm S-A..S-D (K2=768): + static DMA (`dge_mode.none`) + dual-queue compact."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2)


def qsa_dec_front_l4_v4_sabcd_640(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 ladder arm S-A..S-D (K2=640): shrunk prefilter width (128-tie headroom)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l1_v4_sabcd_768(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 S-A..S-D (K2=768) for MTP pass-2..k (R=16)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2)


def qsa_dec_front_l1_v4_sabcd_640(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 S-A..S-D (K2=640) for MTP pass-2..k (R=16)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_sel_v4_sa(masked, gid):
    """Standalone `_select` V4 arm S-A."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=False, use_static=False, k2=K2)


def qsa_dec_front_sel_v4_sab(masked, gid):
    """Standalone `_select` V4 arm S-A+S-B."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=False, use_static=False, k2=K2)


def qsa_dec_front_sel_v4_sabc(masked, gid):
    """Standalone `_select` V4 arm S-A+S-B+S-C."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=True, use_static=False, k2=K2)


def qsa_dec_front_sel_v4_sabcd_768(masked, gid):
    """Standalone `_select` V4 arm S-A..S-D (K2=768)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2)


def qsa_dec_front_sel_v4_sabcd_640(masked, gid):
    """Standalone `_select` V4 arm S-A..S-D (K2=640)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_sel_v4_sabcd_768_probe(masked, gid):
    """Fallback-OFF probe for `_select` V4 S-A..S-D (K2=768): returns `(cand, ok)`."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2, fallback=False)


def qsa_dec_front_sel_v4_sabcd_640_probe(masked, gid):
    """Fallback-OFF probe for `_select` V4 S-A..S-D (K2=640): returns `(cand, ok)`."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=True, use_lo16=True, use_static=True, k2=K2_V4_640, fallback=False)


# ---- Shipped V4 winners (S-B dropped per j484: `use_sbuf_idi=False`; 100% composable with F3 `_scores` via `_select_v4`)
def qsa_dec_front_l1_v4_nosb_640(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 winner (`S-A + S-C + S-D`, K2=640, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l3_v4_nosb_640(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 winner (`S-A + S-C + S-D`, K2=640, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l4_v4_nosb_640(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 winner (`S-A + S-C + S-D`, K2=640, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l5_v4_nosb_640(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 winner (`S-A + S-C + S-D`, K2=640, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l1_v4_nosb_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 winner (`nosb_640`) + masked values for self-test."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l3_v4_nosb_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 winner (`nosb_640`) + masked values for self-test."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l4_v4_nosb_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 winner (`nosb_640`) + masked values for self-test."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l5_v4_nosb_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 winner (`nosb_640`) + masked values for self-test."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l1_v4_sad_640(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`S-A + S-D`, 4-byte E reduce, K2=640, S-B/S-C off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l3_v4_sad_640(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`S-A + S-D`, 4-byte E reduce, K2=640, S-B/S-C off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l4_v4_sad_640(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`S-A + S-D`, 4-byte E reduce, K2=640, S-B/S-C off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l5_v4_sad_640(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`S-A + S-D`, 4-byte E reduce, K2=640, S-B/S-C off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640)


def qsa_dec_front_l1_v4_sad_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`sad_640`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l3_v4_sad_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`sad_640`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l4_v4_sad_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`sad_640`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l5_v4_sad_640_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`sad_640`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640,
                     dbg=True)


def qsa_dec_front_l1_v4_nosb_576(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`S-A + S-C + S-D`, K2=576, 64-tie headroom, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)


def qsa_dec_front_l3_v4_nosb_576(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`S-A + S-C + S-D`, K2=576, 64-tie headroom, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)


def qsa_dec_front_l4_v4_nosb_576(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`S-A + S-C + S-D`, K2=576, 64-tie headroom, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)


def qsa_dec_front_l5_v4_nosb_576(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`S-A + S-C + S-D`, K2=576, 64-tie headroom, S-B off)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)


def qsa_dec_front_l1_v4_nosb_576_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`nosb_576`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576,
                     dbg=True)


def qsa_dec_front_l3_v4_nosb_576_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`nosb_576`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576,
                     dbg=True)


def qsa_dec_front_l4_v4_nosb_576_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`nosb_576`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576,
                     dbg=True)


def qsa_dec_front_l5_v4_nosb_576_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`nosb_576`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576,
                     dbg=True)


def qsa_dec_front_l1_v4_nosb_768(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`nosb_768`, 256-tie headroom, per-tile fallback, dbl_p1, R3 for Rp>32)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768)


def qsa_dec_front_l3_v4_nosb_768(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`nosb_768`, 256-tie headroom, per-tile fallback, dbl_p1, R3 for Rp>32)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768)


def qsa_dec_front_l4_v4_nosb_768(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`nosb_768`, 256-tie headroom, per-tile fallback, dbl_p1, R3 for Rp>32)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768)


def qsa_dec_front_l5_v4_nosb_768(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`nosb_768`, 256-tie headroom, per-tile fallback, dbl_p1, R3 for Rp>32)."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768)


def qsa_dec_front_l1_v4_nosb_768_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=1 V4 (`nosb_768`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 1, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768,
                     dbg=True)


def qsa_dec_front_l3_v4_nosb_768_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=3 V4 (`nosb_768`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 3, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768,
                     dbg=True)


def qsa_dec_front_l4_v4_nosb_768_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=4 V4 (`nosb_768`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 4, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768,
                     dbg=True)


def qsa_dec_front_l5_v4_nosb_768_dbg(q_idx, comp, lbt, gid, pos):
    """K_F L=5 V4 (`nosb_768`) + masked values."""
    return _front_v4(q_idx, comp, lbt, gid, pos, 5, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768,
                     dbg=True)


def qsa_dec_front_sel_v4_nosb_768(masked, gid):
    """Standalone `_select` V4 (`nosb_768`, per-tile fallback, dbl_p1, R3 for Rp>32)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768)


def qsa_dec_front_sel_v4_nosb_640(masked, gid):
    """Standalone `_select` V4 (`nosb_640`)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640)


def qsa_dec_front_sel_v4_sad_640(masked, gid):
    """Standalone `_select` V4 (`sad_640`)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=False, use_static=True, k2=K2_V4_640)


def qsa_dec_front_sel_v4_nosb_576(masked, gid):
    """Standalone `_select` V4 (`nosb_576`, with GO#1 per-tile fallback + dbl_p1 + R3)."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)


def qsa_dec_front_sel_v4_nosb_576_legacy(masked, gid):
    """Standalone `_select` V4 (`nosb_576` legacy: whole-Rp fallback, serialized P1, 1-bit Rp>32) for A/B."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576,
                         per_tile_fb=False, dbl_p1=False, use_r3_large=False)


def qsa_dec_front_sel_v4_nosb_768_probe(masked, gid):
    """Fallback-OFF probe for `_select` V4 (`nosb_768`): returns `(cand, ok)`."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_768, fallback=False)


def qsa_dec_front_sel_v4_nosb_640_probe(masked, gid):
    """Fallback-OFF probe for `_select` V4 (`nosb_640`): returns `(cand, ok)`."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_640, fallback=False)


def qsa_dec_front_sel_v4_nosb_576_probe(masked, gid):
    """Fallback-OFF probe for `_select` V4 (`nosb_576`): returns `(cand, ok)`."""
    return _sel_v4_entry(masked, gid, use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576, fallback=False)


# ============================================================================================= K_S' V4 (KS-1 + KS-2)
# KS-1: Zero-`nc_matmul` 1-row-per-partition (`rc <= 32`) 3-replica STRIDE=32 Radix-4 threshold over `vs3 [96, 1024]`:
#       eliminates `ones [128, 128]`, all 12 TensorE matmuls, all 71 serial `cnt_j` copies, and all `qp` reassembly
#       (1 sign + 15 Radix-4 rounds aligned on bits 30..23 first -> zero NaN probes + 1 bit-0 round = 17 tsr total!).
# KS-2: Zero-HBM-bounce TensorE-scatter/gather compaction (replaces `gv_h`/`li_h`/`idx_h` and all 64 single-row DMAs
#       with constant 1-bank `S_sc`/`S_ga` matmuls overlapping double-buffered 8-lane `nonzero_with_count`, plus fused
#       2-DMA contiguous `[rc, 513]` & `[rc, 2052]` output writes). Preserves 100% bit-exact ascending slot order!
VAL_SHIFTS_R4 = (29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1)
GID_SHIFTS_R4 = (14, 12, 10, 8, 6, 4, 2, 0)


def _count_emit_v4_chunk(cand, cand_all, pos, gid, groups, vmask, R, r_ch, rc, nprog, pid, *,
                         compact: bool, flat_gid: bool, force_gid: bool):
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    STRIDE = 32
    P3 = 3 * STRIDE
    F_ALL = S * K
    M_p = rc + (rc & 1)  # always even for nc_matmul / nc_transpose (handles odd rc like R=30 -> rc=15!)

    # ---- 1. Load all 1,024 candidates per row onto ONE partition (`vs_0 [rc, 1024]`) + own `vos`/`gos [rc, 512]`
    vs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
    vos = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    gos = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    _dma_q(vs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(0 * R + r_ch) * K), "st")
    _dma_q(vs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(2 * R + r_ch) * K), "sp")
    _dma_q(vos, cand.ap(pattern=[[K, rc], [1, K]], offset=(0 * R + r_ch) * K), "st")
    _dma_q(gos, cand.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "sp")
    if flat_gid:
        # Overlap gid loads behind the 17-round value threshold search (zero `fori_loop`, zero `sendrecv`!)
        gs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        _dma_q(gs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "st")
        _dma_q(gs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(3 * R + r_ch) * K), "sp")

    vs3 = nl.ndarray((P3, F_ALL), dtype=f32, buffer=nl.sbuf)
    prb3 = nl.ndarray((P3, 1), dtype=i32, buffer=nl.sbuf)
    if rc < STRIDE:
        nisa.memset(dst=vs3, value=0.0, engine=vec)
        nisa.memset(dst=prb3, value=0, engine=vec)
    for j in range(3):
        nisa.tensor_copy(dst=vs3[j * STRIDE:j * STRIDE + rc, :], src=vs_0, engine=vec)

    # ---- 2. KS-1: Zero-`nc_matmul` exact 32-bit FP32 threshold (1 sign + 15 Radix-4 + 1 bit-0 = 17 tsr total)
    junk3 = nl.ndarray((P3, F_ALL), dtype=bf16, buffer=nl.sbuf)
    cnt3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
    c_s = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk3[0:rc, :], data=vs_0, op0=nl.greater_equal, operand0=0.0,
                              reduce_op=nl.add, reduce_res=c_s)
    q_sf = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=q_sf, data=c_s, op0=nl.greater_equal, operand0=KSEL, op1=nl.subtract, operand1=1.0,
                       engine=vec)
    q_sign = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q_sign, src=q_sf, engine=vec)

    base_k = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=base_k, value=0, engine=vec)
    d1 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    d2 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    d3 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    dg_i = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    for sh in VAL_SHIFTS_R4:
        for j in (1, 2, 3):
            p0 = (j - 1) * STRIDE
            nisa.scalar_tensor_tensor(dst=prb3[p0:p0 + rc, :], data=base_k, op0=nl.bitwise_or, operand0=j << sh,
                                      op1=nl.bitwise_xor, operand1=q_sign)
        nisa.tensor_scalar_reduce(dst=junk3, data=vs3, op0=nl.greater_equal, operand0=prb3.view(f32),
                                  reduce_op=nl.add, reduce_res=cnt3)
        nisa.tensor_scalar(dst=d1, data=cnt3[0:rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_scalar(dst=d2, data=cnt3[STRIDE:STRIDE + rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_scalar(dst=d3, data=cnt3[2 * STRIDE:2 * STRIDE + rc, :], op0=nl.greater_equal, operand0=KSEL,
                           engine=vec)
        nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=d1, data1=d1, data2=d3, op=nl.add, engine=vec)
        nisa.tensor_copy(dst=dg_i, src=d1, engine=vec)
        nisa.scalar_tensor_tensor(dst=base_k, data=dg_i, op0=nl.left_shift, operand0=sh,
                                  op1=nl.bitwise_or, operand1=base_k)

    # Final bit 0 (single probe on `vs_0`)
    prb0 = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=prb0, data=base_k, op0=nl.bitwise_or, operand0=1,
                              op1=nl.bitwise_xor, operand1=q_sign)
    c0_r = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk3[0:rc, :], data=vs_0, op0=nl.greater_equal, operand0=prb0.view(f32),
                              reduce_op=nl.add, reduce_res=c0_r)
    nisa.tensor_scalar(dst=d1, data=c0_r, op0=nl.greater_equal, operand0=KSEL, engine=vec)
    nisa.tensor_copy(dst=dg_i, src=d1, engine=vec)
    nisa.tensor_tensor(dst=base_k, data1=base_k, data2=dg_i, op=nl.bitwise_or, engine=vec)

    thr_i = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=thr_i, data1=base_k, data2=q_sign, op=nl.bitwise_xor, engine=vec)
    thr = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=thr, data=thr_i.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)

    # ---- 3. Exact `gid` tie-break (zero-`nc_matmul` 8-round Radix-4): straight-line `flat_gid` OR B08-synced 0/1 loop
    c_gt = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk3[0:rc, :], data=vs_0, op0=nl.greater, operand0=thr,
                              reduce_op=nl.add, reduce_res=c_gt)
    need = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=c_gt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=KSEL, engine=vec)
    gs_out = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)

    if flat_gid:
        # Straight-line 8-round Radix-4 `gid` search (reuses `vs3` as `tgm3` -> zero extra SBUF, zero `fori_loop`!)
        tgm_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        eq_on = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tgm_0, data=gs_0, op0=nl.subtract, operand0=GBIG, engine=vec)
        nisa.tensor_scalar(dst=eq_on, data=vs_0, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on, engine=vec)
        nisa.tensor_tensor(dst=tgm_0, data1=tgm_0, data2=eq_on, op=nl.multiply, engine=vec)
        for j in range(3):
            nisa.tensor_copy(dst=vs3[j * STRIDE:j * STRIDE + rc, :], src=tgm_0, engine=vec)
        gsm = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=gsm, value=-GBIG, engine=vec)
        prb_g3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        need3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        lt3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        if rc < STRIDE:
            nisa.memset(dst=prb_g3, value=0.0, engine=vec)
            nisa.memset(dst=need3, value=0.0, engine=vec)
        for j in range(3):
            nisa.tensor_copy(dst=need3[j * STRIDE:j * STRIDE + rc, :], src=need, engine=vec)
        for sh in GID_SHIFTS_R4:
            for j in (1, 2, 3):
                p0 = (j - 1) * STRIDE
                nisa.tensor_scalar(dst=prb_g3[p0:p0 + rc, :], data=gsm, op0=nl.add, operand0=float(j << sh), engine=vec)
            nisa.tensor_scalar_reduce(dst=junk3, data=vs3, op0=nl.less, operand0=prb_g3,
                                      reduce_op=nl.add, reduce_res=cnt3)
            nisa.tensor_tensor(dst=lt3, data1=cnt3, data2=need3, op=nl.less, engine=vec)
            nisa.tensor_copy(dst=d1, src=lt3[0:rc, :], engine=vec)
            nisa.tensor_copy(dst=d2, src=lt3[STRIDE:STRIDE + rc, :], engine=vec)
            nisa.tensor_copy(dst=d3, src=lt3[2 * STRIDE:2 * STRIDE + rc, :], engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d3, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=gsm, data=d1, op0=nl.multiply, operand0=float(1 << sh),
                                      op1=nl.add, operand1=gsm)
        nisa.tensor_scalar(dst=gs_out, data=gsm, op0=nl.add, operand0=GBIG, engine=vec)
    else:
        nisa.memset(dst=gs_out, value=GBIG, engine=vec)
        if force_gid:
            need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=need_tie_i, value=1, engine=vec)
        else:
            c_eq = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=junk3[0:rc, :], data=vs_0, op0=nl.equal, operand0=thr,
                                      reduce_op=nl.add, reduce_res=c_eq)
            row_tie = nl.ndarray((M_p, 1), dtype=f32, buffer=nl.sbuf)
            if M_p > rc:
                nisa.memset(dst=row_tie, value=0.0, engine=vec)
            nisa.tensor_tensor(dst=row_tie[0:rc, :], data1=c_eq, data2=need, op=nl.greater, engine=vec)
            nisa.tensor_tensor(dst=row_tie[0:rc, :], data1=row_tie[0:rc, :], data2=on, op=nl.multiply, engine=vec)
            ps_tie = nl.ndarray((1, M_p), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_tie, data=row_tie, engine=tens)
            tie_row = nl.ndarray((1, M_p), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tie_row, src=ps_tie, engine=vec)
            tie_any = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=tie_any, op=nl.maximum, data=tie_row, axis=1)
            if nprog > 1:
                tie_peer = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.sendrecv(src=tie_any, dst=tie_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
                tie_sync = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tie_sync, data1=tie_any, data2=tie_peer, op=nl.maximum, engine=vec)
                tie_any = tie_sync
            need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=need_tie_i, src=tie_any, engine=vec)
        reg_tie = nisa.register_alloc()
        nisa.register_load(dst=reg_tie, src=need_tie_i)

        # Hoist & zero-init all `body_gid` SBUF buffers outside the 0/1 loop (NCC_IGCA040 safe)
        gs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        tgm_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        eq_on = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        tgm3 = nl.ndarray((P3, F_ALL), dtype=f32, buffer=nl.sbuf)
        gsm = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        prb_g3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        need3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        lt3 = nl.ndarray((P3, 1), dtype=f32, buffer=nl.sbuf)
        dg1 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        dg2 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        dg3 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        for tb in (gs_0, tgm_0, eq_on, tgm3, gsm, prb_g3, need3, lt3, dg1, dg2, dg3):
            nisa.memset(dst=tb, value=0.0, engine=vec)
        for j in range(3):
            nisa.tensor_copy(dst=need3[j * STRIDE:j * STRIDE + rc, :], src=need, engine=vec)

        def body_gid(_):
            # Inside nl.fori_loop, HBM input DMAs must use HWDGE (static dge_mode.none triggers NCC_ISQI001!)
            _dma_q(gs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "aq")
            _dma_q(gs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(3 * R + r_ch) * K), "sp")
            nisa.tensor_scalar(dst=tgm_0, data=gs_0, op0=nl.subtract, operand0=GBIG, engine=vec)
            nisa.tensor_scalar(dst=eq_on, data=vs_0, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on,
                               engine=vec)
            nisa.tensor_tensor(dst=tgm_0, data1=tgm_0, data2=eq_on, op=nl.multiply, engine=vec)
            for j in range(3):
                nisa.tensor_copy(dst=tgm3[j * STRIDE:j * STRIDE + rc, :], src=tgm_0, engine=vec)
            nisa.memset(dst=gsm, value=-GBIG, engine=vec)
            for sh in GID_SHIFTS_R4:
                for j in (1, 2, 3):
                    p0 = (j - 1) * STRIDE
                    nisa.tensor_scalar(dst=prb_g3[p0:p0 + rc, :], data=gsm, op0=nl.add, operand0=float(j << sh),
                                       engine=vec)
                nisa.tensor_scalar_reduce(dst=junk3, data=tgm3, op0=nl.less, operand0=prb_g3,
                                          reduce_op=nl.add, reduce_res=cnt3)
                nisa.tensor_tensor(dst=lt3, data1=cnt3, data2=need3, op=nl.less, engine=vec)
                nisa.tensor_copy(dst=dg1, src=lt3[0:rc, :], engine=vec)
                nisa.tensor_copy(dst=dg2, src=lt3[STRIDE:STRIDE + rc, :], engine=vec)
                nisa.tensor_copy(dst=dg3, src=lt3[2 * STRIDE:2 * STRIDE + rc, :], engine=vec)
                nisa.tensor_tensor(dst=dg1, data1=dg1, data2=dg2, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=dg1, data1=dg1, data2=dg3, op=nl.add, engine=vec)
                nisa.scalar_tensor_tensor(dst=gsm, data=dg1, op0=nl.multiply, operand0=float(1 << sh),
                                          op1=nl.add, operand1=gsm)
            nisa.tensor_scalar(dst=gs_out, data=gsm, op0=nl.add, operand0=GBIG, engine=vec)

        nl.fori_loop(0, reg_tie, body_gid)

    _count_emit_v4_emit_compact(vos, gos, thr, on, gs_out, pos, gid, groups, vmask, r_ch, rc, compact=compact)


def _count_emit_v4_emit_compact(vos, gos, thr, on, gs_out, pos, gid, groups, vmask, r_ch, rc, *, compact: bool):
    """Shared K_S' V4 emission + open group + KS-2 zero-HBM-bounce compaction for any `rc <= 64` (`M_p <= 64`)."""
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec = nisa.engine.vector
    M_p = rc + (rc & 1)

    # ---- 4. Emission directly on contiguous `[rc, 512]` (ZERO `qp` split / ZERO HBM reassembly!)
    le = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=le, data=gos, op0=nl.less_equal, operand0=gs_out, op1=nl.multiply, operand1=on, engine=vec)
    tq = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tq, data=vos, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=le)
    gv = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gv, data=vos, op0=nl.greater, operand0=thr, op1=nl.add, operand1=tq)
    gi = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gi, src=gos, engine=vec)
    li = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=li, data=gi, op0=nl.right_shift, operand0=LOG_8S, op1=nl.left_shift, operand1=3, engine=vec)
    nisa.tensor_scalar(dst=gi, data=gi, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gi, op=nl.bitwise_or, engine=vec)
    gm1 = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gm1, data=gv, op0=nl.multiply, operand0=-1.0, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gm1, op=nl.bitwise_and, engine=vec)

    # ---- 5. Open group `ogl [rc, 1]` & causal tail `tv4 [rc, 4]` (fused into final 2 contiguous output DMAs!)
    p1 = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    _dma_q(p1, pos.ap(pattern=[[1, rc], [1, 1]], offset=r_ch), "st")
    nisa.tensor_scalar(dst=p1, data=p1, op0=nl.add, operand0=1, engine=vec)
    og = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=og, data=p1, op0=nl.right_shift, operand0=2, engine=vec)
    ogl = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ogl, data=og, op0=nl.right_shift, operand0=S.bit_length() - 1, op1=nl.bitwise_and,
                       operand1=-GPB, engine=vec)
    o7 = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o7, data=og, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=ogl, data1=ogl, data2=o7, op=nl.bitwise_or, engine=vec)
    ow = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ow, data=og, op0=nl.right_shift, operand0=3, op1=nl.bitwise_and, operand1=S - 1, engine=vec)
    nisa.tensor_scalar(dst=ow, data=ow, op0=nl.left_shift, operand0=3, engine=vec)
    owf = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=owf, src=ow, engine=vec)
    s8 = _bcast_s8_q(gid, rc, "st")
    nisa.tensor_tensor(dst=owf, data1=owf, data2=s8, op=nl.equal, engine=vec)
    nisa.tensor_scalar(dst=p1, data=p1, op0=nl.bitwise_and, operand0=3, engine=vec)
    tl = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tl, src=p1, engine=vec)
    nisa.tensor_tensor(dst=tl, data1=tl, data2=owf, op=nl.multiply, engine=vec)
    t4i = nl.ndarray((rc, 4), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=t4i, pattern=[[1, 4]], offset=0, channel_multiplier=0)
    t4 = nl.ndarray((rc, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t4, src=t4i, engine=vec)
    tv4 = nl.ndarray((rc, 4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tv4, data=t4, op0=nl.less, operand0=tl, engine=vec)

    if not compact:
        grp_out = nl.ndarray((rc, K + 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=grp_out[:, 0:K], src=li, engine=vec)
        nisa.tensor_copy(dst=grp_out[:, K:K + 1], src=ogl, engine=vec)
        vm_512 = nl.ndarray((rc, 4 * K), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vm_512.reshape((rc, K, 4)), src=gv.expand_dim(2).broadcast(2, 4), engine=vec)
        vm_out = nl.ndarray((rc, (K + 1) * 4), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vm_out[:, 0:4 * K], src=vm_512, engine=vec)
        nisa.tensor_copy(dst=vm_out[:, 4 * K:(K + 1) * 4], src=tv4, engine=vec)
        _dma_q(groups[r_ch:r_ch + rc, :], grp_out, "st")
        _dma_q(vmask[r_ch:r_ch + rc, :], vm_out, "sp")
        return

    # ---- 6. KS-2: Zero-HBM-bounce TensorE-scatter/gather compaction (ZERO `gv_h`/`li_h`/`idx_h`, ZERO 64 DMAs!)
    gv_bf = nl.ndarray((M_p, K), dtype=bf16, buffer=nl.sbuf)
    if M_p > rc:
        nisa.memset(dst=gv_bf, value=0.0, engine=vec)
    nisa.tensor_copy(dst=gv_bf[0:rc, :], src=gv, engine=vec)

    # Constant 0/1 scatter S_sc[bi] [M_p, 128] & gather S_ga[bi] [128, M_p] from ONE iota each (< 0.5 us!)
    d_sc_i = nl.ndarray((M_p, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=d_sc_i, pattern=[[1, PMAX]], offset=0, channel_multiplier=-16)      # q - 16 * r
    d_sc = nl.ndarray((M_p, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=d_sc, src=d_sc_i, engine=vec)
    d_ga_i = nl.ndarray((PMAX, M_p), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=d_ga_i, pattern=[[-16, M_p]], offset=0, channel_multiplier=1)      # p - 16 * c
    d_ga = nl.ndarray((PMAX, M_p), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=d_ga, src=d_ga_i, engine=vec)

    batches = [(rb0, min(8, rc - rb0)) for rb0 in range(0, rc, 8)]
    s_sc = []
    s_ga = []
    for rb0, _ in batches:
        sc_m = nl.ndarray((M_p, PMAX), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sc_m, data=d_sc, op0=nl.equal, operand0=float(-16 * rb0), engine=vec)
        s_sc.append(sc_m)
        ga_m = nl.ndarray((PMAX, M_p), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ga_m, data=d_ga, op0=nl.equal, operand0=float(-16 * rb0), engine=vec)
        s_ga.append(ga_m)

    gv_16 = [nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf) for _ in range(min(2, len(batches)))]
    idx_cnt = [nl.ndarray((PMAX, K + 1), dtype=i32, buffer=nl.sbuf) for _ in range(min(2, len(batches)))]
    lo_i = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    hi_i = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
    lo_b = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
    hi_b = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
    cnt_col = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=cnt_col, value=0, engine=vec)
    cnt_lo_i = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
    cnt_hi_i = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
    cnt_lo_b = nl.ndarray((PMAX, 2), dtype=bf16, buffer=nl.sbuf)
    cnt_hi_b = nl.ndarray((PMAX, 2), dtype=bf16, buffer=nl.sbuf)

    # 4 offset-0 PSUM accumulation banks (B04-safe, statically unrolled Python loop -> zero NCC_IBIR092)
    ps_lo = nl.ndarray((M_p, K), dtype=f32, buffer=nl.psum)
    ps_hi = nl.ndarray((M_p, K), dtype=f32, buffer=nl.psum)
    ps_c_lo = nl.ndarray((M_p, 2), dtype=f32, buffer=nl.psum)
    ps_c_hi = nl.ndarray((M_p, 2), dtype=f32, buffer=nl.psum)

    def _scatter_gv(bi):
        ps_g = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.psum)  # bank 4 (5/8 total), evicted immediately
        nisa.nc_matmul(dst=ps_g, stationary=s_sc[bi], moving=gv_bf, accumulate=False)
        nisa.tensor_copy(dst=gv_16[bi % len(gv_16)], src=ps_g, engine=vec)

    _scatter_gv(0)
    for bi in range(len(batches)):
        if bi + 1 < len(batches):
            _scatter_gv(bi + 1)
        sl = bi % len(gv_16)
        nisa.memset(dst=idx_cnt[sl], value=0, engine=vec)
        nisa.nonzero_with_count(dst=idx_cnt[sl], src=gv_16[sl], index_offset=0, padding_val=0)
        # Split 10-bit indices [0..511] and count [0..512] into two bf16-exact bytes -> accumulate into PSUM
        nisa.tensor_scalar(dst=lo_i, data=idx_cnt[sl][:, 0:K], op0=nl.bitwise_and, operand0=255, engine=vec)
        nisa.tensor_scalar(dst=hi_i, data=idx_cnt[sl][:, 0:K], op0=nl.right_shift, operand0=8, engine=vec)
        nisa.tensor_copy(dst=lo_b, src=lo_i, engine=vec)
        nisa.tensor_copy(dst=hi_b, src=hi_i, engine=vec)
        nisa.tensor_copy(dst=cnt_col[:, 0:1], src=idx_cnt[sl][:, K:K + 1], engine=vec)
        nisa.tensor_scalar(dst=cnt_lo_i, data=cnt_col, op0=nl.bitwise_and, operand0=255, engine=vec)
        nisa.tensor_scalar(dst=cnt_hi_i, data=cnt_col, op0=nl.right_shift, operand0=8, engine=vec)
        nisa.tensor_copy(dst=cnt_lo_b, src=cnt_lo_i, engine=vec)
        nisa.tensor_copy(dst=cnt_hi_b, src=cnt_hi_i, engine=vec)
        acc_f = bi > 0
        nisa.nc_matmul(dst=ps_lo, stationary=s_ga[bi], moving=lo_b, accumulate=acc_f)
        nisa.nc_matmul(dst=ps_hi, stationary=s_ga[bi], moving=hi_b, accumulate=acc_f)
        nisa.nc_matmul(dst=ps_c_lo, stationary=s_ga[bi], moving=cnt_lo_b, accumulate=acc_f)
        nisa.nc_matmul(dst=ps_c_hi, stationary=s_ga[bi], moving=cnt_hi_b, accumulate=acc_f)

    idx_lo_i = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    idx_hi_i = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_lo_i, src=ps_lo[0:rc, :], engine=vec)
    nisa.tensor_copy(dst=idx_hi_i, src=ps_hi[0:rc, :], engine=vec)
    idx_512 = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=idx_512, data=idx_hi_i, op0=nl.left_shift, operand0=8,
                              op1=nl.bitwise_or, operand1=idx_lo_i)
    c_lo_s = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    c_hi_s = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c_lo_s, src=ps_c_lo[0:rc, 0:1], engine=vec)
    nisa.tensor_copy(dst=c_hi_s, src=ps_c_hi[0:rc, 0:1], engine=vec)
    cnt_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=cnt_f, data=c_hi_s, op0=nl.multiply, operand0=256.0, op1=nl.add, operand1=c_lo_s)

    li_c = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=li_c, data=li, indices=idx_512.view(u32))
    slot_i32 = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=slot_i32, pattern=[[1, K]], offset=0, channel_multiplier=0)
    slot_i = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slot_i, src=slot_i32, engine=vec)
    gv_c = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gv_c, data=slot_i, op0=nl.less, operand0=cnt_f, engine=vec)
    gm1_c = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gm1_c, data=gv_c, op0=nl.multiply, operand0=-1.0, engine=vec)
    li_out = nl.ndarray((rc, K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=li_out, data1=li_c, data2=gm1_c, op=nl.bitwise_and, engine=vec)
    grp_out = nl.ndarray((rc, K + 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=grp_out[:, 0:K], src=li_out, engine=vec)
    nisa.tensor_copy(dst=grp_out[:, K:K + 1], src=ogl, engine=vec)
    vm_512 = nl.ndarray((rc, 4 * K), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vm_512.reshape((rc, K, 4)), src=gv_c.expand_dim(2).broadcast(2, 4), engine=vec)
    vm_out = nl.ndarray((rc, (K + 1) * 4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vm_out[:, 0:4 * K], src=vm_512, engine=vec)
    nisa.tensor_copy(dst=vm_out[:, 4 * K:(K + 1) * 4], src=tv4, engine=vec)
    _dma_q(groups[r_ch:r_ch + rc, :], grp_out, "st")
    _dma_q(vmask[r_ch:r_ch + rc, :], vm_out, "sp")


def _count_emit_v4_chunk_r3(cand, cand_all, pos, gid, groups, vmask, R, r_ch, rc, nprog, pid, *,
                            compact: bool, flat_gid: bool, force_gid: bool):
    """Single-pass K_S' V4 for `32 < rc <= 64` (`R in {72, 80, 96, 120, 128}`): 2-replica `STRIDE=64` Radix-3
    value threshold (`1 sign + 6 exp + 15 mant = 22 tsr` total, ZERO `nc_matmul`, ZERO NaN probes!) + single
    B08-synced 0/1 `body_gid` reusing `vs2` (ZERO `tgm2`, ZERO SBUF spills!) + shared KS-2 zero-HBM compaction."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    STRIDE2 = 64
    P2 = 2 * STRIDE2
    F_ALL = S * K
    M_p = rc + (rc & 1)

    # ---- 1. Load all 1,024 candidates per row (`vs_0 [rc, 1024]`) + own `vos`/`gos [rc, 512]`
    vs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
    vos = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    gos = nl.ndarray((rc, K), dtype=f32, buffer=nl.sbuf)
    _dma_q(vs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(0 * R + r_ch) * K), "st")
    _dma_q(vs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(2 * R + r_ch) * K), "sp")
    _dma_q(vos, cand.ap(pattern=[[K, rc], [1, K]], offset=(0 * R + r_ch) * K), "st")
    _dma_q(gos, cand.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "sp")
    if flat_gid:
        gs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        _dma_q(gs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "st")
        _dma_q(gs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(3 * R + r_ch) * K), "sp")

    vs2 = nl.ndarray((P2, F_ALL), dtype=f32, buffer=nl.sbuf)
    prb2 = nl.ndarray((P2, 1), dtype=i32, buffer=nl.sbuf)
    if rc < STRIDE2:
        nisa.memset(dst=vs2, value=0.0, engine=vec)
        nisa.memset(dst=prb2, value=0, engine=vec)
    for j in range(2):
        nisa.tensor_copy(dst=vs2[j * STRIDE2:j * STRIDE2 + rc, :], src=vs_0, engine=vec)

    # ---- 2. Exact 32-bit FP32 threshold via 1 sign + 6 Radix-3 exponent + 15 Radix-3 mantissa = 22 tsr total
    junk2 = nl.ndarray((P2, F_ALL), dtype=bf16, buffer=nl.sbuf)
    cnt2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
    c_s = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk2[0:rc, :], data=vs_0, op0=nl.greater_equal, operand0=0.0,
                              reduce_op=nl.add, reduce_res=c_s)
    q_sf = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=q_sf, data=c_s, op0=nl.greater_equal, operand0=KSEL, op1=nl.subtract, operand1=1.0,
                       engine=vec)
    q_sign = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q_sign, src=q_sf, engine=vec)

    d1 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    d2 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    ep_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    ep_i = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)

    # 2a. Exponent [30:23] in [0..255]: every probe p_j >= 1, mantissa == 0 -> NEVER NaN on any finite FP32!
    exp_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=exp_f, value=0.0, engine=vec)
    for step in R3_STEPS_EXP:
        for j in (1, 2):
            p0 = (j - 1) * STRIDE2
            nisa.tensor_scalar(dst=ep_f, data=exp_f, op0=nl.add, operand0=float(j * step),
                               op1=nl.minimum, operand1=255.0, engine=vec)
            nisa.tensor_copy(dst=ep_i, src=ep_f, engine=vec)
            nisa.tensor_scalar(dst=ep_i, data=ep_i, op0=nl.left_shift, operand0=23, engine=vec)
            nisa.tensor_tensor(dst=prb2[p0:p0 + rc, :], data1=ep_i, data2=q_sign, op=nl.bitwise_xor, engine=vec)
        nisa.tensor_scalar_reduce(dst=junk2, data=vs2, op0=nl.greater_equal, operand0=prb2.view(f32),
                                  reduce_op=nl.add, reduce_res=cnt2)
        nisa.tensor_scalar(dst=d1, data=cnt2[0:rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_scalar(dst=d2, data=cnt2[STRIDE2:STRIDE2 + rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
        nisa.scalar_tensor_tensor(dst=exp_f, data=d1, op0=nl.multiply, operand0=float(step), op1=nl.add, operand1=exp_f)
        nisa.tensor_scalar(dst=exp_f, data=exp_f, op0=nl.minimum, operand0=255.0, engine=vec)

    exp_xor = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ep_i, src=exp_f, engine=vec)
    nisa.tensor_scalar(dst=ep_i, data=ep_i, op0=nl.left_shift, operand0=23, engine=vec)
    nisa.tensor_tensor(dst=exp_xor, data1=ep_i, data2=q_sign, op=nl.bitwise_xor, engine=vec)

    # 2b. Mantissa [22:0] in [0..8388607]: (exp_sh | m) ^ q_sign == (exp_sh ^ q_sign) ^ m (disjoint bitfields!)
    mant_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mant_f, value=0.0, engine=vec)
    MANT_MAX = float((1 << 23) - 1)
    for step in R3_STEPS_MANT:
        for j in (1, 2):
            p0 = (j - 1) * STRIDE2
            nisa.tensor_scalar(dst=ep_f, data=mant_f, op0=nl.add, operand0=float(j * step),
                               op1=nl.minimum, operand1=MANT_MAX, engine=vec)
            nisa.tensor_copy(dst=ep_i, src=ep_f, engine=vec)
            nisa.tensor_tensor(dst=prb2[p0:p0 + rc, :], data1=ep_i, data2=exp_xor, op=nl.bitwise_xor, engine=vec)
        nisa.tensor_scalar_reduce(dst=junk2, data=vs2, op0=nl.greater_equal, operand0=prb2.view(f32),
                                  reduce_op=nl.add, reduce_res=cnt2)
        nisa.tensor_scalar(dst=d1, data=cnt2[0:rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_scalar(dst=d2, data=cnt2[STRIDE2:STRIDE2 + rc, :], op0=nl.greater_equal, operand0=KSEL, engine=vec)
        nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
        nisa.scalar_tensor_tensor(dst=mant_f, data=d1, op0=nl.multiply, operand0=float(step),
                                  op1=nl.add, operand1=mant_f)
        nisa.tensor_scalar(dst=mant_f, data=mant_f, op0=nl.minimum, operand0=MANT_MAX, engine=vec)

    thr_i = nl.ndarray((rc, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ep_i, src=mant_f, engine=vec)
    nisa.tensor_tensor(dst=thr_i, data1=ep_i, data2=exp_xor, op=nl.bitwise_xor, engine=vec)
    thr = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=thr, data=thr_i.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)

    # ---- 3. Exact `gid` tie-break (11-round Radix-3, reusing `vs2` -> ZERO extra `tgm2` SBUF!)
    c_gt = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk2[0:rc, :], data=vs_0, op0=nl.greater, operand0=thr,
                              reduce_op=nl.add, reduce_res=c_gt)
    need = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=need, data=c_gt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=KSEL, engine=vec)
    gs_out = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
    GID_MAX = 65535.0

    if flat_gid:
        tgm_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        eq_on = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tgm_0, data=gs_0, op0=nl.subtract, operand0=GBIG, engine=vec)
        nisa.tensor_scalar(dst=eq_on, data=vs_0, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on, engine=vec)
        nisa.tensor_tensor(dst=tgm_0, data1=tgm_0, data2=eq_on, op=nl.multiply, engine=vec)
        for j in range(2):
            nisa.tensor_copy(dst=vs2[j * STRIDE2:j * STRIDE2 + rc, :], src=tgm_0, engine=vec)
        gsm_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=gsm_f, value=0.0, engine=vec)
        pg_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        prb_g2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        need2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        lt2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        if rc < STRIDE2:
            nisa.memset(dst=prb_g2, value=0.0, engine=vec)
            nisa.memset(dst=need2, value=0.0, engine=vec)
        for j in range(2):
            nisa.tensor_copy(dst=need2[j * STRIDE2:j * STRIDE2 + rc, :], src=need, engine=vec)
        for step in R3_STEPS_16:
            for j in (1, 2):
                p0 = (j - 1) * STRIDE2
                nisa.tensor_scalar(dst=pg_f, data=gsm_f, op0=nl.add, operand0=float(j * step),
                                   op1=nl.minimum, operand1=GID_MAX, engine=vec)
                nisa.tensor_scalar(dst=prb_g2[p0:p0 + rc, :], data=pg_f, op0=nl.subtract, operand0=GBIG, engine=vec)
            nisa.tensor_scalar_reduce(dst=junk2, data=vs2, op0=nl.less, operand0=prb_g2,
                                      reduce_op=nl.add, reduce_res=cnt2)
            nisa.tensor_tensor(dst=lt2, data1=cnt2, data2=need2, op=nl.less, engine=vec)
            nisa.tensor_copy(dst=d1, src=lt2[0:rc, :], engine=vec)
            nisa.tensor_copy(dst=d2, src=lt2[STRIDE2:STRIDE2 + rc, :], engine=vec)
            nisa.tensor_tensor(dst=d1, data1=d1, data2=d2, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=gsm_f, data=d1, op0=nl.multiply, operand0=float(step),
                                      op1=nl.add, operand1=gsm_f)
            nisa.tensor_scalar(dst=gsm_f, data=gsm_f, op0=nl.minimum, operand0=GID_MAX, engine=vec)
        nisa.tensor_copy(dst=gs_out, src=gsm_f, engine=vec)
    else:
        nisa.memset(dst=gs_out, value=GBIG, engine=vec)
        if force_gid:
            need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=need_tie_i, value=1, engine=vec)
        else:
            c_eq = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=junk2[0:rc, :], data=vs_0, op0=nl.equal, operand0=thr,
                                      reduce_op=nl.add, reduce_res=c_eq)
            row_tie = nl.ndarray((M_p, 1), dtype=f32, buffer=nl.sbuf)
            if M_p > rc:
                nisa.memset(dst=row_tie, value=0.0, engine=vec)
            nisa.tensor_tensor(dst=row_tie[0:rc, :], data1=c_eq, data2=need, op=nl.greater, engine=vec)
            nisa.tensor_tensor(dst=row_tie[0:rc, :], data1=row_tie[0:rc, :], data2=on, op=nl.multiply, engine=vec)
            ps_tie = nl.ndarray((1, M_p), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_tie, data=row_tie, engine=tens)
            tie_row = nl.ndarray((1, M_p), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tie_row, src=ps_tie, engine=vec)
            tie_any = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=tie_any, op=nl.maximum, data=tie_row, axis=1)
            if nprog > 1:
                tie_peer = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.sendrecv(src=tie_any, dst=tie_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
                tie_sync = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tie_sync, data1=tie_any, data2=tie_peer, op=nl.maximum, engine=vec)
                tie_any = tie_sync
            need_tie_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=need_tie_i, src=tie_any, engine=vec)
        reg_tie = nisa.register_alloc()
        nisa.register_load(dst=reg_tie, src=need_tie_i)

        # Hoist & zero-init `body_gid` SBUF buffers (reuses `vs2` directly -> ZERO `tgm2`, NCC_IGCA040 safe!)
        gs_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        tgm_0 = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        eq_on = nl.ndarray((rc, F_ALL), dtype=f32, buffer=nl.sbuf)
        gsm_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        pg_f = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        prb_g2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        need2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        lt2 = nl.ndarray((P2, 1), dtype=f32, buffer=nl.sbuf)
        dg1 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        dg2 = nl.ndarray((rc, 1), dtype=f32, buffer=nl.sbuf)
        for tb in (gs_0, tgm_0, eq_on, gsm_f, pg_f, prb_g2, need2, lt2, dg1, dg2):
            nisa.memset(dst=tb, value=0.0, engine=vec)
        for j in range(2):
            nisa.tensor_copy(dst=need2[j * STRIDE2:j * STRIDE2 + rc, :], src=need, engine=vec)

        def body_gid(_):
            # Inside nl.fori_loop, HBM input DMAs must use HWDGE (static dge_mode.none triggers NCC_ISQI001!)
            _dma_q(gs_0[:, 0:K], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(1 * R + r_ch) * K), "aq")
            _dma_q(gs_0[:, K:F_ALL], cand_all.ap(pattern=[[K, rc], [1, K]], offset=(3 * R + r_ch) * K), "sp")
            nisa.tensor_scalar(dst=tgm_0, data=gs_0, op0=nl.subtract, operand0=GBIG, engine=vec)
            nisa.tensor_scalar(dst=eq_on, data=vs_0, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on,
                               engine=vec)
            nisa.tensor_tensor(dst=tgm_0, data1=tgm_0, data2=eq_on, op=nl.multiply, engine=vec)
            for j in range(2):
                nisa.tensor_copy(dst=vs2[j * STRIDE2:j * STRIDE2 + rc, :], src=tgm_0, engine=vec)
            nisa.memset(dst=gsm_f, value=0.0, engine=vec)
            for step in R3_STEPS_16:
                for j in (1, 2):
                    p0 = (j - 1) * STRIDE2
                    nisa.tensor_scalar(dst=pg_f, data=gsm_f, op0=nl.add, operand0=float(j * step),
                                       op1=nl.minimum, operand1=GID_MAX, engine=vec)
                    nisa.tensor_scalar(dst=prb_g2[p0:p0 + rc, :], data=pg_f, op0=nl.subtract, operand0=GBIG,
                                       engine=vec)
                nisa.tensor_scalar_reduce(dst=junk2, data=vs2, op0=nl.less, operand0=prb_g2,
                                          reduce_op=nl.add, reduce_res=cnt2)
                nisa.tensor_tensor(dst=lt2, data1=cnt2, data2=need2, op=nl.less, engine=vec)
                nisa.tensor_copy(dst=dg1, src=lt2[0:rc, :], engine=vec)
                nisa.tensor_copy(dst=dg2, src=lt2[STRIDE2:STRIDE2 + rc, :], engine=vec)
                nisa.tensor_tensor(dst=dg1, data1=dg1, data2=dg2, op=nl.add, engine=vec)
                nisa.scalar_tensor_tensor(dst=gsm_f, data=dg1, op0=nl.multiply, operand0=float(step),
                                          op1=nl.add, operand1=gsm_f)
                nisa.tensor_scalar(dst=gsm_f, data=gsm_f, op0=nl.minimum, operand0=GID_MAX, engine=vec)
            nisa.tensor_copy(dst=gs_out, src=gsm_f, engine=vec)

        nl.fori_loop(0, reg_tie, body_gid)

    _count_emit_v4_emit_compact(vos, gos, thr, on, gs_out, pos, gid, groups, vmask, r_ch, rc, compact=compact)


def _count_emit_v4_entry(cand, cand_all, pos, gid, *, compact: bool, flat_gid: bool = False, force_gid: bool = False):
    _, R, Kc = cand.shape
    nprog, pid = _prog()
    kernel_assert(Kc == K and tuple(cand_all.shape) == (2 * S, R, K) and tuple(pos.shape) == (R,),
                  f"qsa_dec_count_emit_v4: cand {tuple(cand.shape)}, cand_all {tuple(cand_all.shape)}, pos "
                  f"{tuple(pos.shape)}")
    kernel_assert(R % nprog == 0, f"qsa_dec_count_emit_v4: {R} rows over {nprog} programs")
    RP = R // nprog
    r_prog = pid * RP
    groups = nl.ndarray((R, K + 1), dtype=nl.int32, buffer=nl.shared_hbm)
    vmask = nl.ndarray((R, (K + 1) * 4), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    STRIDE = 32
    STRIDE2 = 64
    if RP <= STRIDE:
        _count_emit_v4_chunk(cand, cand_all, pos, gid, groups, vmask, R, r_prog, RP, nprog, pid,
                             compact=compact, flat_gid=flat_gid, force_gid=force_gid)
    elif RP <= STRIDE2:
        _count_emit_v4_chunk_r3(cand, cand_all, pos, gid, groups, vmask, R, r_prog, RP, nprog, pid,
                                compact=compact, flat_gid=flat_gid, force_gid=force_gid)
    else:
        n_ch = (RP + STRIDE2 - 1) // STRIDE2
        rc0 = (RP + n_ch - 1) // n_ch
        for c0 in range(0, RP, rc0):
            rc = min(rc0, RP - c0)
            fn_c = _count_emit_v4_chunk if rc <= STRIDE else _count_emit_v4_chunk_r3
            fn_c(cand, cand_all, pos, gid, groups, vmask, R, r_prog + c0, rc, nprog, pid,
                 compact=compact, flat_gid=flat_gid, force_gid=force_gid)
    return groups, vmask


# Distinct top-level K_S' V4 entry points (B03-safe unique qualname & entry source)
def qsa_dec_count_emit_v4_fori(cand, cand_all, pos, gid):
    """K_S' V4 (compacted, KS-1 + KS-2, B08-synced 0/1 `body_gid`)."""
    return _count_emit_v4_entry(cand, cand_all, pos, gid, compact=True, flat_gid=False, force_gid=False)


def qsa_dec_count_emit_v4_flat(cand, cand_all, pos, gid):
    """K_S' V4 (compacted, KS-1 + KS-2, straight-line `gid`, ZERO `fori_loop` / ZERO `sendrecv`)."""
    return _count_emit_v4_entry(cand, cand_all, pos, gid, compact=True, flat_gid=True, force_gid=False)


def qsa_dec_count_emit_v4_fori_force_gid(cand, cand_all, pos, gid):
    """K_S' V4 ablation forcing `reg_tie = 1` on the 0/1 `body_gid` path."""
    return _count_emit_v4_entry(cand, cand_all, pos, gid, compact=True, flat_gid=False, force_gid=True)


def qsa_dec_count_emit_v4_uncomp_fori(cand, cand_all, pos, gid):
    """K_S V4 uncompacted (KS-1 only, 0/1 `body_gid`) for isolating KS-1 vs KS-2."""
    return _count_emit_v4_entry(cand, cand_all, pos, gid, compact=False, flat_gid=False, force_gid=False)


def qsa_dec_count_emit_v4_uncomp_flat(cand, cand_all, pos, gid):
    """K_S V4 uncompacted (KS-1 only, straight-line `gid`) for isolating `fori_loop` cost."""
    return _count_emit_v4_entry(cand, cand_all, pos, gid, compact=False, flat_gid=True, force_gid=False)


KF_ENTRIES = {5: qsa_dec_front_l5, 4: qsa_dec_front_l4, 3: qsa_dec_front_l3, 1: qsa_dec_front_l1}
KF_DBG_ENTRIES = {5: qsa_dec_front_l5_dbg, 4: qsa_dec_front_l4_dbg, 3: qsa_dec_front_l3_dbg, 1: qsa_dec_front_l1_dbg}
