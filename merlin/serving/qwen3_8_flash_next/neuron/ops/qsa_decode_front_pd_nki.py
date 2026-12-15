"""Plan 58: PD_DECODE_8C's sharded QSA decode front selection (kv_shards 2) as two NKI kernels, K_F and K_S, in place
of today's three launches (`qsa_decode_scores`, the radix select `qsa_topk512v`, the counting threshold) and their
~35 XLA glue ops (`qsa_sharded.decode_masked_nki` + `select_masked4`). Plain functions: `qsa_decode_front_pd` applies
`nki.jit` and launches every entry on the LNC2 grid (`[2]`). The groups and token flags they emit are bit for bit
today's, ties included: every value goes through the same instructions in the same order.

K_F `qsa_dec_front_l{3,1}(q_idx, comp, lbt, gid, pos)` -> cand [2, R, 512] fp32: plane 0 the values, plane 1 the gids
    (fp32) of the rank's exact local top-512 of each row, in the radix kernel's slot order (`qsa_topk512v`'s ids and
    values; gid = id + (S - 1)(id & -8) + 8 s, `select_masked4`'s formula), ready for the "kv" all-gather.
      q_idx [R, 4, 128] bf16    the rows' indexer queries
      comp  [NBLK, 8, 128] bf16 the rank's compressed-key pool as the cache holds it (viewed [NBLK, 1024])
      lbt   [R, NLB] int32      local block tables (NLB = C / 64, a multiple of 128), clamped into the pool here
      gid   [>= 8 NLB] fp32     the rank's resident gid table (`qsa_sharded.gid_table`); its first 8 NLB entries are
                                the local groups' gids and gid[0] = 8 s gives the shard
      pos   [R] int32           the rows' positions
    L rows per sequence (static, the entry): rows L b .. L b + L - 1 share sequence b's block table (verify / MTP
    pass 1: L = 3; MTP pass 2: L = 1); the kernel reads the table of row L b only. Program p owns sequences
    [p R / (2L), (p + 1) R / (2L)): equal static trip counts on both LNC programs, no dynamic loop.
    1. scores, sequence-shared (`qsa_decode_scores`' per-element math): per (sequence, 128-block chunk) one SWDGE
       gather of 128 block rows, 8 bit-exact TensorE transposes into one PSUM bank, 8 single-pass score matmuls with
       the stationary comp^T [128 d, 128 blocks] and the moving q^T of the sequence's L rows x 4 heads (12 columns
       at L = 3; today 4 per row); PSUM evicted per group of 4 chunks ([128, 32 x 12] fp32: one bank, so any NLB
       runs in one launch); epilogue on VectorE in today's op order (max 0, sum of the 4 heads, x 1 / sqrt(128),
       - gid 1e-30, x visible, + (visible - 1) 1e30); visibility (p + 1) >> 2 computed here.
    2. the masked values go to a per-program private HBM scratch [rows, NL] in `qsa_decode_scores`' output layout
       and are read back in the radix layout A (row r on partitions 16 r .. 16 r + 15); the write -> read order is
       the compiler-tracked dependency of plan 20's K_A scratch (device-served).
    3. exact local top-512, `qsa_decode_select_nki._radix`'s algorithm unchanged on today's layout A tiles (8 rows;
       the program's rows 8.. in a second tile and rows 16.. (B12 / B16 verify: 18 / 24 rows per program) in a
       third, no padded rows), the 32 threshold rounds of the tiles interleaved (count A, count B, update A, count
       A', update B, count B', ...: each tile's TensorE row-total round trip runs behind the other tiles' VectorE
       compare-and-count passes); then today's mask, GpSimd `nisa.topk` compaction and `_values` (imported).
    4. pack: gids by int32 math -> fp32 (exact), values and gids to cand.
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
`qsa_dec_front_l{3,1}_dbg` also return the masked values [R, NL] (the self-test's P1 check against
`qsa_decode_scores`).

Device-safety forms (qsa_sharded_decode_nki's): runtime offsets only on HBM sources (indirect_dim 0, one row per
partition), offset tiles are dedicated int32 SBUF tensors written by tensor_copy, block ids clamped in SBUF, every DMA
at oob_mode error, no dma_transpose, no runtime-offset write; single-pass matmuls and transposes in whole-bank PSUM
tiles; bit ops write their source's dtype; no GpSimd broadcast tensor_tensor (rule D2: GpSimd runs only today's
`nisa.topk` and `nc_n_gather`).
"""

import math

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .qsa_decode_select_nki import PPR, RT, _values, _values_consts
from .qsa_sharded_decode_nki import BLK_W, GPB, IDX_DIM, IDX_HEADS, NEG, RING, SCALE, TIE_EPS

PMAX = 128
K = 512                  # qsa_sharded.K_SEL
KC = K // PPR            # 32: ids per partition of a layout-A row
S = 2                    # kv shards (PD_DECODE_8C)
LOG_8S = 4               # log2(8 S): local id = ((gid >> 4) << 3) | (gid & 7)
CB = 4                   # 128-block chunks per PSUM bank group of the scores ([128, 32, 12] fp32 <= 512)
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
    nisa.dma_copy(dst=s8, src=gid.ap(pattern=[[0, P], [1, 1]], offset=0))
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
    cb = min(CB, NC)
    nbg = NC // cb
    GW = cb * GPB                   # groups per partition of one bank group
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    comp_rows = comp.reshape((NR, BLK_W))

    # block ids [p, s, c] = lbt[r0 + L s, p NC + c], clamped into the pool (int32, exact)
    lb_sb = nl.ndarray((PMAX, Sp, NC), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lb_sb, src=lbt.ap(pattern=[[NC, PMAX], [L * NLB, Sp], [1, NC]], offset=r0 * NLB))
    nisa.tensor_scalar(dst=lb_sb, data=lb_sb, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1,
                       engine=vec)
    gid_sb = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_sb, src=gid.ap(pattern=[[NTG, PMAX], [1, NTG]], offset=0))
    tie = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie, data=gid_sb, op0=nl.multiply, operand0=TIE_EPS, engine=vec)
    # og [p, r] = (pos + 1) >> 2 of each row on every partition (stride-0 read; int32 shift, exact fp32 copy)
    pos_sb = nl.ndarray((PMAX, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_sb, src=pos.ap(pattern=[[0, PMAX], [1, Rp]], offset=r0))
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.add, operand0=1, engine=vec)
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.right_shift, operand0=2, engine=vec)
    og_sb = nl.ndarray((PMAX, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=og_sb, src=pos_sb, engine=vec)

    # q^T [128 d, (row, head)] (bit-exact TensorE transpose)
    qs = nl.ndarray((PMAX, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qs[0:NQ, :], src=q_idx.ap(pattern=[[IDX_DIM, NQ], [1, IDX_DIM]], offset=r0 * IDX_HEADS * IDX_DIM))
    pq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=pq[:, 0:NQ], data=qs[0:NQ, :], engine=tens)
    qT = nl.ndarray((PMAX, NQ), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT, src=pq[:, 0:NQ], engine=vec)

    items = [(s, c) for s in range(Sp) for c in range(NC)]
    n_items = len(items)
    nring = min(RING, n_items)
    bufs = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(nring)]
    kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(KT_BUFS)]
    state = {}

    def gather(k):
        s, c = items[k]
        vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vi, src=lb_sb[:, s, c:c + 1])
        nisa.dma_copy(dst=bufs[k % nring],
                      src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0, vector_offset=vi,
                                       indirect_dim=0))

    def transposes(k):
        src, dst = bufs[k % nring], kT[k % KT_BUFS]
        pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)    # 8 transposes: one PSUM bank
        for j in range(GPB):
            nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
        nisa.tensor_copy(dst=dst, src=pt, engine=act if k % 4 != 3 else vec)  # 3 of 4 on ScalarE (VectorE: epilogue)
        if k + nring < n_items:
            gather(k + nring)  # the buffer is free once its transposes are issued (WAR tracked by the compiler)

    def seq_masks(s):
        """vis [p, l, t] = 1.0 iff gid < og (row L s + l), negm = (vis - 1) 1e30 (`qsa_decode_scores`' ops)."""
        vis = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=vis, data1=gid_sb.expand_dim(1).broadcast(1, L),
                           data2=og_sb[:, s * L:(s + 1) * L].expand_dim(2).broadcast(2, NTG), op=nl.less, engine=vec)
        negm = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=vis, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG,
                           engine=vec)
        M = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
        state["seq"] = (vis, negm, M)

    def epilogue(s, g, ps):
        """Bank group g of sequence s: today's per-element op sequence on the L rows' [128, GW, 4]."""
        vis, negm, M = state["seq"]
        t0 = g * GW
        r = nl.ndarray((PMAX, GW * ncol), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r, data=ps.reshape((PMAX, GW * ncol)), op0=nl.maximum, operand0=0.0, engine=vec)
        sm = nl.ndarray((PMAX, GW * L), dtype=f32, buffer=nl.sbuf)             # [t, l]: sum over the 4 heads
        nisa.tensor_reduce(dst=sm, op=nl.add, data=r.reshape((PMAX, GW * L, IDX_HEADS)), axis=2)
        x = nl.ndarray((PMAX, L, GW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=x, data=sm.reshape((PMAX, GW, L)).permute((0, 2, 1)), op0=nl.multiply,
                           operand0=SCALE, engine=vec)
        nisa.tensor_tensor(dst=x, data1=x, data2=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L), op=nl.subtract,
                           engine=vec)
        nisa.tensor_tensor(dst=x, data1=x, data2=vis[:, :, t0:t0 + GW], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=M[:, :, t0:t0 + GW], data1=x, data2=negm[:, :, t0:t0 + GW], op=nl.add, engine=vec)
        if g == nbg - 1:  # the sequence's L rows -> HBM ([rows, NL], lg = p NTG + t)
            nisa.dma_copy(dst=H.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(hrow0 + s * L) * NL), src=M)
            if dbg is not None:
                nisa.dma_copy(dst=dbg.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(r0 + s * L) * NL),
                              src=M)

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
    transposes(0)
    for k in range(n_items):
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


class _Tile:
    """One layout-A tile of `rows` <= 8 rows (P = 16 rows partitions): its values and threshold-search state."""

    def __init__(self, Hv, hrow, grow, rows, n, cdt):
        f32, i32 = nl.float32, nl.int32
        self.grow, self.rows, self.P = grow, rows, rows * PPR
        P = self.P
        self.xa = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=self.xa[0:P, :], src=Hv[hrow * PPR:hrow * PPR + P, :], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync)
        self.junk = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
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


def _select(Hv, hrow0, grow0, Rp, NL, cand, R, gid):
    """Exact local top-512 + values + gids of the rows Hv[hrow0 .. hrow0 + Rp) (layout-A view [rows * 16, n] of
    [rows, NL] fp32 masked values) -> cand rows [grow0, grow0 + Rp)."""
    f32, i32, u32, bf16 = nl.float32, nl.int32, nl.uint32, nl.bfloat16
    n = NL // PPR
    log_n = n.bit_length() - 1
    kernel_assert(n == 1 << log_n and NL >= K, f"select needs NL / 16 a power of 2 and NL >= 512, got {NL}")
    kernel_assert(Rp <= 3 * RT, f"select takes <= {3 * RT} rows per program, got {Rp}")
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
    s8 = _bcast_s8(gid, PMAX)
    tiles = [_Tile(Hv, hrow0 + a, grow0 + a, min(RT, Rp - a), n, cdt) for a in range(0, Rp, RT)]
    _thresholds(tiles, g_sb, float(K))
    ws = {name: nl.ndarray(shape, dtype=dt, buffer=nl.sbuf) for name, shape, dt in (
        ("gt", (PMAX, n), f32), ("ecum", (PMAX, n), f32), ("eq", (PMAX, n), f32), ("sel", (PMAX, n), f32),
        ("selb", (PMAX, n), bf16), ("tv", (PMAX, K), bf16), ("ti", (PMAX, K), u32), ("hi", (PMAX, KC), i32),
        ("lo", (PMAX, KC), i32), ("m8", (PMAX, KC), i32), ("m8f", (PMAX, KC), f32), ("idf", (PMAX, KC), f32),
        ("gidf", (PMAX, KC), f32))}
    for t in tiles:
        _finish(t, cand, R, g_sb, l_sb, g_bf, vc, s8, ws, n, log_n, NL, cdt)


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
    _select(H.reshape((Rp * PPR, NL // PPR)), 0, r0, Rp, NL, cand, R, gid)
    return (cand, masked) if dbg else cand


# ---- K_F entry points (distinct functions: the NKI NEFF cache keys the entry's qualname and source)
def qsa_dec_front_l3(q_idx, comp, lbt, gid, pos):
    """K_F, 3 rows per sequence (verify / MTP pass 1) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 3, False)


def qsa_dec_front_l1(q_idx, comp, lbt, gid, pos):
    """K_F, 1 row per sequence (MTP pass 2) -> cand [2, R, 512]."""
    return _front(q_idx, comp, lbt, gid, pos, 1, False)


def qsa_dec_front_l3_dbg(q_idx, comp, lbt, gid, pos):
    """K_F (L = 3) + the masked values [R, NL] (the self-test's P1 check)."""
    return _front(q_idx, comp, lbt, gid, pos, 3, True)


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
    _select(masked.reshape((R * PPR, NL // PPR)), pid * Rp, pid * Rp, Rp, NL, cand, R, gid)
    return cand


# ============================================================================================= K_S
def qsa_dec_count_emit(cand, cand_all, pos, gid):
    _, R, Kc = cand.shape
    nprog, pid = _prog()
    kernel_assert(Kc == K and tuple(cand_all.shape) == (2 * S, R, K) and tuple(pos.shape) == (R,),
                  f"qsa_dec_count_emit: cand {tuple(cand.shape)}, cand_all {tuple(cand_all.shape)}, pos "
                  f"{tuple(pos.shape)}")
    kernel_assert(R % nprog == 0, f"qsa_dec_count_emit: {R} rows over {nprog} programs")
    RP = R // nprog
    # row chunks of <= PMAX / (S QP) = 16 rows per program, equal sizes: one chunk (today's single pass, the same
    # instructions) up to 16 rows, two of 9 / 12 at B12 / B16 verify (18 / 24 rows per program); the same static
    # chunks on both programs
    nch = -(-(S * QP * RP) // PMAX)
    kernel_assert(RP % nch == 0, f"qsa_dec_count_emit: {RP} rows per program do not split into {nch} equal chunks")
    RC = RP // nch
    groups = nl.ndarray((R, K + 1), dtype=nl.int32, buffer=nl.shared_hbm)
    vmask = nl.ndarray((R, (K + 1) * 4), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for c in range(nch):
        _count_emit_rows(cand, cand_all, pos, gid, groups, vmask, R, pid * RP + c * RC, RC)
    return groups, vmask


def _count_emit_rows(cand, cand_all, pos, gid, groups, vmask, R, r0, RP):
    """K_S on the RP <= 16 rows [r0, r0 + RP) (one chunk of the program's rows) -> their groups / vmask rows."""
    PO = QP * RP                    # own-shard partitions m RP + b
    P = S * PO                      # count partitions s PO + m RP + b
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)

    # ---- candidates: [s PO + m RP + b, f] = shard s's candidate m 128 + f of row r0 + b (values v, gids g)
    v = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    g = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nd = 0
    for s in range(S):
        for m in range(QP):
            p0 = s * PO + m * RP
            for j, dst in enumerate((v, g)):
                nisa.dma_copy(dst=dst[p0:p0 + RP, :],
                              src=cand_all.ap(pattern=[[K, RP], [1, F]], offset=((S * s + j) * R + r0) * K + m * F),
                              engine=queues[nd % 2], dge_mode=hw)
                nd += 1
    vo = nl.ndarray((PO, F), dtype=f32, buffer=nl.sbuf)                  # own candidates, partitions m RP + b
    go = nl.ndarray((PO, F), dtype=f32, buffer=nl.sbuf)
    for m in range(QP):
        for j, dst in enumerate((vo, go)):
            nisa.dma_copy(dst=dst[m * RP:(m + 1) * RP, :],
                          src=cand.ap(pattern=[[K, RP], [1, F]], offset=(j * R + r0) * K + m * F),
                          engine=queues[nd % 2], dge_mode=hw)
            nd += 1

    # ---- constants: J[:, j] = j + 1; JS[sh] = (j + 1) 2^sh; Mrow[p, q] = 1 iff p % RP == q % RP (same row)
    ji = nl.ndarray((P, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, NJ]], offset=1, channel_multiplier=0)
    jf = nl.ndarray((P, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf, src=ji)
    shifts = sorted({sh for sh, _ in _digits(16) + _digits(GID_BITS)})
    js = {}
    for sh in shifts:
        t = nl.ndarray((P, NJ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=jf, op0=nl.multiply, operand0=float(1 << sh))
        js[sh] = t
    nk = S * QP
    di = nl.ndarray((P, nk), dtype=i32, buffer=nl.sbuf)                  # p - RP k
    nisa.iota(dst=di, pattern=[[-RP, nk]], offset=0, channel_multiplier=1)
    dfl = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dfl, src=di)
    inr = nl.ndarray((P, nk), dtype=f32, buffer=nl.sbuf)                 # 0 <= p - RP k < RP
    nisa.tensor_scalar(dst=inr, data=dfl, op0=nl.greater_equal, operand0=0.0)
    nisa.scalar_tensor_tensor(dst=inr, data=dfl, op0=nl.less, operand0=float(RP), op1=nl.multiply, operand1=inr)
    nisa.tensor_tensor(dst=inr, data1=inr, data2=dfl, op=nl.multiply)
    brow = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)                 # p % RP (exact)
    nisa.tensor_reduce(dst=brow, op=nl.add, data=inr, axis=1)
    bq = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)                   # q % RP along the free axis
    nisa.iota(dst=bq, pattern=[[0, nk], [1, RP]], offset=0, channel_multiplier=0)
    bqf = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bqf, src=bq)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ones, data=bqf, op0=nl.equal, operand0=brow)

    # ---- key halves (count_threshold: -0.0 -> +0.0, then _key16), `qsa_sharded_count_nki`'s ops
    vi = v.view(i32)
    t1 = nl.ndarray((P, F), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t1, data=vi, op0=nl.bitwise_and, operand0=-65536)
    hr = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hr, data=t1, op0=nl.multiply, operand0=1.0 / 65536)
    lo_i = nl.ndarray((P, F), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=vi, op0=nl.bitwise_and, operand0=65535)
    neg = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg, data=hr, op0=nl.less, operand0=0.0)
    a = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=a, data=hr, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=-32769.0)
    nisa.tensor_tensor(dst=a, data1=a, data2=neg, op=nl.multiply)
    hi1 = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=hi1, data=hr, op0=nl.add, operand0=32768.0, op1=nl.add, operand1=a)
    b_ = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=b_, data=lo_i, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=65535.0)
    nisa.tensor_tensor(dst=b_, data1=b_, data2=neg, op=nl.multiply)
    lo1p = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=lo1p, data=b_, op0=nl.add, operand0=1.0, op1=nl.add, operand1=lo_i)
    z1 = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=z1, data=lo1p, op0=nl.equal, operand0=65536.0)
    z = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=z, data=hi1, op0=nl.equal, operand0=32767.0, op1=nl.multiply, operand1=z1)
    hi = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hi, data1=hi1, data2=z, op=nl.add)
    lop = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=lop, data=z, op0=nl.multiply, operand0=-65535.0, op1=nl.add, operand1=lo1p)
    gm = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gm, data=g, op0=nl.subtract, operand0=GBIG)

    mask = nl.ndarray((P, NJ, F), dtype=bf16, buffer=nl.sbuf)
    thr = nl.ndarray((P, NJ), dtype=f32, buffer=nl.sbuf)
    part = nl.ndarray((P, NJ), dtype=bf16, buffer=nl.sbuf)
    junk = nl.ndarray((P, NJ), dtype=f32, buffer=nl.sbuf)
    dg = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)

    def bc_data(t_, nj):
        return t_.ap(pattern=[[F, P], [0, nj], [1, F]], offset=0)

    def bc_thr(t_, nj):
        return t_.ap(pattern=[[NJ, P], [1, nj], [0, F]], offset=0)

    def count(data, base, sh, nj, op, tot):
        nisa.tensor_scalar(dst=thr[:, 0:nj], data=js[sh][:, 0:nj], op0=nl.add, operand0=base)
        nisa.tensor_tensor(dst=mask[:, 0:nj, :], data1=bc_data(data, nj), data2=bc_thr(thr, nj), op=op)
        nisa.tensor_reduce(dst=part[:, 0:nj], op=nl.add, data=mask[:, 0:nj, :], axis=2)
        nisa.nc_matmul(dst=tot[:, 0:nj], stationary=ones, moving=part[:, 0:nj])

    def digit(tot, nj, op, rhs, base, sh):
        nisa.tensor_scalar_reduce(dst=junk[:, 0:nj], data=tot[:, 0:nj], op0=op, operand0=rhs, reduce_op=nl.add,
                                  reduce_res=dg)
        nisa.scalar_tensor_tensor(dst=base, data=dg, op0=nl.multiply, operand0=float(1 << sh), op1=nl.add,
                                  operand1=base)

    kh = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=kh, value=0.0)
    dh = _digits(16)
    for i, (sh, w) in enumerate(dh):
        last = i == len(dh) - 1
        tot = nl.ndarray((P, NJ), dtype=f32, buffer=nl.psum)
        count(hi, kh, sh, NJ if last else (1 << w) - 1, nl.greater_equal, tot)
        digit(tot, (1 << w) - 1, nl.greater_equal, KSEL, kh, sh)
    dp1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=dp1, data=dg, op0=nl.add, operand0=1.0)
    above = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=jf, op0=nl.equal, operand0=dp1, op1=nl.multiply, operand1=tot,
                              reduce_op=nl.add, reduce_res=above)
    rem = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rem, data=above, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=KSEL)
    llp = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=llp, data=hi, op0=nl.equal, operand0=kh, op1=nl.multiply, operand1=lop)
    kl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=kl, value=0.0)
    for i, (sh, w) in enumerate(dh):
        last = i == len(dh) - 1
        tot2 = nl.ndarray((P, NJ), dtype=f32, buffer=nl.psum)
        count(llp, kl, sh, NJ if last else (1 << w) - 1, nl.greater, tot2)
        digit(tot2, (1 << w) - 1, nl.greater_equal, rem, kl, sh)
    nisa.tensor_scalar(dst=dp1, data=dg, op0=nl.add, operand0=1.0)
    gtc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=jf, op0=nl.equal, operand0=dp1, op1=nl.multiply, operand1=tot2,
                              reduce_op=nl.add, reduce_res=gtc)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=need, data1=rem, data2=gtc, op=nl.subtract)

    res = nl.ndarray((P, 3), dtype=f32, buffer=nl.sbuf)
    resi = res.view(i32)
    pos_ = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pos_, data=kh, op0=nl.greater_equal, operand0=32768.0)
    e1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=e1, data=kh, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-32767.0)
    nisa.scalar_tensor_tensor(dst=e1, data=e1, op0=nl.multiply, operand0=pos_, op1=nl.subtract, operand1=kh)
    hs = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hs, data=e1, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=65536.0)
    e2 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=e2, data=kl, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=-65535.0)
    nisa.scalar_tensor_tensor(dst=e2, data=e2, op0=nl.multiply, operand0=pos_, op1=nl.subtract, operand1=kl)
    ls = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ls, data=e2, op0=nl.add, operand0=65535.0)
    nisa.tensor_tensor(dst=resi[:, 0:1], data1=hs, data2=ls, op=nl.bitwise_or)
    nisa.tensor_scalar(dst=res[:, 0:1], data=res[:, 0:1], op0=nl.maximum, operand0=NEG)
    nisa.tensor_scalar(dst=res[:, 1:2], data=res[:, 0:1], op0=nl.greater, operand0=NEG)
    klp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=klp, data=kl, op0=nl.add, operand0=2.0, op1=nl.multiply, operand1=res[:, 1:2])
    nisa.tensor_scalar(dst=klp, data=klp, op0=nl.subtract, operand0=1.0)
    tgm = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=tgm, data=llp, op0=nl.equal, operand0=klp, op1=nl.multiply, operand1=gm)
    gsm = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=gsm, value=-GBIG)
    for sh, w in _digits(GID_BITS):
        tot3 = nl.ndarray((P, NJ), dtype=f32, buffer=nl.psum)
        count(tgm, gsm, sh, (1 << w) - 1, nl.less, tot3)
        digit(tot3, (1 << w) - 1, nl.less, need, gsm, sh)
    nisa.tensor_scalar(dst=res[:, 2:3], data=gsm, op0=nl.add, operand0=GBIG)

    # ---- emission on the own shard's partitions m RP + b (count partitions s = 0: the rows' thr / on / G*)
    thr_o, on_o, gs_o = res[0:PO, 0:1], res[0:PO, 1:2], res[0:PO, 2:3]
    le = nl.ndarray((PO, F), dtype=f32, buffer=nl.sbuf)                  # gid <= G*
    nisa.tensor_scalar(dst=le, data=go, op0=nl.less_equal, operand0=gs_o, op1=nl.multiply, operand1=on_o,
                       engine=vec)
    tq = nl.ndarray((PO, F), dtype=f32, buffer=nl.sbuf)                  # lv == thr & on & gid <= G*
    nisa.scalar_tensor_tensor(dst=tq, data=vo, op0=nl.equal, operand0=thr_o, op1=nl.multiply, operand1=le)
    gv = nl.ndarray((PO, F), dtype=f32, buffer=nl.sbuf)                  # gvalid (exclusive terms: 0 / 1)
    nisa.scalar_tensor_tensor(dst=gv, data=vo, op0=nl.greater, operand0=thr_o, op1=nl.add, operand1=tq)
    gi = nl.ndarray((PO, F), dtype=i32, buffer=nl.sbuf)                  # gid (exact integer)
    nisa.tensor_copy(dst=gi, src=go, engine=vec)
    li = nl.ndarray((PO, F), dtype=i32, buffer=nl.sbuf)                  # local id = ((gid >> 4) << 3) | (gid & 7)
    nisa.tensor_scalar(dst=li, data=gi, op0=nl.right_shift, operand0=LOG_8S, op1=nl.left_shift, operand1=3,
                       engine=vec)
    nisa.tensor_scalar(dst=gi, data=gi, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gi, op=nl.bitwise_or, engine=vec)
    gm1 = nl.ndarray((PO, F), dtype=i32, buffer=nl.sbuf)                 # -1 where gvalid, else 0
    nisa.tensor_scalar(dst=gm1, data=gv, op0=nl.multiply, operand0=-1.0, engine=vec)
    nisa.tensor_tensor(dst=li, data1=li, data2=gm1, op=nl.bitwise_and, engine=vec)
    vm = nl.ndarray((PO, 4 * F), dtype=bf16, buffer=nl.sbuf)             # 4 tokens per slot
    nisa.tensor_copy(dst=vm.reshape((PO, F, 4)), src=gv.expand_dim(2).broadcast(2, 4), engine=vec)
    for m in range(QP):
        nisa.dma_copy(dst=groups.ap(pattern=[[K + 1, RP], [1, F]], offset=r0 * (K + 1) + m * F),
                      src=li[m * RP:(m + 1) * RP, :], engine=queues[m % 2], dge_mode=hw)
        nisa.dma_copy(dst=vmask.ap(pattern=[[(K + 1) * 4, RP], [1, 4 * F]], offset=r0 * (K + 1) * 4 + m * 4 * F),
                      src=vm[m * RP:(m + 1) * RP, :], engine=queues[(m + 1) % 2], dge_mode=hw)
    # the open group og = (p + 1) >> 2 (row per partition): its local id ((og >> 1) & -8) | (og & 7) and its causal
    # tail (p + 1) & 3 tokens when this shard owns it ((og >> 3) & 1 == s)
    p1 = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=p1, src=pos.ap(pattern=[[1, RP], [1, 1]], offset=r0))
    nisa.tensor_scalar(dst=p1, data=p1, op0=nl.add, operand0=1, engine=vec)
    og = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=og, data=p1, op0=nl.right_shift, operand0=2, engine=vec)
    ogl = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ogl, data=og, op0=nl.right_shift, operand0=S.bit_length() - 1, op1=nl.bitwise_and,
                       operand1=-GPB, engine=vec)
    o7 = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o7, data=og, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    nisa.tensor_tensor(dst=ogl, data1=ogl, data2=o7, op=nl.bitwise_or, engine=vec)
    nisa.dma_copy(dst=groups.ap(pattern=[[K + 1, RP], [1, 1]], offset=r0 * (K + 1) + K), src=ogl)
    ow = nl.ndarray((RP, 1), dtype=i32, buffer=nl.sbuf)                  # og's owner shard x 8
    nisa.tensor_scalar(dst=ow, data=og, op0=nl.right_shift, operand0=3, op1=nl.bitwise_and, operand1=S - 1,
                       engine=vec)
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
    nisa.dma_copy(dst=vmask.ap(pattern=[[(K + 1) * 4, RP], [1, 4]], offset=r0 * (K + 1) * 4 + K * 4), src=tv4)


def _digits(bits: int, step: int = R16):
    """qsa_sharded._digits: descending (shift, width) digits covering `bits` bits; the top digit takes the rest."""
    top = bits % step or step
    s = bits - top
    out = [(s, top)]
    while s > 0:
        s -= step
        out.append((s, step))
    return out


KF_ENTRIES = {3: qsa_dec_front_l3, 1: qsa_dec_front_l1}
KF_DBG_ENTRIES = {3: qsa_dec_front_l3_dbg, 1: qsa_dec_front_l1_dbg}
