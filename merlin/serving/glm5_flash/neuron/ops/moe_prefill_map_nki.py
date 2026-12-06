"""Prefill MoE routing map kernel (i15 plan 36; `moe.prefill_map`): the gathered routing (wts [M, 8] fp32 | ids [M, 8]
fp32-exact) -> the FP8 prefill kernel's inputs (aff, tok, trips) in ONE NKI kernel, replacing the prefill FFN's torch
mapping glue (`local_affinities` over the 10 prefill slots, `prefill_affinities`' pf_keep select, `prefill_tiles`'
mask / counts / cumsum / trips) and its two nkilib launches (`find_nonzero_indices` + `indexed_flatten`).

`prefill_map(wts, ids, sid, keep) -> (aff [M*E_L, 1] fp32, tok [NTr, 128] int32, trips [3*E_L, 1] int32)`.
A plain function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

Inputs (HBM):
    wts  [M, 8] fp32     the router's top-8 weights (keep masks already applied), M % 512 == 0, 0 < M <= 16384 or
                         M == 32768 (i15 plan 41: two pieces, below)
    ids  [M, 8] fp32     the top-8 expert ids (exact integers < 2^24)
    sid  [E_L] fp32      the prefill slots' global expert ids (pf_slot_ids), E_L even, E_L / 2 <= 8
    keep [P, E_L] fp32   pf_keep (0/1): row t of slot s is kept iff keep[t mod P, s] != 0; M <= P or P % (M/128) == 0
Outputs (shared HBM), bit for bit `prefill_tiles(prefill_affinities(wts, ids, w))` (`moe.py`):
    aff   [M*E_L, 1]  aff[t*E_L + s] = keep[t mod P, s] * sum_j [ids[t, j] == sid[s]] wts[t, j]
    tok   [NTr, 128]  NTr = E_L*(M/128) + E_L; slot s's routed rows (aff != 0) ascending in tiles [first_s, first_s +
                      nt_s) (-1 pads in the last), then one all -1 sentinel tile; all -1 after the last slot
    trips [3*E_L, 1]  [cnt_s > 0 | nt_s = ceil(cnt_s / 128) | first_s = sum_{s' < s} (nt_s' + 1)] int32

Layout: row t = q*n + i lives on partition q, free index i (n = M/128): every load and the aff store are one
contiguous run per partition.
i15 plan 41 (M 32768): the rows are compacted in NP = 2 pieces of PIECE = 16384 rows (piece h = partitions
[64h, 64h + 64)): per piece the mask onto the GpSimd partitions, `nonzero_with_count` with index_offset = the piece's
first row, its counts by a ones matmul over the piece's partitions; slot s's tiles are piece 0's ceil(cnt_0s / 128)
tiles, then piece 1's ceil(cnt_1s / 128) (each piece's last tile -1 padded), then the sentinel: nt_s = nt_0s + nt_1s.
This is `moe.prefill_tiles` at M > 16384 (`prefill_tiles_pieces` / `merge_piece_tiles`) bit for bit; M <= 16384 keeps
one piece (the parent kernel's tiling). SBUF holds one piece's mask / compaction at a time (as at M 16384).
Numerics (exact by construction):
  aff     per slot one fused VectorE op (ids == sid_s) * wts and a sum over the 8 top-k columns: top-k ids are
          distinct, so at most one term is nonzero and the sum is that weight exactly (the parent's `local_affinities`
          sums the same terms); then * keep (0/1: the parent's where(keep != 0, aff, 0) bit for bit, weights >= +0)
  mask    (aff != 0) as bf16 0/1, placed on the GpSimd cores' partitions (slot c of this program on partition 16c) by
          TensorE transposes against a bf16 identity (one 1.0 product per output: exact), evacuated by ScalarE into
          token order
  compact GpSimd `nonzero_with_count` (ascending row ids, -1 pads), as nkilib's find_nonzero_indices
  counts  per-partition partial sums of the bf16 mask (<= 128: exact in bf16) summed over partitions by a ones matmul
          (fp32 PSUM, exact), replicated on every partition; nt = (cnt + 127) >> 7 (int32); first by a VectorE scan
  tok     every tile of tok is written exactly once, by row-scatter DMAs (vector offsets, out-of-range rows skipped):
          slot s's data tiles k < nt_s to first_s + k, the sentinels to first_s + nt_s, the tail [used, NTr) from a -1
          tile. The destinations are disjoint, so the result does not depend on DMA order (no init, no barrier).
LNC2: both programs compute the 10 slots' affinities and counts (redundantly); program p compacts and scatters its
E_L/2 slots, writes aff rows [p*M/2, (p+1)*M/2); program 0 writes trips and the tail, program 1 the sentinels.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
TILE = 128  # rows per tile of the prefill kernel's mapping (moe.PREFILL_TILE)
TOP_K = 8
GP = 16  # partitions per GpSimd core: nonzero_with_count reads partition 16c for core c
NGP = 8  # GpSimd cores
GRP = 4  # transposes per PSUM bank (4 x 128 fp32)
NXB = 4  # rotating transpose-input buffers
BIG = float(1 << 20)
NSPLIT = 2  # pieces of a one-partition DMA (queues)
PIECE = 16384  # i15 plan 41: rows compacted per nonzero_with_count (M 32768: two pieces, each slot's tiles per piece)  # an out-of-range tok row (skipped by the scatter)


def prefill_map(wts, ids, sid, keep):
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    M, K = wts.shape
    EL = sid.shape[0]
    P = keep.shape[0]
    n = M // PMAX
    NTr = EL * n + EL
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOP_K and M % (PMAX * 4) == 0 and (M <= PIECE or M == 2 * PIECE), f"prefill_map: M {M} K {K}")
    NP = 1 if M <= PIECE else M // PIECE  # i15 plan 41: row pieces (partition blocks) compacted one after the other
    MP = M // NP  # rows per piece
    npt = MP // TILE  # tile slots per piece (<= 128: one tile per partition)
    PP = PMAX // NP  # partitions per piece (row t = q*n + i: piece h = partitions [h*PP, (h+1)*PP))
    kernel_assert(nprog == 2 and EL % 2 == 0 and EL // 2 <= NGP, f"prefill_map: LNC2, E_L {EL}")
    kernel_assert(M <= P or P % n == 0, f"prefill_map: M {M} vs keep period {P}")
    EH = EL // nprog
    s0 = pid * EH
    oth = 1 - pid
    half = PMAX // nprog
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    hw, q_sp, q_act = nisa.dge_mode.hwdge, nisa.engine.sync, nisa.engine.scalar

    aff = nl.ndarray((M * EL, 1), dtype=f32, buffer=nl.shared_hbm)
    tok = nl.ndarray((NTr, TILE), dtype=i32, buffer=nl.shared_hbm)
    trips = nl.ndarray((3 * EL, 1), dtype=i32, buffer=nl.shared_hbm)
    # exchange between the two programs: rows [program, partition] of (slot, i) affinities, then one row of
    # [program, slot] counts
    xch = nl.ndarray((nprog * PMAX + NP, EH * n), dtype=f32, buffer=nl.shared_hbm)
    maskT = nl.ndarray((EH, M), dtype=f32, buffer=nl.private_hbm)  # own slots' mask, token-major
    scr = nl.ndarray((NP * EH, MP), dtype=i32, buffer=nl.private_hbm)  # own slots' compacted rows, per piece

    # ---------------------------------------------------------------- tok := -1 (each program a static half)
    hr = NTr // nprog
    kernel_assert(hr * nprog == NTr and (hr * TILE) % PMAX == 0, f"prefill_map: NTr {NTr}")
    neg1 = nl.ndarray((PMAX, hr * TILE // PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=neg1, value=-1, engine=pool)
    nisa.dma_copy(dst=tok[pid * hr:(pid + 1) * hr, :].reshape((PMAX, hr * TILE // PMAX)), src=neg1, dge_mode=hw,
                  engine=q_act)
    nisa.core_barrier(data=tok, cores=(0, 1), engine=nisa.engine.scalar)  # the fill lands before any scatter

    # ---------------------------------------------------------------- loads (one contiguous run per partition)
    w_sb = nl.ndarray((PMAX, n, K), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=wts.reshape((PMAX, n, K)), dge_mode=hw, engine=q_sp)
    i_sb = nl.ndarray((PMAX, n, K), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=i_sb, src=ids.reshape((PMAX, n, K)), dge_mode=hw, engine=q_act)
    sid_sb = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sid_sb, src=sid.ap(pattern=[[0, PMAX], [1, EL]], offset=0))
    keep_sb = nl.ndarray((PMAX, n, EL), dtype=f32, buffer=nl.sbuf)
    if M <= P:
        nisa.dma_copy(dst=keep_sb, src=keep[0:M, :].reshape((PMAX, n, EL)), dge_mode=hw, engine=q_sp)
    else:
        pp = P // n  # partitions per keep period
        for b in range(PMAX // pp):
            nisa.dma_copy(dst=keep_sb[b * pp:(b + 1) * pp, :, :], src=keep.reshape((pp, n, EL)), dge_mode=hw,
                          engine=q_sp if b % 2 else q_act)

    # ---------------------------------------------------------------- constants
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=pool)
    onesp = [ones]  # per piece: ones on the piece's partitions (NP 1: all of them)
    if NP > 1:
        onesp = []
        for h in range(NP):
            oh = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=oh, value=0.0, engine=pool)
            nisa.memset(dst=oh[h * PP:(h + 1) * PP, :], value=1.0, engine=pool)
            onesp.append(oh)
    zeros = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0.0, engine=pool)
    kf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # partition index
    nisa.iota(dst=kf, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    rows = nl.ndarray((PMAX, EH, TILE), dtype=i32, buffer=nl.sbuf)  # own slots' compacted ids as tiles [k, c, :]
    T = nl.ndarray((PMAX, MP), dtype=f32, buffer=nl.sbuf)  # nonzero_with_count's input: slot c on partition 16c
    nisa.memset(dst=T, value=0.0, engine=pool)  # (GpSimd is idle until the compaction; every partition defined)

    # ---------------------------------------------------------------- own slots: affinities, keep, mask, counts
    a_own = nl.ndarray((PMAX, EH, n), dtype=f32, buffer=nl.sbuf)  # [q, c, i]: slot s0 + c of row q*n + i
    for c in range(EH):
        prod = nl.ndarray((PMAX, n, K), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=prod, data=i_sb, op0=nl.equal, operand0=sid_sb[:, s0 + c:s0 + c + 1],
                                  op1=nl.multiply, operand1=w_sb)
        nisa.tensor_reduce(dst=a_own[:, c, :], op=nl.add, data=prod, axis=2)
    nisa.tensor_tensor(dst=a_own, data1=a_own, data2=keep_sb[:, :, s0:s0 + EH].permute((0, 2, 1)), op=nl.multiply,
                       engine=vec)
    m_own = nl.ndarray((PMAX, EH, n), dtype=f32, buffer=nl.sbuf)
    part = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)  # per-partition counts (<= n)
    for c in range(EH):
        nisa.tensor_scalar_reduce(dst=m_own[:, c, :], data=a_own[:, c, :], op0=nl.not_equal, operand0=0.0,
                                  reduce_op=nl.add, reduce_res=part[:, c:c + 1])
    # the mask token-major in HBM (one 4n-byte run per partition and slot), then each slot onto its GpSimd partition
    nisa.dma_copy(dst=maskT.ap(pattern=[[n, PMAX], [M, EH], [1, n]], offset=0), src=m_own, dge_mode=hw, engine=q_sp)
    idx = nl.ndarray((PMAX, MP + 1), dtype=i32, buffer=nl.sbuf)
    for pc in range(NP):  # piece by piece: mask rows -> T -> compacted global row ids -> scr (token-major)
        b0 = pc * MP
        for c in range(EH):
            for h in range(NSPLIT):
                lo, hi = h * MP // NSPLIT, (h + 1) * MP // NSPLIT
                nisa.dma_copy(dst=T[GP * c:GP * c + 1, lo:hi], src=maskT[c:c + 1, b0 + lo:b0 + hi], dge_mode=hw,
                              engine=q_sp if (c + h) % 2 else q_act)
        nisa.nonzero_with_count(dst=idx, src=T, index_offset=b0, padding_val=-1)
        for c in range(EH):  # idx row -> scr (one partition's 4 MP bytes: split over the two HWDGE queues)
            for h in range(NSPLIT):
                lo, hi = h * MP // NSPLIT, (h + 1) * MP // NSPLIT
                nisa.dma_copy(dst=scr[pc * EH + c:pc * EH + c + 1, lo:hi], src=idx[GP * c:GP * c + 1, lo:hi],
                              dge_mode=hw, engine=q_sp if (c + h) % 2 else q_act)

    # ---------------------------------------------------------------- exchange affinities and counts
    part_b = nl.ndarray((PMAX, EH), dtype=bf16, buffer=nl.sbuf)  # exact (<= 128)
    nisa.tensor_copy(dst=part_b, src=part, engine=vec)
    xr = nprog * PMAX  # the counts rows (one per piece)
    nisa.dma_copy(dst=xch[pid * PMAX:(pid + 1) * PMAX, :], src=a_own.reshape((PMAX, EH * n)), dge_mode=hw,
                  engine=q_act)
    for pc in range(NP):  # the piece's column sums, on every partition (fp32 PSUM: exact)
        ps_c = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_c, stationary=onesp[pc], moving=part_b)
        cnt_own = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt_own, src=ps_c, engine=vec)
        nisa.dma_copy(dst=xch[xr + pc:xr + pc + 1, pid * EH:(pid + 1) * EH], src=cnt_own[0:1, :], dge_mode=hw,
                      engine=q_sp)
    nisa.core_barrier(data=xch, cores=(0, 1), engine=nisa.engine.scalar)
    cntp = []  # per piece: all slots' counts, on every partition
    for pc in range(NP):
        cp = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cp, src=xch.ap(pattern=[[0, PMAX], [1, EL]], offset=(xr + pc) * EH * n))
        cntp.append(cp)
    cnt = cntp[0]
    if NP > 1:
        cnt = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # all pieces (exact: integers < 2^24)
        nisa.tensor_tensor(dst=cnt, data1=cntp[0], data2=cntp[1], op=nl.add, engine=vec)
    a_oth = nl.ndarray((half, EH, n), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_oth.reshape((half, EH * n)), src=xch[oth * PMAX + pid * half:oth * PMAX + (pid + 1) * half, :], dge_mode=hw,
                  engine=q_act)
    a_out = nl.ndarray((half, n, EL), dtype=f32, buffer=nl.sbuf)  # this program's rows, all slots
    nisa.tensor_copy(dst=a_out[:, :, s0:s0 + EH].permute((0, 2, 1)), src=a_own[pid * half:(pid + 1) * half, :, :],
                     engine=vec)
    o0 = oth * EH
    nisa.tensor_copy(dst=a_out[:, :, o0:o0 + EH].permute((0, 2, 1)), src=a_oth, engine=vec)
    nisa.dma_copy(dst=aff.reshape((PMAX, n * EL))[pid * half:(pid + 1) * half, :],
                  src=a_out.reshape((half, n * EL)), dge_mode=hw, engine=q_sp)

    # ---------------------------------------------------------------- nt, first, trips (fp32 / int32 bookkeeping)
    ntp = []  # per piece: the piece's tiles per slot, ceil(cnt / 128) (fp32, exact)
    for pc in range(NP):
        cnt_i = nl.ndarray((PMAX, EL), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt_i, src=cntp[pc], engine=vec)
        nt_i = nl.ndarray((PMAX, EL), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nt_i, data=cnt_i, op0=nl.add, operand0=float(TILE - 1), engine=vec)
        nisa.tensor_scalar(dst=nt_i, data=nt_i, op0=nl.right_shift, operand0=7, engine=vec)
        ntf = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ntf, src=nt_i, engine=vec)
        ntp.append(ntf)
    tr = nl.ndarray((PMAX, 3 * EL), dtype=f32, buffer=nl.sbuf)  # [active | nt | first]
    nisa.tensor_scalar(dst=tr[:, 0:EL], data=cnt, op0=nl.greater, operand0=0.0, engine=vec)
    if NP == 1:
        nisa.tensor_copy(dst=tr[:, EL:2 * EL], src=ntp[0], engine=vec)
    else:  # a slot's tiles: piece 0's, then piece 1's (each piece's last tile padded with -1)
        nisa.tensor_tensor(dst=tr[:, EL:2 * EL], data1=ntp[0], data2=ntp[1], op=nl.add, engine=vec)
    nt_f = tr[:, EL:2 * EL]
    span = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=span, data=nt_f, op0=nl.add, operand0=1.0, engine=vec)
    incl = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # inclusive cumsum of the spans
    nisa.tensor_tensor_scan(dst=incl, data0=zeros, data1=span, initial=0.0, op0=nl.add, op1=nl.add)
    nisa.tensor_tensor(dst=tr[:, 2 * EL:3 * EL], data1=incl, data2=span, op=nl.subtract, engine=vec)
    first_f = tr[:, 2 * EL:3 * EL]
    if pid == 0:
        tr_i = nl.ndarray((PMAX, 3 * EL), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tr_i, src=tr, engine=vec)
        nisa.dma_copy(dst=trips.reshape((1, 3 * EL)), src=tr_i[0:1, :])

    # ---------------------------------------------------------------- tok: own slots' data tiles
    # tile k < nt_{pc,s} of piece pc of slot s -> row first_s + sum_{pc' < pc} nt_{pc',s} + k; the others out of range
    # (skipped): disjoint rows
    base = first_f
    for pc in range(NP):
        valid = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=ntp[pc][:, s0:s0 + EH], op0=nl.greater, operand0=kf, engine=vec)
        dst_f = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dst_f, data=base[:, s0:s0 + EH], op0=nl.add, operand0=kf, op1=nl.subtract,
                           operand1=BIG, engine=vec)
        nisa.tensor_tensor(dst=dst_f, data1=dst_f, data2=valid, op=nl.multiply, engine=vec)
        dst_i = nl.ndarray((PMAX, EH), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dst_i, data=dst_f, op0=nl.add, operand0=BIG, engine=vec)
        for c in range(EH):  # scr (token-major) -> [k, c, :] tiles -> tok rows (data tiles only)
            r = pc * EH + c
            nisa.dma_copy(dst=rows[0:npt, c, :], src=scr[r:r + 1, :].reshape((npt, TILE)), dge_mode=hw,
                          engine=q_sp if c % 2 else q_act)
            nisa.dma_copy(dst=tok.ap(pattern=[[TILE, npt], [1, TILE]], offset=0,
                                     vector_offset=dst_i[0:npt, c:c + 1], indirect_dim=0),
                          src=rows[0:npt, c, :], oob_mode=nisa.oob_mode.skip)
        if pc + 1 < NP:
            nb = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=nb, data1=base, data2=ntp[pc], op=nl.add, engine=vec)
            base = nb
    return aff, tok, trips
