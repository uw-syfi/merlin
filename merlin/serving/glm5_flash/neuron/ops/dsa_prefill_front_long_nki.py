"""Issue #75 part 1: the long-context arena prefill indexer front (`dsa.arena_forward` / `dsa._cp_prefill_segmented`,
T > 1, contexts 32k .. 1M) as one NKI kernel: the own rows' scores, the exact top-512 pool selection and the bit-packed
pool mask, in place of torch's `arena_scores` + `select_pools(tie="lift")` + `pack_pools`. Plain function: the caller
applies `nki.jit` and launches it on the LNC2 grid (`[2]`, the rows split over the programs).

`dsa_prefill_front_long(q, wts, pkc, aux2, n_pools, debug=0, rows_t=0)` -> packed [nr, Ppad / 8] bf16 (rows_t:
[nr / 128 * P, 16] bf16) (+ scores [nr, Ppad] fp32 when debug):

    s[t, j]   = sum_h wts[t, h] * relu((q[t, h] . pkc[j]) * 128^-0.5)       bf16 x bf16 products, fp32 sums; the head
                sum in order h = 0 .. 31 (`dsa.arena_scores`' expression; its own fp32 rounding of q . k)
    sel[t, j] = `dsa.select_pools(s, pos, tie="lift")[t, j]` exactly          (on the kernel's own scores)
    packed    = `dsa.pack_pools(sel)`                                         (bit j of value m = pool 8 m + j)
    rows_t: packed = `dsa.pack_rows_t(sel)`  (issue #74's row-packed form: row g P + p, value m, bit j = row
                128 g + 8 m + j of block g, pool p; needs nr a multiple of 128 and P % 128 == 0)

Inputs (HBM):
    q     [nr, 32, 128] bf16   the own rows' indexer queries rounded once to bf16 (`arena_scores`' operand)
    wts   [nr, 32] fp32        their head weights
    pkc   [Ppad, 128] bf16     the request's pooled keys [0, Ppad) (`dsa.arena_pk_ctx(pk, base, Ppad)`: pools >= P are
                               padding, invisible to every row)
    aux2  [nr * s2, 2] fp32    per (row, segment) (row-major): (seg * W - nvis, nvis <= 512) with nvis = (pos + 1)
                               // 4 (`front_long_aux`: the negated visibility limit of the segment's partition)
    n_pools static int         P = C / 4 (the bucket's pools); `front_long_layout(P, nr, nprog)` fixes Ppad, W, s2
    debug   static int         1: also return the scores [nr, Ppad] fp32 (phase 1's output)
    rows_t  static int         1: the row-packed output (phase 3 below) instead of the pool-packed one

The [nr, P] fp32 scores do not fit in SBUF at these contexts (64 MiB at nr 256 x 262k), so the kernel runs in two
phases per program (each program owns nr / nprog consecutive rows; no cross-program dependency):

  phase 1 (scores, TensorE + ScalarE + VectorE), per block of R1 = min(128, nr_p) rows on partitions (s1 = 128 / R1
    pool segments side by side on the partitions when nr_p < 128) and per 1024-pool superchunk: the keys' TensorE
    transposes (bf16, exact), per head two bf16 matmuls (stationary q_h^T [128 d, R1 rows], moving pk^T [128 d, 512])
    into fp32 PSUM, ScalarE relu(x * 128^-0.5) -> SBUF, VectorE s = r * w_h + s (h = 0: s = r * w_0), one DMA of the
    [rows, 1024] fp32 scores to an HBM scratch (private per program; the debug output in debug mode).
  phase 2 (exact selection, VectorE), per group of R2 = 128 / s2 rows: the group's scores re-read with row r's
    segment seg (pools [seg W, (seg + 1) W)) on partition r s2 + seg (one contiguous DMA), vals = min(s + 0.0,
    +-inf) (-0.0 -> +0.0, invisible pools -inf: `select_pools`' vals), then `dsa._kth_radix(bits=1)`: the sign pass
    and 31 binary passes over the fp32 order key (fused compare + count per partition, `tensor_scalar_reduce`; the
    row's count = the sum over its s2 partitions by an exact fp32 block-diagonal ones matmul), the
    ties at the k-th value by an inclusive scan along the free axis plus a strictly upper-triangular same-row ones
    matmul over the partitions (the first 512 - #above ties in pool order: `_topk_exact_lift`'s set), rows with
    <= 512 visible pools keep every visible pool (their k-th forced to -inf, no ties), the 0 / 1 mask weighted by
    2^(j % 8) and summed per 8 pools (`pack_pools`), one DMA per group. `groups` groups share every pass's
    bookkeeping (one matmul for all of them).
  phase 3 (rows_t only; TensorE + ScalarE): a group's 0 / 1 mask goes unweighted to its unit's HBM slot ([UN rows,
    Ppad] bf16, two slots alternating, private per program; UN = min(128, nr_p): a 128-row block, or the program's
    share of one when nr_p < 128, which then writes only its UN / 8 of the 16 values) and, once all groups of a unit
    are in, the unit is packed across its rows: per chunk of n <= 4096 pools (K = n / 128) K matmuls (stationary = the mask's
    pool columns c, c + K, ... [128 rows, 128 pools], moving = Wr [128 rows, 16], Wr[r, m] = 2^(r % 8) if r // 8 == m;
    exact: 0 / 1 x powers of two, sums < 256) into one PSUM bank, ScalarE copy to bf16, one DMA of K * 16 contiguous
    values per partition (pools c0 + i K .. c0 + i K + K - 1 on partition i). The weighting and 8-wide sum of phase 2
    are skipped, so VectorE does less than in the pool-packed form.

topk (static, issue #148; bitwise the same mask): phase 2's radix passes for key bits 30 .. 16 run on 512 candidates
    per row instead of the row's W pools per partition. Layout s2 >= 16 (W <= TOPK_WMAX), so each 16-partition group
    holds one row's segments (s2 16) or 16 of them (s2 32 ..). Per group of rows, GpSimd copies the high bf16 half of
    every fp32 val (= the val truncated toward zero, exact: a 16-bit move) into a packed tile and `nisa.topk` (k 512,
    one 16-partition group per problem) leaves each group's 512 largest truncated values on its 16 partitions x 32
    slots. Truncation is monotone and every threshold of those passes has its low 16 bits all 0 (positive) / all 1
    (negative), i.e. it is the smallest value of its truncation block, so for such a threshold thr and every val x
    x >= thr <=> trunc(x) >= thr, and the 512 largest truncated values per group count min(#{x >= thr}, 512): a row's
    candidate count (summed over its s2 partitions as before) reaches 512 exactly when its full count does. The radix
    state after bit 16 is therefore the one of the full passes; the sign pass (threshold +0.0, which -0.0 truncations
    would equal) and bits 15 .. 0 still scan all pools. 16 + 1 full-width VectorE count passes instead of 32.

Integer hazard (as `dsa_prefill_nki`): order-key images are built with bitvec ops on int32 tiles and `.view` bitcasts;
counts stay below 2^24 in fp32 (per partition <= W, per row <= Ppad).
DMA forms: static `dma_copy` only (HWDGE), no runtime offset, no dma_transpose, every partition step non-zero.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
HEADS = 32  # indexer heads
IDX_D = 128  # indexer head dim
SC_SCALE = IDX_D ** -0.5  # torch `s * (IDX_DIM ** -0.5)`: the Python float, an fp32 operand
TOPK = 512  # selected pools per row (`dsa.TOPK_POOLS`)
SC = 1024  # pools per phase-1 superchunk (2 fp32 PSUM banks of scores; 8 bf16 key transposes = 1 bank)
ST = 512  # pools per matmul (one fp32 PSUM bank)
WMAX = 4096  # phase-2 pools per partition (16 KiB fp32)
TOPK_WMAX = 4032  # topk: 16 W < 65536 (`nisa.topk`'s n), W a multiple of 64
TOPK_S2 = 16  # topk: the minimum segments per row (one 16-partition topk group per row)
CH3 = 4096  # rows_t: phase-3 pools per chunk (32 matmuls of [128 rows, 128 pools] x [128, 16] = one PSUM bank)
GROUPS = 4  # phase-2 row groups per radix chain (4: -2.9% vs 2 at nr 256, P 32768)
INF = float("inf")
NINF_BITS = -8388608  # 0xFF800000: -inf as int32 bits
R_BUFS = 3
ACC_BUFS = 2


def front_long_layout(P: int, nr: int, nprog: int = 2, topk: int = 0) -> dict:
    """The static layout of `dsa_prefill_front_long` for P pools and nr rows on nprog programs: rows per program
    nr_p; phase 1 rows per block R1 and pool segments s1 (R1 s1 = 128); phase 2 segments per row s2, pools per
    partition W (a multiple of 64), rows per group R2 (R2 s2 = 128); Ppad = s2 W >= P (a multiple of s1 SC). topk:
    s2 >= TOPK_S2 and W <= TOPK_WMAX (`front_long_topk_ok`)."""
    assert nr % nprog == 0, (nr, nprog)
    nr_p = nr // nprog
    assert nr_p % PMAX == 0 or PMAX % nr_p == 0, nr_p
    R1 = min(PMAX, nr_p)
    s1 = PMAX // R1
    s2 = TOPK_S2 if topk else 1
    wmax = TOPK_WMAX if topk else WMAX
    while -(-P // s2) > wmax:
        s2 *= 2
    while PMAX // s2 > nr_p:
        s2 *= 2
    assert s2 <= PMAX, (P, s2)
    W = -(-(-(-P // s2)) // 64) * 64
    while (s2 * W) % (s1 * SC):
        W += 64
    assert not topk or 16 * W < 65536, (P, s2, W)
    return dict(nr_p=nr_p, R1=R1, s1=s1, s2=s2, R2=PMAX // s2, W=W, Ppad=s2 * W)


def front_long_topk_ok(P: int, nr: int, nprog: int = 2) -> bool:
    """The topk layout exists for P pools and nr rows (s2 <= 128 with W <= TOPK_WMAX: P <= 516096)."""
    try:
        front_long_layout(P, nr, nprog, topk=1)
    except AssertionError:
        return False
    return True


def _rowsum(cnt, mat, n):
    """cnt [128, n] fp32 (exact integers <= W per partition) -> PSUM [128, n] fp32: out[m] = sum_p mat[p, m] cnt[p]."""
    ps = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=mat, moving=cnt, accumulate=False)
    return ps


def dsa_prefill_front_long(q, wts, pkc, aux2, n_pools, debug=0, groups=GROUPS, rows_t=0, topk=0):
    nr, H, D = q.shape
    Ppad_in, D2 = pkc.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    lay = front_long_layout(n_pools, nr, nprog, topk=topk)
    nr_p, R1, s1, s2, R2, W, Ppad = (lay[k] for k in ("nr_p", "R1", "s1", "s2", "R2", "W", "Ppad"))
    kernel_assert(H == HEADS and D == IDX_D and D2 == IDX_D and tuple(wts.shape) == (nr, HEADS),
                  f"dsa_prefill_front_long needs q [nr, {HEADS}, {IDX_D}], wts [nr, {HEADS}], pkc [Ppad, {IDX_D}]: "
                  f"{tuple(q.shape)}, {tuple(wts.shape)}, {tuple(pkc.shape)}")
    kernel_assert(Ppad_in == Ppad and tuple(aux2.shape) == (nr * s2, 2),
                  f"dsa_prefill_front_long(n_pools={n_pools}) needs pkc [{Ppad}, 128] and aux2 [{nr * s2}, 2]: "
                  f"{tuple(pkc.shape)}, {tuple(aux2.shape)}")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, gps, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    QW = HEADS * IDX_D

    UN = min(PMAX, nr_p)  # rows_t: rows per packing unit (a whole block, or the program's share of one)
    if rows_t:
        kernel_assert(nr % PMAX == 0 and UN % 8 == 0 and n_pools % PMAX == 0,
                      f"dsa_prefill_front_long(rows_t=1) needs whole 128-row blocks, >= 8 rows per program and "
                      f"P % 128 == 0: nr {nr} on {nprog} programs, P {n_pools}")
        packed = nl.ndarray((nr // PMAX * n_pools, 16), dtype=bf16, buffer=nl.shared_hbm)
        # a unit's 0 / 1 mask [UN rows, Ppad] bf16, two slots (unit b in slot b % 2; private per program)
        mslot = [nl.ndarray((UN, Ppad), dtype=bf16, buffer=nl.private_hbm) for _ in range(2)]
    else:
        packed = nl.ndarray((nr, Ppad // 8), dtype=bf16, buffer=nl.shared_hbm)
    if debug:
        S = nl.ndarray((nr, Ppad), dtype=f32, buffer=nl.shared_hbm)
    else:
        S = nl.ndarray((nr_p, Ppad), dtype=f32, buffer=nl.private_hbm)
    row0p = pid * nr_p

    def srow(r):  # S row of program-local row r
        return row0p + r if debug else r

    n_dma = [0]

    def q_eng():
        e = queues[n_dma[0] % 2]
        n_dma[0] += 1
        return e

    # ------------------------------------------------------------------ phase 1: scores -> S
    Lseg = Ppad // s1  # pools per phase-1 segment
    NTS = SC // PMAX  # key tiles per superchunk
    TRB = 1024 // R1  # q transposes per bf16 PSUM bank (2 KiB per partition)
    rbuf = [nl.ndarray((PMAX, SC), dtype=f32, buffer=nl.sbuf) for _ in range(R_BUFS)]
    abuf = [nl.ndarray((PMAX, SC), dtype=f32, buffer=nl.sbuf) for _ in range(ACC_BUFS)]
    pkbuf = [nl.ndarray((PMAX, NTS, IDX_D), dtype=bf16, buffer=nl.sbuf) for _ in range(2 * s1)]
    pktbuf = [nl.ndarray((PMAX, SC), dtype=bf16, buffer=nl.sbuf) for _ in range(2 * s1)]
    rot = dict(r=0, a=0, pk=0, pkt=0, ps=0, cp=0)

    def take(name, bufs):
        b = bufs[rot[name] % len(bufs)]
        rot[name] += 1
        return b

    for b0 in range(0, nr_p, R1):
        r0 = row0p + b0
        q_sb = nl.ndarray((R1, QW), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=q.ap(pattern=[[QW, R1], [1, QW]], offset=r0 * QW), engine=q_eng(), dge_mode=hw)
        w_sb = nl.ndarray((PMAX, HEADS), dtype=f32, buffer=nl.sbuf)
        for seg in range(s1):
            nisa.dma_copy(dst=w_sb[seg * R1:(seg + 1) * R1, :],
                          src=wts.ap(pattern=[[HEADS, R1], [1, HEADS]], offset=r0 * HEADS), engine=q_eng(), dge_mode=hw)
        qT = nl.ndarray((PMAX, HEADS, R1), dtype=bf16, buffer=nl.sbuf)  # [d, h, row]
        for h0 in range(0, HEADS, TRB):
            n = min(TRB, HEADS - h0)
            pq = nl.ndarray((PMAX, TRB * R1), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=pq[:, k * R1:(k + 1) * R1], data=q_sb[:, (h0 + k) * IDX_D:(h0 + k + 1) * IDX_D],
                                  engine=tens)
            nisa.tensor_copy(dst=qT[:, h0:h0 + n, :].reshape((PMAX, n * R1)), src=pq[:, 0:n * R1], engine=vec)

        for c0 in range(0, Lseg, SC):
            pkts = []
            for seg in range(s1):
                p0 = seg * Lseg + c0
                pk_sb = take("pk", pkbuf)
                nisa.dma_copy(dst=pk_sb, src=pkc.ap(pattern=[[IDX_D, PMAX], [PMAX * IDX_D, NTS], [1, IDX_D]],
                                                    offset=p0 * IDX_D), engine=q_eng(), dge_mode=hw)
                pt = nl.ndarray((PMAX, SC), dtype=bf16, buffer=nl.psum)
                for t in range(NTS):
                    nisa.nc_transpose(dst=pt[:, t * PMAX:(t + 1) * PMAX], data=pk_sb[:, t, :], engine=tens)
                pkT = take("pkt", pktbuf)
                nisa.tensor_copy(dst=pkT, src=pt, engine=act if rot["cp"] % 2 == 0 else vec)
                rot["cp"] += 1
                pkts.append(pkT)
            acc = take("a", abuf)
            for h in range(HEADS):
                ps = nl.ndarray((PMAX, SC), dtype=f32, buffer=nl.psum)
                for seg in range(s1):
                    for k0 in range(0, SC, ST):
                        if s1 == 1:
                            nisa.nc_matmul(dst=ps[:, k0:k0 + ST], stationary=qT[:, h, :],
                                           moving=pkts[seg][:, k0:k0 + ST], accumulate=False)
                        else:
                            nisa.nc_matmul(dst=ps[seg * R1:(seg + 1) * R1, k0:k0 + ST], stationary=qT[:, h, :],
                                           moving=pkts[seg][:, k0:k0 + ST], accumulate=False,
                                           tile_position=(0, seg * R1), tile_size=(PMAX, R1))
                r = take("r", rbuf)
                nisa.activation(dst=r, op=nl.relu, data=ps, scale=SC_SCALE)
                if h == 0:
                    nisa.tensor_scalar(dst=acc, data=r, op0=nl.multiply, operand0=w_sb[:, 0:1], engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=acc, data=r, op0=nl.multiply, operand0=w_sb[:, h:h + 1],
                                              op1=nl.add, operand1=acc)
            for seg in range(s1):
                nisa.dma_copy(dst=S.ap(pattern=[[Ppad, R1], [1, SC]], offset=srow(b0) * Ppad + seg * Lseg + c0),
                              src=acc[seg * R1:(seg + 1) * R1, :], engine=nisa.engine.sync, dge_mode=hw)

    # ------------------------------------------------------------------ phase 2: exact selection + packing
    lg = s2.bit_length() - 1  # partition p = r s2 + seg: row r = p >> lg
    ji = nl.ndarray((PMAX, W), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, W]], offset=0, channel_multiplier=0)
    jh = nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf)  # local pool index + 0.5
    nisa.tensor_scalar(dst=jh, data=ji, op0=nl.add, operand0=0.5, engine=vec)
    ones = nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf)  # the tie scan's multiplier
    nisa.memset(dst=ones, value=1.0)
    wb = nl.ndarray((PMAX, W), dtype=i32, buffer=nl.sbuf)  # 2^(j % 8)
    nisa.tensor_scalar(dst=wb, data=ji, op0=nl.bitwise_and, operand0=7, engine=vec)
    one_i = nl.ndarray((PMAX, W), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=one_i, value=1)
    nisa.tensor_tensor(dst=wb, data1=one_i, data2=wb, op=nl.left_shift, engine=vec)
    wpat = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wpat, src=wb, engine=vec)
    # same-row matrices: A[p', m] = (p' >> lg == m >> lg), U = A & (p' < m)
    mi = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=mi, pattern=[[1, PMAX]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=mi, data=mi, op0=nl.right_shift, operand0=lg, engine=vec)
    mf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mf, src=mi, engine=vec)
    pi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.right_shift, operand0=lg, engine=vec)
    pf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pf, src=pi, engine=vec)
    Af = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Af, data=mf, op0=nl.equal, operand0=pf, engine=vec)
    di = nl.ndarray((PMAX, PMAX), dtype=i32, buffer=nl.sbuf)  # m - p'
    nisa.iota(dst=di, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
    df = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=di, engine=vec)
    Uf = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=Uf, data=df, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=Af)

    if rows_t:
        # pack_rows_t's weights: Wr[r, m] = 2^(r % 8) if r // 8 == m (row r of the block, value m)
        rp = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=rp, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        r8 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r8, data=rp, op0=nl.right_shift, operand0=3, engine=vec)
        r8f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=r8f, src=r8, engine=vec)
        rb = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rb, data=rp, op0=nl.bitwise_and, operand0=7, engine=vec)
        one1 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=one1, value=1)
        nisa.tensor_tensor(dst=rb, data1=one1, data2=rb, op=nl.left_shift, engine=vec)
        rbf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rbf, src=rb, engine=vec)
        mc = nl.ndarray((PMAX, 16), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=mc, pattern=[[1, 16]], offset=0, channel_multiplier=0)
        mcf = nl.ndarray((PMAX, 16), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=mcf, src=mc, engine=vec)
        Wr = nl.ndarray((PMAX, 16), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=Wr, data=mcf, op0=nl.equal, operand0=r8f, op1=nl.multiply, operand1=rbf, engine=vec)
        blk_done = [0]

        def pack_block(blk):
            """Phase 3 for program-local unit blk (its mask complete in mslot[blk % 2]; global rows r0 .. r0 + UN of
            block g0 = r0 // 128: values m0 .. m0 + UN / 8): per chunk of n <= CH3 pools (K = n / 128 matmuls)
            partition i gets pools c0 + i K + c, c < K, so each partition stores K runs of UN / 8 values (one run of
            K * 16 when UN = 128): out[pool, m0 + m] = sum_r mask[r, pool] Wr[r, m] (exact: 0 / 1 x 2^k, sums < 256)."""
            msrc = mslot[blk % 2]
            r0 = row0p + blk * UN
            g0, m0, nm = r0 // PMAX, (r0 % PMAX) // 8, UN // 8
            for c0 in range(0, n_pools, CH3):
                n = min(CH3, n_pools - c0)
                Kc = n // PMAX
                mt = nl.ndarray((UN, PMAX, Kc), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=mt, src=msrc.ap(pattern=[[Ppad, UN], [Kc, PMAX], [1, Kc]], offset=c0),
                              engine=q_eng(), dge_mode=hw)
                ps = nl.ndarray((PMAX, Kc * nm), dtype=f32, buffer=nl.psum)
                for c in range(Kc):
                    nisa.nc_matmul(dst=ps[:, c * nm:(c + 1) * nm], stationary=mt[:, :, c], moving=Wr[0:UN, 0:nm],
                                   accumulate=False)
                ob = nl.ndarray((PMAX, Kc * nm), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=ps, engine=act)
                if nm == 16:
                    dpat = [[Kc * 16, PMAX], [1, Kc * 16]]
                else:
                    dpat = [[Kc * 16, PMAX], [16, Kc], [1, nm]]
                nisa.dma_copy(dst=packed.ap(pattern=dpat, offset=(g0 * n_pools + c0) * 16 + m0),
                              src=ob.reshape((PMAX, Kc, nm)) if nm != 16 else ob, engine=nisa.engine.sync,
                              dge_mode=hw)

    ng = nr_p // R2
    vbuf = [nl.ndarray((PMAX, groups, W), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    junk = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
    if topk:
        kernel_assert(s2 % TOPK_S2 == 0 and 16 * W < 65536, f"dsa_prefill_front_long(topk=1) needs the topk layout: "
                      f"s2 {s2}, W {W}")
        KC = TOPK // 16  # slots per partition holding a group's 512 candidates
        hbuf = [nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        cands = [[nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf) for _ in range(groups)] for _ in range(2)]
        cidx = nl.ndarray((PMAX, TOPK), dtype=nl.uint32, buffer=nl.sbuf)
        junkc = nl.ndarray((PMAX, KC), dtype=bf16, buffer=nl.sbuf)
    for gb in range(0, ng, groups):
        G = min(groups, ng - gb)
        vals = vbuf[(gb // groups) % 2]
        if topk:
            cand = cands[(gb // groups) % 2]
        a = nl.ndarray((PMAX, groups, 2), dtype=f32, buffer=nl.sbuf)
        for gi in range(G):
            rl = (gb + gi) * R2  # program-local first row of the group
            nisa.dma_copy(dst=vals[:, gi, :], src=S.ap(pattern=[[W, PMAX], [1, W]], offset=srow(rl) * Ppad),
                          engine=q_eng(), dge_mode=hw)
            nisa.dma_copy(dst=a[:, gi, :], src=aux2.ap(pattern=[[2, PMAX], [1, 2]], offset=(row0p + rl) * s2 * 2),
                          engine=q_eng(), dge_mode=hw)
            lim = nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
            nisa.tensor_scalar(dst=lim, data=jh, op0=nl.add, operand0=a[:, gi, 0:1], op1=nl.multiply,
                               operand1=-INF, engine=gps)
            nisa.scalar_tensor_tensor(dst=vals[:, gi, :], data=vals[:, gi, :], op0=nl.add, operand0=0.0,
                                      op1=nl.minimum, operand1=lim)
            if topk:  # the group's 512 largest truncated vals per 16-partition group (GpSimd)
                hb = hbuf[(gb + gi) % 2]
                nisa.tensor_copy(dst=hb, src=vals.view(bf16).reshape((PMAX, groups, W, 2))[:, gi, :, 1], engine=gps)
                nisa.topk(val_dst=cand[gi], idx_dst=cidx, src=hb, n=16 * W)
        # sign pass: L = 0 if count(vals >= 0) >= 512 (kth >= +0.0) else -1 (the image of key INT_MIN)
        cnt = nl.ndarray((PMAX, groups), dtype=f32, buffer=nl.sbuf)
        for gi in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=vals[:, gi, :], op0=nl.greater_equal, operand0=0.0,
                                      reduce_op=nl.add, reduce_res=cnt[:, gi:gi + 1])
        tot = _rowsum(cnt[:, 0:G], Af, G)
        L = nl.ndarray((PMAX, groups), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=L[:, 0:G], data=tot, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract,
                           operand1=1.0, engine=vec)
        for sh in range(30, -1, -1):
            thr = nl.ndarray((PMAX, groups), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=thr[:, 0:G], data=L[:, 0:G], op0=nl.bitwise_xor, operand0=1 << sh, engine=vec)
            thf = thr.view(f32)
            cnt = nl.ndarray((PMAX, groups), dtype=f32, buffer=nl.sbuf)
            for gi in range(G):
                if topk and sh >= 16:  # bits 30 .. 16 on the candidates (module docstring: same counts vs 512)
                    nisa.tensor_scalar_reduce(dst=junkc, data=cand[gi][:, 0:KC], op0=nl.greater_equal,
                                              operand0=thf[:, gi:gi + 1], reduce_op=nl.add,
                                              reduce_res=cnt[:, gi:gi + 1])
                    continue
                nisa.tensor_scalar_reduce(dst=junk, data=vals[:, gi, :], op0=nl.greater_equal,
                                          operand0=thf[:, gi:gi + 1], reduce_op=nl.add, reduce_res=cnt[:, gi:gi + 1])
            tot = _rowsum(cnt[:, 0:G], Af, G)
            dig = nl.ndarray((PMAX, groups), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dig[:, 0:G], data=tot, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.multiply,
                               operand1=float(1 << sh), engine=vec)  # 0 / 2^sh (exact in fp32 and int32)
            nisa.tensor_tensor(dst=L[:, 0:G], data1=L[:, 0:G], data2=dig[:, 0:G], op=nl.bitwise_xor, engine=vec)
        # rows with <= 512 visible pools: k-th = -inf (every visible pool is above it) and no ties
        msk = nl.ndarray((PMAX, groups), dtype=i32, buffer=nl.sbuf)  # -1 small, 0 not
        nisa.tensor_scalar(dst=msk[:, 0:G], data=a[:, 0:G, 1], op0=nl.multiply, operand0=-1.0, engine=vec)
        x = nl.ndarray((PMAX, groups), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=x[:, 0:G], data=L[:, 0:G], op0=nl.bitwise_xor, operand0=NINF_BITS, engine=vec)
        nisa.tensor_tensor(dst=x[:, 0:G], data1=x[:, 0:G], data2=msk[:, 0:G], op=nl.bitwise_and, engine=vec)
        nisa.tensor_tensor(dst=L[:, 0:G], data1=L[:, 0:G], data2=x[:, 0:G], op=nl.bitwise_xor, engine=vec)
        kf = L.view(f32)
        # ties: #above per row (A) and the earlier segments' ties per partition (U)
        cnt2 = nl.ndarray((PMAX, 2, groups), dtype=f32, buffer=nl.sbuf)
        gts, eqs = [], []
        for gi in range(G):
            gt = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=gt, data=vals[:, gi, :], op0=nl.greater, operand0=kf[:, gi:gi + 1],
                                      reduce_op=nl.add, reduce_res=cnt2[:, 0, gi:gi + 1])
            eq = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=eq, data=vals[:, gi, :], op0=nl.equal, operand0=kf[:, gi:gi + 1],
                                      reduce_op=nl.add, reduce_res=cnt2[:, 1, gi:gi + 1])
            gts.append(gt)
            eqs.append(eq)
        gtot = _rowsum(cnt2[:, 0, 0:G], Af, G)
        ex = _rowsum(cnt2[:, 1, 0:G], Uf, G)
        limt = nl.ndarray((PMAX, groups), dtype=f32, buffer=nl.sbuf)  # 512 - #above - earlier ties
        nisa.tensor_scalar(dst=limt[:, 0:G], data=gtot, op0=nl.subtract, operand0=float(TOPK), reverse0=True,
                           engine=vec)
        nisa.tensor_tensor(dst=limt[:, 0:G], data1=limt[:, 0:G], data2=ex, op=nl.subtract, engine=vec)
        ns = nl.ndarray((PMAX, groups), dtype=f32, buffer=nl.sbuf)  # 1 - small
        nisa.tensor_scalar(dst=ns[:, 0:G], data=a[:, 0:G, 1], op0=nl.subtract, operand0=1.0, reverse0=True,
                           engine=vec)
        nisa.scalar_tensor_tensor(dst=limt[:, 0:G], data=limt[:, 0:G], op0=nl.add, operand0=1.0, op1=nl.multiply,
                                  operand1=ns[:, 0:G])
        nisa.tensor_scalar(dst=limt[:, 0:G], data=limt[:, 0:G], op0=nl.subtract, operand0=1.0, engine=vec)
        for gi in range(G):
            rl = (gb + gi) * R2
            rank = nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf)  # inclusive tie count along the partition
            nisa.tensor_tensor_scan(dst=rank, data0=ones, data1=eqs[gi], initial=0.0, op0=nl.multiply, op1=nl.add)
            kt = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=kt, data=rank, op0=nl.less_equal, operand0=limt[:, gi:gi + 1],
                                      op1=nl.multiply, operand1=eqs[gi])
            fin = nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=fin, data1=gts[gi], data2=kt, op=nl.add, engine=vec)
            if rows_t:  # the 0 / 1 mask of rows rl .. rl + R2 to the block's slot (partition r s2 + seg: row r)
                nisa.dma_copy(dst=mslot[(rl // UN) % 2].ap(pattern=[[W, PMAX], [1, W]], offset=(rl % UN) * Ppad),
                              src=fin, engine=nisa.engine.sync, dge_mode=hw)
                continue
            nisa.tensor_tensor(dst=fin, data1=fin, data2=wpat, op=nl.multiply, engine=vec)
            pk8 = nl.ndarray((PMAX, W // 8), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=pk8, op=nl.add, data=fin.reshape((PMAX, W // 8, 8)), axis=2)
            nisa.dma_copy(dst=packed.ap(pattern=[[W // 8, PMAX], [1, W // 8]], offset=(row0p + rl) * (Ppad // 8)),
                          src=pk8, engine=nisa.engine.sync, dge_mode=hw)
        if rows_t:
            while (blk_done[0] + 1) * UN <= (gb + G) * R2:
                pack_block(blk_done[0])
                blk_done[0] += 1
    if debug:
        return packed, S
    return packed
