"""Exact radix top-k selection kernel for the QSA decode front (`qsa.indexer_select_radix`; see ops/qsa.md).

`qsa_topk_radix(x, gmat, lmat, k, compact="topk")`: x [R, NG] fp32 (the masked indexer scores `qsa._select` builds),
returns idx [R, k] int32 = the column ids of the k largest values of each row as a SET: ties at the k-th value resolve
to the lowest column ids (the set a stable descending sort keeps). compact="topk" (default) writes the ids in an
unspecified order; compact="nonzero" writes them ascending (slower). Plain function: the caller applies `nki.jit`
and launches it on the LNC grid (row tiles of 8 rows are split over the programs). Needs NG / 16 a power of 2 and
k % 16 == 0.

gmat / lmat [128, 128] bf16 constants (`select_consts`): gmat[p, q] = 1 iff p // 16 == q // 16 (sum over a row's
16 partitions, broadcast back to them); lmat[p, q] = 1 iff same group and p < q (exclusive prefix over a row's
partitions).

Algorithm, per tile of 8 rows (layout A: row r on partitions 16r..16r+15, n = NG / 16 columns each):
1. threshold: the k-th largest value t of each row, found bit by bit on the order-preserving unsigned key of the
   fp32 pattern (MSB first, 32 rounds). Round 31 decides the sign (count(x >= +0.0) >= k); after it the key ->
   float map is `bits = key ^ X` with a per-row constant X, so the probe pattern `Q ^ bit` is kept directly. A
   round is one VectorE compare-and-count over [128, n] (fp32 compares of real fp32 values: exact), a block-ones
   matmul for the row total (bf16 counts when n <= 256, exact; fp32 above) and two [128, 1] ops. The result is
   the largest t with count(x >= t) >= k, so count(x > t) < k. Every probe is a finite float or +inf/NaN above
   the largest finite value (count 0, correct); for finite inputs no probe lands below -inf.
2. mask = (x > t) + (x == t) * (tie rank <= k - count(x > t)), tie rank = inclusive running count of x == t along
   the row (in-partition cumulative count + exclusive prefix over the row's earlier partitions via lmat). Exactly
   k ones per row.
3. compaction, "topk": GpSimd `nisa.topk` over the bf16 0/1 mask (a row's 16 partitions are its 16-partition
   snake; exactly k ones, so the top-k is exactly the ones), snake slots mapped back to column ids with bit ops.
   "nonzero": the mask goes through an HBM scratch to layout B (row r on partition 16r) and
   `nisa.nonzero_with_count` writes ascending ids (21.8 us for 8 x 4096 on device vs 2.2 us for nisa.topk).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
PPR = 16  # partitions per row in layout A (one GpSimd core's partition group)
RT = PMAX // PPR  # rows per tile


def qsa_topk_radix(x, gmat, lmat, k, compact="topk"):
    R, NG = x.shape
    kernel_assert(NG % PPR == 0 and k <= NG, f"qsa_topk_radix needs NG % {PPR} == 0 and k <= NG, got {NG}, {k}")
    n = NG // PPR
    log_n = n.bit_length() - 1
    kernel_assert(n == 1 << log_n and k % PPR == 0, f"qsa_topk_radix needs NG / {PPR} a power of 2 and k % {PPR} == 0")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    n_tiles = (R + RT - 1) // RT
    out = nl.ndarray((R, k), dtype=nl.int32, buffer=nl.shared_hbm)
    outv = out.reshape((R * PPR, k // PPR))

    g_sb = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    l_sb = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=gmat, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    nisa.dma_copy(dst=l_sb, src=lmat, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    # per-partition counts (<= n) are exact in bf16 up to 256; wider partitions count in fp32 (fp32 matmul)
    cdt = nl.bfloat16 if n <= 256 else nl.float32
    if cdt != nl.bfloat16:
        g32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        l32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=g32, src=g_sb)
        nisa.tensor_copy(dst=l32, src=l_sb)
        g_sb, l_sb = g32, l32
    xv = x.reshape((R * PPR, n))
    kf = float(k)

    for t in range(p, n_tiles, nprog):
        r0 = t * RT
        rows = min(RT, R - r0)
        P = rows * PPR
        xa = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xa[0:P, :], src=xv[r0 * PPR:r0 * PPR + P, :], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync)
        junk = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        cnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
        tot = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.psum)
        q = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
        thr = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
        msk = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)

        # round 31: sign of the threshold. Q = 0 (t >= +0.0) or -1 (all-ones pattern: negative branch).
        nisa.tensor_scalar_reduce(dst=junk[0:P, :], data=xa[0:P, :], op0=nl.greater_equal, operand0=0.0,
                                  reduce_op=nl.add, reduce_res=cnt[0:P, :])
        nisa.nc_matmul(dst=tot[0:P, :], stationary=g_sb[0:P, 0:P], moving=cnt[0:P, :], accumulate=False)
        nisa.tensor_scalar(dst=q[0:P, :], data=tot[0:P, :], op0=nl.greater_equal, operand0=kf,
                           op1=nl.subtract, operand1=1.0)
        # the probe pattern thr_b = Q ^ bit_b is kept directly: with m = (count < k) * bit_b (the probe failed:
        # bit b of the key stays 0), Q' = thr_b ^ m and thr_{b-1} = (m ^ bit_{b-1}) ^ thr_b
        nisa.tensor_scalar(dst=thr[0:P, :], data=q[0:P, :], op0=nl.bitwise_xor, operand0=1 << 30)
        for b in range(30, -1, -1):
            nisa.tensor_scalar_reduce(dst=junk[0:P, :], data=xa[0:P, :], op0=nl.greater_equal,
                                      operand0=thr[0:P, :].view(nl.float32), reduce_op=nl.add,
                                      reduce_res=cnt[0:P, :])
            nisa.nc_matmul(dst=tot[0:P, :], stationary=g_sb[0:P, 0:P], moving=cnt[0:P, :], accumulate=False)
            nisa.tensor_scalar(dst=msk[0:P, :], data=tot[0:P, :], op0=nl.less, operand0=kf,
                               op1=nl.multiply, operand1=float(1 << b))
            if b > 0:
                nisa.scalar_tensor_tensor(dst=thr[0:P, :], data=msk[0:P, :], op0=nl.bitwise_xor,
                                          operand0=1 << (b - 1), op1=nl.bitwise_xor, operand1=thr[0:P, :])
            else:
                nisa.tensor_tensor(dst=q[0:P, :], data1=msk[0:P, :], data2=thr[0:P, :], op=nl.bitwise_xor)
        tf = q[0:P, :].view(nl.float32)

        # mask = (x > t) + (x == t) * (tie rank <= k - count(x > t))
        gt = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        gcnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=gt[0:P, :], data=xa[0:P, :], op0=nl.greater, operand0=tf,
                                  reduce_op=nl.add, reduce_res=gcnt[0:P, :])
        ecum = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_cumulative(dst=ecum[0:P, :], src=xa[0:P, :], op0=nl.equal, op1=nl.add, imm0=tf)
        ecnt = nl.ndarray((PMAX, 1), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ecnt[0:P, :], src=ecum[0:P, n - 1:n])
        gtot = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.psum)
        eoff = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=gtot[0:P, :], stationary=g_sb[0:P, 0:P], moving=gcnt[0:P, :], accumulate=False)
        nisa.nc_matmul(dst=eoff[0:P, :], stationary=l_sb[0:P, 0:P], moving=ecnt[0:P, :], accumulate=False)
        # allowed = k - gtot - eoff (ties of this partition with in-partition rank <= allowed are kept)
        allowed = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=allowed[0:P, :], data=gtot[0:P, :], op0=nl.subtract, operand0=kf, reverse0=True)
        nisa.tensor_tensor(dst=allowed[0:P, :], data1=allowed[0:P, :], data2=eoff[0:P, :], op=nl.subtract)
        eq = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq[0:P, :], data=xa[0:P, :], op0=nl.equal, operand0=tf)
        sel = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=sel[0:P, :], data=ecum[0:P, :], op0=nl.less_equal, operand0=allowed[0:P, :],
                                  op1=nl.multiply, operand1=eq[0:P, :])
        if compact == "topk":
            # GpSimd nisa.topk over the 0/1 mask (exactly k ones per row): row r's 16 partitions are its snake, so
            # snake slot s = f * 16 + c is column c * n + f; results land at partition j % 16, column j // 16
            selb = nl.ndarray((PMAX, n), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=selb[0:P, :], data1=sel[0:P, :], data2=gt[0:P, :], op=nl.add)
            kc = k // PPR
            tv = nl.ndarray((PMAX, k), dtype=nl.bfloat16, buffer=nl.sbuf)
            ti = nl.ndarray((PMAX, k), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=selb[0:P, :], n=NG)
            si = ti[0:P, 0:kc].view(nl.int32)
            hi = nl.ndarray((PMAX, kc), dtype=nl.int32, buffer=nl.sbuf)
            lo = nl.ndarray((PMAX, kc), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                               operand1=log_n)
            nisa.tensor_scalar(dst=lo[0:P, :], data=si, op0=nl.right_shift, operand0=4)
            nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo[0:P, :], op=nl.bitwise_or)
            # the output order is free (a set): row r's ids are written as its [16, k / 16] result block
            nisa.dma_copy(dst=outv[r0 * PPR:r0 * PPR + P, :], src=hi[0:P, :])
            continue
        nisa.tensor_tensor(dst=sel[0:P, :], data1=sel[0:P, :], data2=gt[0:P, :], op=nl.add)

        # layout B: row r on partition 16r (all NG columns), then GpSimd compaction
        mb = nl.ndarray((PMAX, NG), dtype=nl.float32, buffer=nl.sbuf)
        # via an HBM scratch (an SBUF -> SBUF DMA cannot change the partition count): sel [16 * rows, n] is the
        # row-major [rows, NG] mask; row r -> mb[16r, :]
        scr = nl.ndarray((RT * PPR, n), dtype=nl.float32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=scr[0:P, :], src=sel[0:P, :])
        scr_rows = scr.reshape((RT, NG))
        for r in range(rows):
            nisa.dma_copy(dst=mb[r * PPR:r * PPR + 1, :], src=scr_rows[r:r + 1, :])
        idx = nl.ndarray((PMAX, NG + 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=idx[0:P, :], src=mb[0:P, :], index_offset=0, padding_val=-1)
        for r in range(rows):
            nisa.dma_copy(dst=out[r0 + r:r0 + r + 1, :], src=idx[r * PPR:r * PPR + 1, 0:k])
    return out


def qsa_topk512(x, gmat, lmat):
    """`qsa_topk_radix` at the QSA budget (k = 512 groups), GpSimd top-k compaction (the wrapped entry point)."""
    return qsa_topk_radix(x, gmat, lmat, 512)


def select_consts(device=None):
    """(gmat, lmat) [128, 128] bf16 block constants of `qsa_topk_radix` (traceable torch ops)."""
    import torch

    p = torch.arange(PMAX, device=device)
    same = (p[:, None] // PPR) == (p[None, :] // PPR)
    return same.to(torch.bfloat16), (same & (p[:, None] < p[None, :])).to(torch.bfloat16)
