"""Exact radix top-k selection kernel for the QSA decode front (`qsa.indexer_select_radix`; see ops/qsa.md).

`qsa_topk_radix(x, gmat, lmat, k)`: x [R, NG] fp32 (the masked indexer scores `qsa._select` builds), returns
idx [R, k] int32 = the column ids of the k largest values of each row as a SET: ties at the k-th value resolve to the
lowest column ids (the set a stable descending sort keeps), written in an unspecified order. Plain function: the
caller applies `nki.jit` and launches it on the LNC grid (row tiles of 8 rows are split over the programs). Needs
NG / 16 a power of 2 and k % 16 == 0.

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
3. compaction: GpSimd `nisa.topk` over the bf16 0/1 mask (a row's 16 partitions are its 16-partition snake;
   exactly k ones, so the top-k is exactly the ones), snake slots mapped back to column ids with bit ops.
   (`nisa.nonzero_with_count` via an HBM scratch to one row per partition gives ascending ids but cost 21.8 us for
   8 x 4096 on device vs 2.2 us for nisa.topk; removed, qsa.md "Round 9b".)

`qsa_topk512v(x)` -> (idx, vals [R, 512] fp32 = x[r, idx], bit-exact, in the ids' order): the same selection plus the
values (the sharded decode front all-gathers them; a torch gather after the kernel cost 0.06 ms at 16 rows and 0.39 ms
at 64, j70), gathered in the kernel (`_values`: the ids spread over the row's partitions, a GpSimd gather inside each
partition, the owner partition's fp32 pattern moved as 4 bf16-exact bytes by TensorE). Its block constants come from
`nisa.iota` (no inputs).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
PPR = 16  # partitions per row in layout A (one GpSimd core's partition group)
RT = PMAX // PPR  # rows per tile


def qsa_topk_radix(x, gmat, lmat, k):
    g_sb = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    l_sb = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=gmat, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    nisa.dma_copy(dst=l_sb, src=lmat, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    return _radix(x, g_sb, l_sb, k, values=False)


def _radix(x, g_sb, l_sb, k, values):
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
    if values:
        vout = nl.ndarray((R, k), dtype=nl.float32, buffer=nl.shared_hbm)
        vc = _values_consts(k)
    g_bf = g_sb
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
        if values:
            _values(vout, xa, hi, g_bf, vc, r0, rows, n, log_n, k)
    return (out, vout) if values else out


def _values_consts(k):
    """Constants of `_values`: bm [128, k] bf16 = (p % 16 == c) at column c k / 16 + j, pm [128, 1] fp32 = p % 16,
    E [128, 8] bf16 = (p // 16 == r). (iota int32 -> fp32 copy -> fp32 compare: ergo `moe_tables_nki`'s form.)"""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    kc = k // PPR
    t = nl.ndarray((PMAX, k), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=t, pattern=[[-1, PPR], [0, kc]], offset=0, channel_multiplier=1)      # p - c
    nisa.tensor_scalar(dst=t, data=t, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)  # (p - c) mod 16
    tf = nl.ndarray((PMAX, k), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tf, src=t, engine=vec)
    bm = nl.ndarray((PMAX, k), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bm, data=tf, op0=nl.equal, operand0=0.0, engine=vec)
    pi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)                  # p
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
    pm = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pm, src=pi, engine=vec)
    e = nl.ndarray((PMAX, RT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=e, pattern=[[-PPR, RT]], offset=0, channel_multiplier=1)               # p - 16 r
    nisa.tensor_scalar(dst=e, data=e, op0=nl.right_shift, operand0=4, engine=vec)        # 0 iff p // 16 == r
    ef = nl.ndarray((PMAX, RT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ef, src=e, engine=vec)
    E = nl.ndarray((PMAX, RT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=E, data=ef, op0=nl.equal, operand0=0.0, engine=vec)
    # the per-tile work tiles, allocated once (a fixed SBUF footprint whatever the tile count)
    ws = {name: nl.ndarray(shape, dtype=dt, buffer=nl.sbuf) for name, shape, dt in (
        ("dg", (PMAX, kc), i32), ("dgb", (PMAX, kc), bf16), ("D", (PMAX, k), bf16), ("ida", (PMAX, k), f32),
        ("idi", (PMAX, k), i32), ("fi", (PMAX, k), i32), ("G", (PMAX, k), f32), ("ci", (PMAX, k), f32),
        ("Mi", (PMAX, k), i32), ("by", (PMAX, k), i32), ("Bb", (PMAX, k), bf16), ("acc", (RT, k), i32),
        ("part", (RT, k), i32))}
    return bm, pm, E, ws


def _values(vout, xa, hi, g_bf, vc, r0, rows, n, log_n, k):
    """vout[r0 + r, c kc + j] = x[r0 + r, hi[16 r + c, j]] (the ids' own output order), bit-exact:
    1. every id of row r on each of its 16 partitions: two 7-bit digits (bf16-exact), each spread to its column window
       by the block mask bm and summed over the row's partitions by a block-ones bf16 matmul (one nonzero term);
    2. G[16 r + c', i] = xa[16 r + c', id_i % n] (GpSimd gather inside each partition);
    3. G's bits masked to the owner partition c' = id_i // n of each id, the fp32 pattern moved as 4 bytes (bf16-exact),
       each summed over the row's partitions into row r's partition by the indicator matmul E (one nonzero term),
       reassembled.
    Bit ops keep dst dtype == src dtype (MLIR verifier); arithmetic never mixes input dtypes."""
    i32, u32, f32, bf16 = nl.int32, nl.uint32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    bm, pm, E, ws = vc
    kc = k // PPR
    P = rows * PPR
    dg, dgb, D, ida, idi, fi, G, ci, Mi, by, Bb, acc, part = (ws[n] for n in (
        "dg", "dgb", "D", "ida", "idi", "fi", "G", "ci", "Mi", "by", "Bb", "acc", "part"))
    for d, sh in enumerate((7, 0)):
        nisa.tensor_scalar(dst=dg[0:P, :], data=hi[0:P, :], op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                           operand1=127, engine=vec)
        nisa.tensor_copy(dst=dgb[0:P, :], src=dg[0:P, :], engine=vec)
        nisa.tensor_tensor(dst=D[0:P, :].reshape((P, PPR, kc)), data1=bm[0:P, :].reshape((P, PPR, kc)),
                           data2=dgb[0:P, :].expand_dim(1).broadcast(1, PPR), op=nl.multiply, engine=vec)
        ps = nl.ndarray((PMAX, k), dtype=f32, buffer=nl.psum)  # single pass, one bank
        nisa.nc_matmul(dst=ps[0:P, :], stationary=g_bf[0:P, 0:P], moving=D[0:P, :], accumulate=False)
        if d == 0:
            nisa.tensor_copy(dst=ida[0:P, :], src=ps[0:P, :], engine=vec)
        else:  # id = hi7 * 128 + lo7 < 2^14: exact in fp32
            nisa.scalar_tensor_tensor(dst=ida[0:P, :], data=ida[0:P, :], op0=nl.multiply, operand0=128.0,
                                      op1=nl.add, operand1=ps[0:P, :])
    nisa.tensor_copy(dst=idi[0:P, :], src=ida[0:P, :], engine=vec)
    nisa.tensor_scalar(dst=fi[0:P, :], data=idi[0:P, :], op0=nl.bitwise_and, operand0=n - 1, engine=vec)
    nisa.nc_n_gather(dst=G[0:P, :], data=xa[0:P, :], indices=fi[0:P, :].view(u32))
    nisa.tensor_scalar(dst=idi[0:P, :], data=idi[0:P, :], op0=nl.right_shift, operand0=log_n, engine=vec)
    nisa.tensor_copy(dst=ci[0:P, :], src=idi[0:P, :], engine=vec)
    # Mi = -1 (all bits) on the owner partition, else 0; G's bits masked in place (into idi)
    nisa.tensor_scalar(dst=Mi[0:P, :], data=ci[0:P, :], op0=nl.equal, operand0=pm[0:P, :], op1=nl.multiply,
                       operand1=-1.0, engine=vec)
    Gm = idi
    nisa.tensor_tensor(dst=Gm[0:P, :], data1=G[0:P, :].view(i32), data2=Mi[0:P, :], op=nl.bitwise_and, engine=vec)
    for d, sh in enumerate((24, 16, 8, 0)):
        nisa.tensor_scalar(dst=by[0:P, :], data=Gm[0:P, :], op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                           operand1=255, engine=vec)
        nisa.tensor_copy(dst=Bb[0:P, :], src=by[0:P, :], engine=vec)
        ps = nl.ndarray((RT, k), dtype=f32, buffer=nl.psum)  # single pass, one bank
        nisa.nc_matmul(dst=ps[0:rows, :], stationary=E[0:P, 0:rows], moving=Bb[0:P, :], accumulate=False)
        if d == 0:
            nisa.tensor_copy(dst=acc[0:rows, :], src=ps[0:rows, :], engine=vec)
        else:
            nisa.tensor_copy(dst=part[0:rows, :], src=ps[0:rows, :], engine=vec)
            nisa.scalar_tensor_tensor(dst=acc[0:rows, :], data=acc[0:rows, :], op0=nl.left_shift, operand0=8,
                                      op1=nl.bitwise_or, operand1=part[0:rows, :])
    nisa.dma_copy(dst=vout[r0:r0 + rows, :], src=acc[0:rows, :].view(f32))


def qsa_topk512(x, gmat, lmat):
    """`qsa_topk_radix` at the QSA budget (k = 512 groups), GpSimd top-k compaction (the wrapped entry point)."""
    return qsa_topk_radix(x, gmat, lmat, 512)


def qsa_topk512v(x):
    """`qsa_topk512` that also returns the values: (idx [R, 512] int32, vals [R, 512] fp32 = x[r, idx], bit-exact, in
    the ids' order); the block constants are built in the kernel (no inputs)."""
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
    g_sb = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)                           # same row group
    nisa.tensor_scalar(dst=g_sb, data=gqf, op0=nl.equal, operand0=gpf, engine=vec)
    lt = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)                             # p < q
    nisa.tensor_scalar(dst=lt, data=df, op0=nl.greater, operand0=0.0, engine=vec)
    l_sb = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=l_sb, data1=g_sb, data2=lt, op=nl.multiply, engine=vec)
    return _radix(x, g_sb, l_sb, 512, values=True)


def select_consts(device=None):
    """(gmat, lmat) [128, 128] bf16 block constants of `qsa_topk_radix` (traceable torch ops)."""
    import torch

    p = torch.arange(PMAX, device=device)
    same = (p[:, None] // PPR) == (p[None, :] // PPR)
    return same.to(torch.bfloat16), (same & (p[:, None] < p[None, :])).to(torch.bfloat16)
