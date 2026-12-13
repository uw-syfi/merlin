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


def _count_consts(g_sb, l_sb, n):
    """(g_sb, l_sb, g_bf, cdt): the counting matmul constants of `_radix` for n columns per partition. Per-partition
    counts (<= n) are exact in bf16 up to 256; wider partitions count in fp32 (fp32 matmul)."""
    g_bf = g_sb
    cdt = nl.bfloat16 if n <= 256 else nl.float32
    if cdt != nl.bfloat16:
        g32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        l32 = nl.ndarray((PMAX, PMAX), dtype=cdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=g32, src=g_sb)
        nisa.tensor_copy(dst=l32, src=l_sb)
        g_sb, l_sb = g32, l32
    return g_sb, l_sb, g_bf, cdt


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
    vout = nl.ndarray((R, k), dtype=nl.float32, buffer=nl.shared_hbm) if values else None
    vc = _values_consts(k) if values else None
    cc = _count_consts(g_sb, l_sb, n)
    xv = x.reshape((R * PPR, n))

    for t in range(p, n_tiles, nprog):
        r0 = t * RT
        rows = min(RT, R - r0)
        P = rows * PPR
        xa = nl.ndarray((PMAX, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xa[0:P, :], src=xv[r0 * PPR:r0 * PPR + P, :], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync)
        _exact_tile(xa, cc, vc, out, vout, r0, rows, n, k)
    return (out, vout) if values else out


def _exact_tile(xa, cc, vc, out, vout, r0, rows, n, k):
    """One 8-row tile of `_radix` (module docstring steps 1-3, then `_values` when vout is given): xa [128, n] fp32
    holds rows r0 .. r0 + rows - 1 in layout A; writes their ids to out (and values to vout)."""
    g_sb, l_sb, g_bf, cdt = cc
    log_n = n.bit_length() - 1
    P = rows * PPR
    outv = out.reshape((out.shape[0] * PPR, k // PPR))
    kf = float(k)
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
    nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=selb[0:P, :], n=n * PPR)
    si = ti[0:P, 0:kc].view(nl.int32)
    hi = nl.ndarray((PMAX, kc), dtype=nl.int32, buffer=nl.sbuf)
    lo = nl.ndarray((PMAX, kc), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                       operand1=log_n)
    nisa.tensor_scalar(dst=lo[0:P, :], data=si, op0=nl.right_shift, operand0=4)
    nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo[0:P, :], op=nl.bitwise_or)
    # the output order is free (a set): row r's ids are written as its [16, k / 16] result block
    nisa.dma_copy(dst=outv[r0 * PPR:r0 * PPR + P, :], src=hi[0:P, :])
    if vout is not None:
        _values(vout, xa, hi, g_bf, vc, r0, rows, n, log_n, k)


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
    1. every id of row r on each of its 16 partitions: two 7-bit digits (three when NG > 16,384; bf16-exact), each
       spread to its column window by the block mask bm and summed over the row's partitions by a block-ones bf16
       matmul (one nonzero term);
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
    # 7-bit digits of the id, most significant first: two below 2^14 (NG <= 16,384), three up to 2^21 (NG 32,768:
    # the 16-chip layout's 262k bucket; two digits there wrapped every id >= 16,384 onto id - 16,384)
    for d, sh in enumerate((7, 0) if PPR * n <= 1 << 14 else (14, 7, 0)):
        nisa.tensor_scalar(dst=dg[0:P, :], data=hi[0:P, :], op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and,
                           operand1=127, engine=vec)
        nisa.tensor_copy(dst=dgb[0:P, :], src=dg[0:P, :], engine=vec)
        nisa.tensor_tensor(dst=D[0:P, :].reshape((P, PPR, kc)), data1=bm[0:P, :].reshape((P, PPR, kc)),
                           data2=dgb[0:P, :].expand_dim(1).broadcast(1, PPR), op=nl.multiply, engine=vec)
        ps = nl.ndarray((PMAX, k), dtype=f32, buffer=nl.psum)  # single pass, one bank
        nisa.nc_matmul(dst=ps[0:P, :], stationary=g_bf[0:P, 0:P], moving=D[0:P, :], accumulate=False)
        if d == 0:
            nisa.tensor_copy(dst=ida[0:P, :], src=ps[0:P, :], engine=vec)
        else:  # id = (.. digit * 128 + digit) < 2^21: exact in fp32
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
    g_sb, l_sb = _block_consts()
    return _radix(x, g_sb, l_sb, 512, values=True)


def _block_consts():
    """(g_sb, l_sb) [128, 128] bf16 = `select_consts` built in the kernel from `nisa.iota`."""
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
    return g_sb, l_sb


# ---- plan 34: bf16 prefilter + certified 16-bit radix (`qsa_topk512pf`)
TOPK_PF = 512
K2 = 768  # prefilter candidates per row
KC2 = K2 // PPR  # candidate ids per partition of a layout-A tile
H_COL = (PPR - 1) * KC2 + TOPK_PF // PPR - 1  # 751: sorted result 511 in a candidate row (j = 16 f + c at 48 c + f)
KMIN_COL = K2 - 1  # 767: sorted result 767
LOW_BITS = 16


def qsa_topk512pf(x):
    """`qsa_topk512v`'s contract (idx [R, 512] int32 as a set, vals [R, 512] fp32 = x[r, idx] bit-exact in the ids'
    order) through a bf16 prefilter (plan 34). Needs NG / 16 a power of 2 and NG >= 1,024.

    Per 8-row tile (layout A as `_radix` for the keys; candidate rows one per partition, "packed"):
    1. keys = the high 16 bits of x (a ScalarE copy of the fp32 tile's strided bf16 view: truncation, monotone
       non-decreasing in x; a flush of bf16 denormals to zero keeps it monotone);
    2. GpSimd `nisa.topk(sorted=True)` keeps the 768 largest keys (results j descending, ties unordered); their
       column ids go through a private HBM scratch to the packed rows (candidate j at column 48 (j % 16) + j // 16)
       and x is gathered there (`nc_n_gather` from the rows loaded one per partition);
    3. `pf_select`: certificate (H = key of result 511, kmin = key of result 767: if H is a normal float and
       H > kmin, every element outside the candidates has key <= kmin < H, the 512-th largest x t has key H (keys
       are monotone), so every x >= t, its ties included, is a candidate and t's high 16 bits are H's), the low 16
       bits of t by 16 binary passes over the 768 candidates (one compare-and-count per pass, one row per partition:
       no TensorE round trip), and the no-cut check #(x >= t) == 512;
    4. `pf_compact`: the selection x >= t compacted by a GpSimd `nisa.topk` over its 0/1 mask in layout A', ids and
       values gathered from the candidates;
    5. a tile with any row uncertified or cut reruns `_exact_tile` (today's 32-pass path, its rows reloaded) under a
       0/1-trip `nl.fori_loop`, rewriting its rows. The loops come after every tile's fast path: loop bodies are
       scheduling boundaries, so the fast paths stay one straight-line block whose engines overlap (j159).
    """
    g_sb, l_sb = _block_consts()
    return _radix_pf(x, g_sb, l_sb)


def qsa_topk512pf_probe(x):
    """Test / bench probe of `qsa_topk512pf`: (idx, vals, ok [R, 1] fp32) with the fallback disabled; ok = 1 marks the
    rows the prefilter decided (certified, no cut), whose (idx, vals) are exact. Not a served entry."""
    g_sb, l_sb = _block_consts()
    return _radix_pf(x, g_sb, l_sb, fallback=False, flags=True)


def pf_candidates(ka, rows, NG, row0, cid_h):
    """Step 2 for one 8-row group: ka [128, NG / 16] bf16 the keys in layout A (rows 0 .. rows - 1 of the group on 16
    partitions each) -> the column ids of each row's sorted top-768 keys written to the private HBM scratch cid_h
    [*, 48] int32 at rows 16 row0 .. (layout A: result j at row 16 r + j % 16, column j // 16; read back as one row of
    768, candidate j sits at column 48 (j % 16) + j // 16)."""
    i32, u32, bf16 = nl.int32, nl.uint32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    n = NG // PPR
    log_n = n.bit_length() - 1
    P = rows * PPR
    tv = nl.ndarray((PMAX, K2), dtype=bf16, buffer=nl.sbuf)
    ti = nl.ndarray((PMAX, K2), dtype=u32, buffer=nl.sbuf)
    nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=ka[0:P, :], n=NG, sorted=True)
    si = ti[0:P, 0:KC2].view(i32)
    hi = nl.ndarray((PMAX, KC2), dtype=i32, buffer=nl.sbuf)
    lo = nl.ndarray((PMAX, KC2), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi[0:P, :], data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                       operand1=log_n, engine=vec)
    nisa.tensor_scalar(dst=lo[0:P, :], data=si, op0=nl.right_shift, operand0=4, engine=vec)
    nisa.tensor_tensor(dst=hi[0:P, :], data1=hi[0:P, :], data2=lo[0:P, :], op=nl.bitwise_or, engine=vec)
    nisa.dma_copy(dst=cid_h[row0 * PPR:row0 * PPR + P, :], src=hi[0:P, :], dge_mode=hw, engine=nisa.engine.sync)


def pf_compact(sel, cv, cb, rows, row0, sel_h, pos_h, k):
    """Step 4: sel [*, 768] bf16 0/1 (exactly k ones on the rows `pf_select` passed), cv / cb [*, 768] fp32 values /
    int32 ids of the candidates, rows 0 .. rows - 1 one per partition -> (vals [*, k] fp32, ids [*, k] int32): the
    selected candidates, values bit copies, in an unspecified common order (garbage on rows not passed). The
    selection goes through the private HBM scratch sel_h [*, 768] bf16 to layout A' (a row's 768 on its 16 partitions
    x 48: one 16-partition snake), GpSimd `nisa.topk` (n = 768, k: the ones), snake slot s -> candidate
    48 (s % 16) + s // 16, positions through pos_h [* 16, k / 16] int32 back to the rows (scratch rows row0 ..)."""
    i32, u32, f32, bf16 = nl.int32, nl.uint32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    qs = (nisa.engine.sync, nisa.engine.scalar)
    kc = k // PPR
    sel_a = sel_h.reshape((sel_h.shape[0] * PPR, KC2))
    pos_r = pos_h.reshape((pos_h.shape[0] // PPR, k))
    nisa.dma_copy(dst=sel_h[row0:row0 + rows, :], src=sel[0:rows, :], dge_mode=hw, engine=qs[1])
    for i, a in enumerate(range(0, rows, RT)):
        ra = row0 + a
        P = min(RT, rows - a) * PPR
        sa = nl.ndarray((PMAX, KC2), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=sa[0:P, :], src=sel_a[ra * PPR:ra * PPR + P, :], dge_mode=hw, engine=qs[i % 2])
        tv = nl.ndarray((PMAX, k), dtype=bf16, buffer=nl.sbuf)
        ti = nl.ndarray((PMAX, k), dtype=u32, buffer=nl.sbuf)
        nisa.topk(val_dst=tv[0:P, :], idx_dst=ti[0:P, :], src=sa[0:P, :], n=K2)
        s2 = ti[0:P, 0:kc].view(i32)
        cs = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)  # s % 16
        nisa.tensor_scalar(dst=cs[0:P, :], data=s2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)
        pl = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)  # s // 16
        nisa.tensor_scalar(dst=pl[0:P, :], data=s2, op0=nl.right_shift, operand0=4, engine=vec)
        ph = nl.ndarray((PMAX, kc), dtype=i32, buffer=nl.sbuf)  # 48 (s % 16) + s // 16 (< 768: exact)
        nisa.scalar_tensor_tensor(dst=ph[0:P, :], data=cs[0:P, :], op0=nl.multiply, operand0=KC2, op1=nl.add,
                                  operand1=pl[0:P, :])
        nisa.dma_copy(dst=pos_h[ra * PPR:ra * PPR + P, :], src=ph[0:P, :], dge_mode=hw, engine=qs[(i + 1) % 2])
    pb = nl.ndarray((PMAX, k), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pb[0:rows, :], src=pos_r[row0:row0 + rows, :], dge_mode=hw, engine=qs[0])
    vals = nl.ndarray((PMAX, k), dtype=f32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=vals[0:rows, :], data=cv[0:rows, :], indices=pb[0:rows, :].view(u32))
    ids = nl.ndarray((PMAX, k), dtype=i32, buffer=nl.sbuf)
    nisa.nc_n_gather(dst=ids[0:rows, :], data=cb[0:rows, :], indices=pb[0:rows, :].view(u32))
    return vals, ids


def pf_flag(ok, rows, ones):
    """[1, 1] fp32: 1 if any of rows 0 .. rows - 1 has ok == 0 (counted by a ones matmul), else 0."""
    f32 = nl.float32
    vec = nisa.engine.vector
    fb = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=fb[0:rows, :], data=ok[0:rows, :], op0=nl.subtract, operand0=1.0, reverse0=True,
                       engine=vec)
    nfb = nl.ndarray((1, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=nfb, stationary=fb[0:rows, 0:1], moving=ones[0:rows, 0:1], accumulate=False)
    flf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=flf, data=nfb, op0=nl.greater, operand0=0.5, engine=vec)
    return flf


def pf_fallback_loops(flags, bodies, tpp):
    """Runs bodies[t] (this program's exact rerun of its tile t) under a runtime loop of trip max(flag_t over the LNC
    programs), t < tpp (the most tiles any program has; missing tiles run an empty body). Both cores must run each
    runtime loop the same number of times (a loop body's end is a core barrier, BIRSim NCC_ISIM264), so the flags meet
    by `nisa.sendrecv` (SBUF to SBUF, gemma_w4_kernel's exchange; an in-kernel shared-HBM row placed per program in
    trace order did not meet in BIRSim, NCC_ISIM019) and a tile reruns when either program's tile t needs it (an exact
    rerun is harmless). The loops follow every tile's fast path: loop bodies are scheduling boundaries (j159)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(nprog <= 2, f"pf_fallback_loops: at most 2 LNC programs, got {nprog}")
    fl = nl.ndarray((1, tpp), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=fl, value=0.0)
    for t, f in enumerate(flags):
        nisa.tensor_copy(dst=fl[0:1, t:t + 1], src=f, engine=vec)
    if nprog > 1:
        fo = nl.ndarray((1, tpp), dtype=f32, buffer=nl.sbuf)
        nisa.sendrecv(src=fl, dst=fo, send_to_rank=1 - p, recv_from_rank=1 - p, pipe_id=0)
        nisa.tensor_tensor(dst=fl, data1=fl, data2=fo, op=nl.maximum, engine=vec)
    fi = nl.ndarray((1, tpp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=fi, src=fl, engine=vec)

    def nop(_):
        z = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=z, value=0.0)

    for t in range(tpp):
        reg = nisa.register_alloc()
        nisa.register_load(dst=reg, src=fi[0:1, t:t + 1])
        nl.fori_loop(0, reg, bodies[t] if t < len(bodies) else nop)


def _radix_pf(x, g_sb, l_sb, fallback=True, flags=False):
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    qs = (nisa.engine.sync, nisa.engine.scalar)
    k = TOPK_PF
    R, NG = x.shape
    n = NG // PPR
    log_n = n.bit_length() - 1
    kernel_assert(NG % PPR == 0 and n == 1 << log_n and NG >= 2 * k,
                  f"qsa_topk512pf needs NG / {PPR} a power of 2 and NG >= {2 * k}, got {NG}")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    n_tiles = (R + RT - 1) // RT
    out = nl.ndarray((R, k), dtype=i32, buffer=nl.shared_hbm)
    vout = nl.ndarray((R, k), dtype=f32, buffer=nl.shared_hbm)
    okh = nl.ndarray((R, 1), dtype=f32, buffer=nl.shared_hbm) if flags else None
    cid_h = nl.ndarray((R * PPR, KC2), dtype=i32, buffer=nl.private_hbm)  # candidate ids, layout A
    cid_r = cid_h.reshape((R, K2))  # the same ids as one row per tile row
    sel_h = nl.ndarray((R, K2), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((R * PPR, k // PPR), dtype=i32, buffer=nl.private_hbm)
    xv = x.reshape((R * PPR, n))
    if fallback:
        vc = _values_consts(k)
        cc = _count_consts(g_sb, l_sb, n)
    ones = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    fls, fixes = [], []
    for t in range(p, n_tiles, nprog):
        r0 = t * RT
        rows = min(RT, R - r0)
        P = rows * PPR
        xa = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xa[0:P, :], src=xv[r0 * PPR:r0 * PPR + P, :], dge_mode=hw, engine=qs[0])
        xr = nl.ndarray((RT, NG), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr[0:rows, :], src=x[r0:r0 + rows, 0:NG], dge_mode=hw, engine=qs[1])
        kb = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=kb[0:P, :], data=xa.ap(pattern=[[2 * n, P], [2, n]], offset=1, dtype=bf16), op=nl.copy)
        pf_candidates(kb, rows, NG, r0, cid_h)
        cb = nl.ndarray((RT, K2), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cb[0:rows, :], src=cid_r[r0:r0 + rows, :], dge_mode=hw, engine=qs[0])
        cv = nl.ndarray((RT, K2), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=cv[0:rows, :], data=xr[0:rows, :], indices=cb[0:rows, :].view(nl.uint32))
        sel, ok = pf_select(cv, rows, k, bf16)
        vals, ids = pf_compact(sel, cv, cb, rows, r0, sel_h, pos_h, k)
        nisa.dma_copy(dst=out[r0:r0 + rows, :], src=ids[0:rows, :], dge_mode=hw, engine=qs[0])
        nisa.dma_copy(dst=vout[r0:r0 + rows, :], src=vals[0:rows, :], dge_mode=hw, engine=qs[1])
        if flags:
            nisa.dma_copy(dst=okh[r0:r0 + rows, :], src=ok[0:rows, 0:1], dge_mode=hw, engine=qs[0])
        if fallback:
            fls.append(pf_flag(ok, rows, ones))

            def fix(_, r0=r0, rows=rows):
                P = rows * PPR
                xa = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=xa[0:P, :], src=xv[r0 * PPR:r0 * PPR + P, :], dge_mode=hw, engine=qs[0])
                _exact_tile(xa, cc, vc, out, vout, r0, rows, n, k)
            fixes.append(fix)
    if fallback:
        pf_fallback_loops(fls, fixes, (n_tiles + nprog - 1) // nprog)
    return (out, vout, okh) if flags else (out, vout)


def pf_select(cv, P, k, sel_dtype):
    """Steps 3-5 of `qsa_topk512pf` on candidate rows (one row per partition, the first P partitions): cv [*, 768]
    fp32 = x at the sorted prefilter's results (result j at column 48 (j % 16) + j // 16) -> (sel [*, 768] sel_dtype
    = 1 where x >= t, ok [*, 1] fp32 = 1 where the row is certified and not cut, i.e. sel holds exactly its top-k
    set). Shared with the prefill front's K_A' (`qsa_sharded_front_nki.qsa_front_local512pf`)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    # 3. certificate: H normal and H > kmin
    hb = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hb[0:P, :], data=cv[0:P, H_COL:H_COL + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    kb2 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kb2[0:P, :], data=cv[0:P, KMIN_COL:KMIN_COL + 1].view(i32), op0=nl.bitwise_and,
                       operand0=-65536, engine=vec)
    ok = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ok[0:P, :], data1=hb[0:P, :].view(f32), data2=kb2[0:P, :].view(f32), op=nl.greater,
                       engine=vec)
    ex = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # H's biased exponent: 0 for +-0 and denormals
    nisa.tensor_scalar(dst=ex[0:P, :], data=hb[0:P, :], op0=nl.bitwise_and, operand0=0x7F800000,
                       op1=nl.right_shift, operand1=23, engine=vec)
    exf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exf[0:P, :], src=ex[0:P, :], engine=vec)
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=exf[0:P, :], op0=nl.greater, operand0=0.0,
                              op1=nl.multiply, operand1=ok[0:P, :])
    # 4. low 16 bits: thr = Q0 ^ L' with Q0 = H ^ (0xFFFF if H < 0) (L' ascending = t ascending)
    xm = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xm[0:P, :], data=hb[0:P, :].view(f32), op0=nl.less, operand0=0.0, op1=nl.multiply,
                       operand1=float((1 << LOW_BITS) - 1), engine=vec)
    thr = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=thr[0:P, :], data1=hb[0:P, :], data2=xm[0:P, :], op=nl.bitwise_xor, engine=vec)
    nisa.tensor_scalar(dst=thr[0:P, :], data=thr[0:P, :], op0=nl.bitwise_xor, operand0=1 << (LOW_BITS - 1),
                       engine=vec)
    junk = nl.ndarray((PMAX, K2), dtype=bf16, buffer=nl.sbuf)
    cnt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    msk = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    q = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    for b in range(LOW_BITS - 1, -1, -1):
        nisa.tensor_scalar_reduce(dst=junk[0:P, :], data=cv[0:P, :], op0=nl.greater_equal,
                                  operand0=thr[0:P, :].view(f32), reduce_op=nl.add, reduce_res=cnt[0:P, :])
        nisa.tensor_scalar(dst=msk[0:P, :], data=cnt[0:P, :], op0=nl.less, operand0=float(k),
                           op1=nl.multiply, operand1=float(1 << b), engine=vec)
        if b > 0:
            nisa.scalar_tensor_tensor(dst=thr[0:P, :], data=msk[0:P, :], op0=nl.bitwise_xor,
                                      operand0=1 << (b - 1), op1=nl.bitwise_xor, operand1=thr[0:P, :])
        else:
            nisa.tensor_tensor(dst=q[0:P, :], data1=msk[0:P, :], data2=thr[0:P, :], op=nl.bitwise_xor,
                               engine=vec)
    # 5. selection x >= t; no cut iff exactly 512 of them
    sel = nl.ndarray((PMAX, K2), dtype=sel_dtype, buffer=nl.sbuf)
    cge = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=sel[0:P, :], data=cv[0:P, :], op0=nl.greater_equal,
                              operand0=q[0:P, :].view(f32), reduce_op=nl.add, reduce_res=cge[0:P, :])
    nisa.scalar_tensor_tensor(dst=ok[0:P, :], data=cge[0:P, :], op0=nl.equal, operand0=float(k),
                              op1=nl.multiply, operand1=ok[0:P, :])
    return sel, ok


def select_consts(device=None):
    """(gmat, lmat) [128, 128] bf16 block constants of `qsa_topk_radix` (traceable torch ops)."""
    import torch

    p = torch.arange(PMAX, device=device)
    same = (p[:, None] // PPR) == (p[None, :] // PPR)
    return same.to(torch.bfloat16), (same & (p[:, None] < p[None, :])).to(torch.bfloat16)
