"""Decode mHC kernels of the 64-rank latency decode layout (`decode_layout="l64"`, used by the C1 / C2 / C4 profiles
once the layout is wired in a later PR): every layer-boundary kernel takes the attention / FFN site's fp32 partial,
sums it over the ranks with an in-kernel all-reduce and, while the all-reduce is in flight, runs the previous boundary's
deferred Sinkhorn; then hc_post and the next block's hc_pre + RMS norm without its Sinkhorn.

Provenance: glm5-trn2 `glmflash/neuron/ops/mhc_l64_nki.py` at 00974375, served kernels only.

A decode block (one launch per mHC site: the FFN block's hc_post folds into the next layer's boundary kernel):
    entry     hc_pre_norm20z_tkg(streams, fnT, cst, nw) -> (h, coefz)
    boundary  gpost_pre_norm20z_tkg(part, streams, coefz_prev, fnT, cst, nw) -> (streams2, h, coefz)
    end       gpost20_tkg(part, streams, coefz_prev) -> streams2
    MTP layer gsum_tkg(part) -> y [N, D] fp32: the all-reduce alone
    self-test comb20_tkg(coefz) -> coef: the deferred Sinkhorn alone (the startup self-test l64_mhc checks the
              kernels' streams against hc_post on these coefficients)
coefz [128, N, 24] fp32 (replicated on the partitions) holds pre | post | the RAW comb logits z [i, j]; the kernel that
consumes it runs the Sinkhorn (`mhc_nki._sinkhorn20`: fused20's instructions on the same values). part [N, D] fp32 is
this rank's partial of the site's output; `make_gather_kernels(n)` sums ranks 0..n-1 (the attention site n 32: its two
TP32 halves hold the same partials; the FFN n 64).

A boundary kernel in program order:
  1. issue `nki.collectives.all_reduce(add)` of part within replica groups of n contiguous ranks into shared HBM. N 1:
     the row-major [1, D]; N > 1: the column-block-major buffer (element (n, d) at (d // AR_BQ, n, d % AR_BQ), one
     HBM -> HBM DMA), whose every power-of-two split holds whole column blocks of every row, so a row's reduction
     order depends neither on its position nor on its batch mates;
  2. the previous boundary's Sinkhorn on coefz_prev (VectorE; no dependency on the collective's DMAs, so the engines
     overlap them). N 2..4: row n on partitions 32 n .. 32 n + 31, ONE Sinkhorn on [128, 1, 5, 5] and an exact
     selection-matmul broadcast (bitwise the replicated `_sinkhorn20`, whose cost grows with N);
  3. the sum read into SBUF; hc_post on VectorE with the four y-independent products comb[j] x x_j issued first;
  4. (boundary only) the next block's hc_pre on the new streams ob: the projection of ob itself with the RMS scale
     folded into z = (mix * rs) * scale + base (TensorE streams the projection while the statistics run elsewhere),
     and the block norm in Gram form: G_jl = sum_d x_j,d x_l,d is built in the projection's window, so once pre exists
     r = rsqrt(pre^T G pre / D + eps) is three tiny ops and only xn = bf16(col * r), h = bf16(xn * w) follow the
     collapse. N 1: projection block 8, rs from trace(G) / (4 D); N > 1: projection block 16 (8 above 8 rows), rs per
     row off VectorE, the projection diagonal extracted in two stages (block column, then row).

Numerics: the new streams and the block end's output are bitwise fused20's (`mhc_nki.hc_post_pre_norm20_tkg` /
`hc_post20_tkg` on the summed partial and the same coefficients); h and the coefficients are not: the projection skips
the bf16 rounding of the normalized streams and r is the RMS of the fp32 collapsed row, both closer to the fp32
reference (mhc_nki.md "Latency layout (l64) boundary kernels"). r's quadratic form loses relative precision when the
streams cancel in the collapse (|col| << |x|), which mHC's positive mixes do not do. The fp32 sum's order is the
collective's: fixed, the same on every rank. Static DMAs only.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .mhc_nki import (EPS, HC, HC_EPS, N_MAX, NC, PMAX, _collapse20, _collapse_g, _diag_mask, _load_pre_consts20,
                      _norm_rows_g, _pre_mix20, _pre_setup20, _sinkhorn20, _split3, _store_coef20)

WORLD = 64
AR_BQ = 16  # column block of the N > 1 all-reduce buffer (<= the block end's Q: 16 per LNC2 program half)
N1_B = 8  # projection block at N 1
NX_B = 16  # projection block at N > 1 (halved while N * B > 128)
GP = 32  # partitions per row of the spread Sinkhorn


def _name(f, name: str):
    """Name a factory-made kernel: __name__ AND __qualname__. libtorch_neuronx_lite's NKI compile-cache key covers the
    entry's file, __qualname__, source and argument shapes, not its closure: without distinct names every n of
    `make_gather_kernels` would reuse the first one compiled in the process."""
    f.__name__ = f.__qualname__ = name
    return f


# ------------------------------------------------------------------------------------------------- the block entry
def _store_coef_z(coef, cf, z, N, p, Ph):
    """coef[part, n] = pre | post | z_comb [i, j] (raw logits) for program p's partitions (two DMAs)."""
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [1, 2 * HC]], offset=p * Ph * N * NC),
                  src=cf[p * Ph:(p + 1) * Ph, :, 0:2, :])
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [HC, HC], [1, HC]], offset=p * Ph * N * NC + 2 * HC),
                  src=z[p * Ph:(p + 1) * Ph, :, 2:NC // HC, :])


def hc_pre_norm20z_tkg(streams, fnT, cst, nw):
    """`mhc_nki.hc_pre_norm20_tkg` without the Sinkhorn -> (h [N, D] bf16, coefz [128, N, 24] fp32: pre | post |
    z_comb). h and pre | post are bitwise fused20's; the first boundary kernel runs the Sinkhorn."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                  f"hc_pre_norm20z_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (PMAX, 2 * NC)
                  and tuple(nw.shape) == (D,), f"fnT / cst / nw shapes {tuple(fnT.shape)} / {tuple(cst.shape)} / "
                  f"{tuple(nw.shape)}")
    bf16 = streams.dtype
    Ph = PMAX // nprog

    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    fw, cs = _load_pre_consts20(fnT, cst, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones, mask = _pre_setup20(N, K)

    z, cf = _pre_mix20(xs, fw, cs, ones, mask, N, D, K)
    _store_coef_z(coef, cf, z, N, p, Ph)
    cb16 = _collapse_g(xs, cf, N, Q)
    hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    return h, coef


# ---------------------------------------------------------------------------------------- the in-kernel all-reduce
def _all_reduce_issue(part, N, D, Q, off, world, n):
    """Issue the all-reduce (add) of this rank's fp32 partial part [N, D] within replica groups of n contiguous ranks
    and return finish() -> ys [128, N, Q] fp32, ys[pp, r, q] = the sum's column off + pp Q + q of row r (call it after
    the work that should overlap the collective)."""
    f32 = nl.float32
    n = min(n, world)
    grp = ncc.ReplicaGroup.from_partition_op(world, ncc.rg_partition_op.div, n)
    if N > 1:  # the column-block-major buffer: a row's reduction order independent of its position and mates
        bq = AR_BQ
        kernel_assert(Q % bq == 0 and off % bq == 0 and D % bq == 0, f"AR_BQ {bq} must divide Q {Q} / off {off}")
        blk = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)  # element (n, d) at (d // bq, n, d % bq)
        nisa.dma_copy(dst=blk.ap(pattern=[[bq, N], [N * bq, D // bq], [1, bq]], offset=0),
                      src=part.ap(pattern=[[D, N], [bq, D // bq], [1, bq]], offset=0))
        yb = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)
        ncc.all_reduce(srcs=[blk], dsts=[yb], replica_group=grp, op=nl.add)

        def finish_blk():
            ys = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ys.reshape((PMAX, N, Q // bq, bq)),
                          src=yb.ap(pattern=[[Q * N, PMAX], [bq, N], [N * bq, Q // bq], [1, bq]], offset=off * N))
            return ys

        return finish_blk
    yh = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)
    ncc.all_reduce(srcs=[part], dsts=[yh], replica_group=grp, op=nl.add)

    def finish():
        ys = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ys, src=yh.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=off))
        return ys

    return finish


# -------------------------------------------------------------------------------- the deferred Sinkhorn and hc_post
def _load_coefz(coefz, N):
    """coefz [128, N, 24] (pre | post | z_comb) -> [128, N, 6, 4] fp32 on every partition."""
    t = nl.ndarray((PMAX, N, NC // HC, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=coefz.ap(pattern=[[N * NC, PMAX], [NC, N], [HC, NC // HC], [1, HC]], offset=0))
    return t


def _sinkhorn20_spread(t, N):
    """`_sinkhorn20(t, N)` (t [128, N, 6, 4] replicated) for 1 < N <= 4 with row n on partitions GP n .. GP n + GP - 1
    -> c5 [128, N, 5, 5] fp32, bitwise `_sinkhorn20`'s: ONE `_sinkhorn20` on [128, 1, 5, 5] (each partition its row's
    values), then every row's comb on every partition by one exact selection matmul (stationary ones, moving the
    `_split3` parts of each row masked to partition GP n: one nonzero product per output) and the parts' fp32 sum."""
    kernel_assert(1 < N <= 4, f"_sinkhorn20_spread needs 1 < N <= 4: {N}")
    f32, bf16 = nl.float32, nl.bfloat16
    G = NC // HC
    W = (HC + 1) * (HC + 1)
    tg = nl.ndarray((PMAX, 1, G, HC), dtype=f32, buffer=nl.sbuf)
    for n in range(PMAX // GP):  # group n <- row min(n, N - 1) (the same partitions of the replicated t)
        nisa.tensor_copy(dst=tg[n * GP:(n + 1) * GP, 0, :, :], src=t[n * GP:(n + 1) * GP, min(n, N - 1), :, :],
                         engine=nisa.engine.vector)
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=nisa.engine.gpsimd)
    cg = _sinkhorn20(tg, 1)  # [128, 1, 5, 5]: row n's comb on partitions GP n ..
    p3 = nl.ndarray((PMAX, 3, W), dtype=bf16, buffer=nl.sbuf)
    _split3([p3[:, 0, :], p3[:, 1, :], p3[:, 2, :]], cg.reshape((PMAX, W)),
            nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf))
    s01 = nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf)  # s01[k, n] = (k == GP n)
    nisa.affine_select(dst=s01, pattern=[[-GP, N]], channel_multiplier=1, on_true_tile=ones[:, 0:N],
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    mv = nl.ndarray((PMAX, 3, N, W), dtype=bf16, buffer=nl.sbuf)  # mv[k, i, n, w] = part_i[k, w] (k == GP n)
    nisa.tensor_tensor(dst=mv, data1=p3.expand_dim(2).broadcast(2, N),
                       data2=s01.expand_dim(1).broadcast(1, 3).expand_dim(3).broadcast(3, W), op=nl.multiply,
                       engine=nisa.engine.vector)
    ps1 = nl.ndarray((PMAX, 3, N, W), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps1.reshape((PMAX, 3 * N * W)), stationary=ones, moving=mv.reshape((PMAX, 3 * N * W)),
                   accumulate=False)
    c5 = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.sbuf)
    cv = c5.reshape((PMAX, N, W))
    nisa.tensor_copy(dst=cv, src=ps1[:, 0, :, :], engine=nisa.engine.vector)  # (VectorE reads one PSUM operand)
    nisa.tensor_tensor(dst=cv, data1=cv, data2=ps1[:, 1, :, :], op=nl.add, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=cv, data1=cv, data2=ps1[:, 2, :, :], op=nl.add, engine=nisa.engine.vector)
    return c5


def _sink(t, N):
    """The deferred Sinkhorn: `_sinkhorn20_spread` at 1 < N <= 4 rows, else `_sinkhorn20` (N 1 and N > 4)."""
    return _sinkhorn20_spread(t, N) if 1 < N <= 4 else _sinkhorn20(t, N)


def _post_mix_c5(ys, xs, t, c5, N, Q):
    """`mhc_nki._post_mix` reading post from t [128, N, 6, 4] (row 1) and comb [j, i] from the Sinkhorn tile c5, with
    the four comb x x_j products (independent of y) first, so they run while the sum is in flight; then acc = y x post
    and acc += p_0 .. p_3 in `_post_mix`'s order: the same fp32 instructions on the same values."""
    f32, bf16 = nl.float32, xs.dtype
    tjs = [nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf) for _ in range(HC)]
    for j in range(HC):
        nisa.tensor_tensor(dst=tjs[j], data1=xs[:, :, j, :].expand_dim(2).broadcast(2, HC),
                           data2=c5[:, :, j, 0:HC].expand_dim(3).broadcast(3, Q), op=nl.multiply,
                           engine=nisa.engine.vector)
    acc = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    ob = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=ys.expand_dim(2).broadcast(2, HC),
                       data2=t[:, :, 1, :].expand_dim(3).broadcast(3, Q), op=nl.multiply, engine=nisa.engine.vector)
    for j in range(HC):
        nisa.tensor_tensor(dst=ob if j == HC - 1 else acc, data1=acc, data2=tjs[j], op=nl.add,
                           engine=nisa.engine.vector)
    return ob


# ------------------------------------------------------------------------ the next block's hc_pre + norm at N == 1
def _eye_hc():
    """[128, 16] fp32: 1 where j == l of the [4, 4] pattern, else 0 (affine_select, GpSimd)."""
    one = nl.ndarray((PMAX, HC * HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    ey = nl.ndarray((PMAX, HC * HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=ey, pattern=[[1, HC], [-1, HC]], channel_multiplier=0, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    return ey


def _gram(ob, ones, Q):
    """Gs [128, 16] fp32 PSUM, replicated: G_jl = sum over all partitions and q of ob[p, 0, j, q] * ob[p, 0, l, q]
    (VectorE exact bf16 products, fp32 per-partition reduce over q, `_split3` + 3 ones matmuls)."""
    f32, bf16 = nl.float32, ob.dtype
    x = ob[:, 0, :, :]  # [128, 4, Q]
    pr = nl.ndarray((PMAX, HC, HC, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pr, data1=x.expand_dim(2).broadcast(2, HC), data2=x.expand_dim(1).broadcast(1, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    gp = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gp.reshape((PMAX, HC, HC)), op=nl.add, data=pr, axis=3)
    gs = [nl.ndarray((PMAX, HC * HC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(gs, gp, nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf))
    ps_g = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_g, stationary=ones, moving=gs[i], accumulate=i > 0)
    return ps_g


def _pre_mix1(ob, fw, cs, ones, mask, eye, D, K):
    """hc_pre's mix at N 1 from the bf16 streams ob [128, 1, 4, Q] with rs folded into z: the projection of ob itself
    (block N1_B; first in TensorE's program order), the Gram of ob in the projection's window, rs = rsqrt(trace(G) /
    (4 D) + eps), z = (mix * rs) * scale + base; the diagonal broadcast and pre / post as `mhc_nki._pre_mix20`.
    Returns (z, cf, Gs)."""
    N, B = 1, N1_B
    kernel_assert(K % B == 0, f"_pre_mix1 needs B | K: {B}, {K}")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    Q = D // PMAX
    NB = N * B
    xv = ob.reshape((PMAX, K))  # [part, k], k = stream * Q + q

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xv[:, b * B:(b + 1) * B], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)

    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    gs = _gram(ob, ones, Q)
    # rs: sum_jl G_jl [j == l] / (4 D) (an exact power-of-two scale) as one product + add-reduce
    tr = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.multiply,
                              operand1=eye, reduce_op=nl.add, reduce_res=tr[:, 0:1])
    nisa.tensor_scalar(dst=rs, data=tr, op0=nl.add, operand0=EPS, engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)

    dg = nl.ndarray((NB, N, NC, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)).expand_dim(1).broadcast(1, N), data2=mask,
                       op=nl.multiply, engine=nisa.engine.vector)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pt, op=nl.add, data=dg, axis=3)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    z2 = z.reshape((PMAX, NC))
    nisa.scalar_tensor_tensor(dst=z2, data=ps_m[:, 0, :], op0=nl.multiply, operand0=rs[:, 0:1], op1=nl.multiply,
                              operand1=cs[:, NC:2 * NC])
    nisa.tensor_tensor(dst=z2, data1=z2, data2=cs[:, 0:NC], op=nl.add, engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf, gs


def _collapse_norm_gram(ob, cf, gs, nwt, Q, D):
    """N 1: `mhc_nki._collapse20` and the block norm with r = rsqrt(pre^T G pre / D + eps) (the fp32 col's RMS), the r
    chain interleaved with the collapse in VectorE program order (pp, c0, q, c1..c3; GpSimd eps-add + rsqrt), then
    xn = bf16(cb16 * r), h = bf16(xn * w) -> (hb [128, 1, Q] bf16, r [128, 1] fp32)."""
    f32, bf16 = nl.float32, ob.dtype
    pre = cf[:, 0, 0, :]  # [128, 4]
    pp = nl.ndarray((PMAX, HC, HC), dtype=f32, buffer=nl.sbuf)  # pre_j * pre_l
    nisa.tensor_tensor(dst=pp, data1=pre.expand_dim(2).broadcast(2, HC), data2=pre.expand_dim(1).broadcast(1, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    acc = nl.ndarray((PMAX, Q), dtype=f32, buffer=nl.sbuf)
    cb16 = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    x2 = ob[:, 0, :, :]
    nisa.tensor_scalar(dst=acc, data=x2[:, 0, :], op0=nl.multiply, operand0=cf[:, 0, 0, 0:1],
                       engine=nisa.engine.vector)
    q = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # sum_jl G_jl / D * pp_jl (1 / D: exact)
    junk = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / D, op1=nl.multiply,
                              operand1=pp.reshape((PMAX, HC * HC)), reduce_op=nl.add, reduce_res=q)
    rs = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=q, op0=nl.add, operand0=EPS, engine=nisa.engine.gpsimd)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    for j in range(1, HC):
        nisa.scalar_tensor_tensor(dst=cb16[:, 0, :] if j == HC - 1 else acc, data=x2[:, j, :], op0=nl.multiply,
                                  operand0=cf[:, 0, 0, j:j + 1], op1=nl.add, operand1=acc)
    xn = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, 1), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb, rs


# ------------------------------------------------------------------------- the next block's hc_pre + norm at N > 1
def _nx_block(N):
    b = NX_B
    while N * b > PMAX:
        b //= 2
    return b


def _gram_n(ob, ones, N, Q):
    """Gs [128, N, 16] fp32 PSUM, replicated: `_gram` per row."""
    f32, bf16 = nl.float32, ob.dtype
    pr = nl.ndarray((PMAX, N, HC, HC, Q), dtype=f32, buffer=nl.sbuf)
    for n in range(N):  # (an instruction's free pattern has at most 3 dimensions)
        x = ob[:, n, :, :]
        nisa.tensor_tensor(dst=pr[:, n, :, :, :], data1=x.expand_dim(2).broadcast(2, HC),
                           data2=x.expand_dim(1).broadcast(1, HC), op=nl.multiply, engine=nisa.engine.vector)
    gp = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gp.reshape((PMAX, N * HC * HC)), op=nl.add,
                       data=pr.reshape((PMAX, N * HC * HC, Q)), axis=2)
    gs = [nl.ndarray((PMAX, N * HC * HC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(gs, gp.reshape((PMAX, N * HC * HC)), nl.ndarray((PMAX, N * HC * HC), dtype=f32, buffer=nl.sbuf))
    ps_g = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_g.reshape((PMAX, N * HC * HC)), stationary=ones, moving=gs[i], accumulate=i > 0)
    return ps_g


def _diag_masks_n(N, B):
    """The projection diagonal in two stages: mi [N B, 24, B] fp32 = 1 where partition // N == i' (the block column of
    the row's k), mn [N B, N] fp32 = 1 where partition % N == n (the row); GpSimd, built while the DMAs run.
    `mhc_nki._diag_mask(N, B)` = mi x mn (broadcast)."""
    NB = N * B
    f32 = nl.float32
    one = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0, engine=nisa.engine.gpsimd)
    m1 = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    m2 = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    nisa.affine_select(dst=m1, pattern=[[0, NC], [-N, B]], channel_multiplier=1, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
    nisa.affine_select(dst=m2, pattern=[[0, NC], [-N, B]], channel_multiplier=1, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-N)
    nisa.tensor_tensor(dst=m1, data1=m1, data2=m2, op=nl.subtract, engine=nisa.engine.gpsimd)
    o2 = nl.ndarray((NB, B * N), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=o2, value=1.0, engine=nisa.engine.gpsimd)
    mb = nl.ndarray((NB, B * N), dtype=f32, buffer=nl.sbuf)  # (partition == i'' N + n)
    nisa.affine_select(dst=mb, pattern=[[-N, B], [-1, N]], channel_multiplier=1, on_true_tile=o2,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    mn = nl.ndarray((NB, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mn, op=nl.add, data=mb.reshape((NB, B, N)).permute((0, 2, 1)), axis=2)
    return m1.reshape((NB, NC, B)), mn


def _pre_mix_n(ob, fw, cs, ones, masks, N, D, K, B):
    """`_pre_mix1` for N rows: the projection of ob [128, N, 4, Q] itself (its [part, (k, n)] copy: half on ScalarE,
    half on GpSimd, exact), rs[n] = rsqrt(sum ob_n^2 / (4 D) + eps) off VectorE, the Gram per row (for the block
    norm), the diagonal in two stages (`_diag_masks_n`), z = (mix * rs) * scale + base. Returns (z, cf, Gs)."""
    kernel_assert(K % B == 0 and N * B <= PMAX and K % 2 == 0,
                  f"_pre_mix_n: B {B} must divide K {K}, N B <= 128 (N {N})")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    Q = D // PMAX
    NB = N * B
    mi, mn = masks

    xT = nl.ndarray((PMAX, K * N), dtype=bf16, buffer=nl.sbuf)  # [part, (k, n)] (a matmul's stationary has ONE
    #   free dimension: ob's [128, N, B] view is rejected by the BIR verifier)
    xv, x3 = ob.reshape((PMAX, N, K)), xT.reshape((PMAX, K, N))
    Kh = K // 2
    nisa.tensor_copy(dst=x3[:, 0:Kh, :], src=xv[:, :, 0:Kh].permute((0, 2, 1)), engine=nisa.engine.scalar)
    nisa.tensor_copy(dst=x3[:, Kh:K, :], src=xv[:, :, Kh:K].permute((0, 2, 1)), engine=nisa.engine.gpsimd)

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)  # [(i, n), i', c]
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xT[:, b * B * N:(b + 1) * B * N], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)
    # rs per row off VectorE: ScalarE square + add-reduce per row, the exact cross-partition sum (split3 on GpSimd,
    # 3 ones matmuls), ScalarE multiply-add, GpSimd rsqrt (VectorE builds the Gram meanwhile)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.square, data=xv[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    tmp = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sp[0], src=ss, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=tmp, data1=ss, data2=sp[0], op=nl.subtract, engine=nisa.engine.gpsimd)
    nisa.tensor_copy(dst=sp[1], src=tmp, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=sp[2], data1=tmp, data2=sp[1], op=nl.subtract, engine=nisa.engine.gpsimd)
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    gs = _gram_n(ob, ones, N, Q)

    dg = nl.ndarray((NB, NC, B), dtype=f32, buffer=nl.sbuf)  # ps_o[(i, n'), i', c] [i == i']
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)), data2=mi, op=nl.multiply, engine=nisa.engine.vector)
    p1 = nl.ndarray((NB, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=p1, op=nl.add, data=dg, axis=2)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)  # row (i, n')'s partial of mix[n'], 0 for n != n'
    nisa.tensor_tensor(dst=pt, data1=p1.expand_dim(1).broadcast(1, N), data2=mn.expand_dim(2).broadcast(2, NC),
                       op=nl.multiply, engine=nisa.engine.vector)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    zv = z.reshape((PMAX, N, NC))
    nisa.tensor_tensor(dst=zv, data1=ps_m, data2=rs.expand_dim(2).broadcast(2, NC), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, NC:2 * NC].expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, 0:NC].expand_dim(1).broadcast(1, N), op=nl.add,
                       engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf, gs


def _collapse_norm_gram_n(ob, cf, gs, nwt, N, Q, D):
    """`_collapse_norm_gram` for N rows: r[n] = rsqrt(pre_n^T G_n pre_n / D + eps), the collapse
    (`mhc_nki._collapse20`), xn = bf16(cb16 r), h = bf16(xn w) -> hb [128, N, Q] bf16."""
    f32, bf16 = nl.float32, ob.dtype
    pre = cf[:, :, 0, :]  # [128, N, 4]
    pp = nl.ndarray((PMAX, N, HC, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pp, data1=pre.expand_dim(3).broadcast(3, HC), data2=pre.expand_dim(2).broadcast(2, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    junk = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / D, op1=nl.multiply,
                              operand1=pp.reshape((PMAX, N, HC * HC)))
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=junk, axis=2)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.add, operand0=EPS, engine=nisa.engine.gpsimd)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    cb16 = _collapse20(ob, cf, N, Q)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb


# ------------------------------------------------------------------------------------------------ the kernel sets
def make_gather_kernels(n: int, world: int = WORLD):
    """(gpost_pre_norm20z_tkg, gpost20_tkg, gsum_tkg) summing the partials of ranks 0..n-1 of a `world`-rank
    all-reduce (plain functions, named per (n, world): the caller applies nki.jit)."""
    assert 0 < n <= world, (n, world)

    def gpost_pre_norm20z_tkg(part, streams, coefz_prev, fnT, cst, nw):
        """All-reduce(part) + the deferred Sinkhorn of coefz_prev + hc_post + the next block's hc_pre_norm without
        its Sinkhorn -> (out [N, 4, D] bf16, h [N, D] bf16, coefz [128, N, 24] fp32: pre | post | z_comb)."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(part.shape) == (N, D),
                      f"gpost_pre_norm20z_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                      f"{tuple(streams.shape)}, part {tuple(part.shape)}")
        Q = D // PMAX
        K = HC * Q
        kernel_assert(tuple(coefz_prev.shape) == (PMAX, N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                      and tuple(cst.shape) == (PMAX, 2 * NC) and tuple(nw.shape) == (D,),
                      f"coefz_prev / fnT / cst / nw shapes {tuple(coefz_prev.shape)} / {tuple(fnT.shape)} / "
                      f"{tuple(cst.shape)} / {tuple(nw.shape)}")
        f32, bf16 = nl.float32, streams.dtype
        Ph = PMAX // nprog

        out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
        h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
        coef = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.shared_hbm)

        finish = _all_reduce_issue(part, N, D, Q, 0, world, n)  # first: the collective runs under everything below
        t = _load_coefz(coefz_prev, N)
        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
        fw, cs = _load_pre_consts20(fnT, cst, K)
        nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
        ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        if N == 1:
            mask = _diag_mask(N, N1_B)
            eye = _eye_hc()
        else:
            bx = _nx_block(N)
            masks = _diag_masks_n(N, bx)

        c5 = _sink(t, N)  # the previous boundary's Sinkhorn while the all-reduce flies
        ys = finish()
        ob = _post_mix_c5(ys, xs, t, c5, N, Q)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                      src=ob[p * Ph:(p + 1) * Ph])

        if N == 1:
            z, cf, gs = _pre_mix1(ob, fw, cs, ones, mask, eye, D, K)
            _store_coef_z(coef, cf, z, N, p, Ph)
            hb, _ = _collapse_norm_gram(ob, cf, gs, nwt, Q, D)
        else:
            z, cf, gs = _pre_mix_n(ob, fw, cs, ones, masks, N, D, K, bx)
            _store_coef_z(coef, cf, z, N, p, Ph)
            hb = _collapse_norm_gram_n(ob, cf, gs, nwt, N, Q, D)
        nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
        return out, h, coef

    def gpost20_tkg(part, streams, coefz_prev):
        """The block end: all-reduce(part) + the deferred Sinkhorn of coefz_prev + hc_post (`mhc_nki.hc_post20_tkg`'s
        layout: program p computes and stores its D half) -> out [N, 4, D] bf16."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(part.shape) == (N, D)
                      and tuple(coefz_prev.shape) == (PMAX, N, NC),
                      f"gpost20_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: {tuple(streams.shape)}"
                      f", part {tuple(part.shape)}, coefz {tuple(coefz_prev.shape)}")
        bf16 = streams.dtype
        Dh = D // nprog
        Q = Dh // PMAX

        out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
        finish = _all_reduce_issue(part, N, D, Q, p * Dh, world, n)
        t = _load_coefz(coefz_prev, N)
        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh))
        c5 = _sink(t, N)
        ys = finish()
        ob = _post_mix_c5(ys, xs, t, c5, N, Q)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh), src=ob)
        return out

    def gsum_tkg(part):
        """All-reduce(part) alone -> y [N, D] fp32 (program p stores its partition half)."""
        N, D = part.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and D % (PMAX * nprog) == 0, f"gsum_tkg part {tuple(part.shape)}")
        Q = D // PMAX
        Ph = PMAX // nprog
        y = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        ys = _all_reduce_issue(part, N, D, Q, 0, world, n)()
        nisa.dma_copy(dst=y.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=ys[p * Ph:(p + 1) * Ph])
        return y

    for f, nm in ((gpost_pre_norm20z_tkg, "gpost_pre_norm20z"), (gpost20_tkg, "gpost20"), (gsum_tkg, "gsum")):
        _name(f, f"{nm}_n{n}w{world}_tkg")
    return gpost_pre_norm20z_tkg, gpost20_tkg, gsum_tkg


def comb20_tkg(coefz):
    """The deferred Sinkhorn alone: coefz [128, N, 24] (pre | post | z_comb) -> coef [128, N, 24] fp32 (pre | post |
    comb), bitwise the coefficients fused20's kernels compute from the same logits (the self-test's view of the
    Sinkhorn the boundary / end kernels run in-kernel)."""
    PM, N, nc = coefz.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(PM == PMAX and nc == NC and 0 < N <= N_MAX and PMAX % nprog == 0,
                  f"comb20_tkg needs coefz [{PMAX}, N <= {N_MAX}, {NC}]: {tuple(coefz.shape)}")
    coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
    t = _load_coefz(coefz, N)
    _store_coef20(coef, t, _sink(t, N), N, p, PMAX // nprog)
    return coef


# ------------------------------------------------------------------------------------------- torch entry points
PROGS = 2  # LNC2 grid
GATHER_WORLD = WORLD  # the all-reduce's world; tests set 1 (the NKI simulator's communicator is a 1-rank world)
COLLECTIVE_KERNELS = ("gpost_pre_norm20z_", "gpost20_", "gsum_")  # name prefixes of the in-kernel-collective kernels
_KZ = []
_KC = []
_KG = {}


def install_collective_detection():
    """libtorch_neuronx_lite loads (and compiles) a graph with collective context only when `_has_collectives_in_graph`
    finds a c10d collective or an `nki_hop` kernel whose config reports has_collectives; `wrap_nki` carries no such
    flag, so a region whose only collective is inside an NKI kernel would run without it (on 64 ranks every rank's
    result held rank 0's data). This wraps the detector to also report the wrap_nki kernels named in
    COLLECTIVE_KERNELS. Idempotent; called before the first trace of such a region (`gather_kernels`)."""
    from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import backend as B
    from libtorch_neuronx_lite.nki import nki_hop as H

    if getattr(B._has_collectives_in_graph, "_glm_cc", False):
        return
    orig = B._has_collectives_in_graph

    def name(f):
        return getattr(f, "__name__", None) or getattr(getattr(f, "func", None), "__name__", "") or ""

    def has_cc(gm):
        if orig(gm):
            return True
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target is H.nki_kernel_wrapper:
                if name(H.kernel_registry.get_func(node.kwargs["kernel_idx"])).startswith(COLLECTIVE_KERNELS):
                    return True
        return False

    has_cc._glm_cc = True
    B._has_collectives_in_graph = has_cc


def pre_norm_z_kernel():
    """hc_pre_norm20z_tkg as a wrap_nki caller on the LNC2 grid, built once outside any traced region (defining an
    nki.jit kernel while dynamo traces fails)."""
    if not _KZ:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _KZ.append(wrap_nki(nki.jit(hc_pre_norm20z_tkg)))
    return _KZ[0]


def comb20_kernel():
    """comb20_tkg as a wrap_nki caller on the LNC2 grid, built once outside any traced region."""
    if not _KC:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _KC.append(wrap_nki(nki.jit(comb20_tkg)))
    return _KC[0]


def gather_kernels(n: int):
    """(gpost_pre_norm20z, gpost20, gsum) summing ranks 0..n-1 of the GATHER_WORLD all-reduce, as wrap_nki callers on
    the LNC2 grid, built once outside any traced region (the engine builds n 32 and 64 at startup)."""
    key = (n, GATHER_WORLD)
    if key not in _KG:
        if GATHER_WORLD > 1:
            install_collective_detection()
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _KG[key] = tuple(wrap_nki(nki.jit(k)) for k in make_gather_kernels(min(n, GATHER_WORLD), GATHER_WORLD))
    return _KG[key]


def pre_norm_z(streams, w, norm_w, eps=EPS):
    """A decode block's entry: `mhc.hc_pre_norm20_fused` without the Sinkhorn -> (h [N, D] bf16, coefz [128, N, 24])."""
    assert eps == EPS, eps
    return pre_norm_z_kernel()[PROGS](streams.contiguous(), w["fnT"], w["cst128"], norm_w.contiguous())


def gpost_pre_norm_z(part, streams, coefz, w, norm_w, n: int, eps=EPS):
    """A layer boundary: the sum over ranks 0..n-1 of this rank's fp32 partial part [N, D] + the deferred Sinkhorn of
    coefz + hc_post + the next block's hc_pre_norm without its Sinkhorn (w / norm_w: the next block's mHC weights)
    -> (streams2 [N, 4, D] bf16, h [N, D] bf16, coefz2 [128, N, 24] fp32)."""
    assert eps == EPS, eps
    return gather_kernels(n)[0][PROGS](part.contiguous(), streams.contiguous(), coefz.contiguous(), w["fnT"],
                                       w["cst128"], norm_w.contiguous())


def gpost(part, streams, coefz, n: int):
    """A decode block's end: the sum over ranks 0..n-1 + the deferred Sinkhorn + hc_post -> streams2."""
    return gather_kernels(n)[1][PROGS](part.contiguous(), streams.contiguous(), coefz.contiguous())


def comb20(coefz):
    """The Sinkhorn of a z kernel's coefficients -> coef [128, N, 24] (pre | post | comb; the self-test)."""
    return comb20_kernel()[PROGS](coefz.contiguous())


def gsum(part, n: int):
    """The in-kernel all-reduce alone: the sum over ranks 0..n-1 of part [N, D] fp32 -> y [N, D] fp32."""
    return gather_kernels(n)[2][PROGS](part.contiguous())
