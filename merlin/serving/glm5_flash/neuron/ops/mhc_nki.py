"""Fused decode mHC kernels (round 4): `hc_pre` and `hc_post` of `ops/mhc.py` for N <= 16 rows as single NKI kernels
(statically dispatched from `mhc.hc_pre` / `mhc.hc_post`; see mhc_nki.md). Plain functions: the caller applies `nki.jit`
and launches them on the LNC2 grid (`[2]`).

Layout: a row's D = 4096 elements of each of its 4 streams are spread over the 128 partitions (d = part * Q + q, Q
elements per partition), so every elementwise step runs on 128 lanes; per-row coefficients (pre / post / comb) are
computed with the rows on partitions ([N, 24]) and broadcast to the 128 partitions on TensorE.

Exact broadcasts and reductions over partitions on TensorE: an fp32 tensor x is split into three bf16 parts
x1 = bf16(x), x2 = bf16(x - x1), x3 = bf16(x - x1 - x2) (x = x1 + x2 + x3 exactly: each part takes the next 8 bits of
x's 24-bit significand), which are summed by bf16 matmuls with a 0/1 operand into fp32 PSUM. The products are exact
(one factor is 1 or 0) and the PSUM sums are fp32 sums, so no step depends on the precision of an fp32 matmul.

hc_pre_tkg(streams, fnT, cst) -> (col [N, D] bf16, coef [P, N, 24] fp32), exactly `mhc.hc_pre(.., mix_dtype="bf16")`:
  - fp32 RMS norm of the flattened streams [N, 4*D]: per-partition sums of squares (fp32), summed over the partitions
    and replicated on every partition by a ones matmul (exact parts), mean = sum / (4*D), rsqrt(mean + eps);
  - the mix projection with bf16 inputs (the normalized streams rounded once to bf16) and fp32 accumulation: 128 PSUM
    accumulating matmuls (contraction over the partitions, one per (stream, q)) against `fnT`, the load-time kernel
    layout of fn [24, 4*D] (`mhc.shard_hc`);
  - z = mix * scale + base (fp32, the scale of each coefficient group); pre = sigmoid(z_pre) + hc_eps,
    post = 2 * sigmoid(z_post), comb = softmax(z_comb [4, 4], over the last axis) + hc_eps, then one column
    normalization and (iters - 1) row / column normalization pairs, each x / (sum + hc_eps) in fp32;
  - collapse col[n, d] = sum_j pre[n, j] * streams[n, j, d] in fp32 (in j order), one bf16 rounding.
  coef[p, n] = [pre (4) | post (4) | comb (16, [j, i] row-major)]: program p's copy (identical; the caller reads [0]).
  Program p writes col[:, p*D/P:(p+1)*D/P] (both programs compute everything: the norm needs every element).

hc_post_tkg(y, streams, coef) -> out [N, 4, D] bf16, exactly `mhc.hc_post`:
  out[n, i, d] = post[n, i] * y[n, d] + sum_j comb[n, j, i] * streams[n, j, d], fp32 in that order, one bf16 rounding;
  coef [N, 20] = [post | comb [j, i]]. Program p handles d in [p*D/P, (p+1)*D/P). Round 13: y is loaded in its own
  dtype (fp32 or bf16; the engine passes the fp32 sum of the cross-rank partials), the same FMA order and the one bf16
  rounding at the output.

Inputs: streams [N, 4, D] bf16, y [N, D] fp32 or bf16 (round 13: loaded in its own dtype), fnT [128, 4*Q*24] bf16
(fnT[part, (j, q, c)] = fn[c, j*D + part*Q + q], Q = D / 128), cst [16, 48] fp32 (every row: base [24] |
per-coefficient scale [24]). The [N, N] identity that selects each row's coefficients in the broadcast is generated on
chip (GpSimd affine_select). DMAs are static (no runtime offsets).

Round 17 (mhc_nki.md "Fused norm and block boundary (round 17)"): two kernels fold the block's RMS norm of the collapsed
row (and the attention block's hc_post) into the same launch; the shared steps are the helpers below, so their math is
bitwise the round-4 kernels' (hc_pre_tkg / hc_post_tkg call the same helpers in the same order):

hc_pre_norm_tkg(streams, fnT, cst, nw) -> (h [N, D] bf16, coef [P, N, 24] fp32): hc_pre_tkg, then the block input
  h = C.rms_norm(col, nw, eps) computed in-kernel from the bf16 col in SBUF (col never reaches HBM): fp32 sums of
  squares (per-partition reduce, exact cross-partition sum by the bf16-parts ones matmul), mean = sum / D, rsqrt(mean +
  eps) on the GpSimd fp32 ALU, xn = bf16(col * r), h = bf16(xn * nw) (C.rms_norm's order: fp32 stats, bf16 normalized,
  x weight, bf16). nw [D] bf16 is the norm weight (read as [128, Q]: d = part * Q + q).
hc_post_pre_norm_tkg(y, streams, coef_in, fnT, cst, nw) -> (out [N, 4, D] bf16, h [N, D] bf16, coef [P, N, 24] fp32):
  the attention block's hc_post (post | comb read from coef_in [P, N, 24], copy 0, the hc_pre_norm output) over the
  FULL D in every program (out is computed whole: the next norm needs every element; program p writes its half), then
  hc_pre_norm on the new streams held in SBUF (no HBM round trip of out inside the kernel).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
N_MAX = 16
HC = 4  # residual streams
NC = 2 * HC + HC * HC  # 24 mix coefficients: pre, post, comb
EPS = 1e-5  # the streams' RMS norm (cfg.rms_norm_eps)
HC_EPS = 1e-6  # cfg.hc_eps
ITERS = 20  # cfg.hc_sinkhorn_iters


def _split3(dst3, src, tmp):
    """src (fp32) -> dst3[0] + dst3[1] + dst3[2] == src exactly, each a bf16 tile; tmp: an fp32 tile like src."""
    a, b, c = dst3
    nisa.tensor_copy(dst=a, src=src, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=b, src=tmp, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=nisa.engine.vector)


def _identity(n):
    """[n, n] fp32 identity in SBUF (GpSimd affine_select: partition - column == 0)."""
    one = nl.ndarray((n, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    ey = nl.ndarray((n, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=ey, pattern=[[-1, n]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    return ey


def _broadcast_rows(dst_ps, coef, groups, ones, n):
    """dst_ps [128, n, groups, 4] fp32 (PSUM) <- coef [n, groups, 4] fp32 (rows on partitions) replicated on every
    partition: D[r, m, g, c] = coef[r, g, c] * eye[r, m], split into exact bf16 parts, summed by ones[n, 128]
    matmuls (every tile is allocated in its final shape: no reshape of an n-partition tile, n may be 1)."""
    ey = _identity(n)
    wide = nl.ndarray((n, n, groups, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=wide, data1=coef.expand_dim(1).broadcast(1, n),
                       data2=ey.expand_dim(2).broadcast(2, groups).expand_dim(3).broadcast(3, HC), op=nl.multiply,
                       engine=nisa.engine.vector)
    parts = [nl.ndarray((n, n, groups, HC), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, wide, nl.ndarray((n, n, groups, HC), dtype=nl.float32, buffer=nl.sbuf))
    for i in range(3):
        nisa.nc_matmul(dst=dst_ps, stationary=ones[0:n, :], moving=parts[i], accumulate=i > 0)


def _load_pre_consts(fnT, cst, N, K):
    """The hc_pre constants: fw [128, K * 24] bf16 (fnT), cs [N, 48] fp32 (base | scale, one row per row)."""
    fw = nl.ndarray((PMAX, K * NC), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=fw, src=fnT)
    cs = nl.ndarray((N, 2 * NC), dtype=nl.float32, buffer=nl.sbuf)  # base | scale, one row per row
    nisa.dma_copy(dst=cs, src=cst.ap(pattern=[[2 * NC, N], [1, 2 * NC]], offset=0))
    return fw, cs


def _pre_coefficients(xs, fw, cs, ones, N, D, K):
    """hc_pre's coefficients from the streams xs [128, N, 4, Q] (bf16, d = part * Q + q) -> cf [N, 6, 4] fp32 =
    pre | post | comb [i, j] (rows i = groups 2..5): the fp32 RMS norm of the flattened streams, the bf16-input / fp32
    mix projection, sigmoid / softmax and the Sinkhorn normalizations (the round-4 hc_pre_tkg steps, in its order)."""
    f32, bf16 = nl.float32, xs.dtype
    G = NC // HC  # coefficient groups of 4: pre, post, comb rows 0..3

    # ---- RMS norm statistics (fp32): per-partition sums of squares, exact cross-partition sum on every partition
    xv = xs.reshape((PMAX, N, K))
    sq = nl.ndarray((PMAX, N, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=xv, data2=xv, op=nl.multiply, engine=nisa.engine.vector)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=2)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)  # rsqrt(sum / (4 D) + eps), every partition (ALU fp32 ops;
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.vector)  # the ScalarE rsqrt table is ~4e-3 relative)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((PMAX, N, K), dtype=bf16, buffer=nl.sbuf)  # normalized streams, one bf16 rounding
    nisa.tensor_tensor(dst=xn, data1=xv, data2=rs.expand_dim(2).broadcast(2, K), op=nl.multiply,
                       engine=nisa.engine.vector)

    # ---- mix projection: bf16 inputs, fp32 PSUM accumulation over the 4 D elements
    ps_m = nl.ndarray((N, NC), dtype=f32, buffer=nl.psum)
    for k in range(K):
        nisa.nc_matmul(dst=ps_m, stationary=xn[:, :, k], moving=fw[:, k * NC:(k + 1) * NC], accumulate=k > 0)

    # ---- coefficients, rows on partitions: z / cf [N, 6, 4] = pre | post | comb [i, j] (rows i = groups 2..5)
    z = nl.ndarray((N, G, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=ps_m, data2=cs[:, NC:2 * NC], op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=z, data1=z, data2=cs[:, 0:NC], op=nl.add, engine=nisa.engine.vector)
    cf = nl.ndarray((N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, 0, :], data=sg[:, 0, :], op0=nl.add, operand0=HC_EPS, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, 1, :], data=sg[:, 1, :], op0=nl.multiply, operand0=2.0, engine=nisa.engine.vector)
    zc = z[:, 2:G, :]
    cb = cf[:, 2:G, :]
    r4 = nl.ndarray((N, HC), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((N, HC, HC), dtype=f32, buffer=nl.sbuf)
    # softmax over the last axis (max-shifted, as torch.softmax; x / s as x * (1 / s): the engines have no
    # tensor-tensor divide), + hc_eps
    nisa.tensor_reduce(dst=r4, op=nl.maximum, data=zc, axis=2)
    nisa.tensor_tensor(dst=ex, data1=zc, data2=r4.expand_dim(2).broadcast(2, HC), op=nl.subtract,
                       engine=nisa.engine.vector)
    nisa.activation(dst=ex, op=nl.exp, data=ex)
    nisa.tensor_reduce(dst=r4, op=nl.add, data=ex, axis=2)
    nisa.reciprocal(dst=r4, data=r4)
    nisa.tensor_tensor(dst=cb, data1=ex, data2=r4.expand_dim(2).broadcast(2, HC), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cb, data=cb, op0=nl.add, operand0=HC_EPS, engine=nisa.engine.vector)

    def normalize(axis):
        """cb <- cb * (1 / (cb.sum(axis) + hc_eps)), the factor broadcast back along `axis` (1: over i, 2: over j).
        The sum reduces the last free axis of cb, or of its [n, j, i] view for the column sums (axis 1)."""
        nisa.tensor_reduce(dst=r4, op=nl.add, data=cb if axis == 2 else cb.permute((0, 2, 1)), axis=2)
        nisa.tensor_scalar(dst=r4, data=r4, op0=nl.add, operand0=HC_EPS, engine=nisa.engine.vector)
        nisa.reciprocal(dst=r4, data=r4)
        nisa.tensor_tensor(dst=cb, data1=cb, data2=r4.expand_dim(axis).broadcast(axis, HC), op=nl.multiply,
                           engine=nisa.engine.vector)

    normalize(1)  # columns (torch dim -2)
    for _ in range(ITERS - 1):
        normalize(2)  # rows (dim -1)
        normalize(1)  # columns (dim -2)
    return cf


def _collapse(xs, cf, ones, N, Q):
    """col = sum_j pre_j * x_j (fp32, in j order, pre broadcast to every partition with exact parts), one bf16
    rounding -> [128, N, Q] in xs's dtype."""
    f32, bf16 = nl.float32, xs.dtype
    ps_b = nl.ndarray((PMAX, N, 1, HC), dtype=f32, buffer=nl.psum)
    _broadcast_rows(ps_b, cf[:, 0:1, :], 1, ones, N)
    acc = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    tj = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    cb16 = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=xs[:, :, 0, :], data2=ps_b[:, :, 0, 0].expand_dim(2).broadcast(2, Q),
                       op=nl.multiply, engine=nisa.engine.vector)
    for j in range(1, HC):
        nisa.tensor_tensor(dst=tj, data1=xs[:, :, j, :], data2=ps_b[:, :, 0, j].expand_dim(2).broadcast(2, Q),
                           op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=cb16 if j == HC - 1 else acc, data1=acc, data2=tj, op=nl.add,
                           engine=nisa.engine.vector)
    return cb16


def _post_mix(ys, xs, ps_b, N, Q):
    """out_i = post_i * y + sum_j comb[j, i] * x_j in fp32, in this order (mhc.hc_post), one bf16 rounding; ys
    [128, N, Q] (fp32 or bf16), xs [128, N, 4, Q] bf16, ps_b [128, N, 5, 4] the broadcast post | comb [j, i]
    -> [128, N, 4, Q] in xs's dtype."""
    f32, bf16 = nl.float32, xs.dtype
    acc = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    tj = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    ob = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=ys.expand_dim(2).broadcast(2, HC),
                       data2=ps_b[:, :, 0, :].expand_dim(3).broadcast(3, Q), op=nl.multiply, engine=nisa.engine.vector)
    for j in range(HC):
        nisa.tensor_tensor(dst=tj, data1=xs[:, :, j, :].expand_dim(2).broadcast(2, HC),
                           data2=ps_b[:, :, 1 + j, :].expand_dim(3).broadcast(3, Q), op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=ob if j == HC - 1 else acc, data1=acc, data2=tj, op=nl.add, engine=nisa.engine.vector)
    return ob


def _norm_rows(cb16, nwt, ones, N, Q, D):
    """Round 17: the block's RMS norm of the collapsed rows in SBUF, `C.rms_norm(col, w, eps)`'s order: xf = col (bf16
    -> fp32), sum of squares in fp32 (per-partition reduce, exact cross-partition sum with bf16 parts on every
    partition), r = rsqrt(sum / D + eps) on the fp32 ALUs (VectorE multiply-add, GpSimd rsqrt), xn = bf16(xf * r),
    h = bf16(xn * w). cb16 [128, N, Q] bf16, nwt [128, Q] bf16 (w[part * Q + q]) -> h [128, N, Q] bf16."""
    f32, bf16 = nl.float32, cb16.dtype
    sq = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=cb16, data2=cb16, op=nl.multiply, engine=nisa.engine.vector)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=2)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)  # rsqrt(sum / D + eps) on every partition
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)  # bf16(xf * r)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)  # bf16(xn * w)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb


def hc_pre_tkg(streams, fnT, cst):
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                  f"hc_pre_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: {tuple(streams.shape)}")
    Q = D // PMAX
    K = HC * Q  # (stream, q) contraction steps of the projection: 128 at D = 4096
    kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (N_MAX, 2 * NC),
                  f"fnT / cst shapes {tuple(fnT.shape)} / {tuple(cst.shape)}")
    bf16 = streams.dtype
    Ph = PMAX // nprog  # partitions whose d range this program writes

    col = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((nprog, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)  # streams[n, j, part * Q + q]
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    fw, cs = _load_pre_consts(fnT, cst, N, K)
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    cf = _pre_coefficients(xs, fw, cs, ones, N, D, K)
    nisa.dma_copy(dst=coef.ap(pattern=[[NC, N], [1, NC]], offset=p * N * NC), src=cf)

    # ---- collapse with pre broadcast to every partition (exact parts): col = sum_j pre_j * x_j, one bf16 rounding
    cb16 = _collapse(xs, cf, ones, N, Q)
    nisa.dma_copy(dst=col.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=cb16[p * Ph:(p + 1) * Ph])
    return col, coef


def hc_post_tkg(y, streams, coef):
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    G = 1 + HC  # coefficient groups of 4: post, comb rows j = 0..3
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                  f"hc_post_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: {tuple(streams.shape)}, "
                  f"y {tuple(y.shape)}")
    kernel_assert(tuple(coef.shape) == (N, G * HC), f"coef shape {tuple(coef.shape)}")
    f32, bf16 = nl.float32, streams.dtype
    Dh = D // nprog  # this program's d range [p * Dh, (p + 1) * Dh)
    Q = Dh // PMAX

    out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)  # streams[n, j, p*Dh + part*Q + q]
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh))
    ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)  # round 13: y in its own dtype (fp32 in the engine)
    nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=p * Dh))
    cf = nl.ndarray((N, G, HC), dtype=f32, buffer=nl.sbuf)  # post | comb [j, i]
    nisa.dma_copy(dst=cf, src=coef.ap(pattern=[[G * HC, N], [1, G * HC]], offset=0))
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ps_b = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.psum)
    _broadcast_rows(ps_b, cf, G, ones, N)

    # out_i = post_i * y + sum_j comb[j, i] * x_j in fp32, in this order (mhc.hc_post), one bf16 rounding
    ob = _post_mix(ys, xs, ps_b, N, Q)
    nisa.dma_copy(dst=out.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh), src=ob)
    return out


def hc_pre_norm_tkg(streams, fnT, cst, nw):
    """Round 17: hc_pre_tkg + the block's RMS norm of col in the same kernel (module docstring)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                  f"hc_pre_norm_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (N_MAX, 2 * NC)
                  and tuple(nw.shape) == (D,), f"fnT / cst / nw shapes {tuple(fnT.shape)} / {tuple(cst.shape)} / "
                  f"{tuple(nw.shape)}")
    bf16 = streams.dtype
    Ph = PMAX // nprog

    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((nprog, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)  # streams[n, j, part * Q + q]
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    fw, cs = _load_pre_consts(fnT, cst, N, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)  # w[part * Q + q]
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    cf = _pre_coefficients(xs, fw, cs, ones, N, D, K)
    nisa.dma_copy(dst=coef.ap(pattern=[[NC, N], [1, NC]], offset=p * N * NC), src=cf)
    cb16 = _collapse(xs, cf, ones, N, Q)
    hb = _norm_rows(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    return h, coef


def hc_post_pre_norm_tkg(y, streams, coef_in, fnT, cst, nw):
    """Round 17: the attention block's hc_post (coefficients from coef_in = its hc_pre_norm output) fused with the FFN
    block's hc_pre_norm on the new streams in SBUF (module docstring)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    G = 1 + HC  # post, comb rows j = 0..3
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                  f"hc_post_pre_norm_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}, y {tuple(y.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(coef_in.shape[1:]) == (N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                  and tuple(cst.shape) == (N_MAX, 2 * NC) and tuple(nw.shape) == (D,),
                  f"coef_in / fnT / cst / nw shapes {tuple(coef_in.shape)} / {tuple(fnT.shape)} / {tuple(cst.shape)} "
                  f"/ {tuple(nw.shape)}")
    f32, bf16 = nl.float32, streams.dtype
    Ph = PMAX // nprog

    out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((nprog, N, NC), dtype=f32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)  # streams[n, j, part * Q + q], the full D
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)  # y in its own dtype (fp32 in the engine)
    nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0))
    cfin = nl.ndarray((N, G, HC), dtype=f32, buffer=nl.sbuf)  # post | comb [j, i]: coef_in[0, n, 4:24]
    nisa.dma_copy(dst=cfin, src=coef_in.ap(pattern=[[NC, N], [1, G * HC]], offset=HC))
    fw, cs = _load_pre_consts(fnT, cst, N, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    # ---- the attention block's hc_post over the full D (hc_post_tkg's math), program p stores its half
    ps_b = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.psum)
    _broadcast_rows(ps_b, cfin, G, ones, N)
    ob = _post_mix(ys, xs, ps_b, N, Q)
    nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                  src=ob[p * Ph:(p + 1) * Ph])

    # ---- the FFN block's hc_pre + norm on the new streams in SBUF
    cf = _pre_coefficients(ob, fw, cs, ones, N, D, K)
    nisa.dma_copy(dst=coef.ap(pattern=[[NC, N], [1, NC]], offset=p * N * NC), src=cf)
    cb16 = _collapse(ob, cf, ones, N, Q)
    hb = _norm_rows(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    return out, h, coef


# ------------------------------------------------------------------------------------------------------- round 19
# Round 19 (plan 1, mhc_nki.md "Short-chain decode kernels (round 19)"): the same three decode kernels with a shorter
# dependent instruction chain; the same math (fp32 statistics, bf16 mix inputs with fp32 accumulation, fp32
# coefficients, all ITERS Sinkhorn iterations, one bf16 rounding per output), the fp32 summation order of the
# projection differs (block-diagonal matmuls), so the coefficients differ from round 17's at fp32 rounding level.
#   1. projection: K / B block matmuls (stationary xn[:, block, :] [128, B*N], moving fw[:, block, :] [128, B*24],
#      accumulated in one PSUM tile [B*N, B, 24]) whose diagonal (row (i, n) = column i) holds the partial sums; a
#      0/1 mask (GpSimd affine_select, built while the DMAs run) keeps the diagonal, a reduce over the block axis gives
#      [N*B, N, 24] partials (zero outside row n's block), and one exact ones-matmul (bf16 parts) sums them over the
#      partitions: the mix lands REPLICATED on all 128 partitions [128, N, 24];
#   2. z / sigmoid / softmax / Sinkhorn run on the replicated tile, so pre / post / comb are on every partition: no
#      _broadcast_rows (identity, mask, split, 3 matmuls) before the collapse or the post-mix. The coefficient output
#      is replicated too, coef [128, N, 24] (program p writes partitions [p*64, (p+1)*64)), and the consumers
#      (hc_post_pre_norm20_tkg, hc_post20_tkg) load post | comb [128, N, 20] with one plain DMA;
#   3. Sinkhorn: comb lives in a [., N, 5, 5] tile whose 5th row and column hold hc_eps, so a row / column reduce over
#      5 elements is (sum + hc_eps) and each normalization is 3 instructions (reduce, reciprocal, multiply) instead of
#      4 (the DVE has no tensor-tensor divide: ISA validation rejects it);
#   4. the 768 KB fnT load is issued as two DMAs (partition halves) right after the streams (default DMA form:
#      the mHC kernels keep static DMAs in the default form, tests/test_round17_static.py);
#   5. (device profile, round 19: the Sinkhorn's ~117 dependent Vector instructions are the kernel's tail) the
#      collapse and the block norm run on GpSimd / ScalarE / TensorE (_collapse_g, _norm_rows_g: the same fp32 ops),
#      so they overlap the Sinkhorn on the Vector engine instead of preceding it.
# Row 0 of coef[:, n] is the [N, 24] coefficient row of every earlier kernel (mhc.coef_post_comb reads coef[0]).

SPLIT_FW = 2  # fnT DMAs (partition blocks)


def _block(N, K):
    """Projection block size B (a power of 2 dividing K with N * B <= 128, at most 16: moving B * 24 <= 384)."""
    b = 16
    while N * b > PMAX:
        b //= 2
    kernel_assert(K % b == 0 and b >= 1, f"projection block {b} for N {N}, K {K}")
    return b


def _load_pre_consts20(fnT, cst, K):
    """fw [128, K, 24] bf16 (fnT, SPLIT_FW DMAs over partition blocks), cs [128, 48] fp32 (base | scale, every row)."""
    fw = nl.ndarray((PMAX, K, NC), dtype=nl.bfloat16, buffer=nl.sbuf)
    ps = PMAX // SPLIT_FW
    for i in range(SPLIT_FW):
        nisa.dma_copy(dst=fw[i * ps:(i + 1) * ps],
                      src=fnT.ap(pattern=[[K * NC, ps], [NC, K], [1, NC]], offset=i * ps * K * NC))
    cs = nl.ndarray((PMAX, 2 * NC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cst)
    return fw, cs


def _diag_mask(N, B):
    """mask [N*B, N, 24, B] fp32: 1 where partition == i * N + n (column n, block column i), else 0 (GpSimd)."""
    NB = N * B
    one = nl.ndarray((NB, N * NC * B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    mk = nl.ndarray((NB, N * NC * B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=mk, pattern=[[-1, N], [0, NC], [-N, B]], channel_multiplier=1, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    return mk.reshape((NB, N, NC, B))


def _pre_mix20(xs, fw, cs, ones, mask, N, D, K):
    """hc_pre's mix from the streams xs [128, N, 4, Q] (bf16) -> (z [128, N, 6, 4] fp32 = mix * scale + base, cf
    [128, N, 6, 4] fp32 with pre | post filled), replicated on every partition. The round-4 math (module docstring);
    round 19 step 1. comb (groups 2..5) is filled by _sinkhorn20 (into the hc_eps-bordered tile it returns)."""
    f32, bf16 = nl.float32, xs.dtype
    G = NC // HC
    B = _block(N, K)
    NB = N * B

    # ---- RMS norm statistics (fp32), as _pre_coefficients
    xv = xs.reshape((PMAX, N, K))
    sq = nl.ndarray((PMAX, N, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=xv, data2=xv, op=nl.multiply, engine=nisa.engine.vector)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=2)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn2 = nl.ndarray((PMAX, K * N), dtype=bf16, buffer=nl.sbuf)  # [part, (k, n)]: a block of k is one free dim
    nisa.tensor_tensor(dst=xn2.reshape((PMAX, K, N)), data1=xv.permute((0, 2, 1)), data2=rs.expand_dim(1).broadcast(1, K), op=nl.multiply,
                       engine=nisa.engine.vector)

    # ---- mix projection: K / B block matmuls into one PSUM tile; its diagonal blocks hold the partial sums
    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)  # [(i, n'), i', c] = sum_b,part xn[., bB+i, n'] fw[.]
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xn2[:, b * B * N:(b + 1) * B * N], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)
    dg = nl.ndarray((NB, N, NC, B), dtype=f32, buffer=nl.sbuf)  # ps_o[(i, n'), i', c] * [i N + n' == i' N + n]
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)).expand_dim(1).broadcast(1, N), data2=mask,
                       op=nl.multiply, engine=nisa.engine.vector)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)  # row (i, n')'s partial of mix[n'], 0 for n != n'
    nisa.tensor_reduce(dst=pt, op=nl.add, data=dg, axis=3)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)  # mix on every partition
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    # ---- coefficients on every partition: z / cf [128, N, 6, 4]
    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=ps_m, data2=cs[:, NC:2 * NC].expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=z, data1=z, data2=cs[:, 0:NC].expand_dim(1).broadcast(1, N), op=nl.add,
                       engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf


def _sinkhorn20(z, N):
    """comb = Sinkhorn(softmax(z_comb) + hc_eps) on every partition -> c5 [128, N, 5, 5] fp32 whose [:, :, 0:4, 0:4]
    block is comb [i, j] (row 4 / column 4: hc_eps). Round 19 step 3; all ITERS iterations."""
    f32 = nl.float32
    G = NC // HC
    zc = z[:, :, 2:G, :]
    r4 = nl.ndarray((PMAX, N, HC), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, N, HC, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r4, op=nl.maximum, data=zc, axis=3)
    nisa.tensor_tensor(dst=ex, data1=zc, data2=r4.expand_dim(3).broadcast(3, HC), op=nl.subtract,
                       engine=nisa.engine.vector)
    nisa.activation(dst=ex, op=nl.exp, data=ex)
    nisa.tensor_reduce(dst=r4, op=nl.add, data=ex, axis=3)
    # comb with an hc_eps border: c5[:, n, 0:4, 0:4] = comb, row 4 and column 4 = hc_eps
    c5 = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=c5, value=HC_EPS)
    cb = c5[:, :, 0:HC, 0:HC]
    nisa.reciprocal(dst=r4, data=r4)  # x / s as x * (1 / s): the DVE has no tensor-tensor divide
    nisa.tensor_tensor(dst=cb, data1=ex, data2=r4.expand_dim(3).broadcast(3, HC), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cb, data=cb, op0=nl.add, operand0=HC_EPS, engine=nisa.engine.vector)

    def normalize(axis):
        """cb <- cb * (1 / (cb.sum(axis) + hc_eps)) (round 4's form): rows (axis 3, over j) reduce c5's rows 0..3 over
        its 5 columns, columns (axis 2, over i) reduce c5's columns 0..3 over its 5 rows, so the sum includes the
        + hc_eps: 3 instructions instead of 4."""
        if axis == 3:
            nisa.tensor_reduce(dst=r4, op=nl.add, data=c5[:, :, 0:HC, :], axis=3)
        else:
            nisa.tensor_reduce(dst=r4, op=nl.add, data=c5[:, :, :, 0:HC].permute((0, 1, 3, 2)), axis=3)
        nisa.reciprocal(dst=r4, data=r4)
        nisa.tensor_tensor(dst=cb, data1=cb, data2=r4.expand_dim(axis).broadcast(axis, HC), op=nl.multiply,
                           engine=nisa.engine.vector)

    normalize(2)  # columns (torch dim -2)
    for _ in range(ITERS - 1):
        normalize(3)  # rows (dim -1)
        normalize(2)  # columns (dim -2)
    return c5


def _collapse20(xs, cf, N, Q):
    """col = sum_j pre_j * x_j (fp32, in j order; pre from the replicated cf [128, N, 6, 4]), one bf16 rounding ->
    [128, N, Q] in xs's dtype. N == 1: per-partition scalars (scalar_tensor_tensor: x_j * pre_j + acc)."""
    f32, bf16 = nl.float32, xs.dtype
    acc = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    cb16 = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    if N == 1:
        a2, x2, o2 = acc[:, 0, :], xs[:, 0, :, :], cb16[:, 0, :]
        nisa.tensor_scalar(dst=a2, data=x2[:, 0, :], op0=nl.multiply, operand0=cf[:, 0, 0, 0:1],
                           engine=nisa.engine.vector)
        for j in range(1, HC):
            nisa.scalar_tensor_tensor(dst=o2 if j == HC - 1 else a2, data=x2[:, j, :], op0=nl.multiply,
                                      operand0=cf[:, 0, 0, j:j + 1], op1=nl.add, operand1=a2)
        return cb16
    tj = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=xs[:, :, 0, :], data2=cf[:, :, 0, 0].expand_dim(2).broadcast(2, Q),
                       op=nl.multiply, engine=nisa.engine.vector)
    for j in range(1, HC):
        nisa.tensor_tensor(dst=tj, data1=xs[:, :, j, :], data2=cf[:, :, 0, j].expand_dim(2).broadcast(2, Q),
                           op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=cb16 if j == HC - 1 else acc, data1=acc, data2=tj, op=nl.add,
                           engine=nisa.engine.vector)
    return cb16


def _collapse_g(xs, cf, N, Q):
    """_collapse20 on GpSimd (the same fp32 ops in the same order, one bf16 rounding): the Vector engine runs the
    Sinkhorn meanwhile."""
    f32, bf16 = nl.float32, xs.dtype
    acc = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    tj = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    cb16 = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=xs[:, :, 0, :], data2=cf[:, :, 0, 0].expand_dim(2).broadcast(2, Q),
                       op=nl.multiply, engine=nisa.engine.gpsimd)
    for j in range(1, HC):
        nisa.tensor_tensor(dst=tj, data1=xs[:, :, j, :], data2=cf[:, :, 0, j].expand_dim(2).broadcast(2, Q),
                           op=nl.multiply, engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=cb16 if j == HC - 1 else acc, data1=acc, data2=tj, op=nl.add,
                           engine=nisa.engine.gpsimd)
    return cb16


def _norm_rows_g(cb16, nwt, ones, N, Q, D):
    """_norm_rows off the Vector engine: squares and products on GpSimd, the per-partition sums of squares on ScalarE
    (activation copy + add-reduce, one row per instruction), the exact cross-partition sum on TensorE (bf16 parts),
    r = rsqrt(sum / D + eps) (ScalarE fp32 multiply-add, GpSimd rsqrt), xn = bf16(col * r), h = bf16(xn * w)."""
    f32, bf16 = nl.float32, cb16.dtype
    sq = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=cb16, data2=cb16, op=nl.multiply, engine=nisa.engine.gpsimd)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, Q), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.copy, data=sq[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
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
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.gpsimd)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.gpsimd)
    return hb


def _pre_setup20(N, K):
    ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    return ones, _diag_mask(N, _block(N, K))


def _store_coef20(coef, cf, c5, N, p, Ph):
    """coef[part, n] = pre | post | comb [i, j] for program p's partitions [p * Ph, (p + 1) * Ph) (two DMAs)."""
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [1, 2 * HC]], offset=p * Ph * N * NC),
                  src=cf[p * Ph:(p + 1) * Ph, :, 0:2, :])
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [HC, HC], [1, HC]], offset=p * Ph * N * NC + 2 * HC),
                  src=c5[p * Ph:(p + 1) * Ph, :, 0:HC, 0:HC])


def hc_pre_norm20_tkg(streams, fnT, cst, nw):
    """Round 19: hc_pre_norm_tkg with the short chain -> (h [N, D] bf16, coef [128, N, 24] fp32 replicated)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                  f"hc_pre_norm20_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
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

    # the collapse and the norm need only pre: they run (and h is stored) before the Sinkhorn in program order
    z, cf = _pre_mix20(xs, fw, cs, ones, mask, N, D, K)
    cb16 = _collapse_g(xs, cf, N, Q)
    hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    c5 = _sinkhorn20(z, N)
    _store_coef20(coef, cf, c5, N, p, Ph)
    return h, coef


def _load_post_comb20(coef_in, N):
    """post | comb [j, i] of every row on every partition: coef_in[:, n, 4:24] -> [128, N, 5, 4] fp32 (plain DMA)."""
    G = 1 + HC
    cfin = nl.ndarray((PMAX, N, G, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cfin, src=coef_in.ap(pattern=[[N * NC, PMAX], [NC, N], [1, G * HC]], offset=HC))
    return cfin


def hc_post_pre_norm20_tkg(y, streams, coef_in, fnT, cst, nw):
    """Round 19: hc_post_pre_norm_tkg with the short chain; coef_in [128, N, 24] (hc_pre_norm20_tkg's output) ->
    (out [N, 4, D] bf16, h [N, D] bf16, coef [128, N, 24] fp32 replicated)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                  f"hc_post_pre_norm20_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}, y {tuple(y.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(coef_in.shape) == (PMAX, N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                  and tuple(cst.shape) == (PMAX, 2 * NC) and tuple(nw.shape) == (D,),
                  f"coef_in / fnT / cst / nw shapes {tuple(coef_in.shape)} / {tuple(fnT.shape)} / {tuple(cst.shape)} "
                  f"/ {tuple(nw.shape)}")
    f32, bf16 = nl.float32, streams.dtype
    Ph = PMAX // nprog

    out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0))
    cfin = _load_post_comb20(coef_in, N)
    fw, cs = _load_pre_consts20(fnT, cst, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones, mask = _pre_setup20(N, K)

    # ---- the attention block's hc_post over the full D, program p stores its half
    ob = _post_mix(ys, xs, cfin, N, Q)
    nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                  src=ob[p * Ph:(p + 1) * Ph])

    # ---- the FFN block's hc_pre + norm on the new streams in SBUF
    z, cf = _pre_mix20(ob, fw, cs, ones, mask, N, D, K)
    cb16 = _collapse_g(ob, cf, N, Q)
    hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    c5 = _sinkhorn20(z, N)
    _store_coef20(coef, cf, c5, N, p, Ph)
    return out, h, coef


def hc_post20_tkg(y, streams, coef):
    """Round 19: hc_post_tkg reading post | comb from the replicated coefficient tensor coef [128, N, 24]
    (hc_post_pre_norm20_tkg's output) with one plain DMA (no broadcast); the same FMAs (_post_mix)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                  f"hc_post20_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: {tuple(streams.shape)}, "
                  f"y {tuple(y.shape)}")
    kernel_assert(tuple(coef.shape) == (PMAX, N, NC), f"coef shape {tuple(coef.shape)}")
    bf16 = streams.dtype
    Dh = D // nprog
    Q = Dh // PMAX

    out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh))
    ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=p * Dh))
    cfin = _load_post_comb20(coef, N)
    ob = _post_mix(ys, xs, cfin, N, Q)
    nisa.dma_copy(dst=out.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh), src=ob)
    return out
