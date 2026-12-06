"""Prefill mHC kernels (plan 15): `hc_pre_norm`, `hc_post_pre_norm` and `hc_post_cf` of `ops/mhc.py` at prefill sizes
(256 <= N <= 512 rows per rank, N % 256 == 0) as NKI kernels with the ROWS ON PARTITIONS (mhc_nki.md "Prefill kernels
(plan 15)"). Plain functions: the caller applies `nki.jit` and launches them on the LNC2 grid (`[2]`).

Layout: program p owns rows [p * N/2, (p + 1) * N/2), in tiles of 128 rows (one row per partition); a row's 4 streams
x D = 4096 elements lie in the free dimension (32 KB per partition per tile, contiguous DMAs). Every per-row
coefficient (pre / post / comb, the RMS-norm factors) is a per-partition scalar, so the element work is tensor_scalar /
scalar_tensor_tensor with a [128, 1] operand (no broadcast tensors), and all math is row-local.

The decode kernels (`mhc_nki`, d on partitions) are not resized: their layout needs N x 32 KB per partition at
N = 512. What carries over from them (imported, not edited): the coefficient math on a rows-on-partitions tile
(`_sinkhorn20` with its N = 1, i.e. one row per partition, exactly the fused20 path), the collapse (`_collapse20`'s
N == 1 form: per-partition pre_j scalars, fp32 in j order, one bf16 rounding), and the FMA order of `_post_mix`.

hc_pre_norm_pf(streams, fnT, cst128, nw) -> (h [N, D] bf16, coef [N, 24] fp32 = pre | post | comb (torch's [N, 4, 4]
  row-major)), per 128-row tile:
  - fp32 sum of squares of the flattened streams (ScalarE square + add-reduce per stream, then a 4-element sum),
    r = rsqrt(sum / (4 D) + eps) on the fp32 ALUs (VectorE multiply-add, GpSimd rsqrt: the decode kernels' form);
  - the normalized streams rounded once to bf16 (xn = bf16(x * r)), transposed on TensorE in [128 rows, 128 k] blocks
    whose k = j * D + part * 32 + q (a stride-32 free-dim read of xn, q fixed) matches the load-time layout fnT[part,
    (j, q, c)] = fn[c, j * D + part * 32 + q]: the mix is 128 accumulating matmuls (stationary xT [128 part, 128 rows],
    moving fnT[:, (j, q), :] [128 part, 24]) into one fp32 PSUM tile [128 rows, 24] (the decode kernels' semantics:
    bf16 inputs, fp32 accumulation; the torch prefill path rounds the mix to bf16 instead);
  - z = mix * scale + base, pre = sigmoid(z_pre) + hc_eps, post = 2 sigmoid(z_post), comb = Sinkhorn(softmax(z_comb) +
    hc_eps) (`_sinkhorn20`, all ITERS iterations), fp32;
  - col = sum_j pre_j * x_j (fp32 in j order, one bf16 rounding), then h = C.rms_norm(col, nw, eps) in its order: fp32
    sum of squares of col, r2 = rsqrt(sum / D + eps), xn = bf16(col * r2), h = bf16(xn * nw).
hc_post_pf(y, streams, coef) -> out [N, 4, D] bf16, bitwise `mhc.hc_post_torch(y, streams, post, comb)` on the
  coefficients of coef [N, 24]: out_i = post_i * y, then + comb[j, i] * x_j for j = 0..3, each step an fp32 product and
  an fp32 sum (scalar_tensor_tensor (x_j * c) + acc), one bf16 rounding at the last step. y fp32 (the engine's
  reduce-scatter sum) or bf16, loaded in its own dtype.
hc_post_pre_norm_pf(y, streams, coef_in, fnT, cst128, nw) -> (out, h, coef): hc_post_pf on coef_in's coefficients,
  then hc_pre_norm_pf on the new streams held in SBUF (no HBM round trip inside the kernel).

Bench-only variants of hc_post_pf (the same math, other engine splits): hc_post_pf_tt (all VectorE, the decode
kernels' tensor_scalar + tensor_tensor form) and hc_post_pf_gp (output stream 3 on GpSimd). DMAs are static.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .mhc_nki import EPS, HC, HC_EPS, NC, PMAX, _collapse20, _sinkhorn20

DC = 2048  # hc_post_pf: columns per chunk (xs 16 KB + y 8 KB + out 16 KB per partition)
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank
G = NC // HC  # coefficient groups of 4: pre, post, comb rows 0..3
PF2_GROUP = 2  # hc_pre_norm_pf2: 128-row tiles per program pipelined together (i15 plan 41; N 512 = one group)


def _grid():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, p


def _check_rows(name, N, D, nprog):
    kernel_assert(N % (PMAX * nprog) == 0 and D % PMAX == 0 and D % DC == 0,
                  f"{name} needs N % (128 * nprog) == 0 and D % {DC} == 0: N {N}, D {D}")


# --------------------------------------------------------------------------------------------- post-mix (hc_post)


def _post_rows(ob, ys, xs, cf, F, mode):
    """ob[:, i, :] = bf16(post_i * y + sum_j comb[j, i] * x_j) in `mhc.hc_post_torch`'s fp32 order; rows on
    partitions: ys [128, F] (fp32 or bf16), xs [128, 4, F] bf16, cf [128, 24] fp32 (pre | post | comb [j, i]).
    mode "stt": post_i * y on ScalarE (activation copy with a per-partition scale), the 4 FMAs as VectorE
    scalar_tensor_tensor (x_j * c) + acc; "tt": all VectorE, product then sum as separate instructions (the decode
    kernels' form); "gp": as "stt" with output stream 3 entirely on GpSimd (tensor_scalar + tensor_tensor)."""
    f32 = nl.float32
    for i in range(HC):
        acc = nl.ndarray((PMAX, F), dtype=f32, buffer=nl.sbuf)
        p_i = cf[:, HC + i:HC + i + 1]
        gp = mode == "gp" and i == HC - 1
        if mode == "tt" or gp:
            nisa.tensor_scalar(dst=acc, data=ys, op0=nl.multiply, operand0=p_i,
                               engine=nisa.engine.gpsimd if gp else nisa.engine.vector)
        else:
            nisa.activation(dst=acc, op=nl.copy, data=ys, scale=p_i)
        for j in range(HC):
            c = cf[:, 2 * HC + j * HC + i:2 * HC + j * HC + i + 1]
            dst = ob[:, i, :] if j == HC - 1 else acc
            if mode == "tt" or gp:
                eng = nisa.engine.gpsimd if gp else nisa.engine.vector
                tj = nl.ndarray((PMAX, F), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tj, data=xs[:, j, :], op0=nl.multiply, operand0=c, engine=eng)
                nisa.tensor_tensor(dst=dst, data1=acc, data2=tj, op=nl.add, engine=eng)
            else:
                nisa.scalar_tensor_tensor(dst=dst, data=xs[:, j, :], op0=nl.multiply, operand0=c, op1=nl.add,
                                          operand1=acc)


def _load_coef(coef, r0):
    cf = nl.ndarray((PMAX, NC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cf, src=coef.ap(pattern=[[NC, PMAX], [1, NC]], offset=r0 * NC))
    return cf


def _post_tile_chunks(out, ob_full, y, streams, cf, r0, D, mode):
    """The post-mix of one 128-row tile in DC-column chunks: out rows [r0, r0 + 128) <- bf16 new streams; when ob_full
    ([128, 4, D] bf16) is given the chunks are kept there (the following pre-norm reads them)."""
    for c in range(D // DC):
        c0 = c * DC
        xs = nl.ndarray((PMAX, HC, DC), dtype=streams.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[HC * D, PMAX], [D, HC], [1, DC]], offset=r0 * HC * D + c0))
        ys = nl.ndarray((PMAX, DC), dtype=y.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ys, src=y.ap(pattern=[[D, PMAX], [1, DC]], offset=r0 * D + c0))
        ob = ob_full[:, :, c0:c0 + DC] if ob_full is not None else nl.ndarray((PMAX, HC, DC), dtype=streams.dtype,
                                                                                 buffer=nl.sbuf)
        _post_rows(ob, ys, xs, cf, DC, mode)
        nisa.dma_copy(dst=out.ap(pattern=[[HC * D, PMAX], [D, HC], [1, DC]], offset=r0 * HC * D + c0), src=ob)


def _hc_post_body(y, streams, coef, mode):
    N, H4, D = streams.shape
    nprog, p = _grid()
    _check_rows("hc_post_pf", N, D, nprog)
    kernel_assert(H4 == HC and tuple(y.shape) == (N, D) and tuple(coef.shape) == (N, NC),
                  f"hc_post_pf shapes: streams {tuple(streams.shape)}, y {tuple(y.shape)}, coef {tuple(coef.shape)}")
    R = N // nprog
    out = nl.ndarray((N, HC, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    for t in range(R // PMAX):
        r0 = p * R + t * PMAX
        cf = _load_coef(coef, r0)
        _post_tile_chunks(out, None, y, streams, cf, r0, D, mode)
    return out


def hc_post_pf(y, streams, coef):
    return _hc_post_body(y, streams, coef, "stt")


def hc_post_pf_tt(y, streams, coef):
    """Bench-only: hc_post_pf with every step on VectorE in the decode kernels' tensor_scalar + tensor_tensor form."""
    return _hc_post_body(y, streams, coef, "tt")


def hc_post_pf_gp(y, streams, coef):
    """Bench-only: hc_post_pf with output stream 3 on GpSimd."""
    return _hc_post_body(y, streams, coef, "gp")


# ------------------------------------------------------------------------------------- pre + norm (hc_pre_norm)


def _pre_consts(fnT, cst, nw, D):
    """fw [128, K * 24] bf16 (fnT), cs [128, 48] fp32 (base | scale, every row), nwb [128, D] bf16 (the norm weight
    on every partition: a partition-stride-0 DMA)."""
    K = HC * (D // PMAX)
    fw = nl.ndarray((PMAX, K * NC), dtype=fnT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=fw, src=fnT)
    cs = nl.ndarray((PMAX, 2 * NC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cst)
    nwb = nl.ndarray((PMAX, D), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwb, src=nw.ap(pattern=[[0, PMAX], [1, D]], offset=0))
    return fw, cs, nwb


def _rsqrt_rows(dst, ss, inv_n):
    """dst [128, 1] = rsqrt(ss * inv_n + EPS) on the fp32 ALUs (VectorE multiply-add, GpSimd rsqrt)."""
    nisa.tensor_scalar(dst=dst, data=ss, op0=nl.multiply, operand0=inv_n, op1=nl.add, operand1=EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=dst, data=dst, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)


def _pre_norm_tile(xs, fw, cs, nwb, h, coef, r0, D):
    """hc_pre + the block's RMS norm of one 128-row tile xs [128, 4, D] bf16 (SBUF) -> h rows [r0, r0 + 128) and coef
    rows [r0, r0 + 128) in HBM."""
    z, cf = _pre_mix_tile(xs, fw, cs, D, "base")
    _pre_finish_tile(xs, z, cf, nwb, h, coef, r0, D, "base")


def _pre_mix_tile(xs, fw, cs, D, mode):
    """Phase 1 of a tile: the RMS statistics, the bf16 normalized streams, the TensorE transposes and the projection,
    z and pre / post -> (z, cf). mode "base": xn of odd streams on GpSimd; "v": on VectorE (the same fp32 multiply and
    bf16 rounding)."""
    f32, bf16 = nl.float32, xs.dtype
    Q = D // PMAX

    # ---- fp32 RMS statistics of the flattened streams
    ssj = nl.ndarray((PMAX, HC), dtype=f32, buffer=nl.sbuf)
    for j in range(HC):
        junk = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=junk, op=nl.square, data=xs[:, j, :], reduce_op=nl.add, reduce_res=ssj[:, j:j + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    ss = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=ssj, axis=1)
    rs = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    _rsqrt_rows(rs, ss, 1.0 / (HC * D))

    # ---- mix projection: xn = bf16(x * r), TensorE transposes of [rows, k-block] (k = j D + part Q + q), 128
    # accumulating matmuls into one fp32 PSUM tile [128 rows, 24]
    ps_m = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.psum)
    for j in range(HC):
        xn = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)
        if j % 2 == 0:
            nisa.activation(dst=xn, op=nl.copy, data=xs[:, j, :], scale=rs)
        else:
            nisa.tensor_scalar(dst=xn, data=xs[:, j, :], op0=nl.multiply, operand0=rs,
                               engine=nisa.engine.gpsimd if mode == "base" else nisa.engine.vector)
        xq = xn.reshape((PMAX, PMAX, Q))  # [row, part, q]
        for g0 in range(0, Q, TR_BANK):
            pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(TR_BANK):
                nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX], data=xq[:, :, g0 + k],
                                  engine=nisa.engine.tensor)
            xT = nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf)  # [part, q, row]
            nisa.tensor_copy(dst=xT.reshape((PMAX, TR_BANK * PMAX)), src=pt,
                             engine=nisa.engine.vector if (g0 // TR_BANK) % 2 == 0 else nisa.engine.scalar)
            for k in range(TR_BANK):
                kk = j * Q + g0 + k
                nisa.nc_matmul(dst=ps_m, stationary=xT[:, k, :], moving=fw[:, kk * NC:(kk + 1) * NC],
                               accumulate=kk > 0)

    # ---- coefficients, one row per partition: z / cf [128, 1, 6, 4] (fused20's tiles with N = 1)
    z = nl.ndarray((PMAX, 1, G, HC), dtype=f32, buffer=nl.sbuf)
    zf = z.reshape((PMAX, NC))
    nisa.tensor_tensor(dst=zf, data1=ps_m, data2=cs[:, NC:2 * NC], op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zf, data1=zf, data2=cs[:, 0:NC], op=nl.add, engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, 1, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, 1, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)

    return z, cf


def _pre_finish_tile(xs, z, cf, nwb, h, coef, r0, D, mode):
    """Phase 2 of a tile: the collapse, the block norm (h out), the Sinkhorn, coef out. mode "v": h = xn * w on VectorE
    instead of GpSimd (the same bf16 product)."""
    f32, bf16 = nl.float32, xs.dtype
    # ---- collapse (needs pre only) and the block norm, then the Sinkhorn
    cb16 = _collapse20(xs.reshape((PMAX, 1, HC, D)), cf, 1, D)  # [128, 1, D] bf16
    col = cb16.reshape((PMAX, D))
    junk2 = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)
    ss2 = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=junk2, op=nl.square, data=col, reduce_op=nl.add, reduce_res=ss2,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    r2 = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    _rsqrt_rows(r2, ss2, 1.0 / D)
    xn2 = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)  # bf16(col * r2)
    nisa.activation(dst=xn2, op=nl.copy, data=col, scale=r2)
    hb = nl.ndarray((PMAX, D), dtype=bf16, buffer=nl.sbuf)  # bf16(xn * w)
    nisa.tensor_tensor(dst=hb, data1=xn2, data2=nwb, op=nl.multiply,
                       engine=nisa.engine.gpsimd if mode == "base" else nisa.engine.vector)
    nisa.dma_copy(dst=h.ap(pattern=[[D, PMAX], [1, D]], offset=r0 * D), src=hb)

    c5 = _sinkhorn20(z, 1)  # [128, 1, 5, 5]: comb [i, j] in [:, :, 0:4, 0:4]
    nisa.dma_copy(dst=coef.ap(pattern=[[NC, PMAX], [1, 2 * HC]], offset=r0 * NC),
                  src=cf.reshape((PMAX, NC))[:, 0:2 * HC])
    nisa.dma_copy(dst=coef.ap(pattern=[[NC, PMAX], [HC, HC], [1, HC]], offset=r0 * NC + 2 * HC),
                  src=c5[:, 0, 0:HC, 0:HC])


def _check_pre(name, N, D, fnT, cst, nw):
    K = HC * (D // PMAX)
    kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (PMAX, 2 * NC)
                  and tuple(nw.shape) == (D,), f"{name}: fnT / cst / nw shapes {tuple(fnT.shape)} / "
                  f"{tuple(cst.shape)} / {tuple(nw.shape)}")


def hc_pre_norm_pf(streams, fnT, cst, nw):
    N, H4, D = streams.shape
    nprog, p = _grid()
    _check_rows("hc_pre_norm_pf", N, D, nprog)
    kernel_assert(H4 == HC, f"hc_pre_norm_pf needs 4 streams: {tuple(streams.shape)}")
    _check_pre("hc_pre_norm_pf", N, D, fnT, cst, nw)
    R = N // nprog
    h = nl.ndarray((N, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    coef = nl.ndarray((N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
    fw, cs, nwb = _pre_consts(fnT, cst, nw, D)
    for t in range(R // PMAX):
        r0 = p * R + t * PMAX
        xs = nl.ndarray((PMAX, HC, D), dtype=streams.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[HC * D, PMAX], [D, HC], [1, D]], offset=r0 * HC * D))
        _pre_norm_tile(xs, fw, cs, nwb, h, coef, r0, D)
    return h, coef


def hc_pre_norm_pf2(streams, fnT, cst, nw):
    """Bench-only (plan 15 step 2): hc_pre_norm_pf with the tiles software-pipelined (every tile's streams loaded and
    projected before any tile's collapse / norm / Sinkhorn, so TensorE / ScalarE work of one tile overlaps the VectorE
    chain of the other) and the GpSimd steps on VectorE; the same math (bitwise hc_pre_norm_pf expected)."""
    N, H4, D = streams.shape
    nprog, p = _grid()
    _check_rows("hc_pre_norm_pf2", N, D, nprog)
    kernel_assert(H4 == HC, f"hc_pre_norm_pf2 needs 4 streams: {tuple(streams.shape)}")
    _check_pre("hc_pre_norm_pf2", N, D, fnT, cst, nw)
    R = N // nprog
    h = nl.ndarray((N, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    coef = nl.ndarray((N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
    fw, cs, nwb = _pre_consts(fnT, cst, nw, D)
    # i15 plan 41: the tiles pipelined in groups of PF2_GROUP (N <= 512: one group, the parent's kernel; N 1024: two
    # groups, so at most PF2_GROUP tiles' streams (32 KiB per partition each) are resident at once). Row-local math.
    nt = R // PMAX
    for g0 in range(0, nt, PF2_GROUP):
        tiles = []
        for t in range(g0, min(nt, g0 + PF2_GROUP)):
            r0 = p * R + t * PMAX
            xs = nl.ndarray((PMAX, HC, D), dtype=streams.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[HC * D, PMAX], [D, HC], [1, D]], offset=r0 * HC * D))
            tiles.append((xs, r0))
        mixed = [_pre_mix_tile(xs, fw, cs, D, "v") for xs, _ in tiles]
        for (xs, r0), (z, cf) in zip(tiles, mixed):
            _pre_finish_tile(xs, z, cf, nwb, h, coef, r0, D, "v")
    return h, coef


def hc_post_pre_norm_pf(y, streams, coef_in, fnT, cst, nw):
    N, H4, D = streams.shape
    nprog, p = _grid()
    _check_rows("hc_post_pre_norm_pf", N, D, nprog)
    kernel_assert(H4 == HC and tuple(y.shape) == (N, D) and tuple(coef_in.shape) == (N, NC),
                  f"hc_post_pre_norm_pf shapes: streams {tuple(streams.shape)}, y {tuple(y.shape)}, coef_in "
                  f"{tuple(coef_in.shape)}")
    _check_pre("hc_post_pre_norm_pf", N, D, fnT, cst, nw)
    R = N // nprog
    out = nl.ndarray((N, HC, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    h = nl.ndarray((N, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    coef = nl.ndarray((N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
    fw, cs, nwb = _pre_consts(fnT, cst, nw, D)
    for t in range(R // PMAX):
        r0 = p * R + t * PMAX
        cfin = _load_coef(coef_in, r0)
        ob = nl.ndarray((PMAX, HC, D), dtype=streams.dtype, buffer=nl.sbuf)  # the new streams of the tile
        _post_tile_chunks(out, ob, y, streams, cfin, r0, D, "stt")
        _pre_norm_tile(ob, fw, cs, nwb, h, coef, r0, D)
    return out, h, coef
