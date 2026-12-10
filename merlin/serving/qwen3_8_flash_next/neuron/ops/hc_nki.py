"""Fused HC mix (and HC combine + mix) NKI kernels (hyperconnection impl "nki"; see ops/hyperconnection.md).

Plain functions: the caller applies `nki.jit` and launches on the LNC grid ([2] at LNC2, [1] also works).

Math (per row n, stream s = 0..3, H = 2560, R = 320; reference ops/hyperconnection.py):
    [combine]  x_s   = streams_s + y * 2*sigmoid(inj_prev_s / 4)               (rounded to bf16, written out)
    stats      ss_s  = sum_h x_s^2 (fp32);  r_s = rsqrt(ss_s / H + eps)
    down       pre   = sum_s r_s * (x_s @ Wd'_s^T)  fp32, Wd' = [down; inject] * (1 + norm)  ([R+4, 4H])
    lora       lora  = silu(pre[:R] / 4)  -> bf16;   inj = pre[R:] -> bf16
    up         gate  = lora @ up^T  (fp32 PSUM)
    mix        mixed = sum_s sigmoid(gate_s) * a_s,   a_s = x_s * (1 + norm_s) * r_s / 4   (a_s bf16, sum fp32)
The per-stream RMS scale r_s is applied after the down GEMM (it is a per-row, per-group scalar), so the GEMM runs
on the raw bf16 x and the (1 + norm) affine is folded into the stacked down/inject weights once at weight-prep time.

LNC split: program k of P owns the hidden half h in [k*HH, (k+1)*HH) (HH = H / P) of EVERY stream: it loads those
columns of x, computes its partial per-stream sums of squares and per-stream partial down GEMMs over its 4*HH
features, and swaps the [N, 4*(R+4) + 4] fp32 partials with the peer (`nisa.sendrecv`) so both programs hold the
full statistics and pre-activations (a + b in the same order on both: identical results). The up GEMM and the
mix are then local: program k computes gate columns s*H + k*HH + [0, HH) for each s and writes mixed[:, k*HH..].

Layout: rows on partitions (N tiles of <= 128 rows). x is transposed on the Tensor Engine (128-column chunks) for
the down GEMM (x^T stationary [128, n], weights moving [128, R+4], fp32 PSUM accumulation over the 4*HH/128 chunks
of each stream); lora^T (3 PE transposes) is stationary for the up GEMM, up^T moving in <= 512-column chunks.

Weight inputs (built by `hyperconnection.prep_nki`, bf16 unless noted):
    wd [P, 128, NCH*RP]   wd[k, p, ci*RP + r] = Wd'[r, s*H + k*HH + j*128 + p],  ci = s*(HH/128) + j, RP = R(+4)
    up [P, 128, KC*4*HH]  up[k, p, kc*4*HH + 4*c0 + s*cw + h] = up_w[s*H + k*HH + c0 + h, kc*128 + p]  (zero rows
                          past R), i.e. per 128-row block of R the columns are grouped by <= 512-wide hidden chunk
                          [c0, c0 + cw) and, inside a chunk, by stream: one chunk's weights arrive in one DMA per block
    w1 [P, 4*HH] fp32     w1[k, s*HH + h] = 1 + norm[s*H + k*HH + h]
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
PSUM_FMAX = 512  # fp32 columns per PSUM bank
HC = 4
EPS = 1e-6
R_LORA = 320
SMALL_N = 32  # rows up to which the up GEMM + mix run feature-on-partition (decode); above: rows on partitions
# Decode-path (N <= SMALL_N) scheduling, measured on trn2 (hc_nki section of hyperconnection.md). On the row path
# (prefill) both cost time (the exchanges queue behind the weight streams), so they apply to the small path only.
SWAP_F32 = 256  # fp32 per partition per gpsimd_dma sendrecv (limit 1024 bytes)


def hchunks(HH):
    """<= 512-wide hidden chunks [(c0, cw)] of one program's HH columns (the up GEMM / mix grain)."""
    return [(c0, min(PSUM_FMAX, HH - c0)) for c0 in range(0, HH, PSUM_FMAX)]


def _ld(dst, src):
    nisa.dma_copy(dst=dst, src=src)


def _swap(src, dst, k, gpsimd):
    """LNC2 SBUF <-> SBUF exchange with the peer program. gpsimd: on the GpSimd DMA (<= SWAP_F32 fp32 per
    partition; lower latency on the decode path), else on the shared DMA rings."""
    if gpsimd:
        nisa.sendrecv(src=src, dst=dst, send_to_rank=(1 - k), recv_from_rank=(1 - k),
                      dma_engine=nisa.dma_engine.gpsimd_dma)
    else:
        nisa.sendrecv(src=src, dst=dst, send_to_rank=(1 - k), recv_from_rank=(1 - k))


def _load_weights(wd, up, w1, w1t, wd_sb, up_sb, w1_sb, w1t_sb, k, small, chunks, JC, RP, KC, HH, NT, NCH):
    """Weights in consumption order: down/inject per stream, the (1 + norm) affine, up^T per hidden chunk."""
    for s in range(HC):
        _ld(dst=wd_sb[0:PMAX, s * JC * RP:(s + 1) * JC * RP], src=wd[k, 0:PMAX, s * JC * RP:(s + 1) * JC * RP])
    if small:
        _ld(dst=w1t_sb[0:PMAX, 0:NCH, 0], src=w1t[k, 0:PMAX, 0:NCH])
    else:
        _ld(dst=w1_sb[0:NT, 0:HC * HH], src=w1.ap(pattern=[[0, NT], [1, HC * HH]], offset=k * HC * HH))
    for c0, cw in chunks:
        for kc in range(KC):
            b = kc * HC * HH + HC * c0
            _ld(dst=up_sb[0:PMAX, b:b + HC * cw], src=up[k, 0:PMAX, b:b + HC * cw])


def _ucol(kc, s, h, HH, chunks):
    """Column of up_sb for 128-row block kc, stream s, hidden column h (of this program's HH) (prep_nki layout)."""
    for c0, cw in chunks:
        if c0 <= h < c0 + cw:
            return kc * HC * HH + HC * c0 + s * cw + (h - c0)
    return -1


def _body(x, y, ginj, wd, up, w1, w1t, with_combine):
    N, D = x.shape
    H = D // HC
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    k = nl.program_id(0) if nl.program_ndim() else 0
    HH = H // nprog
    JC = HH // PMAX  # 128-col chunks per stream per program
    NCH = HC * JC
    R = R_LORA
    KC = up.shape[2] // (HC * HH)
    RP = wd.shape[2] // NCH
    NI = RP - R  # inject columns (4, or 0 for the final mixer)
    kernel_assert(H % (nprog * PMAX) == 0, f"H={H} must be a multiple of {nprog * PMAX}")
    kernel_assert(tuple(wd.shape) == (nprog, PMAX, NCH * RP), f"wd shape {tuple(wd.shape)}")
    kernel_assert(KC * PMAX >= R and tuple(up.shape) == (nprog, PMAX, KC * HC * HH), f"up shape {tuple(up.shape)}")
    kernel_assert(tuple(w1.shape) == (nprog, HC * HH), f"w1 shape {tuple(w1.shape)}")
    kernel_assert(tuple(w1t.shape) == (nprog, PMAX, NCH), f"w1t shape {tuple(w1t.shape)}")
    kernel_assert(RP <= PSUM_FMAX and NI in (0, HC), f"RP={RP}")
    kernel_assert(NI % nprog == 0, f"inject columns {NI} not divisible by {nprog}")
    NT = min(N, PMAX)
    n_rt = (N + PMAX - 1) // PMAX
    CT = min(NCH, 1024 // NT)  # transposes per bf16 PSUM bank
    chunks = hchunks(HH)
    small = N <= SMALL_N  # feature-on-partition up GEMM + mix (one row tile)
    JM = PSUM_FMAX // PMAX  # 128-col blocks per hidden chunk (max)

    mixed = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    inj = nl.ndarray((N, NI), dtype=x.dtype, buffer=nl.shared_hbm) if NI else None
    new = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm) if with_combine else None

    wd_sb = nl.ndarray((PMAX, NCH * RP), dtype=wd.dtype, buffer=nl.sbuf)
    up_sb = nl.ndarray((PMAX, KC * HC * HH), dtype=up.dtype, buffer=nl.sbuf)
    x_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
    sq_sb = nl.ndarray((NT, HH), dtype=nl.float32, buffer=nl.sbuf)
    xT_sb = nl.ndarray((PMAX, NCH, NT), dtype=x.dtype, buffer=nl.sbuf)
    ss = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    ss_rv = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    rr = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    rq = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    warm = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    pre = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pre_rv = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pst = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    lora = nl.ndarray((NT, KC * PMAX), dtype=x.dtype, buffer=nl.sbuf)
    loraT = nl.ndarray((PMAX, KC, NT), dtype=x.dtype, buffer=nl.sbuf)
    out_sb = nl.ndarray((NT, HH), dtype=x.dtype, buffer=nl.sbuf)
    w1t_sb = w1_sb = None
    if small:
        w1t_sb = nl.ndarray((PMAX, NCH, 1), dtype=nl.float32, buffer=nl.sbuf)
        aT = nl.ndarray((PMAX, HC, JC, NT), dtype=nl.float32, buffer=nl.sbuf)
        sigT = nl.ndarray((PMAX, HC, JC, NT), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((NT, PMAX), dtype=nl.float32, buffer=nl.sbuf)
        diag = nl.ndarray((NT, HC, NT), dtype=nl.float32, buffer=nl.sbuf)
        rqB = nl.ndarray((PMAX, HC, 1, NT), dtype=nl.float32, buffer=nl.sbuf)
        mixT = nl.ndarray((PMAX, JC, NT), dtype=nl.float32, buffer=nl.sbuf)
        mixTb = nl.ndarray((PMAX, JC, NT), dtype=x.dtype, buffer=nl.sbuf)
        nisa.memset(dst=ones[0:NT, 0:PMAX], value=1.0)
    else:
        w1_sb = nl.ndarray((NT, HC * HH), dtype=nl.float32, buffer=nl.sbuf)
        a_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
        sig = nl.ndarray((NT, HC, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((NT, HC, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf)
        acc = nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf)
    if NI:
        inj_sb = nl.ndarray((NT, NI // nprog), dtype=x.dtype, buffer=nl.sbuf)
    if with_combine:
        st_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
        y_sb = nl.ndarray((NT, HH), dtype=y.dtype, buffer=nl.sbuf)
        gi = nl.ndarray((NT, HC), dtype=ginj.dtype, buffer=nl.sbuf)
        gs = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    if KC * PMAX > R:  # lora columns past R stay 0, so the zero rows of up^T never meet uninitialized SBUF
        nisa.memset(dst=lora[0:NT, R:KC * PMAX], value=0.0)

    for rt in range(n_rt):
        n0 = rt * PMAX
        nt = min(PMAX, N - n0)
        # ---- this program's columns of every stream (and the combine inputs)
        src = st_sb if with_combine else x_sb
        for s in range(HC):
            _ld(dst=src[0:nt, s * HH:(s + 1) * HH], src=x[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH])
        if with_combine:
            _ld(dst=y_sb[0:nt, 0:HH], src=y[n0:n0 + nt, k * HH:(k + 1) * HH])
            _ld(dst=gi[0:nt, 0:HC], src=ginj[n0:n0 + nt, 0:HC])
            nisa.activation(dst=gs[0:nt, 0:HC], op=nl.sigmoid, data=gi[0:nt, 0:HC], scale=1.0 / HC)
            nisa.tensor_scalar(dst=gs[0:nt, 0:HC], data=gs[0:nt, 0:HC], op0=nl.multiply, operand0=2.0)
            for s in range(HC):
                nisa.scalar_tensor_tensor(dst=x_sb[0:nt, s * HH:(s + 1) * HH], data=y_sb[0:nt, 0:HH], op0=nl.multiply,
                                          operand0=gs[0:nt, s:s + 1], op1=nl.add,
                                          operand1=st_sb[0:nt, s * HH:(s + 1) * HH])
                nisa.dma_copy(dst=new[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH],
                              src=x_sb[0:nt, s * HH:(s + 1) * HH])

        # ---- partial per-stream sums of squares (fp32, Scalar Engine accumulator)
        for s in range(HC):
            nisa.activation(dst=sq_sb[0:nt, 0:HH], op=nl.square, data=x_sb[0:nt, s * HH:(s + 1) * HH],
                            reduce_op=nl.add, reduce_res=ss[0:nt, s:s + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)

        # ---- x^T chunks on the Tensor Engine
        for c0 in range(0, NCH, CT):
            cn = min(CT, NCH - c0)
            tp = nl.ndarray((PMAX, CT, NT), dtype=x.dtype, buffer=nl.psum)
            for c in range(cn):
                ci = c0 + c
                nisa.nc_transpose(dst=tp[0:PMAX, c, 0:nt], data=x_sb[0:nt, ci * PMAX:(ci + 1) * PMAX])
            nisa.tensor_copy(dst=xT_sb[0:PMAX, c0:c0 + cn, 0:nt], src=tp[0:PMAX, 0:cn, 0:nt])

        # ---- weights (first row tile), in consumption order
        if rt == 0:
            if small:  # weight DMAs issued in program order, ahead of the exchange's semaphore writes
                with nl.no_reorder():
                    _load_weights(wd, up, w1, w1t, wd_sb, up_sb, w1_sb, w1t_sb, k, small, chunks, JC, RP, KC, HH, NT,
                                  NCH)
            else:
                _load_weights(wd, up, w1, w1t, wd_sb, up_sb, w1_sb, w1t_sb, k, small, chunks, JC, RP, KC, HH, NT, NCH)

        # ---- LNC exchange 1: the statistics. r_s = rsqrt(ss_s / H + eps), rq_s = r_s / 4
        if nprog > 1:
            _swap(ss[0:nt, 0:HC], ss_rv[0:nt, 0:HC], k, small)
            nisa.tensor_tensor(dst=ss[0:nt, 0:HC], data1=ss[0:nt, 0:HC], data2=ss_rv[0:nt, 0:HC], op=nl.add)
        nisa.tensor_scalar(dst=rr[0:nt, 0:HC], data=ss[0:nt, 0:HC], op0=nl.multiply, operand0=1.0 / H, op1=nl.add,
                           operand1=EPS)
        nisa.activation(dst=rr[0:nt, 0:HC], op=nl.rsqrt, data=rr[0:nt, 0:HC])
        nisa.tensor_scalar(dst=rq[0:nt, 0:HC], data=rr[0:nt, 0:HC], op0=nl.multiply, operand0=1.0 / HC)
        # load the sigmoid activation table now, off the critical path
        nisa.activation(dst=warm[0:1, 0:1], op=nl.sigmoid, data=rq[0:1, 0:1])

        if small:
            # rq broadcast to every partition: rqB[p, s, n] = rq[n, s] = ones^T @ diag(rq[:, s]);
            # a^T = x^T * (1 + norm) * rq_s  (fp32, feature on partition)
            ident = nl.shared_identity_matrix(PMAX, dtype=nl.float32)
            for s in range(HC):
                nisa.tensor_scalar(dst=diag[0:nt, s, 0:nt], data=ident[0:nt, 0:nt], op0=nl.multiply,
                                   operand0=rq[0:nt, s:s + 1])
            rqp = nl.ndarray((PMAX, HC, NT), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=rqp[0:PMAX, 0:HC, 0:nt], stationary=ones[0:nt, 0:PMAX], moving=diag[0:nt, 0:HC, 0:nt])
            nisa.tensor_copy(dst=rqB[0:PMAX, 0:HC, 0, 0:nt], src=rqp[0:PMAX, 0:HC, 0:nt])
            a3 = aT.reshape((PMAX, NCH, NT))
            nisa.tensor_tensor(dst=a3[0:PMAX, 0:NCH, 0:nt], data1=xT_sb[0:PMAX, 0:NCH, 0:nt],
                               data2=w1t_sb[0:PMAX, 0:NCH, 0:1].broadcast(2, nt), op=nl.multiply)
            nisa.tensor_tensor(dst=aT[0:PMAX, 0:HC, 0:JC, 0:nt], data1=aT[0:PMAX, 0:HC, 0:JC, 0:nt],
                               data2=rqB[0:PMAX, 0:HC, 0:1, 0:nt].broadcast(2, JC), op=nl.multiply)
        else:
            # a_s = x_s * r_s / 4 * (1 + norm_s)   (bf16, like the reference's normalized xn)
            for s in range(HC):
                nisa.scalar_tensor_tensor(dst=a_sb[0:nt, s * HH:(s + 1) * HH], data=x_sb[0:nt, s * HH:(s + 1) * HH],
                                          op0=nl.multiply, operand0=rq[0:nt, s:s + 1], op1=nl.multiply,
                                          operand1=w1_sb[0:nt, s * HH:(s + 1) * HH])

        # ---- per-stream down/inject GEMMs (fp32 PSUM); this program's pre = sum_s r_s * P_s
        for s in range(HC):
            ps = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.psum)
            for j in range(JC):
                ci = s * JC + j
                nisa.nc_matmul(dst=ps[0:nt, 0:RP], stationary=xT_sb[0:PMAX, ci, 0:nt],
                               moving=wd_sb[0:PMAX, ci * RP:(ci + 1) * RP], accumulate=(j > 0))
            # PSUM evacuation scaled by r_s on the Scalar Engine, summed on the Vector Engine
            dst = pre if s == 0 else pst
            nisa.activation(dst=dst[0:nt, 0:RP], op=nl.copy, data=ps[0:nt, 0:RP], scale=rr[0:nt, s:s + 1])
            if s > 0:
                nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pst[0:nt, 0:RP], op=nl.add)

        # ---- LNC exchange 2: the pre-activations (own + peer, same order on both programs)
        if nprog > 1:
            for e0 in range(0, RP, SWAP_F32):
                e1 = min(RP, e0 + SWAP_F32)
                _swap(pre[0:nt, e0:e1], pre_rv[0:nt, e0:e1], k, small)
            nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pre_rv[0:nt, 0:RP], op=nl.add)
        if NI:
            q = NI // nprog
            nisa.tensor_copy(dst=inj_sb[0:nt, 0:q], src=pre[0:nt, R + k * q:R + (k + 1) * q])
            nisa.dma_copy(dst=inj[n0:n0 + nt, k * q:(k + 1) * q], src=inj_sb[0:nt, 0:q])
        # silu(p / 4) = (p / 4) * sigmoid(p / 4): stays on the sigmoid activation table (no table switch)
        nisa.activation(dst=pst[0:nt, 0:R], op=nl.sigmoid, data=pre[0:nt, 0:R], scale=1.0 / HC)
        nisa.scalar_tensor_tensor(dst=lora[0:nt, 0:R], data=pre[0:nt, 0:R], op0=nl.multiply, operand0=1.0 / HC,
                                  op1=nl.multiply, operand1=pst[0:nt, 0:R])

        # ---- lora^T (up GEMM operand; full 128-row blocks, rows past R are 0)
        lt = nl.ndarray((PMAX, KC, NT), dtype=x.dtype, buffer=nl.psum)
        for kc in range(KC):
            nisa.nc_transpose(dst=lt[0:PMAX, kc, 0:nt], data=lora[0:nt, kc * PMAX:(kc + 1) * PMAX])
        nisa.tensor_copy(dst=loraT[0:PMAX, 0:KC, 0:nt], src=lt[0:PMAX, 0:KC, 0:nt])

        if small:
            # gate^T per 128-feature block (up^T block stationary, lora^T moving), sigmoid, in weight-arrival order
            for c0, cw in chunks:
                nj = cw // PMAX
                j0 = c0 // PMAX
                gp = nl.ndarray((PMAX, HC, JM, NT), dtype=nl.float32, buffer=nl.psum)
                for s in range(HC):
                    for jj in range(nj):
                        for kc in range(KC):
                            b = _ucol(kc, s, c0 + jj * PMAX, HH, chunks)
                            nisa.nc_matmul(dst=gp[0:PMAX, s, jj, 0:nt], stationary=up_sb[0:PMAX, b:b + PMAX],
                                           moving=loraT[0:PMAX, kc, 0:nt], accumulate=(kc > 0))
                nisa.activation(dst=sigT[0:PMAX, 0:HC, j0:j0 + nj, 0:nt], op=nl.sigmoid,
                                data=gp[0:PMAX, 0:HC, 0:nj, 0:nt])
            # mixed^T = sum_s sigmoid(g_s) * a_s
            nisa.tensor_tensor(dst=sigT[0:PMAX, 0:HC, 0:JC, 0:nt], data1=sigT[0:PMAX, 0:HC, 0:JC, 0:nt],
                               data2=aT[0:PMAX, 0:HC, 0:JC, 0:nt], op=nl.multiply)
            nisa.tensor_tensor(dst=mixT[0:PMAX, 0:JC, 0:nt], data1=sigT[0:PMAX, 0, 0:JC, 0:nt],
                               data2=sigT[0:PMAX, 1, 0:JC, 0:nt], op=nl.add)
            nisa.tensor_tensor(dst=mixT[0:PMAX, 0:JC, 0:nt], data1=mixT[0:PMAX, 0:JC, 0:nt],
                               data2=sigT[0:PMAX, 2, 0:JC, 0:nt], op=nl.add)
            nisa.tensor_tensor(dst=mixTb[0:PMAX, 0:JC, 0:nt], data1=mixT[0:PMAX, 0:JC, 0:nt],
                               data2=sigT[0:PMAX, 3, 0:JC, 0:nt], op=nl.add)
            # back to rows (PE transposes, <= 1024 bf16 columns per PSUM bank)
            for jb in range(0, JC, 1024 // PMAX):
                nb = min(1024 // PMAX, JC - jb)
                ob = nl.ndarray((NT, 1024), dtype=x.dtype, buffer=nl.psum)
                for jj in range(nb):
                    nisa.nc_transpose(dst=ob[0:nt, jj * PMAX:(jj + 1) * PMAX], data=mixTb[0:PMAX, jb + jj, 0:nt])
                nisa.tensor_copy(dst=out_sb[0:nt, jb * PMAX:(jb + nb) * PMAX], src=ob[0:nt, 0:nb * PMAX])
        else:
            # ---- up GEMM + sigmoid mix, per hidden chunk (the weights arrive in this order)
            for c0, cw in chunks:
                for s in range(HC):
                    g = nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum)
                    for kc in range(KC):
                        b = kc * HC * HH + HC * c0 + s * cw
                        nisa.nc_matmul(dst=g[0:nt, 0:cw], stationary=loraT[0:PMAX, kc, 0:nt],
                                       moving=up_sb[0:PMAX, b:b + cw], accumulate=(kc > 0))
                    nisa.activation(dst=sig[0:nt, s, 0:cw], op=nl.sigmoid, data=g[0:nt, 0:cw])
                    nisa.tensor_tensor(dst=prod[0:nt, s, 0:cw], data1=sig[0:nt, s, 0:cw],
                                       data2=a_sb[0:nt, s * HH + c0:s * HH + c0 + cw], op=nl.multiply)
                nisa.tensor_tensor(dst=acc[0:nt, 0:cw], data1=prod[0:nt, 0, 0:cw], data2=prod[0:nt, 1, 0:cw],
                                   op=nl.add)
                nisa.tensor_tensor(dst=acc[0:nt, 0:cw], data1=acc[0:nt, 0:cw], data2=prod[0:nt, 2, 0:cw], op=nl.add)
                nisa.tensor_tensor(dst=out_sb[0:nt, c0:c0 + cw], data1=acc[0:nt, 0:cw], data2=prod[0:nt, 3, 0:cw],
                                   op=nl.add)
        nisa.dma_copy(dst=mixed[n0:n0 + nt, k * HH:(k + 1) * HH], src=out_sb[0:nt, 0:HH])

    return mixed, inj, new


def hc_mix_kernel(x, wd, up, w1, w1t):
    """x [N, 4H] bf16 -> (mixed [N, H], inj [N, 4] | None for the final mixer's weights)."""
    mixed, inj, _ = _body(x, None, None, wd, up, w1, w1t, False)
    if inj is None:
        return mixed
    return mixed, inj


def hc_combine_mix_kernel(streams, y, inj_prev, wd, up, w1, w1t):
    """streams [N, 4H], y [N, H], inj_prev [N, 4] -> (new streams [N, 4H], mixed [N, H], inj [N, 4] | None)."""
    mixed, inj, new = _body(streams, y, inj_prev, wd, up, w1, w1t, True)
    if inj is None:
        return new, mixed
    return new, mixed, inj
