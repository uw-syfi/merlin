"""TP4-sharded HC (plan 41 probe, Phase 0A): the front and tail NKI kernels of an HC combine+mix whose BF16 weights
are split over the 4 LNC2 cores of one chip, ROW PATH ONLY (probe grade; not on the served path).

Restored from commit 0837adf's `ops/hc_nki_parts.py` (the "sliced HC weights, option B" of ops/hyperconnection.md),
with its feature-on-partition decode path (N <= 32) and its debug outputs removed: that path packed 16 up-GEMM
accumulation groups into one PSUM bank, which gives wrong results on the SDK 2.33 image (hyperconnection.md "2-chip
TP8"), and the served `hc_nki` kernel runs the row path at every row count since. Every PSUM accumulation group owns
its tile from bank offset 0; the bf16 PE transposes use an even PSUM column stride (odd N failed neuronx-cc's
verifier, j59).

Part g of `parts` (the 4 ranks of a chip) holds every stream's hidden columns [g W, (g + 1) W), W = H / parts. The
streams stay replicated, so the statistics are local; the collectives between and after the kernels are the
caller's (probe_pd/hc_parts.py):

    front_g  [combine]  x = streams + y * 2 sigmoid(inj_prev / 4)   (all columns of the program's 2 streams; written)
             stats      r_s = rsqrt(sum_h x_s^2 / H + eps)            (all columns; written [N, 4] fp32)
             down       pre_g = sum_s r_s (x_s[g] @ Wd'_s[g]^T)       fp32 [P, N, R + 4], one partial per program
    <caller> all-reduce (or all-gather) of pre over the parts
    tail_g   lora = silu(pre[:R] / 4), inj = pre[R:];  mixed[:, g W:(g + 1) W] = sum_s sigmoid(lora @ up_s[g]^T) a_s[g]
             a_s = x_s (1 + norm_s) r_s / 4
    <caller> all-gather of the mixed slices over the parts

The LNC2 programs split the work without exchanges: the front by stream pairs (each writes its own pre partial), the
tail by 128-column blocks of the part's W columns. The part index g is a [1, 1] int32 input read by scalar-offset
HWDGE DMAs (streams viewed [N, 4, parts, W]), so every rank runs the same graph.

Weights (probe_pd/hc_parts.prep_part): wd [128, 4 JC (R + 4)] = hc_nki's one-program layout of the part's
[down; inject] (1 + norm); up [128, JC KC 4 128], up[p, ((j KC + kc) 4 + s) 128 + h] = up_w[s W + 128 j + h, 128 kc + p]
(zero rows past R); w1 [1, 4 W] fp32 = 1 + norm of the part's features.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
PSUM_FMAX = 512  # fp32 columns per PSUM bank
HC = 4
EPS = 1e-6
R_LORA = 320


def _ld(dst, src):
    nisa.dma_copy(dst=dst, src=src)


def _part_cols(dst, xs, p_sb, n0, nt, s, c0, cw):
    """dst [nt, cw] <- columns [c0, c0 + cw) of stream s's part-g slice, rows n0.. (xs viewed [N, 4, parts, W]; g =
    p_sb at run time: a scalar-offset HWDGE read on the [N 4 parts, W] row view)."""
    N, _, G, W = xs.shape
    rows = xs.reshape((N * HC * G, W))
    nisa.dma_copy(dst=dst, src=rows.ap(pattern=[[HC * G * W, nt], [1, cw]], offset=n0 * HC * G * W + s * G * W + c0,
                                       scalar_offset=p_sb, indirect_dim=0),
                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _grid():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    return nprog, (nl.program_id(0) if nl.program_ndim() else 0)


def _part_index(part):
    p_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=p_sb, src=part, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    return p_sb


def _front(xs, y, ginj, part, wd, with_combine):
    N, HCx, G, W = xs.shape
    H = G * W
    D = HC * H
    JC = W // PMAX
    NCH = HC * JC
    RP = wd.shape[1] // NCH
    NI = RP - R_LORA
    nprog, k = _grid()
    SP = HC // nprog  # streams of this program
    s0 = k * SP
    kernel_assert(HCx == HC and W % PMAX == 0 and HC % nprog == 0,
                  f"streams view [N, {HC}, parts, W] with W % {PMAX} == 0; grid {nprog}")
    kernel_assert(tuple(wd.shape) == (PMAX, NCH * RP) and RP <= PSUM_FMAX and NI in (0, HC),
                  f"wd shape {tuple(wd.shape)}")
    NT = min(N, PMAX)
    n_rt = (N + PMAX - 1) // PMAX
    NTE = NT + NT % 2  # even PSUM stride of the bf16 transposes (4-byte aligned slices at odd N)
    CT = min(SP * JC, 1024 // NTE)

    new = nl.ndarray((N, D), dtype=xs.dtype, buffer=nl.shared_hbm) if with_combine else None
    pre_o = nl.ndarray((nprog, N, RP), dtype=nl.float32, buffer=nl.shared_hbm)
    rr_o = nl.ndarray((N, HC), dtype=nl.float32, buffer=nl.shared_hbm)

    p_sb = _part_index(part)
    wd_sb = nl.ndarray((PMAX, SP * JC * RP), dtype=wd.dtype, buffer=nl.sbuf)
    xf = nl.ndarray((NT, SP * H), dtype=xs.dtype, buffer=nl.sbuf)  # this program's streams, all columns
    xo = nl.ndarray((NT, SP * W), dtype=xs.dtype, buffer=nl.sbuf)  # their part-g columns
    sq = nl.ndarray((NT, H), dtype=nl.float32, buffer=nl.sbuf)
    xT = nl.ndarray((PMAX, SP * JC, NT), dtype=xs.dtype, buffer=nl.sbuf)
    ss = nl.ndarray((NT, SP), dtype=nl.float32, buffer=nl.sbuf)
    rr = nl.ndarray((NT, SP), dtype=nl.float32, buffer=nl.sbuf)
    pre = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pst = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    if with_combine:
        st = nl.ndarray((NT, SP * H), dtype=xs.dtype, buffer=nl.sbuf)
        yb = nl.ndarray((NT, H), dtype=y.dtype, buffer=nl.sbuf)
        so = nl.ndarray((NT, SP * W), dtype=xs.dtype, buffer=nl.sbuf)
        yo = nl.ndarray((NT, W), dtype=y.dtype, buffer=nl.sbuf)
        gi = nl.ndarray((NT, HC), dtype=ginj.dtype, buffer=nl.sbuf)
        gs = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)

    for rt in range(n_rt):
        n0 = rt * PMAX
        nt = min(PMAX, N - n0)
        # ---- this program's streams: every column (statistics, combine) and the part-g columns (down GEMM)
        src = st if with_combine else xf
        _ld(dst=src[0:nt, 0:SP * H], src=xs.ap(pattern=[[D, nt], [1, SP * H]], offset=n0 * D + s0 * H))
        dsto = so if with_combine else xo
        for i in range(SP):
            _part_cols(dsto[0:nt, i * W:(i + 1) * W], xs, p_sb, n0, nt, s0 + i, 0, W)
        if with_combine:
            _ld(dst=yb[0:nt, 0:H], src=y.ap(pattern=[[H, nt], [1, H]], offset=n0 * H))
            _ld(dst=gi[0:nt, 0:HC], src=ginj[n0:n0 + nt, 0:HC])
            yrows = y.reshape((N * G, W))
            nisa.dma_copy(dst=yo[0:nt, 0:W], src=yrows.ap(pattern=[[H, nt], [1, W]], offset=n0 * H,
                                                           scalar_offset=p_sb, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.activation(dst=gs[0:nt, 0:HC], op=nl.sigmoid, data=gi[0:nt, 0:HC], scale=1.0 / HC)
            nisa.tensor_scalar(dst=gs[0:nt, 0:HC], data=gs[0:nt, 0:HC], op0=nl.multiply, operand0=2.0)
            for i in range(SP):  # the same op on the same values: the part-g columns equal the full combine's
                s = s0 + i
                nisa.scalar_tensor_tensor(dst=xf[0:nt, i * H:(i + 1) * H], data=yb[0:nt, 0:H], op0=nl.multiply,
                                          operand0=gs[0:nt, s:s + 1], op1=nl.add, operand1=st[0:nt, i * H:(i + 1) * H])
                nisa.scalar_tensor_tensor(dst=xo[0:nt, i * W:(i + 1) * W], data=yo[0:nt, 0:W], op0=nl.multiply,
                                          operand0=gs[0:nt, s:s + 1], op1=nl.add, operand1=so[0:nt, i * W:(i + 1) * W])
            nisa.dma_copy(dst=new.ap(pattern=[[D, nt], [1, SP * H]], offset=n0 * D + s0 * H), src=xf[0:nt, 0:SP * H])

        # ---- per-stream statistics over all H columns (fp32, Scalar Engine accumulator)
        for i in range(SP):
            nisa.activation(dst=sq[0:nt, 0:H], op=nl.square, data=xf[0:nt, i * H:(i + 1) * H], reduce_op=nl.add,
                            reduce_res=ss[0:nt, i:i + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.tensor_scalar(dst=rr[0:nt, 0:SP], data=ss[0:nt, 0:SP], op0=nl.multiply, operand0=1.0 / H, op1=nl.add,
                           operand1=EPS)
        nisa.activation(dst=rr[0:nt, 0:SP], op=nl.rsqrt, data=rr[0:nt, 0:SP])
        nisa.dma_copy(dst=rr_o[n0:n0 + nt, s0:s0 + SP], src=rr[0:nt, 0:SP])

        # ---- part-g x^T chunks on the Tensor Engine
        for c0 in range(0, SP * JC, CT):
            cn = min(CT, SP * JC - c0)
            tp = nl.ndarray((PMAX, CT, NTE), dtype=xs.dtype, buffer=nl.psum)
            for c in range(cn):
                ci = c0 + c
                nisa.nc_transpose(dst=tp[0:PMAX, c, 0:nt], data=xo[0:nt, ci * PMAX:(ci + 1) * PMAX])
            nisa.tensor_copy(dst=xT[0:PMAX, c0:c0 + cn, 0:nt], src=tp[0:PMAX, 0:cn, 0:nt])

        if rt == 0:
            _ld(dst=wd_sb[0:PMAX, 0:SP * JC * RP], src=wd[0:PMAX, s0 * JC * RP:(s0 + SP) * JC * RP])

        # ---- per-stream down/inject GEMMs over the part-g features; this program's pre = sum_s r_s P_s
        for i in range(SP):
            ps = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.psum)
            for j in range(JC):
                ci = i * JC + j
                nisa.nc_matmul(dst=ps[0:nt, 0:RP], stationary=xT[0:PMAX, ci, 0:nt],
                               moving=wd_sb[0:PMAX, ci * RP:(ci + 1) * RP], accumulate=(j > 0))
            dst = pre if i == 0 else pst
            nisa.activation(dst=dst[0:nt, 0:RP], op=nl.copy, data=ps[0:nt, 0:RP], scale=rr[0:nt, i:i + 1])
            if i > 0:
                nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pst[0:nt, 0:RP], op=nl.add)
        nisa.dma_copy(dst=pre_o[k, n0:n0 + nt, 0:RP], src=pre[0:nt, 0:RP])

    return new, pre_o, rr_o


def _tail(pre_in, xs, rr_in, part, up, w1):
    N, HCx, G, W = xs.shape
    JC = W // PMAX
    PIN, _, RP = pre_in.shape  # partials to sum (in order): the front's per-program partials, summed or gathered
    R = R_LORA
    NI = RP - R
    KC = up.shape[1] // (JC * HC * PMAX)
    nprog, k = _grid()
    per = (JC + nprog - 1) // nprog  # 128-column blocks of the part's W per program
    j0 = min(JC, k * per)
    nj = min(JC, j0 + per) - j0
    kernel_assert(HCx == HC and W % PMAX == 0 and nj > 0, f"streams view [N, {HC}, parts, W], W % {PMAX} == 0, "
                                                          f"at least one 128-column block per program")
    kernel_assert(NI in (0, HC) and KC * PMAX >= R and tuple(up.shape) == (PMAX, JC * KC * HC * PMAX),
                  f"pre {tuple(pre_in.shape)}, up {tuple(up.shape)}")
    kernel_assert(tuple(w1.shape) == (1, HC * W), f"w1 {tuple(w1.shape)}")
    NT = min(N, PMAX)
    n_rt = (N + PMAX - 1) // PMAX
    NTE = NT + NT % 2
    UB = KC * HC * PMAX  # up columns per 128-column block

    mixed = nl.ndarray((N, W), dtype=xs.dtype, buffer=nl.shared_hbm)
    inj = nl.ndarray((N, NI), dtype=xs.dtype, buffer=nl.shared_hbm) if NI else None

    p_sb = _part_index(part)
    up_sb = nl.ndarray((PMAX, nj * UB), dtype=up.dtype, buffer=nl.sbuf)
    xo = nl.ndarray((NT, HC * nj * PMAX), dtype=xs.dtype, buffer=nl.sbuf)  # [n, (s, this program's blocks)]
    pre = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pst = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    rr = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    rq = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    lora = nl.ndarray((NT, KC * PMAX), dtype=xs.dtype, buffer=nl.sbuf)
    loraT = nl.ndarray((PMAX, KC, NT), dtype=xs.dtype, buffer=nl.sbuf)
    out_sb = nl.ndarray((NT, nj * PMAX), dtype=xs.dtype, buffer=nl.sbuf)
    w1_sb = nl.ndarray((NT, HC * W), dtype=nl.float32, buffer=nl.sbuf)
    a_sb = nl.ndarray((NT, HC * nj * PMAX), dtype=xs.dtype, buffer=nl.sbuf)
    sig = nl.ndarray((NT, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    prod = nl.ndarray((NT, HC, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((NT, PMAX), dtype=nl.float32, buffer=nl.sbuf)
    if NI:
        inj_sb = nl.ndarray((NT, NI), dtype=xs.dtype, buffer=nl.sbuf)
    if KC * PMAX > R:  # lora columns past R stay 0, so the zero rows of up^T never meet uninitialized SBUF
        nisa.memset(dst=lora[0:NT, R:KC * PMAX], value=0.0)

    for rt in range(n_rt):
        n0 = rt * PMAX
        nt = min(PMAX, N - n0)
        _ld(dst=pre[0:nt, 0:RP], src=pre_in[0, n0:n0 + nt, 0:RP])
        for q in range(1, PIN):  # fixed order: every rank sums the same partials the same way
            _ld(dst=pst[0:nt, 0:RP], src=pre_in[q, n0:n0 + nt, 0:RP])
            nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pst[0:nt, 0:RP], op=nl.add)
        _ld(dst=rr[0:nt, 0:HC], src=rr_in[n0:n0 + nt, 0:HC])
        for s in range(HC):
            _part_cols(xo[0:nt, s * nj * PMAX:(s + 1) * nj * PMAX], xs, p_sb, n0, nt, s, j0 * PMAX, nj * PMAX)
        if rt == 0:  # weights: this program's up blocks (one run per partition) and the (1 + norm) affine
            _ld(dst=up_sb[0:PMAX, 0:nj * UB], src=up[0:PMAX, j0 * UB:(j0 + nj) * UB])
            _ld(dst=w1_sb[0:NT, 0:HC * W], src=w1.ap(pattern=[[0, NT], [1, HC * W]], offset=0))
        nisa.tensor_scalar(dst=rq[0:nt, 0:HC], data=rr[0:nt, 0:HC], op0=nl.multiply, operand0=1.0 / HC)

        if NI and k == 0:
            nisa.tensor_copy(dst=inj_sb[0:nt, 0:NI], src=pre[0:nt, R:RP])
            nisa.dma_copy(dst=inj[n0:n0 + nt, 0:NI], src=inj_sb[0:nt, 0:NI])
        # silu(p / 4) = (p / 4) * sigmoid(p / 4)
        nisa.activation(dst=pst[0:nt, 0:R], op=nl.sigmoid, data=pre[0:nt, 0:R], scale=1.0 / HC)
        nisa.scalar_tensor_tensor(dst=lora[0:nt, 0:R], data=pre[0:nt, 0:R], op0=nl.multiply, operand0=1.0 / HC,
                                  op1=nl.multiply, operand1=pst[0:nt, 0:R])
        lt = nl.ndarray((PMAX, KC, NTE), dtype=xs.dtype, buffer=nl.psum)
        for kc in range(KC):
            nisa.nc_transpose(dst=lt[0:PMAX, kc, 0:nt], data=lora[0:nt, kc * PMAX:(kc + 1) * PMAX])
        nisa.tensor_copy(dst=loraT[0:PMAX, 0:KC, 0:nt], src=lt[0:PMAX, 0:KC, 0:nt])

        for s in range(HC):  # a_s = x_s * r_s / 4 * (1 + norm_s)  (bf16)
            c = s * W + j0 * PMAX
            nisa.scalar_tensor_tensor(dst=a_sb[0:nt, s * nj * PMAX:(s + 1) * nj * PMAX],
                                      data=xo[0:nt, s * nj * PMAX:(s + 1) * nj * PMAX], op0=nl.multiply,
                                      operand0=rq[0:nt, s:s + 1], op1=nl.multiply,
                                      operand1=w1_sb[0:nt, c:c + nj * PMAX])
        for jj in range(nj):
            for s in range(HC):
                g = nl.ndarray((NT, PMAX), dtype=nl.float32, buffer=nl.psum)
                for kc in range(KC):
                    b = jj * UB + (kc * HC + s) * PMAX
                    nisa.nc_matmul(dst=g[0:nt, 0:PMAX], stationary=loraT[0:PMAX, kc, 0:nt],
                                   moving=up_sb[0:PMAX, b:b + PMAX], accumulate=(kc > 0))
                nisa.activation(dst=sig[0:nt, 0:PMAX], op=nl.sigmoid, data=g[0:nt, 0:PMAX])
                a0 = (s * nj + jj) * PMAX
                nisa.tensor_tensor(dst=prod[0:nt, s, 0:PMAX], data1=sig[0:nt, 0:PMAX],
                                   data2=a_sb[0:nt, a0:a0 + PMAX], op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:nt, 0:PMAX], data1=prod[0:nt, 0, 0:PMAX], data2=prod[0:nt, 1, 0:PMAX],
                               op=nl.add)
            nisa.tensor_tensor(dst=acc[0:nt, 0:PMAX], data1=acc[0:nt, 0:PMAX], data2=prod[0:nt, 2, 0:PMAX],
                               op=nl.add)
            nisa.tensor_tensor(dst=out_sb[0:nt, jj * PMAX:(jj + 1) * PMAX], data1=acc[0:nt, 0:PMAX],
                               data2=prod[0:nt, 3, 0:PMAX], op=nl.add)
        nisa.dma_copy(dst=mixed[n0:n0 + nt, j0 * PMAX:(j0 + nj) * PMAX], src=out_sb[0:nt, 0:nj * PMAX])

    return mixed, inj


# Entry points (probe-local names; the NKI cache key also salts this file's source: probe nki_cache_key).
def tp_hc_front_kernel(streams4, y3, inj_prev, part, wd):
    """Probe row-path front, with the combine: streams [N, 4, parts, W], y [N, parts, W], inj_prev [N, 4],
    part [1, 1] int32 -> (new streams [N, 4H], pre_part [P, N, R(+4)] fp32 (one partial per program), r [N, 4] fp32)."""
    return _front(streams4, y3, inj_prev, part, wd, True)


def tp_hc_tail_kernel(pre, streams4, rr, part, up, w1):
    """Probe row-path tail: pre [PIN, N, R(+4)] fp32 (partials summed here in order), streams [N, 4, parts, W] (the new
    streams), r [N, 4] fp32, part [1, 1] -> (mixed part [N, W], inj [N, 4]) or the mixed part only (final mixer)."""
    mixed, inj = _tail(pre, streams4, rr, part, up, w1)
    if inj is None:
        return mixed
    return mixed, inj
