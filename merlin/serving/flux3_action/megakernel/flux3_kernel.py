"""One NKI megakernel for a whole FLUX-3 action chunk step (4 UniPC steps x 2 CFG DiT evaluations).

Layout conventions (all activations live in HBM scratch between phases):

* token-major ``[rows, features]``: residual streams (FP32), raw Q/K/V (BF16).
* "BT" (blocked transposed) BF16 layout of a token-major ``A [rows, K]``: a 2-D tensor
  ``[rows, KT*128]`` with ``BT[t*128 + p, kt*128 + j] = A[t*128 + j, kt*128 + p]``; one tile row
  block ``BT[t*128:(t+1)*128, :]`` is exactly the matmul stationary operand (K on partitions)
  of token tile t.  Matmul inputs (normalized activations, attention output, MLP hidden) use it.
* QT/KT: ``[NH*HD, rows]`` BF16, head h is rows ``h*128:(h+1)*128`` (head dim on partitions).

Two row layouts share the scratch buffers: the *mode* layout (each stream padded to whole tiles,
txt twice for the two CFG contexts) and the *joint* layout (the concatenated 3173-token sequence).

Phases (each a function with HBM inputs / outputs):
  preamble: txt_in projections, content embeddings, time MLP, modulations, modulation tables
  per block: ln_modulate -> projections (q, k, v, mlp_in + SiLU gate) -> qk_norm_rope
             -> attention -> out_mlp_residual
  mode stack (txt / video_cond / action_cond once per call; video / action once per step)
  joint stack (per CFG pass), final layers, CFG combine + UniPC (linear combination of velocities)

Work sharing: conditioning streams' mode blocks run once per call, video/action mode blocks
once per denoise step (shared by both CFG passes); the joint blocks run per CFG pass.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from flux3_consts import STREAMS, cdiv

BF16 = nl.bfloat16
F32 = nl.float32
EPS = 1e-6


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def _is_static(v):
    return isinstance(v, int)


def hv(t2d, r, c, nr, nc):
    """HBM 2-D window ``[nr, nc]`` at row r, column c (ints or run-time scalars)."""
    C = t2d.shape[1]
    if _is_static(r) and _is_static(c):
        return t2d[r:r + nr, c:c + nc]
    return t2d.ap(pattern=[[C, nr], [1, nc]], offset=0, scalar_offset=r * C + c, indirect_dim=1)


def hv_bcast(t2d, r, c, nr, nc):
    """Row ``r`` (columns c..c+nc) of an HBM 2-D tensor broadcast to ``nr`` partitions."""
    C = t2d.shape[1]
    if _is_static(r) and _is_static(c):
        return t2d.ap(pattern=[[0, nr], [1, nc]], offset=r * C + c)
    return t2d.ap(pattern=[[0, nr], [1, nc]], offset=0, scalar_offset=r * C + c, indirect_dim=1)


def tloop(n, body):
    """Run body(i) for i in range(n): a run-time loop, or a direct call when n == 1."""
    if n == 1:
        body(0)
    else:
        nl.fori_loop(0, n, body)


def pe_transpose(dst_sb, src_sb, np_, nf):
    """dst [nf, np_] = src [np_, nf]^T through the Tensor Engine (BF16)."""
    ps = nl.ndarray((128, 128), dtype=BF16, buffer=nl.psum)
    nisa.nc_transpose(dst=ps[0:nf, 0:np_], data=src_sb)
    nisa.tensor_copy(dst=dst_sb, src=ps[0:nf, 0:np_])


# ---------------------------------------------------------------------------------------------
# generic pieces
# ---------------------------------------------------------------------------------------------
def to_bt(src, src_r0, nvalid, K, dst, dst_r0):
    """Token-major ``src`` rows [src_r0, src_r0 + nvalid) (any float dtype) -> BT tiles of ``dst``
    starting at row dst_r0.  Rows beyond nvalid of the last tile are zero."""
    KT = cdiv(K, 128)
    ntiles = cdiv(nvalid, 128)

    def body(t, msz):
        xb = nl.ndarray((128, K), dtype=BF16, buffer=nl.sbuf)
        if msz < 128:
            nisa.memset(dst=xb, value=0.0)
        if src.dtype == BF16:
            nisa.dma_copy(dst=xb[0:msz, :], src=hv(src, src_r0 + t * 128, 0, msz, K))
        else:
            x = nl.ndarray((128, K), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x[0:msz, :], src=hv(src, src_r0 + t * 128, 0, msz, K))
            nisa.tensor_copy(dst=xb[0:msz, :], src=x[0:msz, :])
        xt = nl.ndarray((128, KT * 128), dtype=BF16, buffer=nl.sbuf)
        for kt in range(KT):
            ksz = min(128, K - kt * 128)
            pe_transpose(xt[0:ksz, kt * 128:(kt + 1) * 128], xb[:, kt * 128:kt * 128 + ksz], 128, ksz)
        kp = min(K, 128)
        nisa.dma_copy(dst=hv(dst, dst_r0 + t * 128, 0, kp, KT * 128), src=xt[0:kp, :])

    nfull = nvalid // 128
    if nfull > 1:
        nl.fori_loop(0, nfull, lambda t: body(t, 128))
    elif nfull == 1:
        body(0, 128)
    if nvalid % 128:
        body(nfull, nvalid % 128)


def linear(srcs, wsets, NB, nblk, ntiles, epilogue):
    """Token-tiled matmul ``out_o[tok, n] = sum_i A_i[tok, :] @ W_oi[n, :]^T``.

    srcs:  list of (A_bt, a_r0, K): BT activations, token tile t at rows a_r0 + t*128.
    wsets: per output o, a list (one per src) of (W2d, w_r0): torch-layout weight rows
           [w_r0 + nb*NB, w_r0 + (nb+1)*NB) for output block nb.
    epilogue(t, nb, [psum_o [128, NB] FP32]).
    Weights are transposed on chip (Tensor Engine) once per output block and reused over all
    token tiles; activations stream per token tile."""
    nch = cdiv(NB, 128)

    def nb_body(nb):
        wts = []
        for ws in wsets:
            row = []
            for i, (W, w_r0) in enumerate(ws):
                K = srcs[i][2]
                KTi = cdiv(K, 128)
                wt = nl.ndarray((128, KTi, NB), dtype=BF16, buffer=nl.sbuf)
                for c in range(nch):
                    csz = min(128, NB - c * 128)
                    for g in range(cdiv(KTi, 24)):
                        k0 = g * 24 * 128
                        kw = min(24 * 128, K - k0)
                        raw = nl.ndarray((128, 24 * 128), dtype=BF16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=raw[0:csz, 0:kw], src=hv(W, w_r0 + nb * NB + c * 128, k0, csz, kw))
                        for kk in range(cdiv(kw, 128)):
                            ksz = min(128, kw - kk * 128)
                            pe_transpose(wt[0:ksz, g * 24 + kk, c * 128:c * 128 + csz],
                                         raw[0:csz, kk * 128:kk * 128 + ksz], csz, ksz)
                row.append(wt)
            wts.append(row)

        def t_body(t):
            atiles = []
            for (A, a_r0, K) in srcs:
                KTi = cdiv(K, 128)
                kp = min(K, 128)
                a = nl.ndarray((128, KTi * 128), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=a[0:kp, :], src=hv(A, a_r0 + t * 128, 0, kp, KTi * 128))
                atiles.append(a)
            pss = []
            for o in range(len(wsets)):
                ps = nl.ndarray((128, NB), dtype=F32, buffer=nl.psum)
                idx = 0
                total = sum(cdiv(K, 128) for (_, _, K) in srcs)
                for i, (A, a_r0, K) in enumerate(srcs):
                    for kt in range(cdiv(K, 128)):
                        ksz = min(128, K - kt * 128)
                        nisa.nc_matmul(dst=ps, stationary=atiles[i][0:ksz, kt * 128:(kt + 1) * 128],
                                       moving=wts[o][i][0:ksz, kt, :], accumulate=(idx > 0))
                        idx += 1
                assert idx == total
                pss.append(ps)
            epilogue(t, nb, pss)

        tloop(ntiles, t_body)

    tloop(nblk, nb_body)


# ---------------------------------------------------------------------------------------------
# block phases
# ---------------------------------------------------------------------------------------------
def ln_modulate(X, x_r0, ntiles, D, tab, shift_r0, scale_r0, dst_bt, d_r0, bcast=None):
    """Phase 1: LayerNorm (FP32, no affine) then ``xn * (1 + scale) + shift`` from per-row
    FP32 tables, cast to BF16 and written in BT layout. bcast = (row, shift_col, scale_col):
    one (shift, scale) row of ``tab`` for every token instead (shift_r0 / scale_r0 unused)."""
    KT = D // 128

    def body(t):
        x = nl.ndarray((128, D), dtype=X.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=hv(X, x_r0 + t * 128, 0, 128, D))
        junk = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
        s1 = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=junk, op=nl.copy, data=x, reduce_op=nl.add, reduce_res=s1,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nmean = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nmean, data=s1, op0=nl.multiply, operand0=-1.0 / D)
        s2 = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=junk, op=nl.square, data=x, bias=nmean, scale=1.0, reduce_op=nl.add,
                        reduce_res=s2, reduce_cmd=nisa.reduce_cmd.reset_reduce)
        var = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=var, data=s2, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS)
        rstd = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=rstd, op=nl.rsqrt, data=var)
        nb = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=nb, data1=nmean, data2=rstd, op=nl.multiply)
        xn = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=xn, op=nl.copy, data=x, bias=nb, scale=rstd)
        sc = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
        sh = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
        if bcast is None:
            nisa.dma_copy(dst=sc, src=hv(tab, scale_r0 + t * 128, 0, 128, D))
            nisa.dma_copy(dst=sh, src=hv(tab, shift_r0 + t * 128, 0, 128, D))
        else:
            row, shift_c, scale_c = bcast
            nisa.dma_copy(dst=sc, src=hv_bcast(tab, row, scale_c, 128, D))
            nisa.dma_copy(dst=sh, src=hv_bcast(tab, row, shift_c, 128, D))
        nisa.tensor_tensor(dst=junk, data1=xn, data2=sc, op=nl.multiply)
        nisa.tensor_tensor(dst=junk, data1=junk, data2=xn, op=nl.add)
        xm = nl.ndarray((128, D), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xm, data1=junk, data2=sh, op=nl.add)
        xt = nl.ndarray((128, D), dtype=BF16, buffer=nl.sbuf)
        for kt in range(KT):
            pe_transpose(xt[:, kt * 128:(kt + 1) * 128], xm[:, kt * 128:(kt + 1) * 128], 128, 128)
        nisa.dma_copy(dst=hv(dst_bt, d_r0 + t * 128, 0, 128, D), src=xt)

    tloop(ntiles, body)


def projections(g, XMT, base, ntiles, W, li, Q, K, V, HBT):
    """Phase 2: q, k, v (token-major BF16) and the gated MLP hidden silu(gate) * up (BT layout)."""
    D, F = g.D, g.F

    def store_tok(dst):
        def epi(t, nb, pss):
            y = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=pss[0])
            nisa.dma_copy(dst=hv(dst, base + t * 128, nb * 512, 128, 512), src=y)
        return epi

    for name, dst in (("wq", Q), ("wk", K), ("wv", V)):
        linear([(XMT, base, D)], [[(W[name], li * D)]], 512, D // 512, ntiles, store_tok(dst))

    def mlp_epi(t, nb, pss):
        gate = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=gate, op=nl.silu, data=pss[0])
        up = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=up, src=pss[1])
        h = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h, data1=gate, data2=up, op=nl.multiply)
        ht = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
        for c in range(4):
            pe_transpose(ht[:, c * 128:(c + 1) * 128], h[:, c * 128:(c + 1) * 128], 128, 128)
        nisa.dma_copy(dst=hv(HBT, base + t * 128, nb * 512, 128, 512), src=ht)

    linear([(XMT, base, D)], [[(W["mlp_in"], li * 2 * F)], [(W["mlp_in"], li * 2 * F + F)]],
           512, F // 512, ntiles, mlp_epi)


def qk_norm_rope(g, Q, K, base, ntiles, W, li, rope, QT, KT):
    """Phase 3: per-head RMSNorm (FP32) times the learned scale, interleaved RoPE (FP32),
    then transpose each head to [HD, tokens] for attention."""
    D, NH, HD = g.D, g.NH, g.HD
    half = HD // 2

    def body(t):
        cs = nl.ndarray((128, HD), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cs, src=hv(rope, base + t * 128, 0, 128, HD))
        cos = cs[:, 0:half]
        sin = cs[:, half:HD]
        for (src, nname, dstT) in ((Q, "q_norm", QT), (K, "k_norm", KT)):
            nw = nl.ndarray((128, HD), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=nw, src=hv_bcast(W[nname], li, 0, 128, HD))
            x = nl.ndarray((128, D), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=hv(src, base + t * 128, 0, 128, D))
            yt = nl.ndarray((128, NH, 128), dtype=BF16, buffer=nl.sbuf)
            for h in range(NH):
                xh = x[:, h * HD:(h + 1) * HD]
                junk = nl.ndarray((128, HD), dtype=F32, buffer=nl.sbuf)
                ss = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.activation(dst=junk, op=nl.square, data=xh, reduce_op=nl.add, reduce_res=ss,
                                reduce_cmd=nisa.reduce_cmd.reset_reduce)
                ms = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ms, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=EPS)
                rr = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.activation(dst=rr, op=nl.rsqrt, data=ms)
                xn = nl.ndarray((128, HD), dtype=F32, buffer=nl.sbuf)
                nisa.activation(dst=xn, op=nl.copy, data=xh, scale=rr)
                nisa.tensor_tensor(dst=xn, data1=xn, data2=nw, op=nl.multiply)
                ev = xn[:, 0:HD:2]
                od = xn[:, 1:HD:2]
                y = nl.ndarray((128, HD), dtype=BF16, buffer=nl.sbuf)
                t1 = nl.ndarray((128, half), dtype=F32, buffer=nl.sbuf)
                t2 = nl.ndarray((128, half), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t1, data1=cos, data2=ev, op=nl.multiply)
                nisa.tensor_tensor(dst=t2, data1=sin, data2=od, op=nl.multiply)
                nisa.tensor_tensor(dst=y[:, 0:HD:2], data1=t1, data2=t2, op=nl.subtract)
                nisa.tensor_tensor(dst=t1, data1=sin, data2=ev, op=nl.multiply)
                nisa.tensor_tensor(dst=t2, data1=cos, data2=od, op=nl.multiply)
                nisa.tensor_tensor(dst=y[:, 1:HD:2], data1=t1, data2=t2, op=nl.add)
                pe_transpose(yt[:, h, :], y, 128, 128)
            # QT rows h*128 + d, columns = tokens
            for h in range(NH):
                nisa.dma_copy(dst=hv(dstT, h * HD, base + t * 128, 128, 128), src=yt[:, h, :])

    tloop(ntiles, body)


def attention(g, QT, KT, V, base, n, ABT):
    """Phase 4: unmasked softmax attention within rows [base, base + n) per head.
    Scores and softmax in FP32, probabilities BF16, output normalized in FP32 then BF16,
    written in BT layout (kt = head)."""
    NH, HD = g.NH, g.HD
    scale = HD ** -0.5
    ntk = cdiv(n, 128)
    nq = cdiv(n, 128)

    def h_body(h):
        ks = nl.ndarray((128, n), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=ks, src=hv(KT, h * HD, base, 128, n))
        vs = nl.ndarray((128, ntk, HD), dtype=BF16, buffer=nl.sbuf)
        for kt in range(ntk):
            ksz = min(128, n - kt * 128)
            nisa.dma_copy(dst=vs[0:ksz, kt, :], src=hv(V, base + kt * 128, h * HD, ksz, HD))

        def q_body(t):
            q = nl.ndarray((128, 128), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q, src=hv(QT, h * HD, base + t * 128, 128, 128))
            S = nl.ndarray((128, n), dtype=F32, buffer=nl.sbuf)
            for c in range(cdiv(n, 512)):
                csz = min(512, n - c * 512)
                ps = nl.ndarray((128, 512), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps[:, 0:csz], stationary=q, moving=ks[:, c * 512:c * 512 + csz])
                nisa.tensor_copy(dst=S[:, c * 512:c * 512 + csz], src=ps[:, 0:csz])
            mx = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=S, axis=1)
            nmx = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-scale)
            P = nl.ndarray((128, n), dtype=BF16, buffer=nl.sbuf)
            ssum = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
            nisa.activation(dst=P, op=nl.exp, data=S, bias=nmx, scale=scale, reduce_op=nl.add,
                            reduce_res=ssum, reduce_cmd=nisa.reduce_cmd.reset_reduce)
            PT = nl.ndarray((128, ntk, 128), dtype=BF16, buffer=nl.sbuf)
            for kt in range(ntk):
                ksz = min(128, n - kt * 128)
                pe_transpose(PT[0:ksz, kt, :], P[:, kt * 128:kt * 128 + ksz], 128, ksz)
            O = nl.ndarray((128, HD), dtype=F32, buffer=nl.psum)
            for kt in range(ntk):
                ksz = min(128, n - kt * 128)
                nisa.nc_matmul(dst=O, stationary=PT[0:ksz, kt, :], moving=vs[0:ksz, kt, :],
                               accumulate=(kt > 0))
            rs = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rs, data=ssum)
            o = nl.ndarray((128, HD), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=O, op0=nl.multiply, operand0=rs)
            ot = nl.ndarray((128, 128), dtype=BF16, buffer=nl.sbuf)
            pe_transpose(ot, o, 128, 128)
            nisa.dma_copy(dst=hv(ABT, base + t * 128, h * HD, 128, 128), src=ot)

        tloop(nq, q_body)

    nl.fori_loop(0, NH, h_body)


def out_mlp_residual(g, ABT, HBT, base, ntiles, W, li, X, x_r0, tab, gate_r0):
    """Phase 5: x += gate * (attn @ wo^T + hidden @ mlp_out^T), FP32 residual."""
    D, F = g.D, g.F
    NB = 256

    def epi(t, nb, pss):
        x = nl.ndarray((128, NB), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=hv(X, x_r0 + t * 128, nb * NB, 128, NB))
        gt = nl.ndarray((128, NB), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gt, src=hv(tab, gate_r0 + t * 128, nb * NB, 128, NB))
        tmp = nl.ndarray((128, NB), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp, data1=pss[0], data2=gt, op=nl.multiply)
        nisa.tensor_tensor(dst=x, data1=x, data2=tmp, op=nl.add)
        nisa.dma_copy(dst=hv(X, x_r0 + t * 128, nb * NB, 128, NB), src=x)

    linear([(ABT, base, D), (HBT, base, F)], [[(W["wo"], li * D), (W["mlp_out"], li * D)]],
           NB, D // NB, ntiles, epi)


def block(g, S, X, base, n, W, li, tab, tab_r0, TR, rope):
    """One pre-LN adaLN block over rows [base, base + n) of X (in place).

    tab rows: tab_r0 + k*TR + row, k = 0 shift, 1 scale, 2 gate."""
    ntiles = cdiv(n, 128)
    ln_modulate(X, base, ntiles, g.D, tab, tab_r0 + base, tab_r0 + TR + base, S["XMT"], base)
    projections(g, S["XMT"], base, ntiles, W, li, S["Q"], S["K"], S["V"], S["HBT"])
    qk_norm_rope(g, S["Q"], S["K"], base, ntiles, W, li, rope, S["QT"], S["KT"])
    attention(g, S["QT"], S["KT"], S["V"], base, n, S["ABT"])
    out_mlp_residual(g, S["ABT"], S["HBT"], base, ntiles, W, li, X, base, tab, tab_r0 + 2 * TR + base)


# ---------------------------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------------------------
WEIGHT_NAMES = ("emb_video", "emb_video_cond", "emb_action", "emb_action_cond", "txt_in", "time_in1",
                "time_in2", "early_mod", "single_mod",
                "mode_wq", "mode_wk", "mode_wv", "mode_wo", "mode_mlp_in", "mode_mlp_out",
                "mode_q_norm", "mode_k_norm",
                "single_wq", "single_wk", "single_wv", "single_wo", "single_mlp_in", "single_mlp_out",
                "single_q_norm", "single_k_norm",
                "final_mod_video", "final_video", "final_mod_action", "final_action")
INPUT_NAMES = ("text", "null_text", "video_cond", "state", "video_noise", "action_noise")
CONST_NAMES = ("coef", "tft", "rope_j", "rope_m")
ARG_NAMES = WEIGHT_NAMES + INPUT_NAMES + CONST_NAMES


def make_kernel(g):
    D, F, NH, HD = g.D, g.F, g.NH, g.HD
    R = g.R
    MD, SD, STEPS = g.mode_depth, g.single_depth, g.steps
    CV, CA = g.C_V, g.C_A
    VR, AR = g.VR, g.AR
    JR = R
    MR = R
    moff, joff, n = g.moff, g.joff, g.n
    NT = STEPS + 1                # time rows: ticks, then t = 0
    TPAD = 8

    def kernel(*args):
        A = dict(zip(ARG_NAMES, args))
        # ---- flattened weight views ---------------------------------------------------------
        def flat(name, rows):
            t = A[name]
            return t.reshape((rows, t.shape[-1]))
        ns = len(STREAMS)
        WM = {"wq": flat("mode_wq", ns * MD * D), "wk": flat("mode_wk", ns * MD * D),
              "wv": flat("mode_wv", ns * MD * D), "wo": flat("mode_wo", ns * MD * D),
              "mlp_in": flat("mode_mlp_in", ns * MD * 2 * F), "mlp_out": flat("mode_mlp_out", ns * MD * D),
              "q_norm": flat("mode_q_norm", ns * MD), "k_norm": flat("mode_k_norm", ns * MD)}
        WS = {"wq": flat("single_wq", SD * D), "wk": flat("single_wk", SD * D),
              "wv": flat("single_wv", SD * D), "wo": flat("single_wo", SD * D),
              "mlp_in": flat("single_mlp_in", SD * 2 * F), "mlp_out": flat("single_mlp_out", SD * D),
              "q_norm": flat("single_q_norm", SD), "k_norm": flat("single_k_norm", SD)}
        early = flat("early_mod", ns * 3 * D)
        single = flat("single_mod", ns * 3 * D)
        coef, tft, rope_j, rope_m = A["coef"], A["tft"], A["rope_j"], A["rope_m"]
        state2 = A["state"].reshape((1, CA))

        # ---- outputs ------------------------------------------------------------------------
        actions = nl.ndarray((n["action"], CA), dtype=F32, buffer=nl.shared_hbm)
        video_latent = nl.ndarray((n["video"], CV), dtype=F32, buffer=nl.shared_hbm)

        # ---- scratch ------------------------------------------------------------------------
        XMB = nl.ndarray((MR, D), dtype=F32, buffer=nl.hbm)        # mode-layout residuals
        XJ = nl.ndarray((JR, D), dtype=F32, buffer=nl.hbm)         # joint residual
        S = {"XMT": nl.ndarray((R, D), dtype=BF16, buffer=nl.hbm),
             "Q": nl.ndarray((R, D), dtype=BF16, buffer=nl.hbm),
             "K": nl.ndarray((R, D), dtype=BF16, buffer=nl.hbm),
             "V": nl.ndarray((R, D), dtype=BF16, buffer=nl.hbm),
             "QT": nl.ndarray((D, R), dtype=BF16, buffer=nl.hbm),
             "KT": nl.ndarray((D, R), dtype=BF16, buffer=nl.hbm),
             "ABT": nl.ndarray((R, D), dtype=BF16, buffer=nl.hbm),
             "HBT": nl.ndarray((R, F), dtype=BF16, buffer=nl.hbm)}
        INBT = nl.ndarray((128, g.CTX), dtype=BF16, buffer=nl.hbm)   # BT staging of small inputs
        CBT = nl.ndarray((VR, 128), dtype=BF16, buffer=nl.hbm)      # BT of content samples
        H1BT = nl.ndarray((128, D), dtype=BF16, buffer=nl.hbm)
        SVBT = nl.ndarray((128, D), dtype=BF16, buffer=nl.hbm)
        MODV = nl.ndarray((2 * ns * TPAD, 3 * D), dtype=F32, buffer=nl.hbm)
        FMODV = nl.ndarray((2 * TPAD, 2 * D), dtype=F32, buffer=nl.hbm)
        JTAB = nl.ndarray((STEPS * 3 * JR, D), dtype=F32, buffer=nl.hbm)
        MTAB = nl.ndarray((STEPS * 3 * MR, D), dtype=F32, buffer=nl.hbm)
        FTAB = nl.ndarray((STEPS * 2 * JR, D), dtype=F32, buffer=nl.hbm)
        FBT = nl.ndarray((VR, D), dtype=BF16, buffer=nl.hbm)
        VELP_V = nl.ndarray((2 * VR, CV), dtype=F32, buffer=nl.hbm)
        VELP_A = nl.ndarray((2 * AR, CA), dtype=F32, buffer=nl.hbm)
        VEL_V = nl.ndarray((STEPS * VR, CV), dtype=F32, buffer=nl.hbm)
        VEL_A = nl.ndarray((STEPS * AR, CA), dtype=F32, buffer=nl.hbm)
        NOISE_V = nl.ndarray((VR, CV), dtype=F32, buffer=nl.hbm)
        NOISE_A = nl.ndarray((AR, CA), dtype=F32, buffer=nl.hbm)

        # ---- init: zero velocity history and padded noise rows --------------------------------
        zv = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
        nisa.memset(dst=zv, value=0.0)
        for r0 in range(0, STEPS * VR, 128):
            nisa.dma_copy(dst=VEL_V[r0:r0 + 128, :], src=zv)
        for r0 in range(0, VR, 128):
            nisa.dma_copy(dst=NOISE_V[r0:r0 + 128, :], src=zv)
        for r0 in range(0, STEPS * AR, 128):
            nisa.dma_copy(dst=VEL_A[r0:r0 + 128, :], src=zv[:, 0:CA])
        nisa.dma_copy(dst=NOISE_A[0:AR, :], src=zv[0:AR, 0:CA])
        for r0 in range(0, n["video"], 128):
            m = min(128, n["video"] - r0)
            tv = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tv[0:m, :], src=A["video_noise"][r0:r0 + m, :])
            nisa.dma_copy(dst=NOISE_V[r0:r0 + m, :], src=tv[0:m, :])
        ta = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ta[0:n["action"], :], src=A["action_noise"])
        nisa.dma_copy(dst=NOISE_A[0:n["action"], :], src=ta[0:n["action"], :])

        # ============================ preamble ================================================
        def store_rows(dst, r0, ncols, nrows=128):
            def epi(t, nb, pss):
                y = nl.ndarray((128, ncols), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y[0:nrows, :], src=pss[0][0:nrows, :])
                nisa.dma_copy(dst=hv(dst, r0 + t * 128, nb * ncols, nrows, ncols), src=y[0:nrows, :])
            return epi

        # text projections (both contexts) -> mode layout rows
        for ci, name in enumerate(("null_text", "text")):
            to_bt(A[name], 0, g.LTXT, g.CTX, INBT, 0)
            linear([(INBT, 0, g.CTX)], [[(A["txt_in"], 0)]], 128, D // 128, 1,
                   store_rows(XMB, moff["txt%d" % ci], 128))
        # video_cond embedding
        to_bt(A["video_cond"], 0, n["video_cond"], CV, CBT, 0)
        linear([(CBT, 0, CV)], [[(A["emb_video_cond"], 0)]], 512, D // 512, cdiv(n["video_cond"], 128),
               store_rows(XMB, moff["video_cond"], 512))
        # action_cond embedding of (state * action_scale) in BF16
        st = nl.ndarray((1, CA), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=state2)
        stb = nl.ndarray((1, CA), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=stb, data=st, op0=nl.multiply, operand0=g.action_scale)
        STG = nl.ndarray((1, CA), dtype=F32, buffer=nl.hbm)
        nisa.dma_copy(dst=STG, src=stb)
        to_bt(STG, 0, 1, CA, CBT, 0)
        linear([(CBT, 0, CA)], [[(A["emb_action_cond"], 0)]], 512, D // 512, 1,
               store_rows(XMB, moff["action_cond"], 512))

        # time MLP on NT time rows: h1 = silu(tf @ W1^T); vec = h1 @ W2^T; sv = silu(vec)
        def time1_epi(t, nb, pss):
            h = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            nisa.activation(dst=h, op=nl.silu, data=pss[0])
            ht = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            for c in range(4):
                pe_transpose(ht[:, c * 128:(c + 1) * 128], h[:, c * 128:(c + 1) * 128], 128, 128)
            nisa.dma_copy(dst=hv(H1BT, 0, nb * 512, 128, 512), src=ht)

        linear([(tft, 0, 256)], [[(A["time_in1"], 0)]], 512, D // 512, 1, time1_epi)

        def time2_epi(t, nb, pss):
            vb = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vb, src=pss[0])           # vec in BF16, as the reference
            h = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            nisa.activation(dst=h, op=nl.silu, data=vb)
            ht = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
            for c in range(4):
                pe_transpose(ht[:, c * 128:(c + 1) * 128], h[:, c * 128:(c + 1) * 128], 128, 128)
            nisa.dma_copy(dst=hv(SVBT, 0, nb * 512, 128, 512), src=ht)

        linear([(H1BT, 0, D)], [[(A["time_in2"], 0)]], 512, D // 512, 1, time2_epi)

        # modulations: MODV[(stack*ns + stream)*TPAD + time_row, 3D]
        for stack, Wmod in enumerate((early, single)):
            def mod_stream(si, stack=stack, Wmod=Wmod):
                def epi(t, nb, pss):
                    y = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=y[0:TPAD, :], src=pss[0][0:TPAD, :])
                    nisa.dma_copy(dst=hv(MODV, (stack * ns + si) * TPAD, nb * 512, TPAD, 512), src=y[0:TPAD, :])
                linear([(SVBT, 0, D)], [[(Wmod, si * 3 * D)]], 512, 3 * D // 512, 1, epi)
            nl.fori_loop(0, ns, mod_stream)
        for fi, name in enumerate(("final_mod_video", "final_mod_action")):
            def epi(t, nb, pss, fi=fi):
                y = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y[0:TPAD, :], src=pss[0][0:TPAD, :])
                nisa.dma_copy(dst=hv(FMODV, fi * TPAD, nb * 512, TPAD, 512), src=y[0:TPAD, :])
            linear([(SVBT, 0, D)], [[(A[name], 0)]], 512, 2 * D // 512, 1, epi)

        # per-row modulation tables (broadcast DMAs): tab[(s*K + kind)*TR + row, D]
        noisy = ("video", "action")
        for s in range(STEPS):
            for si, m in enumerate(STREAMS):
                trow = s if m in noisy else STEPS
                for kind in range(3):
                    # joint stack
                    srow = (1 * ns + si) * TPAD + trow
                    nisa.dma_copy(dst=JTAB[(s * 3 + kind) * JR + joff[m]:(s * 3 + kind) * JR + joff[m] + n[m], :],
                                  src=hv_bcast(MODV, srow, kind * D, n[m], D))
                    # mode stack (padded rows of each stream included)
                    srow = (0 * ns + si) * TPAD + trow
                    keys = ("txt0", "txt1") if m == "txt" else (m,)
                    rows = cdiv(n[m], 128) * 128
                    for key in keys:
                        r0 = (s * 3 + kind) * MR + moff[key]
                        nisa.dma_copy(dst=MTAB[r0:r0 + rows, :], src=hv_bcast(MODV, srow, kind * D, rows, D))
            for fi, (m, rows) in enumerate((("video", VR), ("action", AR))):
                for kind in range(2):       # final_mod rows: shift, then scale
                    r0 = (s * 2 + kind) * JR + joff[m]
                    nisa.dma_copy(dst=FTAB[r0:r0 + rows, :], src=hv_bcast(FMODV, fi * TPAD + s, kind * D, rows, D))

        # mode blocks of the step-independent streams (once per call; txt once per context)
        sidx = {m: i for i, m in enumerate(STREAMS)}

        def txt_ctx(ci):
            def depth(d):
                block(g, S, XMB, ci * 128 + moff["txt0"], n["txt"], WM, sidx["txt"] * MD + d, MTAB, 0, MR, rope_m)
            nl.fori_loop(0, MD, depth)
        nl.fori_loop(0, 2, txt_ctx)
        for m in ("video_cond", "action_cond"):
            def depth(d, m=m):
                block(g, S, XMB, moff[m], n[m], WM, sidx[m] * MD + d, MTAB, 0, MR, rope_m)
            nl.fori_loop(0, MD, depth)

        # ============================ denoising steps =========================================
        def combine(s_row, t, NOISE, VEL, rows_per, C, acc):
            """acc[128, C] = coef[s_row, 0] * noise + sum_j coef[s_row, 1 + j] * VEL_j (FP32)."""
            cf = nl.ndarray((128, 8), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cf, src=hv(coef, s_row * 128, 0, 128, 8))
            x = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=hv(NOISE, t * 128, 0, 128, C))
            nisa.tensor_scalar(dst=acc, data=x, op0=nl.multiply, operand0=cf[:, 0:1])
            for j in range(STEPS):
                v = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=v, src=hv(VEL, j * rows_per + t * 128, 0, 128, C))
                nisa.scalar_tensor_tensor(dst=acc, data=v, op0=nl.multiply, operand0=cf[:, 1 + j:2 + j],
                                          op1=nl.add, operand1=acc)

        def embed_samples(s, NOISE, VEL, rows_per, C, ntiles, emb, dst_r0):
            def body(t):
                acc = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                combine(s, t, NOISE, VEL, rows_per, C, acc)
                xb = nl.ndarray((128, C), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xb, src=acc)
                xt = nl.ndarray((128, 128), dtype=BF16, buffer=nl.sbuf)
                pe_transpose(xt[0:C, :], xb, 128, C)
                nisa.dma_copy(dst=hv(CBT, t * 128, 0, C, 128), src=xt[0:C, :])
            tloop(ntiles, body)
            linear([(CBT, 0, C)], [[(emb, 0)]], 512, D // 512, ntiles, store_rows(XMB, dst_r0, 512))

        def final_layer(XJr0, ntiles, s, fi, Wf, C, VELP, rows_per, ci):
            ln_modulate(XJ, XJr0, ntiles, D, FTAB, s * 2 * JR + XJr0, (s * 2 + 1) * JR + XJr0, FBT, 0)

            def epi(t, nb, pss):
                y = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y, src=pss[0])
                nisa.dma_copy(dst=hv(VELP, ci * rows_per + t * 128, 0, 128, C), src=y)
            linear([(FBT, 0, D)], [[(Wf, 0)]], C, 1, ntiles, epi)

        def cfg_combine(s, VELP, VEL, rows_per, C, ntiles, gscale):
            def body(t):
                a = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                b = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=a, src=hv(VELP, t * 128, 0, 128, C))
                nisa.dma_copy(dst=b, src=hv(VELP, rows_per + t * 128, 0, 128, C))
                d = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d, data1=b, data2=a, op=nl.subtract)
                nisa.scalar_tensor_tensor(dst=d, data=d, op0=nl.multiply, operand0=gscale, op1=nl.add, operand1=a)
                nisa.dma_copy(dst=hv(VEL, s * rows_per + t * 128, 0, 128, C), src=d)
            tloop(ntiles, body)

        VT, AT = VR // 128, AR // 128

        def step(s):
            # model inputs of this step (BF16 at the model boundary) -> content embeddings
            embed_samples(s, NOISE_V, VEL_V, VR, CV, VT, A["emb_video"], moff["video"])
            embed_samples(s, NOISE_A, VEL_A, AR, CA, AT, A["emb_action"], moff["action"])
            # video / action mode blocks, shared by both CFG passes
            for m in ("video", "action"):
                def depth(d, m=m):
                    block(g, S, XMB, moff[m], n[m], WM, sidx[m] * MD + d, MTAB, s * 3 * MR, MR, rope_m)
                nl.fori_loop(0, MD, depth)

            def cfg_pass(ci):
                # assemble the joint sequence: txt of this context, then the content streams
                for m in STREAMS:
                    src_r0 = ci * 128 + moff["txt0"] if m == "txt" else moff[m]
                    for r0 in range(0, n[m], 512):
                        rr = min(512, n[m] - r0)
                        nisa.dma_copy(dst=XJ[joff[m] + r0:joff[m] + r0 + rr, :], src=hv(XMB, src_r0 + r0, 0, rr, D))

                def layer(l):
                    block(g, S, XJ, 0, g.JN, WS, l, JTAB, s * 3 * JR, JR, rope_j)
                nl.fori_loop(0, SD, layer)
                final_layer(joff["video"], VT, s, 0, A["final_video"], CV, VELP_V, VR, ci)
                final_layer(joff["action"], AT, s, 1, A["final_action"], CA, VELP_A, AR, ci)
            nl.fori_loop(0, 2, cfg_pass)
            cfg_combine(s, VELP_V, VEL_V, VR, CV, VT, g.g_video)
            cfg_combine(s, VELP_A, VEL_A, AR, CA, AT, g.g_action)

        nl.fori_loop(0, STEPS, step)

        # ============================ outputs ================================================
        for t in range(VT):
            acc = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
            combine(STEPS, t, NOISE_V, VEL_V, VR, CV, acc)
            m = min(128, n["video"] - t * 128)
            nisa.dma_copy(dst=video_latent[t * 128:t * 128 + m, :], src=acc[0:m, :])
        acc = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
        combine(STEPS, 0, NOISE_A, VEL_A, AR, CA, acc)
        res = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=res, data=acc, op0=nl.multiply, operand0=1.0 / g.action_scale)
        nisa.dma_copy(dst=actions, src=res[0:n["action"], :])
        return actions, video_latent

    return kernel


def jit_kernel(g):
    k = make_kernel(g)

    def flux3_step(emb_video, emb_video_cond, emb_action, emb_action_cond, txt_in, time_in1, time_in2,
                   early_mod, single_mod, mode_wq, mode_wk, mode_wv, mode_wo, mode_mlp_in, mode_mlp_out,
                   mode_q_norm, mode_k_norm, single_wq, single_wk, single_wv, single_wo, single_mlp_in,
                   single_mlp_out, single_q_norm, single_k_norm, final_mod_video, final_video,
                   final_mod_action, final_action, text, null_text, video_cond, state, video_noise,
                   action_noise, coef, tft, rope_j, rope_m):
        return k(emb_video, emb_video_cond, emb_action, emb_action_cond, txt_in, time_in1, time_in2,
                 early_mod, single_mod, mode_wq, mode_wk, mode_wv, mode_wo, mode_mlp_in, mode_mlp_out,
                 mode_q_norm, mode_k_norm, single_wq, single_wk, single_wv, single_wo, single_mlp_in,
                 single_mlp_out, single_q_norm, single_k_norm, final_mod_video, final_video,
                 final_mod_action, final_action, text, null_text, video_cond, state, video_noise,
                 action_noise, coef, tft, rope_j, rope_m)

    return nki.jit(flux3_step)
