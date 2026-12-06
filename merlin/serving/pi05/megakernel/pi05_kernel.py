"""One NKI kernel for a whole pi0.5 action_chunk step (10 Euler denoise steps).

Layout: activations are kept feature-major ("transposed"): a [F, T] activation lives
in SBUF as [128, F//128, T] with feature f = tile*128 + partition. Projections are
weight-stationary on W^T blocks [in, out]: every expert weight is transposed once per
call (Tensor Engine) into a private HBM W^T scratch, which all denoise steps stream
with one contiguous DMA per block. Under LNC=2 the two physical cores split each
layer's weight stream (q heads, gate/up rows, o/down input slices) and exchange FP32
partial sums of o_proj and down through shared HBM with a core barrier.

Phases:
  modulation prologue (_mod_prologue): time MLP for all denoise steps at once and all
            adaRMS modulations (37 norms x all steps) over the FP32 modulation weights,
            split over the two physical cores (attn norms / ffn norms / half the final
            norm each) into a shared-HBM scratch, joined by one core barrier.
  prologue: constants, RoPE cos/sin for the suffix positions (count of valid prefix
            tokens is computed in-kernel).
  K^T/V:    prefix K transposed and prefix V tiled once per call into each core's HBM
            scratch (the denoise steps load them with one DMA each per layer).
  W^T:      expert weights transposed once into each core's HBM scratch.
  per step: action_in -> 18 x [adaRMS, QKV + RoPE, attention, o_proj + gated residual,
            adaRMS, gate/up + gelu, down + gated residual] -> final adaRMS -> action_out
            -> Euler update.
"""

import nki
import nki.isa as nisa
import nki.language as nl

BF = nl.bfloat16
F32 = nl.float32
P = 128
EPS = 1e-6
MASK_NEG = -30000.0
# Merge the 50 suffix keys into the partial last prefix key tile (8 key tiles, not 9).
# Off: on the single-core parent it did not help in a single-rep timing (j33 vs j32).
MERGE_TAIL = False
# Weight-stream DMAs have layer-dependent (dynamic) addresses, for which the compiler
# defaults to software DGE on GpSimd; generate their descriptors in hardware instead.
HW = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _psum_group(dtype):
    # Blocks of [128, 128] per 2 KiB PSUM bank.
    return 8 if dtype == BF else 4


def _load_wT(w2d, r0, nrows, ncols, dtype, c0=0):
    """SBUF [128, ncols//128, nrows] holding W[r0:r0+nrows, c0:c0+ncols]^T (in on partitions)."""
    nt = ncols // P
    wn = nl.ndarray((nrows, ncols), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wn, src=w2d[r0:r0 + nrows, c0:c0 + ncols], **HW)
    wT = nl.ndarray((P, nt, nrows), dtype=dtype, buffer=nl.sbuf)
    g = min(_psum_group(dtype), nt)
    for gi in range(nt // g):
        pt = nl.ndarray((P, g, nrows), dtype=dtype, buffer=nl.psum)
        for j in range(g):
            it = gi * g + j
            nisa.nc_transpose(dst=pt[:, j, :], data=wn[0:nrows, it * P:(it + 1) * P])
        nisa.tensor_copy(dst=wT[:, gi * g:(gi + 1) * g, :], src=pt)
    return wT


def _bias_T(b2d, n_tiles):
    """b2d: HBM view [n_tiles, 128] (FP32). Returns SBUF [128, n_tiles] (feature on partitions)."""
    bn = nl.ndarray((n_tiles, P), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bn, src=b2d[0:n_tiles, 0:P])
    pt = nl.ndarray((P, n_tiles), dtype=F32, buffer=nl.psum)
    nisa.nc_transpose(dst=pt, data=bn)
    bT = nl.ndarray((P, n_tiles), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bT, src=pt)
    return bT


def _load_scr(scr, base, ob, nt, dtype=BF):
    """SBUF [128, nt, 128] = block ob of a W^T scratch (one contiguous DMA)."""
    wT = nl.ndarray((P, nt, P), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wT, src=scr.select(0, base + ob), **HW)
    return wT


def _proj_ws(w2d, nout, nin, xT, ntok, dtype, consume, scr=None, base=0):
    """y^T[nout, ntok] = W[nout, nin] @ x^T; xT is SBUF [128, nin//128, ntok].

    consume(ob, psum[128, ntok]) is called for each 128-row output block.
    With scr, the W^T blocks come from the W^T scratch (block base + ob) instead of
    being transposed on the Tensor Engine.
    """
    nt = nin // P
    for ob in range(nout // P):
        if scr is None:
            wT = _load_wT(w2d, ob * P, P, nin, dtype)
        else:
            wT = _load_scr(scr, base, ob, nt, dtype)
        acc = nl.ndarray((P, ntok), dtype=F32, buffer=nl.psum)
        for it in range(nt):
            nisa.nc_matmul(dst=acc, stationary=wT[:, it, :], moving=xT[:, it, :],
                           accumulate=(it > 0))
        consume(ob, acc)


def _ada_rms(hT, scale1, shift, ones_f, nt, ntok):
    """Feature-major adaRMS: hT [128, nt, ntok] BF16 -> y [128, nt, ntok] BF16.

    scale1 / shift: SBUF [128, nt] FP32 (scale1 already holds 1 + scale).
    """
    sq = nl.ndarray((P, nt, ntok), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=hT, data2=hT, op=nl.multiply)
    ss = nl.ndarray((P, ntok), dtype=F32, buffer=nl.psum)
    for t in range(nt):
        nisa.nc_matmul(dst=ss, stationary=ones_f, moving=sq[:, t, :], accumulate=(t > 0))
    ms = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ms, data=ss, op0=nl.multiply, operand0=1.0 / (nt * P),
                       op1=nl.add, operand1=EPS)
    rstd = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=rstd, op=nl.rsqrt, data=ms)
    y = nl.ndarray((P, nt, ntok), dtype=BF, buffer=nl.sbuf)
    for t in range(nt):
        tmp = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp, data1=hT[:, t, :], data2=rstd, op=nl.multiply)
        nisa.tensor_scalar(dst=y[:, t, :], data=tmp, op0=nl.multiply,
                           operand0=scale1[:, t:t + 1], op1=nl.add, operand1=shift[:, t:t + 1])
    return y


def _mod_prologue(pid, nprog, modh, time_in_weight, time_in_bias, time_out_weight, time_out_bias,
                  attn_norm_weight, attn_norm_bias, ffn_norm_weight, ffn_norm_bias,
                  final_norm_weight, final_norm_bias, time_emb):
    """Time MLP + all adaRMS modulations, split over the physical cores under LNC=2.

    Program 0 computes the 18 attn norms and row blocks 0..11 of the final norm; program 1
    the 18 ffn norms and row blocks 12..23 (both recompute the small time MLP). Writes
    modh[s*NM + j] = [P, MT] FP32 (scale+1 | shift | gate, feature-major) for all steps s.
    """
    L = attn_norm_weight.shape[0]
    W = time_in_weight.shape[0]
    STEPS = time_emb.shape[2]
    WT = W // P
    NM = 2 * L + 1
    MT = 3 * WT
    anb = attn_norm_bias.reshape((L, MT, P))
    fnb = ffn_norm_bias.reshape((L, MT, P))

    # ---------------- time MLP for all steps ----------------
    embT = nl.ndarray((P, WT, STEPS), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=embT, src=time_emb)
    b1T = _bias_T(time_in_bias.reshape((WT, P)), WT)
    b2T = _bias_T(time_out_bias.reshape((WT, P)), WT)
    c1T = nl.ndarray((P, WT, STEPS), dtype=F32, buffer=nl.sbuf)

    def _c1(ob, acc):
        nisa.activation(dst=c1T[:, ob, :], op=nl.silu, data=acc, bias=b1T[:, ob:ob + 1])
    _proj_ws(time_in_weight, W, W, embT, STEPS, F32, _c1)
    condT = nl.ndarray((P, WT, STEPS), dtype=F32, buffer=nl.sbuf)

    def _c2(ob, acc):
        nisa.activation(dst=condT[:, ob, :], op=nl.silu, data=acc, bias=b2T[:, ob:ob + 1])
    _proj_ws(time_out_weight, W, W, c1T, STEPS, F32, _c2)

    # ---------------- adaRMS modulations ----------------
    G = 4                                   # row blocks per group (512 output features)
    PG = _psum_group(F32)                   # 4 FP32 [128,128] transposes per PSUM bank

    def _modulation(w2d, b2d, j, ob0, nob):
        """w2d [3W, W] FP32 view, b2d [MT, 128] view; row blocks ob0..ob0+nob-1 of norm j:
        writes modh[s*NM + j][:, ob0:ob0+nob] for all s.

        Activation-stationary: per group of G row blocks, W^T [in, G*128] is built on the
        Tensor Engine (as before) and streamed as the moving operand against the stationary
        cond^T [in, STEPS], giving mod^T [STEPS, G*128] in one PSUM bank; the [STEPS, 128]
        pieces are transposed back to feature-major [128, STEPS] at the end."""
        bT = _bias_T(b2d, MT)
        modT = nl.ndarray((STEPS, nob * P), dtype=F32, buffer=nl.sbuf)
        for g in range(nob // G):
            r0 = (ob0 + g * G) * P
            wn = nl.ndarray((P, G, W), dtype=F32, buffer=nl.sbuf)
            for k in range(G):
                nisa.dma_copy(dst=wn[:, k, :], src=w2d[r0 + k * P:r0 + (k + 1) * P, 0:W])
            wT = nl.ndarray((P, WT, G * P), dtype=F32, buffer=nl.sbuf)
            for it in range(WT):
                pt = nl.ndarray((P, PG, P), dtype=F32, buffer=nl.psum)
                for k in range(G):
                    nisa.nc_transpose(dst=pt[:, k, :], data=wn[:, k, it * P:(it + 1) * P])
                if it % 2 == 0:
                    nisa.tensor_copy(dst=wT[:, it, :], src=pt, engine=nisa.engine.vector)
                else:
                    nisa.activation(dst=wT[:, it, :], op=nl.copy, data=pt)
            acc = nl.ndarray((STEPS, G * P), dtype=F32, buffer=nl.psum)
            for it in range(WT):
                nisa.nc_matmul(dst=acc, stationary=condT[:, it, :], moving=wT[:, it, :],
                               accumulate=(it > 0))
            nisa.tensor_copy(dst=modT[:, g * G * P:(g + 1) * G * P], src=acc)
        mp = nl.ndarray((P, nob, STEPS), dtype=F32, buffer=nl.psum)
        for o in range(nob):
            nisa.nc_transpose(dst=mp[:, o, :], data=modT[0:STEPS, o * P:(o + 1) * P])
        modj = nl.ndarray((P, nob, STEPS), dtype=F32, buffer=nl.sbuf)
        for ob in range(ob0, ob0 + nob):
            if ob < WT:
                nisa.tensor_scalar(dst=modj[:, ob - ob0, :], data=mp[:, ob - ob0, :], op0=nl.add,
                                   operand0=bT[:, ob:ob + 1], op1=nl.add, operand1=1.0)
            else:
                nisa.tensor_scalar(dst=modj[:, ob - ob0, :], data=mp[:, ob - ob0, :], op0=nl.add,
                                   operand0=bT[:, ob:ob + 1])
        for s in range(STEPS):
            nisa.dma_copy(dst=modh.select(0, j + s * NM)[:, ob0:ob0 + nob], src=modj[:, :, s])

    halves = [0, 1] if nprog == 1 else [pid]
    for h in halves:
        nw, nb = (attn_norm_weight, anb) if h == 0 else (ffn_norm_weight, fnb)

        def _mod_layer(l):
            _modulation(nw.select(0, l), nb.select(0, l), l + h * L, 0, MT)
        nl.fori_loop(0, L, _mod_layer)
        half = MT // 2
        _modulation(final_norm_weight, final_norm_bias.reshape((MT, P)), 2 * L, h * half, half)


def _pi05_body(pid, NC, actions, modh, noise, action_in_weight, action_in_bias, time_in_weight, time_in_bias,
                     time_out_weight, time_out_bias, action_out_weight, action_out_bias,
                     wq, wk, wv, wo, wg, wu, wd,
                     attn_norm_weight, attn_norm_bias, ffn_norm_weight, ffn_norm_bias,
                     final_norm_weight, final_norm_bias,
                     prefix_k, prefix_v, prefix_mask,
                     time_emb, rope_cos, rope_sin):
    T, A = noise.shape                      # 50, 32
    W = action_in_weight.shape[0]           # 1024
    L = wq.shape[0]                         # 18
    QD = wq.shape[1]                        # 2048
    KVD = wk.shape[1]                       # 256 (one KV head)
    INTER = wg.shape[1]                     # 4096
    NPRE = prefix_k.shape[1]                # 968
    STEPS = time_emb.shape[2]               # 10
    TABW = rope_cos.shape[1]
    HD = KVD
    NH = QD // HD                           # 8
    WT = W // P                             # 8
    NM = 2 * L + 1                          # 37 norms
    MT = 3 * WT                             # 24 modulation tiles per norm
    HDT = HD // P                           # 2
    NKT_PRE = (NPRE + P - 1) // P           # 8
    dt = -1.0 / STEPS
    att_scale = float(HD) ** -0.5

    pk = prefix_k.reshape((L, NPRE, HD))
    pv = prefix_v.reshape((L, NPRE, HD))

    # ---------------- prologue: constants ----------------
    ones_f = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=ones_f, value=1.0)
    ones_b = nl.ndarray((P, P), dtype=BF, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)

    # prefix mask -> additive bias per key (keys on partitions), and valid count
    mu8 = nl.ndarray((P, NKT_PRE), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(dst=mu8, value=0)
    nfull = NPRE // P
    if nfull > 0:
        nisa.dma_copy(dst=mu8[:, 0:nfull], src=prefix_mask.ap(pattern=[[1, P], [P, nfull]], offset=0))
    rem = NPRE - nfull * P
    if rem > 0:
        nisa.dma_copy(dst=mu8[0:rem, nfull:nfull + 1],
                      src=prefix_mask.ap(pattern=[[1, rem], [1, 1]], offset=nfull * P))
    mf = nl.ndarray((P, NKT_PRE), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mf, src=mu8)
    maskb = nl.ndarray((P, NKT_PRE), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=maskb, data=mf, op0=nl.subtract, operand0=1.0,
                       op1=nl.multiply, operand1=-MASK_NEG)
    # Merge the suffix keys into the partial last prefix key tile when they fit: keys
    # NPRE..NPRE+T-1 then sit on partitions rem..rem+T-1 of tile NKT_PRE-1 with bias 0
    # (written by DMA: compute engines cannot start at an arbitrary partition).
    rem_pre = NPRE - (NKT_PRE - 1) * P
    merge_tail = MERGE_TAIL and rem_pre < P and rem_pre + T <= P
    if merge_tail:
        zb = nl.ndarray((T, 1), dtype=F32, buffer=nl.sbuf)
        nisa.memset(dst=zb, value=0.0)
        nisa.dma_copy(dst=maskb[rem_pre:rem_pre + T, NKT_PRE - 1:NKT_PRE], src=zb)
    # count of valid prefix tokens: sum over partitions (ones matmul) then over tiles
    cps = nl.ndarray((1, NKT_PRE), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(dst=cps, stationary=ones_f[:, 0:1], moving=mf)
    csb = nl.ndarray((1, NKT_PRE), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=csb, src=cps)
    cnt_f = nl.ndarray((1, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cnt_f, data=csb, op=nl.add, axis=(1,))
    cnt_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt_i, src=cnt_f)

    # RoPE cos/sin [128, T] for suffix positions cnt .. cnt+T-1 (same table for both halves)
    cos_t = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
    sin_t = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
    nisa.dma_copy(dst=cos_t, src=rope_cos.ap(pattern=[[TABW, P], [1, T]], offset=0,
                                             scalar_offset=cnt_i, indirect_dim=1))
    nisa.dma_copy(dst=sin_t, src=rope_sin.ap(pattern=[[TABW, P], [1, T]], offset=0,
                                             scalar_offset=cnt_i, indirect_dim=1))
    cos8 = nl.ndarray((P, NH * T), dtype=BF, buffer=nl.sbuf)
    sin8 = nl.ndarray((P, NH * T), dtype=BF, buffer=nl.sbuf)
    for h in range(NH):
        nisa.tensor_copy(dst=cos8[:, h * T:(h + 1) * T], src=cos_t)
        nisa.tensor_copy(dst=sin8[:, h * T:(h + 1) * T], src=sin_t)

    # ---------------- prologue: prefix K^T / V layout (once per call) ----------------
    # kT_scr[l] = K_prefix(l)^T as [128 d, HDT, NPRE]; v_scr[l] tile-major [128 p, NKT_PRE, HD]
    # (key kt*128 + p). Rebuilt from the current prefix_k / prefix_v on every call (each
    # core lays out its own private copy), so each layer of each denoise step loads them
    # with one contiguous DMA each and runs no K transposes.
    kT_scr = nl.ndarray((L, P, HDT, NPRE), dtype=BF, buffer=nl.hbm)
    v_scr = nl.ndarray((L, P, NKT_PRE, HD), dtype=BF, buffer=nl.hbm)

    def _kv_layout(l):
        pk_l = pk.select(0, l)
        pv_l = pv.select(0, l)
        kts = nl.ndarray((P, HDT, NPRE), dtype=BF, buffer=nl.sbuf)
        v_l = v_scr.select(0, l)
        for kt in range(NKT_PRE):
            k0 = kt * P
            nk = min(P, NPRE - k0)
            kn = nl.ndarray((nk, HD), dtype=BF, buffer=nl.sbuf)
            nisa.dma_copy(dst=kn, src=pk_l[k0:k0 + nk, 0:HD], **HW)
            ptk = nl.ndarray((P, HDT, nk), dtype=BF, buffer=nl.psum)
            for d in range(HDT):
                nisa.nc_transpose(dst=ptk[:, d, :], data=kn[0:nk, d * P:(d + 1) * P])
            nisa.tensor_copy(dst=kts[:, :, k0:k0 + nk], src=ptk)
            nisa.dma_copy(dst=v_l[0:nk, kt, :], src=pv_l[k0:k0 + nk, 0:HD])
        nisa.dma_copy(dst=kT_scr.select(0, l), src=kts, **HW)
    nl.fori_loop(0, L, _kv_layout)

    # action projections
    winT = nl.ndarray((A, WT, P), dtype=F32, buffer=nl.sbuf)
    for t in range(WT):
        wn = nl.ndarray((P, A), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wn, src=action_in_weight[t * P:(t + 1) * P, 0:A])
        pt = nl.ndarray((A, P), dtype=F32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=wn)
        nisa.tensor_copy(dst=winT[:, t, :], src=pt)
    bin_T = _bias_T(action_in_bias.reshape((WT, P)), WT)
    woutT = _load_wT(action_out_weight, 0, A, W, F32)          # [128, WT, A]
    bout = nl.ndarray((A, 1), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bout, src=action_out_bias.reshape((A, 1)))

    # ---------------- prologue: W^T scratch (expert weights transposed once per call) ----
    # Under LNC=2 the two physical cores split every layer: core c owns q heads
    # [c*NHc, (c+1)*NHc), gate/up rows [c*ITc*128, (c+1)*ITc*128) and the matching input
    # slices of o_proj and down (whose partial sums the cores exchange); k/v are computed
    # by both. Each core transposes, once per call, only the W^T blocks it streams, into
    # its own HBM scratch: block (l, ob) of weight X lives at X_scr[l * nob + ob] as
    # [128 (in % 128), nt, 128 (out)], exactly the SBUF tile the layer consumes.
    NHc = NH // NC                          # q heads per core
    QBc = NHc * HDT                         # q output blocks per core
    IT = INTER // P                         # 32
    ITc = IT // NC                          # gate/up output blocks per core
    NOT = QD // P                           # 16 o_proj input tiles
    NOTc = NOT // NC
    WSPEC = (("q", wq, pid * QBc * P, QBc, 0, W),
             ("k", wk, 0, HDT, 0, W),
             ("v", wv, 0, HDT, 0, W),
             ("o", wo, 0, WT, pid * NOTc * P, NOTc * P),
             ("g", wg, pid * ITc * P, ITc, 0, W),
             ("u", wu, pid * ITc * P, ITc, 0, W),
             ("d", wd, 0, WT, pid * ITc * P, ITc * P))
    scr = {}
    for name, w, r0, nob, c0, ncols in WSPEC:
        scr[name] = nl.ndarray((L * nob, P, ncols // P, P), dtype=BF, buffer=nl.hbm)

    # Mixed path, so the DMA engines and TensorE transpose concurrently: gate/up (DT_W)
    # are transposed by hardware-DGE dma_transpose HBM -> SBUF (rows in chunks of RC,
    # <= 16 KiB per partition; one dma_transpose per 128-wide input tile into
    # buf[in % 128, it, row], then each 128-row block stored contiguously); q/k/v/o/d
    # stay on TensorE (natural load, nc_transpose, PSUM eviction). Alone, the DMA path
    # was ~0.4 ms slower than TensorE for the whole phase (plan 9, j50).
    DT_W = ("g", "u")

    def _tr_dma(l, name, w_l, r0, nob, c0, ncols):
        nt = ncols // P
        RC = min(nob * P, max(P, (8192 // nt) // P * P))
        for rc in range(nob * P // RC):
            buf = nl.ndarray((P, nt, RC), dtype=BF, buffer=nl.sbuf)
            x0 = r0 + rc * RC
            for it in range(nt):
                y0 = c0 + it * P
                # [16, RC/16, 128] view: src[b, a, p] = W[x0 + 16a + b, y0 + p]
                # (a view, not .ap(): .ap() on the selected layer drops its dynamic offset)
                src = w_l[x0:x0 + RC, y0:y0 + P].reshape((RC // 16, 16, P)).permute((1, 0, 2))
                nisa.dma_transpose(dst=buf[0:P, it, 0:RC].reshape((P, RC // 16, 16)),
                                   src=src, dge_mode=nisa.dge_mode.hwdge)
            for j in range(RC // P):
                ob = rc * (RC // P) + j
                nisa.dma_copy(dst=scr[name].select(0, l * nob + ob),
                              src=buf[0:P, 0:nt, j * P:(j + 1) * P], **HW)

    def _tr_layer(l):
        order = [s for s in WSPEC if s[0] in DT_W] + [s for s in WSPEC if s[0] not in DT_W]
        for name, w, r0, nob, c0, ncols in order:
            w_l = w.select(0, l)
            if name in DT_W:
                _tr_dma(l, name, w_l, r0, nob, c0, ncols)
                continue
            for ob in range(nob):
                wT = _load_wT(w_l, r0 + ob * P, P, ncols, BF, c0)
                nisa.dma_copy(dst=scr[name].select(0, l * nob + ob), src=wT, **HW)
    nl.fori_loop(0, L, _tr_layer)

    # Cross-core exchange of FP32 partial sums [128, WT, T] (two alternating buffers).
    xch = nl.ndarray((2 * NC, P, WT, T), dtype=F32, buffer=nl.shared_hbm)

    def _allreduce(part, b):
        if NC == 1:
            return part
        nisa.dma_copy(dst=xch.select(0, b * NC + pid), src=part)
        nisa.core_barrier(data=xch, cores=(0, 1))
        oth = nl.ndarray((P, WT, T), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=oth, src=xch.select(0, b * NC + 1 - pid))
        tot = nl.ndarray((P, WT, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tot, data1=part, data2=oth, op=nl.add)
        return tot

    # ---------------- denoise steps ----------------
    xT = nl.ndarray((A, T), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xT, src=noise.ap(pattern=[[1, A], [A, T]], offset=0))
    hT = nl.ndarray((P, WT, T), dtype=BF, buffer=nl.sbuf)

    def _layer(s, l):
        q_attn = nl.ndarray((P, MT), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_attn, src=modh.select(0, s * NM + l))
        q_ffn = nl.ndarray((P, MT), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_ffn, src=modh.select(0, s * NM + L + l))

        # --- adaRMS + QKV + RoPE ---
        y = _ada_rms(hT, q_attn[:, 0:WT], q_attn[:, WT:2 * WT], ones_f, WT, T)
        q_lo = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)
        q_hi = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)

        def _q(ob, acc):
            h, d = ob // HDT, ob % HDT
            dst = q_lo if d == 0 else q_hi
            nisa.tensor_copy(dst=dst[:, h * T:(h + 1) * T], src=acc)
        _proj_ws(None, QBc * P, W, y, T, BF, _q, scr['q'], l * QBc)
        k_raw = nl.ndarray((P, HDT * T), dtype=BF, buffer=nl.sbuf)

        def _k(ob, acc):
            nisa.tensor_copy(dst=k_raw[:, ob * T:(ob + 1) * T], src=acc)
        _proj_ws(None, KVD, W, y, T, BF, _k, scr['k'], l * HDT)
        # v suffix, token-major [T, HD]
        v_suf = nl.ndarray((T, HD), dtype=BF, buffer=nl.sbuf)
        for ob in range(HDT):
            wvT = _load_scr(scr['v'], l * HDT, ob, WT)
            vacc = nl.ndarray((T, P), dtype=F32, buffer=nl.psum)
            for it in range(WT):
                nisa.nc_matmul(dst=vacc, stationary=y[:, it, :], moving=wvT[:, it, :],
                               accumulate=(it > 0))
            nisa.tensor_copy(dst=v_suf[:, ob * P:(ob + 1) * P], src=vacc)

        # RoPE (rotate half): lo' = lo*cos - hi*sin ; hi' = hi*cos + lo*sin
        qT0 = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)
        qT1 = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)
        ta = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.sbuf)
        tb = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ta, data1=q_lo, data2=cos8[:, 0:NHc * T], op=nl.multiply)
        nisa.tensor_tensor(dst=tb, data1=q_hi, data2=sin8[:, 0:NHc * T], op=nl.multiply)
        nisa.tensor_tensor(dst=qT0, data1=ta, data2=tb, op=nl.subtract)
        tc = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.sbuf)
        td = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tc, data1=q_hi, data2=cos8[:, 0:NHc * T], op=nl.multiply)
        nisa.tensor_tensor(dst=td, data1=q_lo, data2=sin8[:, 0:NHc * T], op=nl.multiply)
        nisa.tensor_tensor(dst=qT1, data1=tc, data2=td, op=nl.add)

        # K^T for all keys: [128, HDT, NPRE + T]
        NK = NPRE + T
        KT = nl.ndarray((P, HDT, NK), dtype=BF, buffer=nl.sbuf)
        ka = nl.ndarray((P, T), dtype=F32, buffer=nl.sbuf)
        kb = nl.ndarray((P, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ka, data1=k_raw[:, 0:T], data2=cos_t, op=nl.multiply)
        nisa.tensor_tensor(dst=kb, data1=k_raw[:, T:2 * T], data2=sin_t, op=nl.multiply)
        nisa.tensor_tensor(dst=KT[:, 0, NPRE:NK], data1=ka, data2=kb, op=nl.subtract)
        kc = nl.ndarray((P, T), dtype=F32, buffer=nl.sbuf)
        kd = nl.ndarray((P, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=kc, data1=k_raw[:, T:2 * T], data2=cos_t, op=nl.multiply)
        nisa.tensor_tensor(dst=kd, data1=k_raw[:, 0:T], data2=sin_t, op=nl.multiply)
        nisa.tensor_tensor(dst=KT[:, 1, NPRE:NK], data1=kc, data2=kd, op=nl.add)

        nisa.dma_copy(dst=KT[:, :, 0:NPRE], src=kT_scr.select(0, l), **HW)
        vpre = nl.ndarray((P, NKT_PRE, HD), dtype=BF, buffer=nl.sbuf)
        nisa.dma_copy(dst=vpre, src=v_scr.select(0, l), **HW)
        vtiles = []
        for kt in range(NKT_PRE):
            k0 = kt * P
            vtiles.append((k0, min(P, NPRE - k0), None, kt))
        if merge_tail:
            nisa.dma_copy(dst=vpre[rem_pre:rem_pre + T, NKT_PRE - 1, :], src=v_suf)
            k0, _, _, kt = vtiles[-1]
            vtiles[-1] = (k0, rem_pre + T, None, kt)
        else:
            vtiles.append((NPRE, T, v_suf, -1))

        # --- attention: scores^T [keys, heads*T], exp, sums, PV ---
        den = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.psum)
        pv0 = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.psum)
        pv1 = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.psum)
        nkt = len(vtiles)
        for i, (k0, nk, vn, kt) in enumerate(vtiles):
            sp = nl.ndarray((nk, NHc * T), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=sp, stationary=KT[:, 0, k0:k0 + nk], moving=qT0, accumulate=False)
            nisa.nc_matmul(dst=sp, stationary=KT[:, 1, k0:k0 + nk], moving=qT1, accumulate=True)
            e = nl.ndarray((nk, NHc * T), dtype=BF, buffer=nl.sbuf)
            if kt >= 0:
                nisa.activation(dst=e, op=nl.exp, data=sp, bias=maskb[0:nk, kt:kt + 1],
                                scale=att_scale)
            else:
                nisa.activation(dst=e, op=nl.exp, data=sp, scale=att_scale)
            nisa.nc_matmul(dst=den, stationary=ones_b[0:nk, :], moving=e, accumulate=(i > 0))
            if kt >= 0:
                v_lo = vpre[0:nk, kt, 0:P]
                v_hi = vpre[0:nk, kt, P:2 * P]
            else:
                v_lo = vn[0:nk, 0:P]
                v_hi = vn[0:nk, P:2 * P]
            nisa.nc_matmul(dst=pv0, stationary=v_lo, moving=e, accumulate=(i > 0))
            nisa.nc_matmul(dst=pv1, stationary=v_hi, moving=e, accumulate=(i > 0))
        rden = nl.ndarray((P, NHc * T), dtype=F32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rden, data=den)
        o0 = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)
        o1 = nl.ndarray((P, NHc * T), dtype=BF, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=o0, data1=pv0, data2=rden, op=nl.multiply)
        nisa.tensor_tensor(dst=o1, data1=pv1, data2=rden, op=nl.multiply)

        # --- o_proj (this core's heads; partial sums exchanged) + gated residual ---
        part_o = nl.ndarray((P, WT, T), dtype=F32, buffer=nl.sbuf)
        for ob in range(WT):
            wT = _load_scr(scr['o'], l * WT, ob, NOTc)
            acc = nl.ndarray((P, T), dtype=F32, buffer=nl.psum)
            for it in range(NOTc):
                h, d = it // HDT, it % HDT
                src = o0 if d == 0 else o1
                nisa.nc_matmul(dst=acc, stationary=wT[:, it, :], moving=src[:, h * T:(h + 1) * T],
                               accumulate=(it > 0))
            nisa.tensor_copy(dst=part_o[:, ob, :], src=acc)
        tot_o = _allreduce(part_o, 0)
        for ob in range(WT):
            ob_bf = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob_bf, src=tot_o[:, ob, :])
            nisa.scalar_tensor_tensor(dst=hT[:, ob, :], data=ob_bf, op0=nl.multiply,
                                      operand0=q_attn[:, 2 * WT + ob:2 * WT + ob + 1],
                                      op1=nl.add, operand1=hT[:, ob, :])

        # --- adaRMS + gate/up + gelu ---
        y2 = _ada_rms(hT, q_ffn[:, 0:WT], q_ffn[:, WT:2 * WT], ones_f, WT, T)
        act = nl.ndarray((P, ITc, T), dtype=BF, buffer=nl.sbuf)
        for ob in range(ITc):
            wgT = _load_scr(scr['g'], l * ITc, ob, WT)
            gacc = nl.ndarray((P, T), dtype=F32, buffer=nl.psum)
            for it in range(WT):
                nisa.nc_matmul(dst=gacc, stationary=wgT[:, it, :], moving=y2[:, it, :],
                               accumulate=(it > 0))
            wuT = _load_scr(scr['u'], l * ITc, ob, WT)
            uacc = nl.ndarray((P, T), dtype=F32, buffer=nl.psum)
            for it in range(WT):
                nisa.nc_matmul(dst=uacc, stationary=wuT[:, it, :], moving=y2[:, it, :],
                               accumulate=(it > 0))
            gb = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gb, src=gacc)
            ga = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.gelu_apprx_tanh, data=gb)
            ub = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ub, src=uacc)
            nisa.tensor_tensor(dst=act[:, ob, :], data1=ga, data2=ub, op=nl.multiply)

        # --- down (this core's half of the inner dim; partial sums exchanged) + residual ---
        part_d = nl.ndarray((P, WT, T), dtype=F32, buffer=nl.sbuf)
        for ob in range(WT):
            wT = _load_scr(scr['d'], l * WT, ob, ITc)
            acc = nl.ndarray((P, T), dtype=F32, buffer=nl.psum)
            for it in range(ITc):
                nisa.nc_matmul(dst=acc, stationary=wT[:, it, :], moving=act[:, it, :],
                               accumulate=(it > 0))
            nisa.tensor_copy(dst=part_d[:, ob, :], src=acc)
        tot_d = _allreduce(part_d, 1)
        for ob in range(WT):
            db = nl.ndarray((P, T), dtype=BF, buffer=nl.sbuf)
            nisa.tensor_copy(dst=db, src=tot_d[:, ob, :])
            nisa.scalar_tensor_tensor(dst=hT[:, ob, :], data=db, op0=nl.multiply,
                                      operand0=q_ffn[:, 2 * WT + ob:2 * WT + ob + 1],
                                      op1=nl.add, operand1=hT[:, ob, :])

    def _step(s):
        # action_in: h = bf16(W_in x + b)
        for ob in range(WT):
            acc = nl.ndarray((P, T), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=acc, stationary=winT[:, ob, :], moving=xT)
            nisa.tensor_scalar(dst=hT[:, ob, :], data=acc, op0=nl.add, operand0=bin_T[:, ob:ob + 1])

        nl.fori_loop(0, L, lambda l: _layer(s, l))

        q_fin = nl.ndarray((P, MT), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_fin, src=modh.select(0, s * NM + 2 * L))
        yf = _ada_rms(hT, q_fin[:, 0:WT], q_fin[:, WT:2 * WT], ones_f, WT, T)
        yf32 = nl.ndarray((P, WT, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=yf32, src=yf)
        vacc = nl.ndarray((A, T), dtype=F32, buffer=nl.psum)
        for it in range(WT):
            nisa.nc_matmul(dst=vacc, stationary=woutT[:, it, :], moving=yf32[:, it, :],
                           accumulate=(it > 0))
        dx = nl.ndarray((A, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dx, data=vacc, op0=nl.add, operand0=bout[:, 0:1],
                           op1=nl.multiply, operand1=dt)
        nisa.tensor_tensor(dst=xT, data1=xT, data2=dx, op=nl.add)

    nl.fori_loop(0, STEPS, _step)

    if pid == 0:
        nisa.dma_copy(dst=actions.ap(pattern=[[1, A], [A, T]], offset=0), src=xT)


@nki.jit
def pi05_step_kernel(noise, action_in_weight, action_in_bias, time_in_weight, time_in_bias,
                     time_out_weight, time_out_bias, action_out_weight, action_out_bias,
                     wq, wk, wv, wo, wg, wu, wd,
                     attn_norm_weight, attn_norm_bias, ffn_norm_weight, ffn_norm_bias,
                     final_norm_weight, final_norm_bias,
                     prefix_k, prefix_v, prefix_mask,
                     time_emb, rope_cos, rope_sin):
    """Whole step. Under LNC=2 the kernel runs on both physical cores, which split the
    expert's weight stream (see the W^T scratch phase) and run identical control flow."""
    NC = nl.num_programs(0) if nl.num_programs(0) > 1 else 1
    pid = nl.program_id(0) if NC > 1 else 0
    actions = nl.ndarray(noise.shape, dtype=F32, buffer=nl.shared_hbm)
    # Modulation prologue split over the cores (each computes half the norms into the
    # shared modh scratch); one core barrier makes all of modh visible to both cores.
    L = wq.shape[0]
    STEPS = time_emb.shape[2]
    MT = 3 * (time_in_weight.shape[0] // P)
    modh = nl.ndarray((STEPS * (2 * L + 1), P, MT), dtype=F32, buffer=nl.shared_hbm)
    _mod_prologue(pid, NC, modh, time_in_weight, time_in_bias, time_out_weight, time_out_bias,
                  attn_norm_weight, attn_norm_bias, ffn_norm_weight, ffn_norm_bias,
                  final_norm_weight, final_norm_bias, time_emb)
    if NC > 1:
        nisa.core_barrier(data=modh, cores=(0, 1))
    if True:
        _pi05_body(pid, NC, actions, modh, noise, action_in_weight, action_in_bias, time_in_weight, time_in_bias,
                     time_out_weight, time_out_bias, action_out_weight, action_out_bias,
                     wq, wk, wv, wo, wg, wu, wd,
                     attn_norm_weight, attn_norm_bias, ffn_norm_weight, ffn_norm_bias,
                     final_norm_weight, final_norm_bias,
                     prefix_k, prefix_v, prefix_mask,
                     time_emb, rope_cos, rope_sin)
    return actions
