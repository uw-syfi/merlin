"""Fused HC mix (and HC combine + mix) NKI kernels (hc_mix impl "nki_fused"; see ops/hyperconnection.md).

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

Layout: rows on partitions (N tiles of <= 128 rows) at every row count. x is transposed on the Tensor Engine
(128-column chunks) for the down GEMM (x^T stationary [128, n], weights moving [128, R+4], fp32 PSUM accumulation over
the 4*HH/128 chunks of each stream); lora^T (3 PE transposes) is stationary for the up GEMM, up^T moving in
<= 512-column chunks. The PE transposes pack into bf16 PSUM tiles at an even column stride (a slice must start
4-byte aligned: an odd N failed neuronx-cc's verifier). Every accumulation group owns its PSUM tile from bank offset 0: the former decode path
(N <= 32, features on partitions) packed 16 accumulation groups of [128, N] into one 2 KiB bank for the up GEMM, and
on the SDK 2.33 image that gave a sigmoid(gate) off by 2e-2 rel L2 on the device while the simulator was exact
(ops/hyperconnection.md "2-chip TP8").

Weight inputs (built by `hyperconnection.prep_nki`, bf16 unless noted):
    wd [P, 128, NCH*RP]   wd[k, p, ci*RP + r] = Wd'[r, s*H + k*HH + j*128 + p],  ci = s*(HH/128) + j, RP = R(+4)
    up [P, 128, KC*4*HH]  up[k, p, kc*4*HH + 4*c0 + s*cw + h] = up_w[s*H + k*HH + c0 + h, kc*128 + p]  (zero rows
                          past R), i.e. per 128-row block of R the columns are grouped by <= 512-wide hidden chunk
                          [c0, c0 + cw) and, inside a chunk, by stream: one chunk's weights arrive in one DMA per block
    w1 [P, 4*HH] fp32     w1[k, s*HH + h] = 1 + norm[s*H + k*HH + h]
"""

import hashlib
from pathlib import Path

import nki.isa as nisa
import nki.language as nl
try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

PMAX = 128
PSUM_FMAX = 512  # fp32 columns per PSUM bank
HC = 4
EPS = 1e-6
R_LORA = 320
SWAP_F32 = 256  # fp32 per partition per sendrecv of the pre-activation exchange

# HC schedule variants:
#   "v2"       : legacy strided weight layout + explicit static DMA (dge_mode.none)
#   "v3_st"    : 100% contiguous [P, HC, 128, JC*RP] & [P, R, 4*HH] weights + explicit static DMA + ping-pong sig/pst
#   "v3_st_sp" : v3 contiguous + alternating Static (dge_mode.none) & Sync HWDGE (ZERO ScalarE HWDGE!) + ping-pong
#   "v3_hw3"   : v3 contiguous + wd on Static+Sync (before square) + up on Static+Sync+Scalar (issued after square!)
HC_VARIANTS = ("v2", "v3_st", "v3_st_sp", "v3_hw3")
HC_ABLATES = ("dma_st", "dma_st_sp", "dma_no_w1", "compute_only", "no_up")


def source_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def hchunks(HH):
    """<= 512-wide hidden chunks [(c0, cw)] of one program's HH columns (the up GEMM / mix grain)."""
    return [(c0, min(PSUM_FMAX, HH - c0)) for c0 in range(0, HH, PSUM_FMAX)]


def _ld(dst, src, q="st"):
    """Explicit DMA mode (never unknown/SWDGE fallback): 'st'=static none, 'sp'=Sync HWDGE, 'aq'=Scalar HWDGE."""
    if q == "st":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none)
    elif q == "sp":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    elif q == "aq":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    else:
        raise ValueError(f"unknown HC DMA queue {q!r}")


def _swap(src, dst, k):
    """LNC2 SBUF <-> SBUF exchange with the peer program on the shared DMA rings. pipe_id is required by the image's
    NKI (2.35 runtime); every exchange uses pipe 0, i.e. they stay ordered and synchronized."""
    nisa.sendrecv(src=src, dst=dst, send_to_rank=(1 - k), recv_from_rank=(1 - k), pipe_id=0)


def _load_wd_w1(wd_in, w1, wd_sb, w1_sb, k, JC, RP, HH, NT, wd_4d, wq_wd,
                s_wd=None, s_up=None, s_wd_sb=None, s_up_sb=None, load_w1=True):
    """Issue w1 (+ optional FP8 scales) and all 4 wd streams using explicit static / Sync-HWDGE queues."""
    if load_w1:
        _ld(w1_sb[0:NT, 0:HC * HH], w1.ap(pattern=[[0, NT], [1, HC * HH]], offset=k * HC * HH), "st")
    if s_wd is not None:
        _ld(s_wd_sb[0:NT, 0:RP], s_wd.ap(pattern=[[0, NT], [1, RP]], offset=k * RP), "st")
        _ld(s_up_sb[0:NT, 0:HC * HH], s_up.ap(pattern=[[0, NT], [1, HC * HH]], offset=k * HC * HH), "st")
    for s in range(HC):
        q = wq_wd[s % len(wq_wd)]
        if wd_4d:
            _ld(wd_sb[s], wd_in.ap(pattern=[[JC * RP, PMAX], [1, JC * RP]], offset=(k * HC + s) * PMAX * JC * RP), q)
        else:
            _ld(wd_sb[s], wd_in[k, 0:PMAX, s * JC * RP:(s + 1) * JC * RP], q)


def _load_up(up_in, up_sb, k, KC, krs, HH, up_contig, wq_up):
    """Issue the KC up blocks (kc=0:128, kc=1:128, kc=2:64 -> -1.31 MB/call; 100% linear HBM when up_contig=True)."""
    for kc in range(KC):
        kr = krs[kc]
        q = wq_up[kc % len(wq_up)]
        if up_contig:
            r0 = kc * PMAX
            _ld(up_sb[kc], up_in.ap(pattern=[[HC * HH, kr], [1, HC * HH]], offset=(k * R_LORA + r0) * HC * HH), q)
        else:
            _ld(up_sb[kc], up_in[k, 0:kr, kc * HC * HH:(kc + 1) * HC * HH], q)


def _body(x, y, ginj, wd, up, w1, with_combine, s_wd=None, s_up=None, variant="v3_st", ablate=None):
    N, D = x.shape
    H = D // HC
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    k = nl.program_id(0) if nl.program_ndim() else 0
    HH = H // nprog
    JC = HH // PMAX  # 128-col chunks per stream per program
    NCH = HC * JC
    R = R_LORA
    wd_4d = len(wd.shape) == 4
    up_contig = (len(up.shape) == 3 and up.shape[1] == R and up.shape[2] == HC * HH)
    KC = -(-R // PMAX) if up_contig else up.shape[2] // (HC * HH)
    RP = wd.shape[3] // JC if wd_4d else wd.shape[2] // NCH
    NI = RP - R  # inject columns (4, or 0 for the final mixer)
    fp8_w = s_wd is not None
    kernel_assert(H % (nprog * PMAX) == 0, f"H={H} must be a multiple of {nprog * PMAX}")
    if wd_4d:
        kernel_assert(tuple(wd.shape) == (nprog, HC, PMAX, JC * RP), f"wd shape {tuple(wd.shape)}")
    else:
        kernel_assert(tuple(wd.shape) == (nprog, PMAX, NCH * RP), f"wd shape {tuple(wd.shape)}")
    if up_contig:
        kernel_assert(tuple(up.shape) == (nprog, R, HC * HH), f"up shape {tuple(up.shape)}")
    else:
        kernel_assert(KC * PMAX >= R and tuple(up.shape) == (nprog, PMAX, KC * HC * HH), f"up shape {tuple(up.shape)}")
    kernel_assert(tuple(w1.shape) == (nprog, HC * HH), f"w1 shape {tuple(w1.shape)}")
    kernel_assert(RP <= PSUM_FMAX and NI in (0, HC), f"RP={RP}")
    kernel_assert(NI % nprog == 0, f"inject columns {NI} not divisible by {nprog}")
    if fp8_w:
        kernel_assert(s_up is not None and tuple(s_wd.shape) == (nprog, RP) and tuple(s_up.shape) == (nprog, HC * HH),
                      f"fp8 scales s_wd {tuple(s_wd.shape)} s_up {None if s_up is None else tuple(s_up.shape)}")
    fp8 = nl.float8_e4m3
    wdt = fp8 if fp8_w else wd.dtype
    wd_in = wd if (not fp8_w or wd.dtype == fp8) else wd.view(fp8)
    up_in = up if (not fp8_w or up.dtype == fp8) else up.view(fp8)
    NT = min(N, PMAX)
    n_rt = (N + PMAX - 1) // PMAX
    NTE = NT + NT % 2  # PSUM stride of the bf16 transposes: even, so every slice starts 4-byte aligned (odd N)
    CT_S = min(JC, 1024 // NTE)  # transposes per bf16 PSUM bank within one stream (1 bank/stream at N <= 96)
    krs = [min(PMAX, R - kc * PMAX) for kc in range(KC)]  # [128, 128, 64] for R = 320 (skips 64 zero rows!)
    chunks = hchunks(HH)

    # Queue schedules: v2/v3_st pure static; v3_st_sp Static+Sync (ZERO ScalarE HWDGE!);
    # v3_hw3 Static+Sync for wd before square, then Static+Sync+Scalar for up after square!
    if ablate == "dma_st":
        wq_wd, wq_up, up_after_sq = ("st",), ("st",), False
    elif ablate in ("dma_st_sp", "dma_no_w1"):
        wq_wd, wq_up, up_after_sq = ("st", "sp"), ("st", "sp"), False
    elif variant == "v3_st_sp":
        wq_wd, wq_up, up_after_sq = ("st", "sp"), ("st", "sp"), False
    elif variant == "v3_hw3":
        wq_wd, wq_up, up_after_sq = ("st", "sp"), ("st", "sp", "aq"), True
    else:
        wq_wd, wq_up, up_after_sq = ("st",), ("st",), False
    pingpong = variant != "v2"

    mixed = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
    inj = nl.ndarray((N, NI), dtype=x.dtype, buffer=nl.shared_hbm) if NI else None
    new = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm) if with_combine else None

    wd_sb = [nl.ndarray((PMAX, JC * RP), dtype=wdt, buffer=nl.sbuf) for _ in range(HC)]
    up_sb = [nl.ndarray((kr, HC * HH), dtype=wdt, buffer=nl.sbuf) for kr in krs]
    w1_sb = nl.ndarray((NT, HC * HH), dtype=nl.float32, buffer=nl.sbuf)
    s_wd_sb = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf) if fp8_w else None
    s_up_sb = nl.ndarray((NT, HC * HH), dtype=nl.float32, buffer=nl.sbuf) if fp8_w else None
    x_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
    out_sb = nl.ndarray((NT, HH), dtype=x.dtype, buffer=nl.sbuf)
    if with_combine:
        st_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
        y_sb = nl.ndarray((NT, HH), dtype=y.dtype, buffer=nl.sbuf)
        gi = nl.ndarray((NT, HC), dtype=ginj.dtype, buffer=nl.sbuf)
        gs = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)

    # ---- DMA-only phase-ablation floor (live sink prevents DCE; measures exact weight+input HBM DMA floor)
    if ablate in ("dma_st", "dma_st_sp", "dma_no_w1"):
        inj_sb_d = nl.ndarray((NT, NI // nprog), dtype=x.dtype, buffer=nl.sbuf) if NI else None
        nisa.memset(dst=out_sb, value=0.0, engine=nisa.engine.gpsimd)
        for rt in range(n_rt):
            n0 = rt * PMAX
            nt = min(PMAX, N - n0)
            src = st_sb if with_combine else x_sb
            for s in range(HC):
                _ld(src[0:nt, s * HH:(s + 1) * HH], x[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH], "st")
            if with_combine:
                _ld(y_sb[0:nt, 0:HH], y[n0:n0 + nt, k * HH:(k + 1) * HH], "st")
                _ld(gi[0:nt, 0:HC], ginj[n0:n0 + nt, 0:HC], "st")
            if rt == 0:
                _load_wd_w1(wd_in, w1, wd_sb, w1_sb, k, JC, RP, HH, NT, wd_4d, wq_wd,
                            s_wd=s_wd, s_up=s_up, s_wd_sb=s_wd_sb, s_up_sb=s_up_sb,
                            load_w1=(ablate != "dma_no_w1"))
                _load_up(up_in, up_sb, k, KC, krs, HH, up_contig, wq_up)
            r = min(nt, min(krs))
            for s in range(HC):
                nisa.tensor_copy(dst=out_sb[0:r, s:s + 1], src=wd_sb[s][0:r, 0:1], engine=nisa.engine.vector)
            for kc in range(KC):
                nisa.tensor_copy(dst=out_sb[0:r, HC + kc:HC + kc + 1], src=up_sb[kc][0:r, 0:1], engine=nisa.engine.vector)
            if ablate != "dma_no_w1":
                nisa.tensor_copy(dst=out_sb[0:r, HC + KC:HC + KC + 1], src=w1_sb[0:r, 0:1], engine=nisa.engine.vector)
            nisa.tensor_copy(dst=out_sb[0:r, HC + KC + 1:HC + KC + 2], src=src[0:r, 0:1], engine=nisa.engine.vector)
            if with_combine:
                nisa.tensor_copy(dst=out_sb[0:r, HC + KC + 2:HC + KC + 3], src=y_sb[0:r, 0:1], engine=nisa.engine.vector)
                nisa.tensor_copy(dst=out_sb[0:r, HC + KC + 3:HC + KC + 4], src=gi[0:r, 0:1], engine=nisa.engine.vector)
                for s in range(HC):
                    _ld(new[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH], src[0:nt, s * HH:(s + 1) * HH], "st")
            if NI:
                q = NI // nprog
                nisa.tensor_copy(dst=inj_sb_d[0:nt, 0:q], src=out_sb[0:nt, 0:q], engine=nisa.engine.vector)
                _ld(inj[n0:n0 + nt, k * q:(k + 1) * q], inj_sb_d[0:nt, 0:q], "st")
            _ld(mixed[n0:n0 + nt, k * HH:(k + 1) * HH], out_sb[0:nt, 0:HH], "st")
        return mixed, inj, new

    sq_sb = nl.ndarray((NT, HH), dtype=nl.float32, buffer=nl.sbuf)
    xT_sb = nl.ndarray((PMAX, NCH, NT), dtype=x.dtype, buffer=nl.sbuf)
    ss = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    ss_rv = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    rr = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    rq = nl.ndarray((NT, HC), dtype=nl.float32, buffer=nl.sbuf)
    warm = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    pre = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pre_rv = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf)
    pst_bufs = [nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2 if pingpong else 1)]
    lora = nl.ndarray((NT, R), dtype=x.dtype, buffer=nl.sbuf)
    loraT = [nl.ndarray((kr, NT), dtype=x.dtype, buffer=nl.sbuf) for kr in krs]
    a_sb = nl.ndarray((NT, HC * HH), dtype=x.dtype, buffer=nl.sbuf)
    sig_bufs = [nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2 if pingpong else 1)]
    prod = nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf)
    if NI:
        inj_sb = nl.ndarray((NT, NI // nprog), dtype=x.dtype, buffer=nl.sbuf)

    for rt in range(n_rt):
        n0 = rt * PMAX
        nt = min(PMAX, N - n0)
        # ---- 1. this program's columns of every stream (and combine inputs), then IMMEDIATELY queue weights
        src = st_sb if with_combine else x_sb
        for s in range(HC):
            _ld(src[0:nt, s * HH:(s + 1) * HH], x[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH], "st")
        if with_combine:
            _ld(y_sb[0:nt, 0:HH], y[n0:n0 + nt, k * HH:(k + 1) * HH], "st")
            _ld(gi[0:nt, 0:HC], ginj[n0:n0 + nt, 0:HC], "st")
        if rt == 0:
            if ablate == "compute_only":
                nisa.memset(dst=w1_sb, value=1.0, engine=nisa.engine.gpsimd)
                for s in range(HC):
                    nisa.memset(dst=wd_sb[s], value=0.0, engine=nisa.engine.gpsimd)
                for kc in range(KC):
                    nisa.memset(dst=up_sb[kc], value=0.0, engine=nisa.engine.gpsimd)
            else:
                _load_wd_w1(wd_in, w1, wd_sb, w1_sb, k, JC, RP, HH, NT, wd_4d, wq_wd,
                            s_wd=s_wd, s_up=s_up, s_wd_sb=s_wd_sb, s_up_sb=s_up_sb)
                if not up_after_sq and ablate != "no_up":
                    _load_up(up_in, up_sb, k, KC, krs, HH, up_contig, wq_up)

        # ---- 2. stream-interleaved combine -> new store -> square -> x^T (overlaps VectorE, Store DMA, ScalarE,
        #         TensorE, and Inbound Weight DMA!)
        if with_combine:
            nisa.activation(dst=gs[0:nt, 0:HC], op=nl.sigmoid, data=gi[0:nt, 0:HC], scale=1.0 / HC)
            nisa.tensor_scalar(dst=gs[0:nt, 0:HC], data=gs[0:nt, 0:HC], op0=nl.multiply, operand0=2.0)
        for s in range(HC):
            if with_combine:
                nisa.scalar_tensor_tensor(dst=x_sb[0:nt, s * HH:(s + 1) * HH], data=y_sb[0:nt, 0:HH], op0=nl.multiply,
                                          operand0=gs[0:nt, s:s + 1], op1=nl.add,
                                          operand1=st_sb[0:nt, s * HH:(s + 1) * HH])
                _ld(new[n0:n0 + nt, s * H + k * HH:s * H + (k + 1) * HH], x_sb[0:nt, s * HH:(s + 1) * HH], "st")
            nisa.activation(dst=sq_sb[0:nt, 0:HH], op=nl.square, data=x_sb[0:nt, s * HH:(s + 1) * HH],
                            reduce_op=nl.add, reduce_res=ss[0:nt, s:s + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
            for j0 in range(0, JC, CT_S):
                jn = min(CT_S, JC - j0)
                tp = nl.ndarray((PMAX, CT_S, NTE), dtype=x.dtype, buffer=nl.psum)
                for j in range(jn):
                    ci = s * JC + j0 + j
                    nisa.nc_transpose(dst=tp[0:PMAX, j, 0:nt], data=x_sb[0:nt, ci * PMAX:(ci + 1) * PMAX])
                nisa.tensor_copy(dst=xT_sb[0:PMAX, s * JC + j0:s * JC + j0 + jn, 0:nt], src=tp[0:PMAX, 0:jn, 0:nt])

        # ---- 3. LNC exchange 1: the statistics. r_s = rsqrt(ss_s / H + eps), rq_s = r_s / 4
        if nprog > 1:
            _swap(ss[0:nt, 0:HC], ss_rv[0:nt, 0:HC], k)
            nisa.tensor_tensor(dst=ss[0:nt, 0:HC], data1=ss[0:nt, 0:HC], data2=ss_rv[0:nt, 0:HC], op=nl.add)
        nisa.tensor_scalar(dst=rr[0:nt, 0:HC], data=ss[0:nt, 0:HC], op0=nl.multiply, operand0=1.0 / H, op1=nl.add,
                           operand1=EPS)
        nisa.activation(dst=rr[0:nt, 0:HC], op=nl.rsqrt, data=rr[0:nt, 0:HC])
        nisa.tensor_scalar(dst=rq[0:nt, 0:HC], data=rr[0:nt, 0:HC], op0=nl.multiply, operand0=1.0 / HC)
        # load the sigmoid activation table now, off the critical path
        nisa.activation(dst=warm[0:1, 0:1], op=nl.sigmoid, data=rq[0:1, 0:1])
        if rt == 0 and up_after_sq and ablate not in ("compute_only", "no_up"):
            # v3_hw3: square & rsqrt are DONE -> stream up across Static+Sync+Scalar underneath down GEMM + sr2 + loraT!
            _load_up(up_in, up_sb, k, KC, krs, HH, up_contig, wq_up)

        # ---- 4. per-stream down/inject GEMMs (fp32 PSUM), overlapped with a_sb[0..2] on VectorE & ping-pong pst!
        for s in range(HC):
            ps = nl.ndarray((NT, RP), dtype=nl.float32, buffer=nl.psum)
            for j in range(JC):
                ci = s * JC + j
                nisa.nc_matmul(dst=ps[0:nt, 0:RP], stationary=xT_sb[0:PMAX, ci, 0:nt],
                               moving=wd_sb[s][0:PMAX, j * RP:(j + 1) * RP], accumulate=(j > 0))
            # PSUM evacuation scaled by r_s on the Scalar Engine, summed on the Vector Engine
            pst = pst_bufs[s % len(pst_bufs)]
            dst = pre if s == 0 else pst
            nisa.activation(dst=dst[0:nt, 0:RP], op=nl.copy, data=ps[0:nt, 0:RP], scale=rr[0:nt, s:s + 1])
            if s > 0:
                nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pst[0:nt, 0:RP], op=nl.add)
            if s < HC - 1:  # overlaps VectorE a_sb[s] with TensorE down GEMM[s+1]; keeps s=3 off sendrecv2 critical path
                nisa.scalar_tensor_tensor(dst=a_sb[0:nt, s * HH:(s + 1) * HH], data=x_sb[0:nt, s * HH:(s + 1) * HH],
                                          op0=nl.multiply, operand0=rq[0:nt, s:s + 1], op1=nl.multiply,
                                          operand1=w1_sb[0:nt, s * HH:(s + 1) * HH])

        # ---- 5. LNC exchange 2: the pre-activations (own + peer, same order on both programs)
        if nprog > 1:
            for e0 in range(0, RP, SWAP_F32):
                e1 = min(RP, e0 + SWAP_F32)
                _swap(pre[0:nt, e0:e1], pre_rv[0:nt, e0:e1], k)
            nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=pre_rv[0:nt, 0:RP], op=nl.add)
        if fp8_w:  # per-output-channel wd scale commutes with stream/LNC sums -> one single multiply!
            nisa.tensor_tensor(dst=pre[0:nt, 0:RP], data1=pre[0:nt, 0:RP], data2=s_wd_sb[0:nt, 0:RP], op=nl.multiply)
        if NI:
            q = NI // nprog
            nisa.tensor_copy(dst=inj_sb[0:nt, 0:q], src=pre[0:nt, R + k * q:R + (k + 1) * q])
            _ld(inj[n0:n0 + nt, k * q:(k + 1) * q], inj_sb[0:nt, 0:q], "st")
        # silu(p / 4) = (p / 4) * sigmoid(p / 4): stays on the sigmoid activation table (no table switch)
        pst0 = pst_bufs[0]
        nisa.activation(dst=pst0[0:nt, 0:R], op=nl.sigmoid, data=pre[0:nt, 0:R], scale=1.0 / HC)
        nisa.scalar_tensor_tensor(dst=lora[0:nt, 0:R], data=pre[0:nt, 0:R], op0=nl.multiply, operand0=1.0 / HC,
                                  op1=nl.multiply, operand1=pst0[0:nt, 0:R])

        # ---- 6. lora^T (exact R = 320 -> [128, 128, 64], zero padding skipped) overlapped with a_sb[3]
        for kc in range(KC):
            kr = krs[kc]
            lt = nl.ndarray((kr, NTE), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=lt[0:kr, 0:nt], data=lora[0:nt, kc * PMAX:kc * PMAX + kr])
            if kc == 0:
                s = HC - 1
                nisa.scalar_tensor_tensor(dst=a_sb[0:nt, s * HH:(s + 1) * HH], data=x_sb[0:nt, s * HH:(s + 1) * HH],
                                          op0=nl.multiply, operand0=rq[0:nt, s:s + 1], op1=nl.multiply,
                                          operand1=w1_sb[0:nt, s * HH:(s + 1) * HH])
            nisa.tensor_copy(dst=loraT[kc][0:kr, 0:nt], src=lt[0:kr, 0:nt])

        if ablate == "no_up":
            nisa.tensor_copy(dst=out_sb[0:nt, 0:HH], src=a_sb[0:nt, 0:HH], engine=nisa.engine.vector)
            w_l = min(R, HH)
            nisa.tensor_copy(dst=out_sb[0:nt, 0:w_l], src=lora[0:nt, 0:w_l], engine=nisa.engine.vector)
            _ld(mixed[n0:n0 + nt, k * HH:(k + 1) * HH], out_sb[0:nt, 0:HH], "st")
            continue

        # ---- 7. up GEMM + sigmoid mix, per hidden chunk (exact ((p0 + p1) + p2) + p3 order, ping-pong sig)
        for c0, cw in chunks:
            for s in range(HC):
                g = nl.ndarray((NT, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum)
                sb_off = HC * c0 + s * cw
                for kc in range(KC):
                    kr = krs[kc]
                    nisa.nc_matmul(dst=g[0:nt, 0:cw], stationary=loraT[kc][0:kr, 0:nt],
                                   moving=up_sb[kc][0:kr, sb_off:sb_off + cw], accumulate=(kc > 0))
                sig = sig_bufs[s % len(sig_bufs)]
                if fp8_w:
                    nisa.tensor_copy(dst=prod[0:nt, 0:cw], src=g[0:nt, 0:cw], engine=nisa.engine.scalar)
                    nisa.tensor_tensor(dst=prod[0:nt, 0:cw], data1=prod[0:nt, 0:cw],
                                       data2=s_up_sb[0:nt, sb_off:sb_off + cw], op=nl.multiply,
                                       engine=nisa.engine.vector)
                    nisa.activation(dst=sig[0:nt, 0:cw], op=nl.sigmoid, data=prod[0:nt, 0:cw])
                else:
                    nisa.activation(dst=sig[0:nt, 0:cw], op=nl.sigmoid, data=g[0:nt, 0:cw])
                if s == 0:
                    nisa.tensor_tensor(dst=acc[0:nt, 0:cw], data1=sig[0:nt, 0:cw],
                                       data2=a_sb[0:nt, c0:c0 + cw], op=nl.multiply)
                elif s < HC - 1:
                    nisa.tensor_tensor(dst=prod[0:nt, 0:cw], data1=sig[0:nt, 0:cw],
                                       data2=a_sb[0:nt, s * HH + c0:s * HH + c0 + cw], op=nl.multiply)
                    nisa.tensor_tensor(dst=acc[0:nt, 0:cw], data1=acc[0:nt, 0:cw],
                                       data2=prod[0:nt, 0:cw], op=nl.add)
                else:
                    nisa.tensor_tensor(dst=prod[0:nt, 0:cw], data1=sig[0:nt, 0:cw],
                                       data2=a_sb[0:nt, s * HH + c0:s * HH + c0 + cw], op=nl.multiply)
                    nisa.tensor_tensor(dst=out_sb[0:nt, c0:c0 + cw], data1=acc[0:nt, 0:cw],
                                       data2=prod[0:nt, 0:cw], op=nl.add)
        _ld(mixed[n0:n0 + nt, k * HH:(k + 1) * HH], out_sb[0:nt, 0:HH], "st")

    return mixed, inj, new


def make_hc_kernel(with_combine: bool, variant: str = "v3_st", fp8_w: bool = False, ablate: str | None = None):
    """Build a B03-distinct HC NKI entry for `(with_combine, variant, fp8_w, ablate)`."""
    sfx = f"{variant}{'_fp8' if fp8_w else ''}{f'_ab_{ablate}' if ablate else ''}_{source_hash()}"
    if with_combine and fp8_w:
        def fn(streams, y, inj_prev, wd, up, w1, s_wd, s_up):
            mixed, inj, new = _body(streams, y, inj_prev, wd, up, w1, True, s_wd=s_wd, s_up=s_up,
                                    variant=variant, ablate=ablate)
            return (new, mixed) if inj is None else (new, mixed, inj)
        fn.__name__ = fn.__qualname__ = f"hc_combine_mix_kernel_{sfx}"
        return fn
    if (not with_combine) and fp8_w:
        def fn(x, wd, up, w1, s_wd, s_up):
            mixed, inj, _ = _body(x, None, None, wd, up, w1, False, s_wd=s_wd, s_up=s_up,
                                  variant=variant, ablate=ablate)
            return mixed if inj is None else (mixed, inj)
        fn.__name__ = fn.__qualname__ = f"hc_mix_kernel_{sfx}"
        return fn
    if with_combine:
        def fn(streams, y, inj_prev, wd, up, w1):
            mixed, inj, new = _body(streams, y, inj_prev, wd, up, w1, True, variant=variant, ablate=ablate)
            return (new, mixed) if inj is None else (new, mixed, inj)
        fn.__name__ = fn.__qualname__ = f"hc_combine_mix_kernel_{sfx}"
        return fn

    def fn(x, wd, up, w1):
        mixed, inj, _ = _body(x, None, None, wd, up, w1, False, variant=variant, ablate=ablate)
        return mixed if inj is None else (mixed, inj)
    fn.__name__ = fn.__qualname__ = f"hc_mix_kernel_{sfx}"
    return fn


def hc_mix_kernel(x, wd, up, w1):
    """x [N, 4H] bf16 -> (mixed [N, H], inj [N, 4] | None for the final mixer's weights).
    [rev3: contiguous V3 weights, explicit static dge_mode=none, 64-row kc=2 trim, ping-pong sig/pst]"""
    mixed, inj, _ = _body(x, None, None, wd, up, w1, False, variant="v3_st")
    if inj is None:
        return mixed
    return mixed, inj


def hc_combine_mix_kernel(streams, y, inj_prev, wd, up, w1):
    """streams [N, 4H], y [N, H], inj_prev [N, 4] -> (new streams [N, 4H], mixed [N, H], inj [N, 4] | None).
    [rev3: contiguous V3 weights, explicit static dge_mode=none, 64-row kc=2 trim, ping-pong sig/pst]"""
    mixed, inj, new = _body(streams, y, inj_prev, wd, up, w1, True, variant="v3_st")
    if inj is None:
        return new, mixed
    return new, mixed, inj


def hc_mix_kernel_fp8(x, wd, up, w1, s_wd, s_up):
    """FP8 E4M3 weights (opt-in): native BF16 x FP8 down/up GEMMs with per-channel fp32 scales. [rev3-fp8]"""
    mixed, inj, _ = _body(x, None, None, wd, up, w1, False, s_wd=s_wd, s_up=s_up, variant="v3_st")
    if inj is None:
        return mixed
    return mixed, inj


def hc_combine_mix_kernel_fp8(streams, y, inj_prev, wd, up, w1, s_wd, s_up):
    """FP8 E4M3 weights (opt-in): fused combine + mix with native BF16 x FP8 down/up GEMMs. [rev3-fp8]"""
    mixed, inj, new = _body(streams, y, inj_prev, wd, up, w1, True, s_wd=s_wd, s_up=s_up, variant="v3_st")
    if inj is None:
        return new, mixed
    return new, mixed, inj


HC_MIX_KERNELS = {v: make_hc_kernel(False, v, False) for v in HC_VARIANTS}
HC_CMIX_KERNELS = {v: make_hc_kernel(True, v, False) for v in HC_VARIANTS}
HC_ABLATE_CMIX_KERNELS = {a: make_hc_kernel(True, "v3_st_sp", False, ablate=a) for a in HC_ABLATES}
