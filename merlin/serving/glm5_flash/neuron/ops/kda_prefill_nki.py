"""KDA prefill as one NKI kernel (round 9): from the conv + SiLU output to the o_proj input, for the rank's heads
(`kda.kda_prefill` default; see kda.md "NKI prefill kernel"). Plain function: the caller applies `nki.jit` and
launches it on the LNC2 grid (`[2]`); program p owns heads [p * Hl/2, (p + 1) * Hl/2).

`kda_prefill_tkg(y, yin, f_b, g_b, aux, ssm)` -> (z [T, C] bf16, ssm_out [Hl, 128, 128] fp32)

    y    [T, 3C] fp32              conv + SiLU output, channels q | k | v of the rank's heads (T a multiple of 64)
    yin  [T, 3C + Hl + 256] bf16   the in-projection output; only b | f_a | g_a are read (access patterns)
    f_b  [C, 128] bf16, g_b [C, 128] bf16
    aux  [128, 2 Hl + 129] fp32    per-partition replicated vectors (built by `kda.prefill_kernel_args`):
                                   [:, h] = dt_bias[h * 128 + p] (channel-major), [:, Hl + h] = exp(A_log[h]),
                                   [:, 2 Hl + d] = o_norm[d], [:, 2 Hl + 128] = n_valid
    ssm  [Hl, 128, 128] fp32       incoming state (already zeroed for a request's first chunk)

    z    = RMSNormGated(o, o_norm, sigmoid(g_b(g_a))) in bf16 (the o_proj input), o the KDA core output
    ssm_out = the state after the T tokens (rows >= n_valid are an exact identity: g = 0, beta = 0)

Numerics: the reference is the COMPILED torch path (`kda.kda_prefill(..., impl="torch")` as neuronx-cc builds it,
not its source text; kda.md "Numerical reference (round 10)"): fp32 l2norm (eps 1e-6 inside the rsqrt, q x 128^-0.5),
beta = sigmoid(b) x valid; g = -5 sigmoid(exp(A_log) (f_a @ f_b^T + dt_bias)) x valid with the f_b product kept fp32
(the source's `F.linear(f_a, f_b).float()` reads as a bf16 rounding, but neuronx-cc keeps the fp32 product; round 9
rounded it to bf16, which doubled the passkey misses: Tick 10); the chunk-64 WY core in fp32 (every matmul operand
fp32, fp32 PSUM); the gated RMSNorm in fp32 (eps 1e-5) with the g_b product kept fp32 likewise; one bf16 rounding of
z. bf16 enters only as the gate GEMMs' operands (the bf16 f_a / g_a columns of the in-projection output and the bf16
f_b / g_b weights, as in torch), in the exact 0/1 mask builders and in z. rsqrt runs on the GpSimd fp32 ALU (the
ScalarE rsqrt table is ~5e-3 relative), exp / sigmoid on ScalarE.

Per program, the program's heads (up to GROUP_MAX at a time) step through the T/64 chunks in lockstep; every
elementwise instruction covers all heads of the group, every matmul is per head. Per chunk:
  prep      token-major loads of q | k (one tile), v, b (DMA), f_a | g_a; l2norm; 2 G fp32 TensorE transposes to
            channel-major qT, kT [128 d, 64 t]; f_a / g_a bf16 transposes; the gate g channel-major (one matmul of
            bf16 operands per head, its fp32 PSUM product kept fp32, + the fp32 tail); G = cumsum(g) by one
            tensor_tensor_scan restarting at each head's first token.
  pairs     per 16-column block J (anchor r_J = 16 J, its first row): row factor exp(min(G_i - G_r, 0)) <= 1 on the
            stationary (k_i or q_i), column factor exp(G_r - G_j) in [1, e^75] on the moving k_j: L = beta_i K o strict
            and QK o incl, i-major, 8 fp32 matmuls per head; fp32 TensorE transposes give L^T, QK^T.
  inverse   B = (I + L)^-T by Schur block doubling (exact, no powers): B_1 = I - L^T o OffT_1, then for bs = 2..32
            B <- B - B ((L^T B) o OffT_bs) with Inv = B^T by an fp32 TensorE transpose (OffT_bs: the upper-right
            bs x bs block of every 2 bs diagonal block; masking L^T B equals masking L because B is bs-block-diagonal).
  chain     (S in SBUF across the whole sequence; S-independent operands precomputed)
            r = v - (k o e^G) S;  vn = B^T diag(beta) r = (I + L)^-1 diag(beta) (v - (k o e^G) S);
            o = (q o e^G) S + QK vn;  S <- e^{G_last} o S + (k o e^{G_last - G})^T vn.
  output    o * rsqrt(mean(o^2) + 1e-5) * o_norm * sigmoid(g_a @ g_b^T) (fp32 product) -> bf16 z (token-major DMA).

DMA forms: static `dma_copy` only (no runtime offset, no dma_transpose, every partition step non-zero); n_valid
enters as data (aux column) and builds the masks in-kernel; masks and identities are built in-kernel (iota /
affine_select / memset / 0-1 bf16 matmuls), nothing is baked into the region.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
D = 128  # head dim (k = v = 128)
CH = 64  # chunk: tokens per state update
SUB = 16  # anchor spacing (numerical: column factors <= exp(5 * 15))
NJ = CH // SUB  # anchored column blocks per chunk
GROUP_MAX = 4  # heads stepped in lockstep: [64, 4, 128] fp32 fills one 2 KiB PSUM bank
EPS_L2 = 1e-6
EPS_NORM = 1e-5
LOWER = -5.0  # gate lower bound
QSCALE_INV2 = float(D)  # rsqrt(128 (ss + eps)) = 128^-0.5 rsqrt(ss + eps): the q scale folded into the norm
BS = (2, 4, 8, 16, 32)  # Schur doubling steps after B_1
KCONV = 4  # short conv taps


def _block_masks(f32, bf16):
    """Constant [64, 64] fp32 masks built in-kernel: strict (i > j), incl (i >= j), the identity and OffT_bs for
    bs = 1..32 (OffT_bs[r, c] = 1 iff r // bs == 2m and c // bs == 2m + 1: the upper-right bs-block of each 2 bs
    diagonal block), the latter as E_bs O_bs^T with 0/1 bf16 indicator tiles E^T[m, r] = [r // bs == 2m],
    O^T[m, c] = [c // bs == 2m + 1] (exact: integer sums in fp32 PSUM)."""
    one = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    strict = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)  # p - c > 0
    nisa.affine_select(dst=strict, pattern=[[-1, CH]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                       cmp_op=nl.greater, offset=0)
    incl = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)  # p - c >= 0
    nisa.affine_select(dst=incl, pattern=[[-1, CH]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=0)
    eye = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)  # p - c == 0
    nisa.affine_select(dst=eye, pattern=[[-1, CH]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    ones_b = nl.ndarray((CH // 2, CH), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    offT = {}
    for bs in (1,) + BS:
        nm = CH // (2 * bs)  # 2 bs blocks
        ind = []
        for shift in (0, bs):  # E (rows of the even half) and O (columns of the odd half)
            lo = nl.ndarray((nm, CH), dtype=bf16, buffer=nl.sbuf)  # x - 2 bs m - shift >= 0
            nisa.affine_select(dst=lo, pattern=[[1, CH]], channel_multiplier=-2 * bs, on_true_tile=ones_b[0:nm, :],
                               on_false_value=0.0, cmp_op=nl.greater_equal, offset=-shift)
            both = nl.ndarray((nm, CH), dtype=bf16, buffer=nl.sbuf)  # 2 bs m + shift + bs - 1 - x >= 0
            nisa.affine_select(dst=both, pattern=[[-1, CH]], channel_multiplier=2 * bs, on_true_tile=lo,
                               on_false_value=0.0, cmp_op=nl.greater_equal, offset=shift + bs - 1)
            ind.append(both)
        ps = nl.ndarray((CH, CH), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=ind[0], moving=ind[1])
        m = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=m, src=ps, engine=nisa.engine.vector)
        offT[bs] = m
    return strict, incl, eye, offT


def kda_prefill_tkg(y, yin, f_b, g_b, aux, ssm):
    T, C3 = y.shape
    Hl = ssm.shape[0]
    C = Hl * D
    W = yin.shape[1]
    NA = aux.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(C3 == 3 * C and tuple(ssm.shape) == (Hl, D, D) and W == 3 * C + Hl + 256,
                  f"kda_prefill_tkg shapes: y {tuple(y.shape)}, yin {tuple(yin.shape)}, ssm {tuple(ssm.shape)}")
    kernel_assert(tuple(f_b.shape) == (C, D) and tuple(g_b.shape) == (C, D)
                  and tuple(aux.shape) == (PMAX, 2 * Hl + D + 1),
                  f"kda_prefill_tkg weights: f_b {tuple(f_b.shape)}, g_b {tuple(g_b.shape)}, aux {tuple(aux.shape)}")
    kernel_assert(T % CH == 0 and T > 0, f"kda_prefill_tkg needs T a positive multiple of {CH}, got T={T}")
    kernel_assert(Hl % nprog == 0, f"kda_prefill_tkg splits the {Hl} heads over {nprog} programs")
    Hp = Hl // nprog
    G = min(Hp, GROUP_MAX)
    kernel_assert(Hp % G == 0, f"kda_prefill_tkg: {Hp} heads per program must be a multiple of the group {G}")
    NCH = T // CH
    f32, bf16 = nl.float32, nl.bfloat16
    tens = nisa.engine.tensor

    z = nl.ndarray((T, C), dtype=bf16, buffer=nl.shared_hbm)
    ssm_out = nl.ndarray((Hl, D, D), dtype=f32, buffer=nl.shared_hbm)

    # ---- constants (built in-kernel)
    strict, incl, eye, offT = _block_masks(f32, bf16)
    nvc = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # n_valid on every partition (aux column)
    nisa.dma_copy(dst=nvc, src=aux.ap(pattern=[[NA, PMAX], [1, 1]], offset=2 * Hl + D))
    tix = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)  # token index along the free axis
    nisa.iota(dst=tix, pattern=[[1, T]], offset=0, channel_multiplier=0)
    vm5 = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)  # -5 for valid tokens, 0 for padding (channel-major)
    nisa.tensor_scalar(dst=vm5, data=tix, op0=nl.less, operand0=nvc, op1=nl.multiply, operand1=LOWER,
                       engine=nisa.engine.vector)
    pix = nl.ndarray((CH, NCH), dtype=f32, buffer=nl.sbuf)  # token index 64 c + p (token-major)
    nisa.iota(dst=pix, pattern=[[CH, NCH]], offset=0, channel_multiplier=1)
    vtok = nl.ndarray((CH, NCH), dtype=f32, buffer=nl.sbuf)  # 1 valid / 0 padding (token-major, per chunk)
    nisa.tensor_scalar(dst=vtok, data=pix, op0=nl.less, operand0=nvc[0:CH, :], engine=nisa.engine.vector)
    onorm = nl.ndarray((CH, D), dtype=f32, buffer=nl.sbuf)  # o_norm on every token partition
    nisa.dma_copy(dst=onorm, src=aux.ap(pattern=[[NA, CH], [1, D]], offset=2 * Hl))
    scanmul = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # 0 at each head's first token: the scan restarts
    nisa.memset(dst=scanmul, value=1.0)
    nisa.memset(dst=scanmul[:, :, 0:1], value=0.0)

    for grp in range(Hp // G):
        h0 = pid * Hp + grp * G  # first head of the group
        # ---- per-group constants: dt_bias / exp(A_log) columns, f_b^T / g_b^T, the incoming state
        dtb = nl.ndarray((D, G), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dtb, src=aux.ap(pattern=[[NA, D], [1, G]], offset=h0))
        aex = nl.ndarray((D, G), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=aex, src=aux.ap(pattern=[[NA, D], [1, G]], offset=Hl + h0))
        wT = []
        for wsrc in (f_b, g_b):
            wl = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.sbuf)  # [ch, g, j] = w[(h0 + g) * 128 + ch, j]
            nisa.dma_copy(dst=wl, src=wsrc.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D))
            pw = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.psum)
            for g in range(G):
                nisa.nc_transpose(dst=pw[:, g, :], data=wl[:, g, :], engine=tens)
            wt = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.sbuf)  # [j, g, ch] = w[(h0 + g) * 128 + ch, j]
            nisa.tensor_copy(dst=wt, src=pw, engine=nisa.engine.vector)
            wT.append(wt)
        fbT, gbT = wT
        S = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)  # [d, g, v]
        nisa.dma_copy(dst=S, src=ssm.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D))

        for c in range(NCH):
            t0 = c * CH
            # ================= loads (token-major)
            yqk = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)  # [t, q|k, g, d]
            for s in range(2):
                nisa.dma_copy(dst=yqk[:, s, :, :],
                              src=y.ap(pattern=[[C3, CH], [D, G], [1, D]], offset=t0 * C3 + s * C + h0 * D))
            yv = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=yv, src=y.ap(pattern=[[C3, CH], [D, G], [1, D]], offset=t0 * C3 + 2 * C + h0 * D))
            bq = nl.ndarray((CH, G), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=bq, src=yin.ap(pattern=[[W, CH], [1, G]], offset=t0 * W + 3 * C + h0))
            fg = nl.ndarray((CH, 2, D), dtype=bf16, buffer=nl.sbuf)  # [t, f_a | g_a, j]
            nisa.dma_copy(dst=fg, src=yin.ap(pattern=[[W, CH], [D, 2], [1, D]], offset=t0 * W + 3 * C + Hl))

            # ================= l2norm (fp32, q scaled), beta
            sq = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=yqk)
            ss = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=3)
            sse = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sse[:, 0, :], data=ss[:, 0, :], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                               operand1=QSCALE_INV2, engine=nisa.engine.vector)
            nisa.tensor_scalar(dst=sse[:, 1, :], data=ss[:, 1, :], op0=nl.add, operand0=EPS_L2,
                               engine=nisa.engine.vector)
            rn = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
            qkn = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=qkn, data1=yqk, data2=rn.expand_dim(3).broadcast(3, D), op=nl.multiply,
                               engine=nisa.engine.vector)
            bsig = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=bsig, op=nl.sigmoid, data=bq)
            beta = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=beta, data=bsig, op0=nl.multiply, operand0=vtok[:, c:c + 1],
                               engine=nisa.engine.vector)

            # ================= channel-major q, k (fp32 TensorE transposes: bit-exact) and f_a, g_a (bf16)
            pqk = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.psum)
            for s in range(2):
                for g in range(G):
                    nisa.nc_transpose(dst=pqk[:, s, g, :], data=qkn[:, s, g, :], engine=tens)
            qkT = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.sbuf)  # [d, q|k, g, t]
            nisa.tensor_copy(dst=qkT, src=pqk, engine=nisa.engine.scalar)
            pfg = nl.ndarray((D, 2, CH), dtype=bf16, buffer=nl.psum)
            for s in range(2):
                nisa.nc_transpose(dst=pfg[:, s, :], data=fg[:, s, :], engine=tens)
            fgT = nl.ndarray((D, 2, CH), dtype=bf16, buffer=nl.sbuf)  # [j, f_a | g_a, t]
            nisa.tensor_copy(dst=fgT, src=pfg, engine=nisa.engine.vector)

            # ================= gate (channel-major): g = -5 sigmoid(exp(A_log) (f_b f_a + dt_bias)) * valid, fp32
            pgp = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_matmul(dst=pgp[:, g, :], stationary=fbT[:, g, :], moving=fgT[:, 0, :])
            gpb = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
            nisa.tensor_copy(dst=gpb, src=pgp, engine=nisa.engine.vector)
            gt = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gt, data1=gpb, data2=dtb.expand_dim(2).broadcast(2, CH), op=nl.add,
                               engine=nisa.engine.vector)
            ga_ = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ga_, data1=gt, data2=aex.expand_dim(2).broadcast(2, CH), op=nl.multiply,
                               engine=nisa.engine.gpsimd)
            gsg = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=gsg, op=nl.sigmoid, data=ga_)
            gg = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gg, data1=gsg, data2=vm5[:, t0:t0 + CH].expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=nisa.engine.vector)
            Gt = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # cumulative decay, fp32, per head
            nisa.tensor_tensor_scan(dst=Gt, data0=scanmul, data1=gg, initial=0.0, op0=nl.multiply, op1=nl.add)

            # ================= anchored pair matrices (fp32): L = beta_i K o strict, QK o incl (i-major)
            Gv = Gt.reshape((D, G, NJ, SUB))
            Gr = Gv[:, :, :, 0]  # [d, g, J] anchors G at row 16 J
            d1 = nl.ndarray((D, G, NJ, CH), dtype=f32, buffer=nl.sbuf)  # G_i - G_r
            nisa.tensor_tensor(dst=d1, data1=Gt.expand_dim(2).broadcast(2, NJ),
                               data2=Gr.expand_dim(3).broadcast(3, CH), op=nl.subtract, engine=nisa.engine.vector)
            d1c = nl.ndarray((D, G, NJ, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=d1c, data=d1, op0=nl.minimum, operand0=0.0, engine=nisa.engine.vector)
            rowf = nl.ndarray((D, G, NJ, CH), dtype=f32, buffer=nl.sbuf)  # exp(min(G_i - G_r, 0)) <= 1
            nisa.activation(dst=rowf, op=nl.exp, data=d1c)
            kr = nl.ndarray((D, G, NJ, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=kr, data1=qkT[:, 1, :, :].expand_dim(2).broadcast(2, NJ), data2=rowf,
                               op=nl.multiply, engine=nisa.engine.vector)
            qr = nl.ndarray((D, G, NJ, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=qr, data1=qkT[:, 0, :, :].expand_dim(2).broadcast(2, NJ), data2=rowf,
                               op=nl.multiply, engine=nisa.engine.vector)
            d2 = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)  # G_r - G_j >= 0 (<= 75)
            nisa.tensor_tensor(dst=d2, data1=Gr.expand_dim(3).broadcast(3, SUB), data2=Gv, op=nl.subtract,
                               engine=nisa.engine.vector)
            colf = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=colf, op=nl.exp, data=d2)
            kcol = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=kcol, data1=qkT[:, 1, :, :].reshape((D, G, NJ, SUB)), data2=colf,
                               op=nl.multiply, engine=nisa.engine.vector)
            plq = nl.ndarray((CH, 2, G, CH), dtype=f32, buffer=nl.psum)  # [i, L|QK, g, j]
            for g in range(G):
                for J in range(NJ):
                    js = slice(J * SUB, (J + 1) * SUB)
                    nisa.nc_matmul(dst=plq[:, 0, g, js], stationary=kr[:, g, J, :], moving=kcol[:, g, J, :])
                    nisa.nc_matmul(dst=plq[:, 1, g, js], stationary=qr[:, g, J, :], moving=kcol[:, g, J, :])
            lm = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=lm, data1=plq[:, 0, :, :], data2=strict.expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=nisa.engine.vector)
            Lt = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)  # L[i, g, j] = beta_i K_ij (i > j)
            nisa.tensor_tensor(dst=Lt, data1=lm, data2=beta.expand_dim(2).broadcast(2, CH), op=nl.multiply,
                               engine=nisa.engine.gpsimd)
            QK = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=QK, data1=plq[:, 1, :, :], data2=incl.expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=nisa.engine.vector)
            ptr = nl.ndarray((CH, 2, G, CH), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_transpose(dst=ptr[:, 0, g, :], data=Lt[:, g, :], engine=tens)
                nisa.nc_transpose(dst=ptr[:, 1, g, :], data=QK[:, g, :], engine=tens)
            LQT = nl.ndarray((CH, 2, G, CH), dtype=f32, buffer=nl.sbuf)  # [j, L^T|QK^T, g, i]
            nisa.tensor_copy(dst=LQT, src=ptr, engine=nisa.engine.scalar)

            # ================= B = (I + L)^-T by Schur block doubling (exact; fp32)
            nb = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=nb, data1=LQT[:, 0, :, :], data2=offT[1].expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=nisa.engine.vector)
            B = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=B, data1=eye.expand_dim(1).broadcast(1, G), data2=nb, op=nl.subtract,
                               engine=nisa.engine.vector)
            for bs in BS:
                pinv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                for g in range(G):
                    nisa.nc_transpose(dst=pinv[:, g, :], data=B[:, g, :], engine=tens)
                inv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)  # B^T
                nisa.tensor_copy(dst=inv, src=pinv, engine=nisa.engine.scalar)
                py = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                for g in range(G):  # L^T B
                    nisa.nc_matmul(dst=py[:, g, :], stationary=Lt[:, g, :], moving=B[:, g, :])
                yb = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)  # (L^T B) o OffT_bs
                nisa.tensor_tensor(dst=yb, data1=py, data2=offT[bs].expand_dim(1).broadcast(1, G), op=nl.multiply,
                                   engine=nisa.engine.vector)
                px = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                for g in range(G):  # B Y
                    nisa.nc_matmul(dst=px[:, g, :], stationary=inv[:, g, :], moving=yb[:, g, :])
                Bn = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=Bn, data1=B, data2=px, op=nl.subtract, engine=nisa.engine.vector)
                B = Bn
            Abt = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)  # diag(beta) (I + L)^-T
            nisa.tensor_tensor(dst=Abt, data1=B, data2=beta.expand_dim(2).broadcast(2, CH), op=nl.multiply,
                               engine=nisa.engine.gpsimd)

            # ================= decayed operands
            eG = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # exp(G) <= 1
            nisa.activation(dst=eG, op=nl.exp, data=Gt)
            qkg = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.sbuf)  # [q e^G | k e^G], channel-major
            nisa.tensor_tensor(dst=qkg, data1=qkT, data2=eG.expand_dim(1).broadcast(1, 2), op=nl.multiply,
                               engine=nisa.engine.vector)
            d3 = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # G_last - G <= 0
            nisa.tensor_tensor(dst=d3, data1=Gt[:, :, CH - 1:CH].broadcast(2, CH), data2=Gt, op=nl.subtract,
                               engine=nisa.engine.gpsimd)
            ed = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=ed, op=nl.exp, data=d3)
            ped = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_transpose(dst=ped[:, g, :], data=ed[:, g, :], engine=tens)
            kd = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)  # k o exp(G_last - G), token-major
            nisa.tensor_tensor(dst=kd, data1=qkn[:, 1, :, :], data2=ped, op=nl.multiply, engine=nisa.engine.vector)
            sdec = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)  # exp(G_last) o S
            nisa.tensor_tensor(dst=sdec, data1=S, data2=eG[:, :, CH - 1:CH].broadcast(2, D), op=nl.multiply,
                               engine=nisa.engine.gpsimd)

            # ================= the serial chain (S in SBUF)
            pks = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # (k o e^G) S
                nisa.nc_matmul(dst=pks[:, g, :], stationary=qkg[:, 1, g, :], moving=S[:, g, :])
            rr = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rr, data1=yv, data2=pks, op=nl.subtract, engine=nisa.engine.vector)
            pvn = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # (I + L)^-1 diag(beta) r
                nisa.nc_matmul(dst=pvn[:, g, :], stationary=Abt[:, g, :], moving=rr[:, g, :])
            vn = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vn, src=pvn, engine=nisa.engine.scalar)
            pds = nl.ndarray((D, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # kd^T vn
                nisa.nc_matmul(dst=pds[:, g, :], stationary=kd[:, g, :], moving=vn[:, g, :])
            Sn = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Sn, data1=sdec, data2=pds, op=nl.add, engine=nisa.engine.vector)
            po = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # (q o e^G) S + QK vn (compiler-inferred accumulation flags: NOTES.md, round 8)
                nisa.nc_matmul(dst=po[:, g, :], stationary=qkg[:, 0, g, :], moving=S[:, g, :])
                nisa.nc_matmul(dst=po[:, g, :], stationary=LQT[:, 1, g, :], moving=vn[:, g, :])
            S = Sn

            # ================= gated RMSNorm (fp32) -> z bf16
            o = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=po, engine=nisa.engine.scalar)
            osq = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=osq, op=nl.square, data=o)
            ms = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ms, op=nl.add, data=osq, axis=2)
            mse = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mse, data=ms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS_NORM,
                               engine=nisa.engine.vector)
            rs = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
            pgb = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # g_a g_b^T, token-major
                nisa.nc_matmul(dst=pgb[:, g, :], stationary=fgT[:, 1, :], moving=gbT[:, g, :])
            gbb = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
            nisa.tensor_copy(dst=gbb, src=pgb, engine=nisa.engine.vector)
            sgt = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sgt, op=nl.sigmoid, data=gbb)
            z1 = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z1, data1=o, data2=rs.expand_dim(2).broadcast(2, D), op=nl.multiply,
                               engine=nisa.engine.vector)
            z2 = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z2, data1=z1, data2=onorm.expand_dim(1).broadcast(1, G), op=nl.multiply,
                               engine=nisa.engine.vector)
            zb = nl.ndarray((CH, G, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=zb, data1=z2, data2=sgt, op=nl.multiply, engine=nisa.engine.vector)
            nisa.dma_copy(dst=z.ap(pattern=[[C, CH], [D, G], [1, D]], offset=t0 * C + h0 * D), src=zb)

        nisa.dma_copy(dst=ssm_out.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D), src=S)
    return z, ssm_out


# =====================================================================================================================
# Plan 5 (round 19+): the same math, software-pipelined across chunks.
#
# The retained kernel above runs every 64-token chunk after the previous one finished: the default NKI compile keeps
# program order on every engine, and the chunk's S-independent work (loads, l2norm, transposes, gate, pair matrices,
# the Schur inverse, the decayed operands, the output gate) sits behind the previous chunk's serial chain on every
# engine. Device (plan 5, job j10, T 4096, tp 8): 3.69 ms per call = ~58 us per chunk, about twice its busiest
# engine's work. `kda_prefill_tkg2` emits the S-independent work of chunk c + 1 ("prep") interleaved, stage by stage,
# with chunk c's chain and output ("chain"), so every engine has independent work queued between the chain's
# dependent steps. The arithmetic of every element is the retained kernel's except where noted:
#   - the gate / output-gate products are read from PSUM directly (no fp32 -> fp32 SBUF copy: bit-identical);
#   - the output gate g_a g_b^T is one N = G x 128 matmul per chunk (the same bf16 operands, fp32 PSUM);
#   - z = (o rsqrt(.)) (o_norm sigmoid(.)): the two fp32 factors multiplied before the last one instead of after
#     (one fp32 reassociation, ~1 ulp before z's bf16 rounding);
#   - the RMSNorm reads o from PSUM (no copy).
# =====================================================================================================================


def _interleave(*gens, weights=None):
    """Advance generators round-robin (generator i `weights[i]` steps per turn) until all are exhausted: the emission
    order, i.e. every engine's program order."""
    gens = list(gens)
    weights = list(weights or [1] * len(gens))
    live = [True] * len(gens)
    while any(live):
        for i, g in enumerate(gens):
            for _ in range(weights[i]):
                if not live[i]:
                    break
                try:
                    next(g)
                except StopIteration:
                    live[i] = False


def kda_prefill_tkg2(y, yin, f_b, g_b, aux, ssm):
    """The pipelined prefill kernel (same contract as `kda_prefill_tkg`)."""
    return _tkg2(y, yin, f_b, g_b, aux, ssm, PIPE_DEPTH)


def kda_prefill_tkg3(yin, convst, wcm, f_b, g_b, aux, ssm):
    """The pipelined prefill kernel with the causal conv + SiLU in-kernel (plan 5): q | k | v come from yin's raw
    projections and the incoming conv state convst [3, 3C] bf16; wcm [128, 4, 3, Hl] fp32 = the conv weights
    channel-major (`kda.prefill_kernel_args3`). Same outputs as `kda_prefill_tkg` (z, the new ssm)."""
    return _tkg2(None, yin, f_b, g_b, aux, ssm, PIPE_DEPTH, convst=convst, wcm=wcm)


def kda_prefill_tkg2_hi_pair(y, yin, f_b, g_b, aux, ssm):  # bench variant (job j14's layout): o on partitions
    # 64-127 (M = 128 chain / output-gate matmuls) and the head-paired inverse rounds (job j15: 7% slower)
    return _tkg2(y, yin, f_b, g_b, aux, ssm, PIPE_DEPTH, hi_o=True, pair_inv=True)


def kda_prefill_tkg2_vs(y, yin, f_b, g_b, aux, ssm):  # bench variant: the per-head scales on VectorE, not ScalarE
    return _tkg2(y, yin, f_b, g_b, aux, ssm, PIPE_DEPTH, vec_scale=True)


def kda_prefill_tkg2_s16(y, yin, f_b, g_b, aux, ssm):
    """Issue 18: `kda_prefill_tkg2` with the within-16-block Schur rounds (bs in S16_BS) on stacked [64, 16] operands
    (see `_tkg2`'s s16): the same products, the dropped terms exact zeros."""
    return _tkg2(y, yin, f_b, g_b, aux, ssm, PIPE_DEPTH, s16=True)


def kda_prefill_tkg2_bd(y, yin, f_b, g_b, aux, ssm):
    """Issue 18 (impl "nki"'s kernel, `kda.PREFILL_KERNEL`): `kda_prefill_tkg2_vs` with the Schur inverse rounds of
    each head pair on ONE block-diagonal [128, 128] operand (see `_tkg2`'s bd_inv): half the TensorE instructions of
    the rounds, the same products. Device (one LNC2 core, synthetic shard): bitwise tkg2_vs (z and the state) at
    T 2048 / 4096 / 8192, 1213.1 / 2387.9 / 4786.4 us vs 1335.8 / 2636.3 / 5250.2 (PIPE_DEPTH 1 / 3 at T 2048:
    1257.1 / 1660.0). With the pair blocks built by [I | I] selector matmuls and per-head B unstacked by an [I ; I]
    matmul (BD_STACK = BD_UNSTACK = "pe") it was 1362.3 (the 3 extra 128-wide instructions per pair cost more than
    the rounds save); reading head 1's blocks in place from partitions 64-127 (BD_UNSTACK "direct"): 1267.8; writing
    them in place too (BD_STACK "direct"; the L copies on GpSimd, BD_ENG; VectorE 1219.5, ScalarE 1220.1): 1213.1."""
    return _tkg2(y, yin, f_b, g_b, aux, ssm, PIPE_DEPTH, vec_scale=True, bd_inv=True)


BD_STACK = "direct"  # issue 18 bd_inv: the pair operands by [I | I] matmuls + masks ("pe") or written in place ("direct")
BD_ENG = "pool"  # issue 18 bd_inv "direct": the engine of L's in-place copies ("vec", "act", "pool")
BD_UNSTACK = "direct"  # issue 18 bd_inv: B per head by one [I ; I] matmul per pair ("pe") or read in place ("direct")
S16_BS = (2, 4, 8)  # issue 18: the Schur rounds whose B (and update) stay inside the 16 x 16 diagonal blocks
SB16 = 16  # the stacking block

def _tkg2(y, yin, f_b, g_b, aux, ssm, depth, convst=None, wcm=None, hi_o=False, pair_inv=False, vec_scale=False,
          s16=False, bd_inv=False):
    """y given: q | k | v from the torch conv (kda_prefill_tkg2); y None: the causal conv + SiLU of yin's q | k | v
    with the incoming conv state `convst` and the channel-major weights `wcm` in-kernel (kda_prefill_tkg3).

    s16 (issue 18): for bs in S16_BS (2 bs <= 16) B, L^T B and B Y are 16-block-diagonal, so those rounds keep B also
    STACKED, Bs[i, c] = B[i, 16 J(i) + c] ([64, 16] per head), and run L^T B as (L o BD16) against Bs and B Y as B^T
    against the stacked masked product: N = 16 instead of 64 for both matmuls. Every output element sums the same
    nonzero products in the same partition order (the dropped terms are exact zeros), so B is the per-head rounds'.
    B (full) is rebuilt from Bs for the next round's transpose (an exact 0 / 1 mask product).

    bd_inv (issue 18): heads (2p, 2p + 1) run the Schur rounds as ONE block-diagonal matrix on 128 partitions,
    BD[(h, r), (h', n)] = [h == h'] B_(2p+h)[r, n]: per pair and round one fp32 transpose, one L^T B and one B Y
    matmul (K = M = N = 128) instead of two of each (K = M = N = 64); the fp32 per-instruction cost (~0.1 us issue,
    ~0.23 us latency) barely grows with the width. L^T's and L's pair blocks come from [I | I] selector matmuls (exact)
    and the block mask; the off-diagonal blocks stay exact +0 through the rounds (0 - 0), so every element sums the per-
    head round's nonzero products in the same partition order plus exact zeros. B per head comes back by one
    [I ; I] matmul per pair (B_0 + 0, 0 + B_1: exact; B never holds -0)."""
    kernel_assert(not (s16 and pair_inv), "kda_prefill_tkg2: s16 runs the per-head inverse rounds")
    kernel_assert(not (bd_inv and (s16 or pair_inv)), "kda_prefill_tkg2: bd_inv replaces the per-head inverse rounds")
    conv_in = y is None
    Hl = ssm.shape[0]
    C = Hl * D
    C3 = 3 * C
    T = yin.shape[0]
    if conv_in:
        kernel_assert(tuple(convst.shape) == (KCONV - 1, C3) and tuple(wcm.shape) == (PMAX, KCONV, 3, Hl),
                      f"kda_prefill_tkg3: convst {tuple(convst.shape)}, wcm {tuple(wcm.shape)}")
    else:
        kernel_assert(tuple(y.shape) == (T, C3), f"kda_prefill_tkg2: y {tuple(y.shape)}")
    W = yin.shape[1]
    NA = aux.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(tuple(ssm.shape) == (Hl, D, D) and W == 3 * C + Hl + 256,
                  f"kda_prefill_tkg2 shapes: yin {tuple(yin.shape)}, ssm {tuple(ssm.shape)}")
    kernel_assert(tuple(f_b.shape) == (C, D) and tuple(g_b.shape) == (C, D)
                  and tuple(aux.shape) == (PMAX, 2 * Hl + D + 1),
                  f"kda_prefill_tkg2 weights: f_b {tuple(f_b.shape)}, g_b {tuple(g_b.shape)}, aux {tuple(aux.shape)}")
    kernel_assert(T % CH == 0 and T > 0, f"kda_prefill_tkg2 needs T a positive multiple of {CH}, got T={T}")
    kernel_assert(Hl % nprog == 0, f"kda_prefill_tkg2 splits the {Hl} heads over {nprog} programs")
    Hp = Hl // nprog
    G = min(Hp, GROUP_MAX)
    kernel_assert(Hp % G == 0 and G % 2 == 0,
                  f"kda_prefill_tkg2: {Hp} heads per program must be a multiple of an even group {G}")
    NCH = T // CH
    f32, bf16 = nl.float32, nl.bfloat16
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd

    z = nl.ndarray((T, C), dtype=bf16, buffer=nl.shared_hbm)
    ssm_out = nl.ndarray((Hl, D, D), dtype=f32, buffer=nl.shared_hbm)

    # ---- constants (built in-kernel), as the retained kernel
    strict, incl, eye, offT = _block_masks(f32, bf16)
    nvc = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nvc, src=aux.ap(pattern=[[NA, PMAX], [1, 1]], offset=2 * Hl + D))
    tix = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=tix, pattern=[[1, T]], offset=0, channel_multiplier=0)
    vm5 = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vm5, data=tix, op0=nl.less, operand0=nvc, op1=nl.multiply, operand1=LOWER, engine=vec)
    pix = nl.ndarray((CH, NCH), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=pix, pattern=[[CH, NCH]], offset=0, channel_multiplier=1)
    vtok = nl.ndarray((CH, NCH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vtok, data=pix, op0=nl.less, operand0=nvc[0:CH, :], engine=vec)
    OB = CH if hi_o else 0  # o (and the RMSNorm / output gate) on partitions OB .. OB + 63
    OS = slice(OB, OB + CH)
    onorm2 = nl.ndarray((OB + CH, D), dtype=f32, buffer=nl.sbuf)  # o_norm on the partitions of o
    nisa.dma_copy(dst=onorm2[OS], src=aux.ap(pattern=[[NA, CH], [1, D]], offset=2 * Hl))
    scanmul = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=scanmul, value=1.0)
    nisa.memset(dst=scanmul[:, :, 0:1], value=0.0)
    # masks repeated on both partition halves: [eye | eye]^T M (exact 0/1 fp32 matmuls; no SBUF -> SBUF DMA)
    eye2 = nl.ndarray((CH, 2 * CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eye2[:, 0:CH], src=eye, engine=vec)
    nisa.tensor_copy(dst=eye2[:, CH:2 * CH], src=eye, engine=vec)

    def twice(m):
        pm = nl.ndarray((2 * CH, CH), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pm, stationary=eye2, moving=m)
        m2 = nl.ndarray((2 * CH, CH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=m2, src=pm, engine=vec)
        return m2

    if s16:  # BD16 [64, 64] (i, j in the same 16-block) and the stacked OffT_bs [64, 16] = OffT_bs[i, 16 J(i) + c]
        NB16 = CH // SB16
        ones_b = nl.ndarray((NB16, CH), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones_b, value=1.0)
        lo16 = nl.ndarray((NB16, CH), dtype=bf16, buffer=nl.sbuf)  # x - 16 m >= 0
        nisa.affine_select(dst=lo16, pattern=[[1, CH]], channel_multiplier=-SB16, on_true_tile=ones_b,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        ind16 = nl.ndarray((NB16, CH), dtype=bf16, buffer=nl.sbuf)  # E^T[m, x] = [x // 16 == m]
        nisa.affine_select(dst=ind16, pattern=[[-1, CH]], channel_multiplier=SB16, on_true_tile=lo16,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=SB16 - 1)
        pbd = nl.ndarray((CH, CH), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pbd, stationary=ind16, moving=ind16)  # exact 0 / 1 sums
        bd16 = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bd16, src=pbd, engine=vec)
        offS = {}
        for bs in S16_BS:
            mo = nl.ndarray((CH, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=mo, data1=offT[bs], data2=bd16, op=nl.multiply, engine=vec)
            os_ = nl.ndarray((CH, SB16), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=os_, data1=mo[:, 0:SB16], data2=mo[:, SB16:2 * SB16], op=nl.add, engine=vec)
            for j in range(2, NB16):
                nisa.tensor_tensor(dst=os_, data1=os_, data2=mo[:, j * SB16:(j + 1) * SB16], op=nl.add, engine=vec)
            offS[bs] = os_
        bd16v = bd16.reshape((CH, NB16, SB16))
    incl2 = twice(incl)  # the inclusive mask (used on partitions 64-127)
    offT2 = {bs: twice(offT[bs]) for bs in BS}  # OffT_bs on both halves (the head-pair stacked inverse)
    bd_eng = {"vec": vec, "act": act, "pool": pool}[BD_ENG]
    if bd_inv:  # issue 18: [128, 128] block-diagonal masks (blocks of 64), I_128, and [I ; I] (the per-head unstack)
        P2 = 2 * CH
        ones_bd = nl.ndarray((2, P2), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones_bd, value=1.0)
        lo_bd = nl.ndarray((2, P2), dtype=bf16, buffer=nl.sbuf)  # x - 64 m >= 0
        nisa.affine_select(dst=lo_bd, pattern=[[1, P2]], channel_multiplier=-CH, on_true_tile=ones_bd,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        ind_bd = nl.ndarray((2, P2), dtype=bf16, buffer=nl.sbuf)  # E^T[m, x] = [x // 64 == m]
        nisa.affine_select(dst=ind_bd, pattern=[[-1, P2]], channel_multiplier=CH, on_true_tile=lo_bd,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=CH - 1)
        pbdm = nl.ndarray((P2, P2), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pbdm, stationary=ind_bd, moving=ind_bd)  # exact 0 / 1 sums
        bdm = nl.ndarray((P2, P2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bdm, src=pbdm, engine=vec)
        offBD = {}
        for bs in (1,) + BS:
            m2 = offT2[bs] if bs in offT2 else twice(offT[bs])
            mb = nl.ndarray((P2, 2, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=mb, data1=m2.expand_dim(1).broadcast(1, 2), data2=bdm.reshape((P2, 2, CH)),
                               op=nl.multiply, engine=vec)
            offBD[bs] = mb.reshape((P2, P2))
        eye2v = twice(eye)  # [I ; I] [128, 64]
        eyeBD = nl.ndarray((P2, 2, CH), dtype=f32, buffer=nl.sbuf)  # I_128
        nisa.tensor_tensor(dst=eyeBD, data1=eye2v.expand_dim(1).broadcast(1, 2), data2=bdm.reshape((P2, 2, CH)),
                           op=nl.multiply, engine=vec)
    onecol = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # channel sums (tkg3's l2norm)
    nisa.memset(dst=onecol, value=1.0)
    ones8 = nl.ndarray((2 * G, 2 * G * PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones8, value=1.0)
    sel8 = nl.ndarray((2 * G, 2 * G, PMAX), dtype=f32, buffer=nl.sbuf)  # sel8[p, k, d] = (p == k): row-k broadcast
    nisa.affine_select(dst=sel8.reshape((2 * G, 2 * G * PMAX)), pattern=[[-1, 2 * G], [0, PMAX]], channel_multiplier=1,
                       on_true_tile=ones8, on_false_value=0.0, cmp_op=nl.equal, offset=0)

    for grp in range(Hp // G):
        h0 = pid * Hp + grp * G
        dtb = nl.ndarray((D, G), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dtb, src=aux.ap(pattern=[[NA, D], [1, G]], offset=h0))
        aex = nl.ndarray((D, G), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=aex, src=aux.ap(pattern=[[NA, D], [1, G]], offset=Hl + h0))
        wT = []
        for wsrc in (f_b, g_b):
            wl = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wl, src=wsrc.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D))
            pw = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.psum)
            for g in range(G):
                nisa.nc_transpose(dst=pw[:, g, :], data=wl[:, g, :], engine=tens)
            wt = nl.ndarray((D, G, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wt, src=pw, engine=vec)
            wT.append(wt)
        fbT, gbT = wT
        if conv_in:
            wc = nl.ndarray((D, KCONV, 3, G), dtype=f32, buffer=nl.sbuf)  # [ch, tap, q|k|v, g]
            nisa.dma_copy(dst=wc, src=wcm.ap(pattern=[[KCONV * 3 * Hl, D], [3 * Hl, KCONV], [Hl, 3], [1, G]],
                                             offset=h0))
        kqr_bufs = []  # zero-padded anchored stationaries, rotated over the chunks in flight
        for _ in range(depth + 2):
            kb = nl.ndarray((D, G, NJ, 2 * CH), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=kb, value=0.0)
            kqr_bufs.append(kb)
        bd_bufs = []  # issue 18 bd_inv "direct": [L | B_1] block-diagonal pair operands, off-diagonal blocks zero
        if bd_inv and BD_STACK != "pe":
            for _ in range(depth + 2):
                pair_ = []
                for _k in range(2):
                    bb_ = nl.ndarray((2 * CH, G // 2, 2 * CH), dtype=f32, buffer=nl.sbuf)
                    nisa.memset(dst=bb_, value=0.0)
                    pair_.append(bb_)
                bd_bufs.append(tuple(pair_))
        S0 = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=S0, src=ssm.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D))
        state = {"S": S0}

        def prep(c, P):
            """The S-independent work of chunk c into dict P, one yield per stage."""
            t0 = c * CH
            if conv_in:
                # ---- the conv window: raw q | k | v rows t0 - 3 .. t0 + 63 (the incoming conv state before row 0),
                # token-major bf16, made channel-major by bit-exact bf16 TensorE transposes
                WN = CH + KCONV - 1
                xw = nl.ndarray((WN, 3, G, D), dtype=bf16, buffer=nl.sbuf)
                for s in range(3):
                    if c == 0:
                        nisa.dma_copy(dst=xw[0:KCONV - 1, s, :, :], src=convst.ap(
                            pattern=[[C3, KCONV - 1], [D, G], [1, D]], offset=s * C + h0 * D))
                        nisa.dma_copy(dst=xw[KCONV - 1:WN, s, :, :], src=yin.ap(
                            pattern=[[W, CH], [D, G], [1, D]], offset=s * C + h0 * D))
                    else:
                        nisa.dma_copy(dst=xw[:, s, :, :], src=yin.ap(
                            pattern=[[W, WN], [D, G], [1, D]], offset=(t0 - KCONV + 1) * W + s * C + h0 * D))
                pxw = nl.ndarray((D, 3, G, WN + 1), dtype=bf16, buffer=nl.psum)  # +1: 4-byte aligned PSUM rows
                for s in range(3):
                    for g in range(G):
                        nisa.nc_transpose(dst=pxw[:, s, g, 0:WN], data=xw[:, s, g, :], engine=tens)
                xcm = nl.ndarray((D, 3, G, WN), dtype=f32, buffer=nl.sbuf)  # exact bf16 -> fp32 (not a plain copy)
                nisa.activation(dst=xcm, op=nl.copy, data=pxw[:, :, :, 0:WN])
                # ---- causal conv in fp32, torch's tap order ((w0 x0 + w1 x1) + w2 x2) + w3 x3 (VectorE), then SiLU
                acc = nl.ndarray((D, 3, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=acc, data1=xcm[:, :, :, 0:CH],
                                   data2=wc[:, 0, :, :].expand_dim(3).broadcast(3, CH), op=nl.multiply, engine=vec)
                for j in range(1, KCONV):
                    pj = nl.ndarray((D, 3, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=pj, data1=xcm[:, :, :, j:j + CH],
                                       data2=wc[:, j, :, :].expand_dim(3).broadcast(3, CH), op=nl.multiply, engine=vec)
                    acc2 = nl.ndarray((D, 3, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=acc2, data1=acc, data2=pj, op=nl.add, engine=vec)
                    acc = acc2
                ycm = nl.ndarray((D, 3, G, CH), dtype=f32, buffer=nl.sbuf)  # [ch, q|k|v, g, t]
                nisa.activation(dst=ycm, op=nl.silu, data=acc)
                # ---- l2norm: per-token channel sums by fp32 matmuls against a ones column (token-major [t, q|k, g]),
                # rsqrt on GpSimd's fp32 ALU (as the retained kernel), the factors broadcast back to channel-major by
                # exact 0/1 selector matmuls
                sq = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=sq, op=nl.square, data=ycm[:, 0:2, :, :])
                pss = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.psum)
                for s in range(2):
                    for g in range(G):
                        nisa.nc_matmul(dst=pss[:, s, g:g + 1], stationary=sq[:, s, g, :], moving=onecol,
                                       is_moving_onezero=True)
                sse = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sse[:, 0, :], data=pss[:, 0, :], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                                   operand1=QSCALE_INV2, engine=vec)
                nisa.tensor_scalar(dst=sse[:, 1, :], data=pss[:, 1, :], op0=nl.add, operand0=EPS_L2, engine=vec)
                rn = nl.ndarray((CH, 2 * G), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rn, data=sse.reshape((CH, 2 * G)), op0=nl.rsqrt, operand0=0.0, engine=pool)
                prn = nl.ndarray((2 * G, CH), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=prn, data=rn, engine=tens)
                rnT = nl.ndarray((2 * G, CH), dtype=f32, buffer=nl.sbuf)  # [(q|k, g), t]
                nisa.tensor_copy(dst=rnT, src=prn, engine=vec)
                prb = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.psum)
                for s in range(2):
                    for g in range(G):
                        nisa.nc_matmul(dst=prb[:, s, g, :], stationary=sel8[:, s * G + g, :], moving=rnT,
                                       is_stationary_onezero=True)
                qkT = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.sbuf)  # [d, q|k, g, t], normalized, q scaled
                nisa.tensor_tensor(dst=qkT, data1=ycm[:, 0:2, :, :], data2=prb, op=nl.multiply, engine=vec)
                # ---- v token-major (fp32 TensorE transposes: bit-exact)
                pyv = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
                for g in range(G):
                    nisa.nc_transpose(dst=pyv[:, g, :], data=ycm[:, 2, g, :], engine=tens)
                yv = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=yv, src=pyv, engine=act)
                P["yv"] = yv
            else:
                # ---- loads (token-major) + l2norm
                yqk = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)
                for s in range(2):
                    nisa.dma_copy(dst=yqk[:, s, :, :],
                                  src=y.ap(pattern=[[C3, CH], [D, G], [1, D]], offset=t0 * C3 + s * C + h0 * D))
                yv = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=yv, src=y.ap(pattern=[[C3, CH], [D, G], [1, D]], offset=t0 * C3 + 2 * C + h0 * D))
                P["yv"] = yv
            bq = nl.ndarray((CH, G), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=bq, src=yin.ap(pattern=[[W, CH], [1, G]], offset=t0 * W + 3 * C + h0))
            fg = nl.ndarray((CH, 2, D), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=fg, src=yin.ap(pattern=[[W, CH], [D, 2], [1, D]], offset=t0 * W + 3 * C + Hl))
            if not conv_in:
                sq = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=sq, op=nl.square, data=yqk)
                ss = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=3)
                sse = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sse[:, 0, :], data=ss[:, 0, :], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                                   operand1=QSCALE_INV2, engine=vec)
                nisa.tensor_scalar(dst=sse[:, 1, :], data=ss[:, 1, :], op0=nl.add, operand0=EPS_L2, engine=vec)
                rn = nl.ndarray((CH, 2, G), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
                qkn = nl.ndarray((CH, 2, G, D), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=qkn, data1=yqk, data2=rn.expand_dim(3).broadcast(3, D), op=nl.multiply,
                                   engine=vec)
            yield
            # ---- channel-major q, k (fp32 TensorE transposes), f_a / g_a (bf16); the gate and its cumsum
            if not conv_in:
                pqk = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.psum)
                for s in range(2):
                    for g in range(G):
                        nisa.nc_transpose(dst=pqk[:, s, g, :], data=qkn[:, s, g, :], engine=tens)
                qkT = nl.ndarray((D, 2, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qkT, src=pqk, engine=act)
            pfg = nl.ndarray((D, 2, CH), dtype=bf16, buffer=nl.psum)
            for s in range(2):
                nisa.nc_transpose(dst=pfg[:, s, :], data=fg[:, s, :], engine=tens)
            fgT = nl.ndarray((D, 2, CH), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fgT, src=pfg, engine=vec)
            pgp = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_matmul(dst=pgp[:, g, :], stationary=fbT[:, g, :], moving=fgT[:, 0, :])
            ga_ = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # (fp32 product + dt_bias) * exp(A_log)
            for g in range(G):
                nisa.tensor_scalar(dst=ga_[:, g, :], data=pgp[:, g, :], op0=nl.add, operand0=dtb[:, g:g + 1],
                                   op1=nl.multiply, operand1=aex[:, g:g + 1], engine=vec)
            # (the ScalarE sigmoids of a chunk back to back: one activation-table set)
            bsig = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=bsig, op=nl.sigmoid, data=bq)
            beta = nl.ndarray((CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=beta, data=bsig, op0=nl.multiply, operand0=vtok[:, c:c + 1], engine=vec)
            gsg = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=gsg, op=nl.sigmoid, data=ga_)
            gg = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gg, data1=gsg, data2=vm5[:, t0:t0 + CH].expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=vec)
            Gt = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor_scan(dst=Gt, data0=scanmul, data1=gg, initial=0.0, op0=nl.multiply, op1=nl.add)
            # ---- the output gate o_norm * sigmoid(g_a g_b^T) (fp32 product, read from PSUM), on the partitions of o
            if hi_o:  # o on partitions 64-127: g_a^T zero-padded to M = 128
                gapad = nl.ndarray((D, 2 * CH), dtype=bf16, buffer=nl.sbuf)
                nisa.memset(dst=gapad[:, 0:CH], value=0.0)
                nisa.tensor_copy(dst=gapad[:, CH:2 * CH], src=fgT[:, 1, :], engine=vec)
                ga_stat = gapad
            else:
                ga_stat = fgT[:, 1, :]
            pgb = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pgb.reshape((OB + CH, G * D)), stationary=ga_stat, moving=gbT.reshape((D, G * D)))
            sgt = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sgt[OS], op=nl.sigmoid, data=pgb[OS])
            w2 = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=w2[OS], data1=sgt[OS], data2=onorm2[OS].expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=vec)
            P["w2"] = w2
            yield
            # ---- anchored pair matrices
            Gv = Gt.reshape((D, G, NJ, SUB))
            Gr = Gv[:, :, :, 0]
            kqr = kqr_bufs[c % len(kqr_bufs)]  # [d, g, J, k-rows | q-rows]; rows i < 16 J stay zero (memset once)
            for J in range(NJ):  # rows i >= r_J = 16 J only: G_i - G_r <= 0, no clamp needed
                lo = J * SUB
                d1 = nl.ndarray((D, G, CH - lo), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d1, data1=Gt[:, :, lo:CH], data2=Gr[:, :, J:J + 1].broadcast(2, CH - lo),
                                   op=nl.subtract, engine=vec)
                rowf = nl.ndarray((D, G, CH - lo), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=rowf, op=nl.exp, data=d1)
                nisa.tensor_tensor(dst=kqr[:, :, J, lo:CH], data1=qkT[:, 1, :, lo:CH], data2=rowf, op=nl.multiply,
                                   engine=vec)
                nisa.tensor_tensor(dst=kqr[:, :, J, CH + lo:2 * CH], data1=qkT[:, 0, :, lo:CH], data2=rowf,
                                   op=nl.multiply, engine=vec)
            d2 = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=d2, data1=Gr.expand_dim(3).broadcast(3, SUB), data2=Gv, op=nl.subtract,
                               engine=vec)
            colf = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=colf, op=nl.exp, data=d2)
            eG = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=eG, op=nl.exp, data=Gt)
            P["eG"] = eG
            ed = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)  # exp(G_last - G) (one rounding: -G + G_last)
            for g in range(G):
                nisa.activation(dst=ed[:, g, :], op=nl.exp, data=Gt[:, g, :], scale=-1.0, bias=Gt[:, g, CH - 1:CH])
            kcol = nl.ndarray((D, G, NJ, SUB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=kcol, data1=qkT[:, 1, :, :].reshape((D, G, NJ, SUB)), data2=colf,
                               op=nl.multiply, engine=vec)
            yield
            # one M = 128 matmul per (head, anchor block): rows 0-63 = beta-less K (for L), rows 64-127 = QK
            plq = nl.ndarray((2 * CH, G, CH), dtype=f32, buffer=nl.psum)
            for g in range(G):
                for J in range(NJ):
                    nisa.nc_matmul(dst=plq[:, g, J * SUB:(J + 1) * SUB], stationary=kqr[:, g, J, :],
                                   moving=kcol[:, g, J, :])
            LQ = nl.ndarray((2 * CH, G, CH), dtype=f32, buffer=nl.sbuf)  # rows: L = beta_i K o strict | QK o incl
            lm = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=lm, data1=plq[0:CH, :, :], data2=strict.expand_dim(1).broadcast(1, G),
                               op=nl.multiply, engine=vec)
            for g in range(G):  # x beta_i: an exact per-partition scale on ScalarE (was GpSimd)
                if vec_scale:
                    nisa.tensor_scalar(dst=LQ[0:CH, g, :], data=lm[:, g, :], op0=nl.multiply,
                                       operand0=beta[:, g:g + 1], engine=vec)
                else:
                    nisa.activation(dst=LQ[0:CH, g, :], op=nl.copy, data=lm[:, g, :], scale=beta[:, g:g + 1])
            nisa.tensor_tensor(dst=LQ[CH:2 * CH, :, :], data1=plq[CH:2 * CH, :, :],
                               data2=incl2[CH:2 * CH, :].expand_dim(1).broadcast(1, G), op=nl.multiply, engine=vec)
            Lt = LQ[0:CH, :, :]
            ptr = nl.ndarray((CH, G, 2 * CH), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_transpose(dst=ptr[:, g, :], data=LQ[:, g, :], engine=tens)
            LQT = nl.ndarray((CH, G, 2 * CH), dtype=f32, buffer=nl.sbuf)  # [j, g, L^T i | QK^T i]
            nisa.tensor_copy(dst=LQT, src=ptr, engine=act)
            P["LQT"] = LQT
            yield
            # ---- B = (I + L)^-T by Schur block doubling, one yield per round
            if not bd_inv:  # (bd_inv: B_1 per pair, below)
                nb = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=nb, data1=LQT[:, :, 0:CH], data2=offT[1].expand_dim(1).broadcast(1, G),
                                   op=nl.multiply, engine=vec)
                B = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=B, data1=eye.expand_dim(1).broadcast(1, G), data2=nb, op=nl.subtract,
                                   engine=vec)
            if bd_inv:  # issue 18: the pair's rounds on one block-diagonal [128, 128] operand (see the docstring)
                NP = G // 2
                if BD_STACK == "pe":  # [I | I] selector matmuls, then the block mask
                    LQf = LQ.reshape((2 * CH, G * CH))
                    pLt = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.psum)  # [(h', i), p, (h, j)] = L_(2p+h)[i, j]
                    pLq = nl.ndarray((P2, NP, 2, CH), dtype=f32, buffer=nl.psum)  # [(h', j), p, h, i] = L^T[j, i]
                    for pp in range(NP):
                        nisa.nc_matmul(dst=pLt[:, pp, :], stationary=eye2,
                                       moving=LQf[0:CH, 2 * pp * CH:(2 * pp + 2) * CH])
                        nisa.nc_matmul(dst=pLq[:, pp, :, :], stationary=eye2, moving=LQT[:, 2 * pp:2 * pp + 2, 0:CH])
                    LtB = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=LtB, data1=pLt, data2=bdm.expand_dim(1).broadcast(1, NP), op=nl.multiply,
                                       engine=vec)
                    nbB = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nbB, data1=pLq.reshape((P2, NP, P2)),
                                       data2=offBD[1].expand_dim(1).broadcast(1, NP), op=nl.multiply, engine=vec)
                    BB = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=BB, data1=eyeBD.reshape((P2, P2)).expand_dim(1).broadcast(1, NP),
                                       data2=nbB, op=nl.subtract, engine=vec)
                else:  # the diagonal blocks written in place (head 1's on partitions 64-127) into buffers whose
                    # off-diagonal blocks were zeroed once (rotated over the chunks in flight, as kqr)
                    LtB, BB = bd_bufs[c % len(bd_bufs)]
                    LQv = LQ.reshape((2 * CH, NP, 2, CH))
                    nb = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nb, data1=LQT[:, :, 0:CH], data2=offT[1].expand_dim(1).broadcast(1, G),
                                       op=nl.multiply, engine=vec)
                    nbv = nb.reshape((CH, NP, 2, CH))
                    for h in range(2):
                        hs = slice(h * CH, (h + 1) * CH)
                        nisa.tensor_copy(dst=LtB[hs, :, hs], src=LQv[0:CH, :, h, :], engine=bd_eng)
                        nisa.tensor_tensor(dst=BB[hs, :, hs], data1=eye.expand_dim(1).broadcast(1, NP),
                                           data2=nbv[:, :, h, :], op=nl.subtract, engine=vec)
                for bs in BS:
                    pinv = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.psum)
                    for pp in range(NP):
                        nisa.nc_transpose(dst=pinv[:, pp, :], data=BB[:, pp, :], engine=tens)
                    inv = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=inv, src=pinv, engine=act)
                    py = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.psum)
                    for pp in range(NP):
                        nisa.nc_matmul(dst=py[:, pp, :], stationary=LtB[:, pp, :], moving=BB[:, pp, :])
                    yb = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=yb, data1=py, data2=offBD[bs].expand_dim(1).broadcast(1, NP),
                                       op=nl.multiply, engine=vec)
                    px = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.psum)
                    for pp in range(NP):
                        nisa.nc_matmul(dst=px[:, pp, :], stationary=inv[:, pp, :], moving=yb[:, pp, :])
                    BBn = nl.ndarray((P2, NP, P2), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=BBn, data1=BB, data2=px, op=nl.subtract, engine=vec)
                    BB = BBn
                    yield
                if BD_UNSTACK == "pe":
                    pB = nl.ndarray((CH, NP, P2), dtype=f32, buffer=nl.psum)  # [r, p, (h, n)] = B_(2p+h)[r, n]
                    for pp in range(NP):
                        nisa.nc_matmul(dst=pB[:, pp, :], stationary=eye2v, moving=BB[:, pp, :])
                    B = pB.reshape((CH, G, CH))
                else:  # the diagonal blocks read in place (head 1's from partitions 64-127)
                    B = [BB[(g % 2) * CH:(g % 2 + 1) * CH, g // 2, (g % 2) * CH:(g % 2 + 1) * CH] for g in range(G)]
            elif pair_inv:
                # head pairs (2p, 2p + 1): one transpose gives both B^T stacked on partitions (h, m); L^T B lands
                # stacked too (the odd head's stationary zero-padded to M = 128, issued first; the even head
                # accumulates onto its zero rows), so the masks and the B^T copies run on 128 partitions (job j15:
                # 7% slower than the per-head rounds; kept as the bench variant kda_prefill_tkg2_hi_pair)
                NP = G // 2
                LtO = nl.ndarray((CH, NP, 2 * CH), dtype=f32, buffer=nl.sbuf)  # [i, p, 0 | L_(2p+1)]
                nisa.memset(dst=LtO[:, :, 0:CH], value=0.0)
                nisa.tensor_copy(dst=LtO[:, :, CH:2 * CH], src=Lt.reshape((CH, NP, 2, CH))[:, :, 1, :], engine=vec)
                for bs in BS:
                    Bf = B.reshape((CH, G * CH))
                    pinv = nl.ndarray((2 * CH, NP, CH), dtype=f32, buffer=nl.psum)
                    for pp in range(NP):
                        nisa.nc_transpose(dst=pinv[:, pp, :], data=Bf[:, 2 * pp * CH:(2 * pp + 2) * CH], engine=tens)
                    inv = nl.ndarray((2 * CH, NP, CH), dtype=f32, buffer=nl.sbuf)  # [(h, m), p, r] = B_(2p+h)[r, m]
                    nisa.tensor_copy(dst=inv, src=pinv, engine=act)
                    py = nl.ndarray((2 * CH, NP, CH), dtype=f32, buffer=nl.psum)  # [(h, j), p, n] = (L^T B)_(2p+h)
                    for pp in range(NP):
                        nisa.nc_matmul(dst=py[:, pp, :], stationary=LtO[:, pp, :], moving=B[:, 2 * pp + 1, :],
                                       accumulate=False)
                        nisa.nc_matmul(dst=py[0:CH, pp, :], stationary=Lt[:, 2 * pp, :], moving=B[:, 2 * pp, :],
                                       accumulate=True)
                    yb = nl.ndarray((2 * CH, NP, CH), dtype=f32, buffer=nl.sbuf)  # (L^T B) o OffT_bs, stacked
                    nisa.tensor_tensor(dst=yb, data1=py, data2=offT2[bs].expand_dim(1).broadcast(1, NP), op=nl.multiply,
                                       engine=vec)
                    px = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                    for g in range(G):  # B Y
                        hs = slice((g % 2) * CH, (g % 2 + 1) * CH)
                        nisa.nc_matmul(dst=px[:, g, :], stationary=inv[hs, g // 2, :], moving=yb[hs, g // 2, :])
                    Bn = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=Bn, data1=B, data2=px, op=nl.subtract, engine=vec)
                    B = Bn
                    yield
            else:  # per head (the retained kernel's rounds)
                if s16:  # issue 18: L o BD16 (the stacked rounds' stationary) and B_1 stacked (B_1 is 2-block diagonal)
                    Lt16 = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=Lt16, data1=Lt, data2=bd16.expand_dim(1).broadcast(1, G), op=nl.multiply,
                                       engine=vec)
                    Bs = nl.ndarray((CH, G, SB16), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=Bs, data1=B[:, :, 0:SB16], data2=B[:, :, SB16:2 * SB16], op=nl.add,
                                       engine=vec)
                    for j in range(2, NB16):
                        nisa.tensor_tensor(dst=Bs, data1=Bs, data2=B[:, :, j * SB16:(j + 1) * SB16], op=nl.add,
                                           engine=vec)
                    for bs in S16_BS:
                        pinv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                        for g in range(G):
                            nisa.nc_transpose(dst=pinv[:, g, :], data=B[:, g, :], engine=tens)
                        inv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=inv, src=pinv, engine=act)
                        py = nl.ndarray((CH, G, SB16), dtype=f32, buffer=nl.psum)
                        for g in range(G):
                            nisa.nc_matmul(dst=py[:, g, :], stationary=Lt16[:, g, :], moving=Bs[:, g, :])
                        yb = nl.ndarray((CH, G, SB16), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=yb, data1=py, data2=offS[bs].expand_dim(1).broadcast(1, G),
                                           op=nl.multiply, engine=vec)
                        px = nl.ndarray((CH, G, SB16), dtype=f32, buffer=nl.psum)
                        for g in range(G):
                            nisa.nc_matmul(dst=px[:, g, :], stationary=inv[:, g, :], moving=yb[:, g, :])
                        Bsn = nl.ndarray((CH, G, SB16), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=Bsn, data1=Bs, data2=px, op=nl.subtract, engine=vec)
                        Bs = Bsn
                        Bn = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)  # B = Bs on its diagonal blocks
                        nisa.tensor_tensor(dst=Bn.reshape((CH, G, NB16, SB16)),
                                           data1=Bs.expand_dim(2).broadcast(2, NB16),
                                           data2=bd16v.expand_dim(1).broadcast(1, G), op=nl.multiply, engine=vec)
                        B = Bn
                        yield
                for bs in (tuple(b for b in BS if b not in S16_BS) if s16 else BS):
                    pinv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                    for g in range(G):
                        nisa.nc_transpose(dst=pinv[:, g, :], data=B[:, g, :], engine=tens)
                    inv = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=inv, src=pinv, engine=act)
                    py = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                    for g in range(G):
                        nisa.nc_matmul(dst=py[:, g, :], stationary=Lt[:, g, :], moving=B[:, g, :])
                    yb = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=yb, data1=py, data2=offT[bs].expand_dim(1).broadcast(1, G),
                                       op=nl.multiply, engine=vec)
                    px = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.psum)
                    for g in range(G):
                        nisa.nc_matmul(dst=px[:, g, :], stationary=inv[:, g, :], moving=yb[:, g, :])
                    Bn = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=Bn, data1=B, data2=px, op=nl.subtract, engine=vec)
                    B = Bn
                    yield
            Abt = nl.ndarray((CH, G, CH), dtype=f32, buffer=nl.sbuf)
            for g in range(G):
                Bg = B[g] if isinstance(B, list) else B[:, g, :]
                if vec_scale:
                    nisa.tensor_scalar(dst=Abt[:, g, :], data=Bg, op0=nl.multiply, operand0=beta[:, g:g + 1],
                                       engine=vec)
                else:
                    nisa.activation(dst=Abt[:, g, :], op=nl.copy, data=Bg, scale=beta[:, g:g + 1])
            P["Abt"] = Abt
            # ---- decayed operands
            qkg = nl.ndarray((D, G, 2 * CH), dtype=f32, buffer=nl.sbuf)  # [d, g, k e^G | q e^G]: one M = 128 operand
            nisa.tensor_tensor(dst=qkg[:, :, 0:CH], data1=qkT[:, 1, :, :], data2=eG, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=qkg[:, :, CH:2 * CH], data1=qkT[:, 0, :, :], data2=eG, op=nl.multiply, engine=vec)
            P["qkg"] = qkg
            kd = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)  # k o exp(G_last - G), token-major
            if conv_in:  # the product channel-major, then fp32 transposes (bit-exact)
                kdc = nl.ndarray((D, G, CH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=kdc, data1=qkT[:, 1, :, :], data2=ed, op=nl.multiply, engine=vec)
                pkd = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
                for g in range(G):
                    nisa.nc_transpose(dst=pkd[:, g, :], data=kdc[:, g, :], engine=tens)
                nisa.tensor_copy(dst=kd, src=pkd, engine=act)
            else:
                ped = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
                for g in range(G):
                    nisa.nc_transpose(dst=ped[:, g, :], data=ed[:, g, :], engine=tens)
                nisa.tensor_tensor(dst=kd, data1=qkn[:, 1, :, :], data2=ped, op=nl.multiply, engine=vec)
            P["kd"] = kd
            yield
            yield

        def chain(c, P):
            """Chunk c's serial chain (S) and its output, one yield per dependent step."""
            t0 = c * CH
            S = state["S"]
            qkg, eG = P["qkg"], P["eG"]
            sdec = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)  # exp(G_last) o S
            for g in range(G):
                if vec_scale:
                    nisa.tensor_scalar(dst=sdec[:, g, :], data=S[:, g, :], op0=nl.multiply,
                                       operand0=eG[:, g, CH - 1:CH], engine=vec)
                else:
                    nisa.activation(dst=sdec[:, g, :], op=nl.copy, data=S[:, g, :], scale=eG[:, g, CH - 1:CH])
            pks = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # (k o e^G) S
                nisa.nc_matmul(dst=pks[:, g, :], stationary=qkg[:, g, 0:CH], moving=S[:, g, :])
            yield
            rr = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rr, data1=P["yv"], data2=pks, op=nl.subtract, engine=vec)
            yield
            pvn = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # (I + L)^-1 diag(beta) r
                nisa.nc_matmul(dst=pvn[:, g, :], stationary=P["Abt"][:, g, :], moving=rr[:, g, :])
            yield
            vn = nl.ndarray((CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vn, src=pvn, engine=act)
            yield
            pds = nl.ndarray((D, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):  # kd^T vn
                nisa.nc_matmul(dst=pds[:, g, :], stationary=P["kd"][:, g, :], moving=vn[:, g, :])
            # o = (q o e^G) S + QK vn on partitions 64-127 (zero-padded / [L^T | QK^T] stationaries, M = 128; the
            # two matmuls of a head back to back, as PSUM accumulation needs; rows 0-63 are unused)
            pqo = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.psum)
            for g in range(G):
                cols = slice(0, 2 * CH) if hi_o else slice(CH, 2 * CH)  # [k e^G | q e^G], [L^T | QK^T]: M 128 or 64
                nisa.nc_matmul(dst=pqo[:, g, :], stationary=qkg[:, g, cols], moving=S[:, g, :])
                nisa.nc_matmul(dst=pqo[:, g, :], stationary=P["LQT"][:, g, cols], moving=vn[:, g, :])
            po = pqo[OS]
            yield
            Sn = nl.ndarray((D, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Sn, data1=sdec, data2=pds, op=nl.add, engine=vec)
            state["S"] = Sn
            yield
            # ---- gated RMSNorm (fp32, o read from PSUM) -> z bf16
            hi = OS  # the partitions of o
            osq = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=osq[hi], op=nl.square, data=po)
            ms = nl.ndarray((OB + CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ms[hi], op=nl.add, data=osq[hi], axis=2)
            mse = nl.ndarray((OB + CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mse[hi], data=ms[hi], op0=nl.multiply, operand0=1.0 / D, op1=nl.add,
                               operand1=EPS_NORM, engine=vec)
            rs = nl.ndarray((OB + CH, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rs[hi], data=mse[hi], op0=nl.rsqrt, operand0=0.0, engine=pool)
            yield
            z1 = nl.ndarray((OB + CH, G, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z1[hi], data1=po, data2=rs[hi].expand_dim(2).broadcast(2, D), op=nl.multiply,
                               engine=vec)
            zb = nl.ndarray((OB + CH, G, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=zb[hi], data1=z1[hi], data2=P["w2"][hi], op=nl.multiply, engine=vec)
            nisa.dma_copy(dst=z.ap(pattern=[[C, CH], [D, G], [1, D]], offset=t0 * C + h0 * D), src=zb[hi])
            yield

        # software pipeline: while chunk c's chain runs, the preps of chunks c + 1 .. c + DEPTH advance one stage per
        # chain step each (oldest first); prep(c + 1) is drained before chain(c + 1) starts
        preps = [dict() for _ in range(NCH)]
        live = {}

        def start(i):
            if i < NCH and i not in live:
                live[i] = prep(i, preps[i])

        def step(i):
            try:
                next(live[i])
                return True
            except StopIteration:
                del live[i]
                return False

        start(0)
        while 0 in live:
            step(0)
        for c in range(NCH):
            for i in range(c + 1, c + 1 + depth):
                start(i)
            ch = chain(c, preps[c])
            going = True
            while going:
                try:
                    next(ch)
                except StopIteration:
                    going = False
                for i in sorted(live):
                    for _ in range(PREP_PER_CHAIN_STEP):
                        if i in live:
                            step(i)
            while c + 1 in live:
                step(c + 1)
            preps[c] = None

        nisa.dma_copy(dst=ssm_out.ap(pattern=[[D, D], [D * D, G], [1, D]], offset=h0 * D * D), src=state["S"])
    return z, ssm_out


PREP_PER_CHAIN_STEP = 1  # stages each live prep advances per chain step (tkg2's interleave)
PIPE_DEPTH = 2  # chunks whose prep is in flight while a chain runs
