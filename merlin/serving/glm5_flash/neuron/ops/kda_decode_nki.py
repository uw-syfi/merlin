"""KDA decode as one NKI kernel (round 11): one recurrent step of B rows, from the in-projection output to the o_proj
input, for the rank's heads (`kda.kda_decode` default; see kda.md "NKI decode kernel (round 11)"). Plain function: the
caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`); program p owns heads [p * Hl/2, (p + 1) * Hl/2) of
all B rows.

`kda_decode_tkg(yin, conv_rows, ssm_rows, slots, convw, f_b, g_b, aux)` -> (z [B, C] bf16, new_conv [B, 3, 3C] bf16,
new_ssm [B, Hl, 128, 128] fp32)

    yin        [B, 3C + Hl + 256] bf16  the in-projection output q | k | v | b | f_a | g_a (torch GEMM + "in" barrier)
    conv_rows  [S, 3 * 3C] bf16         the conv pool [S, 3, 3C] viewed 2-D (one slot per row; read only)
    ssm_rows   [S, Hl * 128 * 128] fp32  the ssm pool [S, Hl, 128, 128] viewed 2-D (read only)
    slots      [1, B] int32             each row's slot, clamped to [0, S - 1] by the caller (oob_mode error)
    convw      [4, 3C] fp32             the depthwise conv taps (tap-major, channels q | k | v of the rank's heads)
    f_b, g_b   [C, 128] bf16
    aux        [128, 2 Hl + 1] fp32     built by `kda.decode_kernel_args`, no stride-0 partition DMA needed:
                                        [:, h] = dt_bias[h * 128 + p] (channel-major), [:, Hl + h] = exp(A_log[h])
                                        (replicated), [:, 2 Hl] = o_norm[p] (channel-major)

    new_conv   = [conv[1:], qkv] (exactly the bf16 values: the last 3 raw q | k | v inputs)
    new_ssm    = the state after the step;  z = RMSNormGated(o, o_norm, sigmoid(g_b(g_a))) in bf16 (the o_proj input)

Numerics: the reference is the COMPILED torch decode block (`kda.kda_decode(..., impl="torch")` as neuronx-cc builds it,
not its source text; kda.md "Numerical reference (round 10)"): the 3-tap causal conv in fp32 in torch's tap order
(w0 x0, then + w_t x_t), SiLU; fp32 l2norm (eps 1e-6 inside the rsqrt, q x 128^-0.5 folded into it as in the prefill
kernel); the gate -5 sigmoid(exp(A_log) (f_a @ f_b^T + dt_bias)) with the fp32 PSUM product kept fp32 (not rounded to
bf16), beta = sigmoid(b), e^g; the recurrence in fp32 (every operand that touches S is fp32); the gated RMSNorm in fp32
(eps 1e-5) with the g_b product kept fp32; one bf16 rounding of z. rsqrt runs on the GpSimd fp32 ALU (the ScalarE
rsqrt table is ~5e-3 relative), exp / sigmoid / SiLU on ScalarE.

The recurrence (per row b and head h, S [128 k, 128 v]) is an fp32-exact rewrite of
`kqS = [k e^g; q e^g] S, u = beta (v - kqS_k), o = kqS_q + (q.k) u, S <- e^g o S + k u^T`:
    one fp32 matmul with S as the stationary (fast weight load) and the two moving columns
        m_u = -beta (k e^g)                         -> m_u^T S = -beta kS
        m_o = q e^g - (q.k) beta (k e^g)            -> m_o^T S = qS - (q.k) beta kS
    u = beta v + m_u^T S and o = (q.k) beta v + m_o^T S (= qS + (q.k) u), as columns over v: one VectorE add per row for
    all its heads, written into a zero-padded [128 v, 128] tile at columns 32 h (u) and 32 h + 1 (o);
    one fp32 TensorE transpose per row puts u_h on partition 32 h (a legal single-partition operand start);
    the outer product k u^T as one fp32 matmul with K = 1 (k_h on partition 32 h of a per-row tile transposed before
    the recurrence, u_h on partition 32 h);
    S_new = e^g o S + k u^T as ONE VectorE scalar_tensor_tensor per (row, head) (e^g a per-partition column), reading S
    from SBUF and k u^T from PSUM.
Per program and row: 4 state loads (one per head), 4 + 4 fp32 matmuls, 1 transpose, 1 PSUM copy, 1 small add, 4 passes
over S and 1 store. The rows are software-pipelined by hand (every engine keeps program order: the default NKI compile
disables instruction scheduling): step i issues the S^T [m_u, m_o] matmuls and the u/o add of row i + 2, the u
transpose + copy of row i + 1, and the outer products, the S passes and the store of row i. Every row's state load is
issued before the prologue's compute (one SBUF tile per row; the loads alternate between the SP and ACT queues), so
the state streams in while the prologue runs; fresh PSUM tiles per row let the compiler infer each tile's first-write
/ accumulate flags (NOTES.md, round 8).

Prologue layouts: everything per (row, head) before the recurrence is channel-major [128 ch, Hp, B]. The conv window
taps 0..2 of each row (its slot's conv state) land token-major in a staging tile [(row, tap, q|k|v), channel] (rows in
halves of <= 8: 72 partitions) and tap 3 (the rows' q | k | v projections) in a second token-major tile [B, 3, 128 Hp];
bit-exact bf16 TensorE transposes make them channel-major. Sums over the channel (the l2norms, q.k, the RMSNorm) are
fp32 ones-matmuls that leave the sum on every partition; beta reaches every partition by an exact bf16 broadcast matmul.

DMA forms (glmflash/neuron/NOTES.md device-safety rules; trace-time checks in
glmflash/neuron/tests/test_kda_decode_nki.py, source checks in tests/test_round11_static.py): runtime offsets appear
only on HBM sources read by HWDGE `dma_copy` (`dge_mode=hwdge`, SP / ACT queues) from the two 2-D pool views [S, row]
with `indirect_dim=0`, a dedicated [1, 1] int32 SBUF offset tile per row (written by `tensor_copy` from the slots tile
before its DMAs) and a two-level pattern whose partition step is non-zero and which stays inside one row: the conv slot
[[C, 9], [1, 128 Hp]] at offset 128 h0 and each head's state [[128, 128], [1, 128]] at offset (h0 + h) 128^2. Every
write goes to the kernel's own outputs at static offsets; every static DMA (loads of yin, the weights, aux and the
slots; every store) uses the default `dma_copy` form, as the prefill / mHC kernels; no dma_transpose, no vector offset,
no stride-0 partition pattern, no compute instruction at a runtime offset.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
D = 128  # head dim (k = v = 128)
KCONV = 4  # conv taps: 3 state rows + the current input
NTAP = KCONV - 1
NSEG = 3  # q | k | v
STG = KCONV * NSEG  # conv window entries per (row, channel): (tap, q|k|v)
RH = 8  # rows per staging half: 8 x 9 = 72 partitions
B_MAX = 16
HP_MAX = 4  # heads per program: head h's single-partition operands start at partition 32 h (quadrant rule)
QUAD = 32
EPS_L2 = 1e-6
EPS_NORM = 1e-5
LOWER = -5.0  # gate lower bound
QSCALE_INV2 = float(D)  # rsqrt(128 (ss + eps)) = 128^-0.5 rsqrt(ss + eps): the q scale folded into the norm


def kda_decode_tkg(yin, conv_rows, ssm_rows, slots, convw, f_b, g_b, aux):
    B, W = yin.shape
    NS, CW = conv_rows.shape
    NS2, SW = ssm_rows.shape
    C3 = convw.shape[1]
    C = C3 // NSEG
    Hl = C // D
    NA = aux.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(tuple(convw.shape) == (KCONV, C3) and C == Hl * D and W == C3 + Hl + 256,
                  f"kda_decode_tkg shapes: yin {tuple(yin.shape)}, convw {tuple(convw.shape)}")
    kernel_assert(CW == NTAP * C3 and SW == Hl * D * D and NS2 == NS and tuple(slots.shape) == (1, B),
                  f"kda_decode_tkg pools / slots: conv {tuple(conv_rows.shape)}, ssm {tuple(ssm_rows.shape)}, "
                  f"slots {tuple(slots.shape)}")
    kernel_assert(tuple(f_b.shape) == (C, D) and tuple(g_b.shape) == (C, D) and tuple(aux.shape) == (PMAX, 2 * Hl + 1),
                  f"kda_decode_tkg weights: f_b {tuple(f_b.shape)}, g_b {tuple(g_b.shape)}, aux {tuple(aux.shape)}")
    kernel_assert(0 < B <= B_MAX, f"kda_decode_tkg needs 1 <= B <= {B_MAX} rows, got B={B}")
    kernel_assert(Hl % nprog == 0 and Hl // nprog <= HP_MAX,
                  f"kda_decode_tkg splits the {Hl} heads over {nprog} programs, at most {HP_MAX} each")
    Hp = Hl // nprog
    h0 = pid * Hp
    NQ = Hp * D  # the program's channels of each of q, k, v
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge

    z = nl.ndarray((B, C), dtype=bf16, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((B, NTAP, C3), dtype=bf16, buffer=nl.shared_hbm)
    new_ssm = nl.ndarray((B, Hl, D, D), dtype=f32, buffer=nl.shared_hbm)

    sp, aq = nisa.engine.sync, nisa.engine.scalar  # the HWDGE trigger queues (SP, ACT) of the scalar-offset reads

    # ================= slots: one dedicated [1, 1] offset tile per row (written before the row's DMAs)
    sl_sb = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots.ap(pattern=[[B, 1], [1, B]], offset=0))
    offs = []
    for b in range(B):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=sl_sb[0:1, b:b + 1])  # the device-proven form (round 8's open-pool reads)
        offs.append(ob)

    # ================= conv windows: each row's 3 state taps by one scalar-offset read (first: they gate the
    # prologue), token-major staging [(row, tap, q|k|v), channel] per half of <= RH rows
    halves = [(r0, min(RH, B - r0)) for r0 in range(0, B, RH)]
    stage = []
    for r0, nr in halves:
        st = nl.ndarray((nr * NTAP * NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
        for r in range(nr):
            p0 = r * NTAP * NSEG
            nisa.dma_copy(dst=st[p0:p0 + NTAP * NSEG, :],
                          src=conv_rows.ap(pattern=[[C, NTAP * NSEG], [1, NQ]], offset=h0 * D,
                                           scalar_offset=offs[r0 + r], indirect_dim=0),
                          dge_mode=hw, engine=sp)
        stage.append(st)
    # the window's last tap: every row's q | k | v projections, token-major, one DMA
    yr = nl.ndarray((B, NSEG, NQ), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=yr, src=yin.ap(pattern=[[W, B], [C, NSEG], [1, NQ]], offset=h0 * D))

    # ================= small inputs
    wr = nl.ndarray((STG, NQ), dtype=f32, buffer=nl.sbuf)  # conv taps [(t, s), channel]
    nisa.dma_copy(dst=wr, src=convw.ap(pattern=[[C, STG], [1, NQ]], offset=h0 * D))
    auxt = nl.ndarray((PMAX, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=auxt, src=aux.ap(pattern=[[NA, PMAX], [1, NA]], offset=0))
    fg = nl.ndarray((B, 2, D), dtype=bf16, buffer=nl.sbuf)  # [b, f_a | g_a, j]
    nisa.dma_copy(dst=fg, src=yin.ap(pattern=[[W, B], [D, 2], [1, D]], offset=C3 + Hl))
    brow = nl.ndarray((1, Hp, B), dtype=bf16, buffer=nl.sbuf)  # b of every (head, row) on one partition
    nisa.dma_copy(dst=brow, src=yin.ap(pattern=[[W, 1], [1, Hp], [W, B]], offset=C3 + h0))
    wT = []
    for wsrc in (f_b, g_b):
        wl = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)  # [ch, h, j] = w[(h0 + h) * 128 + ch, j]
        nisa.dma_copy(dst=wl, src=wsrc.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))
        wT.append(wl)

    # ================= state loads: each head of a row by its own scalar-offset read, one SBUF tile per row; every
    # row is issued here (rows alternate between the two queues) and streams in during the prologue
    SB = []  # [k, h, v]
    for b in range(B):
        sb = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
        for h in range(Hp):
            nisa.dma_copy(dst=sb[:, h, :],
                          src=ssm_rows.ap(pattern=[[D, D], [1, D]], offset=(h0 + h) * D * D, scalar_offset=offs[b],
                                          indirect_dim=0),
                          dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        SB.append(sb)

    # ================= the new conv state [conv[1:], qkv]: exact bf16 copies (static writes)
    for (r0, nr), st in zip(halves, stage):
        for r in range(nr):
            nisa.dma_copy(dst=new_conv.ap(pattern=[[C, (NTAP - 1) * NSEG], [1, NQ]],
                                          offset=(r0 + r) * NTAP * C3 + h0 * D),
                          src=st[r * NTAP * NSEG + NSEG:(r + 1) * NTAP * NSEG, :])
    nisa.dma_copy(dst=new_conv.ap(pattern=[[NTAP * C3, B], [C, NSEG], [1, NQ]], offset=(NTAP - 1) * C3 + h0 * D),
                  src=yr)

    # ================= constants
    ones = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
    nisa.memset(dst=ones, value=1.0)
    ones_b = nl.ndarray((1, PMAX), dtype=bf16, buffer=nl.sbuf)  # partition broadcast of the b row
    nisa.memset(dst=ones_b, value=1.0)
    Zk = nl.ndarray((D, B, PMAX), dtype=f32, buffer=nl.sbuf)  # [k, b, 32 h] = k of (b, h); zero elsewhere
    nisa.memset(dst=Zk, value=0.0, engine=pool)
    Z = nl.ndarray((D, B, PMAX), dtype=f32, buffer=nl.sbuf)  # [v, b, 32 h] = u, [v, b, 32 h + 1] = o; zero elsewhere
    nisa.memset(dst=Z, value=0.0, engine=pool)
    Zkv = Zk.reshape((D, B, HP_MAX, QUAD))
    Zv = Z.reshape((D, B, HP_MAX, QUAD))

    # ================= channel-major weights: f_b^T, g_b^T (bf16 transposes), conv taps (fp32 transposes)
    wTT = []
    for wl in wT:
        pw = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=pw[:, h, :], data=wl[:, h, :], engine=tens)
        wt = nl.ndarray((D, Hp, D), dtype=bf16, buffer=nl.sbuf)  # [j, h, ch]
        nisa.tensor_copy(dst=wt, src=pw, engine=vec)
        wTT.append(wt)
    fbT, gbT = wTT
    pwc = nl.ndarray((D, Hp, STG), dtype=f32, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_transpose(dst=pwc[:, h, :], data=wr[:, h * D:(h + 1) * D], engine=tens)
    WC = nl.ndarray((D, Hp, KCONV, NSEG), dtype=f32, buffer=nl.sbuf)  # [ch, h, t, s]
    nisa.tensor_copy(dst=WC.reshape((D, Hp, STG)), src=pwc, engine=vec)
    pfg = nl.ndarray((D, 2, B), dtype=bf16, buffer=nl.psum)
    for s in range(2):
        nisa.nc_transpose(dst=pfg[:, s, :], data=fg[:, s, :], engine=tens)
    fgT = nl.ndarray((D, 2, B), dtype=bf16, buffer=nl.sbuf)  # [j, f_a | g_a, b]
    nisa.tensor_copy(dst=fgT, src=pfg, engine=vec)

    # ================= conv windows channel-major (bit-exact bf16 transposes): F[ch, h, b, (t, s)]
    F = nl.ndarray((D, Hp, B, STG), dtype=bf16, buffer=nl.sbuf)
    for (r0, nr), st in zip(halves, stage):
        pt = nl.ndarray((D, Hp, nr * NTAP * NSEG), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=pt[:, h, :], data=st[:, h * D:(h + 1) * D], engine=tens)
        nisa.tensor_copy(dst=F[:, :, r0:r0 + nr, 0:NTAP * NSEG], src=pt.reshape((D, Hp, nr, NTAP * NSEG)), engine=vec)
    py = nl.ndarray((D, Hp, NSEG, B), dtype=bf16, buffer=nl.psum)
    for h in range(Hp):
        for sg in range(NSEG):
            nisa.nc_transpose(dst=py[:, h, sg, :], data=yr[:, sg, h * D:(h + 1) * D], engine=tens)
    nisa.tensor_copy(dst=F[:, :, :, NTAP * NSEG:STG], src=py.permute((0, 1, 3, 2)), engine=vec)
    Fv = F.reshape((D, Hp, B, KCONV, NSEG))

    # ================= causal conv (fp32, torch's tap order) + SiLU: Y[ch, h, b, q|k|v]
    acc = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=WC[:, :, 0, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, 0, :],
                       op=nl.multiply, engine=vec)
    for t in range(1, KCONV):
        tmp = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp, data1=WC[:, :, t, :].expand_dim(2).broadcast(2, B), data2=Fv[:, :, :, t, :],
                           op=nl.multiply, engine=vec)
        acc2 = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc2, data1=acc, data2=tmp, op=nl.add, engine=vec)
        acc = acc2
    Y = nl.ndarray((D, Hp, B, NSEG), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=Y, op=nl.silu, data=acc)

    # ================= l2norm of q (x 128^-0.5) and k: replicated sums of squares (fp32 ones-matmul), GpSimd rsqrt
    sq = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=Y[:, :, :, 0:2])
    pss = nl.ndarray((D, Hp * B * 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pss, stationary=ones, moving=sq.reshape((D, Hp * B * 2)))
    pssv = pss.reshape((D, Hp, B, 2))
    sse = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sse[:, :, :, 0], data=pssv[:, :, :, 0], op0=nl.add, operand0=EPS_L2, op1=nl.multiply,
                       operand1=QSCALE_INV2, engine=vec)
    nisa.tensor_scalar(dst=sse[:, :, :, 1], data=pssv[:, :, :, 1], op0=nl.add, operand0=EPS_L2, engine=vec)
    rn = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    QK = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)  # [ch, h, b, q | k], normalized (q scaled)
    nisa.tensor_tensor(dst=QK, data1=Y[:, :, :, 0:2], data2=rn, op=nl.multiply, engine=vec)
    Q, K, V = QK[:, :, :, 0], QK[:, :, :, 1], Y[:, :, :, 2]

    # ================= gate (channel-major): e^g = exp(-5 sigmoid(exp(A_log) (f_b f_a + dt_bias))), fp32 product
    pg = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_matmul(dst=pg[:, h, :], stationary=fbT[:, h, :], moving=fgT[:, 0, :])
    gpb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    nisa.tensor_copy(dst=gpb, src=pg, engine=act)
    gt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=gpb, data2=auxt[:, h0:h0 + Hp].expand_dim(2).broadcast(2, B), op=nl.add,
                       engine=vec)
    ga = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ga, data1=gt, data2=auxt[:, Hl + h0:Hl + h0 + Hp].expand_dim(2).broadcast(2, B),
                       op=nl.multiply, engine=pool)
    gs = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=gs, op=nl.sigmoid, data=ga)
    EG = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # exp(g), g = -5 sigmoid(.)
    nisa.activation(dst=EG, op=nl.exp, data=gs, scale=LOWER)

    # ================= beta = sigmoid(b) on every partition (exact bf16 broadcast matmul), q.k (replicated sum)
    pb = nl.ndarray((D, Hp * B), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pb, stationary=ones_b, moving=brow.reshape((1, Hp * B)))
    BETA = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=BETA.reshape((D, Hp * B)), op=nl.sigmoid, data=pb)
    qkp = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qkp, data1=Q, data2=K, op=nl.multiply, engine=vec)
    pqk = nl.ndarray((D, Hp * B), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pqk, stationary=ones, moving=qkp.reshape((D, Hp * B)))
    pqkv = pqk.reshape((D, Hp, B))

    # ================= per-state operands: the moving columns MV = [m_u, m_o], the additive terms WV = [beta v,
    # (q.k) beta v]
    MV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    WV = nl.ndarray((D, Hp, B, 2), dtype=f32, buffer=nl.sbuf)
    neb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # -beta e^g
    nisa.scalar_tensor_tensor(dst=neb, data=EG, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=BETA)
    nisa.tensor_tensor(dst=MV[:, :, :, 0], data1=K, data2=neb, op=nl.multiply, engine=vec)  # m_u = -beta k e^g
    qe = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qe, data1=Q, data2=EG, op=nl.multiply, engine=vec)
    qbk = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qbk, data1=pqkv, data2=MV[:, :, :, 0], op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=MV[:, :, :, 1], data1=qe, data2=qbk, op=nl.add, engine=vec)  # m_o = q e^g - (q.k) beta k e^g
    nisa.tensor_tensor(dst=WV[:, :, :, 0], data1=BETA, data2=V, op=nl.multiply, engine=vec)  # beta v
    nisa.tensor_tensor(dst=WV[:, :, :, 1], data1=pqkv, data2=WV[:, :, :, 0], op=nl.multiply, engine=vec)

    # ================= k rows on partitions 32 h (one fp32 transpose per row, four rows per PSUM bank)
    nisa.tensor_copy(dst=Zkv[:, :, 0:Hp, 0], src=K.permute((0, 2, 1)), engine=vec)
    KR = nl.ndarray((PMAX, B, D), dtype=f32, buffer=nl.sbuf)  # KR[32 h, b, :] = k of (b, h)
    for b0 in range(0, B, 4):
        nb = min(4, B - b0)
        pk = nl.ndarray((PMAX, 4, D), dtype=f32, buffer=nl.psum)
        for j in range(nb):
            nisa.nc_transpose(dst=pk[:, j, :], data=Zk[:, b0 + j, :], engine=tens)
        nisa.tensor_copy(dst=KR[:, b0:b0 + nb, :], src=pk[:, 0:nb, :], engine=act)

    # ================= the recurrence, software-pipelined over rows (fresh PSUM tiles per row: the compiler infers
    # each tile's first-write / accumulate flags, NOTES.md round 8)
    UR = {}

    def mm1_uo(b):
        # [m_u, m_o]^T S for every head (S stationary, two moving columns), then
        # u = beta v - beta kS, o = (q.k) beta v + qS - (q.k) beta kS into Z columns 32 h (u), 32 h + 1 (o)
        kq = nl.ndarray((D, Hp, 2), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_matmul(dst=kq[:, h, :], stationary=SB[b][:, h, :], moving=MV[:, h, b, :])
        nisa.tensor_tensor(dst=Zv[:, b, 0:Hp, 0:2], data1=kq, data2=WV[:, :, b, :], op=nl.add, engine=vec)

    def u_rows(b):  # u of head h on partition 32 h (fp32 transpose, exact) -> SBUF
        pu = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pu, data=Z[:, b, :], engine=tens)
        ur = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ur, src=pu, engine=act)
        UR[b] = ur

    def update(b):  # S <- e^g o S + k u^T (outer product: K = 1 fp32 matmul at partition 32 h), store
        pd = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.psum)
        for h in range(Hp):
            p = QUAD * h
            nisa.nc_matmul(dst=pd[:, h, :], stationary=KR[p:p + 1, b, :], moving=UR[b][p:p + 1, :])
        sn = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
        for h in range(Hp):
            nisa.scalar_tensor_tensor(dst=sn[:, h, :], data=SB[b][:, h, :], op0=nl.multiply,
                                      operand0=EG[:, h, b:b + 1], op1=nl.add, operand1=pd[:, h, :])
        nisa.dma_copy(dst=new_ssm.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=(b * Hl + h0) * D * D), src=sn)

    for i in range(-2, B):  # step i: mm1 + u/o of row i + 2, u rows of row i + 1, update + store of row i
        if i + 2 < B:
            mm1_uo(i + 2)
        if 0 <= i + 1 < B:
            u_rows(i + 1)
        if i >= 0:
            update(i)

    # ================= gated RMSNorm (fp32) -> z bf16, token-major store
    O = Zv[:, :, 0:Hp, 1]  # [ch, b, h]
    osq = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=osq, op=nl.square, data=O)
    pms = nl.ndarray((D, B * Hp), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pms, stationary=ones, moving=osq.reshape((D, B * Hp)))
    mse = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mse.reshape((D, B * Hp)), data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add,
                       operand1=EPS_NORM, engine=vec)
    rs = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    pgb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.psum)
    for h in range(Hp):  # g_b g_a, channel-major (fp32 product, as the compiled torch path keeps it)
        nisa.nc_matmul(dst=pgb[:, h, :], stationary=gbT[:, h, :], moving=fgT[:, 1, :])
    gbb = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)  # fp32, as the compiled torch path keeps it
    nisa.tensor_copy(dst=gbb, src=pgb, engine=act)
    sgt = nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sgt, op=nl.sigmoid, data=gbb)
    z1 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z1, data1=O, data2=rs, op=nl.multiply, engine=vec)
    z2 = nl.ndarray((D, B, Hp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=z2, data=z1, op0=nl.multiply, operand0=auxt[:, 2 * Hl:2 * Hl + 1], engine=vec)
    zb = nl.ndarray((D, B, Hp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=zb, data1=z2, data2=sgt.permute((0, 2, 1)), op=nl.multiply, engine=vec)
    pz = nl.ndarray((B, Hp, D), dtype=bf16, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_transpose(dst=pz[:, h, :], data=zb[:, :, h], engine=tens)
    zr = nl.ndarray((B, Hp, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=zr, src=pz, engine=vec)
    nisa.dma_copy(dst=z.ap(pattern=[[C, B], [D, Hp], [1, D]], offset=h0 * D), src=zr)
    return z, new_conv, new_ssm
