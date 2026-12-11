"""GDN decode (B requests x L tokens, L = 1 + MTP draft tokens) as ONE NKI kernel per layer, from the in-projection
output to the out_proj input: conv window gather by slot + causal conv + SiLU, l2norm, gating, the L-token gated delta
recurrence with every per-position state, and the sigmoid-gated RMSNorm (``gdn.gdn_decode(impl="nki_fused2")``; see
gdn.md "Fused NKI decode kernel"). Plain function: the caller applies ``nki.jit`` and launches it on the LNC2 grid
(``[2]``); program p owns V heads [p Hp, (p + 1) Hp) (Hp = HV / 2) and their K heads [p Kp, (p + 1) Kp), of all rows.

``gdn_decode_fused_tkg(yin, conv_rows, ssm_rows, slots, conv_cm, aux)`` -> (yh [N, HV 128] bf16,
new_conv [N, 3 C] bf16, new_ssm [N, HV 128 128] fp32), N = B L rows in (request, position) order.

    yin        [N, C + HV 128 + 2 HV] bf16  the fused in-projection output q | k | v | z | b | a (torch GEMM)
    conv_rows  [S, 3 C] bf16                the conv pool [S, C, 3] viewed 2-D (read only)
    ssm_rows   [S, HV 128 128] fp32          the ssm pool [S, HV, 128(k), 128(v)] viewed 2-D (read only)
    slots      [1, B] int32                 each request's input slot, clamped to [0, S - 1] by the caller
    conv_cm    [128, C / 128, 4] fp32       the conv taps channel-major: conv_cm[d, i, j] = conv[128 i + d, j]
    aux        [128, 1 + 2 HV] fp32         [:, 0] = norm weight (channel-major), [:, 1 + h] = dt_bias[h],
                                            [:, 1 + HV + h] = -exp(A_log[h]) (both replicated on every partition)

    yh         RMSNorm(o) * norm_w * sigmoid(z) in bf16 (the out_proj input), row n = b L + t
    new_conv   row n = the conv state [C, 3] after token t of request b (the last 3 raw inputs, exact bf16 copies)
    new_ssm    row n = the ssm state [HV, 128, 128] after token t of request b (fp32)
    The caller writes new_conv / new_ssm to the pools at out_slots[b, t] (index_put).
    With out_slots ([1, B L] int32, impl "nki_fused2_ip"): the kernel stores new_ssm row n straight into ssm_rows at
    out_slots[0, n] and returns (yh, new_conv) (IP_CONV: the conv rows too, returns yh); see gdn.md "In-place".

Numerics follow the torch decode path (``gdn_conv1d_decode`` + ``gdn_decode_core``): fp32 conv in torch's tap order
(w0 x0, then + w_j x_j), SiLU, ONE bf16 rounding of the conv output; fp32 l2norm (x rsqrt(ss + 1e-6); the q scale
128^-0.5 folded into q's rsqrt); g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), e^g (ScalarE); the
recurrence in fp32 (fp32 matmuls; the outer products in the bf16 hi/lo split below); o rounded once to bf16, then the fp32 gated RMSNorm
and one bf16 rounding of yh.

The L-token recurrence reads S0 once. With a_t = e^{g_t}, A_t = a_0 .. a_t, D(t, s) = a_{s+1} .. a_t:
    S_t = a_t S_{t-1} + k_t u_t^T   (the state written for position t)
    u_t = beta_t (v_t - A_t S0^T k_t - sum_{s<t} D(t, s) (k_s.k_t) u_s)
    o_t = A_t S0^T q_t + sum_{s<t} D(t, s) (k_s.q_t) u_s + (q_t.k_t) u_t
so ONE fp32 matmul per (request, head) with S0 the stationary and the 2L moving columns [k_0, q_0, k_1, q_1, ..]
gives every S0 product; the rest is [128 v, Hp, B] vector algebra batched over all (head, request) pairs. The new
states need the outer products k_t u_t^T: k and u are split into bf16 hi + lo (x = xh + xl, ~17 mantissa bits) and
put on partitions 32 qd + 0..3 (qd = t Kp + kh; a legal operand start) as [kh kh kl kl] / [uh ul uh ul] by bf16
TensorE transposes; ONE bf16 K=4 matmul per (request, token, K head) covers the rep = HV / HK V heads sharing that K
head (moving [4, rep 128]; a K=1 fp32 matmul took ~5x longer), and S_t = a_t S_{t-1} + k u^T is ONE VectorE
scalar_tensor_tensor per (request, token, head). States vs torch's fp32 path: ~3e-6 rel.

DMA: the slot-offset reads (conv row, state) on the HWDGE queues; every static transfer with dge_mode.none (no
engine issue cost; SWDGE and ACT-issued HWDGE were the v1 bottlenecks, see gdn.md).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

D = 128  # head dim (k = v = 128); also the partition count
KC = 4  # conv taps
NTAP = KC - 1  # conv state taps
QUAD = 32
SPLIT = 4  # outer products k u^T as ONE bf16 K=4 matmul: [kh kh kl kl] x [uh ul uh ul] (x = xh + xl, both bf16)
EPS = 1e-6  # l2norm eps and RMSNorm eps (rms_norm_eps of the config)
IP_QUEUE = "hw"  # in-place writes: "hw" (SP HWDGE), "hw2" (SP / ACT alternating), "swdge" (GpSimd software DGE).
IP_CONV = False  # in place: also the conv states. Off (device, profile-A mixer region): its 3 B L scalar-offset
# writes per program cost more than the caller's index_put of the 120 KB of conv rows (0.1745 vs 0.1639 ms)
# (Neither is part of the NKI trace-cache key: changing it needs a fresh NEURON_LIBTORCH_CACHE_ROOT.)
SB_STATE_BUDGET = 160 * 1024  # bytes per partition for the B (L + 1) Hp resident states


def _pairs(L):
    """The per-(request, K head) dot products the recurrence needs: (q_t.k_t), (k_s.k_t), (k_s.q_t) for s < t."""
    out = [("qk", t, t) for t in range(L)]
    for t in range(L):
        for s in range(t):
            out += [("kk", s, t), ("kq", s, t)]
    return out


def gdn_decode_fused_tkg(yin, conv_rows, ssm_rows, slots, conv_cm, aux, out_slots=None):
    # out_slots None: the copy form, returns (yh, new_conv, new_ssm). Given (int32 [1, B L], clamped by the caller):
    # the in-place form (impl "nki_fused2_ip"), row n = b L + t's new conv / ssm state stored straight into the pools
    # at out_slots[0, n] with scalar-offset writes, returns yh only; the pools are WRITTEN behind torch's back
    # (consumed-pools contract, see gdn.gdn_decode). One function on purpose: libtorch_neuronx_lite's NKI trace cache
    # keys on the jitted function's source only, so a body in a helper would not invalidate it.
    oslots = out_slots
    N, W = yin.shape
    NS, CW = conv_rows.shape
    NS2, SW = ssm_rows.shape
    B = slots.shape[1]
    NA = aux.shape[1]
    HV = (NA - 1) // 2
    CT = conv_cm.shape[1]
    C = CT * D
    HK = (C - HV * D) // (2 * D)
    L = N // B
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(HK > 0 and HV % HK == 0 and C == (2 * HK + HV) * D, f"gdn_decode_fused_tkg: C={C}, HV={HV}")
    rep = HV // HK
    VD = HV * D
    kernel_assert(W == C + VD + 2 * HV and N == B * L and tuple(slots.shape) == (1, B),
                  f"gdn_decode_fused_tkg: yin {tuple(yin.shape)}, slots {tuple(slots.shape)}")
    kernel_assert(CW == NTAP * C and SW == HV * D * D and NS2 == NS and tuple(conv_cm.shape) == (D, CT, KC)
                  and tuple(aux.shape) == (D, 1 + 2 * HV),
                  f"gdn_decode_fused_tkg: conv {tuple(conv_rows.shape)}, ssm {tuple(ssm_rows.shape)}")
    kernel_assert(HK % nprog == 0, f"gdn_decode_fused_tkg: {HK} K heads over {nprog} programs")
    Kp = HK // nprog
    Hp = Kp * rep
    k0 = pid * Kp
    h0 = pid * Hp
    NQ = L * Kp  # (token, K head) row groups, one quadrant each
    NTK = (NQ + 3) // 4  # row tiles per request
    kernel_assert(N <= D and B * (L + 1) * Hp * D * 4 <= SB_STATE_BUDGET,
                  f"gdn_decode_fused_tkg: B={B} L={L} Hp={Hp} exceeds the resident-state budget")
    NTL = 2 * Kp + Hp  # conv channel tiles of this program: q (Kp) | k (Kp) | v (Hp)
    # (global tile start, count, local tile start)
    ranges = ((k0, Kp, 0), (HK + k0, Kp, Kp), (2 * HK + h0, Hp, 2 * Kp))
    off_z, off_b = C, C + VD
    PAIRS = _pairs(L)
    NPR = len(PAIRS)
    pidx = {p: i for i, p in enumerate(PAIRS)}

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge  # dynamic (slot-offset) reads
    st = nisa.dge_mode.none  # static transfers: descriptors prebuilt, no engine issue cost

    in_place = oslots is not None
    kernel_assert(not in_place or tuple(oslots.shape) == (1, N), "gdn_decode_fused_tkg: out_slots must be [1, B L]")
    yh = nl.ndarray((N, VD), dtype=bf16, buffer=nl.shared_hbm)
    conv_ip = in_place and IP_CONV
    if not conv_ip:
        new_conv = nl.ndarray((N, NTAP * C), dtype=bf16, buffer=nl.shared_hbm)
    if not in_place:
        new_ssm = nl.ndarray((N, HV * D * D), dtype=f32, buffer=nl.shared_hbm)

    # ================= slots: one [1, 1] offset tile per request
    sl_sb = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots, dge_mode=hw, engine=sp)
    offs = []
    for b in range(B):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=sl_sb[0:1, b:b + 1], engine=vec)
        offs.append(ob)
    offs_w = []  # in place: one [1, 1] offset tile per written row (b, t)
    if in_place:
        so_sb = nl.ndarray((1, N), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=so_sb, src=oslots, dge_mode=hw, engine=sp)
        for n in range(N):
            ow = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ow, src=so_sb[0:1, n:n + 1], engine=vec)
            offs_w.append(ow)

    def wq(i):  # queue of the i-th in-place write
        return dict(dge_mode=hw, engine=(sp, aq)[i % 2] if IP_QUEUE == "hw2" else sp) if IP_QUEUE != "swdge" \
            else dict(dge_mode=nisa.dge_mode.swdge)

    # ================= loads. The conv slots token-major (one contiguous run per (request, q | k | v range)), the
    # in-projection rows, then every request's state (one scalar-offset read of its Hp heads); HWDGE on SP / ACT.
    # (vector_offset gathers would need SWDGE; scalar offsets on the two HWDGE queues instead)
    CS = nl.ndarray((B, CW), dtype=bf16, buffer=nl.sbuf)  # [b, (channel, tap)]: the whole slot row, one DMA
    for b in range(B):
        nisa.dma_copy(dst=CS[b:b + 1, :], src=conv_rows.ap(pattern=[[CW, 1], [1, CW]], offset=0,
                                                           scalar_offset=offs[b], indirect_dim=0),
                      dge_mode=hw, engine=sp)
    yr = nl.ndarray((N, W), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=yr, src=yin, dge_mode=st)
    ABr = nl.ndarray((1, N, 2, Hp), dtype=bf16, buffer=nl.sbuf)  # [0, row, b | a, h] (Hp-element runs)
    nisa.dma_copy(dst=ABr, src=yin.ap(pattern=[[W, 1], [W, N], [HV, 2], [1, Hp]], offset=off_b + h0),
                  dge_mode=st)
    WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    for g0, n, l0 in ranges:
        nisa.dma_copy(dst=WC[:, l0:l0 + n, :], src=conv_cm[:, g0:g0 + n, :], dge_mode=st)
    AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=AX, src=aux, dge_mode=st)
    SB0 = []
    for b in range(B):
        sb = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)  # [k, h, v]
        nisa.dma_copy(dst=sb, src=ssm_rows.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D,
                                              scalar_offset=offs[b], indirect_dim=0),
                      dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        SB0.append(sb)

    ones = nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
    nisa.memset(dst=ones, value=1.0, engine=pool)
    ones_b = nl.ndarray((1, D), dtype=bf16, buffer=nl.sbuf)  # partition broadcast of one row
    nisa.memset(dst=ones_b, value=1.0, engine=pool)
    # bf16 hi / lo split columns at 32 qd + 0..3 (k: hi hi lo lo, u: hi lo hi lo), zero elsewhere
    KZ = nl.ndarray((D, B, NTK, D), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=KZ, value=0.0, engine=pool)
    UZ = nl.ndarray((D, B, rep, NTK, D), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=UZ, value=0.0, engine=pool)

    # ================= channel-major window F[d, tile, b, pos] by bit-exact bf16 TensorE transposes: pos 0..2 =
    # the slot's taps (stride-3 reads of the token-major rows), pos 3.. = this step's inputs; and z
    pw = nl.ndarray((D, NTL, NTAP, B), dtype=bf16, buffer=nl.psum)
    for g0, n, l0 in ranges:
        for i in range(n):
            gl = g0 + i
            for j in range(NTAP):
                nisa.nc_transpose(dst=pw[:, l0 + i, j, :], data=CS[0:B, gl * D * NTAP + j:(gl + 1) * D * NTAP:NTAP],
                                  engine=tens)
    px = nl.ndarray((D, NTL, N), dtype=bf16, buffer=nl.psum)
    for g0, n, l0 in ranges:
        for j in range(n):
            c0 = (g0 + j) * D
            nisa.nc_transpose(dst=px[:, l0 + j, :], data=yr[0:N, c0:c0 + D], engine=tens)
    pz = nl.ndarray((D, Hp, N), dtype=bf16, buffer=nl.psum)
    for h in range(Hp):
        c0 = off_z + (h0 + h) * D
        nisa.nc_transpose(dst=pz[:, h, :], data=yr[0:N, c0:c0 + D], engine=tens)
    F = nl.ndarray((D, NTL, NTAP + L, B), dtype=bf16, buffer=nl.sbuf)  # [d, tile, window position, b]
    nisa.tensor_copy(dst=F[:, :, 0:NTAP, :], src=pw, engine=vec)
    nisa.tensor_copy(dst=F[:, :, NTAP:NTAP + L, :], src=px.reshape((D, NTL, B, L)).permute((0, 1, 3, 2)), engine=vec)

    # ================= gates on every partition: [d, h, b, t] (exact bf16 broadcast of the b / a rows)
    pb = nl.ndarray((D, N, 2, Hp), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pb.reshape((D, 2 * Hp * N)), stationary=ones_b, moving=ABr.reshape((1, 2 * Hp * N)))
    BETA = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=BETA.reshape((D, Hp, N)), op=nl.sigmoid, data=pb[:, :, 0, :].permute((0, 2, 1)))
    SG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # sigmoid(z)
    nisa.activation(dst=SG.reshape((D, Hp, N)), op=nl.sigmoid, data=pz)
    xg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xg, data1=pb[:, :, 1, :].permute((0, 2, 1)), data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, N),
                       op=nl.add, engine=vec)
    spl = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=spl, op=nl.softplus, data=xg)
    gg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gg, data1=spl,
                       data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, N),
                       op=nl.multiply, engine=vec)
    AG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # a_t = e^{g_t}
    nisa.activation(dst=AG.reshape((D, Hp, N)), op=nl.exp, data=gg)

    # ================= causal conv (fp32, torch's tap order) + SiLU -> bf16 Y[d, tile, b, t]
    def wtap(j):
        return WC[:, :, j].expand_dim(2).broadcast(2, L).expand_dim(3).broadcast(3, B)

    acc = nl.ndarray((D, NTL, L, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=F[:, :, 0:L, :], data2=wtap(0), op=nl.multiply, engine=vec)
    for j in range(1, KC):
        tmp = nl.ndarray((D, NTL, L, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tmp, data1=F[:, :, j:j + L, :], data2=wtap(j), op=nl.multiply, engine=vec)
        acc2 = nl.ndarray((D, NTL, L, B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc2, data1=acc, data2=tmp, op=nl.add, engine=vec)
        acc = acc2
    Y = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=Y.permute((0, 1, 3, 2)), op=nl.silu, data=acc)

    # ================= l2norm of q (x 128^-0.5) and k: replicated fp32 sums (ones matmul), GpSimd rsqrt
    sq = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
    pss = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * N)), stationary=ones, moving=sq.reshape((D, 2 * Kp * N)))
    sse = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                       operand1=float(D), engine=vec)
    nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
    rn = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    QK = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)  # [d, q (Kp) | k (Kp), b, t]
    nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
    QN = QK[:, 0:Kp]
    KN = QK[:, Kp:2 * Kp]

    # moving columns of the S0 products: MV[d, kh, b, t, k | q]
    MV = nl.ndarray((D, Kp, B, L, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
    nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

    # ================= the new conv states, token-major: row (b, t) = window positions t+1 .. t+3, interleaved
    # (channel, tap) as the pool row; bf16 transposes back + one ACT copy per channel tile, contiguous stores
    NSt = nl.ndarray((N, NTL, D, NTAP), dtype=bf16, buffer=nl.sbuf)  # row t B + b
    for l in range(NTL):
        pt = nl.ndarray((N, NTAP, D), dtype=bf16, buffer=nl.psum)
        for j in range(NTAP):
            nisa.nc_transpose(dst=pt[:, j, :], data=F[:, l, 1 + j:1 + j + L, :].reshape((D, N)), engine=tens)
        nisa.tensor_copy(dst=NSt[:, l, :, :], src=pt.permute((0, 2, 1)), engine=act)
    if conv_ip:  # per row (b, t) and q | k | v range: one scalar-offset write into the slot's row
        for b in range(B):
            for t in range(L):
                r = t * B + b
                for i, (g0, n, l0) in enumerate(ranges):
                    nisa.dma_copy(dst=conv_rows.ap(pattern=[[CW, 1], [1, n * D * NTAP]], offset=g0 * D * NTAP,
                                                   scalar_offset=offs_w[b * L + t], indirect_dim=0),
                                  src=NSt[r:r + 1, l0:l0 + n, :, :], **wq(3 * r + i))
    else:
        for t in range(L):
            for g0, n, l0 in ranges:
                nisa.dma_copy(dst=new_conv.ap(pattern=[[L * NTAP * C, B], [1, n * D * NTAP]],
                                              offset=t * NTAP * C + g0 * D * NTAP),
                              src=NSt[t * B:(t + 1) * B, l0:l0 + n, :, :], dge_mode=st)
    # ================= S0 products: one fp32 matmul per (request, head), S0 the stationary
    PP = nl.ndarray((D, Hp, B, 2 * L), dtype=f32, buffer=nl.psum)  # [v, h, b, (t, k | q)]
    for b in range(B):
        for h in range(Hp):
            nisa.nc_matmul(dst=PP[:, h, b, :], stationary=SB0[b][:, h, :],
                           moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))

    # ================= dot products per (K head, request), replicated, expanded to the V heads
    PR = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.sbuf)
    for i, (kind, s, t) in enumerate(PAIRS):
        a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
        a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
        nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=pool)
    pdt = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * B)), stationary=ones, moving=PR.reshape((D, NPR * Kp * B)))
    DT = nl.ndarray((D, NPR, Hp, B), dtype=f32, buffer=nl.sbuf)
    for kh in range(Kp):
        nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                         src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)

    # k rows (independent of u): k = hi + lo (two bf16), KZ columns, one bf16 transpose per (request, row tile)
    KH = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=KH, src=KN, engine=pool)
    KL = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=KL, data1=KN, data2=KH, op=nl.subtract, engine=pool)
    for t in range(L):
        for kh in range(Kp):
            qd = t * Kp + kh
            c = QUAD * (qd % 4)
            for j, src in enumerate((KH, KH, KL, KL)):
                nisa.tensor_copy(dst=KZ[:, :, qd // 4, c + j], src=src[:, kh, :, t], engine=pool)

    def nrows(ti):
        return QUAD * (min(4, NQ - 4 * ti) - 1) + SPLIT

    KR = []
    for b in range(B):
        kr_b = []
        for ti in range(NTK):
            nr = nrows(ti)
            pk = nl.ndarray((nr, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pk, data=KZ[:, b, ti, 0:nr], engine=tens)
            kr = nl.ndarray((nr, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kr, src=pk, engine=act)
            kr_b.append(kr)
        KR.append(kr_b)

    # ================= u, o for every (head, request, token): [v, h, b] vector algebra
    U = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    O = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)

    def vt(dst, x, y, op):
        nisa.tensor_tensor(dst=dst, data1=x, data2=y, op=op, engine=vec)

    def new3():
        return nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

    A = []  # A_t
    DEC = {}  # D(t, s), s < t
    for t in range(L):
        at = AG[:, :, :, t]
        if t == 0:
            A.append(at)
        else:
            x = new3()
            vt(x, A[t - 1], at, nl.multiply)
            A.append(x)
            for s in range(t):
                if s == t - 1:
                    DEC[(t, s)] = at
                else:
                    y = new3()
                    vt(y, DEC[(t - 1, s)], at, nl.multiply)
                    DEC[(t, s)] = y
    for t in range(L):
        w = new3()
        vt(w, A[t], PP[:, :, :, 2 * t], nl.multiply)  # A_t S0^T k_t
        for s in range(t):
            c = new3()
            vt(c, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
            cu = new3()
            vt(cu, c, U[:, :, :, s], nl.multiply)
            w2 = new3()
            vt(w2, w, cu, nl.add)
            w = w2
        vmw = new3()
        vt(vmw, Y[:, 2 * Kp:2 * Kp + Hp, :, t], w, nl.subtract)  # v_t - (..)
        vt(U[:, :, :, t], vmw, BETA[:, :, :, t], nl.multiply)
        # u = hi + lo columns for the outer products (GpSimd, off the VectorE path)
        uh = nl.ndarray((D, Hp, B), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=uh, src=U[:, :, :, t], engine=pool)
        ul = nl.ndarray((D, Hp, B), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ul, data1=U[:, :, :, t], data2=uh, op=nl.subtract, engine=pool)
        for kh in range(Kp):
            qd = t * Kp + kh
            c = QUAD * (qd % 4)
            for r in range(rep):
                for j, src in enumerate((uh, ul, uh, ul)):
                    nisa.tensor_copy(dst=UZ[:, :, r, qd // 4, c + j], src=src[:, kh * rep + r, :], engine=pool)
    for t in range(L):
        o = new3()
        vt(o, A[t], PP[:, :, :, 2 * t + 1], nl.multiply)  # A_t S0^T q_t
        for s in range(t):
            c2 = new3()
            vt(c2, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
            cu2 = new3()
            vt(cu2, c2, U[:, :, :, s], nl.multiply)
            o2 = new3()
            vt(o2, o, cu2, nl.add)
            o = o2
        qu = new3()
        vt(qu, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
        vt(O[:, :, :, t], o, qu, nl.add)

    # ================= gated RMSNorm (o rounded to bf16 first, as torch) -> yh, token-major
    Ob = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Ob, src=O, engine=pool)
    osq = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=osq, op=nl.square, data=Ob)
    pms = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pms.reshape((D, Hp * N)), stationary=ones, moving=osq.reshape((D, Hp * N)))
    mse = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                       engine=vec)
    rs = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
    y1 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=pool)
    y2 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=pool)
    yb = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=yb, data1=y2, data2=SG, op=nl.multiply, engine=pool)
    pyo = nl.ndarray((N, Hp, D), dtype=bf16, buffer=nl.psum)
    for h in range(Hp):
        nisa.nc_transpose(dst=pyo[:, h, :], data=yb[:, h].reshape((D, N)), engine=tens)
    yo = nl.ndarray((N, Hp, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=yo, src=pyo, engine=act)
    nisa.dma_copy(dst=yh.ap(pattern=[[VD, N], [D, Hp], [1, D]], offset=h0 * D), src=yo, dge_mode=st)

    # ================= u rows on partition 32 qd: fp32 transposes per (request, row tile, head of the group)
    UR = []
    for b in range(B):
        ur_b = []
        for ti in range(NTK):
            nr = nrows(ti)
            pu = nl.ndarray((nr, rep, D), dtype=bf16, buffer=nl.psum)
            for r in range(rep):
                nisa.nc_transpose(dst=pu[:, r, :], data=UZ[:, b, r, ti, 0:nr], engine=tens)
            ur = nl.ndarray((nr, rep, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ur, src=pu, engine=act)
            ur_b.append(ur)
        UR.append(ur_b)

    # ================= S_t = a_t S_{t-1} + k_t u_t^T, stored per (request, token)
    for b in range(B):
        sprev = SB0[b]
        for t in range(L):
            sn = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
            for kh in range(Kp):
                qd = t * Kp + kh
                ti, p = qd // 4, QUAD * (qd % 4)
                po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KR[b][ti][p:p + SPLIT, :],
                               moving=UR[b][ti][p:p + SPLIT, :, :].reshape((SPLIT, rep * D)))
                for r in range(rep):
                    h = kh * rep + r
                    nisa.scalar_tensor_tensor(dst=sn[:, h, :], data=sprev[:, h, :], op0=nl.multiply,
                                              operand0=AG[:, h, b, t:t + 1], op1=nl.add, operand1=po[:, r, :])
            if in_place:
                nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D,
                                              scalar_offset=offs_w[b * L + t], indirect_dim=0),
                              src=sn, **wq(b * L + t))
            else:
                nisa.dma_copy(dst=new_ssm.ap(pattern=[[D, D], [D * D, Hp], [1, D]],
                                             offset=((b * L + t) * HV + h0) * D * D), src=sn, dge_mode=st)
            sprev = sn

    if conv_ip:
        return yh
    if in_place:
        return yh, new_conv
    return yh, new_conv, new_ssm
