"""GDN prefill (varlen) as ONE NKI kernel per layer, from the in-projection output to the out_proj input: causal conv
+ SiLU, l2norm, gating, the chunkwise gated delta rule (WY / UT form, chunk 128, state in SBUF across chunks,
decay-free inverse by Schur doubling on TensorE), per-segment state load / store by slot, and the sigmoid-gated
RMSNorm (``gdn.gdn_prefill_varlen(impl="nki_wy")``; plan 40). Plain function: the caller applies ``nki.jit`` and
launches it on the LNC2 grid ([2]); program p owns K heads [p KP, (p + 1) KP) and their V heads [p VP, (p + 1) VP)
(TP4: 2 K / 6 V heads per program, TP8: 1 / 3).

The kernel works on NC = T / 128 + NS - 1 chunks in which every segment starts a chunk (a segment's last chunk and
the trailing chunks are padded). Two input layouts, chosen by slots' width:
  aligned (slots [1, 2 NC], Tp = NC 128): yT's columns are the chunk-aligned tokens; yh rows are the aligned rows
          (NS = 1: the packed layout itself).
  packed  (slots [1, 3 NC], Tp = PACK_LP + T + 128): yT's columns are PACK_LP zero columns, the T packed tokens and
          128 zero columns; each chunk's [3 conv taps | 128 tokens] are read at a dynamic column offset
          (slots[0, 2 NC + c]) and its output rows are scattered to their packed rows (orow), so no row gathers run
          outside.

``gdn_prefill_wy_packed(yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows)`` -> yh [T_out, HV 128]
bf16 (T_out = NC 128 aligned, T packed); the ssm states go straight into ssm_rows (consumed-pools contract, as
gdn_decode_fused_tkg).

    yT       [Cin, Tp] bf16      channel-major in-projection output, rows
                                 q (HK 128) | k (HK 128) | v (HV 128) | z (HV 128) | b (HV) | a (HV)
    pre      [C3, NC, 3] bf16    aligned: the 3 raw conv inputs before each chunk's first token (a segment start: its
                                 slot's conv state; else the previous chunk's last 3 tokens). packed: f_c x the
                                 chunk's slot conv state (the kernel reads the other chunks' taps from yT).
                                 C3 = (2 HK + HV) 128
    vmask    [VP NC, 128] fp32   row c VP + h: 1 for chunk c's valid token rows (padding: g = beta = 0, an exact
                                 identity on the state); VP = HV / 2
    cf       [128, 2, NC] fp32   replicated rows: [:, 0, c] = f_c = 1 if chunk c starts a segment, [:, 1, c] = 1 - f_c
    gaux     [2, VP NC, 2] fp32  [p, c VP + h]: (dt_bias, -exp(A_log)) of V head p VP + h
    wconv    [128, C3 / 128, 4] fp32   conv taps channel-major: wconv[d, i, j] = conv[128 i + d, j]
    nw       [128, 1] fp32       RMSNorm weight (dv on partitions)
    masks    [128, NMASK, 128] fp32    host constants (``wy_masks``): I, strict lower, the D^T exponent mask,
                                 ones, and the 7 Schur level masks I - OffT_bs
    slots    [1, 2|3 NC] int32   [0, c] = chunk c's load slot (its segment's slot), [0, NC + c] = its store slot
                                 (its segment's slot at the segment's last chunk, else scratch slot 0), clamped;
                                 [0, 2 NC + c] (packed) = yT column of the chunk's first conv tap (PACK_LP + its
                                 first token - 3)
    orow     [128, NC] int32     (packed) [t, c] = the yh row of chunk c's row t: a valid row its packed token, the
                                 k-th padding row the unused row (total + k) while there are any, else T (skipped)
    ssm_rows [S, HV 128 128] fp32 the ssm pool [S, HV, 128 (k), 128 (v)] viewed 2-D (read, then written)

Math per (V head, chunk) with G = cumsum(g) inside the chunk, D[i, j] = exp(G_i - G_j) (i >= j), L = diag(beta)
strict(K K^T) (decay-free: K K^T is shared by the V heads of a K head), Ninv = (I + L)^-1, B = Ninv^T:
    (I + diag(beta) strict(K K^T o D))^-1 = D o Ninv          (similarity by diag(e^G))
    S_in  = (1 - f) S_prev + f S_slot                         (segment start: the slot's state)
    vn    = (D^T o B)^T (beta v - beta e^G o (K S_in))       (= the WY form's u - w S)
    o     = (q o e^G) S_in + (QK^T o D) vn
    S_out = e^{G_last} S_in + (k o e^{G_last - G})^T vn       (stored at the chunk's store slot)
Ninv^T by Schur doubling with the identity folded into the stationary: P = (L + I)^T B, IY = P o (I - OffT_bs)
(= I - Y: P's diagonal is 1 and B is zero on OffT_bs), B <- B IY, Inv <- IY^T Inv (Inv = B^T), bs = 1 .. 64.
Matmul operands bf16 (as nkilib gdn_cte), PSUM / state / decays fp32. Conv in fp32 in torch's tap order, SiLU,
one bf16 rounding; l2norm fp32 sums of bf16 squares (q scale folded); o rounded to bf16 before the norm.
"""

import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import oob_mode
from nkilib.core.utils.kernel_assert import kernel_assert

D = 128  # head dims k = v = 128, the chunk length and the partition count
KC = 4  # conv taps
EPS = 1e-6  # l2norm and RMSNorm eps
NK = 5  # gate kinds (row layout / token-major columns)
PACK_LP = 128  # packed yT: zero columns before the tokens (the first chunk's conv taps; 128 keeps the GEMM's N a
PACK_PAD = PACK_LP + 128  # multiple of 128); columns = PACK_LP + tokens + 128 (the last chunk's tail)
FB = 4  # chunks per front block (conv / l2norm instruction width 512)
LEVELS = (1, 2, 4, 8, 16, 32, 64)  # Schur block sizes
M_I, M_STRICT, M_NEGL, M_ONES, M_LVL = 0, 1, 2, 3, 4  # mask planes (M_LVL + level)
NMASK = M_LVL + len(LEVELS)
NEG = -1.0e30  # D^T exponent mask (exp -> 0)
PIPE_DEPTH = 1  # chunks whose prep runs during a chain
PREP_PER_STEP = 2  # prep stages per chain step


def wy_masks_np():
    """The kernel's constant mask pack [128, NMASK, 128] fp32 (numpy; passed as an input)."""
    import numpy as np

    r = np.arange(D)[:, None]
    c = np.arange(D)[None, :]
    m = np.zeros((NMASK, D, D), dtype=np.float32)
    m[M_I] = r == c
    m[M_STRICT] = r > c  # L[i, j], i on partitions
    m[M_NEGL] = np.where(c >= r, 0.0, NEG)  # D^T[j, i], j on partitions: keep i >= j
    m[M_ONES] = 1.0
    for li, bs in enumerate(LEVELS):
        offt = ((r // (2 * bs)) == (c // (2 * bs))) & ((r % (2 * bs)) < bs) & ((c % (2 * bs)) >= bs)
        m[M_LVL + li] = (r == c).astype(np.float32) - offt.astype(np.float32)
    return np.ascontiguousarray(m.transpose(1, 0, 2))


def _interleave_steps(chain, preps, per_step):
    """Run generator `chain` to the end; after each of its steps advance every live prep generator `per_step` stages
    (oldest first). The emission order is every engine's program order."""
    def adv(i):
        for _ in range(per_step):
            if preps[i] is None:
                return
            try:
                next(preps[i])
            except StopIteration:
                preps[i] = None

    going = True
    while going:
        try:
            next(chain)
        except StopIteration:
            going = False
        for i in range(len(preps)):
            adv(i)


def gdn_prefill_wy_packed(yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows):
    Cin, Tp = yT.shape
    C3, NC, _three = pre.shape
    NS, SW = ssm_rows.shape
    CT = C3 // D
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    VP = gaux.shape[1] // NC
    HV = VP * nprog
    HK = (C3 - HV * D) // (2 * D)
    Tc = NC * D
    packed = slots.shape[1] == 3 * NC  # packed mode: yT columns = PACK_LP + packed tokens + 128; else aligned
    T_out = Tp - PACK_PAD if packed else Tc
    kernel_assert(HK > 0 and HV % HK == 0 and C3 == (2 * HK + HV) * D and Cin == C3 + HV * D + 2 * HV,
                  f"gdn_prefill_wy_packed: Cin={Cin} C3={C3} HV={HV}")
    kernel_assert(tuple(gaux.shape) == (nprog, VP * NC, 2) and tuple(vmask.shape) == (VP * NC, D)
                  and tuple(cf.shape) == (D, 2, NC) and tuple(slots.shape) in ((1, 2 * NC), (1, 3 * NC))
                  and (packed or Tp == Tc)
                  and tuple(orow.shape) == (D, NC) and SW == HV * D * D and tuple(wconv.shape) == (D, CT, KC)
                  and tuple(masks.shape) == (D, NMASK, D) and tuple(nw.shape) == (D, 1)
                  and (not packed or T_out >= D),
                  f"gdn_prefill_wy_packed shapes: yT {tuple(yT.shape)} pre {tuple(pre.shape)} "
                  f"ssm {tuple(ssm_rows.shape)}")
    kernel_assert(HK % nprog == 0, f"gdn_prefill_wy_packed: {HK} K heads over {nprog} programs")
    R = HV // HK
    KP = HK // nprog
    k0, h0 = pid * KP, pid * VP
    NP = VP * NC  # (chunk, head) rows of the gate layout: row c VP + h
    kernel_assert(NP <= D, f"gdn_prefill_wy_packed: {VP} heads x {NC} chunks exceed 128 gate rows")
    VD = HV * D
    off_v, off_z = 2 * HK * D, C3
    off_b = C3 + VD  # b rows, then a rows (off_b + HV)
    NTL = 2 * KP + VP  # conv channel tiles of this program: q (KP) | k (KP) | v (VP)
    tile_rows = [(k0 + i) * D for i in range(KP)] + [(HK + k0 + i) * D for i in range(KP)] + \
                [off_v + (h0 + i) * D for i in range(VP)]
    tile_idx = [r // D for r in tile_rows]  # wconv tile index
    tile_groups = [(0, KP), (KP, KP), (2 * KP, VP)]  # (first tile, count): runs of contiguous yT rows

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp = nisa.engine.sync
    hw = nisa.dge_mode.hwdge
    st = nisa.dge_mode.none

    yh = nl.ndarray((T_out, VD), dtype=bf16, buffer=nl.shared_hbm)

    # ================= slot / column offsets (GpSimd: VectorE is the busiest engine), then constants and tables
    sl_sb = nl.ndarray((1, slots.shape[1]), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots, dge_mode=hw, engine=sp)
    offs_l, offs_s, offs_t = [], [], []
    for c in range(NC):
        for lst, j in ((offs_t, 2 * NC + c), (offs_l, c), (offs_s, NC + c)):
            if lst is offs_t and not packed:
                continue
            o_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_, src=sl_sb[0:1, j:j + 1], engine=pool)
            lst.append(o_)
    MK = nl.ndarray((D, NMASK, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=MK, src=masks, dge_mode=st)
    Ib = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Ib, src=MK[:, M_I, :], engine=vec)
    onesb = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=onesb, src=MK[:, M_ONES, :], engine=vec)
    strictb = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=strictb, src=MK[:, M_STRICT, :], engine=vec)
    MLb = nl.ndarray((D, len(LEVELS), D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=MLb, src=MK[:, M_LVL:M_LVL + len(LEVELS), :], engine=pool)
    I32 = MK[:, M_I, :]
    NEGL = MK[:, M_NEGL, :]
    WC = nl.ndarray((D, CT, KC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=WC, src=wconv, dge_mode=st)
    NW = nl.ndarray((D, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=NW, src=nw, dge_mode=st)
    CF = nl.ndarray((D, 2, NC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=CF, src=cf, dge_mode=st)
    if packed:  # each chunk row's output row (orow)
        ORW = nl.ndarray((D, NC), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ORW, src=orow, dge_mode=st)

    def ycols(row0, nrow_tiles, c, ncol, col_shift):
        """Packed mode: yT rows [row0, row0 + 128 nrow_tiles) as [128, nrow_tiles, ncol] from column
        offs_t[c] + col_shift (offs_t[c] = PACK_LP + the chunk's first token - 3: its first conv tap)."""
        return yT.ap(pattern=[[Tp, D], [D * Tp, nrow_tiles], [1, ncol]], offset=row0 * Tp + col_shift,
                     scalar_offset=offs_t[c], indirect_dim=1)

    # ================= gates, row layout [(chunk, head), token]: g, G = cumsum, beta, beta e^G, e^{G_last - G}
    ABR = nl.ndarray((NP, 2, D), dtype=bf16, buffer=nl.sbuf)  # [b | a] rows of chunk c's V heads at c VP + h
    for c in range(NC):
        pat = [[Tp, VP], [HV * Tp, 2], [1, D]]
        if packed:
            nisa.dma_copy(dst=ABR[c * VP:(c + 1) * VP], src=yT.ap(pattern=pat, offset=(off_b + h0) * Tp + KC - 1,
                                                                  scalar_offset=offs_t[c], indirect_dim=1),
                          dge_mode=hw, engine=sp)
        else:
            nisa.dma_copy(dst=ABR[c * VP:(c + 1) * VP], src=yT.ap(pattern=pat, offset=(off_b + h0) * Tp + c * D),
                          dge_mode=st)
    BR, AR = ABR[:, 0, :], ABR[:, 1, :]
    VM = nl.ndarray((NP, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=VM, src=vmask, dge_mode=st)
    GX = nl.ndarray((NP, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=GX, src=gaux.ap(pattern=[[2, NP], [1, 2]], offset=pid * NP * 2), dge_mode=st)
    spl = nl.ndarray((NP, D), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=spl, op=nl.softplus, data=AR, bias=GX[:, 0:1])
    gg = nl.ndarray((NP, D), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gg, data=spl, op0=nl.multiply, operand0=GX[:, 1:2], op1=nl.multiply, operand1=VM)
    RW = nl.ndarray((NP, NK, D), dtype=f32, buffer=nl.sbuf)  # [G | beta | beta e^G | e^{G_last - G} | e^G]
    nisa.tensor_scalar_cumulative(dst=RW[:, 0, :], src=gg, op0=nl.multiply, op1=nl.add, imm0=1.0)
    sgb = nl.ndarray((NP, D), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sgb, op=nl.sigmoid, data=BR)
    nisa.tensor_tensor(dst=RW[:, 1, :], data1=sgb, data2=VM, op=nl.multiply, engine=vec)
    nisa.activation(dst=RW[:, 4, :], op=nl.exp, data=RW[:, 0, :])
    nisa.tensor_tensor(dst=RW[:, 2, :], data1=RW[:, 1, :], data2=RW[:, 4, :], op=nl.multiply, engine=vec)
    nisa.activation(dst=RW[:, 3, :], op=nl.exp, data=RW[:, 0, :], scale=-1.0, bias=RW[:, 0, D - 1:D])
    # token-major columns TM[t, kind, c VP + h] (exact fp32 transposes; a K head's V heads contiguous)
    TM = nl.ndarray((D, NK, NP), dtype=f32, buffer=nl.sbuf)
    for i in range(NK):
        ptm = nl.ndarray((D, NP), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ptm, data=RW[:, i, :], engine=tens)
        nisa.tensor_copy(dst=TM[:, i, :], src=ptm, engine=vec)
    # e^{G_last} of every (chunk, head) on every partition: row 127 of TM's G broadcast by an exact selector matmul
    pgl = nl.ndarray((D, NP), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pgl, stationary=I32[:, D - 1:D].broadcast(1, D), moving=TM[:, 0, :])
    EGL = nl.ndarray((D, NP), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=EGL, op=nl.exp, data=pgl)

    def col(kind, h, c):
        j = c * VP + h
        return TM[:, kind, j:j + 1]

    def gcol(t, kh, c):
        """[D, R, D]: the K head's R per-token (partition) columns of t ([D, NP]) broadcast along the free dim."""
        j = c * VP + kh * R
        return t[:, j:j + R].expand_dim(2).broadcast(2, D)

    # ================= front: conv + SiLU per block of FB chunks; l2norm of q / k; outputs channel-major
    QK = [nl.ndarray((D, NC, 2, D), dtype=bf16, buffer=nl.sbuf) for _ in range(KP)]  # [q (x scale) | k], l2-normed
    YV = [nl.ndarray((D, NC, D), dtype=bf16, buffer=nl.sbuf) for _ in range(VP)]
    nblk = (NC + FB - 1) // FB

    def front(b):
        """Chunks [FB b, FB b + nb): conv taps (ScalarE tap 0, VectorE taps 1-3), then every tile's SiLU, then the
        q / k l2norms: ScalarE ops grouped by activation table (copy | silu | square)."""
        c0 = b * FB
        nb = min(FB, NC - c0)
        accs = []
        if packed:
            # [taps | tokens] of each chunk for a run of contiguous tiles (q | k | v): one dynamic-offset DMA each;
            # a segment start's taps are its conv state: taps (1 - f) + pre, pre = f x the slot's conv state
            XB = nl.ndarray((D, NTL, FB, D + KC - 1), dtype=bf16, buffer=nl.sbuf)
            CS = nl.ndarray((D, NTL, FB * (KC - 1)), dtype=bf16, buffer=nl.sbuf)
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=CS[:, g0:g0 + gn, 0:nb * (KC - 1)],
                              src=pre.ap(pattern=[[NC * (KC - 1), D], [D * NC * (KC - 1), gn], [1, nb * (KC - 1)]],
                                         offset=tile_rows[g0] * NC * (KC - 1) + c0 * (KC - 1)), dge_mode=st)
            for i in range(nb):
                for g0, gn in tile_groups:
                    nisa.dma_copy(dst=XB[:, g0:g0 + gn, i, :], src=ycols(tile_rows[g0], gn, c0 + i, D + KC - 1, 0),
                                  dge_mode=hw, engine=sp)
                nisa.scalar_tensor_tensor(dst=XB[:, :, i, 0:KC - 1], data=XB[:, :, i, 0:KC - 1], op0=nl.multiply,
                                          operand0=CF[:, 1, c0 + i:c0 + i + 1], op1=nl.add,
                                          operand1=CS[:, :, i * (KC - 1):(i + 1) * (KC - 1)])
        for l in range(NTL):
            r0 = tile_rows[l]
            if packed:
                X = XB[:, l]
            else:
                X = nl.ndarray((D, FB, D + KC - 1), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=X[:, 0:nb, KC - 1:D + KC - 1],
                              src=yT.ap(pattern=[[Tc, D], [D, nb], [1, D]], offset=r0 * Tc + c0 * D), dge_mode=st)
                nisa.dma_copy(dst=X[:, 0:nb, 0:KC - 1],
                              src=pre.ap(pattern=[[NC * (KC - 1), D], [KC - 1, nb], [1, KC - 1]],
                                         offset=r0 * NC * (KC - 1) + c0 * (KC - 1)), dge_mode=st)
            ti = tile_idx[l]
            acc = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=acc[:, 0:nb, :], op=nl.copy, data=X[:, 0:nb, 0:D], scale=WC[:, ti, 0:1])
            for j in range(1, KC):
                acc2 = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=acc2[:, 0:nb, :], data=X[:, 0:nb, j:j + D], op0=nl.multiply,
                                          operand0=WC[:, ti, j:j + 1], op1=nl.add, operand1=acc[:, 0:nb, :])
                acc = acc2
            accs.append(acc)
            if l % 2 == 1:
                yield
        ys = []
        for l in range(NTL):
            if l >= 2 * KP:
                nisa.activation(dst=YV[l - 2 * KP][:, c0:c0 + nb, :], op=nl.silu, data=accs[l][:, 0:nb, :])
            else:
                y = nl.ndarray((D, FB, D), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=y[:, 0:nb, :], op=nl.silu, data=accs[l][:, 0:nb, :])
                ys.append(y)
        yield
        for l in range(2 * KP):
            y = ys[l]
            sq = nl.ndarray((D, FB, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=sq[:, 0:nb, :], op=nl.square, data=y[:, 0:nb, :])
            # sums of squares token-on-partition (N = 1 matmuls), rsqrt on 128 lanes x nb, exact broadcast back
            pst = nl.ndarray((D, FB), dtype=f32, buffer=nl.psum)
            for i in range(nb):
                nisa.nc_matmul(dst=pst[:, i:i + 1], stationary=sq[:, i, :], moving=onesb[:, 0:1])
            sst = nl.ndarray((D, FB), dtype=f32, buffer=nl.sbuf)
            if l < KP:  # q: rsqrt(D (ss + eps)) = scale rsqrt(ss + eps)
                nisa.tensor_scalar(dst=sst[:, 0:nb], data=pst[:, 0:nb], op0=nl.add, operand0=EPS,
                                   op1=nl.multiply, operand1=float(D), engine=vec)
            else:
                nisa.tensor_scalar(dst=sst[:, 0:nb], data=pst[:, 0:nb], op0=nl.add, operand0=EPS, engine=vec)
            rnt = nl.ndarray((D, FB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rnt[:, 0:nb], data=sst[:, 0:nb], op0=nl.rsqrt, operand0=0.0, engine=pool)
            prn = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.psum)
            for i in range(nb):
                nisa.nc_matmul(dst=prn[:, i, :], stationary=rnt[:, i:i + 1].broadcast(1, D), moving=I32)
            nisa.tensor_tensor(dst=QK[l % KP][:, c0:c0 + nb, l // KP, :], data1=y[:, 0:nb, :], data2=prn[:, 0:nb, :],
                               op=nl.multiply, engine=vec)
            yield

    # ================= per-chunk state-independent work (one generator per chunk; one yield per stage)
    sdt = ssm_rows.dtype

    def prep(c, P):
        # loads: the chunk's segment-slot states (in ssm_rows.dtype: fp32 or bf16 -> cast+scaled to fp32) and z
        SL = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
        nisa.dma_copy(dst=SL, src=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                              scalar_offset=offs_l[c], indirect_dim=0),
                      dge_mode=hw, engine=sp)
        fsl = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=fsl, op=nl.copy, data=SL, scale=CF[:, 0, c:c + 1])
        P["fsl"] = fsl
        zc = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        if packed:
            nisa.dma_copy(dst=zc, src=ycols(off_z + h0 * D, VP, c, D, KC - 1), dge_mode=hw, engine=sp)
        else:
            nisa.dma_copy(dst=zc, src=yT.ap(pattern=[[Tc, D], [D * Tc, VP], [1, D]],
                                             offset=(off_z + h0 * D) * Tc + c * D), dge_mode=st)
        sz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sz, op=nl.sigmoid, data=zc)
        wz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)  # norm_w sigmoid(z), channel-major
        nisa.activation(dst=wz, op=nl.copy, data=sz, scale=NW[:, 0:1])
        P["wz"] = wz
        # decays of every head: G_i row-broadcast (exact selector matmuls), D^T[j, i] = exp(G_i - G_j), i >= j
        # (one exp for the chunk: ScalarE switches activation tables between exp and the copies)
        ld = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            pg = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pg[:, r, :], stationary=col(0, kh * R + r, c).broadcast(1, D), moving=I32)
            for r in range(R):
                h = kh * R + r
                nisa.scalar_tensor_tensor(dst=ld[:, h, :], data=pg[:, r, :], op0=nl.subtract, operand0=col(0, h, c),
                                          op1=nl.add, operand1=NEGL)
        DTA = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=DTA, op=nl.exp, data=ld)
        yield
        for kh in range(KP):
            hs = [kh * R + r for r in range(R)]
            kn_c = QK[kh][:, c, 1, :]
            DT = DTA[:, kh * R:(kh + 1) * R, :]
            # Gram matrices (one matmul): KQ^T[s, t] = k_s . q_t, KK^T (bf16 operands)
            pqk = nl.ndarray((D, 2, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pqk, stationary=kn_c, moving=QK[kh][:, c, :, :])
            LsI = []
            for r, h in enumerate(hs):
                ls = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ls, data=pqk[:, 1, :], op0=nl.multiply, operand0=col(1, h, c),
                                          op1=nl.multiply, operand1=strictb)
                lsi = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=lsi, data1=ls, data2=Ib, op=nl.add, engine=pool)
                LsI.append(lsi)
            QKD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)  # (QK^T o D)^T
            nisa.tensor_tensor(dst=QKD, data1=pqk[:, 0, :].expand_dim(1).broadcast(1, R), data2=DT,
                               op=nl.multiply, engine=vec)
            P[("QKD", kh)] = QKD
            yield
            # token-major v (x beta) and k (x e^{G_last - G}): bf16 TensorE transposes, scaled on the evacuation
            pv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r, h in enumerate(hs):
                nisa.nc_transpose(dst=pv[:, r, :], data=YV[h][:, c, :], engine=tens)
            pk = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pk, data=kn_c, engine=tens)
            BV = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            KD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                nisa.activation(dst=BV[:, r, :], op=nl.copy, data=pv[:, r, :], scale=col(1, h, c))
                nisa.activation(dst=KD[:, r, :], op=nl.copy, data=pk, scale=col(3, h, c))
            P[("BV", kh)], P[("KD", kh)] = BV, KD
            yield
            # Schur doubling, level-major over the group's heads
            Bm = [Ib] * R
            Inv = None
            for li, bs in enumerate(LEVELS):
                pp = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                for r in range(R):
                    nisa.nc_matmul(dst=pp[:, r, :], stationary=LsI[r], moving=Bm[r])
                IY = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=IY, data1=pp, data2=MLb[:, li, :].expand_dim(1).broadcast(1, R),
                                   op=nl.multiply, engine=vec)
                if bs == 1:
                    pin = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pin[:, r, :], stationary=IY[:, r, :], moving=Ib)
                    Inv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.activation(dst=Inv, op=nl.copy, data=pin)
                    Bm = [IY[:, r, :] for r in range(R)]
                elif bs < LEVELS[-1]:
                    pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv[:, r, :], moving=IY[:, r, :])
                    pin = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pin[:, r, :], stationary=IY[:, r, :], moving=Inv[:, r, :])
                    Bn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.activation(dst=Bn, op=nl.copy, data=pb)
                    Inv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    if li % 2 == 0:
                        nisa.tensor_copy(dst=Inv, src=pin, engine=vec)
                    else:
                        nisa.activation(dst=Inv, op=nl.copy, data=pin)
                    Bm = [Bn[:, r, :] for r in range(R)]
                else:
                    pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv[:, r, :], moving=IY[:, r, :])
                    BT = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)  # D^T o Ninv^T
                    nisa.tensor_tensor(dst=BT, data1=pb, data2=DT, op=nl.multiply, engine=vec)
                    P[("BT", kh)] = BT
                yield

    # ================= the serial chain of chunk c (one yield per dependent step)
    state = {}
    S0 = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=S0, value=0.0, engine=pool)
    state["S"] = S0

    def chain(c, P):
        Sp = state["S"]
        Se = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)  # S_in = (1 - f) S_prev + f S_slot
        nisa.scalar_tensor_tensor(dst=Se, data=Sp, op0=nl.multiply, operand0=CF[:, 1, c:c + 1], op1=nl.add,
                                  operand1=P["fsl"])
        So = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=So, op=nl.copy, data=Se)
        yield
        pks, pqs = [], []
        for kh in range(KP):  # K S_in, q S_in of the K head's R V heads: one matmul each (shared stationary)
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=a, stationary=QK[kh][:, c, 1, :], moving=So[:, kh * R:(kh + 1) * R, :])
            nisa.nc_matmul(dst=b, stationary=QK[kh][:, c, 0, :], moving=So[:, kh * R:(kh + 1) * R, :])
            pks.append(a)
            pqs.append(b)
        # e^{G_last} S_in (VectorE, a K head's V heads per instruction)
        SeE = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=SeE[:, kh * R:(kh + 1) * R, :], data1=Se[:, kh * R:(kh + 1) * R, :],
                               data2=gcol(EGL, kh, c), op=nl.multiply, engine=vec)
        yield
        BVEC, QS = [], []
        for kh in range(KP):
            bk = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)  # beta e^G o (K S_in)
            nisa.tensor_tensor(dst=bk, data1=pks[kh], data2=gcol(TM[:, 2, :], kh, c), op=nl.multiply, engine=vec)
            bv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bv, data1=P[("BV", kh)], data2=bk, op=nl.subtract, engine=vec)
            BVEC.append(bv)
            qs = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)  # e^G o (q S_in)
            for r in range(R):
                nisa.activation(dst=qs[:, r, :], op=nl.copy, data=pqs[kh][:, r, :], scale=col(4, kh * R + r, c))
            QS.append(qs)
        yield
        pvn = []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("BT", kh)][:, r, :], moving=BVEC[kh][:, r, :])
            pvn.append(a)
        yield
        VN = []
        for kh in range(KP):
            vn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=vn, op=nl.copy, data=pvn[kh])
            VN.append(vn)
        yield
        po, pS = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("QKD", kh)][:, r, :], moving=VN[kh][:, r, :])
                nisa.nc_matmul(dst=b[:, r, :], stationary=P[("KD", kh)][:, r, :], moving=VN[kh][:, r, :])
            po.append(a)
            pS.append(b)
        yield
        Sn = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        OB = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=Sn[:, kh * R:(kh + 1) * R, :], data1=SeE[:, kh * R:(kh + 1) * R, :],
                               data2=pS[kh], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=OB[:, kh * R:(kh + 1) * R, :], data1=QS[kh], data2=po[kh], op=nl.add,
                               engine=vec)
        if sdt != f32:
            S_out = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=S_out, src=Sn, engine=vec)
            s_src = S_out
        else:
            s_src = Sn
        nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                      scalar_offset=offs_s[c], indirect_dim=0),
                      src=s_src, dge_mode=hw, engine=sp)
        state["S"] = Sn
        yield
        # gated RMSNorm (token-major): y = o rsqrt(mean(o^2) + eps) (norm_w sigmoid(z))
        ss = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        for h in range(VP):
            junk = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation_reduce(dst=junk, op=nl.square, data=OB[:, h, :], reduce_op=nl.add,
                                   reduce_res=ss[:, h:h + 1])
        mse = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                           engine=vec)
        rs = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        OR = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)  # o rsqrt(mean(o^2) + eps)
        nisa.tensor_tensor(dst=OR, data1=OB, data2=rs.expand_dim(2).broadcast(2, D), op=nl.multiply, engine=vec)
        YO = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            pw = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pw[:, r, :], data=P["wz"][:, kh * R + r, :], engine=tens)
            nisa.tensor_tensor(dst=YO[:, kh * R:(kh + 1) * R, :], data1=OR[:, kh * R:(kh + 1) * R, :], data2=pw,
                               op=nl.multiply, engine=vec)
        if packed:  # rows scattered to their packed rows (SWDGE: vector offsets); row index T_out skipped
            nisa.dma_copy(dst=yh.ap(pattern=[[VD, D], [1, VP * D]], offset=h0 * D, vector_offset=ORW[:, c:c + 1],
                                    indirect_dim=0), src=YO.reshape((D, VP * D)), oob_mode=oob_mode.skip)
        else:
            nisa.dma_copy(dst=yh.ap(pattern=[[VD, D], [D, VP], [1, D]], offset=c * D * VD + h0 * D), src=YO,
                          dge_mode=st)
        yield

    # ================= emission: while chain(c) runs, prep(c + 1 ..) and the next front block advance between its
    # steps (every engine's program order); a front block is finished before a prep needs it
    fgen = {}

    def drain(g):
        for _ in g:
            pass

    def ensure_front(blk):
        if blk not in fgen:
            fgen[blk] = front(blk)
        drain(fgen[blk])

    preps = [dict() for _ in range(NC)]
    gens = {}
    ensure_front(0)
    drain(prep(0, preps[0]))
    for c in range(NC):
        live = []
        for i in range(c + 1, min(NC, c + 1 + PIPE_DEPTH)):
            if i not in gens:
                ensure_front(i // FB)
                gens[i] = prep(i, preps[i])
            live.append(gens[i])
        nxt = c // FB + 1
        if nxt < nblk:
            if nxt not in fgen:
                fgen[nxt] = front(nxt)
            live.append(fgen[nxt])
        _interleave_steps(chain(c, preps[c]), live, PREP_PER_STEP)
        if (c + 1) in gens:
            drain(gens.pop(c + 1))
        preps[c] = None
    return yh
