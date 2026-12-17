"""FP8 x FP8 TensorE double_row routed-expert kernels with fp8-dynamic activations (plan 35; host numerics in
fp8_dynamic.py, wrappers in moe_fp8x8.py). Not served: the bench selects them.

double_row (nisa.nc_matmul perf_mode=double_row; NeuronCore-v3): both operands FP8, shapes [128, 2, F] (stationary
F <= 128, moving F <= 512), k = slot * 128 + partition, so ONE instruction contracts K = 256 at the time a BF16 one
contracts 128: half the weight-streaming PE time. The 2 K rows of an operand must sit a multiple of 16 bytes apart
(BIR verifier; Ergo j292): the weights' rows are 1,280 / 2,560 B apart, the activation tiles are padded to Tp = T
rounded up to 16 columns per K row. Checked locally: the NEFF has one MATMUL per double_row call (K = 256), and the
KLIR instruction carries perf_mode "DoubleRow".

Numerics (fp8_dynamic.py): per token a power-of-two scale A = 2^ceil(log2(fl(amax * fl(1/240)))) from the token's
own activation, computed from the fp32 bits only (`pow2_ceil`, `pow2_recip`: the Vector engine's arithmetic runs in
fp32, so integer adds on bit patterns would round). The block scale folds into the activation before its single
E4M3 rounding, as the w8a16 kernels fold it into their BF16 moving rows: per output block c,
S[c] = pow2_ceil(max_k s[k, c]), xq[c][k] = RNE_e4m3((x / A)[k] * s[k, c] / S[c]) (both factors BF16-exact, their
product exact in fp32), and the PSUM sum is scaled by A * S[c] after the matmul. The weights stay the checkpoint's
bytes.

`moe_active_fp8x8_tkg(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter)` / `..._dr`: the decode trip kernel
`moe_active_fp8_nki.moe_active_fp8_tkg` (same inputs, loop, list positions and weight DMAs) with gate/up in
double_row. x^T's per-token scale is computed once per call (|x| max over H: a free reduce, one PE transpose, a free
reduce; the scale rows reach every partition by a broadcast tile and a second transpose). The `_dr` form also runs
the down projection in double_row: h's per-token scale over the expert's I (the same chain on h^T, per expert), and
the rows stationary (hq [128 i, 2, T] against FP8 [128 i, 2, 128 h] moving tiles) so y comes out [T, 128 h] with
the tokens on partitions and the per-token scale A_h * S_d[hb] is a per-partition operand of the evacuation; its
output is parts [nprog, T, H] (the gate/up-only form keeps parts [nprog, H, T]).

`quant_probe(x, s)`: the kernels' activation-quantization instructions alone (per-row |x| max, the scale chain, the
fold to E4M3), for the startup check that the device's rounding equals `fp8_dynamic`'s bit for bit.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

PMAX = 128  # partitions; the FP8 block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
N_GU_PS = 4  # gate/up accumulators: two (gate, up) pairs, one bank each
N_DN_PS = 2  # down accumulators, one bank each
MAX_T = 64  # rows per call
XS_DOUBLE_T = 32  # T up to which each expert slot has its own folded-row buffers
INV_MAX = 1.0 / 240.0  # fl32(1 / 240): Trainium e4m3's largest finite value is 240
EXP_BITS = 0x7F800000  # exponent field of a non-negative fp32
DR = nisa.matmul_perf_mode.double_row


def pad16(n: int) -> int:
    """Columns per K row of a double_row activation operand (FP8: bytes): a multiple of 16."""
    return (n + 15) // 16 * 16


def pow2_ceil(dst, v, tmp):
    """dst = 2^ceil(log2 v) for fp32 v >= 0 (fp32 tiles, same shape; tmp fp32 scratch): F = bits(v) & 0x7F800000
    (v with its mantissa cleared), dst = F (1 + (v > F)). v = 0 or subnormal gives 0."""
    nisa.tensor_scalar(dst=dst.view(nl.int32), data=v.view(nl.int32), op0=nl.bitwise_and, operand0=EXP_BITS)
    nisa.tensor_tensor(dst=tmp, data1=v, data2=dst, op=nl.greater)
    nisa.scalar_tensor_tensor(dst=dst, data=tmp, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=dst)


def pow2_recip(dst, s):
    """dst = 1 / s for s a power of two (fp32 tiles): bits (254 - (bits(s) >> 23)) << 23; s = 0 gives 2^127."""
    di = dst.view(nl.int32)
    nisa.tensor_scalar(dst=di, data=s.view(nl.int32), op0=nl.right_shift, operand0=23)
    nisa.tensor_scalar(dst=di, data=di, op0=nl.subtract, operand0=254.0, reverse0=True)  # small ints: fp32-exact
    nisa.tensor_scalar(dst=di, data=di, op0=nl.left_shift, operand0=23)


def token_scales(a, ia, amax, tmp):
    """Per-token scale from the token's |activation| max (fp32 [n, 1] tiles): a = 2^ceil(log2(amax * fl(1/240))),
    ia = 1 / a. tmp: fp32 [n, 1] scratch."""
    nisa.tensor_scalar(dst=tmp, data=amax, op0=nl.multiply, operand0=INV_MAX)
    pow2_ceil(a, tmp, ia)  # ia as the compare scratch, overwritten next
    pow2_recip(ia, a)


def block_ratio(r, S, iS, s, tmp, n_k, n_c):
    """Fold factors of one expert's block scales s [P, n_k, n_c] (any float view, the same on every partition):
    S [P, n_c] = pow2_ceil(max_k s), iS = 1 / S, r [P, n_k, n_c] = s / S (exact: s BF16, S a power of two).
    tmp: fp32 [P, n_c] scratch."""
    nisa.tensor_reduce(dst=tmp, op=nl.maximum, data=s.permute((0, 2, 1)), axis=2)
    pow2_ceil(S, tmp, iS)
    pow2_recip(iS, S)
    nisa.tensor_tensor(dst=r, data1=s, data2=iS.expand_dim(1).broadcast(1, n_k), op=nl.multiply)


def bcast_rows(dst_ps, src_col, fill, n):
    """dst_ps [128, n] (PSUM, fp32) = the per-token column src_col [n, 1] (fp32, tokens on partitions) on every
    partition: a [n, 128] tile filled with each row's value, PE-transposed (exact)."""
    nisa.tensor_copy(dst=fill[0:n, :], src=src_col.broadcast(1, PMAX), engine=nisa.engine.vector)
    nisa.nc_transpose(dst=dst_ps, data=fill[0:n, :], engine=nisa.engine.tensor)


def partition_absmax(dst_col, src, ab, m, ps, n_blk, n):
    """dst_col [n, 1] = max over partitions and blocks of |src| per token, src [128, n_blk, n] fp32 (tokens on the
    free axis): |.| (one op), max over blocks (free reduce), PE transpose to [n, 128] (PSUM ps), free reduce.
    ab [128, n_blk, n] / m [128, n] fp32 scratch."""
    nisa.scalar_tensor_tensor(dst=ab, data=src, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=src)
    nisa.tensor_reduce(dst=m, op=nl.maximum, data=ab.permute((0, 2, 1)), axis=2)
    nisa.nc_transpose(dst=ps, data=m, engine=nisa.engine.tensor)
    nisa.tensor_reduce(dst=dst_col, op=nl.maximum, data=ps, axis=1)


def _decode(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter, down_dr=False, dma_only=False):
    H, T = xT.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < T <= MAX_T, f"moe_active_fp8x8_tkg needs 0 < T <= {MAX_T}, got {T}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0, f"needs H % 256 == 0 and I % 128 == 0: {H}, {I}")
    n_ht, n_it = H // PMAX, I // PMAX
    C2 = 2 * n_it
    G = n_ht * C2  # gate/up scales per expert
    D = n_it * n_ht  # down scales per expert
    F = G + D + T  # broadcast row: gate/up scales, down scales, the expert's affinity row
    Tp = pad16(T)
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_down.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_down.shape)}")
    kernel_assert(tuple(w_gu_s.shape) == (EL, G) and tuple(w_down_s.shape) == (EL, D),
                  f"scales must be [E_L, {G}] / [E_L, {D}], got {tuple(w_gu_s.shape)} / {tuple(w_down_s.shape)}")
    kernel_assert(tuple(affT.shape) == (EL, T) and tuple(act.shape) == (EL, 1) and tuple(n_iter.shape) == (1, 1),
                  f"affT / act / n_iter shapes {tuple(affT.shape)} / {tuple(act.shape)} / {tuple(n_iter.shape)}")
    kernel_assert(EL % (2 * nprog) == 0, f"E_L {EL} must be a multiple of 2 x the program count {nprog}")
    kernel_assert(F <= PSUM_FMAX * 4, f"broadcast row {F} too long")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    vec = nisa.engine.vector
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hwdge = nisa.dge_mode.hwdge

    parts = nl.ndarray((nprog, T, H) if down_dr else (nprog, H, T), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((PMAX, n_ht, T), dtype=xT.dtype, buffer=nl.sbuf)
    for ht in range(n_ht):
        nisa.dma_copy(dst=x_sb[:, ht, :], src=xT[ht * PMAX:(ht + 1) * PMAX, 0:T])
    if down_dr:  # y [T, H], the tokens on partitions
        acc = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    else:  # y^T, H blocks on the free axis
        acc = nl.ndarray((PMAX, n_ht, T), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    ps_tr = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2)]  # transposes before the loop
    fill = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)

    # ---- x's per-token scale A (over H), once per call: A, 1/A as [T, 1] columns and as [128, T] rows
    x32 = nl.ndarray((PMAX, n_ht, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x32, src=x_sb, engine=vec)
    xab = nl.ndarray((PMAX, n_ht, T), dtype=f32, buffer=nl.sbuf)
    m_t = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    c_amax = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    c_tmp = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    c_a = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    c_ia = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    partition_absmax(c_amax[0:T, :], x32, xab, m_t, ps_tr[0][0:T, 0:PMAX], n_ht, T)
    token_scales(c_a[0:T, :], c_ia[0:T, :], c_amax[0:T, :], c_tmp[0:T, :])
    a_row = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    bcast_rows(ps_tr[1][:, 0:T], c_a[0:T, :], fill, T)
    nisa.tensor_copy(dst=a_row, src=ps_tr[1][:, 0:T], engine=vec)
    bcast_rows(ps_tr[0][:, 0:T], c_ia[0:T, :], fill, T)
    xa = nl.ndarray((PMAX, n_ht, T), dtype=bf16, buffer=nl.sbuf)  # x / A: exact
    nisa.tensor_tensor(dst=xa, data1=x_sb, data2=ps_tr[0][:, 0:T].expand_dim(1).broadcast(1, n_ht), op=nl.multiply)

    # ---- per expert slot (0, 1): list position, expert id, weights, scales; every buffer allocated before the loop
    pos = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    nisa.memset(dst=pos[0], value=p)
    nisa.memset(dst=pos[1], value=p + nprog)
    eid = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(2)]
    gu_sb = [nl.ndarray((PMAX, n_ht, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, n_it, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    s16 = [nl.ndarray((1, G + D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    s_row = [nl.ndarray((1, F), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sc = [nl.ndarray((PMAX, F), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nx = 2 if T <= XS_DOUBLE_T else 1
    xq = [nl.ndarray((PMAX, C2, n_ht, Tp), dtype=fp8, buffer=nl.sbuf) for _ in range(nx)]  # [c, k, t]
    rg = [nl.ndarray((PMAX, n_ht, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    Sg = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
    iSg = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
    t_c = nl.ndarray((PMAX, n_ht), dtype=f32, buffer=nl.sbuf)
    AS = nl.ndarray((PMAX, C2, T), dtype=f32, buffer=nl.sbuf)  # A[t] S[c]; the up half times the affinity
    t1 = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    hg = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    hu = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    h32 = nl.ndarray((PMAX, n_it, T), dtype=f32, buffer=nl.sbuf)
    if down_dr:
        hq = nl.ndarray((PMAX, n_ht, n_it, Tp), dtype=fp8, buffer=nl.sbuf)  # [hb, it, t]
        rd = nl.ndarray((PMAX, n_it, n_ht), dtype=f32, buffer=nl.sbuf)
        Sd = nl.ndarray((PMAX, n_ht), dtype=f32, buffer=nl.sbuf)
        iSd = nl.ndarray((PMAX, n_ht), dtype=f32, buffer=nl.sbuf)
        hab = nl.ndarray((PMAX, n_it, T), dtype=f32, buffer=nl.sbuf)
        hm = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
        hv = nl.ndarray((PMAX, n_it, T), dtype=f32, buffer=nl.sbuf)
        AhSd = nl.ndarray((PMAX, n_ht), dtype=f32, buffer=nl.sbuf)
        c_h = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(4)]  # amax, tmp, A_h, 1/A_h
    else:
        hs = [nl.ndarray((PMAX, n_it, n_ht, T), dtype=bf16, buffer=nl.sbuf) for _ in range(nx)]
    ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_GU_PS)]
    ps_dn = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_DN_PS)]

    def load(b):
        nisa.dma_copy(dst=eid[b], src=act.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos[b], indirect_dim=0),
                      dge_mode=hwdge, engine=nisa.engine.sync)
        for ht in range(n_ht):
            nisa.dma_copy(dst=gu_sb[b][:, ht, :],
                          src=wg.ap(pattern=[[2 * I, PMAX], [1, 2 * I]], offset=ht * PMAX * 2 * I,
                                    scalar_offset=eid[b], indirect_dim=0),
                          dge_mode=hwdge, engine=queues[ht % 2])
        for it in range(n_it):
            nisa.dma_copy(dst=dn_sb[b][:, it, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=it * PMAX * H, scalar_offset=eid[b],
                                    indirect_dim=0),
                          dge_mode=hwdge, engine=queues[(n_ht + it) % 2])
        nisa.dma_copy(dst=s16[b][:, 0:G], src=w_gu_s.ap(pattern=[[G, 1], [1, G]], offset=0, scalar_offset=eid[b],
                                                        indirect_dim=0),
                      dge_mode=hwdge, engine=nisa.engine.sync)
        nisa.dma_copy(dst=s16[b][:, G:G + D], src=w_down_s.ap(pattern=[[D, 1], [1, D]], offset=0,
                                                              scalar_offset=eid[b], indirect_dim=0),
                      dge_mode=hwdge, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=s_row[b][:, G + D:F], src=affT.ap(pattern=[[T, 1], [1, T]], offset=0, scalar_offset=eid[b],
                                                            indirect_dim=0),
                      dge_mode=hwdge, engine=nisa.engine.sync)

    if dma_only:  # diagnostics: one element of every DMA'd region is read into a live sink (rule D1: a region no
        # instruction reads is a dead store, and neuronx-cc drops its DMA)
        sk = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sk2 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)

    def sink_reads(b):
        nisa.tensor_reduce(dst=sk2[:, 0:1], op=nl.add, data=gu_sb[b][:, :, 2 * I - 1:2 * I], axis=(1, 2))
        nisa.tensor_reduce(dst=sk2[:, 1:2], op=nl.add, data=dn_sb[b][:, :, H - 1:H], axis=(1, 2))
        nisa.tensor_reduce(dst=sk2[0:1, 2:3], op=nl.add, data=s16[b], axis=1)
        nisa.tensor_reduce(dst=sk2[0:1, 3:4], op=nl.add, data=s_row[b][:, G + D:F], axis=1)
        nisa.tensor_reduce(dst=sk2[:, 2:3], op=nl.add, data=sk2[:, 0:2], axis=1)
        nisa.tensor_tensor(dst=sk, data1=sk, data2=sk2[:, 2:3], op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=sk[0:1, :], data1=sk[0:1, :], data2=sk2[0:1, 3:4], op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=pos[b], data=pos[b], op0=nl.add, operand0=2 * nprog)

    def compute(b, pst):
        if dma_only:
            sink_reads(b)
            return
        x_ = xq[b % nx]
        nisa.tensor_copy(dst=s_row[b][:, 0:G + D], src=s16[b], engine=vec)  # bf16 -> fp32, exact
        stream_shuffle_broadcast(src=s_row[b], dst=sc[b])  # scales and affinities on every partition
        sg = sc[b][:, 0:G].reshape((PMAX, n_ht, C2))
        af = sc[b][:, G + D:F]
        block_ratio(rg[b], Sg, iSg, sg, t_c[:, 0:C2], n_ht, C2)
        nisa.tensor_tensor(dst=AS, data1=Sg.expand_dim(2).broadcast(2, T), data2=a_row.expand_dim(1).broadcast(1, C2),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=AS[:, n_it:C2, :], data1=AS[:, n_it:C2, :],
                           data2=af.expand_dim(1).broadcast(1, n_it), op=nl.multiply)
        if down_dr:
            block_ratio(rd, Sd, iSd, sc[b][:, G:G + D].reshape((PMAX, n_it, n_ht)), t_c, n_it, n_ht)
        for ht in range(n_ht):  # xq[c, ht] = e4m3((x / A)[ht] * s_gu[ht, c] / S[c])
            nisa.tensor_tensor(dst=x_[:, :, ht, 0:T], data1=xa[:, ht, :].expand_dim(1).broadcast(1, C2),
                               data2=rg[b][:, ht, :].expand_dim(2).broadcast(2, T), op=nl.multiply)
        for ib in range(n_it):
            pg = ps_gu[(2 * ib) % N_GU_PS][:, 0:T]
            pu = ps_gu[(2 * ib + 1) % N_GU_PS][:, 0:T]
            for g, pk in ((0, pg), (1, pu)):
                c = g * n_it + ib
                c0 = g * I + ib * PMAX
                for k2 in range(n_ht // 2):
                    nisa.nc_matmul(dst=pk, stationary=gu_sb[b][:, 2 * k2:2 * k2 + 2, c0:c0 + PMAX],
                                   moving=x_[:, c, 2 * k2:2 * k2 + 2, 0:T], accumulate=k2 > 0, perf_mode=DR)
            nisa.tensor_tensor(dst=t1, data1=pg, data2=AS[:, ib, :], op=nl.multiply)  # gate = sum * A S_g
            nisa.activation(dst=hg, op=nl.silu, data=t1)
            nisa.tensor_tensor(dst=hu, data1=hg, data2=pu, op=nl.multiply)
            nisa.tensor_tensor(dst=h32[:, ib, :], data1=hu, data2=AS[:, n_it + ib, :], op=nl.multiply)  # A S_u aff
            if not down_dr:  # w8a16 down: hs[it, hb] = bf16(h^T[it] * s_dn[it, hb])
                nisa.tensor_tensor(dst=hs[b % nx][:, ib, :, :], data1=h32[:, ib, :].expand_dim(1).broadcast(1, n_ht),
                                   data2=sc[b][:, G + ib * n_ht:G + (ib + 1) * n_ht].expand_dim(2).broadcast(2, T),
                                   op=nl.multiply)
        if not down_dr:
            for hb in range(n_ht):
                pd = ps_dn[hb % N_DN_PS][:, 0:T]
                for it in range(n_it):
                    nisa.nc_matmul(dst=pd, stationary=dn_sb[b][:, it, hb * PMAX:(hb + 1) * PMAX],
                                   moving=hs[b % nx][:, it, hb, :], accumulate=it > 0)
                nisa.tensor_tensor(dst=acc[:, hb, :], data1=acc[:, hb, :], data2=pd, op=nl.add)
        else:
            # h's per-token scale over I: A_h [T, 1] (tokens on partitions) and 1 / A_h on every partition
            partition_absmax(c_h[0][0:T, :], h32, hab, hm, pst[0][0:T, 0:PMAX], n_it, T)
            token_scales(c_h[2][0:T, :], c_h[3][0:T, :], c_h[0][0:T, :], c_h[1][0:T, :])
            bcast_rows(pst[1][:, 0:T], c_h[3][0:T, :], fill, T)
            nisa.tensor_tensor(dst=hv, data1=h32, data2=pst[1][:, 0:T].expand_dim(1).broadcast(1, n_it),
                               op=nl.multiply)  # h / A_h: exact
            nisa.tensor_scalar(dst=AhSd[0:T, :], data=Sd[0:T, :], op0=nl.multiply, operand0=c_h[2][0:T, :])
            for hb in range(n_ht):  # rows stationary: y [T, 128 h] = sum_it hq[hb, it]^T W_d[it, hb]
                nisa.tensor_tensor(dst=hq[:, hb, :, 0:T], data1=hv, data2=rd[:, :, hb].expand_dim(2).broadcast(2, T),
                                   op=nl.multiply)
                pd = ps_dn[hb % N_DN_PS][0:T, 0:PMAX]
                cols = slice(hb * PMAX, (hb + 1) * PMAX)
                for i2 in range(n_it // 2):
                    nisa.nc_matmul(dst=pd, stationary=hq[:, hb, 2 * i2:2 * i2 + 2, 0:T],
                                   moving=dn_sb[b][:, 2 * i2:2 * i2 + 2, cols], accumulate=i2 > 0, perf_mode=DR)
                if n_it % 2:
                    nisa.nc_matmul(dst=pd, stationary=hq[:, hb, n_it - 1, 0:T], moving=dn_sb[b][:, n_it - 1, cols],
                                   accumulate=n_it > 1)
                nisa.scalar_tensor_tensor(dst=acc[0:T, cols], data=pd, op0=nl.multiply,
                                          operand0=AhSd[0:T, hb:hb + 1], op1=nl.add, operand1=acc[0:T, cols])
        nisa.tensor_scalar(dst=pos[b], data=pos[b], op0=nl.add, operand0=2 * nprog)

    def body(_):
        # the h-scale transposes' PSUM tiles live in the loop body (a PSUM tile live across the loop boundary fails
        # in neuronx-cc, NCC_IBIR092); they take the banks of the pre-loop transposes
        pst = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2 if down_dr else 0)]
        load(0)
        load(1)
        compute(0, pst)
        compute(1, pst)

    nl.fori_loop(0, n_reg, body)
    if dma_only:
        nisa.tensor_tensor(dst=acc[0:1, 0:1], data1=acc[0:1, 0:1], data2=sk[0:1, :], op=nl.add, engine=vec)
    if down_dr:
        nisa.dma_copy(dst=parts.ap(pattern=[[H, T], [1, H]], offset=p * T * H), src=acc[0:T, :])
    else:
        nisa.dma_copy(dst=parts.ap(pattern=[[T, PMAX], [PMAX * T, n_ht], [1, T]], offset=p * H * T), src=acc)
    return parts


def moe_active_fp8x8_tkg(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter):
    """Decode trip kernel with gate/up in double_row (fp8-dynamic x), the down projection w8a16 as today; output
    parts [nprog, H, T] fp32 (see the module docstring)."""
    return _decode(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter, down_dr=False)


def moe_active_fp8x8_tkg_dr(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter):
    """Decode trip kernel with both projections in double_row (fp8-dynamic x and h); output parts [nprog, T, H]."""
    return _decode(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter, down_dr=True)


def moe_active_fp8x8_tkg_dr_dmaonly(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter):
    """Diagnostic (wrong result): `moe_active_fp8x8_tkg_dr`'s loop with its DMAs alone (the same weight, scale,
    affinity and id loads on the same queues), one element of every loaded buffer read into a live sink that reaches
    the output: the decode variant's weight-stream floor."""
    return _decode(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter, down_dr=True, dma_only=True)


DECODE_VARIANTS = {"dx_gu": moe_active_fp8x8_tkg, "dx_dr": moe_active_fp8x8_tkg_dr,
                   "dx_dr_dmaonly": moe_active_fp8x8_tkg_dr_dmaonly}


def quant_probe(x, s):
    """The kernels' activation quantization alone, for the bitwise startup check: x [n, K] bf16 rows (n <= 128,
    K % 128 == 0), s [1, K / 128] bf16 block scales of one output block. Returns q [n, K] fp32 (the E4M3 values
    xq = e4m3((x / A) * s[kb] / S), S = pow2_ceil(max s), read back exactly) and a [n, 4] fp32 (A, 1 / A, S, amax),
    computed with the kernels' instructions (the prefill pre-pass's |x| and max, `token_scales`, `block_ratio`,
    ScalarE's x / A, the fold to E4M3 on the Vector engine)."""
    n, K = x.shape
    KB = K // PMAX
    f32 = nl.float32
    fp8 = nl.float8_e4m3
    vec = nisa.engine.vector
    q = nl.ndarray((n, K), dtype=f32, buffer=nl.shared_hbm)
    a = nl.ndarray((n, 4), dtype=f32, buffer=nl.shared_hbm)
    xs = nl.ndarray((PMAX, K), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs[0:n, :], src=x)
    s16 = nl.ndarray((1, KB), dtype=s.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s16, src=s)
    s_row = nl.ndarray((1, KB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=s_row, src=s16, engine=vec)
    sc = nl.ndarray((PMAX, KB), dtype=f32, buffer=nl.sbuf)
    stream_shuffle_broadcast(src=s_row, dst=sc)
    r = nl.ndarray((PMAX, KB, 1), dtype=f32, buffer=nl.sbuf)
    S = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    iS = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    tmp = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    block_ratio(r, S, iS, sc.reshape((PMAX, KB, 1)), tmp, KB, 1)
    # per row (tokens on partitions): the prefill pre-pass's instructions, |x| on ScalarE, max on the Vector
    # engine, `token_scales`; x / A on ScalarE (per-partition scale) as the prefill tile does
    ab = nl.ndarray((PMAX, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.activation(dst=ab[0:n, :], op=nl.abs, data=xs[0:n, :])
    res = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=res[0:n, 3:4], op=nl.maximum, data=ab[0:n, :], axis=1)
    token_scales(res[0:n, 0:1], res[0:n, 1:2], res[0:n, 3:4], tmp[0:n, :])
    nisa.tensor_copy(dst=res[0:n, 2:3], src=S[0:n, :], engine=vec)
    xa = nl.ndarray((PMAX, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.activation(dst=xa[0:n, :], op=nl.copy, data=xs[0:n, :], scale=res[0:n, 1:2])
    x8 = nl.ndarray((PMAX, KB, PMAX), dtype=fp8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=x8[0:n, :, :], data1=xa[0:n, :].reshape((n, KB, PMAX)),
                       data2=r[0:n, :, :].broadcast(2, PMAX), op=nl.multiply)
    q32 = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q32[0:n, :], src=x8[0:n, :, :].reshape((n, K)), engine=vec)
    nisa.dma_copy(dst=q, src=q32[0:n, :])
    nisa.dma_copy(dst=a, src=res[0:n, :])
    return q, a
