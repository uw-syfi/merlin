"""Active-expert decode MoE kernel on the FP8 checkpoint's block-scaled experts (`moe.routed_active_fp8`, moe.md).

`moe_active_fp8_tkg(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter)` is one EP rank's routed-experts partial
sum over only its active local experts, reading the experts' FP8 bytes (Trainium e4m3, ops/fp8.py `to_trn_e4m3`) and
their 128 x 128 block scales straight from HBM: no dequantized copy of the weights exists anywhere. Same routing
contract as `moe_active_nki.moe_active_tkg` (inactive experts have affinity 0 for every token and add exactly 0).
Plain function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

Inputs (HBM):
    xT        [H, T] bf16            the MoE input rows, transposed (T <= 64)
    w_gu      [E_L, H*2*I] fp8       row e = local expert e's [H, 2, I] gate/up block (moe.py `w_gu`, flattened)
    w_gu_s    [E_L, (H/128)*2*(I/128)] bf16   its block scales [H/128, 2, I/128] (moe.py `w_gu_s`, flattened)
    w_down    [E_L, I*H] fp8         row e = expert e's [I, H] down block
    w_down_s  [E_L, (I/128)*(H/128)] bf16     its block scales [I/128, H/128]
    affT      [E_L, T] fp32          dense local affinities, transposed (0 = unselected)
    act       [E_L, 1] int32         local ids of the active experts in ascending order, then the inactive ones
    n_iter    [1, 1] int32           ceil(n_active / (2 * nprog)): loop trips, two experts per trip and program
Output: parts [nprog, H, T] fp32 (shared HBM), program p's partial sum, transposed (y^T: H on partitions).

Algorithm (weights stationary, rows moving, as fp8_matmul_nki's w8a16 kernel): every [128, 128] weight tile is one
scale block, so its scale is a scalar for the whole tile and folds into the moving rows: per expert and gate/up block
(ht, g, ib) xs = bf16(x^T[ht] * s_gu[ht, g, ib]) (x and s are BF16: one rounding of the exact product), then
g^T[ib] = sum_ht W_g[ht, ib]^T xs (FP8 stationary [128 h, 128 i] x BF16 moving [128 h, T], fp32 PSUM). This gives
h^T with I on partitions, which is what the down projection's moving operand needs, so no transposes:
h = silu(g) * u * affinity in fp32 (moe_active_tkg's order), hs[it, hb] = bf16(h^T[it] * s_dn[it, hb]) (one rounding
of h * affinity * s, where the BF16 path rounds h * affinity and dequantizes w * s), y^T[hb] = sum_it W_d[it, hb]^T hs,
added into an fp32 SBUF accumulator [128, H/128, T]. Each expert's scales and affinity row are DMA'd into partition 0
and broadcast to all partitions (nkilib `stream_shuffle_broadcast`). One accumulation group per 2 KiB PSUM bank at
offset 0 (fp8.md "Device lessons"): gate/up groups rotate over 4 banks, down groups over 2.
Loop: `nl.fori_loop` over n_iter trips; at trip j program p computes the experts at list positions
(2 j) nprog + p (slot 0) and (2 j + 1) nprog + p (slot 1): both experts' weights are loaded first, into separate
buffers, so slot 1's weights stream while slot 0 computes and the next trip's slot 0 streams while slot 1 computes.
Positions past the active count take inactive experts (affinity 0): exact, never dropped; E_L % (2 nprog) == 0 keeps
every position inside the list. Weight rows arrive by hardware-DGE runtime-offset DMAs (scalar_offset = expert id,
moe_active_tkg's device-proven forms) alternating the Sync and Scalar queues.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

PMAX = 128  # partitions; the FP8 block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
N_GU_PS = 4  # gate/up accumulators: two (gate, up) pairs, one bank each
N_DN_PS = 2  # down accumulators, one bank each
MAX_T = 64  # rows per call (SBUF: the folded rows are [128, H/128, 2 I/128, T] bf16)
XS_DOUBLE_T = 32  # T up to which each expert slot has its own folded-row buffers


def moe_active_fp8_tkg(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter):
    H, T = xT.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < T <= MAX_T, f"moe_active_fp8_tkg needs 0 < T <= {MAX_T}, got {T}")
    kernel_assert(H % PMAX == 0 and I % PMAX == 0, f"moe_active_fp8_tkg needs H, I multiples of {PMAX}: {H}, {I}")
    n_ht, n_it = H // PMAX, I // PMAX
    G = n_ht * 2 * n_it  # gate/up scales per expert
    D = n_it * n_ht  # down scales per expert
    F = G + D + T  # broadcast row: gate/up scales, down scales, the expert's affinity row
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
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hwdge = nisa.dge_mode.hwdge

    parts = nl.ndarray((nprog, H, T), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((PMAX, n_ht, T), dtype=xT.dtype, buffer=nl.sbuf)
    for ht in range(n_ht):
        nisa.dma_copy(dst=x_sb[:, ht, :], src=xT[ht * PMAX:(ht + 1) * PMAX, 0:T])
    acc = nl.ndarray((PMAX, n_ht, T), dtype=f32, buffer=nl.sbuf)  # y^T, H blocks on the free axis
    nisa.memset(dst=acc, value=0.0)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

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
    xs = [nl.ndarray((PMAX, n_ht, 2 * n_it, T), dtype=bf16, buffer=nl.sbuf) for _ in range(nx)]
    hs = [nl.ndarray((PMAX, n_it, n_ht, T), dtype=bf16, buffer=nl.sbuf) for _ in range(nx)]
    hg = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    hu = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    h32 = nl.ndarray((PMAX, n_it, T), dtype=f32, buffer=nl.sbuf)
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

    def compute(b):
        x_, h_ = xs[b % nx], hs[b % nx]
        nisa.tensor_copy(dst=s_row[b][:, 0:G + D], src=s16[b], engine=nisa.engine.vector)  # bf16 -> fp32, exact
        stream_shuffle_broadcast(src=s_row[b], dst=sc[b])  # scales and affinities on every partition
        for ht in range(n_ht):  # xs[ht, g * n_it + ib] = bf16(x^T[ht] * s_gu[ht, g, ib])
            nisa.tensor_tensor(dst=x_[:, ht, :, :], data1=x_sb[:, ht, :].expand_dim(1).broadcast(1, 2 * n_it),
                               data2=sc[b][:, ht * 2 * n_it:(ht + 1) * 2 * n_it].expand_dim(2).broadcast(2, T),
                               op=nl.multiply)
        af = sc[b][:, G + D:F]
        for ib in range(n_it):
            pg = ps_gu[(2 * ib) % N_GU_PS][:, 0:T]
            pu = ps_gu[(2 * ib + 1) % N_GU_PS][:, 0:T]
            for g, pk in ((0, pg), (1, pu)):
                c0 = g * I + ib * PMAX
                for ht in range(n_ht):
                    nisa.nc_matmul(dst=pk, stationary=gu_sb[b][:, ht, c0:c0 + PMAX], moving=x_[:, ht, g * n_it + ib, :],
                                   accumulate=ht > 0)
            nisa.activation(dst=hg, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=hu, data1=hg, data2=pu, op=nl.multiply)
            nisa.tensor_tensor(dst=h32[:, ib, :], data1=hu, data2=af, op=nl.multiply)
            nisa.tensor_tensor(dst=h_[:, ib, :, :], data1=h32[:, ib, :].expand_dim(1).broadcast(1, n_ht),
                               data2=sc[b][:, G + ib * n_ht:G + (ib + 1) * n_ht].expand_dim(2).broadcast(2, T),
                               op=nl.multiply)
        for hb in range(n_ht):
            pd = ps_dn[hb % N_DN_PS][:, 0:T]
            for it in range(n_it):
                nisa.nc_matmul(dst=pd, stationary=dn_sb[b][:, it, hb * PMAX:(hb + 1) * PMAX], moving=h_[:, it, hb, :],
                               accumulate=it > 0)
            nisa.tensor_tensor(dst=acc[:, hb, :], data1=acc[:, hb, :], data2=pd, op=nl.add)
        nisa.tensor_scalar(dst=pos[b], data=pos[b], op0=nl.add, operand0=2 * nprog)

    def body(_):
        load(0)
        load(1)
        compute(0)
        compute(1)

    nl.fori_loop(0, n_reg, body)
    nisa.dma_copy(dst=parts.ap(pattern=[[T, PMAX], [PMAX * T, n_ht], [1, T]], offset=p * H * T), src=acc)
    return parts
