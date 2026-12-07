"""Active-expert decode MoE kernel (round 12, `moe.routed_active`; see ops/moe.md).

`moe_active_tkg(xT, w_gu, w_down, affT, act, n_half)` is one EP rank's routed-experts partial sum over only its active
local experts (some token's dense affinity to the expert is nonzero). Inactive experts have affinity exactly 0 for
every token and contribute exactly 0, so skipping them changes no math. Plain function: the caller applies
`nki.jit` and launches it on the LNC2 grid (`[2]`).

Inputs (HBM):
    xT      [H, T] bf16          the MoE input rows, transposed (T <= 128)
    w_gu    [E_L, H*2*I] bf16    row e = local expert e's [H, 2, I] gate/up block (moe.py `w_gu`, flattened)
    w_down  [E_L, I*H] bf16      row e = expert e's [I, H] down block
    affT    [E_L, T] fp32        dense local affinities, transposed (0 = unselected)
    act     [E_L, 1] int32       local ids of the active experts in ascending order, then the inactive ones
    n_half  [1, 1] int32         ceil(n_active / nprog)
Output: parts [nprog, T, H] fp32 (shared HBM), program p's partial sum over the experts it computed.

Algorithm: the trip count n_half is loaded into a register and drives `nl.fori_loop(0, n_reg, body)`, the same
number of iterations on every LNC program. At iteration j program p computes the WHOLE expert at list position
j * nprog + p; an iteration past the active count takes the next listed, inactive expert, whose affinity column is
zero. Per iteration the expert id is read from `act` by a runtime-offset DMA indexed by an SBUF counter (p, then
+nprog), and the expert's weights arrive as full contiguous rows through hardware-DGE runtime-offset DMAs
(`scalar_offset` = expert id) alternating the Sync and Scalar queues: one [128, 2I] gate|up load per 128-row H
tile and one [128, H] down load per 128-row I tile. gate and up = x @ w with the x^T H tiles stationary and the
weight columns moving in <= 512-column chunks (gate column i and up column i in the same chunk), fp32 PSUM
accumulation over the H tiles; h = silu(gate) * up in fp32, times the expert's affinity column, rounded to bf16;
h^T per 128-row I tile on the Tensor Engine; down = h @ w_down per 512-column H chunk, accumulated over the I tiles
in fp32 PSUM and added into an fp32 SBUF accumulator [T, H], written to parts[p] after the loop. Every buffer the
loop writes is allocated before it.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions: H and I tile rows
PSUM_FMAX = 512  # fp32 columns of one 2 KB PSUM bank: the widest moving chunk


def moe_active_tkg(xT, w_gu, w_down, affT, act, n_half):
    H, T = xT.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < T <= PMAX, f"moe_active_tkg needs 0 < T <= {PMAX}, got {T}")
    kernel_assert(H % PMAX == 0 and I % PMAX == 0, f"moe_active_tkg needs H, I multiples of {PMAX}, got {H}, {I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_down.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_down.shape)}")
    kernel_assert(tuple(affT.shape) == (EL, T) and tuple(act.shape) == (EL, 1) and tuple(n_half.shape) == (1, 1),
                  f"affT / act / n_half shapes {tuple(affT.shape)} / {tuple(act.shape)} / {tuple(n_half.shape)}")
    kernel_assert(EL % nprog == 0, f"E_L {EL} must be a multiple of the program count {nprog}")
    n_ht, n_it = H // PMAX, I // PMAX
    gu_chunks = [(c0, min(PSUM_FMAX, I - c0)) for c0 in range(0, I, PSUM_FMAX)]  # gate cols c0.., up cols I+c0..
    dn_chunks = [(h0, min(PSUM_FMAX, H - h0)) for h0 in range(0, H, PSUM_FMAX)]
    queues = (nisa.engine.sync, nisa.engine.scalar)

    parts = nl.ndarray((nprog, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((PMAX, n_ht, T), dtype=xT.dtype, buffer=nl.sbuf)
    for ht in range(n_ht):
        nisa.dma_copy(dst=x_sb[:, ht, :], src=xT[ht * PMAX:(ht + 1) * PMAX, 0:T])
    acc = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of this program's next expert
    nisa.memset(dst=pos, value=p)
    nh_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nh_sb, src=n_half)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=nh_sb)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    gu_sb = nl.ndarray((PMAX, n_ht, 2 * I), dtype=w_gu.dtype, buffer=nl.sbuf)
    dn_sb = nl.ndarray((PMAX, n_it, H), dtype=w_down.dtype, buffer=nl.sbuf)
    aff = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    h32 = nl.ndarray((T, I), dtype=nl.float32, buffer=nl.sbuf)
    h16 = nl.ndarray((T, I), dtype=w_down.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((PMAX, n_it, T), dtype=w_down.dtype, buffer=nl.sbuf)
    gu_ps = [tuple(nl.ndarray((T, cw), dtype=nl.float32, buffer=nl.psum) for _ in range(2)) for _, cw in gu_chunks]
    t_ps = [nl.ndarray((PMAX, T), dtype=w_down.dtype, buffer=nl.psum) for _ in range(n_it)]
    d_ps = [nl.ndarray((T, hw), dtype=nl.float32, buffer=nl.psum) for _, hw in dn_chunks]

    def body(_):
        nisa.dma_copy(dst=eid, src=act.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        for ht in range(n_ht):
            nisa.dma_copy(dst=gu_sb[:, ht, :],
                          src=w_gu.ap(pattern=[[2 * I, PMAX], [1, 2 * I]], offset=ht * PMAX * 2 * I,
                                      scalar_offset=eid, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[ht % 2])
        for it in range(n_it):
            nisa.dma_copy(dst=dn_sb[:, it, :],
                          src=w_down.ap(pattern=[[H, PMAX], [1, H]], offset=it * PMAX * H,
                                        scalar_offset=eid, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[it % 2])
        nisa.dma_copy(dst=aff, src=affT.ap(pattern=[[1, T], [1, 1]], offset=0, scalar_offset=eid, indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        for (c0, cw), (g_ps, u_ps) in zip(gu_chunks, gu_ps):
            for ht in range(n_ht):
                nisa.nc_matmul(dst=g_ps, stationary=x_sb[:, ht, :], moving=gu_sb[:, ht, c0:c0 + cw],
                               accumulate=ht > 0)
                nisa.nc_matmul(dst=u_ps, stationary=x_sb[:, ht, :], moving=gu_sb[:, ht, I + c0:I + c0 + cw],
                               accumulate=ht > 0)
            nisa.activation(dst=h32[:, c0:c0 + cw], op=nl.silu, data=g_ps)
            nisa.tensor_tensor(dst=h32[:, c0:c0 + cw], data1=h32[:, c0:c0 + cw], data2=u_ps, op=nl.multiply)
        nisa.tensor_scalar(dst=h16, data=h32, op0=nl.multiply, operand0=aff)  # fp32 product, one bf16 rounding
        for it in range(n_it):
            nisa.nc_transpose(dst=t_ps[it], data=h16[:, it * PMAX:(it + 1) * PMAX], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=hT[:, it, :], src=t_ps[it])
        for hc, (h0, hw) in enumerate(dn_chunks):
            for it in range(n_it):
                nisa.nc_matmul(dst=d_ps[hc], stationary=hT[:, it, :], moving=dn_sb[:, it, h0:h0 + hw],
                               accumulate=it > 0)
            nisa.tensor_tensor(dst=acc[:, h0:h0 + hw], data1=acc[:, h0:h0 + hw], data2=d_ps[hc], op=nl.add)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=nprog)

    nl.fori_loop(0, n_reg, body)
    nisa.dma_copy(dst=parts[p], src=acc)
    return parts
