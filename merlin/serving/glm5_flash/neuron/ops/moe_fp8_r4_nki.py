"""Round 4's routed-row decode MoE kernel, kept unchanged as a NON-DEFAULT control (round 7: the production kernel is
the refined `moe_fp8_nki.moe_fp8_rows_tkg`; this one is reachable only through `moe.IMPLS["ffn_partial"]["fp8_rows_r4"]`
/ `moe.routed_fp8_rows_r4`, e.g. `bench_moe.py --impls fp8_rows_r4`). The body below is round 4's `moe_fp8_rows_tkg`
byte for byte except the function name; see moe.md "Routed-row decode kernel".

`moe_fp8_rows_tkg_r4(x, w_gu, w_gu_sr, w_dn, w_dn_sr, G, GT, affR, item_e, n_items)` is one EP rank's routed-experts
partial sum. It iterates over WORK ITEMS: an item is one active local expert together with up to Tb (<= 16) of its
routed rows (an expert with more than Tb routed rows has several items, one per Tb-row chunk), so every assignment is
computed exactly once and inactive experts are never visited. Plain function: the caller applies `nki.jit` and launches
it on the LNC2 grid (`[2]`).

Inputs (HBM; every per-expert / per-item tensor is a 2-D view [rows, row] so that a runtime-offset DMA selects a row by
`scalar_offset` on dim 0):
    x        [M, H] bf16              the MoE input rows (M <= 64 gathered rows)
    w_gu     [E_L, H*2I] fp8          local experts' gate|up, input-major [H, 2I] per row (cols 0..I-1 gate^T, I.. up^T)
    w_gu_sr  [E_L, P*128*GUSh] fp32   per LNC program p (P = 2), the program's gate|up block scales
                                      [kb (H/128), gate|up, b (I/(128 P))] (GUSh values), repeated for each of the 128
                                      partitions (`moe.replicate_gu_scales`, built at load time)
    w_dn     [E_L, I*H] fp8           down^T [I, H] per row
    w_dn_sr  [E_L, 128*IB*NBH] fp32   block scales [IB = I/128, NBH = H/128] of w_dn, repeated 128x (`replicate_rows`)
    G        [W+1, M*Tb] bf16         per item w, the one-hot gather matrix [M, Tb]: G[w, t*Tb + s] = 1 iff row t is the
                                      item's slot s (`moe.row_items`, built per call); row W is all zero
    GT       [W, Tb*M] bf16           its transpose [Tb, M] (the scatter matrix)
    affR     [W, 128*Tb] fp32         per item, the routing weight (incl. x2.5) of each slot (0 for an empty slot),
                                      repeated 128x
    item_e   [W+1, 1] int32           local expert id of each item, items of one expert consecutive; entries >= n_items
                                      hold a valid id (the last item prefetches the weights of entry n_items)
    n_items  [1, 1] int32             number of items
Output: parts [nprog, H, M] fp32 (shared HBM): program p's partial y^T; the caller sums the programs in fp32.

FP8: Trainium e4m3 bytes (`common.to_trn_e4m3`, |w| <= 224), as in round 3 (an e4m3fn input from the plain NKI CPU
simulator is reinterpreted in-kernel).

Work split (as round 3): program p owns the intermediate half [p*I/2, (p+1)*I/2) of EVERY item's expert, so both
programs run the same n_items iterations and every expert's bytes are read once per item.

Per item (iteration j, the item at list position pos):
  gather   x_g^T [H, Tb] = x^T G_j on TensorE (stationary x rows [M, 128 of H], moving G_j [M, Tb]; one-hot selection of
           bf16 values into fp32 PSUM is exact), copied to bf16 (exact).
  gate/up  every 128x128 FP8 weight block (kb, nb) is the stationary operand and x_g^T[kb] [128, Tb] the moving one; the
           block's fp32 partial (accumulate=False) times its fp32 block scale (VectorE, PSUM -> SBUF), added into an fp32
           SBUF accumulator over the 32 kb blocks (GpSimd). Only Tb columns per block, whatever M.
  SwiGLU   silu(min(g, 10)) * clamp(u, -10, 10) * aff[slot], all fp32, ONE rounding to bf16: h^T [I/2, Tb].
  scatter  h^T is transposed on TensorE (bit-accurate bf16 transpose) and multiplied by GT_j [Tb, M]: h^T [I/2, M] with
           each slot's column at its row and zero columns elsewhere (exact), copied to bf16 (exact).
  down     the round-3 block-partial scheme over the M columns into the fp32 y^T accumulator [H, M] (all items).
Rows outside the item contribute exactly 0 (their h columns are 0), so the sum over items is the routed partial.

Software pipeline (neuronx-cc ends every `fori_loop` iteration with a barrier on all engines and a DMA drain, so
nothing overlaps across iterations; round 3 streamed each expert's weights only after the previous expert's compute):
iteration j enters with item j's gate|up weights and scales in SBUF and its rows gathered; its down weights and scales
are loaded at the top and stream during its gate/up phase; each gate|up block row kb of item j+1 streams into its place
as soon as item j's matmuls of block row kb are issued (WAR on that block row only), item j+1's scales after the last
multiply, and item j+1's rows are gathered after item j's scatter. The prologue loads and gathers item 0; the last
iteration prefetches entry n_items (a valid expert id, all-zero gather row), whose result is never used. Projected
device time per item: ~ the FP8 stream (~12.6 MB per item and program) instead of stream + compute (moe.md table).

DMA forms (only the device-proven round-3 / Qwen round-12 forms; the trace-time and source checks are in
glmflash/neuron/tests/test_moe_fp8.py (e) and tests/test_round4_static.py):
  - list reads: item_e is read with an HWDGE `dma_copy` whose `scalar_offset` is an SBUF counter (`pos` for the current
    item, `pnx` = pos + 1 for the next one; memset before the loop, `tensor_scalar` +1 once per iteration after the
    reads that use them). No SBUF read at a loop-register offset.
  - per-item rows (G, GT, affR) are read by the counters, per-expert rows by the expert ids read from the list at the
    top of the iteration (`eid`: the current item's down weights and scales; `enx`: the next item's gate|up weights and
    scales; each written once per iteration before any DMA that uses it, so every scalar-offset hazard is a
    read-after-write inside the iteration or crosses the loop's barrier): HWDGE `dma_copy` from a 2-D HBM view
    [rows, row] with `indirect_dim=0` and a two-level pattern [[row_step, partitions], [1, n]] with a non-zero
    partition step, inside one row. Data needed on every partition (scales, slot weights) is replicated in HBM; no
    stride-0 partition pattern; no runtime-offset write.
  - the trip count: `register_load` + `nl.fori_loop(0, n_reg, body)`; every buffer the loop writes is allocated before
    the loop; no compute instruction takes a runtime offset.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions; also the FP8 scale block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KB PSUM bank per partition
N_PSUM = 4  # PSUM banks rotated by the block-partial matmul groups (+4 fixed: gather, prologue gather, transpose,
# scatter = all 8 banks; a PSUM tile written both before and inside the loop fails neuronx-cc: NCC_IBIR092)
N_TMP = 4  # scaled-partial buffers between the VectorE multiplies and the GpSimd adds
M_MAX = 64  # gathered rows of a decode call
TB_MAX = 16  # item columns (routed rows of one expert per item)


def moe_fp8_rows_tkg_r4(x, w_gu, w_gu_sr, w_dn, w_dn_sr, G, GT, affR, item_e, n_items):
    M, H = x.shape
    EL = w_gu.shape[0]
    W = G.shape[0] - 1  # item capacity; G has one extra all-zero row (the gather after the last item reads it)
    kernel_assert(0 < M <= M_MAX and H % PMAX == 0, f"moe_fp8_rows_tkg_r4 needs 0 < M <= {M_MAX}, H % 128 == 0: {M}, {H}")
    kernel_assert(G.shape[1] % M == 0, f"G must be [W, M*Tb], got {tuple(G.shape)} for M={M}")
    Tb = G.shape[1] // M
    kernel_assert(0 < Tb <= TB_MAX, f"moe_fp8_rows_tkg_r4 needs 0 < Tb <= {TB_MAX}, got {Tb}")
    kernel_assert(w_dn.shape[1] % H == 0, f"w_dn {tuple(w_dn.shape)} vs H={H}")
    I = w_dn.shape[1] // H
    I2 = 2 * I
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(I % (PMAX * nprog) == 0, f"moe_fp8_rows_tkg_r4 needs I % (128 * nprog) == 0, got I={I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    KB, IB, NBH = H // PMAX, I // PMAX, H // PMAX
    Ih = I // nprog  # this program's intermediate half
    IBh = Ih // PMAX  # its 128-blocks (8 at I = 2048, LNC2)
    NG = 2 * IBh  # gate|up output blocks per kb: IBh gate blocks, then IBh up blocks
    GUSh = KB * NG  # this program's gate|up block scales per partition
    DNS = IB * NBH  # down block scales per expert
    kernel_assert(tuple(w_gu_sr.shape) == (EL, nprog * PMAX * GUSh) and tuple(w_dn_sr.shape) == (EL, PMAX * DNS),
                  f"replicated scales must be [E_L, {nprog}*128*{GUSh}] / [E_L, 128*{DNS}], got "
                  f"{tuple(w_gu_sr.shape)} / {tuple(w_dn_sr.shape)}")
    kernel_assert(tuple(GT.shape) == (W, Tb * M) and tuple(affR.shape) == (W, PMAX * Tb)
                  and tuple(item_e.shape) == (W + 1, 1) and tuple(n_items.shape) == (1, 1),
                  f"GT / affR / item_e / n_items shapes {tuple(GT.shape)} / {tuple(affR.shape)} / "
                  f"{tuple(item_e.shape)} / {tuple(n_items.shape)}")
    kernel_assert(KB * Tb <= PSUM_FMAX and NG * Tb <= PSUM_FMAX and IBh * M <= PSUM_FMAX and IBh * PMAX * 2 <= 4 * PSUM_FMAX,
                  f"one PSUM bank per gather / gate|up block row / scatter / transpose: KB={KB} NG={NG} Tb={Tb} M={M}")
    Gd = min(NBH, PSUM_FMAX // M)  # down output blocks per PSUM bank
    kernel_assert(NBH % Gd == 0, f"down blocks per PSUM bank {Gd} must tile {NBH}")

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hw = nisa.dge_mode.hwdge
    bf16 = x.dtype

    parts = nl.ndarray((nprog, H, M), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---- loop-invariant state; every buffer the loop body writes is allocated here, before the loop
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)  # the M rows on M partitions (gather stationary)
    nisa.dma_copy(dst=x_sb, src=x)
    acc_y = nl.ndarray((PMAX, NBH, M), dtype=nl.float32, buffer=nl.sbuf)  # y^T: [h % 128, h // 128, t]
    nisa.memset(dst=acc_y, value=0.0)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of the current item (SBUF counter)
    nisa.memset(dst=pos, value=0)
    pnx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of the next item (SBUF counter)
    nisa.memset(dst=pnx, value=1)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # expert of the current item (read at the top)
    enx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # expert of the next item (its gate|up prefetch)
    gu_w = nl.ndarray((PMAX, KB, 2, Ih), dtype=fp8, buffer=nl.sbuf)  # [k, kb, gate|up, i]
    dn_w = nl.ndarray((PMAX, IBh, H), dtype=fp8, buffer=nl.sbuf)  # [i % 128, i // 128, h]
    gus = nl.ndarray((PMAX, GUSh), dtype=nl.float32, buffer=nl.sbuf)  # gate|up scales [kb, gate|up, b], every partition
    dns = nl.ndarray((PMAX, IBh * NBH), dtype=nl.float32, buffer=nl.sbuf)  # this program's down scales [ib, nb]
    g_sb = nl.ndarray((M, Tb), dtype=bf16, buffer=nl.sbuf)  # the next item's gather matrix
    gt_sb = nl.ndarray((Tb, M), dtype=bf16, buffer=nl.sbuf)  # the item's scatter matrix
    aff = nl.ndarray((PMAX, Tb), dtype=nl.float32, buffer=nl.sbuf)  # the item's slot weights, every partition
    xg = nl.ndarray((PMAX, KB, Tb), dtype=bf16, buffer=nl.sbuf)  # x_g^T: [k % 128, kb, slot]
    acc_gu = nl.ndarray((PMAX, 2, IBh, Tb), dtype=nl.float32, buffer=nl.sbuf)  # [i % 128, gate|up, i // 128, slot]
    tmp = [nl.ndarray((PMAX, PSUM_FMAX), dtype=nl.float32, buffer=nl.sbuf) for _ in range(N_TMP)]
    sw_g = nl.ndarray((PMAX, IBh, Tb), dtype=nl.float32, buffer=nl.sbuf)
    sw_u = nl.ndarray((PMAX, IBh, Tb), dtype=nl.float32, buffer=nl.sbuf)
    h_sb = nl.ndarray((PMAX, IBh, Tb), dtype=bf16, buffer=nl.sbuf)  # h^T in bf16 (the one rounding)
    hs = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.sbuf)  # h [slot, i] (transposed)
    hf = nl.ndarray((PMAX, IBh, M), dtype=bf16, buffer=nl.sbuf)  # h^T scattered to the M columns: the down moving op
    ps = [nl.ndarray((PMAX, PSUM_FMAX), dtype=nl.float32, buffer=nl.psum) for _ in range(N_PSUM)]
    ps_g = nl.ndarray((PMAX, KB * Tb), dtype=nl.float32, buffer=nl.psum)  # gather
    ps_t = nl.ndarray((Tb, IBh * PMAX), dtype=bf16, buffer=nl.psum)  # transposes (bf16 out, bit-accurate)
    ps_s = nl.ndarray((PMAX, IBh * M), dtype=nl.float32, buffer=nl.psum)  # scatter

    def load_gate_up_block(kb):
        """Block row kb of expert `enx`'s gate|up weights: HWDGE gathers from the 2-D [E_L, row] view."""
        for g in range(2):
            nisa.dma_copy(dst=gu_w[:, kb, g, :],
                          src=wg.ap(pattern=[[I2, PMAX], [1, Ih]], offset=kb * PMAX * I2 + g * I + p * Ih,
                                    scalar_offset=enx, indirect_dim=0),
                          dge_mode=hw, engine=queues[(2 * kb + g) % 2])

    def load_gate_up_scales():
        nisa.dma_copy(dst=gus, src=w_gu_sr.ap(pattern=[[GUSh, PMAX], [1, GUSh]], offset=p * PMAX * GUSh,
                                              scalar_offset=enx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)

    def gather(pg):
        """x_g^T[k, s] = sum_t x[t, k] G[t, s] for the gather matrix in g_sb (exact one-hot selection), all KB blocks
        in one PSUM bank `pg`, then one copy to bf16 (exact: the values are bf16)."""
        for kb in range(KB):
            nisa.nc_matmul(dst=pg[:, kb * Tb:(kb + 1) * Tb], stationary=x_sb[:, kb * PMAX:(kb + 1) * PMAX],
                           moving=g_sb, accumulate=False)
        nisa.tensor_copy(dst=xg.reshape((PMAX, KB * Tb)), src=pg, engine=nisa.engine.vector)

    # prologue: item 0's expert, gate|up scales and weights, and its gathered rows (an empty list reads valid
    # entries: item_e[0] and G[0], all zero)
    nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                  dge_mode=hw, engine=nisa.engine.sync)
    load_gate_up_scales()
    for kb in range(KB):
        load_gate_up_block(kb)
    nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pos, indirect_dim=0),
                  dge_mode=hw, engine=nisa.engine.sync)
    ps_g0 = nl.ndarray((PMAX, KB * Tb), dtype=nl.float32, buffer=nl.psum)  # the prologue's gather
    gather(ps_g0)

    def scale_acc(k, dst_acc, psum_view, scale_view, first):
        """dst_acc (+)= psum_view * scale_view in fp32: the multiply reads PSUM on VectorE, the add runs on GpSimd."""
        if first:
            nisa.tensor_tensor(dst=dst_acc, data1=psum_view, data2=scale_view, op=nl.multiply,
                               engine=nisa.engine.vector)
            return
        n = 1
        for d in psum_view.shape[1:]:
            n *= d
        t = tmp[k % N_TMP][:, 0:n].reshape(tuple(psum_view.shape))
        nisa.tensor_tensor(dst=t, data1=psum_view, data2=scale_view, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=dst_acc, data1=dst_acc, data2=t, op=nl.add, engine=nisa.engine.gpsimd)

    def body(_):
        # Entering iteration j (item j at list position pos): its gate|up weights and scales are in gu_w / gus and its
        # gathered rows in xg (loaded by the previous iteration or the prologue). HWDGE reads of the HBM list by the
        # SBUF counters: this item's expert (eid) and the next item's (enx); every DMA below that uses one of them as
        # its scalar offset comes after its read (each id is written once per iteration, before the loop's barrier).
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=enx, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        # the item's scatter matrix and slot weights (counter pos) and the next item's gather matrix (counter pnx)
        nisa.dma_copy(dst=gt_sb, src=GT.ap(pattern=[[M, Tb], [1, M]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=aff, src=affR.ap(pattern=[[Tb, PMAX], [1, Tb]], offset=0, scalar_offset=pos,
                                           indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=g_sb, src=G.ap(pattern=[[Tb, M], [1, Tb]], offset=0, scalar_offset=pnx, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        # advance both counters once every read above has used them (the Qwen kernel's counter update)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=pnx, data=pnx, op0=nl.add, operand0=1)
        # the item's down weights and scales: they stream during the gate/up phase
        for ib in range(IBh):
            nisa.dma_copy(dst=dn_w[:, ib, :],
                          src=wd.ap(pattern=[[H, PMAX], [1, H]], offset=(p * Ih + ib * PMAX) * H,
                                    scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=queues[ib % 2])
        nisa.dma_copy(dst=dns, src=w_dn_sr.ap(pattern=[[DNS, PMAX], [1, IBh * NBH]], offset=p * IBh * NBH,
                                              scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)

        k = 0  # PSUM bank / temp rotation counter (static: the body is traced once)
        # gate/up: acc_gu[n, g, b, s] = sum_kb s[kb, (g, b)] * (W[kb, (g, b)]^T x_g^T[kb])[n, s]; as soon as block row
        # kb is consumed, the next item's block row kb streams into its place
        for kb in range(KB):
            p4 = ps[k % N_PSUM][:, 0:NG * Tb].reshape((PMAX, 2, IBh, Tb))
            for g in range(2):
                for b in range(IBh):
                    nisa.nc_matmul(dst=p4[:, g, b, :], stationary=gu_w[:, kb, g, b * PMAX:(b + 1) * PMAX],
                                   moving=xg[:, kb, :], accumulate=False)
            load_gate_up_block(kb)
            sv = gus[:, kb * NG:(kb + 1) * NG].reshape((PMAX, 2, IBh)).expand_dim(3).broadcast(3, Tb)
            scale_acc(k, acc_gu, p4, sv, kb == 0)
            k += 1
        load_gate_up_scales()  # the next item's gate|up scales, once every multiply above has read gus

        # clamped SwiGLU times the slot's routing weight, fp32, one rounding to bf16: h^T [i % 128, i // 128, s]
        nisa.tensor_scalar(dst=sw_g, data=acc_gu[:, 0, :, :], op0=nl.minimum, operand0=10.0,
                           engine=nisa.engine.vector)
        nisa.activation(dst=sw_g, op=nl.silu, data=sw_g)
        nisa.tensor_scalar(dst=sw_u, data=acc_gu[:, 1, :, :], op0=nl.maximum, operand0=-10.0,
                           op1=nl.minimum, operand1=10.0, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=sw_g, data1=sw_g, data2=sw_u, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=h_sb, data1=sw_g, data2=aff.expand_dim(1).broadcast(1, IBh), op=nl.multiply,
                           engine=nisa.engine.vector)

        # scatter: h [s, i] (bit-accurate TensorE transposes), then h_full^T[i, t] = sum_s h[s, i] GT[s, t] (exact)
        for ib in range(IBh):
            nisa.nc_transpose(dst=ps_t[:, ib * PMAX:(ib + 1) * PMAX], data=h_sb[:, ib, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hs, src=ps_t, engine=nisa.engine.vector)
        for ib in range(IBh):
            nisa.nc_matmul(dst=ps_s[:, ib * M:(ib + 1) * M], stationary=hs[:, ib * PMAX:(ib + 1) * PMAX],
                           moving=gt_sb, accumulate=False)
        nisa.tensor_copy(dst=hf.reshape((PMAX, IBh * M)), src=ps_s, engine=nisa.engine.vector)

        gather(ps_g)  # the next item's rows (its gather matrix is in g_sb), so it starts on its gate/up matmuls at once

        # down: acc_y[n, nb, t] += sum_ib s[ib, nb] * (Wd[ib, nb]^T h_full^T[ib])[n, t]
        for ib in range(IBh):
            for c in range(NBH // Gd):
                pt = ps[k % N_PSUM][:, 0:Gd * M].reshape((PMAX, Gd, M))
                for jj in range(Gd):
                    nb = c * Gd + jj
                    nisa.nc_matmul(dst=pt[:, jj, :], stationary=dn_w[:, ib, nb * PMAX:(nb + 1) * PMAX],
                                   moving=hf[:, ib, :], accumulate=False)
                d0 = ib * NBH + c * Gd
                sv = dns[:, d0:d0 + Gd].expand_dim(2).broadcast(2, M)
                scale_acc(k, acc_y[:, c * Gd:(c + 1) * Gd, :], pt, sv, False)
                k += 1

    nl.fori_loop(0, n_reg, body)
    nisa.dma_copy(dst=parts.ap(pattern=[[M, PMAX], [PMAX * M, NBH], [1, M]], offset=p * H * M), src=acc_y)
    return parts
