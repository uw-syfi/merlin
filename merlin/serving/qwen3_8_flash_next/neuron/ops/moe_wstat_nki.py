"""Weights-stationary large-tile FP8 prefill MoE (plan 44 "ws_dq"; ported for plan 48's PD_PREFILL_4C engine).

Prefill: `WSTAT_VARIANTS[name](x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf, affl, b2e, brow, n_iter)`
--------------------------------------------------------------------------------------------------
The expert-major kernel (moe_xmajor_fp8_nki, b6q) runs 32- or 64-row tiles: every tile re-reads its expert's 4.9 MB
of FP8 weights and its gate/up matmuls stream R columns, so at T = 8192 on an EP16 rank (~160 rows per local expert)
it is weight-stream and instruction bound (j165: 4.1 ms per layer at 64-row tiles). Here an item is up to P = 128 NH
rows of ONE local expert (NH = 1 or 2; `moe.gathered_mapping` at rows = P: the expert-major operands), so a local
expert's weights stream once per item (once per layer when it holds <= P rows) and every matmul moves P (gate/up) or
512 (down) columns:
- the item's rows are gathered by token id (indirect DMA, NH tiles of 128) and PE-transposed: x^T [128 h, KH, P];
- gate/up, weights stationary: per (I-tile ib, gate/up g) PSUM [128 i, P] accumulated over the 20 K-tiles k. The
  128 x 128 block scale s_gu[k, c] is applied either to the rows ("fold", today's numerics: xs = bf16(x^T[k]
  s_gu[k, c]) moving, the FP8 tile stationary) or to the weights ("dq": the FP8 tile dequantized to bf16(W s_gu[k, c])
  stationary, x^T moving): one instruction per (k, c) either way, gate's on the Vector engine, up's on ScalarE;
- h = silu(g) u (fp32); down with the rows stationary: per row tile (128 rows) and output columns, PSUM [128 rows,
  .. h] over the 5 I-tiles. "fold": hs = bf16(h s_dn[it, hb]) per (it, hb) stationary, the FP8 [128 i, 128 h] tile
  moving, 128-column groups (today's numerics); "dq": bf16(h) stationary, the FP8 down weights dequantized per [128 i,
  512 h] chunk (one Vector instruction, the scale broadcast over each 128-column block) moving, 512-column groups;
- the PSUM evacuation applies the routing weight and adds the rows' running sum (y[r] += a[r] y_e[r], fp32), and the
  rows are scattered back by token id into the program's partial.
Partials [nprog (T + 2), H] fp32: program p's rows p (T + 2) .. p (T + 2) + T - 1 are its partial (token order), row
T of its block is a zero row and row T + 1 a sink row (plan 48: every DMA stays in bounds, oob_mode error, no
out-of-bounds skip; the f26c446 device rule after plan 45's odd-core hang). "lazy" (the only form): no zeroing of the
2 x 84 MB of partials (T = 8192); a per-program touched flag per row ([nprog (T + 2), 1] int32, zeroed: 64 KB): an
item reads a row's running sum only when its flag is set, else it reads the zero row, and sets the flags of its rows
after its scatter; the caller sums the partials where flagged (`moe_wstat.combine`, which drops the two extra rows).
Pad entries of the token lists (tok = nprog T, tokf = T (E_L + 2) + e) are clamped on device: the x-row gather reads
row T - 1, the weight gather the last flat affinity (column E_L + 1 of token T - 1, always 0), and the running-sum
gather / scatter and the flag gather / store use the sink row. Loop, pads, DMA queues and prologue as the
expert-major kernel (two item slots per trip; program p computes positions (2 j + s) nprog + p).
Diagnostics: gu = dn = "none" (no scales: gate/up FP8 x x^T, down bf16(h) x FP8).

Ported from kernel/qwen-moe-tax (7109610 / 9cdae39: moe_wstat_nki.py) with `_weight_dmas` copied from
moe_xmajor_fp8_nki.py (plan 26, cb5cee1), unchanged; the probes, the non-lazy form and the dmaonly diagnostic were
dropped.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert


PMAX = 128
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
N_GU_PS = 4
N_DN_PS = 2
N_TR_PS = 2
RING = 12  # folded / dequantized gate (and up) tiles in flight
DQ_W = 4  # down "dq" / "none": 128-column blocks per chunk (512 columns: one PSUM bank)
EXTRA_ROWS = 2  # per program: the zero row (T) and the sink row (T + 1) of the partials and flags


def _weight_dmas(wg, wd, w_gu_s, w_down_s, gu, dn, sg, sd, eid, H, I, KH, KD, C2, q3=False):
    """One expert's scales (first: the x fold waits on them), then its gate/up and down weights, each matrix in two
    halves on the Sync and Scalar DMA queues (q3: the down matrix whole on a third queue, GpSimd's software DGE,
    so each queue streams a third of the bytes). eid: [1, 1] int32 SBUF, the local expert id. (Copied unchanged from
    moe_xmajor_fp8_nki.py, plan 26.)"""
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    KH2 = KH // 2
    P2 = PMAX // 2
    nisa.dma_copy(dst=sg, src=w_gu_s.ap(pattern=[[0, PMAX], [C2, KH], [1, C2]], offset=0, scalar_offset=eid,
                                        indirect_dim=0), dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=sd, src=w_down_s.ap(pattern=[[0, PMAX], [KH, KD], [1, KH]], offset=0, scalar_offset=eid,
                                          indirect_dim=0), dge_mode=hw, engine=actq)
    for h2 in range(2):  # gate/up: partition q, K-tile k <- row k*128 + q (K-tile halves)
        nisa.dma_copy(dst=gu[:, h2 * KH2:(h2 + 1) * KH2, :],
                      src=wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]],
                                offset=h2 * KH2 * PMAX * 2 * I, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=sync if h2 == 0 else actq)
    if q3:  # down: partition q, I-tile t <- row t*128 + q, on the GpSimd queue
        nisa.dma_copy(dst=dn, src=wd.ap(pattern=[[H, PMAX], [PMAX * H, KD], [1, H]], offset=0, scalar_offset=eid,
                                        indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)  # GpSimd generates the descriptors
        return
    for h2 in range(2):  # down: partition q, I-tile t <- row t*128 + q (partition halves)
        nisa.dma_copy(dst=dn[h2 * P2:(h2 + 1) * P2, :, :],
                      src=wd.ap(pattern=[[H, P2], [PMAX * H, KD], [1, H]], offset=h2 * P2 * H, scalar_offset=eid,
                                indirect_dim=0),
                      dge_mode=hw, engine=sync if h2 == 0 else actq)


def _wstat(x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf, affl, b2e, brow, n_iter, gu="dq", dn="dq", up_act=True,
           q3=True):
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    NR, P = tok.shape
    NB = b2e.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH, KD = H // PMAX, I // PMAX
    C2 = 2 * KD
    G, D = KH * C2, KD * KH
    NH = P // PMAX
    TRG = 4  # x^T K-tiles per transpose bank (bf16 [128, 4 P] <= 2 KiB)
    NC = KH // DQ_W
    kernel_assert(gu in ("fold", "dq", "none") and dn in ("fold", "dq", "none"), f"gu / dn modes: {gu} / {dn}")
    kernel_assert(H % PMAX == 0 and I % PMAX == 0, f"moe_wstat needs H, I multiples of {PMAX}: {H}, {I}")
    kernel_assert(T % P == 0, f"moe_wstat needs T % P == 0, got T={T}, P={P}")
    kernel_assert(P % PMAX == 0 and NH in (1, 2), f"item rows P must be 128 or 256, got {P}")
    kernel_assert(KH % TRG == 0 and KH % DQ_W == 0 and KH % 2 == 0, f"H / 128 = {KH} must be a multiple of 4")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_down.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_down.shape)}")
    kernel_assert(tuple(w_gu_s.shape) == (EL, G) and tuple(w_down_s.shape) == (EL, D),
                  f"scales must be [E_L, {G}] / [E_L, {D}], got {tuple(w_gu_s.shape)} / {tuple(w_down_s.shape)}")
    kernel_assert(tuple(tokf.shape) == (NR, P) and tuple(brow.shape) == (NB, 1) and tuple(b2e.shape) == (NB, 1),
                  f"tok / tokf / b2e / brow shapes {tuple(tok.shape)} / {tuple(tokf.shape)} / {tuple(b2e.shape)} / "
                  f"{tuple(brow.shape)}")
    kernel_assert(tuple(affl.shape) == (NR * P, 1) and NR * P % T == 0,
                  f"affl must be [T * (E_L + 2), 1] = [{NR * P}, 1], got {tuple(affl.shape)}")
    kernel_assert(tuple(n_iter.shape) == (1, 1), f"n_iter must be [1, 1], got {tuple(n_iter.shape)}")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    i32 = nl.int32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    hw = nisa.dge_mode.hwdge
    err = nisa.oob_mode.error  # every DMA: no out-of-bounds skip anywhere (plan 48 / f26c446 device rule)
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act = nisa.engine.vector, nisa.engine.scalar
    TS = T + EXTRA_ROWS  # rows per program block: T partial rows, the zero row ZR, the sink row SR
    ZR, SR = T, T + 1

    parts = nl.ndarray((nprog * TS, H), dtype=f32, buffer=nl.shared_hbm)
    flags = nl.ndarray((nprog * TS, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---- per slot (0, 1) buffers, all allocated before the loop
    pos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    eid = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    row = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tk = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # [q, j]: item row j 128 + q's token
    tf = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    af = [nl.ndarray((PMAX, NH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    gu_sb = [nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    sg = [nl.ndarray((PMAX, KH, C2), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # [k, (g, ib)] on every partition
    sd = [nl.ndarray((PMAX, KD, KH), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # [it, hb] on every partition
    xr = [nl.ndarray((PMAX, NH, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # gathered rows, NH tiles of 128
    yb = [nl.ndarray((PMAX, NH, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # the rows' running sums
    # in-bounds indices (the token lists' pads clamped): x rows, flat weights, partial rows / flags (sink row)
    tkx = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tks = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tfc = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    fl = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # the rows' touched flags
    ig = [nl.ndarray((PMAX, NH), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # running-sum gather index
    ones = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1)
    for s in range(2):
        nisa.memset(dst=fl[s], value=0)
    sgf = nl.ndarray((PMAX, KH, C2), dtype=f32, buffer=nl.sbuf)  # the item's scales in fp32 (scalar operands)
    sdf = nl.ndarray((PMAX, KD, KH), dtype=f32, buffer=nl.sbuf)
    xT = nl.ndarray((PMAX, KH, P), dtype=bf16, buffer=nl.sbuf)
    if gu == "fold":
        ring = [nl.ndarray((PMAX, RING, P), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # gate / up rows
    elif gu == "dq":
        ring = [nl.ndarray((PMAX, RING, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # gate / up tiles
    if dn == "fold":
        hs = nl.ndarray((PMAX, 2 * KD, P), dtype=bf16, buffer=nl.sbuf)  # (H-tile parity, I-tile)
    else:
        hb16 = nl.ndarray((PMAX, KD, P), dtype=bf16, buffer=nl.sbuf)
    if dn == "dq":
        dnq = [nl.ndarray((PMAX, KD, DQ_W, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    hg = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)
    h32 = nl.ndarray((PMAX, KD, P), dtype=f32, buffer=nl.sbuf)

    for s in range(2):  # pad rows of the row buffers hold finite values (their outputs are never stored)
        nisa.memset(dst=xr[s], value=0.0)
        nisa.memset(dst=yb[s], value=0.0)
        nisa.memset(dst=af[s], value=0.0)
    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

    # zero this program's flags (T + 2 int32) and its zero / sink rows (the partial rows themselves are not zeroed)
    zf = nl.ndarray((PMAX, T // PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=zf, value=0)
    nisa.dma_copy(dst=flags.ap(pattern=[[1, PMAX], [PMAX, T // PMAX]], offset=p * TS), src=zf, dge_mode=hw,
                  engine=sync)
    nisa.dma_copy(dst=flags.ap(pattern=[[1, EXTRA_ROWS], [1, 1]], offset=p * TS + ZR), src=zf[0:EXTRA_ROWS, 0:1],
                  dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=parts[p * TS + ZR:p * TS + ZR + EXTRA_ROWS, 0:H], src=yb[0][0:EXTRA_ROWS, 0, :], dge_mode=hw,
                  engine=actq)

    def rows_ap(idx):  # program p's partial rows by row index (< T + 2: in bounds)
        return parts.ap(pattern=[[H, PMAX], [1, H]], offset=p * TS * H, vector_offset=idx, indirect_dim=0)

    def flags_ap(idx):
        return flags.ap(pattern=[[1, PMAX], [1, 1]], offset=p * TS, vector_offset=idx, indirect_dim=0)

    def fetch(s):
        """Ids of slot s's position: its expert and its token-list row."""
        nisa.dma_copy(dst=eid[s], src=b2e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos[s], indirect_dim=0),
                      dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=row[s], src=brow.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos[s],
                                              indirect_dim=0),
                      dge_mode=hw, engine=actq)
        nisa.tensor_scalar(dst=pos[s], data=pos[s], op0=nl.add, operand0=2 * nprog, engine=vec)

    def load(s):
        """Slot s's scales and weights (q3: down on the GpSimd queue, else in halves on Sync / Scalar), token ids,
        routing weights and gathered rows."""
        _weight_dmas(wg, wd, w_gu_s, w_down_s, gu_sb[s], dn_sb[s], sg[s], sd[s], eid[s], H, I, KH, KD, C2, q3)
        nisa.dma_copy(dst=tk[s], src=tok.ap(pattern=[[1, PMAX], [PMAX, NH]], offset=0, scalar_offset=row[s],
                                            indirect_dim=0),
                      dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=tf[s], src=tokf.ap(pattern=[[1, PMAX], [PMAX, NH]], offset=0, scalar_offset=row[s],
                                             indirect_dim=0),
                      dge_mode=hw, engine=actq)
        # pads clamped into bounds: x row T - 1, the last flat weight (always 0: column E_L + 1), the sink row
        nisa.tensor_scalar(dst=tkx[s], data=tk[s], op0=nl.minimum, operand0=T - 1, engine=vec)
        nisa.tensor_scalar(dst=tks[s], data=tk[s], op0=nl.minimum, operand0=SR, engine=vec)
        nisa.tensor_scalar(dst=tfc[s], data=tf[s], op0=nl.minimum, operand0=NR * P - 1, engine=vec)
        for j in range(NH):  # routing weights by flat index and the rows by token id
            nisa.dma_copy(dst=af[s][:, j:j + 1], src=affl.ap(pattern=[[1, PMAX], [1, 1]], offset=0,
                                                             vector_offset=tfc[s][:, j:j + 1], indirect_dim=0),
                          oob_mode=err)
            nisa.dma_copy(dst=xr[s][:, j, :], src=x.ap(pattern=[[H, PMAX], [1, H]], offset=0,
                                                       vector_offset=tkx[s][:, j:j + 1], indirect_dim=0),
                          oob_mode=err)

    def gather_sums(s):
        """The rows' running sums (after the previous item's scatter): a flagged row reads its own, any other row
        the zero row (ig = fl (tks - ZR) + ZR, fl in {0, 1}); pads read the sink or the zero row."""
        for j in range(NH):
            nisa.dma_copy(dst=fl[s][:, j:j + 1], src=flags_ap(tks[s][:, j:j + 1]), oob_mode=err)
        nisa.tensor_scalar(dst=ig[s], data=tks[s], op0=nl.add, operand0=-ZR, engine=vec)
        nisa.tensor_tensor(dst=ig[s], data1=ig[s], data2=fl[s], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=ig[s], data=ig[s], op0=nl.add, operand0=ZR, engine=vec)
        for j in range(NH):
            nisa.dma_copy(dst=yb[s][:, j, :], src=rows_ap(ig[s][:, j:j + 1]), oob_mode=err)

    def scatter_sums(s):  # pads store into the sink row
        for j in range(NH):
            nisa.dma_copy(dst=rows_ap(tks[s][:, j:j + 1]), src=yb[s][:, j, :], oob_mode=err)
        for j in range(NH):
            nisa.dma_copy(dst=flags_ap(tks[s][:, j:j + 1]), src=ones, oob_mode=err)

    def compute(s, ps_tr, ps_gu, ps_dn):
        gather_sums(s)
        if gu != "none":
            nisa.tensor_copy(dst=sgf, src=sg[s], engine=vec)
        if dn == "fold":
            nisa.tensor_copy(dst=sdf, src=sd[s], engine=vec)
        # x^T K-tiles: tile k = the rows' columns k*128 .. k*128 + 127, TRG K-tiles x NH row tiles per PSUM bank
        for k0 in range(0, KH, TRG):
            pt = ps_tr[(k0 // TRG) % N_TR_PS]
            for kk in range(TRG):
                for j in range(NH):
                    nisa.nc_transpose(dst=pt[:, kk * P + j * PMAX:kk * P + (j + 1) * PMAX],
                                      data=xr[s][:, j, (k0 + kk) * PMAX:(k0 + kk + 1) * PMAX],
                                      engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + TRG, :], src=pt.reshape((PMAX, TRG, P)), engine=act)
        n_r = [0, 0]
        for ib in range(KD):
            for g in range(2):
                c = g * KD + ib
                c0 = g * I + ib * PMAX
                pk = ps_gu[(2 * ib + g) % N_GU_PS][:, 0:P]
                on_act = g == 1 and up_act
                for k in range(KH):
                    wt = gu_sb[s][:, k, c0:c0 + PMAX]
                    if gu == "none":
                        st, mv = wt, xT[:, k, :]
                    else:
                        slot = ring[g][:, n_r[g] % RING, :]
                        n_r[g] += 1
                        src = xT[:, k, :] if gu == "fold" else wt  # fold: bf16(x^T s); dq: bf16(W s)
                        if on_act:
                            nisa.activation(dst=slot, op=nl.copy, data=src, scale=sgf[:, k, c:c + 1])
                        else:
                            nisa.tensor_scalar(dst=slot, data=src, op0=nl.multiply, operand0=sgf[:, k, c:c + 1],
                                               engine=vec)
                        st, mv = (wt, slot) if gu == "fold" else (slot, xT[:, k, :])
                    nisa.nc_matmul(dst=pk, stationary=st, moving=mv, accumulate=k > 0)
            pg, pu = ps_gu[(2 * ib) % N_GU_PS][:, 0:P], ps_gu[(2 * ib + 1) % N_GU_PS][:, 0:P]
            nisa.activation(dst=hg, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=h32[:, ib, :], data1=hg, data2=pu, op=nl.multiply, engine=vec)
        # down with the rows stationary; PSUM banks: the 2 down banks, then gate/up's in the order they were freed
        banks = [ps_dn[0], ps_dn[1], ps_gu[2], ps_gu[3], ps_gu[0], ps_gu[1]]
        n_b = 0
        if dn == "fold":  # today's numerics: hs = bf16(h s_dn[it, hb]), 128-column groups
            for hb in range(KH):
                for it in range(KD):
                    nisa.tensor_scalar(dst=hs[:, (hb % 2) * KD + it, :], data=h32[:, it, :], op0=nl.multiply,
                                       operand0=sdf[:, it, hb:hb + 1], engine=vec)
                for j in range(NH):
                    pd = banks[n_b % len(banks)][:, 0:PMAX]
                    n_b += 1
                    for it in range(KD):
                        nisa.nc_matmul(dst=pd, stationary=hs[:, (hb % 2) * KD + it, j * PMAX:(j + 1) * PMAX],
                                       moving=dn_sb[s][:, it, hb * PMAX:(hb + 1) * PMAX], accumulate=it > 0)
                    ysl = yb[s][:, j, hb * PMAX:(hb + 1) * PMAX]
                    nisa.scalar_tensor_tensor(dst=ysl, data=pd, op0=nl.multiply, operand0=af[s][:, j:j + 1],
                                              op1=nl.add, operand1=ysl)
        else:  # bf16(h) stationary, [128 i, 512 h] chunks moving (dq: dequantized bf16(W s_dn); none: the FP8 W)
            nisa.tensor_copy(dst=hb16, src=h32, engine=act)
            for hc in range(NC):
                cs = slice(hc * DQ_W * PMAX, (hc + 1) * DQ_W * PMAX)
                if dn == "dq":
                    for it in range(KD):
                        scl = sd[s][:, it, hc * DQ_W:(hc + 1) * DQ_W].expand_dim(2).broadcast(2, PMAX)
                        nisa.tensor_tensor(dst=dnq[hc % 2][:, it, :, :],
                                           data1=dn_sb[s][:, it, cs].reshape_dim(1, (DQ_W, PMAX)), data2=scl,
                                           op=nl.multiply, engine=vec)
                for j in range(NH):
                    pd = banks[n_b % len(banks)].reshape((PMAX, DQ_W, PMAX))
                    n_b += 1
                    for it in range(KD):
                        mv = (dnq[hc % 2][:, it, :, :] if dn == "dq"
                              else dn_sb[s][:, it, cs].reshape_dim(1, (DQ_W, PMAX)))
                        nisa.nc_matmul(dst=pd, stationary=hb16[:, it, j * PMAX:(j + 1) * PMAX], moving=mv,
                                       accumulate=it > 0)
                    ysl = yb[s][:, j, cs].reshape_dim(1, (DQ_W, PMAX))
                    nisa.scalar_tensor_tensor(dst=ysl, data=pd, op0=nl.multiply, operand0=af[s][:, j:j + 1],
                                              op1=nl.add, operand1=ysl)
        scatter_sums(s)

    # Prologue / trip structure: the expert-major kernel's (moe_xmajor_fp8_nki._prefill)
    nisa.memset(dst=pos[0], value=p)
    nisa.memset(dst=pos[1], value=p + nprog)
    fetch(0)
    load(0)
    fetch(1)

    def body(_):
        ps_tr = [nl.ndarray((PMAX, TRG * P), dtype=bf16, buffer=nl.psum) for _ in range(N_TR_PS)]
        ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_GU_PS)]
        ps_dn = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(N_DN_PS)]
        load(1)
        fetch(0)
        compute(0, ps_tr, ps_gu, ps_dn)
        load(0)
        fetch(1)
        compute(1, ps_tr, ps_gu, ps_dn)

    nl.fori_loop(0, n_reg, body)
    return parts, flags


def _variant(name, **kw):
    def kern(x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf, affl, b2e, brow, n_iter):
        return _wstat(x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf, affl, b2e, brow, n_iter, **kw)

    # a distinct __qualname__ per variant: libtorch_neuronx_lite keys its NEFF cache on file, qualname, source and
    # input shapes, not on closure values, so same-shape variants of one closure shared one NEFF (j171)
    kern.__name__ = kern.__qualname__ = f"moe_wstat_{name}"
    return kern


# name -> (kernel options, item rows P). "ws_dq": the weights dequantized to bf16 per 128 x 128 block (weight-only FP8,
# BF16 activations), 256-row items (plan 47 / 52: 3.55 ms per layer at T = 8192 ag16 in j188, the served routed impl
# "fp8_ws_dq" of plan 48's PD prefill engine).
WSTAT_SPECS = {"ws_dq": (dict(), 256)}
WSTAT_VARIANTS = {n: _variant(n, **kw) for n, (kw, _) in WSTAT_SPECS.items()}
WSTAT_ROWS = {n: r for n, (_, r) in WSTAT_SPECS.items()}
