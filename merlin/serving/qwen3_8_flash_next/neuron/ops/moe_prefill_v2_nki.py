"""Clean-slate FP8 Prefill MoE V2.3 NKI kernel (`moe_prefill_v2`, Track 2C).

Pure 2-bucket (`M2` + `S1`, zero `HotRes`!) ultra-compact full-overlap evolution of V2.2:
  - Eliminates the `HotRes` bucket completely (j351 hardware regression showed `M2` hides its 4.9 MB dual-queue
    weight load 100% underneath `compute_pair` at 21.85 us/blk WITH weights vs `HotRes`'s 22.10 us/blk + 65.1 us
    per-expert loop-drain tax!). All 2-block pairs of every expert (including hot experts) run flat in `M2`
    round-robin across Core 0 & Core 1, with odd leftover blocks in `S1`.
  - Shrinks BIR to ONLY 9 GEMM bodies and 8 `nl.fori_loop` AST sites (down from 20 GEMMs in V2.2, 40 in V2.0,
    and 70 in V2.1 — matching `es_dr`'s compact BIR footprint!).
  - Keeps 100% of V2's unified BF16 buffer `buf`, single-AG packed FP8 dispatch, interleaved 2-block
    `compute_pair`, overlapped `S1` `x_prep_transpose`, step-2 FP8 transposes, fused PSUM SwiGLU, and dual-queue
    contiguous `r1` (default) / `v2` weight streaming.

Neuron SDK 2.33 / Trainium2 safety invariants (docs/NEURON_SDK_233_BUGS.md):
  - B01/B02: no `nc_n_gather`.
  - B03: distinct `__qualname__` per variant carrying SHA-256 of this module + `moe_fp8x8_nki.py`.
  - B04: one accumulation group per PSUM bank at offset 0; transposes and matmuls in disjoint PSUM banks
    (2 FP8 transpose banks + 3 gu banks + 3 down banks = 8 banks).
  - B07: every DMA stays at `oob_mode=error` with strictly in-bounds clamped indices and sink rows.
  - B08: every dynamic `nl.fori_loop` trip count comes from shared `cnt`, identical on Core 0 & 1.
  - B14: `fresh()` allocates PSUM tiles strictly inside each basic block; int operands on `i32` `tensor_scalar`.
  - B15: `double_row` FP8xFP8 only at moving `F >= 256` (`512, 512, 256` for gu; `512` for down).
"""

import hashlib
from pathlib import Path

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import DR, token_scales

PMAX = 128
PSUM_FMAX = 512
GU_CHUNKS = ((0, 512), (512, 512), (1024, 256))
XTG = 8  # FP8 transposes per 2 KiB PSUM bank: 2 * 8 * 128 = 2048 bytes
WT_X = 2 * XTG * PMAX  # 2048 FP8 elements (step-2 PSUM stride = 2 bytes per element)
CNT_FIXED = 14  # cnt[0, 0..13]: m2(4), s1(4), hot(4), n_zero_tiles, stage_rows; then cnt[0, 14..14+NG-1]


def k_groups(K: int) -> tuple:
    """Phase-2 multi-expert classes (matches moe_esplit_nki.k_groups)."""
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


def _prefill_v2(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, hot_meta, blk, tt, zt, mt, cnt, sdim,
                x_mode="fp8", wlay="v2", ablate=None):
    T = x.shape[0]
    PW = x.shape[1]
    H = s_dn.shape[1] * PMAX
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    KDa = (KD + 1) // 2  # down I-tiles on Sync queue (3); remainder on Scalar queue (2)
    C2, I2 = 2 * KD, 2 * I
    NC = H // PSUM_FMAX
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0

    MAX_M2 = m2_e.shape[0] // nprog
    MAX_S1 = s1_e.shape[0] // nprog
    MAX_HOT = hot_meta.shape[0]
    MAX_BLK = blk.shape[0] // nprog
    B_M2 = 0
    B_S1 = 2 * MAX_M2
    NZR = zt.shape[0] // nprog
    NMT = mt.shape[0] // nprog
    K = cnt.shape[1] - CNT_FIXED
    NG = len(k_groups(K))
    NMTG = NMT // NG
    NMB = sdim.shape[1]
    TT = T * (EL + 1)

    x8 = x_mode == "fp8"
    XW_READ = H // 2 + 2  # E4M3 bytes (H // 2 BF16) + A's fp32 bits (2 BF16), exact match to moe_esplit_nki
    dma_all, dma_w, pe_only = ablate == "dma", ablate == "dma_w", ablate == "pe"
    compute_on = ablate in (None, "pe")
    io_on = ablate in (None, "dma")

    kernel_assert(x_mode in ("fp8", "bf16") and wlay in ("v2", "r1") and ablate in (None, "dma", "dma_w", "pe"),
                  f"x_mode {x_mode} wlay {wlay} ablate {ablate}")
    kernel_assert((x8 and PW >= XW_READ) or ((not x8) and PW == H), f"x shape ({T}, {PW}) for x_mode={x_mode}")
    kernel_assert(H % PSUM_FMAX == 0 and I == 5 * PMAX and KH % 2 == 0, f"H % 512 == 0 and I = 640: {H}, {I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_down.shape) == (EL, I * H), "weights [E_L, ...]")
    kernel_assert(tuple(s_gu.shape) == (EL, C2) and tuple(s_dn.shape) == (EL, KH), "scales [E_L, 2I/128] / [E_L, H/128]")
    kernel_assert(tuple(m2_e.shape) == (nprog * MAX_M2, 1) and tuple(s1_e.shape) == (nprog * MAX_S1, 1)
                  and tuple(hot_meta.shape) == (MAX_HOT, 3) and tuple(blk.shape) == (nprog * MAX_BLK, PMAX, 2)
                  and MAX_M2 >= 2 and MAX_S1 >= 2 and B_S1 + MAX_S1 <= MAX_BLK, "m2_e / s1_e / hot_meta / blk shapes")
    kernel_assert(tuple(tt.shape) == (TT + nprog * PMAX + 1, 2) and tuple(zt.shape) == (nprog * NZR, PMAX)
                  and tuple(mt.shape) == (nprog * NMT, PMAX, 2) and sdim.shape[0] == 1
                  and K >= 2 and NMT == NG * NMTG, "tt / zt / mt / cnt / sdim shapes")
    kernel_assert(2 * KD * PMAX <= WT_X, "h^T must fit one FP8 transpose PSUM bank")

    fp8, bf16, f32, i32 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.int32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    # Unified BF16 output + stage buffer
    ZR = T + (nprog + NMB) * PMAX
    buf = nl.ndarray((ZR + 1, H), dtype=bf16, buffer=nl.shared_hbm)

    # ---- SBUF allocations (all before loops; ~132 KB/part fp8 mode, ~154 KB/part bf16 mode)
    gu_sb = [nl.ndarray((PMAX, KH, I2), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    sg = [nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sd = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    # Loop/address scalars
    upos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    bpos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    we = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    n_tmp = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    # Double-buffered block I/O slots (io = 0, 1; j = 0, 1)
    bix = [[nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    afs = [[nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    af = [[afs[io][j].view(f32) for j in range(2)] for io in range(2)]
    sa_ = [[nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    xT = [[nl.ndarray((PMAX, KH, PMAX), dtype=fp8, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    if x8:
        xr8 = [[nl.ndarray((PMAX, XW_READ), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    else:
        xr16 = [[nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
        xab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        xq16 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        xr8_tmp = [nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
        amx = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sia = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        stx = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)

    # Interleaved 2-block compute temporaries
    cgA = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
    hg = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
    hh = [nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    hq = [nl.ndarray((PMAX, I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    hT = nl.ndarray((PMAX, KD, PMAX), dtype=fp8, buffer=nl.sbuf)
    amh = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    sah = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    siah = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    sth = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    saf = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sc_dn = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    # Double-buffered BF16 block outputs (reused as Phase-2 gather buffers)
    yb = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    if ablate is not None:
        sk = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sk8 = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)
        skb = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)
        nisa.memset(dst=sk8, value=0.0)

    # Finite initial values
    for io in range(2):
        for j in range(2):
            if x8:
                nisa.memset(dst=xr8[io][j], value=0.0)
            else:
                nisa.memset(dst=xr16[io][j], value=1.0 if pe_only else 0.0)
            nisa.memset(dst=af[io][j], value=1.0 if pe_only else 0.0)
            nisa.memset(dst=sa_[io][j], value=1.0 if pe_only else 0.0)
            if pe_only:
                nisa.memset(dst=xT[io][j], value=0.0)
                nisa.memset(dst=afs[io][j][:, 1:2], value=0)
    for j in range(2):
        nisa.memset(dst=yb[j], value=0.0)

    if pe_only:
        for s in range(2):
            nisa.memset(dst=sg[s], value=1.0)
            nisa.memset(dst=sd[s], value=1.0)
            if wlay == "v2":
                for h2 in range(2):
                    nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :],
                                  src=wg.ap(pattern=[[KH * I2, PMAX], [I2, KH2], [1, I2]],
                                            offset=h2 * KH2 * I2),
                                  dge_mode=hw, engine=sync if h2 == 0 else actq)
                for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
                    nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :],
                                  src=wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=k0 * H),
                                  dge_mode=hw, engine=q)
            else:
                for h2 in range(2):
                    nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :],
                                  src=wg.ap(pattern=[[I2, PMAX], [PMAX * I2, KH2], [1, I2]],
                                            offset=h2 * KH2 * PMAX * I2),
                                  dge_mode=hw, engine=sync if h2 == 0 else actq)
                for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
                    nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :],
                                  src=wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=k0 * PMAX * H),
                                  dge_mode=hw, engine=q)

    # Joint count row (identical on Core 0 & Core 1 -> guaranteed LNC2 lockstep)
    NCNT = CNT_FIXED + K
    cnt_sb = nl.ndarray((1, NCNT), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[0:1, 0:NCNT], dge_mode=hw, engine=sync)

    r_has, r_body, r_t1 = (nisa.register_alloc() for _ in range(3))
    r_zero, r_p2 = nisa.register_alloc(), nisa.register_alloc()

    # PSUM allocation per basic block (8 banks: 2 FP8 transpose + 3 gu + 3 down; B04)
    cur, rot = {}, {"x": 0, "dn": 0}

    def fresh():
        cur["x"] = [nl.ndarray((PMAX, WT_X), dtype=fp8, buffer=nl.psum) for _ in range(2)]
        cur["gu"] = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(3)]
        cur["dn"] = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(3)]

    def nxt(kind):
        banks = cur[kind]
        b = banks[rot[kind] % len(banks)]
        rot[kind] += 1
        return b

    def rows_ap(t, col, w=H, stride=None):
        st_ = w if stride is None else stride
        return t.ap(pattern=[[st_, PMAX], [1, w]], offset=0, vector_offset=col, indirect_dim=0)

    def sink(regions):
        for i, rg in enumerate(regions):
            nisa.tensor_reduce(dst=sk8[:, i:i + 1], op=nl.add, data=rg, axis=tuple(range(1, len(rg.shape))))
        nisa.tensor_reduce(dst=sk8[:, 7:8], op=nl.add, data=sk8[:, 0:len(regions)], axis=1)
        nisa.tensor_tensor(dst=sk, data1=sk, data2=sk8[:, 7:8], op=nl.add, engine=vec)

    # ---- Weight + scale streaming (dual HWDGE queues Sync + Scalar)
    def load_weights(w, eid_sb):
        if pe_only:
            return
        for h2 in range(2):
            if wlay == "v2":
                src = wg.ap(pattern=[[KH * I2, PMAX], [I2, KH2], [1, I2]],
                            offset=h2 * KH2 * I2, scalar_offset=eid_sb, indirect_dim=0)
            else:
                src = wg.ap(pattern=[[I2, PMAX], [PMAX * I2, KH2], [1, I2]],
                            offset=h2 * KH2 * PMAX * I2, scalar_offset=eid_sb, indirect_dim=0)
            nisa.dma_copy(dst=gu_sb[w][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if wlay == "v2":
                src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]],
                            offset=k0 * H, scalar_offset=eid_sb, indirect_dim=0)
            else:
                src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]],
                            offset=k0 * PMAX * H, scalar_offset=eid_sb, indirect_dim=0)
            nisa.dma_copy(dst=dn_sb[w][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)
        if not dma_w:
            nisa.dma_copy(dst=sg[w], src=s_gu.ap(pattern=[[0, PMAX], [1, C2]], offset=0,
                                                 scalar_offset=eid_sb, indirect_dim=0),
                          dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=sd[w], src=s_dn.ap(pattern=[[0, PMAX], [1, KH]], offset=0,
                                                 scalar_offset=eid_sb, indirect_dim=0),
                          dge_mode=hw, engine=actq)

    # ---- Per-block I/O: blk row -> x gather + tt gather (affinity, unified dst_row)
    def load_blk_io(io, j, base_row, row_pos, q_idx=sync):
        if not io_on:
            return
        nisa.dma_copy(dst=bix[io][j],
                      src=blk.ap(pattern=[[2, PMAX], [1, 2]], offset=(p * MAX_BLK + base_row) * PMAX * 2,
                                 scalar_offset=row_pos, indirect_dim=0),
                      dge_mode=hw, engine=q_idx)
        if x8:
            nisa.dma_copy(dst=xr8[io][j], src=rows_ap(x, bix[io][j][:, 0:1], w=XW_READ, stride=PW))
        else:
            nisa.dma_copy(dst=xr16[io][j], src=rows_ap(x, bix[io][j][:, 0:1], w=H, stride=H))
        nisa.dma_copy(dst=afs[io][j],
                      src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0, vector_offset=bix[io][j][:, 1:2],
                                indirect_dim=0))

    # ---- Split x preparation: VectorE/ScalarE scales+quant vs TensorE step-2 FP8 nc_transpose
    def x_prep_scales(io, j):
        if not compute_on:
            return
        if x8:
            nisa.tensor_copy(dst=sa_[io][j], src=xr8[io][j].view(f32)[:, H // 4:H // 4 + 1], engine=vec)
        else:
            nisa.tensor_scalar_reduce(dst=xab, data=xr16[io][j], op0=nl.abs, operand0=0.0,
                                      reduce_op=nl.maximum, reduce_res=amx)
            token_scales(sa_[io][j], sia, amx, stx)
            nisa.activation(dst=xq16, op=nl.copy, data=xr16[io][j], scale=sia)
            nisa.tensor_copy(dst=xr8_tmp[j], src=xq16, engine=act)

    def x_prep_transpose(io, j):
        if not compute_on:
            return
        xsrc_fp8 = xr8[io][j].view(fp8) if x8 else xr8_tmp[j]
        for q0 in range(0, KH, XTG):
            g = min(XTG, KH - q0)
            pt = nxt("x")
            for jj in range(g):
                nisa.nc_transpose(dst=pt.ap(pattern=[[WT_X, PMAX], [2, PMAX]], offset=2 * jj * PMAX),
                                  data=xsrc_fp8[:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
            src_p = pt.ap(pattern=[[WT_X, PMAX], [2 * PMAX, g], [2, PMAX]], offset=0)
            if (q0 // XTG) % 2 == 0:
                nisa.tensor_copy(dst=xT[io][j][:, q0:q0 + g, :], src=src_p, engine=vec)
            else:
                nisa.activation(dst=xT[io][j][:, q0:q0 + g, :], op=nl.copy, data=src_p)

    # ---- Fine-grained compute building blocks (interleaved across TensorE / VectorE / SWDGE)
    def gu_matmul(w, io, j):
        ps_gu = cur["gu"]
        for q, (c0, F) in enumerate(GU_CHUNKS):
            pk = ps_gu[q][:, 0:F]
            for k2 in range(KH2):
                nisa.nc_matmul(dst=pk, stationary=xT[io][j][:, 2 * k2:2 * k2 + 2, :],
                               moving=gu_sb[w][:, 2 * k2:2 * k2 + 2, c0:c0 + F],
                               accumulate=k2 > 0, perf_mode=DR)

    def swiglu_evac(w, io, j):
        nisa.tensor_scalar(dst=cgA, data=sg[w], op0=nl.multiply, operand0=sa_[io][j], engine=vec)
        ps_gu = cur["gu"]
        for b in range(KD):
            cgate, cup = b * PMAX, I + b * PMAX
            pg = ps_gu[cgate // PSUM_FMAX][:, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
            pu = ps_gu[cup // PSUM_FMAX][:, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
            bsl = slice(b * PMAX, (b + 1) * PMAX)
            nisa.activation(dst=hg[:, bsl], op=nl.silu, data=pg, scale=cgA[:, b:b + 1])
            nisa.scalar_tensor_tensor(dst=hh[j][:, bsl], data=pu, op0=nl.multiply,
                                      operand0=cgA[:, KD + b:KD + b + 1], op1=nl.multiply, operand1=hg[:, bsl])

    def h_quant(w, io, j):
        nisa.tensor_scalar_reduce(dst=hg, data=hh[j], op0=nl.abs, operand0=0.0,
                                  reduce_op=nl.maximum, reduce_res=amh)
        token_scales(sah, siah, amh, sth)
        nisa.tensor_tensor(dst=saf[j], data1=af[io][j][:, 0:1], data2=sah, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sc_dn[j], data=sd[w], op0=nl.multiply, operand0=saf[j], engine=vec)
        nisa.activation(dst=hq[j], op=nl.copy, data=hh[j], scale=siah)

    def ht_and_down(w, j, out_slot):
        ph = nxt("x")
        for t in range(KD):
            nisa.nc_transpose(dst=ph.ap(pattern=[[WT_X, PMAX], [2, PMAX]], offset=2 * t * PMAX),
                              data=hq[j][:, t * PMAX:(t + 1) * PMAX], engine=pe)
        nisa.activation(dst=hT, op=nl.copy,
                        data=ph.ap(pattern=[[WT_X, PMAX], [2 * PMAX, KD], [2, PMAX]], offset=0))
        for hc in range(NC):
            cs = slice(hc * PSUM_FMAX, (hc + 1) * PSUM_FMAX)
            pd = nxt("dn")
            nisa.nc_matmul(dst=pd, stationary=hT[:, 0:2, :], moving=dn_sb[w][:, 0:2, cs],
                           accumulate=False, perf_mode=DR)
            nisa.nc_matmul(dst=pd, stationary=hT[:, 2:4, :], moving=dn_sb[w][:, 2:4, cs],
                           accumulate=True, perf_mode=DR)
            nisa.nc_matmul(dst=pd, stationary=hT[:, 4, :], moving=dn_sb[w][:, 4, cs],
                           accumulate=True)
            for b in range(4):
                hb = hc * 4 + b
                nisa.tensor_scalar(dst=yb[out_slot][:, hb * PMAX:(hb + 1) * PMAX],
                                   data=pd[:, b * PMAX:(b + 1) * PMAX],
                                   op0=nl.multiply, operand0=sc_dn[j][:, hb:hb + 1], engine=vec)

    def scatter_yb(io, j, out_slot):
        if io_on:
            nisa.dma_copy(dst=rows_ap(buf, afs[io][j][:, 1:2]), src=yb[out_slot])

    # ---- Interleaved 2-block compute unit (zero idle TensorE between blocks!)
    def compute_pair(w, io, nx_io):
        if dma_w:
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H]])
            return
        if dma_all:
            for j in range(2):
                x_probe = xr8[io][j][:, XW_READ - 1:XW_READ] if x8 else xr16[io][j][:, H - 1:H]
                sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H], x_probe, sg[w], sd[w], af[io][j][:, 0:1]])
                scatter_yb(io, j, j)
            return
        fresh()
        gu_matmul(w, io, 0)
        swiglu_evac(w, io, 0)
        gu_matmul(w, io, 1)
        h_quant(w, io, 0)
        if nx_io is not None:
            x_prep_scales(nx_io, 0)
            x_prep_scales(nx_io, 1)
        swiglu_evac(w, io, 1)
        ht_and_down(w, 0, out_slot=0)
        scatter_yb(io, 0, out_slot=0)
        h_quant(w, io, 1)
        if nx_io is not None:
            x_prep_transpose(nx_io, 0)
            x_prep_transpose(nx_io, 1)
        ht_and_down(w, 1, out_slot=1)
        scatter_yb(io, 1, out_slot=1)
        if pe_only:
            sink([yb[0][:, 0:1], yb[1][:, 0:1]])

    # ---- Single-block compute unit (used by S1)
    def compute_single(w, io, j, out_slot, nx_io):
        if dma_w:
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H]])
            return
        if dma_all:
            x_probe = xr8[io][j][:, XW_READ - 1:XW_READ] if x8 else xr16[io][j][:, H - 1:H]
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H], x_probe, sg[w], sd[w], af[io][j][:, 0:1]])
            scatter_yb(io, j, out_slot)
            return
        fresh()
        gu_matmul(w, io, j)
        swiglu_evac(w, io, j)
        h_quant(w, io, j)
        if nx_io is not None:
            x_prep_scales(nx_io, 0)
            x_prep_transpose(nx_io, 0)
        ht_and_down(w, j, out_slot=out_slot)
        scatter_yb(io, j, out_slot=out_slot)
        if pe_only:
            sink([yb[out_slot][:, 0:1]])

    # =========================================================================
    # BUCKET 1: M2 (compact: m2_body + m2_tail1 = 6 GEMM bodies; clamped next prefetch)
    # =========================================================================
    def load_m2(s):
        if not pe_only:
            nisa.dma_copy(dst=we[s],
                          src=m2_e.ap(pattern=[[1, 1], [1, 1]], offset=p * MAX_M2,
                                      scalar_offset=upos[s], indirect_dim=0),
                          dge_mode=hw, engine=sync)
        load_blk_io(s, 0, B_M2 + 0, bpos[s], sync)
        load_blk_io(s, 1, B_M2 + 1, bpos[s], actq)
        load_weights(s, we[s])
        nisa.tensor_scalar(dst=upos[s], data=upos[s], op0=nl.add, operand0=2,
                           op1=nl.minimum, operand1=MAX_M2 - 1, engine=vec)
        nisa.tensor_scalar(dst=bpos[s], data=bpos[s], op0=nl.add, operand0=4,
                           op1=nl.minimum, operand1=2 * MAX_M2 - 2, engine=vec)

    def bucket_m2(_):
        nisa.memset(dst=upos[0], value=0)
        nisa.memset(dst=upos[1], value=1)
        nisa.memset(dst=bpos[0], value=0)
        nisa.memset(dst=bpos[1], value=2)
        load_m2(0)
        if compute_on:
            fresh()
            x_prep_scales(0, 0)
            x_prep_scales(0, 1)
            x_prep_transpose(0, 0)
            x_prep_transpose(0, 1)

        def m2_body(_):
            load_m2(1)
            compute_pair(0, 0, 1)
            load_m2(0)
            compute_pair(1, 1, 0)

        def m2_tail1(_):
            compute_pair(0, 0, None)

        # N_m2 = 2 * (body + t2) + t1 -> r_body = body + t2, r_t1 = t1
        nisa.tensor_tensor(dst=n_tmp, data1=cnt_sb[0:1, 1:2], data2=cnt_sb[0:1, 2:3], op=nl.add, engine=vec)
        nisa.register_load(dst=r_body, src=n_tmp)
        nisa.register_load(dst=r_t1, src=cnt_sb[0:1, 3:4])
        nl.fori_loop(0, r_body, m2_body)
        nl.fori_loop(0, r_t1, m2_tail1)

    nisa.register_load(dst=r_has, src=cnt_sb[0:1, 0:1])
    nl.fori_loop(0, r_has, bucket_m2)

    # =========================================================================
    # BUCKET 2: S1 (compact: s1_body + s1_tail1 = 3 GEMM bodies; clamped next prefetch)
    # =========================================================================
    def load_s1(s):
        if not pe_only:
            nisa.dma_copy(dst=we[s],
                          src=s1_e.ap(pattern=[[1, 1], [1, 1]], offset=p * MAX_S1,
                                      scalar_offset=upos[s], indirect_dim=0),
                          dge_mode=hw, engine=sync)
        load_blk_io(s, 0, B_S1, upos[s], actq)
        load_weights(s, we[s])
        nisa.tensor_scalar(dst=upos[s], data=upos[s], op0=nl.add, operand0=2,
                           op1=nl.minimum, operand1=MAX_S1 - 1, engine=vec)

    def bucket_s1(_):
        nisa.memset(dst=upos[0], value=0)
        nisa.memset(dst=upos[1], value=1)
        load_s1(0)
        if compute_on:
            fresh()
            x_prep_scales(0, 0)
            x_prep_transpose(0, 0)

        def s1_body(_):
            load_s1(1)
            compute_single(0, 0, 0, 0, 1)
            load_s1(0)
            compute_single(1, 1, 0, 1, 0)

        def s1_tail1(_):
            compute_single(0, 0, 0, 0, None)

        nisa.tensor_tensor(dst=n_tmp, data1=cnt_sb[0:1, 5:6], data2=cnt_sb[0:1, 6:7], op=nl.add, engine=vec)
        nisa.register_load(dst=r_body, src=n_tmp)
        nisa.register_load(dst=r_t1, src=cnt_sb[0:1, 7:8])
        nl.fori_loop(0, r_body, s1_body)
        nl.fori_loop(0, r_t1, s1_tail1)

    nisa.register_load(dst=r_has, src=cnt_sb[0:1, 4:5])
    nl.fori_loop(0, r_has, bucket_s1)

    # =========================================================================
    # ZERO TILES + BARRIER + PHASE 2 (compact single loops)
    # =========================================================================
    if io_on:
        zb = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=zb, value=0.0)
        zsb = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        zpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=zpos, value=p * NZR)

        def zero_body(_):
            nisa.dma_copy(dst=zsb, src=zt.ap(pattern=[[1, PMAX], [1, 1]], offset=0,
                                             scalar_offset=zpos, indirect_dim=0),
                          dge_mode=hw, engine=sync)
            nisa.tensor_scalar(dst=zpos, data=zpos, op0=nl.add, operand0=1, engine=vec)
            nisa.dma_copy(dst=rows_ap(buf, zsb), src=zb)

        nisa.register_load(dst=r_zero, src=cnt_sb[0:1, 12:13])
        nl.fori_loop(0, r_zero, zero_body)

        # Both programs write identical zero bytes to buf[ZR] (plan 79 sink_both rule)
        nisa.dma_copy(dst=buf[ZR:ZR + 1, 0:H], src=zb[0:1, 0:H], dge_mode=hw, engine=sync)
        if nprog > 1:
            nisa.core_barrier(data=buf, cores=(0, 1))

        # Phase 2: multi-expert tokens only (BF16 stage reads -> FP32 accumulation -> BF16 out)
        mpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        mix = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        snl = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        snf = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
        jk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=jk, pattern=[[1, K]], offset=0)
        ixf = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        ixm = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        mix_k = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
        ta = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
        tg = (yb[0], yb[1])

        for g, kg in enumerate(k_groups(K)):
            def p2_body(_, kg=kg):
                nisa.dma_copy(dst=mix, src=mt.ap(pattern=[[2, PMAX], [1, 2]], offset=0,
                                                 scalar_offset=mpos, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                nisa.tensor_scalar(dst=mpos, data=mpos, op0=nl.add, operand0=1, engine=vec)
                nisa.dma_copy(dst=snl, src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0,
                                                 vector_offset=mix[:, 1:2], indirect_dim=0))
                nisa.tensor_copy(dst=snf, src=snl, engine=vec)
                nisa.tensor_scalar(dst=ixf[:, 0:kg], data=jk[:, 0:kg], op0=nl.add, operand0=snf[:, 0:1],
                                   op1=nl.subtract, operand1=float(ZR), engine=vec)
                nisa.tensor_scalar(dst=ixm[:, 0:kg], data=jk[:, 0:kg], op0=nl.less, operand0=snf[:, 1:2], engine=vec)
                nisa.tensor_tensor(dst=ixf[:, 0:kg], data1=ixf[:, 0:kg], data2=ixm[:, 0:kg],
                                   op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=mix_k[:, 0:kg], data=ixf[:, 0:kg], op0=nl.add,
                                   operand0=float(ZR), engine=vec)
                nisa.dma_copy(dst=tg[0], src=rows_ap(buf, mix_k[:, 0:1]))
                if dma_all:
                    sink([tg[0][:, H - 1:H]])
                else:
                    nisa.tensor_copy(dst=ta, src=tg[0], engine=vec)
                for i in range(1, kg):
                    tb = tg[i % 2]
                    nisa.dma_copy(dst=tb, src=rows_ap(buf, mix_k[:, i:i + 1]))
                    if dma_all:
                        sink([tb[:, H - 1:H]])
                    else:
                        nisa.tensor_tensor(dst=ta, data1=ta, data2=tb, op=nl.add, engine=vec)
                if not dma_all:
                    nisa.tensor_copy(dst=tg[0], src=ta, engine=act)
                nisa.dma_copy(dst=rows_ap(buf, mix[:, 0:1]), src=tg[0])

            nisa.memset(dst=mpos, value=(p * NG + g) * NMTG)
            nisa.register_load(dst=r_p2, src=cnt_sb[0:1, CNT_FIXED + g:CNT_FIXED + g + 1])
            nl.fori_loop(0, r_p2, p2_body)

    if ablate is not None:
        nisa.tensor_copy(dst=skb, src=sk, engine=vec)
        r0 = p * (T // nprog)
        nisa.dma_copy(dst=buf[r0:r0 + 1, 0:1], src=skb[0:1, 0:1], dge_mode=hw, engine=sync)
    return buf


# Distinct NEFF cache key per variant covering this file AND moe_fp8x8_nki.py (B03 / j171).
def _src_tag() -> str:
    ops_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("moe_prefill_v2_nki.py", "moe_fp8x8_nki.py"):
        h.update((ops_dir / fname).read_bytes())
    return h.hexdigest()[:10]


SRC_TAG = _src_tag()


def _variant(name, **kw):
    def kern(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, hot_meta, blk, tt, zt, mt, cnt, sdim):
        return _prefill_v2(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, hot_meta, blk, tt, zt, mt, cnt, sdim, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_prefill_v2_{name}_{SRC_TAG}"
    return kern


V2_SPECS = {
    "v2_fp8": dict(x_mode="fp8", wlay="v2"),
    "v2_bf16": dict(x_mode="bf16", wlay="v2"),
    "v2_fp8_r1": dict(x_mode="fp8", wlay="r1"),
    "v2_bf16_r1": dict(x_mode="bf16", wlay="r1"),
    "v2_dma": dict(x_mode="fp8", wlay="r1", ablate="dma"),
    "v2_dma_w": dict(x_mode="fp8", wlay="r1", ablate="dma_w"),
    "v2_pe": dict(x_mode="fp8", wlay="r1", ablate="pe"),
}
V2_VARIANTS = {n: _variant(n, **kw) for n, kw in V2_SPECS.items()}
V2_XMODE = {n: kw["x_mode"] for n, kw in V2_SPECS.items()}
V2_WLAY = {n: kw["wlay"] for n, kw in V2_SPECS.items()}
V2_ABLATE = {n: kw.get("ablate") for n, kw in V2_SPECS.items()}
