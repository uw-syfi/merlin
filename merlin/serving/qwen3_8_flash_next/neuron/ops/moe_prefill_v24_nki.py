"""Clean-slate FP8 Prefill MoE V2.4 NKI kernels (`moe_prefill_v24` + `shared_own_nki`, Track B2).

Builds on V2.3 (`moe_prefill_v2_nki.py`, kept untouched as baseline) to cut prefill MoE across BOTH
`EP16 (T=8192, EL=32)` and `EP32 (T=16384, EL=16)`:
  1. K-outer `gu_matmul` (10 vs 30 stationary loads/block) and K-outer 5-PSUM-bank `ht_and_down`
     (3 vs 15 stationary loads/block): 3.5x fewer systolic stationary loads, 100% bit-exact to V2.3.
  2. Dedicated `out_dst[2]` copy before `scatter_yb`: kills the `scatter_yb -> load_m2/s1/m4` WAR stall.
  3. Split `2 x 1280` (<= 2048 cols) SWDGE gathers & scatters in `scatter_yb`, `zero_body`, and `p2_body`.
  4. `zero_mode="static_pre"`: upfront contiguous static (`dge_mode.none`) pre-zero of `buf[0 : T + 256]` +
     `buf[ZR]` + `core_barrier(buf)` before experts -> eliminates the `zero_body` SWDGE loop completely
     (critical at EP32 where ~73% of tokens have 0 local experts = ~47 SWDGE trips/NC!).
  5. Software-pipelined `p2_body`: overlaps stage gather `i` with FP32 accumulation `i - 1`.
  6. Optional `m4=True` 3-bucket schedule (`M4` 4-block weight reuse with guaranteed-even `n_m4_c` -> ZERO
     `m4_tail1` loop, `<= 17` GEMM sites, strictly below V2.2's 20-GEMM compiled bar) for EP32 & hot layers.
  7. Pure-BF16 LNC2 fused shared expert (`shared_own_add_nki` / `shared_own_nki`): keeps all three BF16
     shared weights (`sh_gate`, `sh_up`, `sh_down`, 9.83 MB = 76.8 KB/part) SBUF-resident across chunks and
     fuses `sigmoid(x @ sh_gate_w)` + `(routed + sh).to(bf16)` with ZERO weight re-layout or FP8 quantization.

Neuron SDK 2.33 / Trainium2 safety invariants:
  - B01/B02: zero `nc_n_gather`.
  - B03: distinct `__qualname__` per variant carrying SHA-256 of this module + `moe_fp8x8_nki.py`.
  - B04: one accumulation group per PSUM bank at offset 0; <= 8 PSUM banks live per basic block.
  - B07: every DMA stays at `oob_mode=error` with strictly in-bounds clamped indices and sink rows.
  - B08: zero program-divergent branches; identical dynamic `nl.fori_loop` trip counts on Core 0 & 1.
  - B14: `fresh()` allocates PSUM tiles strictly inside each basic block; int operands on `i32` `tensor_scalar`.
  - B15: `double_row` FP8xFP8 only at moving `F >= 256`; no odd-width BF16 `nc_matmul`.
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
CNT_FIXED = 14


def k_groups(K: int) -> tuple:
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


def _prefill_v24(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, m4_e, blk, tt, zt, mt, cnt, sdim,
                 x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=False,
                 k_outer=True, decouple_dst=True, p2_pipe=True, ovl=False, ablate=None):
    T = x.shape[0]
    PW = x.shape[1]
    H = s_dn.shape[1] * PMAX
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    KDa = (KD + 1) // 2
    C2, I2 = 2 * KD, 2 * I
    NC = H // PSUM_FMAX
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0

    MAX_M2 = m2_e.shape[0] // nprog
    MAX_S1 = s1_e.shape[0] // nprog
    MAX_M4 = (m4_e.shape[0] // nprog) if m4 else 1
    MAX_BLK = blk.shape[0] // nprog
    B_M4 = 0
    B_M2 = 4 * MAX_M4 if m4 else 0
    B_S1 = B_M2 + 2 * MAX_M2
    NZR = zt.shape[0] // nprog
    NMT = mt.shape[0] // nprog
    K = cnt.shape[1] - CNT_FIXED
    NG = len(k_groups(K))
    NMTG = NMT // NG
    NMB = sdim.shape[1]
    TT = T * (EL + 1)

    x8 = x_mode == "fp8"
    XW_READ = H // 2 + 2
    dma_all, dma_w, pe_only = ablate == "dma", ablate == "dma_w", ablate == "pe"
    compute_on = ablate in (None, "pe")
    io_on = ablate in (None, "dma")
    static_pre = zero_mode == "static_pre"

    kernel_assert(x_mode in ("fp8", "bf16") and wlay in ("v2", "r1")
                  and zero_mode in ("swdge_s2", "static_pre")
                  and ablate in (None, "dma", "dma_w", "pe"),
                  f"x_mode {x_mode} wlay {wlay} zero_mode {zero_mode} ablate {ablate}")
    kernel_assert((x8 and PW >= XW_READ) or ((not x8) and PW == H), f"x shape ({T}, {PW}) for x_mode={x_mode}")
    kernel_assert(H % PSUM_FMAX == 0 and NC <= 5 and I == 5 * PMAX and KH % 2 == 0,
                  f"H % 512 == 0, H <= 2560, I = 640: {H}, {I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_down.shape) == (EL, I * H), "weights [E_L, ...]")
    kernel_assert(tuple(s_gu.shape) == (EL, C2) and tuple(s_dn.shape) == (EL, KH), "scales [E_L, 2I/128] / [E_L, H/128]")
    kernel_assert(tuple(m2_e.shape) == (nprog * MAX_M2, 1) and tuple(s1_e.shape) == (nprog * MAX_S1, 1)
                  and ((m4 and tuple(m4_e.shape) == (nprog * MAX_M4, 1) and MAX_M4 >= 2)
                       or ((not m4) and m4_e.shape[0] >= 1))
                  and tuple(blk.shape) == (nprog * MAX_BLK, PMAX, 2)
                  and MAX_M2 >= 2 and MAX_S1 >= 2 and B_S1 + MAX_S1 <= MAX_BLK, "m4_e / m2_e / s1_e / blk shapes")
    kernel_assert(tuple(tt.shape) == (TT + nprog * PMAX + 1, 2) and tuple(zt.shape) == (nprog * NZR, PMAX)
                  and tuple(mt.shape) == (nprog * NMT, PMAX, 2) and sdim.shape[0] == 1
                  and K >= 2 and NMT == NG * NMTG and T % (nprog * PMAX) == 0, "tt / zt / mt / cnt / sdim shapes")
    kernel_assert(2 * KD * PMAX <= WT_X, "h^T must fit one FP8 transpose PSUM bank")
    kernel_assert((not ovl) or (decouple_dst and p2_pipe), "ovl requires decouple_dst and p2_pipe")

    fp8, bf16, f32, i32 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.int32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    hw, st = nisa.dge_mode.hwdge, nisa.dge_mode.none
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    # Unified BF16 output + stage buffer
    ZR = T + (nprog + NMB) * PMAX
    buf = nl.ndarray((ZR + 1, H), dtype=bf16, buffer=nl.shared_hbm)

    # Joint count row (identical on Core 0 & Core 1 -> guaranteed LNC2 lockstep)
    NCNT = CNT_FIXED + K
    cnt_sb = nl.ndarray((1, NCNT), dtype=i32, buffer=nl.sbuf)
    if static_pre:
        nisa.dma_copy(dst=cnt_sb, src=cnt[0:1, 0:NCNT], dge_mode=st)
    else:
        nisa.dma_copy(dst=cnt_sb, src=cnt[0:1, 0:NCNT], dge_mode=hw, engine=sync)

    # ---- Optional upfront static contiguous pre-zero of buf[0 : T + 256] + buf[ZR]
    if io_on and static_pre:
        zb_pre = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=zb_pre, value=0.0)
        TH_OUT = (T + nprog * PMAX) // nprog
        N_ZBLK = TH_OUT // PMAX
        for zi in range(N_ZBLK):
            rz = p * TH_OUT + zi * PMAX
            nisa.dma_copy(dst=buf[rz:rz + PMAX, 0:H], src=zb_pre, dge_mode=st)
        # Both programs write identical zero bytes to buf[ZR] (plan 79 sink_both)
        nisa.dma_copy(dst=buf[ZR:ZR + 1, 0:H], src=zb_pre[0:1, 0:H], dge_mode=st)
        if nprog > 1:
            nisa.core_barrier(data=buf, cores=(0, 1))

    # ---- SBUF allocations (all before loops; ~133 KB/part fp8 mode)
    gu_sb = [nl.ndarray((PMAX, KH, I2), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    sg = [nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sd = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    upos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    bpos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    we = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    n_tmp = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

    bix = [[nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    afs = [[nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    af = [[afs[io][j].view(f32) for j in range(2)] for io in range(2)]
    sa_ = [[nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    xT = [[nl.ndarray((PMAX, KH, PMAX), dtype=fp8, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
    out_dst = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)] if decouple_dst else None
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

    yb = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    if ablate is not None:
        sk = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sk8 = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)
        skb = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)
        nisa.memset(dst=sk8, value=0.0)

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
        if decouple_dst:
            nisa.memset(dst=out_dst[j], value=0)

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

    r_has, r_body, r_t1 = (nisa.register_alloc() for _ in range(3))
    r_zero, r_p2 = nisa.register_alloc(), nisa.register_alloc()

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

    def rows_ap(t, col, w=H, stride=None, col_off=0):
        st_ = w if stride is None else stride
        return t.ap(pattern=[[st_, PMAX], [1, w]], offset=col_off, vector_offset=col, indirect_dim=0)

    def scatter_buf(src_sb, col):
        if swdge_s2 and H > 1280:
            H2 = H // 2
            nisa.dma_copy(dst=rows_ap(buf, col, w=H2, stride=H, col_off=0), src=src_sb[:, 0:H2])
            nisa.dma_copy(dst=rows_ap(buf, col, w=H2, stride=H, col_off=H2), src=src_sb[:, H2:H])
        else:
            nisa.dma_copy(dst=rows_ap(buf, col), src=src_sb)

    def gather_buf(dst_sb, col):
        if swdge_s2 and H > 1280:
            H2 = H // 2
            nisa.dma_copy(dst=dst_sb[:, 0:H2], src=rows_ap(buf, col, w=H2, stride=H, col_off=0))
            nisa.dma_copy(dst=dst_sb[:, H2:H], src=rows_ap(buf, col, w=H2, stride=H, col_off=H2))
        else:
            nisa.dma_copy(dst=dst_sb, src=rows_ap(buf, col))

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

    # ---- Per-block I/O: blk row -> x gather + tt gather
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

    def load_m4_pair(io, off_j, bp_s):
        load_blk_io(io, 0, B_M4 + off_j + 0, bpos[bp_s], sync)
        load_blk_io(io, 1, B_M4 + off_j + 1, bpos[bp_s], actq)
        if off_j == 2:
            nisa.tensor_scalar(dst=bpos[bp_s], data=bpos[bp_s], op0=nl.add, operand0=8,
                               op1=nl.minimum, operand1=4 * MAX_M4 - 4, engine=vec)

    def load_m2_io(s):
        load_blk_io(s, 0, B_M2 + 0, bpos[s], sync)
        load_blk_io(s, 1, B_M2 + 1, bpos[s], actq)
        nisa.tensor_scalar(dst=bpos[s], data=bpos[s], op0=nl.add, operand0=4,
                           op1=nl.minimum, operand1=2 * MAX_M2 - 2, engine=vec)

    def load_s1_io(s):
        load_blk_io(s, 0, B_S1, bpos[s], actq)
        nisa.tensor_scalar(dst=bpos[s], data=bpos[s], op0=nl.add, operand0=2,
                           op1=nl.minimum, operand1=MAX_S1 - 1, engine=vec)

    def _run_pf(pf_kind, pf_a, pf_b, pf_c):
        if pf_kind == "m2":
            load_m2_io(pf_a)
        elif pf_kind == "s1":
            load_s1_io(pf_a)
        elif pf_kind == "m4":
            load_m4_pair(pf_a, pf_b, pf_c)

    # ---- Split x preparation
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

    # ---- gu_matmul: K-outer (10 stationary loads) vs V2.3 N-outer (30 loads)
    def gu_matmul(w, io, j):
        ps_gu = cur["gu"]
        if k_outer:
            for k2 in range(KH2):
                st_x = xT[io][j][:, 2 * k2:2 * k2 + 2, :]
                for q, (c0, F) in enumerate(GU_CHUNKS):
                    nisa.nc_matmul(dst=ps_gu[q][:, 0:F], stationary=st_x,
                                   moving=gu_sb[w][:, 2 * k2:2 * k2 + 2, c0:c0 + F],
                                   accumulate=k2 > 0, perf_mode=DR)
        else:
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

    def h_quant(w, io, j, out_slot):
        if decouple_dst:
            nisa.tensor_copy(dst=out_dst[out_slot], src=afs[io][j][:, 1:2], engine=vec)
        nisa.tensor_scalar_reduce(dst=hg, data=hh[j], op0=nl.abs, operand0=0.0,
                                  reduce_op=nl.maximum, reduce_res=amh)
        token_scales(sah, siah, amh, sth)
        nisa.tensor_tensor(dst=saf[j], data1=af[io][j][:, 0:1], data2=sah, op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sc_dn[j], data=sd[w], op0=nl.multiply, operand0=saf[j], engine=vec)
        nisa.activation(dst=hq[j], op=nl.copy, data=hh[j], scale=siah)

    # ---- ht_and_down: K-outer 5-PSUM-bank vs V2.3 rolling 3-bank overlap
    def ht_and_down(w, j, out_slot):
        ph = nxt("x")
        for t in range(KD):
            nisa.nc_transpose(dst=ph.ap(pattern=[[WT_X, PMAX], [2, PMAX]], offset=2 * t * PMAX),
                              data=hq[j][:, t * PMAX:(t + 1) * PMAX], engine=pe)
        nisa.activation(dst=hT, op=nl.copy,
                        data=ph.ap(pattern=[[WT_X, PMAX], [2 * PMAX, KD], [2, PMAX]], offset=0))
        if k_outer:
            ps_dn5 = (cur["dn"][0], cur["dn"][1], cur["dn"][2], cur["gu"][0], cur["gu"][1])
            for hc in range(NC):
                cs = slice(hc * PSUM_FMAX, (hc + 1) * PSUM_FMAX)
                nisa.nc_matmul(dst=ps_dn5[hc], stationary=hT[:, 0:2, :], moving=dn_sb[w][:, 0:2, cs],
                               accumulate=False, perf_mode=DR)
            for hc in range(NC):
                cs = slice(hc * PSUM_FMAX, (hc + 1) * PSUM_FMAX)
                nisa.nc_matmul(dst=ps_dn5[hc], stationary=hT[:, 2:4, :], moving=dn_sb[w][:, 2:4, cs],
                               accumulate=True, perf_mode=DR)
            for hc in range(NC):
                cs = slice(hc * PSUM_FMAX, (hc + 1) * PSUM_FMAX)
                nisa.nc_matmul(dst=ps_dn5[hc], stationary=hT[:, 4, :], moving=dn_sb[w][:, 4, cs],
                               accumulate=True)
                for b in range(4):
                    hb = hc * 4 + b
                    nisa.tensor_scalar(dst=yb[out_slot][:, hb * PMAX:(hb + 1) * PMAX],
                                       data=ps_dn5[hc][:, b * PMAX:(b + 1) * PMAX],
                                       op0=nl.multiply, operand0=sc_dn[j][:, hb:hb + 1], engine=vec)
        else:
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
            scatter_buf(yb[out_slot], out_dst[out_slot] if decouple_dst else afs[io][j][:, 1:2])

    # ---- Interleaved 2-block compute unit
    def compute_pair(w, io, nx_io, pf_kind="", pf_a=0, pf_b=0, pf_c=0):
        if dma_w:
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H]])
            return
        if dma_all:
            for j in range(2):
                x_probe = xr8[io][j][:, XW_READ - 1:XW_READ] if x8 else xr16[io][j][:, H - 1:H]
                sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H], x_probe, sg[w], sd[w], af[io][j][:, 0:1]])
                if decouple_dst:
                    nisa.tensor_copy(dst=out_dst[j], src=afs[io][j][:, 1:2], engine=vec)
                scatter_yb(io, j, j)
            _run_pf(pf_kind, pf_a, pf_b, pf_c)
            return
        fresh()
        gu_matmul(w, io, 0)
        swiglu_evac(w, io, 0)
        gu_matmul(w, io, 1)
        h_quant(w, io, 0, out_slot=0)
        if nx_io is not None:
            x_prep_scales(nx_io, 0)
            x_prep_scales(nx_io, 1)
        swiglu_evac(w, io, 1)
        ht_and_down(w, 0, out_slot=0)
        scatter_yb(io, 0, 0)
        h_quant(w, io, 1, out_slot=1)
        _run_pf(pf_kind, pf_a, pf_b, pf_c)
        if nx_io is not None:
            x_prep_transpose(nx_io, 0)
            x_prep_transpose(nx_io, 1)
        ht_and_down(w, 1, out_slot=1)
        scatter_yb(io, 1, 1)
        if pe_only:
            sink([yb[0][:, 0:1], yb[1][:, 0:1]])

    # ---- Single-block compute unit (S1)
    def compute_single(w, io, j, out_slot, nx_io, pf_kind="", pf_a=0, pf_b=0, pf_c=0):
        if dma_w:
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H]])
            return
        if dma_all:
            x_probe = xr8[io][j][:, XW_READ - 1:XW_READ] if x8 else xr16[io][j][:, H - 1:H]
            sink([gu_sb[w][:, :, I2 - 1:I2], dn_sb[w][:, :, H - 1:H], x_probe, sg[w], sd[w], af[io][j][:, 0:1]])
            if decouple_dst:
                nisa.tensor_copy(dst=out_dst[out_slot], src=afs[io][j][:, 1:2], engine=vec)
            scatter_yb(io, j, out_slot)
            _run_pf(pf_kind, pf_a, pf_b, pf_c)
            return
        fresh()
        gu_matmul(w, io, j)
        swiglu_evac(w, io, j)
        h_quant(w, io, j, out_slot=out_slot)
        _run_pf(pf_kind, pf_a, pf_b, pf_c)
        if nx_io is not None:
            x_prep_scales(nx_io, 0)
            x_prep_transpose(nx_io, 0)
        ht_and_down(w, j, out_slot=out_slot)
        scatter_yb(io, j, out_slot)
        if pe_only:
            sink([yb[out_slot][:, 0:1]])

    # =========================================================================
    # OPTIONAL BUCKET 0: M4 (4 blocks per weight load; n_m4_c guaranteed EVEN -> ZERO m4_tail1!)
    # =========================================================================
    if m4:
        def load_m4_w(s):
            if not pe_only:
                nisa.dma_copy(dst=we[s],
                              src=m4_e.ap(pattern=[[1, 1], [1, 1]], offset=p * MAX_M4,
                                          scalar_offset=upos[s], indirect_dim=0),
                              dge_mode=hw, engine=sync)
            load_weights(s, we[s])
            nisa.tensor_scalar(dst=upos[s], data=upos[s], op0=nl.add, operand0=2,
                               op1=nl.minimum, operand1=MAX_M4 - 1, engine=vec)

        def bucket_m4(_):
            nisa.memset(dst=upos[0], value=0)
            nisa.memset(dst=upos[1], value=1)
            nisa.memset(dst=bpos[0], value=0)
            nisa.memset(dst=bpos[1], value=4)
            load_m4_w(0)
            load_m4_pair(0, 0, 0)
            if ovl:
                load_m4_pair(1, 2, 0)
            if compute_on:
                fresh()
                x_prep_scales(0, 0)
                x_prep_scales(0, 1)
                x_prep_transpose(0, 0)
                x_prep_transpose(0, 1)

            pf_k = "m4" if ovl else ""

            def m4_body(_):
                if not ovl:
                    load_m4_pair(1, 2, 0)
                load_m4_w(1)
                compute_pair(0, 0, 1, pf_k, 0, 0, 1)
                if not ovl:
                    load_m4_pair(0, 0, 1)
                compute_pair(0, 1, 0, pf_k, 1, 2, 1)
                if not ovl:
                    load_m4_pair(1, 2, 1)
                load_m4_w(0)
                compute_pair(1, 0, 1, pf_k, 0, 0, 0)
                if not ovl:
                    load_m4_pair(0, 0, 0)
                compute_pair(1, 1, 0, pf_k, 1, 2, 0)

            nisa.tensor_tensor(dst=n_tmp, data1=cnt_sb[0:1, 9:10], data2=cnt_sb[0:1, 10:11], op=nl.add, engine=vec)
            nisa.register_load(dst=r_body, src=n_tmp)
            nl.fori_loop(0, r_body, m4_body)

        nisa.register_load(dst=r_has, src=cnt_sb[0:1, 8:9])
        nl.fori_loop(0, r_has, bucket_m4)

    # =========================================================================
    # BUCKET 1: M2 (2 blocks per weight load)
    # =========================================================================
    def load_m2_w(s):
        if not pe_only:
            nisa.dma_copy(dst=we[s],
                          src=m2_e.ap(pattern=[[1, 1], [1, 1]], offset=p * MAX_M2,
                                      scalar_offset=upos[s], indirect_dim=0),
                          dge_mode=hw, engine=sync)
        load_weights(s, we[s])
        nisa.tensor_scalar(dst=upos[s], data=upos[s], op0=nl.add, operand0=2,
                           op1=nl.minimum, operand1=MAX_M2 - 1, engine=vec)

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
        if ovl:
            load_m2_w(0)
            load_m2_io(0)
            load_m2_io(1)
        else:
            load_m2(0)
        if compute_on:
            fresh()
            x_prep_scales(0, 0)
            x_prep_scales(0, 1)
            x_prep_transpose(0, 0)
            x_prep_transpose(0, 1)

        pf_k = "m2" if ovl else ""

        def m2_body(_):
            if ovl:
                load_m2_w(1)
            else:
                load_m2(1)
            compute_pair(0, 0, 1, pf_k, 0)
            if ovl:
                load_m2_w(0)
            else:
                load_m2(0)
            compute_pair(1, 1, 0, pf_k, 1)

        def m2_tail1(_):
            compute_pair(0, 0, None)

        nisa.tensor_tensor(dst=n_tmp, data1=cnt_sb[0:1, 1:2], data2=cnt_sb[0:1, 2:3], op=nl.add, engine=vec)
        nisa.register_load(dst=r_body, src=n_tmp)
        nisa.register_load(dst=r_t1, src=cnt_sb[0:1, 3:4])
        nl.fori_loop(0, r_body, m2_body)
        nl.fori_loop(0, r_t1, m2_tail1)

    nisa.register_load(dst=r_has, src=cnt_sb[0:1, 0:1])
    nl.fori_loop(0, r_has, bucket_m2)

    # =========================================================================
    # BUCKET 2: S1 (1 block per weight load)
    # =========================================================================
    def load_s1_w(s):
        if not pe_only:
            nisa.dma_copy(dst=we[s],
                          src=s1_e.ap(pattern=[[1, 1], [1, 1]], offset=p * MAX_S1,
                                      scalar_offset=upos[s], indirect_dim=0),
                          dge_mode=hw, engine=sync)
        load_weights(s, we[s])
        nisa.tensor_scalar(dst=upos[s], data=upos[s], op0=nl.add, operand0=2,
                           op1=nl.minimum, operand1=MAX_S1 - 1, engine=vec)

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
        if ovl:
            nisa.memset(dst=bpos[0], value=0)
            nisa.memset(dst=bpos[1], value=1)
            load_s1_w(0)
            load_s1_io(0)
            load_s1_io(1)
        else:
            load_s1(0)
        if compute_on:
            fresh()
            x_prep_scales(0, 0)
            x_prep_transpose(0, 0)

        pf_k = "s1" if ovl else ""

        def s1_body(_):
            if ovl:
                load_s1_w(1)
            else:
                load_s1(1)
            compute_single(0, 0, 0, 0, 1, pf_k, 0)
            if ovl:
                load_s1_w(0)
            else:
                load_s1(0)
            compute_single(1, 1, 0, 1, 0, pf_k, 1)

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
    # ZERO TILES (if not static_pre) + BARRIER + PIPELINED PHASE 2
    # =========================================================================
    if io_on:
        if not static_pre:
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
                scatter_buf(zb, zsb)

            nisa.register_load(dst=r_zero, src=cnt_sb[0:1, 12:13])
            nl.fori_loop(0, r_zero, zero_body)
            nisa.dma_copy(dst=buf[ZR:ZR + 1, 0:H], src=zb[0:1, 0:H], dge_mode=hw, engine=sync)

        if nprog > 1:
            nisa.core_barrier(data=buf, cores=(0, 1))

        # Phase 2: software-pipelined BF16 stage reads (2x1280 SWDGE) -> FP32 sum -> BF16 out
        mpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        mix = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        snl = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)
        mix_nxt = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) if ovl else None
        snl_nxt = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf) if ovl else None
        if ovl:
            for t_init in (mpos, mix, snl, mix_nxt, snl_nxt):
                nisa.memset(dst=t_init, value=0)
        snf = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
        jk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=jk, pattern=[[1, K]], offset=0)
        ixf = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        ixm = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        mix_k = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)
        ta = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
        tg = (yb[0], yb[1])

        for g, kg in enumerate(k_groups(K)):
            def p2_body(_, kg=kg, g=g):
                if ovl:
                    nisa.tensor_copy(dst=mix, src=mix_nxt, engine=vec)
                    nisa.tensor_copy(dst=snl, src=snl_nxt, engine=vec)
                    nisa.dma_copy(dst=mix_nxt, src=mt.ap(pattern=[[2, PMAX], [1, 2]],
                                                         offset=(p * NG + g) * NMTG * PMAX * 2,
                                                         scalar_offset=mpos, indirect_dim=0),
                                  dge_mode=hw, engine=sync)
                    nisa.tensor_scalar(dst=mpos, data=mpos, op0=nl.add, operand0=1,
                                       op1=nl.minimum, operand1=NMTG - 1, engine=vec)
                else:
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
                if p2_pipe:
                    # Software-pipelined gather[i] || fp32-accumulate[i-1] (kg >= 2 always)
                    gather_buf(tg[0], mix_k[:, 0:1])
                    if ovl:
                        nisa.dma_copy(dst=snl_nxt, src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0,
                                                             vector_offset=mix_nxt[:, 1:2], indirect_dim=0))
                    if dma_all:
                        sink([tg[0][:, H - 1:H]])
                    for i in range(1, kg):
                        gather_buf(tg[i % 2], mix_k[:, i:i + 1])
                        if dma_all:
                            sink([tg[i % 2][:, H - 1:H]])
                        elif i == 1:
                            nisa.tensor_copy(dst=ta, src=tg[0], engine=vec)
                        else:
                            nisa.tensor_tensor(dst=ta, data1=ta, data2=tg[(i - 1) % 2], op=nl.add, engine=vec)
                    if not dma_all:
                        nisa.tensor_tensor(dst=ta, data1=ta, data2=tg[(kg - 1) % 2], op=nl.add, engine=vec)
                        nisa.tensor_copy(dst=tg[0], src=ta, engine=act)
                else:
                    # Exact V2.3 ping-pong tg[i % 2] (avoids VectorE add -> next gather WAR stall!)
                    gather_buf(tg[0], mix_k[:, 0:1])
                    if dma_all:
                        sink([tg[0][:, H - 1:H]])
                    else:
                        nisa.tensor_copy(dst=ta, src=tg[0], engine=vec)
                    for i in range(1, kg):
                        tb = tg[i % 2]
                        gather_buf(tb, mix_k[:, i:i + 1])
                        if dma_all:
                            sink([tb[:, H - 1:H]])
                        else:
                            nisa.tensor_tensor(dst=ta, data1=ta, data2=tb, op=nl.add, engine=vec)
                    if not dma_all:
                        nisa.tensor_copy(dst=tg[0], src=ta, engine=act)
                scatter_buf(tg[0], mix[:, 0:1])

            if ovl:
                nisa.memset(dst=mpos, value=0)
                nisa.dma_copy(dst=mix_nxt, src=mt.ap(pattern=[[2, PMAX], [1, 2]],
                                                     offset=(p * NG + g) * NMTG * PMAX * 2,
                                                     scalar_offset=mpos, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                nisa.tensor_scalar(dst=mpos, data=mpos, op0=nl.add, operand0=1,
                                   op1=nl.minimum, operand1=NMTG - 1, engine=vec)
                nisa.dma_copy(dst=snl_nxt, src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0,
                                                     vector_offset=mix_nxt[:, 1:2], indirect_dim=0))
            else:
                nisa.memset(dst=mpos, value=(p * NG + g) * NMTG)
            nisa.register_load(dst=r_p2, src=cnt_sb[0:1, CNT_FIXED + g:CNT_FIXED + g + 1])
            nl.fori_loop(0, r_p2, p2_body)

    if ablate is not None:
        nisa.tensor_copy(dst=skb, src=sk, engine=vec)
        r0 = p * (T // nprog)
        nisa.dma_copy(dst=buf[r0:r0 + 1, 0:1], src=skb[0:1, 0:1], dge_mode=st)
    return buf


# ==================================================================================================== Pure-BF16 Shared Own
def _shared_own_nki(x, routed, sh_gate, sh_up, sh_down, sh_gate_w, add_routed=True):
    """Pure-BF16 LNC2 fused shared expert on rank's own S rows (S % 256 == 0, H % 128 == 0, Is % 128 == 0):
    `sigmoid(x.float() @ sh_gate_w.float().t()) * ((silu(x @ sh_gate) * (x @ sh_up)) @ sh_down)`
    optionally fused with `(routed.float() + sh.float()).to(bf16)` (`add_routed=True`).
    Zero weight re-layout, zero FP8 weight quantization (CONTRACT-agentx.md compliant), SBUF-resident weights."""
    S, H = x.shape
    Is = sh_gate.shape[1]
    KH, KD = H // PMAX, Is // PMAX
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    SP = S // nprog
    NBLK = SP // PMAX
    sh_chunks = [(c0, min(PSUM_FMAX, Is - c0)) for c0 in range(0, Is, PSUM_FMAX)]
    dn_chunks = [(c0, min(PSUM_FMAX, H - c0)) for c0 in range(0, H, PSUM_FMAX)]
    kernel_assert(S % (nprog * PMAX) == 0 and H % PMAX == 0 and Is % PMAX == 0
                  and len(sh_chunks) <= 2 and len(dn_chunks) <= 5
                  and tuple(sh_gate.shape) == (H, Is) and tuple(sh_up.shape) == (H, Is)
                  and tuple(sh_down.shape) == (Is, H) and tuple(sh_gate_w.shape) == (1, H)
                  and ((not add_routed) or tuple(routed.shape) == (S, H)),
                  f"shared_own_nki shapes: x={tuple(x.shape)} sh_gate={tuple(sh_gate.shape)}")

    bf16, f32 = nl.bfloat16, nl.float32
    st = nisa.dge_mode.none
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    out = nl.ndarray((S, H), dtype=bf16, buffer=nl.shared_hbm)

    # Load all pure-BF16 weights ONCE via static DMA (~76.8 KB/part at H=2560, Is=640)
    wg = nl.ndarray((PMAX, KH, Is), dtype=bf16, buffer=nl.sbuf)
    wu = nl.ndarray((PMAX, KH, Is), dtype=bf16, buffer=nl.sbuf)
    wd = nl.ndarray((PMAX, KD, H), dtype=bf16, buffer=nl.sbuf)
    gw_128 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wg, src=sh_gate.ap(pattern=[[Is, PMAX], [PMAX * Is, KH], [1, Is]], offset=0), dge_mode=st)
    nisa.dma_copy(dst=wu, src=sh_up.ap(pattern=[[Is, PMAX], [PMAX * Is, KH], [1, Is]], offset=0), dge_mode=st)
    nisa.dma_copy(dst=wd, src=sh_down.ap(pattern=[[H, PMAX], [PMAX * H, KD], [1, H]], offset=0), dge_mode=st)
    nisa.dma_copy(dst=gw_128, src=sh_gate_w.ap(pattern=[[0, PMAX], [1, H]], offset=0), dge_mode=st)

    xr = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    rr = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if add_routed else None
    xT = nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf)
    tmp_g = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    g_logit = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    g_sig = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    hg_b = nl.ndarray((PMAX, Is), dtype=bf16, buffer=nl.sbuf)
    hg_s = nl.ndarray((PMAX, Is), dtype=f32, buffer=nl.sbuf)
    hu_b = nl.ndarray((PMAX, Is), dtype=bf16, buffer=nl.sbuf)
    h_b = nl.ndarray((PMAX, Is), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((PMAX, KD, PMAX), dtype=bf16, buffer=nl.sbuf)
    yd_b = nl.ndarray((PMAX, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf)
    sh_f = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.sbuf)
    out_sb = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    TPB = 8  # 8 x 128 BF16 transposes per 2 KiB PSUM bank
    if NBLK > 0:
        r0_0 = p * SP
        nisa.dma_copy(dst=xr[0], src=x[r0_0:r0_0 + PMAX, 0:H], dge_mode=st)
        if add_routed:
            nisa.dma_copy(dst=rr[0], src=routed[r0_0:r0_0 + PMAX, 0:H], dge_mode=st)

    for c in range(NBLK):
        s = c % 2
        r0 = p * SP + c * PMAX
        if c + 1 < NBLK:
            r0_n = p * SP + (c + 1) * PMAX
            nisa.dma_copy(dst=xr[(c + 1) % 2], src=x[r0_n:r0_n + PMAX, 0:H], dge_mode=st)
            if add_routed:
                nisa.dma_copy(dst=rr[(c + 1) % 2], src=routed[r0_n:r0_n + PMAX, 0:H], dge_mode=st)

        # Transpose x chunk -> xT [128, KH, 128]
        for k0 in range(0, KH, TPB):
            n = min(TPB, KH - k0)
            pt = nl.ndarray((PMAX, TPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(n):
                nisa.nc_transpose(dst=pt[:, j, :], data=xr[s][:, (k0 + j) * PMAX:(k0 + j + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=xT[:, k0:k0 + n, :], src=pt[:, 0:n, :], engine=act)

        # K-outer gate + up matmuls overlapped with VectorE/ScalarE sh_gate_w sigmoid
        ps_g = [nl.ndarray((PMAX, F), dtype=f32, buffer=nl.psum) for _, F in sh_chunks]
        ps_u = [nl.ndarray((PMAX, F), dtype=f32, buffer=nl.psum) for _, F in sh_chunks]
        kh_mid = KH // 2
        for k in range(kh_mid):
            st_x = xT[:, k, :]
            for qi, (c0, F) in enumerate(sh_chunks):
                nisa.nc_matmul(dst=ps_g[qi], stationary=st_x, moving=wg[:, k, c0:c0 + F], accumulate=k > 0)
                nisa.nc_matmul(dst=ps_u[qi], stationary=st_x, moving=wu[:, k, c0:c0 + F], accumulate=k > 0)
        nisa.tensor_tensor(dst=tmp_g, data1=xr[s], data2=gw_128, op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=g_logit, op=nl.add, data=tmp_g, axis=1)
        nisa.activation(dst=g_sig, op=nl.sigmoid, data=g_logit)
        for k in range(kh_mid, KH):
            st_x = xT[:, k, :]
            for qi, (c0, F) in enumerate(sh_chunks):
                nisa.nc_matmul(dst=ps_g[qi], stationary=st_x, moving=wg[:, k, c0:c0 + F], accumulate=k > 0)
                nisa.nc_matmul(dst=ps_u[qi], stationary=st_x, moving=wu[:, k, c0:c0 + F], accumulate=k > 0)

        for qi, (c0, F) in enumerate(sh_chunks):
            nisa.tensor_copy(dst=hg_b[:, c0:c0 + F], src=ps_g[qi], engine=vec)
            nisa.tensor_copy(dst=hu_b[:, c0:c0 + F], src=ps_u[qi], engine=act)
        nisa.activation(dst=hg_s, op=nl.silu, data=hg_b)
        nisa.tensor_tensor(dst=h_b, data1=hg_s, data2=hu_b, op=nl.multiply, engine=vec)

        # Transpose h_b -> hT [128, KD, 128]
        ph = nl.ndarray((PMAX, KD, PMAX), dtype=bf16, buffer=nl.psum)
        for t in range(KD):
            nisa.nc_transpose(dst=ph[:, t, :], data=h_b[:, t * PMAX:(t + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=hT, src=ph, engine=act)

        # K-outer down matmul -> sigmoid gate -> optional routed add -> BF16 store
        ps_d = [nl.ndarray((PMAX, F), dtype=f32, buffer=nl.psum) for _, F in dn_chunks]
        for k in range(KD):
            st_h = hT[:, k, :]
            for qi, (c0, F) in enumerate(dn_chunks):
                nisa.nc_matmul(dst=ps_d[qi], stationary=st_h, moving=wd[:, k, c0:c0 + F], accumulate=k > 0)
        for qi, (c0, F) in enumerate(dn_chunks):
            nisa.tensor_copy(dst=yd_b[:, 0:F], src=ps_d[qi], engine=act)
            nisa.tensor_scalar(dst=sh_f[:, 0:F], data=yd_b[:, 0:F], op0=nl.multiply, operand0=g_sig, engine=vec)
            if add_routed:
                nisa.tensor_tensor(dst=out_sb[s][:, c0:c0 + F], data1=rr[s][:, c0:c0 + F],
                                   data2=sh_f[:, 0:F], op=nl.add, engine=vec)
            else:
                nisa.tensor_copy(dst=out_sb[s][:, c0:c0 + F], src=sh_f[:, 0:F], engine=vec)
        nisa.dma_copy(dst=out[r0:r0 + PMAX, 0:H], src=out_sb[s], dge_mode=st)
    return out


# Distinct NEFF cache key per variant covering this file AND moe_fp8x8_nki.py (B03 / j171).
def _src_tag() -> str:
    ops_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("moe_prefill_v24_nki.py", "moe_fp8x8_nki.py"):
        h.update((ops_dir / fname).read_bytes())
    return h.hexdigest()[:10]


SRC_TAG = _src_tag()


def _variant(name, **kw):
    def kern(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, m4_e, blk, tt, zt, mt, cnt, sdim):
        return _prefill_v24(x, w_gu, s_gu, w_down, s_dn, m2_e, s1_e, m4_e, blk, tt, zt, mt, cnt, sdim, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_prefill_v24_{name}_{SRC_TAG}"
    return kern


def _shared_variant(name, add_routed=True):
    if add_routed:
        def kern(x, routed, sh_gate, sh_up, sh_down, sh_gate_w):
            return _shared_own_nki(x, routed, sh_gate, sh_up, sh_down, sh_gate_w, add_routed=True)
    else:
        def kern(x, sh_gate, sh_up, sh_down, sh_gate_w):
            return _shared_own_nki(x, x, sh_gate, sh_up, sh_down, sh_gate_w, add_routed=False)

    kern.__name__ = kern.__qualname__ = f"moe_prefill_v24_{name}_{SRC_TAG}"
    return kern


V24_SPECS = {
    "v24_r1": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=False),
    "v24_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=False),
    "v24_m4_r1": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=True),
    "v24_m4_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=True),
    "v24_pre_v2": dict(x_mode="fp8", wlay="v2", zero_mode="static_pre", swdge_s2=True, m4=False),
    "v24_bf16_pre_r1": dict(x_mode="bf16", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=False),
    "v24_dma": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=False, ablate="dma"),
    "v24_dma_w": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=False, ablate="dma_w"),
    "v24_pe": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=True, m4=False, ablate="pe"),
    "v24_pre_dma": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=False, ablate="dma"),
    "v24_pre_pe": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=False, ablate="pe"),
    "v24_m4_pre_dma": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=True, ablate="dma"),
    "v24_m4_pre_pe": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=True, m4=True, ablate="pe"),
    # ---- V2.5: 1-SWDGE (kills +159..+354 us split-SWDGE regression) + exact V2.3 body ablations!
    "v25_base_r1": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=False, m4=False,
                        k_outer=False, decouple_dst=False, p2_pipe=False),
    "v25_base_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=False,
                            k_outer=False, decouple_dst=False, p2_pipe=False),
    "v25_m4_r1": dict(x_mode="fp8", wlay="r1", zero_mode="swdge_s2", swdge_s2=False, m4=True,
                      k_outer=False, decouple_dst=False, p2_pipe=False),
    "v25_m4_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=True,
                          k_outer=False, decouple_dst=False, p2_pipe=False),
    "v25_ovl_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=False,
                           k_outer=False, decouple_dst=True, p2_pipe=True, ovl=True),
    "v25_m4_ovl_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=True,
                              k_outer=False, decouple_dst=True, p2_pipe=True, ovl=True),
    "v25_kouter_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=False,
                              k_outer=True, decouple_dst=True, p2_pipe=True),
    "v25_m4_kouter_pre_r1": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=True,
                                 k_outer=True, decouple_dst=True, p2_pipe=True),
    "v25_m4_pre_dma": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=True,
                           k_outer=False, decouple_dst=False, p2_pipe=False, ablate="dma"),
    "v25_m4_pre_pe": dict(x_mode="fp8", wlay="r1", zero_mode="static_pre", swdge_s2=False, m4=True,
                          k_outer=False, decouple_dst=False, p2_pipe=False, ablate="pe"),
}
V24_VARIANTS = {n: _variant(n, **kw) for n, kw in V24_SPECS.items()}
V24_XMODE = {n: kw["x_mode"] for n, kw in V24_SPECS.items()}
V24_WLAY = {n: kw["wlay"] for n, kw in V24_SPECS.items()}
V24_M4 = {n: kw["m4"] for n, kw in V24_SPECS.items()}
V24_ZMODE = {n: kw["zero_mode"] for n, kw in V24_SPECS.items()}
V24_ABLATE = {n: kw.get("ablate") for n, kw in V24_SPECS.items()}

SHARED_VARIANTS = {
    "shared_own_add": _shared_variant("shared_own_add", add_routed=True),
    "shared_own": _shared_variant("shared_own", add_routed=False),
}
