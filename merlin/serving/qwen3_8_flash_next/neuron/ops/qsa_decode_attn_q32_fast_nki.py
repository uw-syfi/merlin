"""Q3.2_fast_setup: Served fast-setup QSA decode attention on EXISTING `k_pool` + `v_pool` (100% BIT-EXACT vs `Q3.2`).

Keeps `Q3.2`'s exact 128-partition key-major `QK^T`, 4D softmax (`SGROUP=4`), and `P @ V` body intact (zero KV/PD/prefill
layout changes, bitwise identical outputs & stats to `qsa_sharded_decode_nki.qsa_decode_attn`), while eliminating the
setup & loop bottlenecks diagnosed by `j480`/`j485`/`j489` silicon X-Rays:
  1. **2 parallel SWDGE open-group gathers (`64 -> 2` indirect DMAs at `R=64`, `96 -> 2` at `R=96`):** replaces
     `2 * Bp` serial `scalar_offset` HWDGE reads (`62.3 us` in `j485`) with 2 parallel `Bp`-row SWDGE gathers directly
     from `rows[:, 320:321]` (eliminating `orow_sb` transpose too) + two `32 KiB` contiguous sync `private_hbm` reshapes
     (`15.7 us`, **`-46.6 us`**!), keeping `tlv (4, Bp, 256)` resident for ALL `Bp <= 64` (eliminating `Q3.2`'s
     `+135 us` `tlv_ring` cliff at `R=96` B24!).
  2. **Per-row interleaved `gather_row(b)` + hidden setup tail:** launches `GK[b], GV[b], GK2[b//2], GV2[b//2]` in row
     order `b = 0..NB-1` immediately after `idx_sb`/`idx_p2` land (Row 0 ready after 6 gathers), hiding open-group
     reshape/`tlT`, `qT`, and `reg_ovf` B08 `sendrecv` behind SWDGE!
  3. **Deferred Phase-2 `[320..512)` `body_ovf` (0-trip tax `+0.5 us` vs `~30 us` in `Q3.2`):** Phase 1 uses 2
     contiguous static DMAs for `groups`/`vmask`, `321`-col `lbt` lookup, direct `stats` writes (zero `m_h`/`l_h`),
     zero pre-loop memsets, and zero loop-carried mutable SBUF; self-contained `body_ovf` uses HW-DGE on `engine=sync`
     (zero `NCC_ISQI001`).

Silicon A/B (`j489`, `52k` blocks, FP8, `bit_320_o=0, bit_320_st=0` across all 7 S1 gates):
  - `64x128k_le320`: `327.8 -> 310.7 us (-17.1 us/L)`
  - `16x128k_le320`: `123.8 -> 114.7 us ( -9.1 us/L)`
  - `64x128k_g512`:  `535.8 -> 511.2 us (-24.6 us/L)`
  - `64x256k_le320`: `341.5 -> 328.1 us (-13.4 us/L)`
  - `96x128k_le320`: `573.9 -> 439.3 us (-134.6 us/L)`

Neuron SDK 2.33 safety invariants (`docs/NEURON_SDK_233_BUGS.md`):
  - B01/B02: `lbt` `"chunk"` lookup uses `CW <= 512` and full `P = 128` partitions on every `nisa.nc_n_gather`.
  - B03: distinct top-level entry defs + `fast_variant` with `source_hash`-salted `__qualname__`.
  - B04: strictly ONE PSUM accumulation group per 2 KiB bank, always at `p0 = 0`.
  - B07: `oob_mode=nisa.oob_mode.error` on every DMA; all `groups` / `lbt` / `rows` clamped in SBUF.
  - B08: LNC2 programs synchronize `reg_ovf` via `nisa.sendrecv` (`pipe_id=0`).
  - B14 + NCC_ISQI001: all `body_ovf` PSUM & mutable SBUF tiles allocated inside `body_ovf`; zero static DGE in loop.
"""

import math

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

PMAX = 128
NEG = -1.0e30
FLOOR = 1.0e29
GPB = 8
HQ = 12
HD = 256
NCH = HD // PMAX
KPOOL = 4
GW = KPOOL * HD
NT = 4
NT_MAIN = 2
N_PACK_HALF = PMAX // 2
N_MAIN_320 = NT_MAIN * PMAX + N_PACK_HALF  # 320: 2 full 128g tiles + 1 packed 64g tile
TR_BANK = KPOOL * NCH                      # 8 bf16 [128, 128] transposes per PSUM bank
BANK_F32 = 512
SGROUP = 4                                 # exact Q3.2 softmax group size
NBUF = 8                                   # exact Q3.2 KV ring depth (2 * SGROUP)
QK_SCALE = 1.0 / 16
ATTN_MAX_BP = 64                           # max rows/prog (B <= 128 in one LNC2 launch)
LOOKUP_CW = 512                            # B01-safe lbt chunk width (<= 512)


def _split3(dst3, src, tmp):
    """Exact fp32 -> 3x bf16 split (`dst3[0] + dst3[1] + dst3[2] == src`, exact Q3.2 helper)."""
    a, b, c = dst3
    vec = nisa.engine.vector
    nisa.tensor_copy(dst=a, src=src, engine=vec)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=vec)
    nisa.tensor_copy(dst=b, src=tmp, engine=vec)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=vec)


def _lbt_chunk_lookup(
    lbt, g_slice, row_off: int, bn: int, NLB: int, NR: int, n_cols: int, *, in_loop: bool = False,
):
    """B01+B02-safe P=128 `"chunk"` block lookup (`CW <= 512`) on `g_slice [bn, n_cols]` -> clamped group rows."""
    i32, u32, f32 = nl.int32, nl.uint32, nl.float32
    vec, sync, act = nisa.engine.vector, nisa.engine.sync, nisa.engine.scalar
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    queues = (sync, act)

    gc = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gc, data=g_slice, op0=nl.maximum, operand0=0, engine=vec)
    gi = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gi, data=gc, op0=nl.right_shift, operand0=3, engine=vec)
    nisa.tensor_scalar(dst=gi, data=gi, op0=nl.minimum, operand0=NLB - 1, engine=vec)
    g7 = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g7, data=gc, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)

    CW = min(NLB, LOOKUP_CW)
    kernel_assert(NLB % CW == 0 and (CW & (CW - 1)) == 0, f"q32_fast: NLB={NLB} vs CW={CW}")
    lo_p = nl.ndarray((PMAX, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lo_p, value=0, engine=vec)
    nisa.tensor_scalar(dst=lo_p[0:bn, :], data=gi, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
    ch = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ch, data=gi, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
    chf = nl.ndarray((bn, n_cols), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=chf, src=ch, engine=vec)

    blk = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    tb_p = nl.ndarray((PMAX, CW), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=tb_p, value=0, engine=vec)
    gt_p = nl.ndarray((PMAX, n_cols), dtype=i32, buffer=nl.sbuf)
    m_ch = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    gm_ch = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    for c in range(NLB // CW):
        q_eng = sync if in_loop else queues[c % 2]
        nisa.dma_copy(
            dst=tb_p[0:bn, :],
            src=lbt.ap(pattern=[[NLB, bn], [1, CW]], offset=row_off * NLB + c * CW),
            dge_mode=hw, engine=q_eng, oob_mode=oob_err,
        )
        nisa.nc_n_gather(dst=gt_p, data=tb_p, indices=lo_p.view(u32))
        nisa.tensor_scalar(dst=m_ch, data=chf, op0=nl.equal, operand0=float(c),
                           op1=nl.multiply, operand1=-1.0, engine=vec)
        if c == 0:
            nisa.tensor_tensor(dst=blk, data1=gt_p[0:bn, :], data2=m_ch, op=nl.bitwise_and, engine=vec)
        else:
            nisa.tensor_tensor(dst=gm_ch, data1=gt_p[0:bn, :], data2=m_ch, op=nl.bitwise_and, engine=vec)
            nisa.tensor_tensor(dst=blk, data1=blk, data2=gm_ch, op=nl.bitwise_or, engine=vec)

    rows = nl.ndarray((bn, n_cols), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=rows, data=blk, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or, operand1=g7)
    nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1, engine=vec)
    return rows


def _make_pack_flags(vm_64, bn: int):
    """Build even/odd masked `[bnq, 128]` bf16 flags for a 2-row-packed 64g tile (0..63 even, 64..127 odd)."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    bnq = bn + (bn % 2)
    bi_r = nl.ndarray((bn, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=bi_r, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=bi_r, data=bi_r, op0=nl.bitwise_and, operand0=1, engine=vec)
    odd_r = nl.ndarray((bn, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=odd_r, src=bi_r, engine=vec)
    evn_r = nl.ndarray((bn, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=evn_r, data=odd_r, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=vec)

    db = nl.ndarray((bnq, PMAX), dtype=bf16, buffer=nl.sbuf)
    if bnq > bn:
        nisa.memset(dst=db, value=0.0, engine=vec)
    vm_f = nl.ndarray((bn, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vm_f, src=vm_64, engine=vec)
    fe = nl.ndarray((bn, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
    fo = nl.ndarray((bn, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=fe, data=vm_f, op0=nl.multiply, operand0=evn_r, engine=vec)
    nisa.tensor_scalar(dst=fo, data=vm_f, op0=nl.multiply, operand0=odd_r, engine=vec)
    nisa.tensor_copy(dst=db[0:bn, 0:N_PACK_HALF], src=fe, engine=vec)
    nisa.tensor_copy(dst=db[0:bn, N_PACK_HALF:PMAX], src=fo, engine=vec)
    return db


def _pack_half_rows(rows_64, bn: int):
    """Pack row pairs `(2r, 2r+1)` of `rows_64 [bn, 64]` int32 into slot-major `idx_p2 [128, NR2_b]` int32."""
    i32, f32, bf16 = nl.int32, nl.float32, nl.bfloat16
    vec, tens, sync = nisa.engine.vector, nisa.engine.tensor, nisa.engine.sync
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    bnq = bn + (bn % 2)
    NR2_b = (bn + 1) // 2
    NR2q = NR2_b + (NR2_b % 2)

    r_stage = nl.ndarray((bnq, N_PACK_HALF), dtype=i32, buffer=nl.private_hbm)
    r_pad = nl.ndarray((bnq, N_PACK_HALF), dtype=i32, buffer=nl.sbuf)
    if bnq > bn:
        nisa.memset(dst=r_pad, value=0, engine=vec)
    nisa.tensor_copy(dst=r_pad[0:bn, :], src=rows_64, engine=vec)
    nisa.dma_copy(dst=r_stage, src=r_pad, dge_mode=hw, engine=sync, oob_mode=oob_err)
    r_pair = nl.ndarray((NR2_b, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=r_pair.reshape((NR2_b, 2, N_PACK_HALF)),
        src=r_stage.ap(pattern=[[2 * N_PACK_HALF, NR2_b], [N_PACK_HALF, 2], [1, N_PACK_HALF]], offset=0),
        dge_mode=hw, engine=sync, oob_mode=oob_err,
    )
    dig_p = nl.ndarray((NR2q, 3, PMAX), dtype=bf16, buffer=nl.sbuf)
    if NR2q > NR2_b:
        nisa.memset(dst=dig_p, value=0.0, engine=vec)
    dp_tmp = nl.ndarray((NR2_b, PMAX), dtype=i32, buffer=nl.sbuf)
    for k, sh in enumerate((16, 8, 0)):
        nisa.tensor_scalar(dst=dp_tmp, data=r_pair, op0=nl.right_shift, operand0=sh,
                           op1=nl.bitwise_and, operand1=255, engine=vec)
        nisa.tensor_copy(dst=dig_p[0:NR2_b, k, :], src=dp_tmp, engine=vec)
    pl_p = nl.ndarray((PMAX, 3, NR2q), dtype=bf16, buffer=nl.psum)
    for k in range(3):
        nisa.nc_transpose(dst=pl_p[:, k, :], data=dig_p[:, k, :], engine=tens)
    lay_p = nl.ndarray((PMAX, 3, NR2_b), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lay_p, src=pl_p[:, :, 0:NR2_b], engine=vec)
    nisa.scalar_tensor_tensor(dst=lay_p[:, 1], data=lay_p[:, 0], op0=nl.multiply, operand0=256.0,
                              op1=nl.add, operand1=lay_p[:, 1])
    idx_p2 = nl.ndarray((PMAX, NR2_b), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=idx_p2, data=lay_p[:, 1], op0=nl.multiply, operand0=256.0,
                              op1=nl.add, operand1=lay_p[:, 2])
    return idx_p2


def _decode_attn_q32_fast(q12, k_pool, v_pool, lbt, groups, vmask, *, g_count=None):
    """Served `Q3.2_fast_setup` (`<=320` 2.5-tile static Phase 1 + deferred HW-DGE `body_ovf`, 100% bit-exact)."""
    n_main = N_MAIN_320
    nt_m = NT_MAIN               # 2 full 128g tiles
    nt_blk = nt_m + 1            # 3 logit tiles (2 full + 1 packed 64g)
    ntok_m = nt_blk * KPOOL      # 12
    nblk_m = ntok_m + 1          # 13 (+ open group)
    t0 = ntok_m * HQ             # 144
    n_full = nt_m * PMAX         # 256

    B, Hq, Dq = q12.shape
    NR = math.prod(k_pool.shape) // GW
    NLB = lbt.shape[1]
    NS = NT * PMAX
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(
        Hq == HQ and Dq == HD and math.prod(k_pool.shape) == NR * GW and tuple(v_pool.shape) == tuple(k_pool.shape)
        and NR > 0 and NR <= (1 << 24),
        f"q32_fast: q12={tuple(q12.shape)} k={tuple(k_pool.shape)} v={tuple(v_pool.shape)}",
    )
    kernel_assert(
        B % nprog == 0 and B // nprog <= ATTN_MAX_BP,
        f"q32_fast: B={B} over nprog={nprog} (max {ATTN_MAX_BP}/prog)",
    )
    kernel_assert(
        tuple(lbt.shape) == (B, NLB) and tuple(groups.shape) == (B, NS + 1)
        and tuple(vmask.shape) == (B, (NS + 1) * KPOOL),
        f"q32_fast: lbt={tuple(lbt.shape)} groups={tuple(groups.shape)} vmask={tuple(vmask.shape)}",
    )
    if g_count is not None:
        kernel_assert(tuple(g_count.shape) == (B,), f"q32_fast: g_count={tuple(g_count.shape)} != ({B},)")

    Bp = B // nprog
    Bq = Bp + (Bp % 2)
    BH = Bp * HQ
    G = min(SGROUP, Bp)
    NB = min(NBUF, Bp)
    kernel_assert(Bp % G == 0 and NB % G == 0, f"q32_fast: Bp={Bp} vs G={G}, NB={NB}")
    GH = G * HQ
    NR2 = (Bp + 1) // 2
    NB2 = min(max(2, NBUF // 2), NR2)

    f32, i32, bf16, fp8 = nl.float32, nl.int32, nl.bfloat16, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, tens, sync = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.sync
    hw, st_dge, oob_err = nisa.dge_mode.hwdge, nisa.dge_mode.none, nisa.oob_mode.error

    o = nl.ndarray((B, HQ, HD), dtype=f32, buffer=nl.shared_hbm)
    o_2d = o.reshape((B, HQ * HD))
    k_rows, v_rows = k_in.reshape((NR, GW)), v_in.reshape((NR, GW))
    stats = nl.ndarray((2, B * HQ), dtype=f32, buffer=nl.shared_hbm)

    # ---- 1. Fast Phase-1 setup: 2 contiguous static DMAs -> 321-col lbt -> 2-SWDGE open-group -> lean dig/pl/idx_p2
    g_off = pid * Bp
    g_sb = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_sb,
        src=groups.ap(pattern=[[NS + 1, Bp], [1, NS + 1]], offset=g_off * (NS + 1)),
        dge_mode=st_dge, oob_mode=oob_err,
    )
    vm_sb = nl.ndarray((Bp, NS + 1, KPOOL), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=vm_sb,
        src=vmask.ap(pattern=[[(NS + 1) * KPOOL, Bp], [KPOOL, NS + 1], [1, KPOOL]],
                     offset=g_off * (NS + 1) * KPOOL),
        dge_mode=st_dge, oob_mode=oob_err,
    )
    g_p1 = nl.ndarray((Bp, n_main + 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=g_p1[:, 0:n_main], src=g_sb[:, 0:n_main], engine=vec)
    nisa.tensor_copy(dst=g_p1[:, n_main:n_main + 1], src=g_sb[:, NS:NS + 1], engine=vec)
    vm_p1 = nl.ndarray((Bp, n_main), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vm_p1, src=vm_sb[:, 0:n_main, 0], engine=vec)
    vm_open = nl.ndarray((Bp, KPOOL), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vm_open, src=vm_sb[:, NS, :], engine=vec)

    rows_p1 = _lbt_chunk_lookup(lbt, g_p1, g_off, Bp, NLB, NR, n_main + 1, in_loop=False)

    # Launch 2 parallel SWDGE open-group gathers immediately (overlaps dig/pl/idx_p2!)
    rows_open = nl.ndarray((Bp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_open, src=rows_p1[:, n_main:n_main + 1], engine=vec)
    tlk_g = nl.ndarray((Bp, GW), dtype=kdt, buffer=nl.sbuf)
    tlv_g = nl.ndarray((Bp, GW), dtype=vdt, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=tlk_g,
        src=k_rows.ap(pattern=[[GW, Bp], [1, GW]], offset=0, vector_offset=rows_open, indirect_dim=0),
        oob_mode=oob_err,
    )
    nisa.dma_copy(
        dst=tlv_g,
        src=v_rows.ap(pattern=[[GW, Bp], [1, GW]], offset=0, vector_offset=rows_open, indirect_dim=0),
        oob_mode=oob_err,
    )

    dig = nl.ndarray((Bq, 4, n_full + KPOOL), dtype=bf16, buffer=nl.sbuf)
    if Bq > Bp:
        nisa.memset(dst=dig, value=0.0, engine=vec)
    di_f = nl.ndarray((Bp, n_full), dtype=i32, buffer=nl.sbuf)
    for k, sh in enumerate((16, 8, 0)):
        nisa.tensor_scalar(dst=di_f, data=rows_p1[:, 0:n_full], op0=nl.right_shift, operand0=sh,
                           op1=nl.bitwise_and, operand1=255, engine=vec)
        nisa.tensor_copy(dst=dig[0:Bp, k, 0:n_full], src=di_f, engine=vec)
    nisa.tensor_copy(dst=dig[0:Bp, 3, 0:n_full], src=vm_p1[:, 0:n_full], engine=vec)
    nisa.tensor_copy(dst=dig[0:Bp, 3, n_full:n_full + KPOOL], src=vm_open, engine=vec)
    dig_b2 = _make_pack_flags(vm_p1[:, 256:320], Bp)

    pl = nl.ndarray((PMAX, 4, 4, Bq), dtype=bf16, buffer=nl.psum)
    for k in range(4):
        for g in range(nt_m):
            nisa.nc_transpose(dst=pl[:, k, g, :], data=dig[:, k, g * PMAX:(g + 1) * PMAX], engine=tens)
    nisa.nc_transpose(dst=pl[:, 3, 2, :], data=dig_b2, engine=tens)
    nisa.nc_transpose(dst=pl[0:KPOOL, 3, 3, :], data=dig[:, 3, n_full:n_full + KPOOL], engine=tens)

    lay = nl.ndarray((PMAX, 3, nt_m, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lay, src=pl[:, 0:3, 0:nt_m, 0:Bp], engine=vec)
    bias_sb = nl.ndarray((PMAX, nt_blk, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bias_sb, data=pl[:, 3, 0:nt_blk, 0:Bp], op0=nl.subtract, operand0=1.0,
                       op1=nl.multiply, operand1=-NEG, engine=vec)
    tbias = nl.ndarray((KPOOL, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tbias, data=pl[0:KPOOL, 3, 3, 0:Bp], op0=nl.subtract, operand0=1.0,
                       op1=nl.multiply, operand1=-NEG, engine=vec)
    nisa.scalar_tensor_tensor(dst=lay[:, 1], data=lay[:, 0], op0=nl.multiply, operand0=256.0,
                              op1=nl.add, operand1=lay[:, 1])
    idx_sb = nl.ndarray((PMAX, nt_m, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=idx_sb, data=lay[:, 1], op0=nl.multiply, operand0=256.0,
                              op1=nl.add, operand1=lay[:, 2])
    idx_p2 = _pack_half_rows(rows_p1[:, 256:320], Bp)

    # ---- 2. Immediately prime per-row interleaved KV SWDGE ring (Row 0 finishes all 6 gathers first!)
    GK = [nl.ndarray((PMAX, nt_m, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB)]
    GV = [nl.ndarray((PMAX, nt_m, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB)]
    GK2 = [nl.ndarray((PMAX, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB2)]
    GV2 = [nl.ndarray((PMAX, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB2)]

    def gather_row(b: int):
        for g in range(nt_m):
            for pool, dst in ((k_rows, GK[b % NB]), (v_rows, GV[b % NB])):
                vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi, src=idx_sb[:, g, b:b + 1], engine=vec)
                nisa.dma_copy(dst=dst[:, g, :],
                              src=pool.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi, indirect_dim=0),
                              oob_mode=oob_err)
        if b % 2 == 0:
            r = b // 2
            for pool, dst in ((k_rows, GK2[r % NB2]), (v_rows, GV2[r % NB2])):
                vi2 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi2, src=idx_p2[:, r:r + 1], engine=vec)
                nisa.dma_copy(dst=dst,
                              src=pool.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi2, indirect_dim=0),
                              oob_mode=oob_err)

    for b in range(NB):
        gather_row(b)

    # ---- 3. Hide open-group sync reshape/tlT (resident tlv for ALL Bp <= 64), qT, & reg_ovf B08 sync behind SWDGE!
    tlk_h = nl.ndarray((Bp, GW), dtype=kdt, buffer=nl.private_hbm)
    tlv_h = nl.ndarray((Bp, GW), dtype=vdt, buffer=nl.private_hbm)
    nisa.dma_copy(dst=tlk_h, src=tlk_g, dge_mode=hw, engine=sync, oob_mode=oob_err)
    nisa.dma_copy(dst=tlv_h, src=tlv_g, dge_mode=hw, engine=sync, oob_mode=oob_err)

    tlv = nl.ndarray((KPOOL, Bp, HD), dtype=vdt, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=tlv,
        src=tlv_h.ap(pattern=[[HD, KPOOL], [GW, Bp], [1, HD]], offset=0),
        dge_mode=hw, engine=sync, oob_mode=oob_err,
    )

    tlT = nl.ndarray((PMAX, NCH, KPOOL * Bp), dtype=bf16, buffer=nl.sbuf)
    b_tl = PMAX // KPOOL  # 32 rows/chunk
    tlk_2d = tlk_h.reshape((Bp * KPOOL, HD))
    for r0 in range(0, Bp, b_tl):
        rn = min(b_tl, Bp - r0)
        tlk_c = nl.ndarray((KPOOL * rn, HD), dtype=kdt, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tlk_c,
            src=tlk_2d.ap(pattern=[[HD, KPOOL * rn], [1, HD]], offset=r0 * KPOOL * HD),
            dge_mode=hw, engine=sync, oob_mode=oob_err,
        )
        tlk_c_src = tlk_c
        if kdt != bf16:
            tlk_c_src = nl.ndarray((KPOOL * rn, HD), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=tlk_c_src, op=nl.copy, data=tlk_c)
        ptt_c = nl.ndarray((PMAX, NCH, KPOOL * rn), dtype=bf16, buffer=nl.psum)
        for c in range(NCH):
            nisa.nc_transpose(dst=ptt_c[:, c, :], data=tlk_c_src[:, c * PMAX:(c + 1) * PMAX], engine=tens)
        nisa.tensor_copy(dst=tlT[:, :, KPOOL * r0:KPOOL * (r0 + rn)], src=ptt_c, engine=vec)

    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    for r0 in range(0, BH, PMAX):
        n = min(PMAX, BH - r0)
        qs = nl.ndarray((PMAX, HD), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qs[0:n, :],
            src=q12.ap(pattern=[[HD, n], [1, HD]], offset=(pid * BH + r0) * HD),
            dge_mode=st_dge, oob_mode=oob_err,
        )
        pq = nl.ndarray((PMAX, NCH, PMAX), dtype=bf16, buffer=nl.psum)
        for c in range(NCH):
            nisa.nc_transpose(dst=pq[:, c, 0:n], data=qs[0:n, c * PMAX:(c + 1) * PMAX], engine=tens)
        nisa.tensor_scalar(dst=qT[:, :, r0:r0 + n], data=pq[:, :, 0:n], op0=nl.multiply, operand0=QK_SCALE, engine=vec)

    act_r = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
    if g_count is not None:
        gc_sb = nl.ndarray((Bp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=gc_sb, src=g_count.ap(pattern=[[1, Bp], [1, 1]], offset=pid * Bp),
            dge_mode=st_dge, oob_mode=oob_err,
        )
        gc_f = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gc_f, src=gc_sb, engine=vec)
        nisa.tensor_scalar(dst=act_r, data=gc_f, op0=nl.greater, operand0=float(n_main), engine=vec)
    else:
        n_rem = NS - n_main
        vm_rem_f = nl.ndarray((Bp, n_rem), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vm_rem_f, src=vm_sb[:, n_main:NS, 0], engine=vec)
        nisa.tensor_reduce(dst=act_r, op=nl.maximum, data=vm_rem_f, axis=1)
        nisa.tensor_scalar(dst=act_r, data=act_r, op0=nl.greater, operand0=0.0, engine=vec)
    if Bp == 1:
        a_any = act_r
    else:
        ps_a = nl.ndarray((1, Bp), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_a, data=act_r, engine=tens)
        a_row = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=a_row, src=ps_a, engine=vec)
        a_any = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=a_any, op=nl.maximum, data=a_row, axis=1)
    if nprog > 1:
        a_peer = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.sendrecv(src=a_any, dst=a_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
        a_sync = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=a_sync, data1=a_any, data2=a_peer, op=nl.maximum, engine=vec)
        a_any = a_sync
    need_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=need_i, src=a_any, engine=vec)
    reg_ovf = nisa.register_alloc()
    nisa.register_load(dst=reg_ovf, src=need_i)

    ones_row = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0, engine=vec)
    ones_sq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_sq, value=1.0, engine=vec)

    # ---- 4. EXACT Q3.2 128-Partition Key-Major Phase-1 Compute Loop (SGROUP=4, direct stats writes)
    k_bf = [nl.ndarray((PMAX, GW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if kdt != bf16 else None
    lT = [nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    L_p2 = nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf)
    n_tile = 0

    for g0 in range(0, Bp, G):
        for b in range(g0 + G, g0 + 2 * G):
            if NB <= b < Bp:
                gather_row(b)

        S = nl.ndarray((PMAX, G * nblk_m * HQ), dtype=f32, buffer=nl.sbuf)
        Si_tmp = nl.ndarray((PMAX, t0), dtype=f32, buffer=nl.sbuf)
        St_tmp = nl.ndarray((PMAX, HQ), dtype=f32, buffer=nl.sbuf)
        for i in range(G):
            b = g0 + i
            gk = GK[b % NB]
            ps_s = nl.ndarray((PMAX, NCH, nblk_m * HQ), dtype=f32, buffer=nl.psum)
            if kdt != bf16:
                nisa.activation(dst=k_bf[0], op=nl.copy, data=gk[:, 0, :])
            for g in range(nt_m):
                L = lT[n_tile % 2]
                n_tile += 1
                k_src = k_bf[g % 2] if kdt != bf16 else gk[:, g, :]
                pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for k in range(TR_BANK):
                    t, c = k // NCH, k % NCH
                    nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                      data=k_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                if kdt != bf16:
                    if g + 1 < nt_m:
                        nisa.activation(dst=k_bf[(g + 1) % 2], op=nl.copy, data=gk[:, g + 1, :])
                    elif b % 2 == 0:
                        nisa.activation(dst=k_bf[0], op=nl.copy, data=GK2[(b // 2) % NB2])
                ev_eng = vec if (kdt != bf16 or g % 2 == 0) else act
                nisa.tensor_copy(dst=L.reshape((PMAX, TR_BANK * PMAX)), src=pt, engine=ev_eng)
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_s[:, c, blk * HQ:(blk + 1) * HQ], stationary=L[:, t * NCH + c, :],
                                       moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
            if b % 2 == 0:
                k2_src = k_bf[0] if kdt != bf16 else GK2[(b // 2) % NB2]
                pt2 = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for k in range(TR_BANK):
                    t, c = k // NCH, k % NCH
                    nisa.nc_transpose(dst=pt2[:, k * PMAX:(k + 1) * PMAX],
                                      data=k2_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                nisa.tensor_copy(dst=L_p2.reshape((PMAX, TR_BANK * PMAX)), src=pt2, engine=vec)
            for t in range(KPOOL):
                blk = nt_m * KPOOL + t
                for c in range(NCH):
                    nisa.nc_matmul(dst=ps_s[:, c, blk * HQ:(blk + 1) * HQ], stationary=L_p2[:, t * NCH + c, :],
                                   moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
            for c in range(NCH):
                nisa.nc_matmul(dst=ps_s[0:KPOOL, c, t0:t0 + HQ],
                               stationary=tlT[:, c, KPOOL * b:KPOOL * (b + 1)],
                               moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)

            s0 = i * nblk_m * HQ
            nisa.tensor_tensor(dst=Si_tmp.reshape((PMAX, nt_blk, KPOOL, HQ)),
                               data1=ps_s[:, 0, 0:t0].reshape((PMAX, nt_blk, KPOOL, HQ)),
                               data2=bias_sb[:, :, b].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(3, HQ),
                               op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=Si_tmp, data1=Si_tmp, data2=ps_s[:, 1, 0:t0], op=nl.add, engine=vec)
            nisa.tensor_copy(dst=S[:, s0:s0 + t0], src=Si_tmp, engine=vec)
            nisa.memset(dst=St_tmp, value=NEG, engine=vec)
            nisa.tensor_tensor(dst=St_tmp[0:KPOOL, :], data1=ps_s[0:KPOOL, 0, t0:t0 + HQ],
                               data2=tbias[:, b:b + 1].broadcast(1, HQ), op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=St_tmp[0:KPOOL, :], data1=St_tmp[0:KPOOL, :], data2=ps_s[0:KPOOL, 1, t0:t0 + HQ],
                               op=nl.add, engine=vec)
            nisa.tensor_copy(dst=S[:, s0 + t0:s0 + t0 + HQ], src=St_tmp, engine=vec)

        Sg = S.reshape((PMAX, G, nblk_m, HQ))
        pmax = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=pmax, op=nl.maximum, data=Sg.permute((0, 1, 3, 2)), axis=3)
        ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=tens)
        nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
        nisa.tensor_scalar(dst=nmax, data=nmax, op0=nl.minimum, operand0=FLOOR, engine=vec)
        ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_r, data=nmax, engine=tens)
        nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nrow, src=ps_r, engine=vec)
        ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_b, stationary=ones_row, moving=nrow, accumulate=False)
        E = nl.ndarray((PMAX, G, nblk_m, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, HQ)).expand_dim(2).broadcast(2, nblk_m),
                           op=nl.add, engine=vec)
        nisa.activation(dst=E, op=nl.exp, data=E)
        P = nl.ndarray((PMAX, G, nblk_m, HQ), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P, src=E, engine=vec)
        rs = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
        parts = [nl.ndarray((PMAX, G, HQ), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, rs, nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf))
        ps_db = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
        for k in range(3):
            nisa.nc_matmul(dst=ps_db[:, 0:GH], stationary=ones_sq, moving=parts[k].reshape((PMAX, GH)),
                           accumulate=k > 0)
        st = nl.ndarray((1, 2, GH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=st[:, 0, :], data=ps_b[0:1, :], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.tensor_copy(dst=st[:, 1, :], src=ps_db[0:1, 0:GH], engine=vec)
        c0 = (pid * Bp + g0) * HQ
        nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0), src=st[:, 0, :],
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=B * HQ + c0), src=st[:, 1, :],
                      dge_mode=hw, engine=sync, oob_mode=oob_err)

        o_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        for i in range(G):
            b = g0 + i
            gv = GV[b % NB]
            ps_o = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
            for g in range(nt_m):
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[:, i, blk, :],
                                   moving=gv[:, g, t * HD:(t + 1) * HD], accumulate=blk > 0)
            gv2 = GV2[(b // 2) % NB2]
            for t in range(KPOOL):
                blk = nt_m * KPOOL + t
                nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[:, i, blk, :],
                               moving=gv2[:, t * HD:(t + 1) * HD], accumulate=True)
            nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[0:KPOOL, i, ntok_m, :],
                           moving=tlv[:, b, :], accumulate=True)
            o_ev = vec if kdt != bf16 else (act if i % 2 == 0 else vec)
            nisa.tensor_copy(dst=o_g[:, i, :], src=ps_o[0:HQ, 0:HD], engine=o_ev)
        nisa.dma_copy(dst=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                      src=o_g, dge_mode=hw, engine=sync, oob_mode=oob_err)

    # ---- 5. Self-contained Deferred Phase-2 `body_ovf` (slots 320..511; 100% HW-DGE on sync queue, NCC_ISQI001 safe)
    n_ovf = NS - n_main       # 192 (320..511)
    NBLK_OVF = 2 * KPOOL      # 8 blocks (4 full 384..511 + 4 packed 320..383)
    T_OVF = NBLK_OVF * HQ     # 96

    def body_ovf(_):
        g_ovf = nl.ndarray((Bp, n_ovf), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=g_ovf,
            src=groups.ap(pattern=[[NS + 1, Bp], [1, n_ovf]], offset=g_off * (NS + 1) + n_main),
            dge_mode=hw, engine=sync, oob_mode=oob_err,
        )
        vm_ovf_blk = nl.ndarray((Bp, n_ovf, KPOOL), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=vm_ovf_blk,
            src=vmask.ap(pattern=[[(NS + 1) * KPOOL, Bp], [KPOOL, n_ovf], [1, KPOOL]],
                         offset=g_off * (NS + 1) * KPOOL + n_main * KPOOL),
            dge_mode=hw, engine=sync, oob_mode=oob_err,
        )
        vm_ovf = nl.ndarray((Bp, n_ovf), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vm_ovf, src=vm_ovf_blk[:, :, 0], engine=vec)
        rows_ovf = _lbt_chunk_lookup(lbt, g_ovf, g_off, Bp, NLB, NR, n_ovf, in_loop=True)

        dig2 = nl.ndarray((Bq, 4, PMAX), dtype=bf16, buffer=nl.sbuf)
        if Bq > Bp:
            nisa.memset(dst=dig2, value=0.0, engine=vec)
        di2 = nl.ndarray((Bp, PMAX), dtype=i32, buffer=nl.sbuf)
        r384 = rows_ovf[:, N_PACK_HALF:N_PACK_HALF + PMAX]
        for k, sh in enumerate((16, 8, 0)):
            nisa.tensor_scalar(dst=di2, data=r384, op0=nl.right_shift, operand0=sh,
                               op1=nl.bitwise_and, operand1=255, engine=vec)
            nisa.tensor_copy(dst=dig2[0:Bp, k, :], src=di2, engine=vec)
        nisa.tensor_copy(dst=dig2[0:Bp, 3, :], src=vm_ovf[:, N_PACK_HALF:N_PACK_HALF + PMAX], engine=vec)
        dig_bs = _make_pack_flags(vm_ovf[:, 0:N_PACK_HALF], Bp)

        pl2 = nl.ndarray((PMAX, 5, Bq), dtype=bf16, buffer=nl.psum)
        for k in range(4):
            nisa.nc_transpose(dst=pl2[:, k, :], data=dig2[:, k, :], engine=tens)
        nisa.nc_transpose(dst=pl2[:, 4, :], data=dig_bs, engine=tens)
        lay_s128 = nl.ndarray((PMAX, 3, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lay_s128, src=pl2[:, 0:3, 0:Bp], engine=vec)
        nisa.scalar_tensor_tensor(dst=lay_s128[:, 1], data=lay_s128[:, 0], op0=nl.multiply, operand0=256.0,
                                  op1=nl.add, operand1=lay_s128[:, 1])
        idx_s128 = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=idx_s128, data=lay_s128[:, 1], op0=nl.multiply, operand0=256.0,
                                  op1=nl.add, operand1=lay_s128[:, 2])
        bias_ovf = nl.ndarray((PMAX, 2, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias_ovf, data=pl2[:, 3:5, 0:Bp], op0=nl.subtract, operand0=1.0,
                           op1=nl.multiply, operand1=-NEG, engine=vec)
        idx_s64p = _pack_half_rows(rows_ovf[:, 0:N_PACK_HALF], Bp)

        GK_o = [nl.ndarray((PMAX, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB)]
        GV_o = [nl.ndarray((PMAX, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB)]
        GK2_o = [nl.ndarray((PMAX, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB2)]
        GV2_o = [nl.ndarray((PMAX, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB2)]
        k_bf_o = [nl.ndarray((PMAX, GW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if kdt != bf16 else None
        lT_o = [nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        L_p2_o = nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf)

        def gather_s(b: int):
            vi_b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vi_b, src=idx_s128[:, b:b + 1], engine=vec)
            nisa.dma_copy(dst=GK_o[b % NB],
                          src=k_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_b, indirect_dim=0),
                          oob_mode=oob_err)
            nisa.dma_copy(dst=GV_o[b % NB],
                          src=v_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_b, indirect_dim=0),
                          oob_mode=oob_err)
            if b % 2 == 0:
                r = b // 2
                vi_r = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi_r, src=idx_s64p[:, r:r + 1], engine=vec)
                nisa.dma_copy(dst=GK2_o[r % NB2],
                              src=k_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_r, indirect_dim=0),
                              oob_mode=oob_err)
                nisa.dma_copy(dst=GV2_o[r % NB2],
                              src=v_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_r, indirect_dim=0),
                              oob_mode=oob_err)

        for b in range(NB):
            gather_s(b)

        m_cur_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_cur_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        m_tile_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        m_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nm_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        alpha_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_tile_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nmax_s = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        alpha_hi = nl.ndarray((HQ, 1), dtype=f32, buffer=nl.sbuf)
        o_tile_s = nl.ndarray((HQ, HD), dtype=f32, buffer=nl.sbuf)
        o_cur_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        o_new_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        Si_s = nl.ndarray((PMAX, T_OVF), dtype=f32, buffer=nl.sbuf)
        S_s = nl.ndarray((PMAX, G * T_OVF), dtype=f32, buffer=nl.sbuf)
        pmax_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        E_s = nl.ndarray((PMAX, G, NBLK_OVF, HQ), dtype=f32, buffer=nl.sbuf)
        P_s = nl.ndarray((PMAX, G, NBLK_OVF, HQ), dtype=bf16, buffer=nl.sbuf)
        rs_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        tmp_sp_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        parts_s = [nl.ndarray((PMAX, G, HQ), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]

        for g0 in range(0, Bp, G):
            for b in range(g0 + G, g0 + 2 * G):
                if NB <= b < Bp:
                    gather_s(b)
            c0_o = (pid * Bp + g0) * HQ
            nisa.dma_copy(dst=m_cur_g, src=stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0_o),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=l_cur_g, src=stats.ap(pattern=[[GH, 1], [1, GH]], offset=B * HQ + c0_o),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=o_cur_g,
                          src=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                          dge_mode=hw, engine=sync, oob_mode=oob_err)

            for i in range(G):
                b = g0 + i
                L_s = lT_o[i % 2]
                gk_b = GK_o[b % NB]
                if kdt != bf16:
                    nisa.activation(dst=k_bf_o[0], op=nl.copy, data=gk_b)
                k_src = k_bf_o[0] if kdt != bf16 else gk_b
                pt_s = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for k in range(TR_BANK):
                    t, c = k // NCH, k % NCH
                    nisa.nc_transpose(dst=pt_s[:, k * PMAX:(k + 1) * PMAX],
                                      data=k_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                if kdt != bf16 and b % 2 == 0:
                    nisa.activation(dst=k_bf_o[1], op=nl.copy, data=GK2_o[(b // 2) % NB2])
                ev_eng = vec if (kdt != bf16 or i % 2 == 0) else act
                nisa.tensor_copy(dst=L_s.reshape((PMAX, TR_BANK * PMAX)), src=pt_s, engine=ev_eng)
                ps_ss = nl.ndarray((PMAX, NCH, T_OVF), dtype=f32, buffer=nl.psum)
                for t in range(KPOOL):
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_ss[:, c, t * HQ:(t + 1) * HQ], stationary=L_s[:, t * NCH + c, :],
                                       moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
                if b % 2 == 0:
                    k2_s = k_bf_o[1] if kdt != bf16 else GK2_o[(b // 2) % NB2]
                    pt2_s = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        t, c = k // NCH, k % NCH
                        nisa.nc_transpose(dst=pt2_s[:, k * PMAX:(k + 1) * PMAX],
                                          data=k2_s[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                    nisa.tensor_copy(dst=L_p2_o.reshape((PMAX, TR_BANK * PMAX)), src=pt2_s, engine=vec)
                for t in range(KPOOL):
                    blk = KPOOL + t
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_ss[:, c, blk * HQ:(blk + 1) * HQ],
                                       stationary=L_p2_o[:, t * NCH + c, :],
                                       moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
                s0_o = i * T_OVF
                nisa.tensor_tensor(
                    dst=Si_s.reshape((PMAX, 2, KPOOL, HQ)),
                    data1=ps_ss[:, 0, :].reshape((PMAX, 2, KPOOL, HQ)),
                    data2=bias_ovf[:, :, b].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(3, HQ),
                    op=nl.add, engine=vec,
                )
                nisa.tensor_tensor(dst=Si_s, data1=Si_s, data2=ps_ss[:, 1, :], op=nl.add, engine=vec)
                nisa.tensor_copy(dst=S_s[:, s0_o:s0_o + T_OVF], src=Si_s, engine=vec)

            Sg_s = S_s.reshape((PMAX, G, NBLK_OVF, HQ))
            nisa.tensor_reduce(dst=pmax_s, op=nl.maximum, data=Sg_s.permute((0, 1, 3, 2)), axis=3)
            ps_ms = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_ms, data=pmax_s.reshape((PMAX, GH)), engine=tens)
            nisa.tensor_reduce(dst=nmax_s, op=nl.maximum, data=ps_ms, axis=1, negate=True)
            nisa.tensor_scalar(dst=nmax_s, data=nmax_s, op0=nl.minimum, operand0=FLOOR, engine=vec)
            ps_rs = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_rs, data=nmax_s, engine=tens)
            nisa.tensor_scalar(dst=m_tile_g, data=ps_rs, op0=nl.multiply, operand0=-1.0, engine=vec)
            nisa.tensor_tensor(dst=m_new_g, data1=m_cur_g, data2=m_tile_g, op=nl.maximum, engine=vec)
            nisa.tensor_tensor(dst=alpha_g, data1=m_cur_g, data2=m_new_g, op=nl.subtract, engine=vec)
            nisa.activation(dst=alpha_g, op=nl.exp, data=alpha_g)

            nisa.tensor_scalar(dst=nm_new_g, data=m_new_g, op0=nl.multiply, operand0=-1.0, engine=vec)
            ps_bs = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_bs, stationary=ones_row, moving=nm_new_g, accumulate=False)
            nisa.tensor_tensor(dst=E_s, data1=Sg_s,
                               data2=ps_bs.reshape((PMAX, G, HQ)).expand_dim(2).broadcast(2, NBLK_OVF),
                               op=nl.add, engine=vec)
            nisa.activation(dst=E_s, op=nl.exp, data=E_s)
            nisa.tensor_copy(dst=P_s, src=E_s, engine=vec)
            nisa.tensor_reduce(dst=rs_s, op=nl.add, data=E_s.permute((0, 1, 3, 2)), axis=3)
            _split3(parts_s, rs_s, tmp_sp_s)
            ps_dbs = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
            for k in range(3):
                nisa.nc_matmul(dst=ps_dbs[:, 0:GH], stationary=ones_sq,
                               moving=parts_s[k].reshape((PMAX, GH)), accumulate=k > 0)
            nisa.tensor_copy(dst=l_tile_g, src=ps_dbs[0:1, 0:GH], engine=vec)
            nisa.tensor_tensor(dst=l_new_g, data1=l_cur_g, data2=alpha_g, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=l_new_g, data1=l_new_g, data2=l_tile_g, op=nl.add, engine=vec)
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0_o), src=m_new_g,
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=B * HQ + c0_o), src=l_new_g,
                          dge_mode=hw, engine=sync, oob_mode=oob_err)

            for i in range(G):
                b = g0 + i
                gv_b = GV_o[b % NB]
                gv2_b = GV2_o[(b // 2) % NB2]
                ps_os = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
                for t in range(KPOOL):
                    nisa.nc_matmul(dst=ps_os[0:HQ, 0:HD], stationary=P_s[:, i, t, :],
                                   moving=gv_b[:, t * HD:(t + 1) * HD], accumulate=t > 0)
                for t in range(KPOOL):
                    nisa.nc_matmul(dst=ps_os[0:HQ, 0:HD], stationary=P_s[:, i, KPOOL + t, :],
                                   moving=gv2_b[:, t * HD:(t + 1) * HD], accumulate=True)
                o_ev = vec if kdt != bf16 else (act if i % 2 == 0 else vec)
                nisa.tensor_copy(dst=o_tile_s, src=ps_os[0:HQ, 0:HD], engine=o_ev)
                ps_ah = nl.ndarray((HQ, 1), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_ah, data=alpha_g[:, i * HQ:(i + 1) * HQ], engine=tens)
                nisa.tensor_copy(dst=alpha_hi, src=ps_ah, engine=vec)
                nisa.scalar_tensor_tensor(dst=o_new_g[:, i, :], data=o_cur_g[:, i, :], op0=nl.multiply,
                                          operand0=alpha_hi, op1=nl.add, operand1=o_tile_s)
            nisa.dma_copy(dst=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                          src=o_new_g, dge_mode=hw, engine=sync, oob_mode=oob_err)

    nl.fori_loop(0, reg_ovf, body_ovf)
    return o, stats


# ---- Distinct top-level B03-safe entry points & `source_hash`-salted variant factory
def qsa_decode_attn_q32_fast_320(q12, k_pool, v_pool, lbt, groups, vmask, g_count):
    """Served `Q3.2_fast_setup` with explicit `g_count [B]` int32 input (7-arg, exact drop-in for `q32_gc`)."""
    return _decode_attn_q32_fast(q12, k_pool, v_pool, lbt, groups, vmask, g_count=g_count)


def qsa_decode_attn_q32_fast_320_nogc(q12, k_pool, v_pool, lbt, groups, vmask):
    """Served `Q3.2_fast_setup` inferring overflow from `vmask` (6-arg, exact drop-in for `qsa_decode_attn`)."""
    return _decode_attn_q32_fast(q12, k_pool, v_pool, lbt, groups, vmask, g_count=None)


def fast_variant(*, with_g_count: bool = False, tag: str = ""):
    """Build a B03-unique `__qualname__` wrapper around `qsa_decode_attn_q32_fast_320[_nogc]` (matching
    `qsa_sharded_decode_nki.attn_variant`, for `source_hash()` salting and multi-chunk `B > 128` launches)."""
    if with_g_count:
        def kernel(q12, k_pool, v_pool, lbt, groups, vmask, g_count):
            return _decode_attn_q32_fast(q12, k_pool, v_pool, lbt, groups, vmask, g_count=g_count)
        base = "qsa_decode_attn_q32_fast_320"
    else:
        def kernel(q12, k_pool, v_pool, lbt, groups, vmask):
            return _decode_attn_q32_fast(q12, k_pool, v_pool, lbt, groups, vmask, g_count=None)
        base = "qsa_decode_attn_q32_fast_320_nogc"
    name = f"{base}_{tag}" if tag else base
    kernel.__name__ = kernel.__qualname__ = name
    return kernel
