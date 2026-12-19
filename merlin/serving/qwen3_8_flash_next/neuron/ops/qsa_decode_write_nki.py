"""Decode-only NKI kernels for sharded QSA projection post-processing, raw-ring gather, and in-place scatter write.

Two generations in one module (all plain functions — `qsa_decode_write.py` applies `wrap_nki(nki.jit(...))`; every
distinct specialization is a top-level def to satisfy B03 NEFF cache key uniqueness without closures):

1. Legacy split kernels (`FLASHNEXT_QSA_DEC_WRITE_NKI=1` / `kvr`):
  - `qsa_dec_raw_gather(raw_pool, raw_gslots)` -> `old [R, 4, 128] bf16`
  - `qsa_dec_cache_write_kvrc[_scaled](...)` / `qsa_dec_cache_write_kvr[_scaled](...)` -> `sync [nprog, 1] fp32`

2. Fused post-GEMM decode kernel (`FLASHNEXT_QSA_DEC_WRITE_NKI=fused` / `fused_hwdge` / `fused_kvr`):
  - `qsa_dec_post_proj_write_{kvrc,kvr}[_scaled][_hwdge]_s{2,4}(...)`:
      Replaces EVERYTHING after `all_out = F.linear(x, w["qkv_idx_proj"])` (~60 XLA ops + 2 NKI launches + 160
      scalar HWDGE DMAs + `q`/`q_idx` `+ z` round-trip copies = ~195 us/L at R=64) with ONE LNC2 NKI launch:
        * in-kernel `_decode_slots` (`lbt` 1-shot SWDGE gather + exact bit/fp32 slot math, zero XLA int64);
        * in-kernel `rope_lookup` (2 SWDGE gathers from `rope_tab` at `pos` and `4 * g`);
        * batched ScalarE `square`+`reduce` & single `rsqrt` Gemma RMSNorm + NeoX RoPE(64) for `q` (Hq heads), `k`,
          and `q_idx` (4 heads);
        * in-kernel `raw_pool` 4-token group gather, cross-row MTP `hit @ raw_k` blend (`nc_matmul`, exact for any
          row ordering across all R rows), fp32 4-token mean + `idx_k_ln` Gemma RMSNorm + RoPE -> `comp`;
        * FP8 E4M3 `[-240, 240]` clamping + optional `1/scale` quantization and in-place scatter writes to `k_pool`,
          `v_pool`, `raw_pool`[, `comp_pool`] (default: 4 single-op SWDGE `vector_offset` scatters; `hwdge` variant:
          dual-queue `scalar_offset` HWDGE for silicon A/B), with LNC2 `core_barrier(raw_pool)` before `raw` write
          and `core_barrier(sync_out)` at exit.
      `gate = all_out[:, q_half : 2 * q_half]` is sliced directly by the caller with zero kernel traffic.

3. Optional LNC2 NKI `qkv_idx_proj` GEMM (`qsa_dec_qkv_gemm(x, w_t)`):
  - `x [R, K_in] bf16`, pre-transposed `w_t [K_in, W_out] bf16` -> `all_out [R, W_out] bf16` (splits `W_out` evenly
    across LNC2 with 0 `sendrecv`/barrier, 6-deep static DMA weight ring, 2-bank PSUM overlap).

Neuron SDK 2.33 / Trainium2 safety invariants (`docs/NEURON_SDK_233_BUGS.md`):
  - B01/B02: zero `nc_n_gather`.
  - B03: distinct top-level entry defs for every specialization (no closures).
  - B04/B14/B15: one accumulation group per PSUM bank at offset 0; even column stride on bf16 `nc_transpose` PSUM;
    zero `nl.fori_loop`; zero mixed arith+bitwise `tensor_scalar`/`scalar_tensor_tensor`; zero `.view()` on `dst=`;
    zero `nl.power`; zero `vector_offset` with `dge_mode=hwdge`.
  - B07: every DMA stays at `oob_mode=error`; every runtime slot/table index is clamped in SBUF to `[0, max_idx]`.
  - B08: identical static work (`Rp = R // nprog`) and symmetric `core_barrier` + `sync[pid:pid+1, :]` on all cores.
  - FP8 safety: BF16 -> FP8 E4M3 clamps to `[-240.0, 240.0]` on VectorE before `nisa.activation(op=nl.copy)` so no
    Trainium exponent-15 Inf/NaN byte can enter any pool.
"""

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:  # CPU host without nkilib installed (test harness / reference import)
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

PMAX = 128
BLOCK_SIZE = 32
GPB = 8
RATIO = 4
HD = 256
IDX_HEADS = 4
IDX_DIM = 128
ROT_DIM = 64
ROT_HALF = 32
G4_W = RATIO * IDX_DIM  # 512 contiguous bf16 elements per 4-token raw-key group
KVQR_W = 2 * HD + (IDX_HEADS + 1) * IDX_DIM  # 1152: [k (256) | v (256) | q_idx (512) | raw_k (128)]
FP8_MAX = 240.0
EPS = 1e-6
PSUM_FMAX = 512


def _prog():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    return nprog, pid


def _load_clamped_offsets(slots, r0: int, Rp: int, max_slot: int, engine):
    """Load `slots[0:1, r0:r0+Rp]` into SBUF, clamp to `[0, max_slot]` (B07), and unpack into dedicated `(1, 1)`
    int32 SBUF tiles for HWDGE `scalar_offset`."""
    i32 = nl.int32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    oob_err = nisa.oob_mode.error
    R = slots.shape[1]
    t = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=slots.ap(pattern=[[R, 1], [1, Rp]], offset=r0),
                  dge_mode=hw, engine=engine, oob_mode=oob_err)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=max_slot, engine=vec)
    offs = []
    for r in range(Rp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=t[0:1, r:r + 1], engine=vec)
        offs.append(ob)
    return offs


def _quant_to_pool(src_sb, pool_dt, Rp: int, width: int, inv_scale_sb=None):
    """Prepare SBUF tile `src_sb (Rp, width)` bf16 for store into a pool of dtype `pool_dt` (`bf16` or `fp8`).
    Mirrors `qsa.to_pool_dtype`: optional `(src.float() * inv_scale).to(bf16)`, clamp `[-240, 240]`, cast to E4M3."""
    bf16, f32, fp8 = nl.bfloat16, nl.float32, nl.float8_e4m3
    if pool_dt == bf16:
        return src_sb
    vec = nisa.engine.vector
    work = src_sb
    if inv_scale_sb is not None:
        xf = nl.ndarray((Rp, width), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xf, data=src_sb, op0=nl.multiply, operand0=inv_scale_sb, engine=vec)
        work = nl.ndarray((Rp, width), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=work, src=xf, engine=vec)
    clamped = nl.ndarray((Rp, width), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=clamped, data=work, op0=nl.maximum, operand0=-FP8_MAX, op1=nl.minimum, operand1=FP8_MAX,
                       engine=vec)
    out_fp8 = nl.ndarray((Rp, width), dtype=fp8, buffer=nl.sbuf)
    nisa.activation(dst=out_fp8, op=nl.copy, data=clamped)
    return out_fp8


def _raw_gather(raw_pool, raw_gslots):
    """Gather `R` 4-token groups `[R, 4, 128]` bf16 from `raw_pool [NBLK, RING, 128]` at `raw_gslots [1, R]` int32."""
    NBLK, RING, D = raw_pool.shape
    R = raw_gslots.shape[1]
    nprog, pid = _prog()
    kernel_assert(D == IDX_DIM and RING % RATIO == 0 and raw_gslots.shape[0] == 1,
                  f"qsa_dec_raw_gather: raw_pool {tuple(raw_pool.shape)}, raw_gslots {tuple(raw_gslots.shape)}")
    kernel_assert(R % nprog == 0 and 1 <= R // nprog <= PMAX,
                  f"qsa_dec_raw_gather: R={R} over nprog={nprog}")
    Rp = R // nprog
    r0 = pid * Rp
    NG4 = NBLK * (RING // RATIO)

    bf16 = nl.bfloat16
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    out = nl.ndarray((R, RATIO, IDX_DIM), dtype=bf16, buffer=nl.shared_hbm)
    raw_g4 = raw_pool.reshape((NG4, G4_W))
    offs = _load_clamped_offsets(raw_gslots, r0, Rp, NG4 - 1, sp)

    buf = nl.ndarray((Rp, G4_W), dtype=bf16, buffer=nl.sbuf)
    for r in range(Rp):
        nisa.dma_copy(
            dst=buf[r:r + 1, :],
            src=raw_g4.ap(pattern=[[G4_W, 1], [1, G4_W]], offset=0, scalar_offset=offs[r], indirect_dim=0),
            dge_mode=hw, engine=sp if r % 2 == 0 else aq, oob_mode=oob_err,
        )
    nisa.dma_copy(dst=out.ap(pattern=[[G4_W, Rp], [1, G4_W]], offset=r0 * G4_W), src=buf, oob_mode=oob_err)
    return out


def _cache_write(k, v, raw_k, comp, k_pool, v_pool, raw_pool, comp_pool,
                 kv_slots, raw_slots, comp_slots, inv_kv, *, write_comp: bool, scaled: bool):
    """In-place HWDGE scatter write of decode `k, v, raw_k[, comp]` into the sharded QSA pools."""
    R, Dk = k.shape
    NBLK, BS, HKV, HD_P = k_pool.shape
    NBLK_R, RING, DR = raw_pool.shape
    nprog, pid = _prog()
    kernel_assert(Dk == HD and tuple(v.shape) == (R, HD) and tuple(raw_k.shape) == (R, IDX_DIM),
                  f"qsa_dec_cache_write: k {tuple(k.shape)} v {tuple(v.shape)} raw_k {tuple(raw_k.shape)}")
    kernel_assert(BS == BLOCK_SIZE and HKV == 1 and HD_P == HD and tuple(v_pool.shape) == tuple(k_pool.shape),
                  f"qsa_dec_cache_write: k_pool {tuple(k_pool.shape)} v_pool {tuple(v_pool.shape)}")
    kernel_assert(NBLK_R == NBLK and DR == IDX_DIM and tuple(kv_slots.shape) == (1, R)
                  and tuple(raw_slots.shape) == (1, R),
                  f"qsa_dec_cache_write: raw_pool {tuple(raw_pool.shape)} kv/raw slots {tuple(kv_slots.shape)}")
    kernel_assert(R % nprog == 0 and 1 <= R // nprog <= PMAX,
                  f"qsa_dec_cache_write: R={R} over nprog={nprog}")
    if write_comp:
        kernel_assert(tuple(comp.shape) == (R, IDX_DIM) and tuple(comp_pool.shape) == (NBLK, GPB, IDX_DIM)
                      and tuple(comp_slots.shape) == (1, R),
                      f"qsa_dec_cache_write: comp {tuple(comp.shape)} comp_pool {tuple(comp_pool.shape)}")
    if scaled:
        kernel_assert(tuple(inv_kv.shape) == (1, 2), f"qsa_dec_cache_write: inv_kv {tuple(inv_kv.shape)}")

    Rp = R // nprog
    r0 = pid * Rp
    bf16, f32, fp8 = nl.bfloat16, nl.float32, nl.float8_e4m3
    vec, sp, aq = nisa.engine.vector, nisa.engine.sync, nisa.engine.scalar
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error

    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    k_flat = k_in.reshape((NBLK * BLOCK_SIZE, HD))
    v_flat = v_in.reshape((NBLK * BLOCK_SIZE, HD))
    r_flat = raw_pool.reshape((NBLK * RING, IDX_DIM))
    if write_comp:
        cdt = fp8 if comp_pool.dtype != bf16 else bf16
        c_in = comp_pool if comp_pool.dtype in (bf16, fp8) else comp_pool.view(fp8)
        c_flat = c_in.reshape((NBLK * GPB, IDX_DIM))

    # Load this program's rows into SBUF
    k_sb = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    v_sb = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    rk_sb = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_sb, src=k.ap(pattern=[[HD, Rp], [1, HD]], offset=r0 * HD), oob_mode=oob_err)
    nisa.dma_copy(dst=v_sb, src=v.ap(pattern=[[HD, Rp], [1, HD]], offset=r0 * HD), oob_mode=oob_err)
    nisa.dma_copy(dst=rk_sb, src=raw_k.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=r0 * IDX_DIM),
                  oob_mode=oob_err)
    if write_comp:
        cp_sb = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=cp_sb, src=comp.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=r0 * IDX_DIM),
                      oob_mode=oob_err)

    # Load and clamp all slot offsets (B07)
    kv_offs = _load_clamped_offsets(kv_slots, r0, Rp, NBLK * BLOCK_SIZE - 1, sp)
    rw_offs = _load_clamped_offsets(raw_slots, r0, Rp, NBLK * RING - 1, aq)
    if write_comp:
        cw_offs = _load_clamped_offsets(comp_slots, r0, Rp, NBLK * GPB - 1, sp)

    # Optional inverse scales (broadcast to contiguous (Rp, 1) fp32 tiles)
    inv_k_sb = None
    inv_v_sb = None
    if scaled:
        if kdt == fp8:
            inv_k_sb = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=inv_k_sb, src=inv_kv.ap(pattern=[[0, Rp], [1, 1]], offset=0), oob_mode=oob_err)
        if vdt == fp8:
            inv_v_sb = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=inv_v_sb, src=inv_kv.ap(pattern=[[0, Rp], [1, 1]], offset=1), oob_mode=oob_err)

    # Quantize to pool dtypes in SBUF (bf16 is a no-op; fp8 clamps to [-240, 240] then casts via ScalarE)
    k_out = _quant_to_pool(k_sb, kdt, Rp, HD, inv_k_sb)
    v_out = _quant_to_pool(v_sb, vdt, Rp, HD, inv_v_sb)
    if write_comp:
        cp_out = _quant_to_pool(cp_sb, cdt, Rp, IDX_DIM, None)

    # Dual-queue (Sync + Scalar) HWDGE scatter writes into HBM pools
    for r in range(Rp):
        q0, q1 = (sp, aq) if r % 2 == 0 else (aq, sp)
        nisa.dma_copy(
            dst=k_flat.ap(pattern=[[HD, 1], [1, HD]], offset=0, scalar_offset=kv_offs[r], indirect_dim=0),
            src=k_out[r:r + 1, :], dge_mode=hw, engine=q0, oob_mode=oob_err,
        )
        nisa.dma_copy(
            dst=v_flat.ap(pattern=[[HD, 1], [1, HD]], offset=0, scalar_offset=kv_offs[r], indirect_dim=0),
            src=v_out[r:r + 1, :], dge_mode=hw, engine=q1, oob_mode=oob_err,
        )
        nisa.dma_copy(
            dst=r_flat.ap(pattern=[[IDX_DIM, 1], [1, IDX_DIM]], offset=0, scalar_offset=rw_offs[r], indirect_dim=0),
            src=rk_sb[r:r + 1, :], dge_mode=hw, engine=q0, oob_mode=oob_err,
        )
        if write_comp:
            nisa.dma_copy(
                dst=c_flat.ap(pattern=[[IDX_DIM, 1], [1, IDX_DIM]], offset=0, scalar_offset=cw_offs[r],
                              indirect_dim=0),
                src=cp_out[r:r + 1, :], dge_mode=hw, engine=q1, oob_mode=oob_err,
            )

    # Symmetric live runtime sync output (0 <= kv_offs[0] < NBLK * 32 << 3e38) + cross-core shared_hbm barrier
    sync_sb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sync_sb, src=kv_offs[0], engine=vec)
    sync_out = nl.ndarray((nprog, 1), dtype=f32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=sync_out.ap(pattern=[[1, 1], [1, 1]], offset=pid), src=sync_sb, oob_mode=oob_err)
    if nprog > 1:
        nisa.core_barrier(data=sync_out, cores=(0, 1))
    return sync_out


# --------------------------------------------------------------------------------------------- top-level B03 entries
def qsa_dec_raw_gather(raw_pool, raw_gslots):
    return _raw_gather(raw_pool, raw_gslots)


def qsa_dec_cache_write_kvrc(k, v, raw_k, comp, k_pool, v_pool, raw_pool, comp_pool,
                             kv_slots, raw_slots, comp_slots):
    return _cache_write(k, v, raw_k, comp, k_pool, v_pool, raw_pool, comp_pool,
                        kv_slots, raw_slots, comp_slots, None, write_comp=True, scaled=False)


def qsa_dec_cache_write_kvrc_scaled(k, v, raw_k, comp, k_pool, v_pool, raw_pool, comp_pool,
                                    kv_slots, raw_slots, comp_slots, inv_kv):
    return _cache_write(k, v, raw_k, comp, k_pool, v_pool, raw_pool, comp_pool,
                        kv_slots, raw_slots, comp_slots, inv_kv, write_comp=True, scaled=True)


def qsa_dec_cache_write_kvr(k, v, raw_k, k_pool, v_pool, raw_pool, kv_slots, raw_slots):
    return _cache_write(k, v, raw_k, None, k_pool, v_pool, raw_pool, None,
                        kv_slots, raw_slots, None, None, write_comp=False, scaled=False)


def qsa_dec_cache_write_kvr_scaled(k, v, raw_k, k_pool, v_pool, raw_pool, kv_slots, raw_slots, inv_kv):
    return _cache_write(k, v, raw_k, None, k_pool, v_pool, raw_pool, None,
                        kv_slots, raw_slots, None, inv_kv, write_comp=False, scaled=True)


# ============================================================================================= fused post-proj + write
def _apply_rope(buf, c0: int, cos_sb, sin_sb, t1, t2, t3, t4, vec):
    """In-place NeoX RoPE on channels [c0, c0 + 64) of `buf (Rp, W)` bf16 using fp32 cos/sin (Rp, 32)."""
    nisa.tensor_tensor(dst=t1, data1=buf[:, c0:c0 + ROT_HALF], data2=cos_sb, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=t2, data1=buf[:, c0 + ROT_HALF:c0 + ROT_DIM], data2=sin_sb, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=t3, data1=buf[:, c0 + ROT_HALF:c0 + ROT_DIM], data2=cos_sb, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=t4, data1=buf[:, c0:c0 + ROT_HALF], data2=sin_sb, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=buf[:, c0:c0 + ROT_HALF], data1=t1, data2=t2, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=buf[:, c0 + ROT_HALF:c0 + ROT_DIM], data1=t3, data2=t4, op=nl.add, engine=vec)


def _vec_to_scalar_offs(vec_off, Rp: int, engine):
    """Repack a `(Rp, 1)` int32 SBUF offset vector into `Rp` 32-partition-aligned `(1, 1)` SBUF scalar offset tiles
    via a tiny private HBM scratch on `engine` (HWDGE)."""
    i32 = nl.int32
    vec = nisa.engine.vector
    hw, oob_err = nisa.dge_mode.hwdge, nisa.oob_mode.error
    oh = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=oh, src=vec_off, dge_mode=hw, engine=engine, oob_mode=oob_err)
    row = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=oh.reshape((1, Rp)), dge_mode=hw, engine=engine, oob_mode=oob_err)
    offs = []
    for r in range(Rp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=row[0:1, r:r + 1], engine=vec)
        offs.append(ob)
    return offs


def _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                     k_pool, v_pool, raw_pool, comp_pool, inv_kv, *,
                     kv_shards: int, write_comp: bool, scaled: bool, use_hwdge: bool,
                     comp_slot=None, row_comp_slots=None, write_comp_slot: bool = False):
    """Fused LNC2 decode post-GEMM QSA kernel:
      slots (`lbt` gather) + `rope_lookup` + Gemma RMSNorm & RoPE (`q`, `k`, `q_idx`) + `raw_pool` 4-token gather
      + cross-row MTP `hit @ raw_k` blend + `indexer_compress` (`mean` + `idx_k_ln` + RoPE) + FP8 clamp/quant
      + in-place scatter writes (`k_pool`, `v_pool`, `raw_pool`[, `comp_pool`]).

    Inputs:
      all_out    [R, W_out] bf16        output of `F.linear(x, w["qkv_idx_proj"])`:
                                        `[q (Hq*256) | gate (Hq*256) | k (256) | v (256) | q_idx (512) | raw_k (128)]`
      rope_tab   [MAX_POS, 64] fp32     `[cos (32) | sin (32)]`
      lbt        [R, LB] int32          local block table
      positions  [R, 1] int32           token positions
      shard_sink [1, 2] int32           `[kv_shard, sink_block]`
      q_norm     [1, 256] bf16          Gemma RMSNorm weight for Q
      k_norm     [1, 256] bf16          Gemma RMSNorm weight for K
      idx_q_ln   [1, 128] bf16          Gemma RMSNorm weight for indexer Q
      idx_k_ln   [1, 128] bf16          Gemma RMSNorm weight for indexer compressed K
      k_pool     [NBLK, 32, 1, 256]     bf16 or fp8
      v_pool     [NBLK, 32, 1, 256]     bf16 or fp8
      raw_pool   [NBLK, RING, 128]      bf16 (`RING` power of 2, multiple of 4)
      comp_pool  [NBLK, 8, 128] | None  bf16 or fp8 (used iff `write_comp`)
      inv_kv     [1, 2] fp32 | None     `[1 / k_scale, 1 / v_scale]` (used iff `scaled`)
    """
    R, W_out = all_out.shape
    MAX_POS, ROT_W = rope_tab.shape
    R_lbt, LB = lbt.shape
    NBLK, BS, HKV, HD_P = k_pool.shape
    NBLK_R, RING, DR = raw_pool.shape
    nprog, pid = _prog()

    kernel_assert(kv_shards in (2, 4), f"qsa_dec_post_proj_write: kv_shards={kv_shards}")
    log_s = 1 if kv_shards == 2 else 2
    kernel_assert(W_out > KVQR_W and (W_out - KVQR_W) % (2 * HD) == 0,
                  f"qsa_dec_post_proj_write: bad all_out width {W_out}")
    q_half = (W_out - KVQR_W) // 2
    Hq = q_half // HD
    kernel_assert(Hq >= 1 and ROT_W == ROT_DIM, f"qsa_dec_post_proj_write: Hq={Hq}, rope_tab {tuple(rope_tab.shape)}")
    kernel_assert(R_lbt == R and tuple(positions.shape) == (R, 1) and tuple(shard_sink.shape) == (1, 2),
                  f"qsa_dec_post_proj_write: lbt {tuple(lbt.shape)} pos {tuple(positions.shape)}")
    kernel_assert(tuple(q_norm.shape) == (1, HD) and tuple(k_norm.shape) == (1, HD)
                  and tuple(idx_q_ln.shape) == (1, IDX_DIM) and tuple(idx_k_ln.shape) == (1, IDX_DIM),
                  "qsa_dec_post_proj_write: norm weight shapes")
    kernel_assert(BS == BLOCK_SIZE and HKV == 1 and HD_P == HD and tuple(v_pool.shape) == tuple(k_pool.shape),
                  f"qsa_dec_post_proj_write: k/v pool shapes {tuple(k_pool.shape)} / {tuple(v_pool.shape)}")
    kernel_assert(NBLK_R == NBLK and DR == IDX_DIM and RING % RATIO == 0 and (RING & (RING - 1)) == 0,
                  f"qsa_dec_post_proj_write: raw_pool {tuple(raw_pool.shape)}")
    kernel_assert(NBLK * BLOCK_SIZE < (1 << 24) and NBLK * RING < (1 << 24) and R * LB < (1 << 24),
                  "qsa_dec_post_proj_write: indices must stay fp32-exact (< 2^24)")
    kernel_assert(R % nprog == 0 and 1 <= R <= PMAX, f"qsa_dec_post_proj_write: R={R} over nprog={nprog}")
    if write_comp:
        kernel_assert(tuple(comp_pool.shape) == (NBLK, GPB, IDX_DIM),
                      f"qsa_dec_post_proj_write: comp_pool {tuple(comp_pool.shape)}")
    if write_comp_slot:
        kernel_assert(write_comp and kv_shards == 2,
                      f"qsa_dec_post_proj_write: write_comp_slot requires write_comp=True, kv_shards=2")
        S_COMP, MAX_NLB, GPB_CS, IDX_CS = comp_slot.shape
        kernel_assert(GPB_CS == GPB and IDX_CS == IDX_DIM and tuple(row_comp_slots.shape) == (R, 1),
                      f"qsa_dec_post_proj_write: comp_slot {tuple(comp_slot.shape)}, row_comp_slots {tuple(row_comp_slots.shape)}")
        kernel_assert(S_COMP * MAX_NLB * GPB < (1 << 24),
                      f"qsa_dec_post_proj_write: comp_slot size {S_COMP * MAX_NLB * GPB} exceeds fp32-exact 2^24")
    if scaled:
        kernel_assert(tuple(inv_kv.shape) == (1, 2), f"qsa_dec_post_proj_write: inv_kv {tuple(inv_kv.shape)}")

    Rp = R // nprog
    r0 = pid * Rp
    Rp_e = Rp + (Rp % 2)
    R4 = RING // RATIO
    NG4 = NBLK * R4
    bf16, f32, i32, fp8 = nl.bfloat16, nl.float32, nl.int32, nl.float8_e4m3
    vec, tens, sp, aq = nisa.engine.vector, nisa.engine.tensor, nisa.engine.sync, nisa.engine.scalar
    hw, st, oob_err = nisa.dge_mode.hwdge, nisa.dge_mode.none, nisa.oob_mode.error

    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    k_flat = k_in.reshape((NBLK * BLOCK_SIZE, HD))
    v_flat = v_in.reshape((NBLK * BLOCK_SIZE, HD))
    r_flat = raw_pool.reshape((NBLK * RING, IDX_DIM))
    raw_g4 = raw_pool.reshape((NG4, G4_W))
    if write_comp:
        cdt = fp8 if comp_pool.dtype != bf16 else bf16
        c_in = comp_pool if comp_pool.dtype in (bf16, fp8) else comp_pool.view(fp8)
        c_flat = c_in.reshape((NBLK * GPB, IDX_DIM))
    if write_comp_slot:
        kernel_assert((comp_slot.dtype == bf16) == (comp_pool.dtype == bf16),
                      f"qsa_dec_post_proj_write: comp_slot dtype {comp_slot.dtype} != comp_pool {comp_pool.dtype}")
        cs_in = comp_slot if comp_slot.dtype in (bf16, fp8) else comp_slot.view(fp8)
        cs_flat = cs_in.reshape((S_COMP * MAX_NLB * GPB, IDX_DIM))

    q_out = nl.ndarray((R, Hq, HD), dtype=bf16, buffer=nl.shared_hbm)
    q_idx_out = nl.ndarray((R, IDX_HEADS, IDX_DIM), dtype=bf16, buffer=nl.shared_hbm)
    q_out_2d = q_out.reshape((R, q_half))
    qi_out_2d = q_idx_out.reshape((R, IDX_HEADS * IDX_DIM))
    if not write_comp:
        comp_out = nl.ndarray((R, IDX_DIM), dtype=bf16, buffer=nl.shared_hbm)
        comp_wslots_out = nl.ndarray((R, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---- 1. Slot addressing in SBUF (all R rows for `hit`, plus program's Rp rows at partition 0)
    pos_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_all, src=positions, dge_mode=st, oob_mode=oob_err)
    nisa.tensor_scalar(dst=pos_all, data=pos_all, op0=nl.maximum, operand0=0, engine=vec)

    pos_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_p, src=positions.ap(pattern=[[1, Rp], [1, 1]], offset=r0), dge_mode=st, oob_mode=oob_err)
    nisa.tensor_scalar(dst=pos_p, data=pos_p, op0=nl.maximum, operand0=0, engine=vec)

    sh_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    sk_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sh_all, src=shard_sink.ap(pattern=[[0, R], [1, 1]], offset=0), dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=sk_all, src=shard_sink.ap(pattern=[[0, R], [1, 1]], offset=1), dge_mode=st, oob_mode=oob_err)
    sh_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    sk_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_all_f, src=sh_all, engine=vec)
    nisa.tensor_copy(dst=sk_all_f, src=sk_all, engine=vec)

    sh_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    sk_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_p_f, src=sh_all_f[0:Rp, :], engine=vec)
    nisa.tensor_copy(dst=sk_p_f, src=sk_all_f[0:Rp, :], engine=vec)

    # Single SWDGE gather of `phys = lbt[r, min((pos // 32) // kv_shards, LB - 1)]` across all R rows
    blk_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=blk_all, data=pos_all, op0=nl.right_shift, operand0=5, engine=vec)
    bcol_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bcol_all, data=blk_all, op0=nl.right_shift, operand0=log_s, engine=vec)
    nisa.tensor_scalar(dst=bcol_all, data=bcol_all, op0=nl.minimum, operand0=LB - 1, engine=vec)
    r_iota = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=r_iota, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    r_iota_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    bcol_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    lbt_idx_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    lbt_idx = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r_iota_f, src=r_iota, engine=vec)
    nisa.tensor_copy(dst=bcol_f, src=bcol_all, engine=vec)
    nisa.scalar_tensor_tensor(dst=lbt_idx_f, data=r_iota_f, op0=nl.multiply, operand0=float(LB),
                              op1=nl.add, operand1=bcol_f)
    nisa.tensor_copy(dst=lbt_idx, src=lbt_idx_f, engine=vec)
    nisa.tensor_scalar(dst=lbt_idx, data=lbt_idx, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=R * LB - 1, engine=vec)

    lbt_flat = lbt.reshape((R * LB, 1))
    phys_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=phys_all,
                  src=lbt_flat.ap(pattern=[[1, R], [1, 1]], offset=0, vector_offset=lbt_idx, indirect_dim=0),
                  oob_mode=oob_err)
    nisa.tensor_scalar(dst=phys_all, data=phys_all, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=NBLK - 1, engine=vec)

    # Extract this program's `phys_p` at partition 0 via a tiny private HBM bounce (handles arbitrary Rp cleanly)
    phys_h = nl.ndarray((R, 1), dtype=i32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=phys_h, src=phys_all, dge_mode=hw, engine=sp, oob_mode=oob_err)
    phys_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=phys_p, src=phys_h.ap(pattern=[[1, Rp], [1, 1]], offset=r0), dge_mode=hw, engine=sp,
                  oob_mode=oob_err)

    # All-row `own_raw_all_f` & `pos_all_f` for cross-row MTP `hit`
    bms_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bms_all, data=blk_all, op0=nl.bitwise_and, operand0=kv_shards - 1, engine=vec)
    bms_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bms_all_f, src=bms_all, engine=vec)
    own_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    not_own_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=own_all_f, data1=bms_all_f, data2=sh_all_f, op=nl.equal, engine=vec)
    nisa.tensor_scalar(dst=not_own_all_f, data=own_all_f, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    phys_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=phys_all_f, src=phys_all, engine=vec)
    po_all_a = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    po_all_b = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    phys_own_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=po_all_a, data1=own_all_f, data2=phys_all_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=po_all_b, data1=not_own_all_f, data2=sk_all_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=phys_own_all_f, data1=po_all_a, data2=po_all_b, op=nl.add, engine=vec)
    pmr_all = nl.ndarray((R, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pmr_all, data=pos_all, op0=nl.bitwise_and, operand0=RING - 1, engine=vec)
    pmr_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pmr_all_f, src=pmr_all, engine=vec)
    own_raw_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=own_raw_all_f, data=phys_own_all_f, op0=nl.multiply, operand0=float(RING),
                              op1=nl.add, operand1=pmr_all_f)
    pos_all_f = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos_all_f, src=pos_all, engine=vec)

    # Program-local (Rp, 1) slot vectors at partition 0
    blk_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    bms_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=blk_p, data=pos_p, op0=nl.right_shift, operand0=5, engine=vec)
    nisa.tensor_scalar(dst=bms_p, data=blk_p, op0=nl.bitwise_and, operand0=kv_shards - 1, engine=vec)
    bms_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bms_p_f, src=bms_p, engine=vec)
    own_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    not_own_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=own_p_f, data1=bms_p_f, data2=sh_p_f, op=nl.equal, engine=vec)
    nisa.tensor_scalar(dst=not_own_p_f, data=own_p_f, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    phys_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=phys_p_f, src=phys_p, engine=vec)
    po_p_a = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    po_p_b = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    phys_own_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=po_p_a, data1=own_p_f, data2=phys_p_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=po_p_b, data1=not_own_p_f, data2=sk_p_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=phys_own_p_f, data1=po_p_a, data2=po_p_b, op=nl.add, engine=vec)

    pm32_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    pmr_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    pm4_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pm32_p, data=pos_p, op0=nl.bitwise_and, operand0=BLOCK_SIZE - 1, engine=vec)
    nisa.tensor_scalar(dst=pmr_p, data=pos_p, op0=nl.bitwise_and, operand0=RING - 1, engine=vec)
    nisa.tensor_scalar(dst=pm4_p, data=pos_p, op0=nl.bitwise_and, operand0=RATIO - 1, engine=vec)
    pm32_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    pmr_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    pm4_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pm32_p_f, src=pm32_p, engine=vec)
    nisa.tensor_copy(dst=pmr_p_f, src=pmr_p, engine=vec)
    nisa.tensor_copy(dst=pm4_p_f, src=pm4_p, engine=vec)

    pos_p1 = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    g_tmp = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    g_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pos_p1, data=pos_p, op0=nl.add, operand0=1, engine=vec)
    nisa.tensor_scalar(dst=g_tmp, data=pos_p1, op0=nl.right_shift, operand0=2, engine=vec)
    nisa.tensor_scalar(dst=g_p, data=g_tmp, op0=nl.subtract, operand0=1, op1=nl.maximum, operand1=0, engine=vec)
    g_m8 = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g_m8, data=g_p, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
    g_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    g_m8_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    g_r4_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=g_p_f, src=g_p, engine=vec)
    nisa.tensor_copy(dst=g_m8_f, src=g_m8, engine=vec)
    if R4 == 1:
        nisa.memset(dst=g_r4_f, value=0.0, engine=vec)
    else:
        g_r4 = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g_r4, data=g_p, op0=nl.bitwise_and, operand0=R4 - 1, engine=vec)
        nisa.tensor_copy(dst=g_r4_f, src=g_r4, engine=vec)

    is_m4_3 = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    keep_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    gvalid_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    not_gv_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=is_m4_3, data=pm4_p_f, op0=nl.equal, operand0=float(RATIO - 1), engine=vec)
    nisa.tensor_scalar(dst=keep_f, data=is_m4_3, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nisa.tensor_tensor(dst=gvalid_f, data1=is_m4_3, data2=own_p_f, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=not_gv_f, data=gvalid_f, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)

    # kv_slots_p, own_raw_p, raw_wslots_p, comp_wslots_p, raw_gslots_p (all clamped in SBUF for B07)
    kv_sf = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    kv_off_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=kv_sf, data=phys_own_p_f, op0=nl.multiply, operand0=float(BLOCK_SIZE),
                              op1=nl.add, operand1=pm32_p_f)
    nisa.tensor_copy(dst=kv_off_p, src=kv_sf, engine=vec)
    nisa.tensor_scalar(dst=kv_off_p, data=kv_off_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=NBLK * BLOCK_SIZE - 1, engine=vec)

    own_raw_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    sink_raw_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rw_a = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rw_b = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rw_sf = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rw_off_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=own_raw_p_f, data=phys_own_p_f, op0=nl.multiply, operand0=float(RING),
                              op1=nl.add, operand1=pmr_p_f)
    nisa.scalar_tensor_tensor(dst=sink_raw_p_f, data=sk_p_f, op0=nl.multiply, operand0=float(RING),
                              op1=nl.add, operand1=pmr_p_f)
    nisa.tensor_tensor(dst=rw_a, data1=keep_f, data2=own_raw_p_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rw_b, data1=is_m4_3, data2=sink_raw_p_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rw_sf, data1=rw_a, data2=rw_b, op=nl.add, engine=vec)
    nisa.tensor_copy(dst=rw_off_p, src=rw_sf, engine=vec)
    nisa.tensor_scalar(dst=rw_off_p, data=rw_off_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=NBLK * RING - 1, engine=vec)

    cw_own_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    cw_sk_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    cw_a = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    cw_b = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    cw_sf = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    cw_off_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=cw_own_f, data=phys_p_f, op0=nl.multiply, operand0=float(GPB),
                              op1=nl.add, operand1=g_m8_f)
    nisa.scalar_tensor_tensor(dst=cw_sk_f, data=sk_p_f, op0=nl.multiply, operand0=float(GPB),
                              op1=nl.add, operand1=g_m8_f)
    nisa.tensor_tensor(dst=cw_a, data1=gvalid_f, data2=cw_own_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=cw_b, data1=not_gv_f, data2=cw_sk_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=cw_sf, data1=cw_a, data2=cw_b, op=nl.add, engine=vec)
    nisa.tensor_copy(dst=cw_off_p, src=cw_sf, engine=vec)
    nisa.tensor_scalar(dst=cw_off_p, data=cw_off_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=NBLK * GPB - 1, engine=vec)

    if write_comp_slot:
        # Mirror offset into `comp_slot[slot_eff, lb_eff, g_m8_eff]` (invalid/non-owner rows -> pad slot 0, lb 0, g 0)
        csl_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=csl_p, src=row_comp_slots.ap(pattern=[[1, Rp], [1, 1]], offset=r0),
                      dge_mode=st, oob_mode=oob_err)
        nisa.tensor_scalar(dst=csl_p, data=csl_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                           operand1=S_COMP - 1, engine=vec)
        lb_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lb_p, data=blk_p, op0=nl.right_shift, operand0=log_s, engine=vec)
        nisa.tensor_scalar(dst=lb_p, data=lb_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                           operand1=MAX_NLB - 1, engine=vec)
        csl_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        lb_p_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=csl_p_f, src=csl_p, engine=vec)
        nisa.tensor_copy(dst=lb_p_f, src=lb_p, engine=vec)
        csl_eff = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        lb_eff = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        gm8_eff = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        cs_blk_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        cs_sf = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
        cs_off_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=csl_eff, data1=csl_p_f, data2=gvalid_f, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=lb_eff, data1=lb_p_f, data2=gvalid_f, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=gm8_eff, data1=g_m8_f, data2=gvalid_f, op=nl.multiply, engine=vec)
        nisa.scalar_tensor_tensor(dst=cs_blk_f, data=csl_eff, op0=nl.multiply, operand0=float(MAX_NLB),
                                  op1=nl.add, operand1=lb_eff)
        nisa.scalar_tensor_tensor(dst=cs_sf, data=cs_blk_f, op0=nl.multiply, operand0=float(GPB),
                                  op1=nl.add, operand1=gm8_eff)
        nisa.tensor_copy(dst=cs_off_p, src=cs_sf, engine=vec)
        nisa.tensor_scalar(dst=cs_off_p, data=cs_off_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                           operand1=S_COMP * MAX_NLB * GPB - 1, engine=vec)

    rg_own_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rg_sk_f = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rg_a = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rg_b = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rg_sf = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    rg_off_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=rg_own_f, data=phys_p_f, op0=nl.multiply, operand0=float(R4),
                              op1=nl.add, operand1=g_r4_f)
    nisa.tensor_scalar(dst=rg_sk_f, data=sk_p_f, op0=nl.multiply, operand0=float(R4), engine=vec)
    nisa.tensor_tensor(dst=rg_a, data1=gvalid_f, data2=rg_own_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rg_b, data1=not_gv_f, data2=rg_sk_f, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rg_sf, data1=rg_a, data2=rg_b, op=nl.add, engine=vec)
    nisa.tensor_copy(dst=rg_off_p, src=rg_sf, engine=vec)
    nisa.tensor_scalar(dst=rg_off_p, data=rg_off_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=NG4 - 1, engine=vec)

    # RoPE table indices clamped to [0, MAX_POS - 1]
    pos_rope_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    g4_rope_p = nl.ndarray((Rp, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pos_rope_p, data=pos_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=MAX_POS - 1, engine=vec)
    nisa.tensor_scalar(dst=g4_rope_p, data=g_p, op0=nl.left_shift, operand0=2, engine=vec)
    nisa.tensor_scalar(dst=g4_rope_p, data=g4_rope_p, op0=nl.maximum, operand0=0, op1=nl.minimum,
                       operand1=MAX_POS - 1, engine=vec)

    # ---- 2. Launch SWDGE gathers early (raw_gather + rope_tab), overlapped with static loads of all_out & norms
    old_sb = nl.ndarray((Rp, G4_W), dtype=bf16, buffer=nl.sbuf)
    if use_hwdge:
        rg_offs = _vec_to_scalar_offs(rg_off_p, Rp, sp)
        for r in range(Rp):
            nisa.dma_copy(dst=old_sb[r:r + 1, :],
                          src=raw_g4.ap(pattern=[[G4_W, 1], [1, G4_W]], offset=0, scalar_offset=rg_offs[r],
                                        indirect_dim=0),
                          dge_mode=hw, engine=sp if r % 2 == 0 else aq, oob_mode=oob_err)
    else:
        nisa.dma_copy(dst=old_sb,
                      src=raw_g4.ap(pattern=[[G4_W, Rp], [1, G4_W]], offset=0, vector_offset=rg_off_p, indirect_dim=0),
                      oob_mode=oob_err)

    cs_p = nl.ndarray((Rp, ROT_DIM), dtype=f32, buffer=nl.sbuf)
    cs4_p = nl.ndarray((Rp, ROT_DIM), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs_p,
                  src=rope_tab.ap(pattern=[[ROT_DIM, Rp], [1, ROT_DIM]], offset=0, vector_offset=pos_rope_p,
                                  indirect_dim=0),
                  oob_mode=oob_err)
    nisa.dma_copy(dst=cs4_p,
                  src=rope_tab.ap(pattern=[[ROT_DIM, Rp], [1, ROT_DIM]], offset=0, vector_offset=g4_rope_p,
                                  indirect_dim=0),
                  oob_mode=oob_err)

    # Static loads of this program's q, k, v, q_idx, raw_k, all-row raw_k, and 4 norm weights (overlap with SWDGE!)
    q_sb = nl.ndarray((Rp, q_half), dtype=bf16, buffer=nl.sbuf)
    kvqr_sb = nl.ndarray((Rp, KVQR_W), dtype=bf16, buffer=nl.sbuf)
    rk_all = nl.ndarray((R, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=all_out.ap(pattern=[[W_out, Rp], [1, q_half]], offset=r0 * W_out),
                  dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=kvqr_sb, src=all_out.ap(pattern=[[W_out, Rp], [1, KVQR_W]], offset=r0 * W_out + 2 * q_half),
                  dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=rk_all, src=all_out.ap(pattern=[[W_out, R], [1, IDX_DIM]], offset=2 * q_half + 2 * HD + 4 * IDX_DIM),
                  dge_mode=st, oob_mode=oob_err)

    qn_b = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    kn_b = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    iq_b = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    ik_b = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qn_b, src=q_norm.ap(pattern=[[0, Rp], [1, HD]], offset=0), dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=kn_b, src=k_norm.ap(pattern=[[0, Rp], [1, HD]], offset=0), dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=iq_b, src=idx_q_ln.ap(pattern=[[0, Rp], [1, IDX_DIM]], offset=0), dge_mode=st, oob_mode=oob_err)
    nisa.dma_copy(dst=ik_b, src=idx_k_ln.ap(pattern=[[0, Rp], [1, IDX_DIM]], offset=0), dge_mode=st, oob_mode=oob_err)

    qn_w1 = nl.ndarray((Rp, HD), dtype=f32, buffer=nl.sbuf)
    kn_w1 = nl.ndarray((Rp, HD), dtype=f32, buffer=nl.sbuf)
    iq_w1 = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)
    ik_w1 = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qn_w1, data=qn_b, op0=nl.add, operand0=1.0, engine=vec)
    nisa.tensor_scalar(dst=kn_w1, data=kn_b, op0=nl.add, operand0=1.0, engine=vec)
    nisa.tensor_scalar(dst=iq_w1, data=iq_b, op0=nl.add, operand0=1.0, engine=vec)
    nisa.tensor_scalar(dst=ik_w1, data=ik_b, op0=nl.add, operand0=1.0, engine=vec)

    inv_k_sb = None
    inv_v_sb = None
    if scaled:
        if kdt == fp8:
            inv_k_sb = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=inv_k_sb, src=inv_kv.ap(pattern=[[0, Rp], [1, 1]], offset=0),
                          dge_mode=st, oob_mode=oob_err)
        if vdt == fp8:
            inv_v_sb = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=inv_v_sb, src=inv_kv.ap(pattern=[[0, Rp], [1, 1]], offset=1),
                          dge_mode=st, oob_mode=oob_err)

    # ---- 3. Batched Gemma RMSNorm + NeoX RoPE for q (Hq heads), k (1 head), q_idx (4 heads)
    # Batch ALL (Hq + 5) ScalarE square+reduce calls together -> ONE ScalarE rsqrt call (minimizes LUT switches!)
    N_NORM = Hq + 1 + IDX_HEADS
    ss_all = nl.ndarray((Rp, N_NORM), dtype=f32, buffer=nl.sbuf)
    ms_all = nl.ndarray((Rp, N_NORM), dtype=f32, buffer=nl.sbuf)
    inv_all = nl.ndarray((Rp, N_NORM), dtype=f32, buffer=nl.sbuf)
    sq256 = nl.ndarray((Rp, HD), dtype=f32, buffer=nl.sbuf)
    sq128 = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)

    for h in range(Hq):
        nisa.activation(dst=sq256, op=nl.square, data=q_sb[:, h * HD:(h + 1) * HD],
                        reduce_op=nl.add, reduce_res=ss_all[:, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
    nisa.activation(dst=sq256, op=nl.square, data=kvqr_sb[:, 0:HD],
                    reduce_op=nl.add, reduce_res=ss_all[:, Hq:Hq + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
    for h in range(IDX_HEADS):
        c0 = 2 * HD + h * IDX_DIM
        nisa.activation(dst=sq128, op=nl.square, data=kvqr_sb[:, c0:c0 + IDX_DIM],
                        reduce_op=nl.add, reduce_res=ss_all[:, Hq + 1 + h:Hq + 2 + h],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)

    nisa.tensor_scalar(dst=ms_all[:, 0:Hq + 1], data=ss_all[:, 0:Hq + 1], op0=nl.multiply, operand0=1.0 / HD,
                       op1=nl.add, operand1=EPS, engine=vec)
    nisa.tensor_scalar(dst=ms_all[:, Hq + 1:N_NORM], data=ss_all[:, Hq + 1:N_NORM], op0=nl.multiply,
                       operand0=1.0 / IDX_DIM, op1=nl.add, operand1=EPS, engine=vec)
    nisa.activation(dst=inv_all, op=nl.rsqrt, data=ms_all)

    cos_p = cs_p[:, 0:ROT_HALF]
    sin_p = cs_p[:, ROT_HALF:ROT_DIM]
    t1 = nl.ndarray((Rp, ROT_HALF), dtype=f32, buffer=nl.sbuf)
    t2 = nl.ndarray((Rp, ROT_HALF), dtype=f32, buffer=nl.sbuf)
    t3 = nl.ndarray((Rp, ROT_HALF), dtype=f32, buffer=nl.sbuf)
    t4 = nl.ndarray((Rp, ROT_HALF), dtype=f32, buffer=nl.sbuf)

    q_rot = nl.ndarray((Rp, q_half), dtype=bf16, buffer=nl.sbuf)
    for h in range(Hq):
        c0 = h * HD
        nisa.scalar_tensor_tensor(dst=q_rot[:, c0:c0 + HD], data=q_sb[:, c0:c0 + HD],
                                  op0=nl.multiply, operand0=inv_all[:, h:h + 1], op1=nl.multiply, operand1=qn_w1)
        _apply_rope(q_rot, c0, cos_p, sin_p, t1, t2, t3, t4, vec)
    nisa.dma_copy(dst=q_out_2d.ap(pattern=[[q_half, Rp], [1, q_half]], offset=r0 * q_half), src=q_rot,
                  dge_mode=st, oob_mode=oob_err)

    k_rot = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=k_rot, data=kvqr_sb[:, 0:HD],
                              op0=nl.multiply, operand0=inv_all[:, Hq:Hq + 1], op1=nl.multiply, operand1=kn_w1)
    _apply_rope(k_rot, 0, cos_p, sin_p, t1, t2, t3, t4, vec)

    qi_rot = nl.ndarray((Rp, IDX_HEADS * IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    for h in range(IDX_HEADS):
        sc0 = 2 * HD + h * IDX_DIM
        dc0 = h * IDX_DIM
        nisa.scalar_tensor_tensor(dst=qi_rot[:, dc0:dc0 + IDX_DIM], data=kvqr_sb[:, sc0:sc0 + IDX_DIM],
                                  op0=nl.multiply, operand0=inv_all[:, Hq + 1 + h:Hq + 2 + h],
                                  op1=nl.multiply, operand1=iq_w1)
        _apply_rope(qi_rot, dc0, cos_p, sin_p, t1, t2, t3, t4, vec)
    nisa.dma_copy(dst=qi_out_2d.ap(pattern=[[IDX_HEADS * IDX_DIM, Rp], [1, IDX_HEADS * IDX_DIM]],
                                   offset=r0 * IDX_HEADS * IDX_DIM),
                  src=qi_rot, dge_mode=st, oob_mode=oob_err)

    # ---- 4. Cross-row MTP `hit @ raw_k` + `where(is_new, new, old)` + `indexer_compress`
    # Broadcast (4 * g_p, 4 * raw_gslots_p) across all R rows via one bit-exact fp32 nc_transpose + private_hbm
    gs2 = nl.ndarray((Rp_e, 2), dtype=f32, buffer=nl.sbuf)
    if Rp_e > Rp:
        nisa.memset(dst=gs2, value=0.0, engine=vec)
    nisa.tensor_scalar(dst=gs2[0:Rp, 0:1], data=g_p_f, op0=nl.multiply, operand0=float(RATIO), engine=vec)
    nisa.tensor_scalar(dst=gs2[0:Rp, 1:2], data=rg_sf, op0=nl.multiply, operand0=float(RATIO), engine=vec)
    ps_gs = nl.ndarray((2, Rp_e), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_gs, data=gs2, engine=tens)
    gs_T = nl.ndarray((2, Rp_e), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gs_T, src=ps_gs, engine=vec)
    gs_h = nl.ndarray((2, Rp_e), dtype=f32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=gs_h, src=gs_T, dge_mode=hw, engine=sp, oob_mode=oob_err)
    g4_bcast = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    rs4_bcast = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g4_bcast, src=gs_h.ap(pattern=[[0, R], [1, Rp]], offset=0), dge_mode=hw, engine=sp,
                  oob_mode=oob_err)
    nisa.dma_copy(dst=rs4_bcast, src=gs_h.ap(pattern=[[0, R], [1, Rp]], offset=Rp_e), dge_mode=hw, engine=sp,
                  oob_mode=oob_err)

    rk_and_ones = nl.ndarray((R, IDX_DIM + 2), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rk_and_ones[:, 0:IDX_DIM], src=rk_all, engine=vec)
    nisa.memset(dst=rk_and_ones[:, IDX_DIM:IDX_DIM + 2], value=1.0, engine=vec)

    tok_m = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    slot_m = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    h_tok = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    h_slot = nl.ndarray((R, Rp), dtype=f32, buffer=nl.sbuf)
    hit_m = nl.ndarray((R, Rp), dtype=bf16, buffer=nl.sbuf)
    new_m = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    cnt_m = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    is_new_m = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    not_new_m = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    t_new = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)
    gr_m = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)
    sum_gr = nl.ndarray((Rp, IDX_DIM), dtype=f32, buffer=nl.sbuf)

    for m in range(RATIO):
        if m == 0:
            tok_b = g4_bcast
            slot_b = rs4_bcast
        else:
            nisa.tensor_scalar(dst=tok_m, data=g4_bcast, op0=nl.add, operand0=float(m), engine=vec)
            nisa.tensor_scalar(dst=slot_m, data=rs4_bcast, op0=nl.add, operand0=float(m), engine=vec)
            tok_b = tok_m
            slot_b = slot_m
        nisa.tensor_scalar(dst=h_tok, data=tok_b, op0=nl.equal, operand0=pos_all_f, engine=vec)
        nisa.tensor_scalar(dst=h_slot, data=slot_b, op0=nl.equal, operand0=own_raw_all_f, engine=vec)
        nisa.tensor_tensor(dst=hit_m, data1=h_tok, data2=h_slot, op=nl.multiply, engine=vec)
        ps_m = nl.ndarray((Rp, IDX_DIM + 2), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps_m, stationary=hit_m, moving=rk_and_ones, accumulate=False)
        nisa.tensor_copy(dst=new_m, src=ps_m[:, 0:IDX_DIM], engine=vec)
        nisa.tensor_copy(dst=cnt_m, src=ps_m[:, IDX_DIM:IDX_DIM + 1], engine=vec)
        nisa.tensor_scalar(dst=is_new_m, data=cnt_m, op0=nl.greater, operand0=0.5, engine=vec)
        nisa.tensor_scalar(dst=not_new_m, data=is_new_m, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
        nisa.tensor_scalar(dst=t_new, data=new_m, op0=nl.multiply, operand0=is_new_m, engine=vec)
        old_m = old_sb[:, m * IDX_DIM:(m + 1) * IDX_DIM]
        if m == 0:
            nisa.scalar_tensor_tensor(dst=sum_gr, data=old_m, op0=nl.multiply, operand0=not_new_m,
                                      op1=nl.add, operand1=t_new)
        else:
            nisa.scalar_tensor_tensor(dst=gr_m, data=old_m, op0=nl.multiply, operand0=not_new_m,
                                      op1=nl.add, operand1=t_new)
            nisa.tensor_tensor(dst=sum_gr, data1=sum_gr, data2=gr_m, op=nl.add, engine=vec)

    pooled = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pooled, data=sum_gr, op0=nl.multiply, operand0=0.25, engine=vec)
    ss_c = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    ms_c = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    inv_c = nl.ndarray((Rp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq128, op=nl.square, data=pooled, reduce_op=nl.add, reduce_res=ss_c,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    nisa.tensor_scalar(dst=ms_c, data=ss_c, op0=nl.multiply, operand0=1.0 / IDX_DIM,
                       op1=nl.add, operand1=EPS, engine=vec)
    nisa.activation(dst=inv_c, op=nl.rsqrt, data=ms_c)
    comp_sb = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=comp_sb, data=pooled, op0=nl.multiply, operand0=inv_c,
                              op1=nl.multiply, operand1=ik_w1)
    _apply_rope(comp_sb, 0, cs4_p[:, 0:ROT_HALF], cs4_p[:, ROT_HALF:ROT_DIM], t1, t2, t3, t4, vec)

    # ---- 5. Quantize k, v[, comp] to pool dtypes (all FP8 ScalarE `copy` casts batched at the end!)
    v_sb = nl.ndarray((Rp, HD), dtype=bf16, buffer=nl.sbuf)
    rk_sb = nl.ndarray((Rp, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=v_sb, src=kvqr_sb[:, HD:2 * HD], engine=vec)
    nisa.tensor_copy(dst=rk_sb, src=kvqr_sb[:, 2 * HD + IDX_HEADS * IDX_DIM:KVQR_W], engine=vec)

    k_out = _quant_to_pool(k_rot, kdt, Rp, HD, inv_k_sb)
    v_out = _quant_to_pool(v_sb, vdt, Rp, HD, inv_v_sb)
    if write_comp:
        cp_out = _quant_to_pool(comp_sb, cdt, Rp, IDX_DIM, None)
    else:
        nisa.dma_copy(dst=comp_out.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=r0 * IDX_DIM),
                      src=comp_sb, dge_mode=st, oob_mode=oob_err)
        nisa.dma_copy(dst=comp_wslots_out.ap(pattern=[[1, Rp], [1, 1]], offset=r0),
                      src=cw_off_p, dge_mode=st, oob_mode=oob_err)

    # Cross-core WAR barrier before `raw_pool` scatter writes: guarantees both cores finished `raw_gather`.
    # Uses an explicit `shared_hbm` token reduced into `sync_out` so MLIR accepts the buffer and never DCEs it.
    bar1 = nl.ndarray((1, nprog), dtype=f32, buffer=nl.shared_hbm)
    b1_sb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=b1_sb, src=rg_off_p[0:1, 0:1], engine=vec)
    nisa.dma_copy(dst=bar1.ap(pattern=[[nprog, 1], [1, 1]], offset=pid), src=b1_sb, oob_mode=oob_err)
    if nprog > 1:
        nisa.core_barrier(data=bar1, cores=(0, 1))
    b1_both = nl.ndarray((1, nprog), dtype=f32, buffer=nl.sbuf)
    b1_sum = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b1_both, src=bar1, oob_mode=oob_err)
    nisa.tensor_reduce(dst=b1_sum, op=nl.add, data=b1_both, axis=1)

    # ---- 6. In-place scatter writes to k_pool, v_pool, raw_pool[, comp_pool[, comp_slot]]
    if use_hwdge:
        kv_offs = _vec_to_scalar_offs(kv_off_p, Rp, sp)
        rw_offs = _vec_to_scalar_offs(rw_off_p, Rp, aq)
        if write_comp:
            cw_offs = _vec_to_scalar_offs(cw_off_p, Rp, sp)
        if write_comp_slot:
            cs_offs = _vec_to_scalar_offs(cs_off_p, Rp, aq)
        for r in range(Rp):
            q0, q1 = (sp, aq) if r % 2 == 0 else (aq, sp)
            nisa.dma_copy(
                dst=k_flat.ap(pattern=[[HD, 1], [1, HD]], offset=0, scalar_offset=kv_offs[r], indirect_dim=0),
                src=k_out[r:r + 1, :], dge_mode=hw, engine=q0, oob_mode=oob_err,
            )
            nisa.dma_copy(
                dst=v_flat.ap(pattern=[[HD, 1], [1, HD]], offset=0, scalar_offset=kv_offs[r], indirect_dim=0),
                src=v_out[r:r + 1, :], dge_mode=hw, engine=q1, oob_mode=oob_err,
            )
            nisa.dma_copy(
                dst=r_flat.ap(pattern=[[IDX_DIM, 1], [1, IDX_DIM]], offset=0, scalar_offset=rw_offs[r],
                              indirect_dim=0),
                src=rk_sb[r:r + 1, :], dge_mode=hw, engine=q0, oob_mode=oob_err,
            )
            if write_comp:
                nisa.dma_copy(
                    dst=c_flat.ap(pattern=[[IDX_DIM, 1], [1, IDX_DIM]], offset=0, scalar_offset=cw_offs[r],
                                  indirect_dim=0),
                    src=cp_out[r:r + 1, :], dge_mode=hw, engine=q1, oob_mode=oob_err,
                )
            if write_comp_slot:
                nisa.dma_copy(
                    dst=cs_flat.ap(pattern=[[IDX_DIM, 1], [1, IDX_DIM]], offset=0, scalar_offset=cs_offs[r],
                                   indirect_dim=0),
                    src=cp_out[r:r + 1, :], dge_mode=hw, engine=q0, oob_mode=oob_err,
                )
    else:
        nisa.dma_copy(
            dst=k_flat.ap(pattern=[[HD, Rp], [1, HD]], offset=0, vector_offset=kv_off_p, indirect_dim=0),
            src=k_out, oob_mode=oob_err,
        )
        nisa.dma_copy(
            dst=v_flat.ap(pattern=[[HD, Rp], [1, HD]], offset=0, vector_offset=kv_off_p, indirect_dim=0),
            src=v_out, oob_mode=oob_err,
        )
        nisa.dma_copy(
            dst=r_flat.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=0, vector_offset=rw_off_p, indirect_dim=0),
            src=rk_sb, oob_mode=oob_err,
        )
        if write_comp:
            nisa.dma_copy(
                dst=c_flat.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=0, vector_offset=cw_off_p, indirect_dim=0),
                src=cp_out, oob_mode=oob_err,
            )
        if write_comp_slot:
            nisa.dma_copy(
                dst=cs_flat.ap(pattern=[[IDX_DIM, Rp], [1, IDX_DIM]], offset=0, vector_offset=cs_off_p, indirect_dim=0),
                src=cp_out, oob_mode=oob_err,
            )

    # Symmetric live runtime sync output + final cross-core barrier for downstream `K_F` RAW visibility
    sync_sb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sync_sb, src=kv_off_p[0:1, 0:1], engine=vec)
    nisa.tensor_tensor(dst=sync_sb, data1=sync_sb, data2=b1_sum, op=nl.add, engine=vec)
    sync_out = nl.ndarray((nprog, 1), dtype=f32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=sync_out.ap(pattern=[[1, 1], [1, 1]], offset=pid), src=sync_sb, oob_mode=oob_err)
    if nprog > 1:
        nisa.core_barrier(data=sync_out, cores=(0, 1))
    if write_comp:
        return q_out, q_idx_out, sync_out
    return q_out, q_idx_out, comp_out, comp_wslots_out, sync_out


# ============================================================================================= optional NKI QKV GEMM
def qsa_dec_qkv_gemm(x, w_t):
    """LNC2 BF16 decode GEMM `x [R, K_in] @ w_t [K_in, N_out] -> out [R, N_out] bf16` (`R <= 128`,
    `K_in % 128 == 0`, `N_out % 128 == 0`). Splits `N_out` evenly across LNC2 (zero `sendrecv`, zero barrier),
    streaming pre-transposed weights through a 6-deep static DMA ring into 2 alternating PSUM banks."""
    R, K_in = x.shape
    K_w, N_out = w_t.shape
    nprog, pid = _prog()
    kernel_assert(K_w == K_in and 1 <= R <= PMAX and K_in % PMAX == 0 and N_out % (nprog * 64) == 0,
                  f"qsa_dec_qkv_gemm: x {tuple(x.shape)} w_t {tuple(w_t.shape)} nprog={nprog}")

    NK = K_in // PMAX
    Np = N_out // nprog
    n0 = pid * Np
    Re = R + (R % 2)
    CT = min(NK, (2 * PSUM_FMAX) // Re)
    bf16, f32 = nl.bfloat16, nl.float32
    tens, vec, act = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar
    st, oob_err = nisa.dge_mode.none, nisa.oob_mode.error

    out = nl.ndarray((R, N_out), dtype=bf16, buffer=nl.shared_hbm)

    # Load x [R, K_in] and transpose once into xT [128, NK, R] (even PSUM column stride Re for B14)
    x_sb = nl.ndarray((R, K_in), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x, dge_mode=st, oob_mode=oob_err)
    xT_sb = nl.ndarray((PMAX, NK, R), dtype=bf16, buffer=nl.sbuf)
    for c0 in range(0, NK, CT):
        cn = min(CT, NK - c0)
        tp = nl.ndarray((PMAX, CT, Re), dtype=bf16, buffer=nl.psum)
        for c in range(cn):
            ki = c0 + c
            nisa.nc_transpose(dst=tp[:, c, 0:R], data=x_sb[:, ki * PMAX:(ki + 1) * PMAX], engine=tens)
        nisa.tensor_copy(dst=xT_sb[:, c0:c0 + cn, 0:R], src=tp[:, 0:cn, 0:R], engine=vec)

    chunks = [(c0, min(PSUM_FMAX, Np - c0)) for c0 in range(0, Np, PSUM_FMAX)]
    items = [(ci, k) for ci in range(len(chunks)) for k in range(NK)]
    n_items = len(items)
    nring = min(6, n_items)
    w_ring = [nl.ndarray((PMAX, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(nring)]
    ps_bufs = [nl.ndarray((R, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2)]
    out_bufs = [nl.ndarray((R, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]

    def load_w(idx):
        ci, k = items[idx]
        c0, cw = chunks[ci]
        nisa.dma_copy(
            dst=w_ring[idx % nring][:, 0:cw],
            src=w_t.ap(pattern=[[N_out, PMAX], [1, cw]], offset=k * PMAX * N_out + n0 + c0),
            dge_mode=st, oob_mode=oob_err,
        )

    for idx in range(nring):
        load_w(idx)

    for idx in range(n_items):
        ci, k = items[idx]
        c0, cw = chunks[ci]
        slot = ci % 2
        nisa.nc_matmul(dst=ps_bufs[slot][:, 0:cw], stationary=xT_sb[:, k, 0:R],
                       moving=w_ring[idx % nring][:, 0:cw], accumulate=(k > 0))
        if idx + nring < n_items:
            load_w(idx + nring)
        if k == NK - 1:
            nisa.tensor_copy(dst=out_bufs[slot][:, 0:cw], src=ps_bufs[slot][:, 0:cw],
                             engine=act if slot == 0 else vec)
            nisa.dma_copy(dst=out.ap(pattern=[[N_out, R], [1, cw]], offset=n0 + c0),
                          src=out_bufs[slot][:, 0:cw], dge_mode=st, oob_mode=oob_err)

    return out


# --------------------------------------------------------------------------------------------- fused B03 entry points
def qsa_dec_post_proj_write_kvrc_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                                    k_pool, v_pool, raw_pool, comp_pool):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, None,
                            kv_shards=2, write_comp=True, scaled=False, use_hwdge=False)


def qsa_dec_post_proj_write_kvrc_scaled_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                           idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, inv_kv,
                            kv_shards=2, write_comp=True, scaled=True, use_hwdge=False)


def qsa_dec_post_proj_write_kvr_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                                   k_pool, v_pool, raw_pool):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, None, None,
                            kv_shards=2, write_comp=False, scaled=False, use_hwdge=False)


def qsa_dec_post_proj_write_kvr_scaled_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                          idx_k_ln, k_pool, v_pool, raw_pool, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, None, inv_kv,
                            kv_shards=2, write_comp=False, scaled=True, use_hwdge=False)


def qsa_dec_post_proj_write_kvrc_hwdge_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                          idx_k_ln, k_pool, v_pool, raw_pool, comp_pool):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, None,
                            kv_shards=2, write_comp=True, scaled=False, use_hwdge=True)


def qsa_dec_post_proj_write_kvrc_scaled_hwdge_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm,
                                                 idx_q_ln, idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, inv_kv,
                            kv_shards=2, write_comp=True, scaled=True, use_hwdge=True)


def qsa_dec_post_proj_write_kvrc_cs_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                       idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, None,
                            kv_shards=2, write_comp=True, scaled=False, use_hwdge=False,
                            comp_slot=comp_slot, row_comp_slots=row_comp_slots, write_comp_slot=True)


def qsa_dec_post_proj_write_kvrc_scaled_cs_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                              idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots,
                                              inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, inv_kv,
                            kv_shards=2, write_comp=True, scaled=True, use_hwdge=False,
                            comp_slot=comp_slot, row_comp_slots=row_comp_slots, write_comp_slot=True)


def qsa_dec_post_proj_write_kvrc_hwdge_cs_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                             idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, comp_slot, row_comp_slots):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, None,
                            kv_shards=2, write_comp=True, scaled=False, use_hwdge=True,
                            comp_slot=comp_slot, row_comp_slots=row_comp_slots, write_comp_slot=True)


def qsa_dec_post_proj_write_kvrc_scaled_hwdge_cs_s2(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm,
                                                    idx_q_ln, idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, comp_slot,
                                                    row_comp_slots, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, inv_kv,
                            kv_shards=2, write_comp=True, scaled=True, use_hwdge=True,
                            comp_slot=comp_slot, row_comp_slots=row_comp_slots, write_comp_slot=True)


def qsa_dec_post_proj_write_kvrc_s4(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                                    k_pool, v_pool, raw_pool, comp_pool):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, None,
                            kv_shards=4, write_comp=True, scaled=False, use_hwdge=False)


def qsa_dec_post_proj_write_kvrc_scaled_s4(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                           idx_k_ln, k_pool, v_pool, raw_pool, comp_pool, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, comp_pool, inv_kv,
                            kv_shards=4, write_comp=True, scaled=True, use_hwdge=False)


def qsa_dec_post_proj_write_kvr_s4(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                                   k_pool, v_pool, raw_pool):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, None, None,
                            kv_shards=4, write_comp=False, scaled=False, use_hwdge=False)


def qsa_dec_post_proj_write_kvr_scaled_s4(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln,
                                          idx_k_ln, k_pool, v_pool, raw_pool, inv_kv):
    return _post_proj_write(all_out, rope_tab, lbt, positions, shard_sink, q_norm, k_norm, idx_q_ln, idx_k_ln,
                            k_pool, v_pool, raw_pool, None, inv_kv,
                            kv_shards=4, write_comp=False, scaled=True, use_hwdge=False)
