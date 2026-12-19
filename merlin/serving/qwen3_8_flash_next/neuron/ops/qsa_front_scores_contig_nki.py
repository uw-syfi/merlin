"""F3: Decode slot-contiguous `comp_slot` QSA front kernels (static-HWDGE coalesced reads, zero SWDGE gathers).

Eliminates the `~250 us/L` paged SWDGE `vector_offset` gather bottleneck in `qsa_decode_front_pd_nki._scores`
(`128` SWDGE calls at 131k / `256` at 262k -> `1` contiguous 2 MiB HW-DGE burst per sequence at 131k / `2` at 262k)
by reading compressed indexer keys from a per-decode-slot contiguous slab:

    comp_slot [S_SLOTS, MAX_NLB, 8, 128]  (fp8 e4m3 or bf16, natural logical block order b = 0..MAX_NLB-1)
    seq_slots [R // L] int32              (decode slot id per sequence; clamped to [0, S_SLOTS - 1] in SBUF)
    gid       [NL] fp32                   (exact context-bucket slice gid_tab[:NL], NL = NLB * 8 = C // 8)
    q_idx     [R, 4, 128] bf16            (indexer queries)
    pos       [R] int32                   (token positions)

Key layout property (zero permutation across context buckets C in {16k, 64k, 131k, 262k}):
  - In `comp_slot`, logical local block `b = p * NC + c` for fixed SBUF partition `p` and consecutive chunks
    `c = sb * k_coal .. sb * k_coal + k_coal - 1` is **contiguous in HBM** (`k_coal * 1 KiB` per partition)!
  - With `k_coal = min(NC, 16)` (FP8) / `min(NC, 8)` (BF16), every context bucket up to 131k (`NC <= 16`) loads
    an entire sequence's `comp_slot[slot, 0:NLB]` in ONE single 100%-contiguous HW-DGE burst (`<= 2 MiB`, `16 KiB`/part
    SBUF), while 262k (`NC = 32`) loads two `16 KiB`/part slabs with 16-chunk pipeline overlap.
  - Every masked value in `H [Rp, NL]` is **bit-for-bit identical** to paged `qsa_decode_front_pd_nki._scores` and
    `qsa_decode_scores`, so `_select` from `qsa_decode_front_pd_nki` plugs in directly with zero modification.

Standalone module (zero edits to `qsa_decode_front_pd_nki.py` -> zero merge conflicts with concurrent `_select`/`K_S`
work; automatically inherits `_select` improvements).

Neuron SDK 2.33 / Trainium2 safety invariants (`docs/NEURON_SDK_233_BUGS.md`):
  - B01/B02: zero `nc_n_gather` in `_scores_contig`; `_select` is B01/B02-safe (`P = 128`, width `<= 2048`).
  - B03: every variant (`L in {5, 4, 3, 1}`, `dbg`, `k16`/`k4`/`k1`, `scores`-only) is a distinct top-level `def`.
  - B04: single-pass whole-bank PSUM tiles (`GW * ncol <= 512` fp32, `accumulate=False`).
  - B07: every DMA uses `oob_mode=nisa.oob_mode.error`; `seq_slots` clamped in SBUF to `[0, S_SLOTS - 1]`.
  - B08: identical static work on both LNC2 programs (`Sp = R // (L * nprog)` sequences each); zero `fori_loop` here.
  - Queue hygiene: `comp_slot` reads stay on `scalar` HWDGE queue while `H` writes/reads stay on `sync` queue.
"""

import nki.isa as nisa
import nki.language as nl

try:
    from nkilib.core.utils.kernel_assert import kernel_assert
except ImportError:  # CPU host without nkilib installed (test harness / CPU verifier)
    def kernel_assert(cond, msg=""):
        if not cond:
            raise AssertionError(msg)

from .qsa_decode_front_pd_nki import (
    BLK_W,
    CB,
    CB_RING,
    GPB,
    IDX_DIM,
    IDX_HEADS,
    K,
    KT_BUFS,
    NEG,
    PMAX,
    SCALE,
    TIE_EPS,
    _prog,
    _select,
    _select_v4,
    K2_V4_576,
    K2_V4_640,
    K2_V4_768,
)

DEFAULT_MAX_K_COAL = 16  # 16 chunks/slab -> 1x 2 MiB contiguous HW-DGE burst/seq at 131k, 2x at 262k (FP8)
TE_ID_EVICT_MULTI = "ev875"  # 7/8 act, 1/8 vec PSUM eviction for L in {3, 4, 5} (j595: 394.08 us)
TE_ID_EVICT_L1 = "ev6875"    # 11/16 act, 5/16 vec PSUM eviction for L == 1 (j595: 297.17 us, -168.1 us!)


def _pick_k_coal(nc: int, max_k_coal: int, is_bf16: bool) -> int:
    """Largest power-of-2 coalescing width <= min(nc, cap) dividing `nc` while keeping each slab <= 16 KiB/part."""
    cap = min(max_k_coal, 8) if is_bf16 else max_k_coal
    for cand in (16, 8, 4, 2, 1):
        if cand <= cap and cand <= nc and nc % cand == 0:
            return cand
    return 1


def _slab_ring_depth(k_coal: int, n_slabs: int) -> int:
    """Bounded SBUF slab ring depth (<= 32 KiB/part for k_coal=16, <= 24 KiB/part for k_coal<=8)."""
    if k_coal >= 16:
        cap = 2
    elif k_coal >= 8:
        cap = 3
    elif k_coal >= 4:
        cap = 4
    else:
        cap = 8
    return min(cap, n_slabs)


# ============================================================================================= K_F: contiguous scores
def _scores_contig(q_idx, comp_slot, seq_slots, gid, pos, L, H, hrow0, dbg, r0, Rp,
                   max_k_coal: int = DEFAULT_MAX_K_COAL):
    """Bit-exact equivalent of `qsa_decode_front_pd_nki._scores` reading `comp_slot [S_SLOTS, MAX_NLB, 8, 128]` via
    coalesced scalar-offset HW-DGE bursts (zero SWDGE gathers, zero `lbt` reads).

    Writes masked fp32 scores of rows `[r0, r0 + Rp)` into `H [hrow0 : hrow0 + Rp, NL]` (and optionally `dbg`).
    Context bucket width `NL = gid.shape[0]` (`NLB = NL // 8 <= MAX_NLB`)."""
    R = q_idx.shape[0]
    S_SLOTS, MAX_NLB, gpb_c, d_c = comp_slot.shape
    NL = gid.shape[0]
    kernel_assert(gpb_c == GPB and d_c == IDX_DIM and NL % (PMAX * GPB) == 0,
                  f"qsa_dec_front_contig: comp_slot {tuple(comp_slot.shape)}, gid {tuple(gid.shape)}")
    NLB = NL // GPB
    kernel_assert(NLB <= MAX_NLB, f"qsa_dec_front_contig: NLB {NLB} > comp_slot MAX_NLB {MAX_NLB}")
    NC = NLB // PMAX
    NTG = NC * GPB
    Sp = Rp // L
    s0 = r0 // L
    kernel_assert(tuple(seq_slots.shape) == (R // L,),
                  f"qsa_dec_front_contig: seq_slots {tuple(seq_slots.shape)} != ({R // L},)")
    ncol = L * IDX_HEADS
    NQ = Rp * IDX_HEADS
    cb_max = 1 << (max(1, 512 // (GPB * ncol)).bit_length() - 1)
    cb = min(CB, cb_max, NC)
    kernel_assert(NC % cb == 0 and cb * GPB * ncol <= 512,
                  f"qsa_dec_front_contig: L={L}, NC={NC}, cb={cb}, ncol={ncol} does not fit one PSUM bank")
    nbg = NC // cb
    GW = cb * GPB

    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    cdt = fp8 if comp_slot.dtype != bf16 else bf16
    comp_in = comp_slot if comp_slot.dtype in (bf16, fp8) else comp_slot.view(fp8)
    comp_slot_2d = comp_in.reshape((S_SLOTS, MAX_NLB * BLK_W))
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    sync, hw, oob_err = nisa.engine.sync, nisa.dge_mode.hwdge, nisa.oob_mode.error

    # Load this program's Sp sequence slot ids, clamp in SBUF (B07), unpack into dedicated (1, 1) HWDGE offset tiles
    slot_sb = nl.ndarray((1, Sp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=seq_slots.ap(pattern=[[Sp, 1], [1, Sp]], offset=s0),
                  dge_mode=hw, engine=sync, oob_mode=oob_err)
    nisa.tensor_scalar(dst=slot_sb, data=slot_sb, op0=nl.maximum, operand0=0,
                       op1=nl.minimum, operand1=S_SLOTS - 1, engine=vec)
    slot_offs = []
    for s in range(Sp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=slot_sb[0:1, s:s + 1], engine=vec)
        slot_offs.append(ob)

    # Resident gid table & tie-break term (identical op order to paged `_scores`)
    gid_sb = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_sb, src=gid.ap(pattern=[[NTG, PMAX], [1, NTG]], offset=0),
                  dge_mode=hw, engine=act, oob_mode=oob_err)
    tie = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie, data=gid_sb, op0=nl.multiply, operand0=TIE_EPS, engine=vec)

    # og [p, r] = (pos + 1) >> 2 of each row on every partition (stride-0 HBM read; split shift for B14)
    pos_sb = nl.ndarray((PMAX, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_sb, src=pos.ap(pattern=[[0, PMAX], [1, Rp]], offset=r0),
                  dge_mode=hw, engine=sync, oob_mode=oob_err)
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.add, operand0=1, engine=vec)
    nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.right_shift, operand0=2, engine=vec)
    og_sb = nl.ndarray((PMAX, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=og_sb, src=pos_sb, engine=vec)

    # q^T [128 d, (row, head)] via bit-exact TensorE transpose (chunked in <= 128-row tiles)
    qT = nl.ndarray((PMAX, NQ), dtype=bf16, buffer=nl.sbuf)
    qs = nl.ndarray((PMAX, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    for q0 in range(0, NQ, PMAX):
        qn = min(PMAX, NQ - q0)
        nisa.dma_copy(dst=qs[0:qn, :],
                      src=q_idx.ap(pattern=[[IDX_DIM, qn], [1, IDX_DIM]], offset=(r0 * IDX_HEADS + q0) * IDX_DIM),
                      dge_mode=hw, engine=act, oob_mode=oob_err)
        pq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pq[:, 0:qn], data=qs[0:qn, :], engine=tens)
        nisa.tensor_copy(dst=qT[:, q0:q0 + qn], src=pq[:, 0:qn], engine=vec)

    # Coalesced HW-DGE slab schedule: each slab loads `k_coal` consecutive chunks per partition in ONE HWDGE burst
    k_coal = _pick_k_coal(NC, max_k_coal, is_bf16=(cdt == bf16))
    n_slabs_per_seq = NC // k_coal
    slabs = [(s, sb) for s in range(Sp) for sb in range(n_slabs_per_seq)]
    n_slabs = len(slabs)
    nring = _slab_ring_depth(k_coal, n_slabs)
    slab_w = k_coal * BLK_W
    items = [(s, c) for s in range(Sp) for c in range(NC)]
    n_items = len(items)

    slab_bufs = [nl.ndarray((PMAX, slab_w), dtype=cdt, buffer=nl.sbuf) for _ in range(nring)]
    src_b_ring = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(CB_RING)] if cdt != bf16 else None
    kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(KT_BUFS)]
    vis = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
    negm = nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
    m_bufs = [nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf) for _ in range(min(2, Sp))]
    r_tmp = nl.ndarray((PMAX, GW * ncol), dtype=f32, buffer=nl.sbuf)
    sm_tmp = nl.ndarray((PMAX, GW * L), dtype=f32, buffer=nl.sbuf)
    x_tmp = nl.ndarray((PMAX, L, GW), dtype=f32, buffer=nl.sbuf)
    state = {}

    def load_slab(sl_idx):
        s, sb = slabs[sl_idx]
        # Partition p reads blocks [p * NC + sb * k_coal .. p * NC + (sb + 1) * k_coal) -> `slab_w` contiguous elements
        # per partition; when k_coal == NC (16k / 64k / 131k FP8), pattern is 100% contiguous with zero stride gaps.
        nisa.dma_copy(
            dst=slab_bufs[sl_idx % nring],
            src=comp_slot_2d.ap(
                pattern=[[NC * BLK_W, PMAX], [1, slab_w]],
                offset=sb * slab_w,
                scalar_offset=slot_offs[s],
                indirect_dim=0,
            ),
            dge_mode=hw, engine=act, oob_mode=oob_err,
        )

    def cast(k):
        sl_idx, cc = k // k_coal, k % k_coal
        src_chunk = slab_bufs[sl_idx % nring][:, cc * BLK_W:(cc + 1) * BLK_W]
        nisa.activation(dst=src_b_ring[k % CB_RING], op=nl.copy, data=src_chunk)
        if cc == k_coal - 1 and sl_idx + nring < n_slabs:
            load_slab(sl_idx + nring)  # slab_bufs[sl_idx % nring] is free once its final chunk's cast is issued

    def transposes(k):
        sl_idx, cc = k // k_coal, k % k_coal
        dst = kT[k % KT_BUFS]
        pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)  # 8 transposes: one PSUM bank
        if cdt != bf16:
            src = src_b_ring[k % CB_RING]
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
            nisa.tensor_copy(dst=dst, src=pt, engine=vec)
        else:
            src = slab_bufs[sl_idx % nring]
            c_off = cc * BLK_W
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :],
                                  data=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM], engine=tens)
            evict_eng = act if k % 4 != 3 else vec
            nisa.tensor_copy(dst=dst, src=pt, engine=evict_eng)
            if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                load_slab(sl_idx + nring)

    def seq_masks(s):
        """vis [p, l, t] = 1.0 iff gid < og (row L s + l), negm = (vis - 1) * 1e30 (`qsa_decode_scores`' exact ops)."""
        nisa.tensor_tensor(dst=vis, data1=gid_sb.expand_dim(1).broadcast(1, L),
                           data2=og_sb[:, s * L:(s + 1) * L].expand_dim(2).broadcast(2, NTG), op=nl.less, engine=vec)
        nisa.tensor_scalar(dst=negm, data=vis, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG,
                           engine=vec)

    def epilogue(s, g, ps):
        """Bank group g of sequence s: bit-exact op sequence matching paged `_scores`."""
        M = m_bufs[s % len(m_bufs)]
        t0 = g * GW
        nisa.tensor_scalar(dst=r_tmp, data=ps.reshape((PMAX, GW * ncol)), op0=nl.maximum, operand0=0.0, engine=vec)
        nisa.tensor_reduce(dst=sm_tmp, op=nl.add, data=r_tmp.reshape((PMAX, GW * L, IDX_HEADS)), axis=2)
        nisa.tensor_scalar(dst=x_tmp, data=sm_tmp.reshape((PMAX, GW, L)).permute((0, 2, 1)), op0=nl.multiply,
                           operand0=SCALE, engine=vec)
        nisa.tensor_tensor(dst=x_tmp, data1=x_tmp, data2=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L),
                           op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=x_tmp, data1=x_tmp, data2=vis[:, :, t0:t0 + GW], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=M[:, :, t0:t0 + GW], data1=x_tmp, data2=negm[:, :, t0:t0 + GW], op=nl.add, engine=vec)
        if g == nbg - 1:  # sequence's L rows -> HBM on sync queue (matches `_select`)
            nisa.dma_copy(dst=H.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(hrow0 + s * L) * NL), src=M,
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            if dbg is not None:
                nisa.dma_copy(dst=dbg.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(r0 + s * L) * NL),
                              src=M, dge_mode=hw, engine=act, oob_mode=oob_err)

    def matmuls(k):
        s, c = items[k]
        g, cc = c // cb, c % cb
        if c == 0:
            seq_masks(s)
        if cc == 0:
            state["ps"] = nl.ndarray((PMAX, GW, ncol), dtype=f32, buffer=nl.psum)  # one PSUM bank (<= 512 fp32)
        ps = state["ps"]
        src = kT[k % KT_BUFS]
        for j in range(GPB):
            nisa.nc_matmul(dst=ps[:, cc * GPB + j, :], stationary=src[:, j, :],
                           moving=qT[:, s * ncol:(s + 1) * ncol], accumulate=False)
        if cc == cb - 1:
            epilogue(s, g, ps)

    # Prime slab ring, ScalarE cast pipeline, and TensorE transpose pipeline
    for sl_idx in range(nring):
        load_slab(sl_idx)
    if cdt != bf16:
        cast(0)
        if n_items > 1:
            cast(1)
    transposes(0)
    for k in range(n_items):
        if cdt != bf16 and k + 2 < n_items:
            cast(k + 2)
        if k + 1 < n_items:
            transposes(k + 1)
        matmuls(k)


def _scores_contig_te_id(q_idx, comp_slot, seq_slots, gid, pos, L, H, hrow0, dbg, r0, Rp, *, pid: int = 0,
                         max_k_coal: int = 8, nring_cap: int | None = None, dma_q: str | None = None,
                         evict_mode: str | None = None, kt_bufs: int | None = None, pred_mask_epi: bool = False):
    """Production zero-cast TensorE FP8 `te_id` score kernel (`k_coal=min(NC, 8)`, `fuse_epi`, bit-exact vs legacy).
    Per-`L` silicon-optimal defaults (`j596`/`j597`): `L==1` uses `r4/sync/kt4/ev6875` (`-109.5 us` `in_blk` @ 262k,
    no SBUF spill); `L>=3` uses `r2/act/kt3/ev875` (`-42.7 to -49.3 us` @ 262k, avoids fused `_select_v4` spill cliff).
    Automatically falls back to `_scores_contig` for BF16 `comp_slot` (zero BF16 regression)."""
    if comp_slot.dtype == nl.bfloat16:
        return _scores_contig(q_idx, comp_slot, seq_slots, gid, pos, L, H, hrow0, dbg, r0, Rp,
                              max_k_coal=DEFAULT_MAX_K_COAL)
    nr = (4 if L == 1 else 2) if nring_cap is None else nring_cap
    dq = ("sync" if L == 1 else "act") if dma_q is None else dma_q
    kt = (4 if L == 1 else 3) if kt_bufs is None else kt_bufs
    evict = (TE_ID_EVICT_L1 if L == 1 else TE_ID_EVICT_MULTI) if evict_mode is None else evict_mode
    return _scores_contig_opt(
        q_idx, comp_slot, seq_slots, gid, pos, L, H, hrow0, dbg, r0, Rp,
        max_k_coal=max_k_coal, nring_cap=nr, dma_q=dq, tr_mode="te_id",
        evict_mode=evict, kt_bufs=kt, fuse_epi=True, pred_mask_epi=pred_mask_epi, pid=pid,
    )


def _front_contig(q_idx, comp_slot, seq_slots, gid, pos, L, dbg, max_k_coal: int = DEFAULT_MAX_K_COAL,
                  use_v4: bool = True, k2: int = K2_V4_768, *, per_tile_fb: bool = True, dbl_p1: bool = True,
                  use_r3_large: bool = True, fallback: bool = True, probe: bool = False, use_te_id: bool = False,
                  te_k_coal: int = 8, te_nring: int | None = None, te_dma_q: str | None = None,
                  te_evict: str | None = None, te_kt_bufs: int | None = None, te_pred_mask_epi: bool = False):
    R = q_idx.shape[0]
    NL = gid.shape[0]
    nprog, pid = _prog()
    kernel_assert(tuple(q_idx.shape) == (R, IDX_HEADS, IDX_DIM) and tuple(pos.shape) == (R,),
                  f"qsa_dec_front_contig: q_idx {tuple(q_idx.shape)}, pos {tuple(pos.shape)}")
    kernel_assert(R % (L * nprog) == 0,
                  f"qsa_dec_front_contig: {R} rows are not {nprog} programs x sequences of {L}")
    Rp = R // nprog
    r0 = pid * Rp
    cand = nl.ndarray((2, R, K), dtype=nl.float32, buffer=nl.shared_hbm)
    masked = nl.ndarray((R, NL), dtype=nl.float32, buffer=nl.shared_hbm) if dbg else None
    ok_out = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm) if probe else None
    H = nl.ndarray((Rp, NL), dtype=nl.float32, buffer=nl.private_hbm)
    if use_te_id:
        _scores_contig_te_id(q_idx, comp_slot, seq_slots, gid, pos, L, H, 0, masked, r0, Rp, pid=pid,
                             max_k_coal=te_k_coal, nring_cap=te_nring, dma_q=te_dma_q, evict_mode=te_evict,
                             kt_bufs=te_kt_bufs, pred_mask_epi=te_pred_mask_epi)
    else:
        _scores_contig(q_idx, comp_slot, seq_slots, gid, pos, L, H, 0, masked, r0, Rp, max_k_coal=max_k_coal)
    if use_v4:
        _select_v4(H, 0, r0, Rp, NL, cand, R, gid,
                   use_sbuf_idi=False, use_lo16=True, use_static=True, k2=k2,
                   fallback=(fallback and not probe), ok_out=ok_out,
                   per_tile_fb=per_tile_fb, dbl_p1=dbl_p1, use_r3_large=use_r3_large)
    else:
        _select(H, 0, r0, Rp, NL, cand, R, gid, fallback=(fallback and not probe), ok_out=ok_out)
    if probe:
        return (cand, ok_out)
    return (cand, masked) if dbg else cand


def _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, L, max_k_coal: int):
    R = q_idx.shape[0]
    NL = gid.shape[0]
    nprog, pid = _prog()
    kernel_assert(R % (L * nprog) == 0,
                  f"qsa_dec_front_contig_scores: {R} rows are not {nprog} programs x sequences of {L}")
    Rp = R // nprog
    masked = nl.ndarray((R, NL), dtype=nl.float32, buffer=nl.shared_hbm)
    _scores_contig(q_idx, comp_slot, seq_slots, gid, pos, L, masked, pid * Rp, None, pid * Rp, Rp,
                   max_k_coal=max_k_coal)
    return masked


# ---- Distinct top-level B03-safe entry points (default: k2=768, per-tile fallback, dbl_p1, R3 for Rp>32)
def qsa_dec_front_contig_l5(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 5 (`nosb_768`, 256-tie headroom) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l4(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 4 (`nosb_768`, 256-tie headroom) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 3 (`nosb_768`, 256-tie headroom) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l1(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 1 (`nosb_768`, 256-tie headroom) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l5_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 5, `nosb_768`) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l4_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 4, `nosb_768`) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l3_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 3, `nosb_768`) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, 16, k2=K2_V4_768)


def qsa_dec_front_contig_l1_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 1, `nosb_768`) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, 16, k2=K2_V4_768)


# ---- Explicit k2 = 640 (`nosb_640`) & k2 = 576 (`nosb_576`) entries for `FLASHNEXT_QSA_KF_V4` & A/B
def qsa_dec_front_contig_l5_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l4_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l3_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l1_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l5_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l4_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l3_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l1_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, 16, k2=K2_V4_640)


def qsa_dec_front_contig_l5_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l4_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l3_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l1_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l5_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l4_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l3_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, 16, k2=K2_V4_576)


def qsa_dec_front_contig_l1_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, 16, k2=K2_V4_576)


# ---- Legacy baseline & fallback-OFF `ok` diagnostic probes for 1-core silicon A/B
def qsa_dec_front_contig_l4_576_legacy(q_idx, comp_slot, seq_slots, gid, pos):
    """Exact pre-GO#1 baseline (L=4, k2=576, whole-Rp fallback, serialized P1, 1-bit Rp>32) for clean A/B."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_576,
                         per_tile_fb=False, dbl_p1=False, use_r3_large=False)


def qsa_dec_front_contig_l1_576_legacy(q_idx, comp_slot, seq_slots, gid, pos):
    """Exact pre-GO#1 baseline (L=1, k2=576, whole-Rp fallback, serialized P1, 1-bit Rp>32) for clean A/B."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16, k2=K2_V4_576,
                         per_tile_fb=False, dbl_p1=False, use_r3_large=False)


def qsa_dec_front_contig_l4_probe_576(q_idx, comp_slot, seq_slots, gid, pos):
    """Fallback-OFF diagnostic probe (L=4, k2=576): returns `(cand, ok [R, 1])`."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_576, probe=True)


def qsa_dec_front_contig_l4_probe_640(q_idx, comp_slot, seq_slots, gid, pos):
    """Fallback-OFF diagnostic probe (L=4, k2=640): returns `(cand, ok [R, 1])`."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_640, probe=True)


def qsa_dec_front_contig_l4_probe_768(q_idx, comp_slot, seq_slots, gid, pos):
    """Fallback-OFF diagnostic probe (L=4, k2=768): returns `(cand, ok [R, 1])`."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, k2=K2_V4_768, probe=True)


# ---- Coalescing-width & V3-select ablation entries
def qsa_dec_front_contig_l4_v3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 4, V3 `_select` baseline) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, use_v4=False)


def qsa_dec_front_contig_l1_v3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 1, V3 `_select` baseline) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16, use_v4=False)


def qsa_dec_front_contig_k4_l4(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 4, max_k_coal = 4: 512 KiB slabs) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 4)


def qsa_dec_front_contig_k4_l1(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 1, max_k_coal = 4: 512 KiB slabs) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 4)


def qsa_dec_front_contig_l4_scores_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 4, max_k_coal = 16) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 4, 16)


def qsa_dec_front_contig_l4_scores_k4(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 4, max_k_coal = 4) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 4, 4)


def qsa_dec_front_contig_l4_scores_k1(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 4, max_k_coal = 1: 1:1 HWDGE vs paged SWDGE) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 4, 1)


def qsa_dec_front_contig_l1_scores_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 1, max_k_coal = 16) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 1, 16)


def qsa_dec_front_contig_l1_scores_k4(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 1, max_k_coal = 4) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 1, 4)


def qsa_dec_front_contig_l3_scores_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Scores-only ablation (L = 3, max_k_coal = 16) -> masked [R, NL] fp32."""
    return _scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, 3, 16)


# ============================================================================================= C=262k X-Ray & Opt V2
def _pick_k_coal_opt(nc: int, max_k_coal: int, is_bf16: bool) -> int:
    """Largest power-of-2 coalescing width <= min(nc, cap) dividing `nc` (allows k_coal=32 = 4 MiB contiguous FP8)."""
    cap = min(max_k_coal, 8) if is_bf16 else max_k_coal
    for cand in (32, 16, 8, 4, 2, 1):
        if cand <= cap and cand <= nc and nc % cand == 0:
            return cand
    return 1


def _slab_ring_depth_opt(k_coal: int, n_slabs: int, nring_cap: int | None) -> int:
    if nring_cap is not None:
        cap = nring_cap
    elif k_coal >= 32:
        cap = 2
    elif k_coal >= 16:
        cap = 2
    elif k_coal >= 8:
        cap = 4
    elif k_coal >= 4:
        cap = 6
    else:
        cap = 8
    return min(cap, n_slabs)


def _scores_contig_opt(
    q_idx, comp_slot, seq_slots, gid, pos, L, H, hrow0, dbg, r0, Rp, *,
    max_k_coal: int = DEFAULT_MAX_K_COAL,
    nring_cap: int | None = None,
    dma_q: str = "act",
    tr_mode: str = "cast_nt",
    cast_mode: str = "act",
    evict_mode: str = "vec",
    act_copy_evict: bool = False,
    act_relu: bool = False,
    no_reduce_epi: bool = False,
    cb_ring: int = CB_RING,
    kt_bufs: int = KT_BUFS,
    dbl_epi: bool = False,
    fuse_epi: bool = False,
    pred_mask_epi: bool = False,
    g_batch: int = 1,
    ablate: str | None = None,
    sink_out=None,
    pid: int = 0,
):
    """Parameterized straight-line unrolled 4D `_scores_contig` for C=262k silicon X-Ray & optimization A/B.
    When `ablate is None`, every candidate produces bit-for-bit identical `H [hrow0:hrow0+Rp, NL]` to `_scores_contig`.
    `tr_mode`:
      - `"cast_nt"`: SBUF FP8->BF16 cast (`cast_mode`) + TensorE `nc_transpose` (baseline structure).
      - `"te_id"`: ZERO ScalarE/VectorE FP8->BF16 cast — TensorE `nc_matmul(stationary=src_fp8, moving=I_fp8)`
                   transposes & widens FP8 directly into 2 whole-bank fp32 PSUM tiles (`pt0`, `pt1`), freeing 100% of
                   ScalarE to split PSUM->SBUF `bf16` eviction with VectorE (or 3-way with GpSimd).
      - `"te_nt_fp8"`: experimental direct FP8 `nc_transpose` into 1 bf16 PSUM bank (zero cast).
    Ablation modes (`ablate in {"dma_only", "dma_cast_only", "dma_cast_t_only", "no_dma"}`) write live sinks (Rule D1)
    with zero DCE and isolate HBM DMA, FP8->BF16 cast, TensorE transpose+evict, and pure compute floors."""
    R = q_idx.shape[0]
    S_SLOTS, MAX_NLB, gpb_c, d_c = comp_slot.shape
    NL = gid.shape[0]
    kernel_assert(gpb_c == GPB and d_c == IDX_DIM and NL % (PMAX * GPB) == 0,
                  f"qsa_dec_front_contig_opt: comp_slot {tuple(comp_slot.shape)}, gid {tuple(gid.shape)}")
    NLB = NL // GPB
    kernel_assert(NLB <= MAX_NLB, f"qsa_dec_front_contig_opt: NLB {NLB} > comp_slot MAX_NLB {MAX_NLB}")
    NC = NLB // PMAX
    NTG = NC * GPB
    Sp = Rp // L
    s0 = r0 // L
    kernel_assert(tuple(seq_slots.shape) == (R // L,),
                  f"qsa_dec_front_contig_opt: seq_slots {tuple(seq_slots.shape)} != ({R // L},)")
    kernel_assert(dma_q in ("act", "sync", "dual"), f"unknown dma_q={dma_q!r}")
    kernel_assert(tr_mode in ("cast_nt", "te_id", "te_nt_fp8"), f"unknown tr_mode={tr_mode!r}")
    kernel_assert(cast_mode in ("act", "vec", "alt"), f"unknown cast_mode={cast_mode!r}")
    kernel_assert(evict_mode in ("vec", "split4", "alt_opp", "ev50", "ev5625", "ev625", "ev65",
                                 "ev6875", "ev75", "ev8125", "ev875", "ev100", "ev3way"),
                  f"unknown evict_mode={evict_mode!r}")
    kernel_assert(not pred_mask_epi or fuse_epi, "pred_mask_epi requires fuse_epi=True")
    kernel_assert(ablate in (None, "dma_only", "dma_cast_only", "dma_cast_t_only", "no_dma", "no_epi"),
                  f"unknown ablate={ablate!r}")

    ncol = L * IDX_HEADS
    NQ = Rp * IDX_HEADS
    cb_max = 1 << (max(1, 512 // (GPB * ncol)).bit_length() - 1)
    cb = min(CB, cb_max, NC)
    kernel_assert(NC % cb == 0 and cb * GPB * ncol <= 512,
                  f"qsa_dec_front_contig_opt: L={L}, NC={NC}, cb={cb}, ncol={ncol} does not fit one PSUM bank")
    nbg = NC // cb
    GW = cb * GPB

    f32, bf16, i32, u8, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.uint8, nl.float8_e4m3
    cdt = fp8 if comp_slot.dtype != bf16 else bf16
    comp_in = comp_slot if comp_slot.dtype in (bf16, fp8) else comp_slot.view(fp8)
    comp_slot_2d = comp_in.reshape((S_SLOTS, MAX_NLB * BLK_W))
    vec, act, tens, gpsimd = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
    sync, hw, oob_err = nisa.engine.sync, nisa.dge_mode.hwdge, nisa.oob_mode.error
    use_cast = (cdt != bf16) and (tr_mode == "cast_nt")
    use_te_id = (cdt != bf16) and (tr_mode == "te_id")
    use_te_nt_fp8 = (cdt != bf16) and (tr_mode == "te_nt_fp8")

    # Load this program's Sp sequence slot ids, clamp in SBUF (B07), unpack into dedicated (1, 1) HWDGE offset tiles
    slot_sb = nl.ndarray((1, Sp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=seq_slots.ap(pattern=[[Sp, 1], [1, Sp]], offset=s0),
                  dge_mode=hw, engine=sync, oob_mode=oob_err)
    nisa.tensor_scalar(dst=slot_sb, data=slot_sb, op0=nl.maximum, operand0=0,
                       op1=nl.minimum, operand1=S_SLOTS - 1, engine=vec)
    slot_offs = []
    for s in range(Sp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=slot_sb[0:1, s:s + 1], engine=vec)
        slot_offs.append(ob)

    k_coal = _pick_k_coal_opt(NC, max_k_coal, is_bf16=(cdt == bf16))
    n_slabs_per_seq = NC // k_coal
    slabs = [(s, sb) for s in range(Sp) for sb in range(n_slabs_per_seq)]
    n_slabs = len(slabs)
    nring = _slab_ring_depth_opt(k_coal, n_slabs, nring_cap)
    slab_w = k_coal * BLK_W
    items = [(s, c) for s in range(Sp) for c in range(NC)]
    n_items = len(items)

    def _dma_eng(sl_idx: int):
        if dma_q == "sync":
            return sync
        if dma_q == "dual":
            return sync if sl_idx % 2 == 0 else act
        return act

    def _cast_chunk(dst_b, src_chunk, k: int):
        use_vec = (cast_mode == "vec") or (cast_mode == "alt" and k % 2 == 1)
        if use_vec:
            nisa.tensor_copy(dst=dst_b, src=src_chunk, engine=vec)
        else:
            nisa.activation(dst=dst_b, op=nl.copy, data=src_chunk)

    def _evict_eng(k: int):
        if cdt == bf16:
            return act if k % 4 != 3 else vec
        if evict_mode == "split4":
            return act if k % 4 == 0 else vec
        if evict_mode == "alt_opp":
            return vec if k % 2 == 0 else act
        return vec

    def _evict_half_eng(k: int, half: int):
        """Per-half (4 x 128 = 512-col bank) eviction engine for zero-cast TensorE paths (`te_id`, `te_nt_fp8`)."""
        if cdt == bf16:
            return act if (2 * k + half) % 4 != 3 else vec
        if evict_mode == "ev50":
            # 8/16 = 50.0% act, 8/16 = 50.0% vec
            return act if half == 0 else vec
        if evict_mode == "ev5625":
            # 9/16 = 56.25% act, 7/16 = 43.75% vec (alternates 5/8 and 4/8 over 4-chunk groups)
            return act if (half == 0 or k % 8 == 0) else vec
        if evict_mode in ("ev625", "ev65"):
            # 10/16 = 62.5% act, 6/16 = 37.5% vec
            return act if (half == 0 or k % 4 == 0) else vec
        if evict_mode == "ev6875":
            # 11/16 = 68.75% act, 5/16 = 31.25% vec (alternates 6/8 and 5/8 over 4-chunk groups)
            return act if (half == 0 or k % 8 in (0, 2, 4)) else vec
        if evict_mode == "ev75":
            # 12/16 = 75.0% act, 4/16 = 25.0% vec
            return act if (half == 0 or k % 2 == 0) else vec
        if evict_mode == "ev8125":
            # 13/16 = 81.25% act, 3/16 = 18.75% vec (alternates 7/8 on even & 6/8 on odd 4-chunk groups)
            return vec if (half == 1 and k % 8 in (3, 5, 7)) else act
        if evict_mode == "ev875":
            # 14/16 = 87.5% act, 2/16 = 12.5% vec
            return vec if (half == 1 and k % 4 == 3) else act
        if evict_mode == "ev100":
            # 8/8 = 100% act, 0% vec (leaves VectorE 100% dedicated to L=4 epilogue)
            return act
        if evict_mode == "ev3way":
            r = (2 * k + half) % 3
            return act if r == 0 else (vec if r == 1 else gpsimd)
        return _evict_eng(k)

    def _evict_psum(dst_s, src_p, eng):
        if act_copy_evict and eng == act:
            nisa.activation(dst=dst_s, op=nl.copy, data=src_p)
        else:
            nisa.tensor_copy(dst=dst_s, src=src_p, engine=eng)

    # Build resident [128, 128] FP8 E4M3 identity matrix in SBUF once (< 0.5 us, zero HBM) for `tr_mode == "te_id"`
    I_fp8 = None
    if use_te_id and ablate not in ("dma_only", "dma_cast_only"):
        id_diff = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=id_diff, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
        id_f = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=id_f, data=id_diff, op0=nl.equal, operand0=0.0, engine=vec)
        I_fp8 = nl.ndarray((PMAX, PMAX), dtype=fp8, buffer=nl.sbuf)
        nisa.activation(dst=I_fp8, op=nl.copy, data=id_f)

    # ---- Sink-only X-Ray ablations (`dma_only`, `dma_cast_only`, `dma_cast_t_only`)
    if ablate in ("dma_only", "dma_cast_only", "dma_cast_t_only"):
        slab_bufs = [nl.ndarray((PMAX, slab_w), dtype=cdt, buffer=nl.sbuf) for _ in range(nring)]
        sk_acc = nl.ndarray((PMAX, GPB), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk_acc, value=0.0, engine=vec)
        sk_t0 = nl.ndarray((PMAX, GPB), dtype=f32, buffer=nl.sbuf)
        sk_t1 = nl.ndarray((PMAX, GPB), dtype=f32, buffer=nl.sbuf)

        def load_slab_ab(sl_idx: int):
            s, sb = slabs[sl_idx]
            nisa.dma_copy(
                dst=slab_bufs[sl_idx % nring],
                src=comp_slot_2d.ap(
                    pattern=[[NC * BLK_W, PMAX], [1, slab_w]],
                    offset=sb * slab_w,
                    scalar_offset=slot_offs[s],
                    indirect_dim=0,
                ),
                dge_mode=hw, engine=_dma_eng(sl_idx), oob_mode=oob_err,
            )

        for sl_idx in range(nring):
            load_slab_ab(sl_idx)

        if ablate == "dma_only":
            for sl_idx in range(n_slabs):
                buf = slab_bufs[sl_idx % nring]
                # Touch first & last GPB cols of every slab so DMA width cannot be narrowed or DCE'd (~0.16 us total)
                if cdt != bf16:
                    nisa.activation(dst=sk_t0, op=nl.copy, data=buf[:, 0:GPB])
                    nisa.activation(dst=sk_t1, op=nl.copy, data=buf[:, slab_w - GPB:slab_w])
                else:
                    nisa.tensor_copy(dst=sk_t0, src=buf[:, 0:GPB], engine=vec)
                    nisa.tensor_copy(dst=sk_t1, src=buf[:, slab_w - GPB:slab_w], engine=vec)
                nisa.tensor_tensor(dst=sk_acc, data1=sk_acc, data2=sk_t0, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=sk_acc, data1=sk_acc, data2=sk_t1, op=nl.add, engine=vec)
                if sl_idx + nring < n_slabs:
                    load_slab_ab(sl_idx + nring)
        elif ablate == "dma_cast_only":
            eff_cb = max(cb_ring, 3)
            src_b_ring = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(eff_cb)]
            for k in range(n_items):
                sl_idx, cc = k // k_coal, k % k_coal
                src_chunk = slab_bufs[sl_idx % nring][:, cc * BLK_W:(cc + 1) * BLK_W]
                dst_b = src_b_ring[k % eff_cb]
                if cdt != bf16:
                    _cast_chunk(dst_b, src_chunk, k)
                else:
                    nisa.tensor_copy(dst=dst_b, src=src_chunk, engine=vec)
                if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                    load_slab_ab(sl_idx + nring)
                nisa.tensor_copy(dst=sk_t0, src=dst_b[:, 0:GPB], engine=vec)
                nisa.tensor_copy(dst=sk_t1, src=dst_b[:, BLK_W - GPB:BLK_W], engine=vec)
                nisa.tensor_tensor(dst=sk_acc, data1=sk_acc, data2=sk_t0, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=sk_acc, data1=sk_acc, data2=sk_t1, op=nl.add, engine=vec)
        else:  # dma_cast_t_only
            eff_cb = max(cb_ring, 3)
            eff_kt = max(kt_bufs, 3)
            src_b_ring = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(eff_cb)] if use_cast else None
            kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(eff_kt)]

            def cast_ab(k: int):
                sl_idx, cc = k // k_coal, k % k_coal
                src_chunk = slab_bufs[sl_idx % nring][:, cc * BLK_W:(cc + 1) * BLK_W]
                _cast_chunk(src_b_ring[k % eff_cb], src_chunk, k)
                if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                    load_slab_ab(sl_idx + nring)

            def trans_ab(k: int):
                sl_idx, cc = k // k_coal, k % k_coal
                dst = kT[k % eff_kt]
                if use_cast:
                    pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                    src = src_b_ring[k % eff_cb]
                    for j in range(GPB):
                        nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
                    nisa.tensor_copy(dst=dst, src=pt, engine=_evict_eng(k))
                elif use_te_id:
                    src = slab_bufs[sl_idx % nring]
                    c_off = cc * BLK_W
                    pt0 = nl.ndarray((PMAX, 4, PMAX), dtype=f32, buffer=nl.psum)
                    for j in range(4):
                        nisa.nc_matmul(dst=pt0[:, j, :],
                                       stationary=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM],
                                       moving=I_fp8, accumulate=False)
                    nisa.tensor_copy(dst=dst[:, 0:4, :], src=pt0, engine=_evict_half_eng(k, 0))
                    pt1 = nl.ndarray((PMAX, 4, PMAX), dtype=f32, buffer=nl.psum)
                    for j in range(4):
                        nisa.nc_matmul(dst=pt1[:, j, :],
                                       stationary=src[:, c_off + (4 + j) * IDX_DIM:c_off + (5 + j) * IDX_DIM],
                                       moving=I_fp8, accumulate=False)
                    nisa.tensor_copy(dst=dst[:, 4:8, :], src=pt1, engine=_evict_half_eng(k, 1))
                    if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                        load_slab_ab(sl_idx + nring)
                elif use_te_nt_fp8:
                    src = slab_bufs[sl_idx % nring]
                    c_off = cc * BLK_W
                    pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                    for j in range(GPB):
                        nisa.nc_transpose(dst=pt[:, j, :],
                                          data=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM], engine=tens)
                    nisa.tensor_copy(dst=dst[:, 0:4, :], src=pt[:, 0:4, :], engine=_evict_half_eng(k, 0))
                    nisa.tensor_copy(dst=dst[:, 4:8, :], src=pt[:, 4:8, :], engine=_evict_half_eng(k, 1))
                    if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                        load_slab_ab(sl_idx + nring)
                else:
                    pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
                    src = slab_bufs[sl_idx % nring]
                    c_off = cc * BLK_W
                    for j in range(GPB):
                        nisa.nc_transpose(dst=pt[:, j, :],
                                          data=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM], engine=tens)
                    nisa.tensor_copy(dst=dst, src=pt, engine=_evict_eng(k))
                    if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                        load_slab_ab(sl_idx + nring)

            if use_cast:
                cast_ab(0)
                if n_items > 1:
                    cast_ab(1)
            for k in range(n_items):
                if use_cast and k + 2 < n_items:
                    cast_ab(k + 2)
                trans_ab(k)
                # Touch col 0 of all GPB=8 transposed blocks so every nc_transpose/nc_matmul & PSUM evict stays live
                nisa.tensor_copy(dst=sk_t0, src=kT[k % eff_kt][:, :, 0], engine=vec)
                nisa.tensor_tensor(dst=sk_acc, data1=sk_acc, data2=sk_t0, op=nl.add, engine=vec)

        nisa.dma_copy(dst=sink_out.ap(pattern=[[GPB, PMAX], [1, GPB]], offset=pid * PMAX * GPB),
                      src=sk_acc, dge_mode=hw, engine=sync, oob_mode=oob_err)
        return

    # ---- Full score path (and `ablate in {"no_dma", "no_epi"}`)
    noepi = (ablate == "no_epi")
    if not noepi:
        gid_sb = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gid_sb, src=gid.ap(pattern=[[NTG, PMAX], [1, NTG]], offset=0),
                      dge_mode=hw, engine=act, oob_mode=oob_err)
        tie = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tie, data=gid_sb, op0=nl.multiply, operand0=TIE_EPS, engine=vec)

        pos_sb = nl.ndarray((PMAX, Rp), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pos_sb, src=pos.ap(pattern=[[0, PMAX], [1, Rp]], offset=r0),
                      dge_mode=hw, engine=sync, oob_mode=oob_err)
        nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=pos_sb, data=pos_sb, op0=nl.right_shift, operand0=2, engine=vec)
        og_sb = nl.ndarray((PMAX, Rp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=og_sb, src=pos_sb, engine=vec)
    else:
        gid_sb = tie = og_sb = None
        sk_acc_ne = nl.ndarray((PMAX, GPB), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk_acc_ne, value=0.0, engine=vec)
        sk_1_ne = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)

    qT = nl.ndarray((PMAX, NQ), dtype=bf16, buffer=nl.sbuf)
    qs = nl.ndarray((PMAX, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    for q0 in range(0, NQ, PMAX):
        qn = min(PMAX, NQ - q0)
        nisa.dma_copy(dst=qs[0:qn, :],
                      src=q_idx.ap(pattern=[[IDX_DIM, qn], [1, IDX_DIM]], offset=(r0 * IDX_HEADS + q0) * IDX_DIM),
                      dge_mode=hw, engine=act, oob_mode=oob_err)
        pq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pq[:, 0:qn], data=qs[0:qn, :], engine=tens)
        nisa.tensor_copy(dst=qT[:, q0:q0 + qn], src=pq[:, 0:qn], engine=vec)

    # Effective batching factor dividing NC (4 at C>=32k, 2 at C=16k)
    eff_gb = 1
    if g_batch > 1:
        for cand in (g_batch, 4, 2, 1):
            if cand <= g_batch and cand <= NC and NC % cand == 0:
                eff_gb = cand
                break
    eff_cb = max(cb_ring, 2 * eff_gb) if eff_gb > 1 else cb_ring
    eff_kt = max(kt_bufs, 2 * eff_gb) if eff_gb > 1 else kt_bufs

    nodma = (ablate == "no_dma")
    if nodma:
        # Load ONE 128 KiB chunk once (~0.35 us) from runtime HBM comp_slot so zero constant-fold DCE & zero slab DMA
        nodma_chunk = nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=nodma_chunk,
            src=comp_slot_2d.ap(pattern=[[NC * BLK_W, PMAX], [1, BLK_W]], offset=0,
                                scalar_offset=slot_offs[0], indirect_dim=0),
            dge_mode=hw, engine=sync, oob_mode=oob_err,
        )
        slab_bufs = None
    else:
        nodma_chunk = None
        slab_bufs = [nl.ndarray((PMAX, slab_w), dtype=cdt, buffer=nl.sbuf) for _ in range(nring)]

    src_b_ring = [nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf) for _ in range(eff_cb)] if use_cast else None
    kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(eff_kt)]
    if not noepi:
        n_vis = min(2, Sp) if dbl_epi else 1
        vis_dt = u8 if pred_mask_epi else f32
        vis_bufs = [nl.ndarray((PMAX, L, NTG), dtype=vis_dt, buffer=nl.sbuf) for _ in range(n_vis)]
        negm_bufs = None if pred_mask_epi else [nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf)
                                                for _ in range(n_vis)]
        m_bufs = [nl.ndarray((PMAX, L, NTG), dtype=f32, buffer=nl.sbuf) for _ in range(min(3 if dbl_epi else 2, Sp))]
        n_ep = 2 if dbl_epi else 1
        r_tmps = [nl.ndarray((PMAX, GW * ncol), dtype=f32, buffer=nl.sbuf) for _ in range(n_ep)] if not no_reduce_epi else None
        sm_tmps = [nl.ndarray((PMAX, GW * L), dtype=f32, buffer=nl.sbuf) for _ in range(n_ep)]
        x_tmps = None if pred_mask_epi else [nl.ndarray((PMAX, L, GW), dtype=f32, buffer=nl.sbuf)
                                             for _ in range(n_ep)]
    else:
        n_vis = n_ep = 0
        vis_bufs = negm_bufs = m_bufs = r_tmps = sm_tmps = x_tmps = None
    state = {}

    def load_slab(sl_idx: int):
        if nodma:
            return
        s, sb = slabs[sl_idx]
        nisa.dma_copy(
            dst=slab_bufs[sl_idx % nring],
            src=comp_slot_2d.ap(
                pattern=[[NC * BLK_W, PMAX], [1, slab_w]],
                offset=sb * slab_w,
                scalar_offset=slot_offs[s],
                indirect_dim=0,
            ),
            dge_mode=hw, engine=_dma_eng(sl_idx), oob_mode=oob_err,
        )

    def cast(k: int):
        if nodma:
            _cast_chunk(src_b_ring[k % eff_cb], nodma_chunk, k)
            return
        sl_idx, cc = k // k_coal, k % k_coal
        src_chunk = slab_bufs[sl_idx % nring][:, cc * BLK_W:(cc + 1) * BLK_W]
        _cast_chunk(src_b_ring[k % eff_cb], src_chunk, k)
        if cc == k_coal - 1 and sl_idx + nring < n_slabs:
            load_slab(sl_idx + nring)

    def transposes(k: int):
        dst = kT[k % eff_kt]
        if use_cast:
            pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
            src = src_b_ring[k % eff_cb]
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
            nisa.tensor_copy(dst=dst, src=pt, engine=_evict_eng(k))
        elif use_te_id:
            sl_idx, cc = k // k_coal, k % k_coal
            src = nodma_chunk if nodma else slab_bufs[sl_idx % nring]
            c_off = 0 if nodma else cc * BLK_W
            # Two whole-bank fp32 PSUM tiles (4 x 128 = 512 f32 cols each, B04-safe); pt0 evicts while pt1 computes
            pt0 = nl.ndarray((PMAX, 4, PMAX), dtype=f32, buffer=nl.psum)
            for j in range(4):
                nisa.nc_matmul(dst=pt0[:, j, :],
                               stationary=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM],
                               moving=I_fp8, accumulate=False)
            _evict_psum(dst[:, 0:4, :], pt0, _evict_half_eng(k, 0))
            pt1 = nl.ndarray((PMAX, 4, PMAX), dtype=f32, buffer=nl.psum)
            for j in range(4):
                nisa.nc_matmul(dst=pt1[:, j, :],
                               stationary=src[:, c_off + (4 + j) * IDX_DIM:c_off + (5 + j) * IDX_DIM],
                               moving=I_fp8, accumulate=False)
            _evict_psum(dst[:, 4:8, :], pt1, _evict_half_eng(k, 1))
            if not nodma and cc == k_coal - 1 and sl_idx + nring < n_slabs:
                load_slab(sl_idx + nring)
        elif use_te_nt_fp8:
            sl_idx, cc = k // k_coal, k % k_coal
            src = nodma_chunk if nodma else slab_bufs[sl_idx % nring]
            c_off = 0 if nodma else cc * BLK_W
            pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :],
                                  data=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM], engine=tens)
            nisa.tensor_copy(dst=dst[:, 0:4, :], src=pt[:, 0:4, :], engine=_evict_half_eng(k, 0))
            nisa.tensor_copy(dst=dst[:, 4:8, :], src=pt[:, 4:8, :], engine=_evict_half_eng(k, 1))
            if not nodma and cc == k_coal - 1 and sl_idx + nring < n_slabs:
                load_slab(sl_idx + nring)
        elif nodma:
            pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :], data=nodma_chunk[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
            nisa.tensor_copy(dst=dst, src=pt, engine=_evict_eng(k))
        else:
            pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)
            sl_idx, cc = k // k_coal, k % k_coal
            src = slab_bufs[sl_idx % nring]
            c_off = cc * BLK_W
            for j in range(GPB):
                nisa.nc_transpose(dst=pt[:, j, :],
                                  data=src[:, c_off + j * IDX_DIM:c_off + (j + 1) * IDX_DIM], engine=tens)
            nisa.tensor_copy(dst=dst, src=pt, engine=_evict_eng(k))
            if cc == k_coal - 1 and sl_idx + nring < n_slabs:
                load_slab(sl_idx + nring)

    def seq_masks(s: int):
        vi = vis_bufs[s % n_vis]
        if pred_mask_epi:
            # uint8 invisible mask (gid >= og) for single whole-sequence `tensor_copy_predicated(..., src=NEG)`
            nisa.tensor_tensor(dst=vi, data1=gid_sb.expand_dim(1).broadcast(1, L),
                               data2=og_sb[:, s * L:(s + 1) * L].expand_dim(2).broadcast(2, NTG),
                               op=nl.greater_equal, engine=vec)
            return
        nm = negm_bufs[s % n_vis]
        nisa.tensor_tensor(dst=vi, data1=gid_sb.expand_dim(1).broadcast(1, L),
                           data2=og_sb[:, s * L:(s + 1) * L].expand_dim(2).broadcast(2, NTG), op=nl.less, engine=vec)
        nisa.tensor_scalar(dst=nm, data=vi, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG, engine=vec)

    def epilogue(s: int, g: int, ps):
        if noepi:
            # Rule D1 live sink: reduce all 512 PSUM cols on idle VectorE (0% DCE of score matmuls, ~50 us hidden)
            nisa.tensor_reduce(dst=sk_1_ne, op=nl.add, data=ps.reshape((PMAX, GW * ncol)), axis=1)
            nisa.tensor_tensor(dst=sk_acc_ne[:, 0:1], data1=sk_acc_ne[:, 0:1], data2=sk_1_ne, op=nl.add, engine=vec)
            return
        M = m_bufs[s % len(m_bufs)]
        vi = vis_bufs[s % n_vis]
        ep = (s * nbg + g) % n_ep
        sm_t = sm_tmps[ep]
        t0 = g * GW
        if no_reduce_epi:
            ps_3d = ps.reshape((PMAX, GW * L, IDX_HEADS))
            nisa.tensor_scalar(dst=sm_t, data=ps_3d[:, :, 0], op0=nl.maximum, operand0=0.0, engine=vec)
            for h_i in range(1, IDX_HEADS):
                nisa.scalar_tensor_tensor(dst=sm_t, data=ps_3d[:, :, h_i], op0=nl.maximum, operand0=0.0,
                                          op1=nl.add, operand1=sm_t)
        else:
            r_t = r_tmps[ep]
            if act_relu:
                nisa.activation(dst=r_t, op=nl.relu, data=ps.reshape((PMAX, GW * ncol)))
            else:
                nisa.tensor_scalar(dst=r_t, data=ps.reshape((PMAX, GW * ncol)), op0=nl.maximum, operand0=0.0,
                                   engine=vec)
            nisa.tensor_reduce(dst=sm_t, op=nl.add, data=r_t.reshape((PMAX, GW * L, IDX_HEADS)), axis=2)
        if pred_mask_epi:
            nisa.scalar_tensor_tensor(
                dst=M[:, :, t0:t0 + GW],
                data=sm_t.reshape((PMAX, GW, L)).permute((0, 2, 1)),
                op0=nl.multiply, operand0=SCALE,
                op1=nl.subtract, operand1=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L),
            )
            if g == nbg - 1:
                nisa.tensor_copy_predicated(
                    dst=M.reshape((PMAX, L * NTG)),
                    src=NEG,
                    predicate=vi.reshape((PMAX, L * NTG)),
                )
        else:
            x_t = x_tmps[ep]
            nm = negm_bufs[s % n_vis]
            if fuse_epi:
                nisa.scalar_tensor_tensor(
                    dst=x_t,
                    data=sm_t.reshape((PMAX, GW, L)).permute((0, 2, 1)),
                    op0=nl.multiply, operand0=SCALE,
                    op1=nl.subtract, operand1=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L),
                )
            else:
                nisa.tensor_scalar(dst=x_t, data=sm_t.reshape((PMAX, GW, L)).permute((0, 2, 1)), op0=nl.multiply,
                                   operand0=SCALE, engine=vec)
                nisa.tensor_tensor(dst=x_t, data1=x_t, data2=tie[:, t0:t0 + GW].expand_dim(1).broadcast(1, L),
                                   op=nl.subtract, engine=vec)
            nisa.tensor_tensor(dst=x_t, data1=x_t, data2=vi[:, :, t0:t0 + GW], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=M[:, :, t0:t0 + GW], data1=x_t, data2=nm[:, :, t0:t0 + GW], op=nl.add, engine=vec)
        if g == nbg - 1:
            nisa.dma_copy(dst=H.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(hrow0 + s * L) * NL), src=M,
                          dge_mode=hw, engine=sync, oob_mode=oob_err)
            if dbg is not None:
                nisa.dma_copy(dst=dbg.ap(pattern=[[NTG, PMAX], [NL, L], [1, NTG]], offset=(r0 + s * L) * NL),
                              src=M, dge_mode=hw, engine=act, oob_mode=oob_err)
            if dbl_epi and s + n_vis < Sp:
                seq_masks(s + n_vis)

    def matmuls(k: int):
        s, c = items[k]
        g, cc = c // cb, c % cb
        if not noepi and not dbl_epi and c == 0:
            seq_masks(s)
        if cc == 0:
            state["ps"] = nl.ndarray((PMAX, GW, ncol), dtype=f32, buffer=nl.psum)
        ps = state["ps"]
        src = kT[k % eff_kt]
        for j in range(GPB):
            nisa.nc_matmul(dst=ps[:, cc * GPB + j, :], stationary=src[:, j, :],
                           moving=qT[:, s * ncol:(s + 1) * ncol], accumulate=False)
        if cc == cb - 1:
            epilogue(s, g, ps)

    # Prime slab ring & early sequence masks (hidden behind cold-start slab DMAs when dbl_epi=True)
    for sl_idx in range(nring):
        load_slab(sl_idx)
    if not noepi and dbl_epi:
        for s_init in range(n_vis):
            seq_masks(s_init)

    if eff_gb == 1:
        if use_cast:
            cast(0)
            if n_items > 1:
                cast(1)
        transposes(0)
        for k in range(n_items):
            if use_cast and k + 2 < n_items:
                cast(k + 2)
            if k + 1 < n_items:
                transposes(k + 1)
            matmuls(k)
    else:
        n_groups = n_items // eff_gb
        if use_cast:
            for i in range(eff_gb):
                cast(i)
            if n_groups > 1:
                for i in range(eff_gb):
                    cast(eff_gb + i)
        for i in range(eff_gb):
            transposes(i)
        for gr in range(n_groups):
            if use_cast and gr + 2 < n_groups:
                base_c = (gr + 2) * eff_gb
                for i in range(eff_gb):
                    cast(base_c + i)
            if gr + 1 < n_groups:
                base_t = (gr + 1) * eff_gb
                for i in range(eff_gb):
                    transposes(base_t + i)
            base_m = gr * eff_gb
            for i in range(eff_gb):
                matmuls(base_m + i)
    if noepi:
        nisa.dma_copy(dst=sink_out.ap(pattern=[[GPB, PMAX], [1, GPB]], offset=pid * PMAX * GPB),
                      src=sk_acc_ne, dge_mode=hw, engine=sync, oob_mode=oob_err)


def _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, L: int, **opt_kw):
    R = q_idx.shape[0]
    NL = gid.shape[0]
    nprog, pid = _prog()
    kernel_assert(R % (L * nprog) == 0,
                  f"qsa_dec_front_contig_scores_opt: {R} rows are not {nprog} programs x sequences of {L}")
    Rp = R // nprog
    ablate = opt_kw.get("ablate")
    if ablate in ("dma_only", "dma_cast_only", "dma_cast_t_only", "no_epi"):
        sink = nl.ndarray((nprog, PMAX, GPB), dtype=nl.float32, buffer=nl.shared_hbm)
        _scores_contig_opt(q_idx, comp_slot, seq_slots, gid, pos, L, None, 0, None, pid * Rp, Rp,
                           sink_out=sink, pid=pid, **opt_kw)
        return sink
    masked = nl.ndarray((R, NL), dtype=nl.float32, buffer=nl.shared_hbm)
    _scores_contig_opt(q_idx, comp_slot, seq_slots, gid, pos, L, masked, pid * Rp, None, pid * Rp, Rp,
                       pid=pid, **opt_kw)
    return masked


# ---- Group A: C=262k X-Ray ablation entries (distinct top-level B03 defs)
def qsa_dec_front_contig_l4_xray_dma_act_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only on `act`, k_coal=16, nring=2 (baseline DMA schedule)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="act", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_dma_sync_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only on `sync`, k_coal=16, nring=2."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="sync", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_dma_dual_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only alternating `sync`/`act`, k_coal=16, nring=3."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="dual", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_dma_sync_k32(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only on `sync`, k_coal=32, nring=2 (4 MiB 100%-contiguous at 262k)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=32, nring_cap=2, dma_q="sync", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_dma_sync_k8(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only on `sync`, k_coal=8, nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_dma_sync_k4(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: comp_slot DMA only on `sync`, k_coal=4, nring=6."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=4, nring_cap=6, dma_q="sync", ablate="dma_only")


def qsa_dec_front_contig_l4_xray_cast_act(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: sync DMA + ScalarE FP8->BF16 cast only (k_coal=16)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="sync", cast_mode="act", ablate="dma_cast_only")


def qsa_dec_front_contig_l4_xray_cast_vec(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: sync DMA + VectorE FP8->BF16 cast only (k_coal=16)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="sync", cast_mode="vec", ablate="dma_cast_only")


def qsa_dec_front_contig_l4_xray_cast_t(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: sync DMA + ScalarE cast + TensorE transpose + VectorE PSUM evict (k_coal=16)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="sync", cast_mode="act", evict_mode="vec",
                             ablate="dma_cast_t_only")


def qsa_dec_front_contig_l4_xray_nodma(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation (L=4): full compute + H write with zero comp_slot slab DMAs (true compute floor)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4, ablate="no_dma")


def qsa_dec_front_contig_l1_xray_nodma(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation (L=1): full compute + H write with zero comp_slot slab DMAs (true compute floor)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1, ablate="no_dma")


# ---- Group B: 100%-bit-exact C=262k candidate variants (L=4 & L=1 pairs, distinct top-level B03 defs)
def qsa_dec_front_contig_l4_scores_sync_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): move comp_slot HWDGE load_slab from `act` -> `sync` (eliminates ScalarE queue contention)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4, max_k_coal=16, nring_cap=2, dma_q="sync")


def qsa_dec_front_contig_l1_scores_sync_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): move comp_slot HWDGE load_slab from `act` -> `sync`."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1, max_k_coal=16, nring_cap=2, dma_q="sync")


def qsa_dec_front_contig_l4_scores_dual_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): alternating `sync`/`act` HWDGE slab reads, nring=3, cb_ring=4, kt_bufs=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="dual", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_dual_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): alternating `sync`/`act` HWDGE slab reads, nring=3, cb_ring=4, kt_bufs=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="dual", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_k32_sync(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): k_coal=32 (4 MiB 100%-contiguous burst/seq at 262k, 0 stride gap), sync DMA, ring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=32, nring_cap=2, dma_q="sync", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_k32_sync(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): k_coal=32 (4 MiB 100%-contiguous burst/seq at 262k, 0 stride gap), sync DMA, ring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=32, nring_cap=2, dma_q="sync", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_k8_r4(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): k_coal=8, nring=4 (faster ramp-up + 3-slab lookahead), dual DMA, ring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="dual", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_k8_r4(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): k_coal=8, nring=4 (faster ramp-up + 3-slab lookahead), dual DMA, ring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="dual", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_split_evict(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): sync DMA, nring=3, split4 act/vec PSUM evict, double-buffered masks & fused STT epilogue."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", cast_mode="act", evict_mode="split4",
                             cb_ring=6, kt_bufs=6, dbl_epi=True, fuse_epi=True)


def qsa_dec_front_contig_l1_scores_split_evict(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): sync DMA, nring=3, split4 act/vec PSUM evict, double-buffered masks & fused STT epilogue."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="sync", cast_mode="act", evict_mode="split4",
                             cb_ring=6, kt_bufs=6, dbl_epi=True, fuse_epi=True)


def qsa_dec_front_contig_l4_scores_batch4_opt(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): g_batch=4 (32 back-to-back transposes / 32 matmuls -> 4x fewer TensorE switches),
    dual DMA k16 nring=3, split4 evict, double-buffered masks & fused STT epilogue."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="dual", cast_mode="act", evict_mode="split4",
                             cb_ring=12, kt_bufs=12, dbl_epi=True, fuse_epi=True, g_batch=4)


def qsa_dec_front_contig_l1_scores_batch4_opt(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): g_batch=4 (32 back-to-back transposes / 32 matmuls), dual DMA k16 nring=3, split4 evict."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="dual", cast_mode="act", evict_mode="split4",
                             cb_ring=12, kt_bufs=12, dbl_epi=True, fuse_epi=True, g_batch=4)


def qsa_dec_front_contig_l4_scores_alt_cast_k32(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=4): k_coal=32 sync DMA + g_batch=4 + alternating act/vec cast & opposite vec/act PSUM evict
    + double-buffered masks & fused STT epilogue."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=32, nring_cap=2, dma_q="sync", cast_mode="alt", evict_mode="alt_opp",
                             cb_ring=8, kt_bufs=8, dbl_epi=True, fuse_epi=True, g_batch=4)


def qsa_dec_front_contig_l1_scores_alt_cast_k32(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate (L=1): k_coal=32 sync DMA + g_batch=4 + alternating act/vec cast & opposite vec/act PSUM evict
    + double-buffered masks & fused STT epilogue."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=32, nring_cap=2, dma_q="sync", cast_mode="alt", evict_mode="alt_opp",
                             cb_ring=8, kt_bufs=8, dbl_epi=True, fuse_epi=True, g_batch=4)


# ---- Group C: TensorE FP8 Identity-Transpose (`te_id`) + Direct FP8 `nc_transpose` (`te_nt_fp8`) + Clean Alt-Cast
def qsa_dec_front_contig_l4_xray_te_id_only(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation: sync DMA k16 + TensorE FP8 `I_fp8` transpose+cast + 50/50 act/vec PSUM evict (no score matmul)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev50",
                             kt_bufs=4, ablate="dma_cast_t_only")


def qsa_dec_front_contig_l4_scores_te_id_ev50(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1a (L=4): TensorE FP8 `I_fp8` transpose+cast (0 ScalarE cast!) + 50/50 act/vec PSUM evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev50", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev50(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1a (L=1): TensorE FP8 `I_fp8` transpose+cast (0 ScalarE cast!) + 50/50 act/vec PSUM evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev50", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev65(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1b (L=4): TensorE FP8 `I_fp8` transpose+cast + 62.5% act / 37.5% vec PSUM evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev65", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev65(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1b (L=1): TensorE FP8 `I_fp8` transpose+cast + 62.5% act / 37.5% vec PSUM evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev65", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev3way(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1c (L=4): TensorE FP8 `I_fp8` transpose+cast + 3-way act/vec/gpsimd PSUM evict probe, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev3way", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev3way(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 1c (L=1): TensorE FP8 `I_fp8` transpose+cast + 3-way act/vec/gpsimd PSUM evict probe, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev3way", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_nt_fp8(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 2 (L=4): Experimental direct FP8 `nc_transpose` into 1 bf16 PSUM bank + 62.5/37.5 evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_nt_fp8", evict_mode="ev65",
                             kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_nt_fp8(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 2 (L=1): Experimental direct FP8 `nc_transpose` into 1 bf16 PSUM bank + 62.5/37.5 evict, sync k16."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_nt_fp8", evict_mode="ev65",
                             kt_bufs=4)


def qsa_dec_front_contig_l4_scores_alt_cast_clean(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 3 (L=4): Pure alternating act/vec cast + opposite vec/act evict on sync k16 (no g_batch, no dbl_epi)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=2, dma_q="sync", tr_mode="cast_nt",
                             cast_mode="alt", evict_mode="alt_opp", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_alt_cast_clean(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 3 (L=1): Pure alternating act/vec cast + opposite vec/act evict on sync k16 (no g_batch, no dbl_epi)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=16, nring_cap=2, dma_q="sync", tr_mode="cast_nt",
                             cast_mode="alt", evict_mode="alt_opp", cb_ring=4, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_k8(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 4 (L=4): `te_id_ev65` + k_coal=8, nring=4 (641 GB/s HBM burst floor!), sync DMA."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev65", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_k8(q_idx, comp_slot, seq_slots, gid, pos):
    """Candidate 4 (L=1): `te_id_ev65` + k_coal=8, nring=4 (641 GB/s HBM burst floor!), sync DMA."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev65", kt_bufs=4)


SCORES_TE_GUARANTEED_L4 = (
    "qsa_dec_front_contig_l4_scores_te_id_ev50",
    "qsa_dec_front_contig_l4_scores_te_id_ev65",
    "qsa_dec_front_contig_l4_scores_te_id_k8",
    "qsa_dec_front_contig_l4_scores_alt_cast_clean",
)

SCORES_TE_GUARANTEED_L1 = (
    "qsa_dec_front_contig_l1_scores_te_id_ev50",
    "qsa_dec_front_contig_l1_scores_te_id_ev65",
    "qsa_dec_front_contig_l1_scores_te_id_k8",
    "qsa_dec_front_contig_l1_scores_alt_cast_clean",
)

SCORES_TE_EXPERIMENTAL = (
    "qsa_dec_front_contig_l4_scores_te_id_ev3way",
    "qsa_dec_front_contig_l1_scores_te_id_ev3way",
    "qsa_dec_front_contig_l4_scores_te_nt_fp8",
    "qsa_dec_front_contig_l1_scores_te_nt_fp8",
)


# ---- Group D: High-act eviction sweep (`ev75`/`ev875`/`ev100`), `no_epi` ablation, `actcopy`, fused/actrelu/noreduce epi
def qsa_dec_front_contig_l4_xray_te_id_noepi(q_idx, comp_slot, seq_slots, gid, pos):
    """X-Ray ablation (L=4): te_id + ev100 + k8 sync + all 3,072 L4 score matmuls, NO epilogue / NO H write."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev100",
                             kt_bufs=4, ablate="no_epi")


def qsa_dec_front_contig_l4_scores_te_id_ev75(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + 6/8 act / 2/8 vec PSUM evict, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev75", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev75(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=1): te_id + 6/8 act / 2/8 vec PSUM evict, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev75", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev875(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + 7/8 act / 1/8 vec PSUM evict, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev875(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=1): te_id + 7/8 act / 1/8 vec PSUM evict, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev100(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + 8/8 act / 0/8 vec PSUM evict, sync k8 nring=4 (VectorE 100% free for epilogue)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev100", kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev100(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=1): te_id + 8/8 act / 0/8 vec PSUM evict, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev100", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev100_k16(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + 8/8 act / 0/8 vec PSUM evict, sync k16 nring=3 (k16 vs k8 check)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=16, nring_cap=3, dma_q="sync", tr_mode="te_id", evict_mode="ev100", kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev100_actcopy(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + ev100 using `nisa.activation(op=nl.copy)` for PSUM->SBUF f32->bf16, sync k8."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev100",
                             act_copy_evict=True, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev100_actcopy(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=1): te_id + ev100 using `nisa.activation(op=nl.copy)` for PSUM->SBUF f32->bf16, sync k8."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev100",
                             act_copy_evict=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev875_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4): te_id + ev875 + fused `scalar_tensor_tensor` (sm * SCALE - tie), sync k8."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev875_noreduce(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4, exp): te_id + ev875 + fused STT + direct PSUM 4-head ReLU+sum (zero r_t, zero tensor_reduce)."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875",
                             fuse_epi=True, no_reduce_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev75_actrelu(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4, exp): te_id + ev75 + ScalarE `nisa.activation(op=nl.relu)` on ps + fused STT, sync k8."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev75",
                             act_relu=True, fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev875_actrelu(q_idx, comp_slot, seq_slots, gid, pos):
    """Sweep (L=4, exp): te_id + ev875 + ScalarE `nisa.activation(op=nl.relu)` on ps + fused STT, sync k8."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875",
                             act_relu=True, fuse_epi=True, kt_bufs=4)


SCORES_TE_SWEEP_GUARANTEED_L4 = (
    "qsa_dec_front_contig_l4_scores_te_id_ev75",
    "qsa_dec_front_contig_l4_scores_te_id_ev875",
    "qsa_dec_front_contig_l4_scores_te_id_ev100",
    "qsa_dec_front_contig_l4_scores_te_id_ev100_k16",
    "qsa_dec_front_contig_l4_scores_te_id_ev875_epi",
)

SCORES_TE_SWEEP_GUARANTEED_L1 = (
    "qsa_dec_front_contig_l1_scores_te_id_ev75",
    "qsa_dec_front_contig_l1_scores_te_id_ev875",
    "qsa_dec_front_contig_l1_scores_te_id_ev100",
)


SCORES_XRAY_ABLATIONS = (
    "qsa_dec_front_contig_l4_xray_dma_act_k16",
    "qsa_dec_front_contig_l4_xray_dma_sync_k16",
    "qsa_dec_front_contig_l4_xray_dma_dual_k16",
    "qsa_dec_front_contig_l4_xray_dma_sync_k32",
    "qsa_dec_front_contig_l4_xray_dma_sync_k8",
    "qsa_dec_front_contig_l4_xray_dma_sync_k4",
    "qsa_dec_front_contig_l4_xray_cast_act",
    "qsa_dec_front_contig_l4_xray_cast_vec",
    "qsa_dec_front_contig_l4_xray_cast_t",
    "qsa_dec_front_contig_l4_xray_nodma",
    "qsa_dec_front_contig_l1_xray_nodma",
)

SCORES_OPT_CANDIDATES_L4 = (
    "qsa_dec_front_contig_l4_scores_sync_k16",
    "qsa_dec_front_contig_l4_scores_dual_k16",
    "qsa_dec_front_contig_l4_scores_k32_sync",
    "qsa_dec_front_contig_l4_scores_k8_r4",
    "qsa_dec_front_contig_l4_scores_split_evict",
    "qsa_dec_front_contig_l4_scores_batch4_opt",
    "qsa_dec_front_contig_l4_scores_alt_cast_k32",
)

SCORES_OPT_CANDIDATES_L1 = (
    "qsa_dec_front_contig_l1_scores_sync_k16",
    "qsa_dec_front_contig_l1_scores_dual_k16",
    "qsa_dec_front_contig_l1_scores_k32_sync",
    "qsa_dec_front_contig_l1_scores_k8_r4",
    "qsa_dec_front_contig_l1_scores_split_evict",
    "qsa_dec_front_contig_l1_scores_batch4_opt",
    "qsa_dec_front_contig_l1_scores_alt_cast_k32",
)


# ---- Group E: Final `te_id` + `fuse_epi` micro-polish scores-only entries (distinct top-level B03 defs)
def qsa_dec_front_contig_l4_scores_te_id_ev75_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=4): te_id + ev75 (6/8 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev75",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev8125_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=4): te_id + ev8125 (13/16 act, alt 7/8 & 6/8) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev8125",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev875_epi2(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=4, exp): te_id + ev875 + fused STT direct-to-M + whole-seq `tensor_copy_predicated(..., NEG)`."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev875",
                             fuse_epi=True, pred_mask_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev75_epi_nring2(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=4): te_id + ev75 + fused STT epilogue, sync k8 nring=2."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=2, dma_q="sync", tr_mode="te_id", evict_mode="ev75",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l4_scores_te_id_ev8125_epi_kt6(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=4): te_id + ev8125 + fused STT epilogue, sync k8 nring=4, kt_bufs=6."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 4,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev8125",
                             fuse_epi=True, kt_bufs=6)


def qsa_dec_front_contig_l1_scores_te_id_ev50_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=1): te_id + ev50 (4/8 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev50",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev5625_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=1): te_id + ev5625 (9/16 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev5625",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev625_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=1): te_id + ev625 (5/8 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev625",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev6875_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=1): te_id + ev6875 (11/16 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev6875",
                             fuse_epi=True, kt_bufs=4)


def qsa_dec_front_contig_l1_scores_te_id_ev75_epi(q_idx, comp_slot, seq_slots, gid, pos):
    """Polish (L=1): te_id + ev75 (6/8 act) + fused STT epilogue, sync k8 nring=4."""
    return _scores_opt_entry(q_idx, comp_slot, seq_slots, gid, pos, 1,
                             max_k_coal=8, nring_cap=4, dma_q="sync", tr_mode="te_id", evict_mode="ev75",
                             fuse_epi=True, kt_bufs=4)


SCORES_TE_POLISH_L4 = (
    "qsa_dec_front_contig_l4_scores_te_id_ev75_epi",
    "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi",
    "qsa_dec_front_contig_l4_scores_te_id_ev75_epi_nring2",
    "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi_kt6",
)

SCORES_TE_POLISH_L1 = (
    "qsa_dec_front_contig_l1_scores_te_id_ev50_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev5625_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev625_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev6875_epi",
    "qsa_dec_front_contig_l1_scores_te_id_ev75_epi",
)

SCORES_TE_POLISH_EXPERIMENTAL = (
    "qsa_dec_front_contig_l4_scores_te_id_ev875_epi2",
)


# ---- Production full K_F entries using zero-cast TensorE `te_id` (`L in {5, 4, 3, 1}` x `k2 in {768, 640, 576}`)
def qsa_dec_front_contig_te_l5_768(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=5, k2=768, bit-exact, BF16-safe fallback) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l4_768(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=4, k2=768, bit-exact, BF16-safe fallback) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l3_768(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=3, k2=768, bit-exact, BF16-safe fallback) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l1_768(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=1, k2=768, bit-exact, BF16-safe fallback) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l5_768_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=5, k2=768) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l4_768_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=4, k2=768) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l3_768_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=3, k2=768) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l1_768_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Production `te_id` K_F (L=1, k2=768) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, k2=K2_V4_768, use_te_id=True)


def qsa_dec_front_contig_te_l5_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l4_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l3_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l1_640(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l5_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l4_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l3_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l1_640_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, k2=K2_V4_640, use_te_id=True)


def qsa_dec_front_contig_te_l5_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l4_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l3_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l1_576(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l5_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l4_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l3_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, k2=K2_V4_576, use_te_id=True)


def qsa_dec_front_contig_te_l1_576_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, k2=K2_V4_576, use_te_id=True)


# ---- Group F: Fused KF_L4 fusion-cliff fix ablation entries (disentangle `dma_q`, `nring`, `k_coal`, `evict`, `epi2`)
def qsa_dec_front_contig_te_l4_fix_k8_r4_act(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 fix ablation: isolates `dma_q='act'` vs `'sync'` (k8, nring=4, kt=4, ev875)."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=4, te_dma_q="act", te_evict="ev875", te_kt_bufs=4)


def qsa_dec_front_contig_te_l4_fix_k16_r2_act(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 fix ablation: legacy-matched k16, nring=2, `dma_q='act'`, kt=3, ev875."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=16, te_nring=2, te_dma_q="act", te_evict="ev875", te_kt_bufs=3)


def qsa_dec_front_contig_te_l4_fix_k8_r2_act(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 fix ablation: min-SBUF k8, nring=2 (16 KiB/part ring, -16 KiB vs legacy), `dma_q='act'`, kt=3, ev875."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev875", te_kt_bufs=3)


def qsa_dec_front_contig_te_l4_fix_ev625_k8_r2_act(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 fix ablation: min-SBUF k8, nring=2, `dma_q='act'`, kt=3, ev625 (5/8 act balance with _select_v4)."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev625", te_kt_bufs=3)


def qsa_dec_front_contig_te_l4_fix_k8_r2_act_epi2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 fix ablation: min-SBUF k8, nring=2, `dma_q='act'`, kt=3, ev875 + `pred_mask_epi=True` (-7 KiB/part)."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev875", te_kt_bufs=3,
                         te_pred_mask_epi=True)


KF_L4_FIX_ENTRIES = (
    "qsa_dec_front_contig_te_l4_fix_k8_r4_act",
    "qsa_dec_front_contig_te_l4_fix_k16_r2_act",
    "qsa_dec_front_contig_te_l4_fix_k8_r2_act",
    "qsa_dec_front_contig_te_l4_fix_ev625_k8_r2_act",
    "qsa_dec_front_contig_te_l4_fix_k8_r2_act_epi2",
)


# ---- Group G: Final `ev100` + `kt_bufs=2` fused K_F check (frees last 1/8 VectorE for `_select_v4` + -2 KiB/part)
def qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt3(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 final check: ev100 (8/8 act, 0/8 vec), k8, nring=2, act DMA, kt_bufs=3."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev100", te_kt_bufs=3)


def qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 final check: ev100, k8, nring=2, act DMA, kt_bufs=2 (ping-pong, -2 KiB/part)."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev100", te_kt_bufs=2)


def qsa_dec_front_contig_te_l4_fix_ev875_k8_r2_act_kt2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 final check: ev875, k8, nring=2, act DMA, kt_bufs=2."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev875", te_kt_bufs=2)


def qsa_dec_front_contig_te_l4_fix_ev100_k16_r2_sync_kt2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 final check: ev100, k16, nring=2, sync DMA, kt_bufs=2."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=16, te_nring=2, te_dma_q="sync", te_evict="ev100", te_kt_bufs=2)


def qsa_dec_front_contig_te_l4_fix_ev875_k16_r2_sync_kt2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L4 final check: ev875, k16, nring=2, sync DMA, kt_bufs=2."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=16, te_nring=2, te_dma_q="sync", te_evict="ev875", te_kt_bufs=2)


def qsa_dec_front_contig_te_l1_fix_r2_act_kt2(q_idx, comp_slot, seq_slots, gid, pos):
    """KF_L1 final check: ev6875, k8, nring=2, act DMA, kt_bufs=2."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, k2=K2_V4_768, use_te_id=True,
                         te_k_coal=8, te_nring=2, te_dma_q="act", te_evict="ev6875", te_kt_bufs=2)


KF_L4_EV100_ENTRIES = (
    "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt3",
    "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev875_k8_r2_act_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev100_k16_r2_sync_kt2",
    "qsa_dec_front_contig_te_l4_fix_ev875_k16_r2_sync_kt2",
    "qsa_dec_front_contig_te_l1_fix_r2_act_kt2",
)


KF_CONTIG_ENTRIES = {
    5: qsa_dec_front_contig_l5,
    4: qsa_dec_front_contig_l4,
    3: qsa_dec_front_contig_l3,
    1: qsa_dec_front_contig_l1,
}
KF_CONTIG_DBG_ENTRIES = {
    5: qsa_dec_front_contig_l5_dbg,
    4: qsa_dec_front_contig_l4_dbg,
    3: qsa_dec_front_contig_l3_dbg,
    1: qsa_dec_front_contig_l1_dbg,
}
KF_CONTIG_TE_ENTRIES = {
    5: qsa_dec_front_contig_te_l5_768,
    4: qsa_dec_front_contig_te_l4_768,
    3: qsa_dec_front_contig_te_l3_768,
    1: qsa_dec_front_contig_te_l1_768,
}
KF_CONTIG_TE_DBG_ENTRIES = {
    5: qsa_dec_front_contig_te_l5_768_dbg,
    4: qsa_dec_front_contig_te_l4_768_dbg,
    3: qsa_dec_front_contig_te_l3_768_dbg,
    1: qsa_dec_front_contig_te_l1_768_dbg,
}
