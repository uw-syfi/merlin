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
)

DEFAULT_MAX_K_COAL = 16  # 16 chunks/slab -> 1x 2 MiB contiguous HW-DGE burst/seq at 131k, 2x at 262k (FP8)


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


def _front_contig(q_idx, comp_slot, seq_slots, gid, pos, L, dbg, max_k_coal: int = DEFAULT_MAX_K_COAL,
                  use_v4: bool = True):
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
    H = nl.ndarray((Rp, NL), dtype=nl.float32, buffer=nl.private_hbm)
    _scores_contig(q_idx, comp_slot, seq_slots, gid, pos, L, H, 0, masked, r0, Rp, max_k_coal=max_k_coal)
    if use_v4:
        _select_v4(H, 0, r0, Rp, NL, cand, R, gid,
                   use_sbuf_idi=False, use_lo16=True, use_static=True, k2=K2_V4_576)
    else:
        _select(H, 0, r0, Rp, NL, cand, R, gid)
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


# ---- Distinct top-level B03-safe entry points (default max_k_coal = 16: 1x 2 MiB burst/seq at 131k, 2x at 262k)
def qsa_dec_front_contig_l5(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 5 (MTP k = 4 verify / pass 1) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, False, 16)


def qsa_dec_front_contig_l4(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 4 (MTP k = 3 verify / pass 1) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16)


def qsa_dec_front_contig_l3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 3 (MTP k = 2 verify / pass 1) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, False, 16)


def qsa_dec_front_contig_l1(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F, L = 1 (MTP pass 2..k) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, False, 16)


def qsa_dec_front_contig_l5_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 5) + masked values [R, NL] (bit-exact P1 self-test)."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 5, True, 16)


def qsa_dec_front_contig_l4_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 4) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, True, 16)


def qsa_dec_front_contig_l3_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 3) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 3, True, 16)


def qsa_dec_front_contig_l1_dbg(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 1) + masked values [R, NL]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 1, True, 16)


# ---- Coalescing-width & V3-select ablation entries
def qsa_dec_front_contig_l4_v3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 4, V3 `_select` baseline for A/B vs V4 `nosb_576`) -> cand [2, R, 512]."""
    return _front_contig(q_idx, comp_slot, seq_slots, gid, pos, 4, False, 16, use_v4=False)


def qsa_dec_front_contig_l1_v3(q_idx, comp_slot, seq_slots, gid, pos):
    """Contiguous comp_slot K_F (L = 1, V3 `_select` baseline for A/B vs V4 `nosb_576`) -> cand [2, R, 512]."""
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
