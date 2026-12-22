"""Plan 104 (FLASHNEXT_QSA_PREP_PAIR): K_PREP_V2 split between the two TP ranks of a kv_shard (pair kernels).

Kept apart from qsa_prefill_v2_nki.py, whose kernels it reuses (helpers, constants and K_PREP_V2's `run_group`
compute, copied verbatim), so that file's NEFF cache keys (nki_cache_key salts each entry with its module's source
closure) and every flag-off region stay as they are.

1. `qsa_prefill_v2_union_prep_fast` (per rank): K_PREP_V2's fast pass and LNC2-synced overflow flags on this rank's
   half of the windows (its KV head h: windows [h W/2, (h + 1) W/2)), NO fallback, written as one packet
   [ROWS, 3 * 128] int32 (`pair_pkt_geometry`): each tile's fast-path rec rows 0 .. 15 (all K_PLAN_V2 reads of a
   fast-path tile: ucnt <= K2_FAST_V2 = 2048 -> <= 8 trips of 2 rows), ucnt and the half's overflow mask.
2. The TP all-gather of the packets (the caller's collective: B', one per layer).
3. `qsa_prefill_v2_union_prep_fb` (per rank): this shard's two packets copied into K_PREP_V2's (rec, ucnt) layout,
   then K_PREP_V2's exact fallback loop over all W windows with the two halves' masks: the flagged groups of BOTH
   halves are recomputed on both ranks of the pair, so neither rank waits at the gather for the other's fallback and
   no overflow row crosses the exchange (exact for any number of overflow tiles).

Each tile's records therefore come from the same pass, inputs and instructions as in K_PREP_V2: an unflagged tile's
from the fast pass (rows 0 .. 15), a flagged group's from the fallback (all RT rows).
"""

import nki.isa as nisa
import nki.language as nl

try:
    from . import qsa_prefill_v2_nki as _V2K
except ImportError:  # the CPU verifier (tests/_nki_cpu_verifier.load_nki_module) execs this file outside the package
    import sys as _sys

    _V2K = _sys.modules["_qsa_prefill_v2_nki_cpu_sim"]

(GATHER_W, GPB, GPG, INVALID_GID, INV_KEY_U16, K1_FAST_V2, K2_FAST_V2, KEY0, KMAX_V2, LG1_FAST_STRIDE_V2,
    LG1_FULL_STRIDE_V2, LOOKUP_CW, NCK1_FAST_V2, NCK1_FULL_MAT_V2, PADROW, PMAX, PPR, PREP_SORT_N, PREP_SORT_W,
    REC_FIELDS, SORT2_W_FAST_V2, SPT_ATTN, TOPK, TR,) = (
    _V2K.GATHER_W, _V2K.GPB, _V2K.GPG, _V2K.INVALID_GID, _V2K.INV_KEY_U16, _V2K.K1_FAST_V2, _V2K.K2_FAST_V2,
    _V2K.KEY0, _V2K.KMAX_V2, _V2K.LG1_FAST_STRIDE_V2, _V2K.LG1_FULL_STRIDE_V2, _V2K.LOOKUP_CW, _V2K.NCK1_FAST_V2,
    _V2K.NCK1_FULL_MAT_V2, _V2K.PADROW, _V2K.PMAX, _V2K.PPR, _V2K.PREP_SORT_N, _V2K.PREP_SORT_W, _V2K.REC_FIELDS,
    _V2K.SORT2_W_FAST_V2, _V2K.SPT_ATTN, _V2K.TOPK, _V2K.TR,)
(_alloc_prep_stage_bufs, _build_dedup_perm_mats, _decode_key_u16_into, _encode_lg_into, _queues,
    _sbuf_layout_a_dedup_into, _scalar_i32_from_hbm, kernel_assert, prep_v2_geometry, v2_tile_geometry,) = (
    _V2K._alloc_prep_stage_bufs, _V2K._build_dedup_perm_mats, _V2K._decode_key_u16_into, _V2K._encode_lg_into,
    _V2K._queues, _V2K._sbuf_layout_a_dedup_into, _V2K._scalar_i32_from_hbm, _V2K.kernel_assert,
    _V2K.prep_v2_geometry, _V2K.v2_tile_geometry,)


def pair_pkt_geometry(NTPh: int, NL: int):
    """(R, E, ROWS) of a plan 104 pair packet: the fast pass of a half of NTPh tiles at NL as [ROWS, 3 * 128] int32.
    Rows [t R, (t + 1) R) are tile t's fast-path rec rows 0 .. R - 1 (R = K2_FAST / 128 = 16 for NL >= 2048: a
    fast-path tile has ucnt <= K2_FAST, so K_PLAN_V2 reads at most its first 2 * ceil(K2_FAST / 256) = R rows); then
    E meta rows: ucnt [NTPh] from row NTPh * R, and the half's LNC2-synced per-(window pair, group) overflow mask
    (0/1) at the start of the last row."""
    R = min(NL, K2_FAST_V2) // PMAX
    E = (NTPh + REC_FIELDS * PMAX - 1) // (REC_FIELDS * PMAX) + 1
    return R, E, NTPh * R + E


def qsa_prefill_v2_union_prep_fast(sel_gid, lbt, positions, seq_end, shard_t, h_t):
    """K_PREP_V2 pair half, fast pass only (plan 104, pair body rev 2: bump with `_union_prep_pair_body`, B03).
    Inputs: K_PREP_V2's full-T inputs + h_t [1, 1] int32 (this rank's half, its KV head). Runs K_PREP_V2's fast pass on
    windows [h W/2, (h + 1) W/2) and NO fallback.
    Output (shared HBM): pkt [ROWS, 3 * 128] int32 (`pair_pkt_geometry`): the half's fast-path rec rows, ucnt and
    synced overflow mask, the pair's one all-gather payload."""
    return _union_prep_pair_body(sel_gid, lbt, positions, seq_end, shard_t, h_t=h_t)


def qsa_prefill_v2_union_prep_fb(sel_gid, lbt, positions, seq_end, shard_t, pkt_g, slots):
    """K_PREP_V2 pair merge + deferred exact fallback (plan 104, pair body rev 2: bump with `_union_prep_pair_body`).
    Inputs: K_PREP_V2's full-T inputs + pkt_g [NS * ROWS, 3 * 128] int32 (the TP all-gather of every rank's
    `qsa_prefill_v2_union_prep_fast` packet) + slots [2, 1] int32 (the slots of this shard's half 0 and half 1).
    Copies each tile's fast-path rows and ucnt into K_PREP_V2's layout, then re-runs K_PREP_V2's exact fallback for
    the (window pair, group)s flagged in either half's mask, on both ranks of the pair (so neither waits for the
    other's fallback and no overflow row crosses the exchange).
    Outputs (shared HBM): rec [NTP * RT, 3 * 128] int32, ucnt [NTP, 1] int32: K_PREP_V2's, on every row K_PLAN_V2
    reads (fast-path tiles' rows >= R and unflagged rows past the fast write stay unwritten, as in K_PREP_V2)."""
    return _union_prep_pair_body(sel_gid, lbt, positions, seq_end, shard_t, pkt_g=pkt_g, slots=slots)


def _union_prep_pair_body(sel_gid, lbt, positions, seq_end, shard_t, h_t=None, pkt_g=None, slots=None):
    """Plan 104's K_PREP_V2 split, pair body rev 2 (B03: the entries' docstrings carry this rev; the NEFF cache does
    not hash helpers). Fast mode (h_t): K_PREP_V2's window loop, fast pass only, over half h's windows (inputs read
    at window h W/2 + w, outputs written at w), writing the pair packet. Fallback mode (pkt_g, slots): the packet
    copy, then K_PREP_V2's fallback loop over all W windows with the two halves' masks. The fast pass, the overflow
    sync and the fallback are K_PREP_V2's code (same `run_group` compute, buffers and queues), so each tile's records
    come from the path, inputs and instructions that K_PREP_V2 uses for it."""
    fb = pkt_g is not None
    T, K = sel_gid.shape
    NW, LB = lbt.shape
    NL = LB * GPB
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOPK and T % NW == 0 and tuple(positions.shape) == (T, 1) and tuple(seq_end.shape) == (NW, 1)
                  and tuple(shard_t.shape) == (1, 1) and NL <= 32768 and LB >= GPB and NW % (2 * nprog) == 0
                  and fb == (h_t is None) and (slots is None) == (not fb),
                  f"qsa_prefill_v2_union_prep_pair: sel_gid={tuple(sel_gid.shape)} lbt={tuple(lbt.shape)}")
    Tw, NTw, NTw_p, NTP = v2_tile_geometry(T, NW)
    _, K_OUT, RT = prep_v2_geometry(T, NW, NL)
    NC = RT * 8  # full snake columns of a tile's records (RT rows x 128 slots = NC x 16)
    K2_FAST = min(NL, K2_FAST_V2)
    NCK2_FAST = K2_FAST // PPR
    CW = min(LB, LOOKUP_CW)
    NWh = NW // 2
    NTPh = NWh * NTw_p
    R, E, PROWS = pair_pkt_geometry(NTPh, NL)
    NWo = NW if fb else NWh  # windows this call loops over
    nw_p = NWo // nprog
    n_grp = (NTw_p + GPG - 1) // GPG
    ov_tot = nw_p * n_grp
    ov_tot_h = (NWh // nprog) * n_grp
    ov_w = ((ov_tot + 3) // 4) * 4  # 16-byte-aligned f32 width (>= 4) for sendrecv & tensor_reduce
    kernel_assert(LB % CW == 0 and (CW & (CW - 1)) == 0 and K_OUT % PPR == 0 and K2_FAST % SPT_ATTN == 0
                  and NTw_p == v2_tile_geometry(T // 2, NWh)[2] and ov_tot_h <= REC_FIELDS * PMAX
                  and NCK2_FAST * PPR == R * PMAX,
                  f"qsa_prefill_v2_union_prep_pair: LB={LB}, CW={CW}, K_OUT={K_OUT}, K2_FAST={K2_FAST}, NW={NW}")
    if fb:
        NS = pkt_g.shape[0] // PROWS
        kernel_assert(tuple(pkt_g.shape) == (NS * PROWS, REC_FIELDS * PMAX) and NS >= 2
                      and tuple(slots.shape) == (2, 1),
                      f"qsa_prefill_v2_union_prep_fb: pkt_g={tuple(pkt_g.shape)} slots={tuple(slots.shape)} "
                      f"rows/slot={PROWS}")

    f32, bf16, i32, u32, u16 = nl.float32, nl.bfloat16, nl.int32, nl.uint32, nl.uint16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()

    if fb:
        rec = nl.ndarray((NTP * RT, REC_FIELDS * PMAX), dtype=i32, buffer=nl.shared_hbm)
        ucnt = nl.ndarray((NTP, 1), dtype=i32, buffer=nl.shared_hbm)
        # K_PREP_V2's `lastpad` rows (RT - 2 .. RT - 1 of tiles NTP - 2, NTP - 1), as K_PREP_V2 writes them
        pad_0 = nl.ndarray((2, PMAX), dtype=i32, buffer=nl.sbuf)
        pad_z = nl.ndarray((2, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=pad_0, value=PADROW, engine=vec)
        nisa.memset(dst=pad_z, value=0, engine=vec)
        pad_row = nl.ndarray((2, PMAX, REC_FIELDS), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pad_row[:, :, 0], src=pad_0, engine=vec)
        nisa.tensor_copy(dst=pad_row[:, :, 1], src=pad_z, engine=vec)
        nisa.tensor_copy(dst=pad_row[:, :, 2], src=pad_z, engine=vec)
        for lp_t in ((NTP - 2 + pid,) if nprog > 1 else (NTP - 2, NTP - 1)):
            lp_r0 = lp_t * RT + (RT - 2)
            nisa.dma_copy(dst=rec[lp_r0:lp_r0 + 2, :], src=pad_row.reshape((2, PMAX * REC_FIELDS)),
                          dge_mode=hw, engine=q[0])
        rec_w = rec.reshape((NW, NTw_p * RT * REC_FIELDS * PMAX))
    else:
        pkt = nl.ndarray((PROWS, REC_FIELDS * PMAX), dtype=i32, buffer=nl.shared_hbm)
        ucnt = nl.ndarray((NTPh, 1), dtype=i32, buffer=nl.private_hbm)  # this program's windows; -> pkt at the end
    ucnt_w = ucnt.reshape((NWo, NTw_p))

    # K_PREP_V2's private HBM scratches (only the pass this mode runs)
    k1_h = nl.ndarray((GPG, PREP_SORT_N), dtype=bf16, buffer=nl.private_hbm)
    k1_a = k1_h.reshape((PMAX, PREP_SORT_W))
    lg1_h = nl.ndarray((GPG, (3 if fb else 2) * GATHER_W), dtype=i32, buffer=nl.private_hbm)
    inv_u = nl.ndarray((GPG, PREP_SORT_N), dtype=u16, buffer=nl.sbuf)
    nisa.memset(dst=inv_u, value=INV_KEY_U16, engine=vec)
    nisa.dma_copy(dst=k1_h, src=inv_u.view(bf16), dge_mode=hw, engine=q[0])
    neg1_lg = nl.ndarray((GPG, 3 * GATHER_W), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=neg1_lg, value=-1, engine=vec)
    nisa.dma_copy(dst=lg1_h, src=neg1_lg[:, 0:(3 if fb else 2) * GATHER_W], dge_mode=hw, engine=q[0])

    # Compact shared hoisted SBUF pool (~30 KB/part, reused across all groups -> zero allocs inside loops!)
    NR_G = GPG * TR
    sh_sb = nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sh_sb, src=shard_t.ap(pattern=[[0, NR_G], [1, 1]], offset=0))
    sh_f = nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh_f, src=sh_sb, engine=vec)

    ri = nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ri, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    rf_i = nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rf_i, src=ri, engine=vec)

    lbt_c = [nl.ndarray((PMAX, CW), dtype=i32, buffer=nl.sbuf) for _ in range(LB // CW)]
    for tb in lbt_c:
        nisa.memset(dst=tb, value=0, engine=vec)
    perm_m = _build_dedup_perm_mats()

    sh_b = dict(
        sg=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        is_mine=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        lg_sel=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_f0=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f1=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f2=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_f3=nl.ndarray((NR_G, TOPK), dtype=f32, buffer=nl.sbuf),
        w_i0=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_i1=nl.ndarray((NR_G, TOPK), dtype=i32, buffer=nl.sbuf),
        w_u16=nl.ndarray((NR_G, TOPK), dtype=u16, buffer=nl.sbuf),
        pos_sb=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        se_sb=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        real_row=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        og_mine=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        og_lg=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_f0=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f1=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f2=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_f3=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        o_i0=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_i1=nl.ndarray((NR_G, 1), dtype=i32, buffer=nl.sbuf),
        o_u16=nl.ndarray((NR_G, 1), dtype=u16, buffer=nl.sbuf),
        k_og_2=nl.ndarray((NR_G, 2), dtype=bf16, buffer=nl.sbuf),
        og_row=nl.ndarray((2, NR_G), dtype=bf16, buffer=nl.sbuf),
        row_v=nl.ndarray((NR_G, 1), dtype=f32, buffer=nl.sbuf),
        rv_flat=nl.ndarray((1, NR_G), dtype=f32, buffer=nl.sbuf),
        tile_v=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ov_t=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ov_g=nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf),
        ka1=nl.ndarray((PMAX, PREP_SORT_W), dtype=bf16, buffer=nl.sbuf),
        lg_tab=nl.ndarray((PMAX, GATHER_W), dtype=i32, buffer=nl.sbuf),
        cnt=nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf),
        ct_flat=nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf),
        uq=nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf),
        ui=nl.ndarray((1, GPG), dtype=i32, buffer=nl.sbuf),
        rt=nl.ndarray((PMAX, PMAX, REC_FIELDS), dtype=i32, buffer=nl.sbuf),
    )
    nisa.memset(dst=sh_b["lg_tab"], value=0, engine=vec)
    nisa.memset(dst=sh_b["rt"], value=0, engine=vec)
    nisa.memset(dst=sh_b["se_sb"], value=0, engine=vec)

    sel_gid_w = sel_gid.reshape((NW, Tw * TOPK))
    pos_w = positions.reshape((NW, Tw))
    w_cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    win_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    win_in = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    prow = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=w_cnt, value=0, engine=vec)
    nisa.memset(dst=win_sb, value=0, engine=vec)
    nisa.memset(dst=win_in, value=0, engine=vec)
    nisa.memset(dst=prow, value=0, engine=vec)

    def load_lbt_dyn(w_sb):
        for c in range(LB // CW):
            nisa.dma_copy(dst=lbt_c[c], src=lbt.ap(pattern=[[0, PMAX], [1, CW]], offset=c * CW,
                                                   scalar_offset=w_sb, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=sh_b["se_sb"], src=seq_end.ap(pattern=[[0, NR_G], [1, 1]], offset=0,
                                                        scalar_offset=w_sb, indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

    def run_group(t0, nq, r0, nr, sb, lg1_h, ov_acc, win_rd, win_wr):
        """K_PREP_V2's `run_group` on its window-loop path: inputs at window `win_rd`; records at window `win_wr`
        of rec (fallback mode) or at packet row `prow` (fast mode, R rows per tile), ucnt at window `win_wr`."""
        nck1, nck1_m, nck2 = sb["nck1"], sb["nck1_m"], sb["nck2"]
        lg_stride = sb["lg_stride"]
        k1, sort2_n, nc_write = sb["k1"], sb["sort2_n"], sb["nc_write"]
        lg_nch = (PPR * lg_stride) // GATHER_W
        lg1_h_2d = lg1_h.reshape((PMAX, lg_stride))

        # 1. Load <= 80 rows of sel_gid and positions
        nisa.memset(dst=sh_b["sg"], value=INVALID_GID, engine=vec)
        nisa.memset(dst=sh_b["pos_sb"], value=0, engine=vec)
        if nr > 0:
            nisa.dma_copy(dst=sh_b["sg"][0:nr, :],
                          src=sel_gid_w.ap(pattern=[[TOPK, nr], [1, TOPK]], offset=r0 * TOPK,
                                           scalar_offset=win_rd, indirect_dim=0),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=sh_b["pos_sb"][0:nr, :],
                          src=pos_w.ap(pattern=[[1, nr], [1, 1]], offset=r0,
                                       scalar_offset=win_rd, indirect_dim=0),
                          dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)

        nisa.tensor_scalar(dst=sh_b["o_f0"], data=rf_i, op0=nl.less, operand0=float(nr), engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f1"], src=sh_b["pos_sb"], engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f2"], src=sh_b["se_sb"], engine=vec)
        nisa.tensor_tensor(dst=sh_b["real_row"], data1=sh_b["o_f1"], data2=sh_b["o_f2"], op=nl.less, engine=vec)
        nisa.tensor_tensor(dst=sh_b["real_row"], data1=sh_b["real_row"], data2=sh_b["o_f0"], op=nl.multiply,
                           engine=vec)

        # Filter sel_gid to this shard's local groups lg in [0, NL)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["sg"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_f1"], data=sh_b["w_f0"], op0=nl.greater_equal, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i0"], data=sh_b["sg"], op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i1"], data=sh_b["w_i0"], op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["w_i1"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["is_mine"], data=sh_b["w_f0"], op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=sh_b["is_mine"], data1=sh_b["is_mine"], data2=sh_b["w_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["is_mine"], data=sh_b["is_mine"], op0=nl.multiply, operand0=sh_b["real_row"],
                           engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i1"], data=sh_b["w_i0"], op0=nl.right_shift, operand0=4,
                           op1=nl.left_shift, operand1=3, engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_i0"], data=sh_b["w_i0"], op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=sh_b["lg_sel"], data1=sh_b["w_i1"], data2=sh_b["w_i0"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=sh_b["w_f0"], src=sh_b["lg_sel"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["w_f1"], data=sh_b["w_f0"], op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=sh_b["is_mine"], data1=sh_b["is_mine"], data2=sh_b["w_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["lg_sel"], data=sh_b["lg_sel"], op0=nl.minimum, operand0=NL - 1, engine=vec)
        k_sel = _encode_lg_into(sh_b["lg_sel"], sh_b["is_mine"],
                                sh_b["w_f0"], sh_b["w_f1"], sh_b["w_f2"], sh_b["w_f3"], sh_b["w_i0"], sh_b["w_u16"])

        # Open group injection: og_gid = (pos + 1) >> 2 (split arith + bitwise per NKI ISA rule)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["pos_sb"], op0=nl.add, operand0=1, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=2, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.maximum, operand0=0, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i1"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=3,
                           op1=nl.bitwise_and, operand1=1, engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f0"], src=sh_b["o_i1"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["og_mine"], data=sh_b["o_f0"], op0=nl.equal, operand0=sh_f, engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_mine"], data1=sh_b["og_mine"], data2=sh_b["real_row"], op=nl.multiply,
                           engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i1"], data=sh_b["o_i0"], op0=nl.right_shift, operand0=4,
                           op1=nl.left_shift, operand1=3, engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_i0"], data=sh_b["o_i0"], op0=nl.bitwise_and, operand0=7, engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_lg"], data1=sh_b["o_i1"], data2=sh_b["o_i0"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_copy(dst=sh_b["o_f0"], src=sh_b["og_lg"], engine=vec)
        nisa.tensor_scalar(dst=sh_b["o_f1"], data=sh_b["o_f0"], op0=nl.less, operand0=float(NL), engine=vec)
        nisa.tensor_tensor(dst=sh_b["og_mine"], data1=sh_b["og_mine"], data2=sh_b["o_f1"], op=nl.multiply, engine=vec)
        nisa.tensor_scalar(dst=sh_b["og_lg"], data=sh_b["og_lg"], op0=nl.minimum, operand0=NL - 1, engine=vec)
        k_og_1 = _encode_lg_into(sh_b["og_lg"], sh_b["og_mine"],
                                 sh_b["o_f0"], sh_b["o_f1"], sh_b["o_f2"], sh_b["o_f3"], sh_b["o_i0"], sh_b["o_u16"])
        nisa.tensor_copy(dst=sh_b["k_og_2"][:, 0:1], src=k_og_1, engine=vec)
        nisa.tensor_copy(dst=sh_b["k_og_2"][:, 1:2], src=k_og_1, engine=vec)
        og_tp = nl.ndarray((2, NR_G), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=og_tp, data=sh_b["k_og_2"], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=sh_b["og_row"], src=og_tp, engine=vec)

        if ov_acc is not None:
            # Check Sort-1 capacity: per-tile total own-shard valid entries > k1 -> trigger exact fallback!
            nisa.tensor_reduce(dst=sh_b["row_v"], op=nl.add, data=sh_b["is_mine"], axis=1)
            nisa.tensor_tensor(dst=sh_b["row_v"], data1=sh_b["row_v"], data2=sh_b["og_mine"], op=nl.add, engine=vec)
            rv_ps = nl.ndarray((1, NR_G), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=rv_ps, data=sh_b["row_v"], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=sh_b["rv_flat"], src=rv_ps, engine=vec)
            nisa.tensor_reduce(dst=sh_b["tile_v"], op=nl.add, data=sh_b["rv_flat"].reshape((1, GPG, TR)), axis=2)
            nisa.tensor_scalar(dst=sh_b["ov_t"], data=sh_b["tile_v"], op0=nl.greater, operand0=float(k1), engine=vec)
            nisa.tensor_reduce(dst=sh_b["ov_g"], op=nl.maximum, data=sh_b["ov_t"], axis=1)
            nisa.tensor_tensor(dst=ov_acc, data1=ov_acc, data2=sh_b["ov_g"], op=nl.maximum, engine=vec)

        # Write k1_h and read reshaped alias k1_a strictly on q[0] -> zero cross-queue HBM alias hazard!
        for q_tile in range(GPG):
            nisa.dma_copy(
                dst=k1_h.ap(pattern=[[TOPK, TR], [1, TOPK]], offset=q_tile * PREP_SORT_N),
                src=k_sel[q_tile * TR:(q_tile + 1) * TR, 0:TOPK],
                dge_mode=hw, engine=q[0],
            )
            nisa.dma_copy(
                dst=k1_h.ap(pattern=[[TR, 1], [1, TR]], offset=q_tile * PREP_SORT_N + TR * TOPK),
                src=sh_b["og_row"][0:1, q_tile * TR:(q_tile + 1) * TR],
                dge_mode=hw, engine=q[0],
            )

        # 2. Sort 1: group duplicate local groups per tile (n=8192, k=k1, sorted=True)
        nisa.dma_copy(dst=sh_b["ka1"], src=k1_a, dge_mode=hw, engine=q[0])
        nisa.topk(val_dst=sb["tv1"], idx_dst=sb["ti1"], src=sh_b["ka1"], n=PREP_SORT_N, sorted=True)

        # Decode top-k1 into [0:nck1] of 64-aligned padded buffers (cols nck1..nck1_m-1 stay -1 / 0.0 / 0!)
        lg1_v = sb["lg1_pad"][:, 0:nck1]
        v1_v = sb["v1_m"][:, 0:nck1]
        rb1_v = sb["rb1_m"][:, 0:nck1]
        f0_v, f1_v, f2_v, f3_v = sb["f0"][:, 0:nck1], sb["f1"][:, 0:nck1], sb["f2"][:, 0:nck1], sb["f3"][:, 0:nck1]
        i0_v, i1_v = sb["i0"][:, 0:nck1], sb["i1"][:, 0:nck1]
        _decode_key_u16_into(sb["tv1"].view(u16)[:, 0:nck1], lg1_v, v1_v, i0_v, f0_v, f1_v, f2_v, f3_v)

        si1 = sb["ti1"].view(i32)[:, 0:nck1]
        nisa.tensor_scalar(dst=i0_v, data=si1, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                           operand1=PREP_SORT_W.bit_length() - 1, engine=vec)
        nisa.tensor_scalar(dst=i1_v, data=si1, op0=nl.right_shift, operand0=4, engine=vec)
        nisa.tensor_tensor(dst=i0_v, data1=i0_v, data2=i1_v, op=nl.bitwise_or, engine=vec)  # orig_c
        nisa.tensor_copy(dst=f0_v, src=i0_v, engine=vec)  # oc_f
        nisa.tensor_scalar(dst=f1_v, data=f0_v, op0=nl.greater_equal, operand0=float(TR * TOPK), engine=vec)  # is_og
        nisa.tensor_scalar(dst=f2_v, data=f1_v, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)  # not_og
        nisa.tensor_scalar(dst=i1_v, data=i0_v, op0=nl.right_shift, operand0=9, engine=vec)  # r_sel
        nisa.tensor_copy(dst=f3_v, src=i1_v, engine=vec)  # r_sel_f
        nisa.scalar_tensor_tensor(dst=f0_v, data=f0_v, op0=nl.subtract, operand0=float(TR * TOPK),
                                  op1=nl.multiply, operand1=f1_v)  # r_og_f
        nisa.tensor_tensor(dst=f3_v, data1=f3_v, data2=f2_v, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=f0_v, data1=f3_v, data2=f0_v, op=nl.add, engine=vec)  # r_f
        nisa.tensor_copy(dst=i0_v, src=f0_v, engine=vec)  # r_i
        nisa.tensor_scalar(dst=i0_v, data=i0_v, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=TR - 1,
                           engine=vec)
        nisa.tensor_tensor(dst=rb1_v, data1=sb["one_a"], data2=i0_v, op=nl.left_shift, engine=vec)
        nisa.tensor_copy(dst=f0_v, src=rb1_v, engine=vec)
        nisa.tensor_tensor(dst=f0_v, data1=f0_v, data2=v1_v, op=nl.multiply, engine=vec)
        nisa.tensor_copy(dst=rb1_v, src=f0_v, engine=vec)

        # Single 128-partition contiguous HWDGE DMA: lg1_pad [128, lg_stride] -> lg1_h_2d (ZERO partition slicing!)
        nisa.dma_copy(dst=lg1_h_2d, src=sb["lg1_pad"], dge_mode=hw, engine=q[0])

        # 3. 100% 64-aligned full-width in-SBUF 4-step doubling dedup via textbook bf16 nc_matmul shifts!
        is_head, wd_s = _sbuf_layout_a_dedup_into(sb["lg1_pad"][:, 0:nck1_m], sb["rb1_m"], sb["v1_m"],
                                                  nck1_m, sb, perm_m)

        if ov_acc is not None:
            # Sort-2 overflow check: exact unique count sum(is_head) > k2 -> trigger exact fallback!
            nisa.tensor_reduce(dst=sh_b["cnt"], op=nl.add, data=is_head, axis=1)
            ct_ov = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ct_ov, data=sh_b["cnt"], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=sh_b["ct_flat"], src=ct_ov, engine=vec)
            nisa.tensor_reduce(dst=sh_b["uq"], op=nl.add, data=sh_b["ct_flat"].reshape((1, GPG, PPR)), axis=2)
            nisa.tensor_scalar(dst=sh_b["ov_t"], data=sh_b["uq"], op0=nl.greater, operand0=float(sb["k2"]), engine=vec)
            nisa.tensor_reduce(dst=sh_b["ov_g"], op=nl.maximum, data=sh_b["ov_t"], axis=1)
            nisa.tensor_tensor(dst=ov_acc, data1=ov_acc, data2=sh_b["ov_g"], op=nl.maximum, engine=vec)

        nisa.tensor_copy(dst=sb["f0"], src=wd_s, engine=vec)
        nisa.tensor_tensor(dst=sb["f0"], data1=sb["f0"], data2=is_head, op=nl.multiply, engine=vec)
        nisa.tensor_copy(dst=sb["i0"], src=sb["f0"], engine=vec)  # wdi
        nisa.tensor_scalar(dst=sb["i1"], data=is_head, op0=nl.multiply, operand0=float(KEY0), engine=vec)  # kb2
        nisa.tensor_tensor(dst=sb["ku2"], data1=sb["i1"], data2=sb["i0"], op=nl.add, engine=vec)
        nisa.memset(dst=sb["ka2"], value=0.0, engine=vec)
        nisa.tensor_copy(dst=sb["ka2"][:, 0:nck1_m], src=sb["ku2"].view(bf16), engine=vec)

        # 4. Sort 2 directly from SBUF ka2: compact unique groups -> 0 .. ucnt - 1 sorted by word descending
        nisa.topk(val_dst=sb["tv2"], idx_dst=sb["ti2"], src=sb["ka2"], n=sort2_n, sorted=True)

        nisa.tensor_copy(dst=sb["s2_i0"], src=sb["tv2"].view(u16)[:, 0:nck2], engine=vec)  # vb2
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i0"], engine=vec)  # v2_f
        nisa.tensor_scalar(dst=sb["val2"], data=sb["s2_f0"], op0=nl.greater, operand0=0.0, engine=vec)
        nisa.scalar_tensor_tensor(dst=sb["s2_f1"], data=sb["s2_f0"], op0=nl.subtract, operand0=float(KEY0),
                                  op1=nl.multiply, operand1=sb["val2"])
        nisa.tensor_copy(dst=sb["word2"], src=sb["s2_f1"], engine=vec)

        # Decode Layout-A (p = si2 & 15, c = si2 >> 4) -> flat lg1_h index p * lg_stride + c!
        # Fast path (lg_stride=256): pure bitwise `(p << 8) | c`; fallback (384): exact fp32 `p * 384.0 + c` -> i32!
        si2 = sb["ti2"].view(i32)[:, 0:nck2]
        nisa.tensor_scalar(dst=sb["s2_i0"], data=si2, op0=nl.bitwise_and, operand0=PPR - 1, engine=vec)  # s_strip
        nisa.tensor_scalar(dst=sb["s2_i1"], data=si2, op0=nl.right_shift, operand0=4, engine=vec)        # c_strip
        if (lg_stride & (lg_stride - 1)) == 0:
            nisa.scalar_tensor_tensor(dst=sb["pos2"], data=sb["s2_i0"], op0=nl.left_shift,
                                      operand0=lg_stride.bit_length() - 1, op1=nl.bitwise_or, operand1=sb["s2_i1"])
        else:
            nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i0"], engine=vec)
            nisa.tensor_copy(dst=sb["s2_f1"], src=sb["s2_i1"], engine=vec)
            nisa.scalar_tensor_tensor(dst=sb["s2_f0"], data=sb["s2_f0"], op0=nl.multiply, operand0=float(lg_stride),
                                      op1=nl.add, operand1=sb["s2_f1"])
            nisa.tensor_copy(dst=sb["pos2"], src=sb["s2_f0"], engine=vec)
        nisa.tensor_scalar(dst=sb["pos2"], data=sb["pos2"], op0=nl.minimum, operand0=PPR * lg_stride - 1, engine=vec)

        # 5. Layout-A (128, nck2) lg_u gather (2 B01-safe chunks on fast path, 3 on fallback, serialized on q[0]!)
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["pos2"], op0=nl.bitwise_and, operand0=GATHER_W - 1, engine=vec)
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["pos2"], op0=nl.right_shift,
                           operand0=GATHER_W.bit_length() - 1, engine=vec)
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # pos_ch_f

        for ch in range(lg_nch):
            for q_t in range(GPG):
                nisa.dma_copy(dst=sh_b["lg_tab"][q_t * PPR:(q_t + 1) * PPR, :],
                              src=lg1_h.ap(pattern=[[0, PPR], [1, GATHER_W]],
                                           offset=q_t * (PPR * lg_stride) + ch * GATHER_W),
                              dge_mode=hw, engine=q[0])
            nisa.tensor_scalar(dst=sh_b["lg_tab"], data=sh_b["lg_tab"], op0=nl.maximum, operand0=0, engine=vec)
            nisa.nc_n_gather(dst=sb["s2_i2"], data=sh_b["lg_tab"], indices=sb["s2_i0"].view(u32))  # gt_lg
            nisa.tensor_scalar(dst=sb["s2_i3"], data=sb["s2_f0"], op0=nl.equal, operand0=float(ch),
                               op1=nl.multiply, operand1=-1.0, engine=vec)  # mk_lg
            if ch == 0:
                nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
            else:
                nisa.tensor_tensor(dst=sb["s2_i2"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["lg_u"], data2=sb["s2_i2"], op=nl.bitwise_or, engine=vec)

        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["val2"], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.tensor_tensor(dst=sb["lg_u"], data1=sb["lg_u"], data2=sb["s2_i0"], op=nl.bitwise_and, engine=vec)
        nisa.tensor_scalar(dst=sb["lg_u"], data=sb["lg_u"], op0=nl.minimum, operand0=NL - 1, engine=vec)

        # B01/B02-safe chunked lbt lookup right on Layout-A (128, nck2)
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["lg_u"], op0=nl.right_shift, operand0=3, engine=vec)  # hi
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["s2_i1"], op0=nl.bitwise_and, operand0=CW - 1, engine=vec)  # lo_b
        nisa.tensor_scalar(dst=sb["s2_i1"], data=sb["s2_i1"], op0=nl.right_shift, operand0=CW.bit_length() - 1,
                           engine=vec)  # ch_b
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # ch_bf
        for lc, tb in enumerate(lbt_c):
            nisa.nc_n_gather(dst=sb["s2_i2"], data=tb, indices=sb["s2_i0"].view(u32))  # gt_b
            nisa.tensor_scalar(dst=sb["s2_i3"], data=sb["s2_f0"], op0=nl.equal, operand0=float(lc),
                               op1=nl.multiply, operand1=-1.0, engine=vec)  # mk_b
            if lc == 0:
                nisa.tensor_tensor(dst=sb["blk"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
            else:
                nisa.tensor_tensor(dst=sb["s2_i2"], data1=sb["s2_i2"], data2=sb["s2_i3"], op=nl.bitwise_and, engine=vec)
                nisa.tensor_tensor(dst=sb["blk"], data1=sb["blk"], data2=sb["s2_i2"], op=nl.bitwise_or, engine=vec)
        nisa.tensor_scalar(dst=sb["s2_i0"], data=sb["lg_u"], op0=nl.bitwise_and, operand0=7, engine=vec)  # g7
        nisa.scalar_tensor_tensor(dst=sb["s2_i1"], data=sb["blk"], op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                  operand1=sb["s2_i0"])  # rowv

        # 6. Emit val2-based ucnt (exact match with rec!) and 3-field slot-major rec [NTP * RT, 3 * 128]: (row, lg, word)
        nisa.memset(dst=sb["rf"][:, 0, :], value=float(PADROW), engine=vec)
        nisa.memset(dst=sb["rf"][:, 1, :], value=0.0, engine=vec)
        nisa.memset(dst=sb["rf"][:, 2, :], value=0.0, engine=vec)
        nisa.tensor_copy(dst=sb["s2_f0"], src=sb["s2_i1"], engine=vec)  # rowf
        nisa.scalar_tensor_tensor(dst=sb["s2_f0"], data=sb["s2_f0"], op0=nl.subtract, operand0=float(PADROW),
                                  op1=nl.multiply, operand1=sb["val2"])
        nisa.tensor_scalar(dst=sb["rf"][:, 0, 0:nck2], data=sb["s2_f0"], op0=nl.add, operand0=float(PADROW), engine=vec)
        nisa.tensor_copy(dst=sb["rf"][:, 1, 0:nck2], src=sb["lg_u"], engine=vec)
        nisa.tensor_copy(dst=sb["rf"][:, 2, 0:nck2], src=sb["word2"], engine=vec)

        nisa.tensor_reduce(dst=sh_b["cnt"], op=nl.add, data=sb["val2"], axis=1)
        ct_ps = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ct_ps, data=sh_b["cnt"], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=sh_b["ct_flat"], src=ct_ps, engine=vec)
        nisa.tensor_reduce(dst=sh_b["uq"], op=nl.add, data=sh_b["ct_flat"].reshape((1, GPG, PPR)), axis=2)
        nisa.tensor_copy(dst=sh_b["ui"], src=sh_b["uq"], engine=vec)
        nisa.dma_copy(dst=ucnt_w.ap(pattern=[[nq, 1], [1, nq]], offset=t0, scalar_offset=win_wr, indirect_dim=0),
                      src=sh_b["ui"][0:1, 0:nq], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

        # Slot-major records: the fast pass writes nc_write = 128 snake cols (R = 16 rows), the fallback full NC
        for b_c in range((nc_write + PMAX - 1) // PMAX):
            c0 = b_c * PMAX
            cb = min(PMAX, nc_write - c0)
            for f in range(REC_FIELDS):
                tp = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:cb, :], data=sb["rf"][:, f, c0:c0 + cb], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=sh_b["rt"][0:cb, :, f], src=tp[0:cb, :], engine=vec)
            src_rt = sh_b["rt"].ap(pattern=[[REC_FIELDS * PMAX, cb], [PPR * REC_FIELDS, nq], [1, PPR * REC_FIELDS]],
                                   offset=0)
            if fb:
                nisa.dma_copy(dst=rec_w.ap(pattern=[[PPR * REC_FIELDS, cb], [RT * REC_FIELDS * PMAX, nq],
                                                    [1, PPR * REC_FIELDS]],
                                           offset=t0 * RT * REC_FIELDS * PMAX + c0 * PPR * REC_FIELDS,
                                           scalar_offset=win_wr, indirect_dim=0),
                              src=src_rt, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            else:
                nisa.dma_copy(dst=pkt.ap(pattern=[[PPR * REC_FIELDS, cb], [R * REC_FIELDS * PMAX, nq],
                                                  [1, PPR * REC_FIELDS]],
                                         offset=t0 * R * REC_FIELDS * PMAX + c0 * PPR * REC_FIELDS,
                                         scalar_offset=prow, indirect_dim=0),
                              src=src_rt, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

    # ---- Overflow tracking (K_PREP_V2's window-loop state)
    ov_local = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ov_local, value=0.0, engine=vec)
    ov_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=ov_i, value=0, engine=vec)
    ov_reg = nisa.register_alloc()
    ov_grp_h = nl.ndarray((nw_p, n_grp), dtype=f32, buffer=nl.private_hbm)
    ov_grp_flat = ov_grp_h.reshape((1, ov_tot))
    ov_grp_sync_h = nl.ndarray((nw_p, n_grp), dtype=f32, buffer=nl.private_hbm)
    ov_grp_sync_flat = ov_grp_sync_h.reshape((1, ov_tot))
    ov_win_row = nl.ndarray((1, n_grp), dtype=f32, buffer=nl.sbuf)
    ov_grp_tmp = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    ov_grp_pad = nl.ndarray((1, ov_w), dtype=f32, buffer=nl.sbuf)
    ov_w_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    ov_g_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    ov_w_reg = nisa.register_alloc()
    ov_g_reg = nisa.register_alloc()
    mask_i = nl.ndarray((1, ov_w), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=ov_win_row, value=0.0, engine=vec)
    nisa.memset(dst=ov_grp_tmp, value=0.0, engine=vec)
    nisa.memset(dst=ov_grp_pad, value=0.0, engine=vec)
    nisa.memset(dst=ov_w_i, value=0, engine=vec)
    nisa.memset(dst=ov_g_i, value=0, engine=vec)
    nisa.memset(dst=mask_i, value=0, engine=vec)
    nisa.dma_copy(dst=ov_grp_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                  oob_mode=nisa.oob_mode.error)
    nisa.dma_copy(dst=ov_grp_sync_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                  oob_mode=nisa.oob_mode.error)

    if not fb:
        # ---- Fast pass over half h's windows (K_PREP_V2's fast window loop; input window = h W/2 + local window)
        h_sb = _scalar_i32_from_hbm(h_t)
        hoff = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hoff, data=h_sb, op0=nl.multiply, operand0=NWh, engine=vec)
        fast_b = _alloc_prep_stage_bufs(K1_FAST_V2, NCK1_FAST_V2, LG1_FAST_STRIDE_V2, SORT2_W_FAST_V2, K2_FAST,
                                        NCK2_FAST)

        def fast_win_body(_):
            nisa.tensor_scalar(dst=win_sb, data=w_cnt, op0=nl.multiply, operand0=nprog, op1=nl.add, operand1=pid,
                               engine=vec)
            nisa.tensor_tensor(dst=win_in, data1=win_sb, data2=hoff, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=prow, data=win_sb, op0=nl.multiply, operand0=NTw_p * R, engine=vec)
            load_lbt_dyn(win_in)
            nisa.memset(dst=ov_win_row, value=0.0, engine=vec)
            for g_idx, jj in enumerate(range(0, NTw_p, GPG)):
                nq_j = min(GPG, NTw_p - jj)
                nr_j = min(GPG * TR, max(0, Tw - jj * TR))
                nisa.memset(dst=ov_grp_tmp, value=0.0, engine=vec)
                run_group(jj, nq_j, jj * TR, nr_j, fast_b, lg1_h, ov_grp_tmp, win_in, win_sb)
                nisa.tensor_copy(dst=ov_win_row[:, g_idx:g_idx + 1], src=ov_grp_tmp, engine=vec)
            nisa.dma_copy(
                dst=ov_grp_h.ap(pattern=[[n_grp, 1], [1, n_grp]], offset=0, scalar_offset=w_cnt, indirect_dim=0),
                src=ov_win_row, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error,
            )
            nisa.tensor_scalar(dst=w_cnt, data=w_cnt, op0=nl.add, operand0=1, engine=vec)

        nl.fori_loop(0, nw_p, fast_win_body)

        # ---- K_PREP_V2's LNC2-synchronized per-(window pair, group) 0/1 overflow mask -> the packet's last row
        nisa.memset(dst=ov_grp_pad, value=0.0, engine=vec)
        nisa.dma_copy(dst=ov_grp_pad[:, 0:ov_tot], src=ov_grp_flat, dge_mode=hw, engine=q[0],
                      oob_mode=nisa.oob_mode.error)
        if nprog > 1:
            ov_grp_other = nl.ndarray((1, ov_w), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=ov_grp_pad, dst=ov_grp_other, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            nisa.tensor_tensor(dst=ov_grp_pad, data1=ov_grp_pad, data2=ov_grp_other, op=nl.maximum, engine=vec)
        nisa.tensor_copy(dst=mask_i, src=ov_grp_pad, engine=vec)
        if pid == 0:
            nisa.dma_copy(dst=pkt.ap(pattern=[[ov_tot, 1], [1, ov_tot]], offset=(PROWS - 1) * REC_FIELDS * PMAX),
                          src=mask_i[0:1, 0:ov_tot], dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        # this program's windows' ucnt -> the packet's ucnt rows (same queue as the ucnt writes)
        uc_sb = nl.ndarray((1, NTw_p), dtype=i32, buffer=nl.sbuf)
        for k in range(nw_p):
            w = k * nprog + pid
            nisa.dma_copy(dst=uc_sb, src=ucnt.ap(pattern=[[NTw_p, 1], [1, NTw_p]], offset=w * NTw_p),
                          dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=pkt.ap(pattern=[[NTw_p, 1], [1, NTw_p]],
                                     offset=NTPh * R * REC_FIELDS * PMAX + w * NTw_p),
                          src=uc_sb, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        if nprog > 1:
            nisa.core_barrier(data=pkt, cores=(0, 1))
        return pkt

    # ---- Fallback mode. 1. The two halves' synced masks, in window-pair order (half h's rows = pairs of windows
    #      h W/2 ..), as K_PREP_V2's `ov_grp_sync` (identical on both programs: B08). Read first, so they do not queue
    #      behind the packet copies on q[0].
    pkt_s = pkt_g.reshape((NS, PROWS * REC_FIELDS * PMAX))
    slot_sb = [_scalar_i32_from_hbm(slots[hh:hh + 1, :]) for hh in range(2)]
    for hh in range(2):
        nisa.dma_copy(dst=mask_i[0:1, hh * ov_tot_h:(hh + 1) * ov_tot_h],
                      src=pkt_s.ap(pattern=[[ov_tot_h, 1], [1, ov_tot_h]], offset=(PROWS - 1) * REC_FIELDS * PMAX,
                                   scalar_offset=slot_sb[hh], indirect_dim=0),
                      dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
    nisa.tensor_copy(dst=ov_grp_pad, src=mask_i, engine=vec)
    nisa.dma_copy(dst=ov_grp_sync_flat, src=ov_grp_pad[:, 0:ov_tot], dge_mode=hw, engine=q[0],
                  oob_mode=nisa.oob_mode.error)
    nisa.tensor_reduce(dst=ov_local, op=nl.maximum, data=ov_grp_pad, axis=1)
    nisa.tensor_copy(dst=ov_i, src=ov_local, engine=vec)
    nisa.register_load(dst=ov_reg, src=ov_i)

    # 2. This program's windows (the fallback loop's: w = k nprog + pid): every tile's fast-path rows [0, R) and ucnt
    #    from its half's packet (slot `slots[w // (W/2)]`), staged through two alternating SBUF buffers (reads on
    #    q[1], so one buffer's read overlaps the other's write). Every write to rec / ucnt is on q[0], before the
    #    fallback writes that overwrite flagged groups' tiles (K_PREP_V2's own fast-then-fallback order, one queue).
    RH = R // 2 if R % 2 == 0 else R  # rows per staging copy (12 KB/partition at R = 16)
    stage = [nl.ndarray((NTw_p, RH * REC_FIELDS * PMAX), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    uc_st = nl.ndarray((1, NTw_p), dtype=i32, buffer=nl.sbuf)
    n_cp = 0
    for k in range(nw_p):
        w = k * nprog + pid
        hh, wl = w // NWh, w % NWh
        for r0_c in range(0, R, RH):
            st = stage[n_cp % 2]
            n_cp += 1
            nisa.dma_copy(dst=st,
                          src=pkt_s.ap(pattern=[[R * REC_FIELDS * PMAX, NTw_p], [1, RH * REC_FIELDS * PMAX]],
                                       offset=(wl * NTw_p * R + r0_c) * REC_FIELDS * PMAX,
                                       scalar_offset=slot_sb[hh], indirect_dim=0),
                          dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
            nisa.dma_copy(dst=rec.ap(pattern=[[RT * REC_FIELDS * PMAX, NTw_p], [1, RH * REC_FIELDS * PMAX]],
                                     offset=(w * NTw_p * RT + r0_c) * REC_FIELDS * PMAX),
                          src=st, dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=uc_st, src=pkt_s.ap(pattern=[[NTw_p, 1], [1, NTw_p]],
                                              offset=NTPh * R * REC_FIELDS * PMAX + wl * NTw_p,
                                              scalar_offset=slot_sb[hh], indirect_dim=0),
                      dge_mode=hw, engine=q[1], oob_mode=nisa.oob_mode.error)
        nisa.dma_copy(dst=ucnt.ap(pattern=[[NTw_p, 1], [1, NTw_p]], offset=w * NTw_p), src=uc_st,
                      dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error)

    # 3. K_PREP_V2's exact fallback (its loop, verbatim but for run_group's window arguments)
    full_b = _alloc_prep_stage_bufs(KMAX_V2, NCK1_FULL_MAT_V2, LG1_FULL_STRIDE_V2, PREP_SORT_W, K_OUT, NC)

    def fb_win_body(_):
        nisa.tensor_scalar(dst=win_sb, data=w_cnt, op0=nl.multiply, operand0=nprog, op1=nl.add, operand1=pid,
                           engine=vec)
        nisa.dma_copy(
            dst=ov_win_row,
            src=ov_grp_sync_h.ap(pattern=[[n_grp, 1], [1, n_grp]], offset=0,
                                 scalar_offset=w_cnt, indirect_dim=0),
            dge_mode=hw, engine=q[0], oob_mode=nisa.oob_mode.error,
        )
        if n_grp > 1:
            nisa.tensor_reduce(dst=ov_grp_tmp, op=nl.maximum, data=ov_win_row, axis=1)
        else:
            nisa.tensor_copy(dst=ov_grp_tmp, src=ov_win_row, engine=vec)
        nisa.tensor_copy(dst=ov_w_i, src=ov_grp_tmp, engine=vec)
        nisa.register_load(dst=ov_w_reg, src=ov_w_i)

        def fb_load_lbt(_):
            load_lbt_dyn(win_sb)

        nl.fori_loop(0, ov_w_reg, fb_load_lbt)
        for g_idx, jj in enumerate(range(0, NTw_p, GPG)):
            nq_j = min(GPG, NTw_p - jj)
            nr_j = min(GPG * TR, max(0, Tw - jj * TR))
            nisa.tensor_copy(dst=ov_g_i, src=ov_win_row[:, g_idx:g_idx + 1], engine=vec)
            nisa.register_load(dst=ov_g_reg, src=ov_g_i)

            def fb_run_grp(_, jj_c=jj, nq_c=nq_j, nr_c=nr_j):
                run_group(jj_c, nq_c, jj_c * TR, nr_c, full_b, lg1_h, None, win_sb, win_sb)

            nl.fori_loop(0, ov_g_reg, fb_run_grp)
        nisa.tensor_scalar(dst=w_cnt, data=w_cnt, op0=nl.add, operand0=1, engine=vec)

    def fallback_full_prep(_):
        nisa.memset(dst=w_cnt, value=0, engine=vec)
        nl.fori_loop(0, nw_p, fb_win_body)

    nl.fori_loop(0, ov_reg, fallback_full_prep)

    if nprog > 1:
        nisa.core_barrier(data=rec, cores=(0, 1))
        nisa.core_barrier(data=ucnt, cores=(0, 1))
    return rec, ucnt
