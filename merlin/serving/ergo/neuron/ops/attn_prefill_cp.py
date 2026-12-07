"""Context-parallel prefill attention for Ergo's global layers (the AgentX pattern: a few k new tokens on a 100k+
cached prefix), per rank of a CP group of c ranks holding a sequence's global pages round robin (page j on rank j % c).

Every rank of the group attends the chunk's queries (all 8 Q heads of the KV group; the engine all-gathers them from
the chunk's owner group) over **its own pages only**: its fully visible prefix pages (global page index < a / PAGE) and
its pages of the chunk itself (causal, positions mapped back to global by nkilib's round-robin KV-parallel mode). It
returns the rank's normalised partial output with its softmax statistics; `merge` combines the c partials exactly.
The chunk's K/V must already be written to its pages on their owner ranks (kv_write with slots -1 elsewhere).

`prefill_cp_partial_kernel(q [tq, Tq, D] bf16 (unscaled; Tq multiple of 128, row 0 at global position a, a multiple of
PAGE), K/V pools as [P, 1, PAGE, D] views, local_table [1, n] int32 (this rank's pages in global order: the visible
prefix pages, then the chunk's and beyond; pad with a valid page), prior_tokens [1, 1] = 128 * n_vis (this rank's
visible prefix pages), q_offset [1, 1] = a, rank [1, 1] = r, c)` -> (out [tq, Tq, D] bf16, neg_max [tq, Tq] fp32,
sum_recip [tq, Tq] fp32). Built on nkilib attention_segmented_cte in KV-parallel APC mode (as
attention_kv_parallel_segmented_cte drives it with a dynamic prefix); Q heads are split over the LNC2 programs.
"""

from __future__ import annotations

from . import attn_ref as R

PRIOR_SEG = 2048


def prefill_cp_partial_kernel(q, k_cache, v_cache, local_table, prior_tokens, q_offset, rank, c: int,
                              prior_seg: int = PRIOR_SEG):
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    from ._nkl import nkl

    seg = nkl("core.attention.attention_segmented_cte").attention_segmented_cte
    tq, Tq, D = q.shape
    _, n_prg, prg = get_verified_program_sharding_info("prefill_cp", (0, 1), 2)
    hp = tq // n_prg if tq % n_prg == 0 else tq
    h0 = prg * hp if hp < tq else 0
    out = nl.ndarray((tq, Tq, D), dtype=q.dtype, buffer=nl.shared_hbm)
    neg_max = nl.ndarray((tq, Tq), dtype=nl.float32, buffer=nl.shared_hbm)
    sum_recip = nl.ndarray((tq, Tq), dtype=nl.float32, buffer=nl.shared_hbm)
    if hp == tq and prg > 0:  # tq odd (1): program 0 does it all
        return out, neg_max, sum_recip
    qh = nl.ndarray((hp, Tq, D), dtype=q.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=qh, src=q[nl.ds(h0, hp), :, :])
    o, nm, sr = seg(qh, k_cache, v_cache, local_table, prior_tokens, block_size=R.PAGE, prior_seg_size=prior_seg,
                    scale=R.SCALE, tp_q=True, tp_out=False, num_q_heads=hp, kvp_q_offset=q_offset,
                    kvp_rank_id=rank, kvp_group_size=c, kvp_cp_offset_int=0, kvp_seg_block_offset_int=0,
                    kvp_prior_load_blocks=0, kvp_prior_fully_visible=True)
    nisa.dma_copy(dst=out[nl.ds(h0, hp), :, :], src=o.reshape((hp, Tq, D)))
    nisa.dma_copy(dst=neg_max[nl.ds(h0, hp), :], src=nm.reshape((hp, Tq)))
    nisa.dma_copy(dst=sum_recip[nl.ds(h0, hp), :], src=sr.reshape((hp, Tq)))
    return out, neg_max, sum_recip


def merge(parts):
    """parts: [(out [tq, T, D], neg_max [tq, T], sum_recip [tq, T])] per rank -> [tq, T, D] fp32."""
    import torch

    o = torch.stack([p[0].float() for p in parts])
    nm = torch.stack([p[1].float() for p in parts])
    sr = torch.stack([p[2].float() for p in parts])
    g = nm.min(0).values
    fac = torch.exp(g - nm) / sr
    fac = fac / fac.sum(0)
    return (fac[..., None] * o).sum(0)


def rank_args(table, a: int, Tq: int, rank: int, c: int, extra: int = 32):
    """Positional table of the sequence (all pages up to the chunk end) -> (local_table [1, n], prior_tokens,
    q_offset, rank) for this rank. a = page-aligned global position of query row 0."""
    import torch

    loc = table[rank::c]
    n_vis = len(range(rank, a // R.PAGE, c))
    n = n_vis + Tq // R.PAGE + extra
    lt = torch.full((n,), int(table[0]), dtype=torch.int32)
    k = min(n, len(loc))
    lt[:k] = loc[:k]
    return (lt.reshape(1, -1), torch.tensor([[n_vis * R.PAGE]], dtype=torch.int32),
            torch.tensor([[a]], dtype=torch.int32), torch.tensor([[rank]], dtype=torch.int32))


# ----------------------------------------------------------------------------------------------- flat form (v2)
#
# The KV-parallel path above runs ~1.4x slower per key than nkilib's plain kernels (j81: identical at c = 1). v2
# avoids it: on a rank, the keys it holds (its prefix pages + its pages of the chunk, in global order) gathered into one
# contiguous K / V [L, D] (kv_pages.page_gather_kernel; L = local slots, a bucket) are a list in which the keys visible
# to the query at global position p form a *prefix* of length n_local(p) (all of its pages before p's page, plus the
# part of p's page up to p if it holds it). So plain attention_cte with causal_mask=False and per-query bounds
# [0, n_local(a + i)) is exact; it returns the unnormalised output with its softmax statistics for the LSE merge.


def prefill_cp_flat_kernel(q, k, v, bound_min, bound_max):
    """q [tq, Tq, D] bf16 (pre-scaled by 1/sqrt(D): the bounded-range path requires scale 1), k / v [1, L, D] bf16 (the rank's local keys in global order, L multiple of 512),
    bound_min / bound_max [tq, Tq, 1] fp32 (0 / n_local(position of row i)).
    Returns (o_unnormalised [tq, Tq, D], neg_max [tq, 128, Tq/128], sum [tq, 128, Tq/128]) (nkilib attention_cte with
    cache_softmax + skip_output_normalization)."""
    from ._nkl import nkl

    cte = nkl("core.attention.attention_cte").attention_cte
    return cte(q, k, v, scale=1.0, causal_mask=False, tp_q=True, tp_k=True, tp_out=False, cache_softmax=True,
               skip_output_normalization=True, bound_min=bound_min, bound_max=bound_max)


def flat_rank_args(table, a: int, Tq: int, tq: int, rank: int, c: int, L: int | None = None):
    """-> (local_pages [n] int32 (this rank's pages up to the chunk end, padded to L/PAGE with the first page),
    bound_min, bound_max [tq, Tq, 1] fp32, L)."""
    import torch

    from . import attn_cp as CP

    end_page = -(-(a + Tq) // R.PAGE)
    loc = table[rank:end_page:c]
    n = len(loc)
    if L is None:
        L = max(512, -(-n * R.PAGE // 512) * 512)
    pages = torch.full((L // R.PAGE,), int(table[0]), dtype=torch.int32)
    pages[:n] = loc
    pos = torch.arange(a, a + Tq)
    nl_ = CP.n_local(pos, rank, c).float()
    bmax = nl_.reshape(1, Tq, 1).expand(tq, Tq, 1).contiguous()
    return pages, torch.zeros(tq, Tq, 1), bmax, L


def merge_flat(parts, Tq):
    """parts: [(o_un [tq, Tq, D], neg_max [tq, 128, G], sum [tq, 128, G])] -> [tq, Tq, D] fp32 (row = g * 128 + p)."""
    import torch

    o = torch.stack([p[0].float() for p in parts])
    tq = o.shape[1]
    nm = torch.stack([p[1].float().permute(0, 2, 1).reshape(tq, -1)[:, :Tq] for p in parts])
    ss = torch.stack([p[2].float().permute(0, 2, 1).reshape(tq, -1)[:, :Tq] for p in parts])
    m = -nm
    M = m.max(0).values
    w = torch.exp(m - M) * (ss > 0)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    num = (w[..., None] * o).sum(0)
    den = (w * ss).sum(0)
    return num / den[..., None]


# ------------------------------------------------------------------------------------ fused FP8 paged flat form (v3)
#
# For FP8 global KV (FLAT_DQ), fusing the paged FP8 E4M3 gather + per-token scale dequant directly into SBUF KV tiles
# passed to nkilib `_attention_cte` eliminates the 16 MiB BF16 HBM staging write + read per chunk (page_gather_dq ->
# attention_cte). Key design choices:
#   - LNC2 K-section sharding (when C % 8 == 0): each LNC2 program reads only C/2 FP8 pages from HBM and reuses its
#     SBUF KV across ALL h query heads (no redundant per-head K/V reloads from HBM).
#   - Flatten Q heads into seqlen_q ([h, Tq, D] -> [1, h * Tq, D]): because all h heads share the same SBUF K/V tiles
#     and causal_mask=False, `_attention_cte` runs ONE continuous 3-stage software-pipelined loop across all h*G Q
#     groups (even at Tq=128 where per-head calls have 1 group and zero pipelining).
#   - Batched vector_offset DMA + nc_transpose for K/V per-token scales, 16-deep contiguous FP8 ring buffers with
#     alternating sync/scalar HWDGE engines, and contiguous (G, 128) bound_max/bound_min layout.
#   - `_attention_cte` writes each section directly into shared_hbm[out_slot] (bf16); caller combines all N partials
#     in one lse_combine pass (and fuses directly into cp_pre_chunk_body's running (O, M, L) combine).

_FP8_K_TILE_SZ = 512
_FP8_SEC_PAGES = 64  # 64 pages = 8,192 keys per SBUF section (32 KiB/partition for K+V)
_FP8_RING = 16


def _load_fp8_section_to_sbuf(
    Kp, Vp, K_scales, V_scales, pages_col_hbm,
    p0: int, np_sec: int,
    k_cache_sbuf, v_cache_sbuf,
    allocator,
):
    """Gather and dequantize `np_sec` FP8 pages starting at `p0` directly into `k_cache_sbuf` / `v_cache_sbuf`."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import PSUM_BANK_SIZE

    PG = R.PAGE
    bf16, f32, fp8, i32 = nl.bfloat16, nl.float32, nl.float8_e4m3, pages_col_hbm.dtype
    n_k_tiles = np_sec // 4

    # 1. Load section page ids as (np_sec, 1) [vector_offset] and (1, np_sec) [scalar_offset]
    pg_col = allocator.alloc_sbuf_tensor((np_sec, 1), dtype=i32, align_to=4)
    nisa.dma_copy(dst=pg_col, src=pages_col_hbm[nl.ds(p0, np_sec), :])
    pg_row = allocator.alloc_sbuf_tensor((1, np_sec), dtype=i32, align_to=4)
    nisa.dma_copy(dst=pg_row, src=pages_col_hbm.ap(pattern=[[1, 1], [1, np_sec]], offset=p0))

    # 2. Batch-gather K_scales / V_scales in two vector_offset DMAs -> transpose to (128, np_sec)
    ks_raw = allocator.alloc_sbuf_tensor((np_sec, PG), dtype=f32, align_to=4)
    vs_raw = allocator.alloc_sbuf_tensor((np_sec, PG), dtype=f32, align_to=4)
    nisa.memset(ks_raw, value=0.0)
    nisa.memset(vs_raw, value=0.0)
    nisa.dma_copy(
        dst=ks_raw,
        src=K_scales.ap(pattern=[[PG, np_sec], [1, PG]], offset=0, vector_offset=pg_col, indirect_dim=0),
        oob_mode=oob_mode.skip,
    )
    nisa.dma_copy(
        dst=vs_raw,
        src=V_scales.ap(pattern=[[PG, np_sec], [1, PG]], offset=0, vector_offset=pg_col, indirect_dim=0),
        oob_mode=oob_mode.skip,
    )
    ks_t_ps = nl.ndarray((PG, np_sec), dtype=f32, buffer=nl.psum, address=(0, 1 * PSUM_BANK_SIZE))
    vs_t_ps = nl.ndarray((PG, np_sec), dtype=f32, buffer=nl.psum, address=(0, 2 * PSUM_BANK_SIZE))
    nisa.nc_transpose(dst=ks_t_ps, data=ks_raw)
    nisa.nc_transpose(dst=vs_t_ps, data=vs_raw)
    ks_t = allocator.alloc_sbuf_tensor((PG, np_sec), dtype=f32, align_to=4)
    vs_t = allocator.alloc_sbuf_tensor((PG, np_sec), dtype=f32, align_to=4)
    nisa.tensor_copy(dst=ks_t, src=ks_t_ps, engine=nisa.engine.scalar)
    nisa.tensor_copy(dst=vs_t, src=vs_t_ps, engine=nisa.engine.scalar)

    # 3. 16-deep contiguous (128, 128) FP8 ring buffers: zeroed once so -1 pad pages (oob_mode.skip) multiply by 0.0
    ring = min(_FP8_RING, np_sec)
    k_fp8_ring = [allocator.alloc_sbuf_tensor((PG, PG), dtype=fp8, align_to=32) for _ in range(ring)]
    v_fp8_ring = [allocator.alloc_sbuf_tensor((PG, PG), dtype=fp8, align_to=32) for _ in range(ring)]
    for r in range(ring):
        nisa.memset(k_fp8_ring[r], value=0.0)
        nisa.memset(v_fp8_ring[r], value=0.0)
    k_bf_ring = [allocator.alloc_sbuf_tensor((PG, PG), dtype=bf16, align_to=32) for _ in range(8)]
    kT_ps_ring = [
        nl.ndarray((PG, _FP8_K_TILE_SZ), dtype=bf16, buffer=nl.psum, address=(0, (b % 4) * PSUM_BANK_SIZE))
        for b in range(4)
    ]

    prefetch = min(8, np_sec)
    for local_pg in range(prefetch):
        slot = local_pg % ring
        p_off = pg_row.ap(pattern=[[np_sec, 1], [1, 1]], offset=local_pg)
        eng_k = nisa.engine.sync if (local_pg % 2 == 0) else nisa.engine.scalar
        eng_v = nisa.engine.scalar if (local_pg % 2 == 0) else nisa.engine.sync
        nisa.dma_copy(
            dst=k_fp8_ring[slot],
            src=Kp.ap(pattern=[[PG, PG], [1, PG]], offset=0, scalar_offset=p_off, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
            engine=eng_k,
            oob_mode=oob_mode.skip,
        )
        nisa.dma_copy(
            dst=v_fp8_ring[slot],
            src=Vp.ap(pattern=[[PG, PG], [1, PG]], offset=0, scalar_offset=p_off, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
            engine=eng_v,
            oob_mode=oob_mode.skip,
        )

    for ti in range(n_k_tiles):
        kT_ps = kT_ps_ring[ti % 4]
        for sub in range(4):
            local_pg = ti * 4 + sub
            slot = local_pg % ring
            pf_pg = local_pg + prefetch
            if pf_pg < np_sec:
                pf_slot = pf_pg % ring
                p_off = pg_row.ap(pattern=[[np_sec, 1], [1, 1]], offset=pf_pg)
                eng_k = nisa.engine.sync if (pf_pg % 2 == 0) else nisa.engine.scalar
                eng_v = nisa.engine.scalar if (pf_pg % 2 == 0) else nisa.engine.sync
                nisa.dma_copy(
                    dst=k_fp8_ring[pf_slot],
                    src=Kp.ap(pattern=[[PG, PG], [1, PG]], offset=0, scalar_offset=p_off, indirect_dim=0),
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=eng_k,
                    oob_mode=oob_mode.skip,
                )
                nisa.dma_copy(
                    dst=v_fp8_ring[pf_slot],
                    src=Vp.ap(pattern=[[PG, PG], [1, PG]], offset=0, scalar_offset=p_off, indirect_dim=0),
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=eng_v,
                    oob_mode=oob_mode.skip,
                )

            k_bf = k_bf_ring[local_pg % 8]
            nisa.tensor_scalar(
                dst=k_bf,
                data=k_fp8_ring[slot],
                op0=nl.multiply,
                operand0=ks_t[:, local_pg:local_pg + 1],
            )
            nisa.nc_transpose(dst=kT_ps[:, sub * PG:(sub + 1) * PG], data=k_bf, engine=nisa.engine.tensor)
            nisa.tensor_scalar(
                dst=v_cache_sbuf[local_pg][0],
                data=v_fp8_ring[slot],
                op0=nl.multiply,
                operand0=vs_t[:, local_pg:local_pg + 1],
            )
        nisa.tensor_copy(dst=k_cache_sbuf[ti][0], src=kT_ps, engine=nisa.engine.scalar)


def prefill_cp_flat_fp8_kernel(
    q, K_pool, V_pool, K_scales, V_scales, pages, bound_max,
    sec_pages: int = _FP8_SEC_PAGES,
):
    """Fused FP8 E4M3 paged KV gather + per-token scale dequant + bounded CP prefill attention (LNC2 K-sharded).

    Args:
      q:         [h, Tq, D] bf16 (pre-scaled by 1/sqrt(D), Tq multiple of 128, D == 128)
      K_pool:    [P, 128, D] float8_e4m3 (or uint8 / [P, 128, D/4] int32 words viewed as float8_e4m3)
      V_pool:    [P, 128, D] float8_e4m3
      K_scales:  [P, 128] fp32 per-token scales
      V_scales:  [P, 128] fp32 per-token scales
      pages:     [C, 1] int32 local page ids (C multiple of 4; -1 skipped -> zeros)
      bound_max: [Tq, 1] fp32 exclusive upper bound in [0, C * 128] (shared across all h heads; 0 = no valid keys)
      sec_pages: pages per SBUF section (multiple of 4, default 64 = 8,192 keys)
    Returns:
      out:       [N, h, Tq, D] bf16 (unnormalised sum exp(s - m) V per section/program partial)
      neg_max:   [N, 128, h * (Tq // 128)] fp32 (-m; group hh * G + g_i belongs to head hh, q-group g_i)
      exp_sum:   [N, 128, h * (Tq // 128)] fp32 (l; exact 0.0 on rows with no valid keys in that section)
    """
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info
    from nkilib.core.utils.modular_allocator import ModularAllocator

    from ._nkl import nkl

    _attention_cte = nkl("core.attention.attention_cte")._attention_cte

    PG = R.PAGE
    h, Tq, D = q.shape
    C = pages.shape[0]
    num_grps = Tq // PG
    tot_grps = h * num_grps
    tot_q = h * Tq
    assert Tq == num_grps * PG and C % 4 == 0 and sec_pages % 4 == 0 and D == PG, (q.shape, pages.shape)

    Kp = K_pool if K_pool.dtype == nl.float8_e4m3 else K_pool.view(nl.float8_e4m3)
    Vp = V_pool if V_pool.dtype == nl.float8_e4m3 else V_pool.view(nl.float8_e4m3)

    bf16, f32 = nl.bfloat16, nl.float32
    _, n_prg, prg = get_verified_program_sharding_info("prefill_cp_flat_fp8", (0, 1), 2)

    k_sharded = (n_prg == 2 and C % 8 == 0)
    c_loc_nominal = (C // 2) if k_sharded else C
    n_sec = (c_loc_nominal + sec_pages - 1) // sec_pages
    n_out = n_prg * n_sec

    out_hbm = nl.ndarray((n_out, h, Tq, D), dtype=bf16, buffer=nl.shared_hbm)
    nm_hbm = nl.ndarray((n_out, PG, tot_grps), dtype=f32, buffer=nl.shared_hbm)
    ss_hbm = nl.ndarray((n_out, PG, tot_grps), dtype=f32, buffer=nl.shared_hbm)
    out_4d = out_hbm.reshape((n_out, 1, tot_q, D))
    nm_4d = nm_hbm.reshape((n_out, 1, PG, tot_grps))

    if k_sharded:
        c_loc = C // 2
        c_start = prg * c_loc
    else:
        if prg > 0:
            z_o = nl.ndarray((PG, D), dtype=bf16, buffer=nl.sbuf)
            z_s = nl.ndarray((PG, tot_grps), dtype=f32, buffer=nl.sbuf)
            inf_m = nl.ndarray((PG, tot_grps), dtype=f32, buffer=nl.sbuf)
            nisa.memset(z_o, value=0.0)
            nisa.memset(z_s, value=0.0)
            nisa.memset(inf_m, value=1.0e30)
            out_flat_p = out_hbm.reshape((n_out, tot_q, D))
            for sec in range(n_sec):
                sl_idx = prg * n_sec + sec
                for g_i in range(tot_grps):
                    nisa.dma_copy(dst=out_flat_p[sl_idx, nl.ds(g_i * PG, PG), :], src=z_o)
                nisa.dma_copy(dst=nm_hbm[sl_idx, :, :], src=inf_m)
                nisa.dma_copy(dst=ss_hbm[sl_idx, :, :], src=z_s)
            return out_hbm, nm_hbm, ss_hbm
        c_loc = C
        c_start = 0

    allocator = ModularAllocator(initial_address=0)

    first_sec_pages = min(sec_pages, c_loc)
    n_k_tiles_max = first_sec_pages // 4

    # Persistent SBUF KV tiles reused across sections
    k_cache_sbuf = [
        [allocator.alloc_sbuf_tensor((D, _FP8_K_TILE_SZ), dtype=bf16, align_to=32)]
        for _ in range(n_k_tiles_max)
    ]
    v_cache_sbuf = [
        [allocator.alloc_sbuf_tensor((PG, D), dtype=bf16, align_to=32)]
        for _ in range(first_sec_pages)
    ]

    # Contiguous (num_grps, 128) bound_max load + contiguous private HBM bound_min / bound_max buffers
    bmax_row_sb = allocator.alloc_sbuf_tensor((num_grps, PG), dtype=f32, align_to=4)
    nisa.dma_copy(dst=bmax_row_sb, src=bound_max.reshape((num_grps, PG)))

    bmin_hbm = nl.ndarray((1, tot_q, 1), dtype=f32, buffer=nl.private_hbm)
    bmax_sec_hbm = nl.ndarray((1, tot_q, 1), dtype=f32, buffer=nl.private_hbm)
    bmin_view = bmin_hbm.reshape((h, num_grps, PG))
    bmax_view = bmax_sec_hbm.reshape((h, num_grps, PG))
    zero_row = allocator.alloc_sbuf_tensor((num_grps, PG), dtype=f32, align_to=4)
    nisa.memset(zero_row, value=0.0)
    for hh in range(h):
        nisa.dma_copy(dst=bmin_view[hh, :, :], src=zero_row)

    q_flat = q.reshape((1, tot_q, D))
    ss_sec_hbm = nl.ndarray((1, PG, tot_grps), dtype=f32, buffer=nl.private_hbm)
    after_kv_addr = allocator.get_current_address()

    for sec in range(n_sec):
        p0 = c_start + sec * sec_pages
        np_sec = min(sec_pages, c_start + c_loc - p0)
        n_k_tiles = np_sec // 4
        sec_len = np_sec * PG
        out_slot = prg * n_sec + sec

        # 1. Gather + dequant FP8 K & V directly into k_cache_sbuf / v_cache_sbuf
        allocator.set_current_address(after_kv_addr)
        _load_fp8_section_to_sbuf(
            Kp, Vp, K_scales, V_scales, pages, p0, np_sec,
            k_cache_sbuf, v_cache_sbuf, allocator,
        )

        # 2. Compute section-local bound_max = clamp(bmax - p0 * 128, 0, sec_len) contiguously -> bmax_sec_hbm
        bm_sec_row = allocator.alloc_sbuf_tensor((num_grps, PG), dtype=f32, align_to=4)
        if p0 > 0:
            nisa.tensor_scalar(
                dst=bm_sec_row, data=bmax_row_sb,
                op0=nl.subtract, operand0=float(p0 * PG),
                op1=nl.maximum, operand1=0.0,
            )
            nisa.tensor_scalar(dst=bm_sec_row, data=bm_sec_row, op0=nl.minimum, operand0=float(sec_len))
        else:
            nisa.tensor_scalar(dst=bm_sec_row, data=bmax_row_sb, op0=nl.minimum, operand0=float(sec_len))
        for hh in range(h):
            nisa.dma_copy(dst=bmax_view[hh, :, :], src=bm_sec_row)

        # 3. Run _attention_cte directly on SBUF KV across all flattened [1, h * Tq, D] queries,
        #    writing out and neg_max straight into shared_hbm[out_slot] (zero intermediate copy).
        allocator.set_current_address(after_kv_addr)
        _attention_cte(
            q_flat,
            None,
            None,
            scale=1.0,
            causal_mask=False,
            tp_q=True,
            tp_k=False,
            tp_out=False,
            cache_softmax=True,
            skip_output_normalization=True,
            bound_min=bmin_hbm,
            bound_max=bmax_sec_hbm,
            k_cache_sbuf=k_cache_sbuf[:n_k_tiles],
            v_cache_sbuf=v_cache_sbuf[:np_sec],
            out_o_hbm=out_4d[out_slot],
            out_neg_max_hbm=nm_4d[out_slot],
            out_sum_hbm=ss_sec_hbm,
            init_sbuf_addr=after_kv_addr,
        )

        # 4. Zero out exp_sum for rows with zero valid keys in this section (bmax <= p0 * 128)
        allocator.set_current_address(after_kv_addr)
        hk_sec_row = allocator.alloc_sbuf_tensor((num_grps, PG), dtype=f32, align_to=4)
        nisa.tensor_scalar(dst=hk_sec_row, data=bmax_row_sb, op0=nl.greater, operand0=float(p0 * PG))
        hk_ps = nl.ndarray((PG, num_grps), dtype=f32, buffer=nl.psum, address=(0, 0))
        nisa.nc_transpose(dst=hk_ps, data=hk_sec_row)
        hk_sec = allocator.alloc_sbuf_tensor((PG, num_grps), dtype=f32, align_to=4)
        nisa.tensor_copy(dst=hk_sec, src=hk_ps, engine=nisa.engine.scalar)

        ss_tmp = allocator.alloc_sbuf_tensor((PG, tot_grps), dtype=f32, align_to=4)
        nisa.dma_copy(dst=ss_tmp, src=ss_sec_hbm[0, :, :])
        for hh in range(h):
            sl = slice(hh * num_grps, (hh + 1) * num_grps)
            nisa.tensor_tensor(dst=ss_tmp[:, sl], data1=ss_tmp[:, sl], data2=hk_sec, op=nl.multiply)
        nisa.dma_copy(dst=ss_hbm[out_slot, :, :], src=ss_tmp)

    return out_hbm, nm_hbm, ss_hbm
