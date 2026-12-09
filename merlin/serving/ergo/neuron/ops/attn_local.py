"""Local (sliding-window) decode attention core as one NKI kernel, for the engine's block regions (option
local_attn=nki; docs/INTERFACES.md "Local decode attention (NKI)").

The engine keeps its projections, QK norms, RoPE, KV write and o-proj in torch; this kernel replaces the window
gather + masked fp32 softmax + P.V of `neuron_ops.attn_body` for decode launches (Tq = 1), on the engine's own pools
and index tensors (slots_r / kpos / qpos), so the cache layout and the prefill path are unchanged.

Per (row b, KV head c) item, all static (no runtime loops: no LNC trip-count coupling): the S window slots (S a
multiple of 128; the engine uses KEY_BLOCK = 512) are gathered in tiles of 128 (one slot row per partition, indirect
DMA), K tiles transposed on TensorE, scores [128 keys, T x g] by T matmuls, the causal + window mask from kpos / qpos
(kpos <= qpos and kpos > qpos - window; the engine pads with kpos 2^30 and qpos -1), one online-softmax step over all
keys (attn_decode_long._State), P.V over the T tiles, o / l. Items alternate between the LNC2 programs.
"""
from __future__ import annotations

from .attn_decode_long import PAGE, _State

WINDOW = 512


def local_decode_attn_kernel(qT, K, V, slots, kpos, qpos, window: int = WINDOW):
    """qT [D, B*tq] fp32 (scaled; column b*tq + c*g + j = row b, query head c*g + j), K / V [n_slots, kvh*D] bf16
    (the engine pools [n_slots, kvh, D] flattened), slots [B, S] int32 (slot ids), kpos [B, S] fp32 (key positions),
    qpos [128, B] fp32 (query position of row b, replicated on the partitions). Returns o [B*tq, D] fp32 (normalised;
    0 for rows without keys)."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, BT = qT.shape
    B, S = slots.shape
    KD = K.shape[1]
    kvh = KD // D
    tq = BT // B
    g = tq // kvh
    T = S // PAGE
    assert S == T * PAGE and kvh * D == KD and g * kvh == tq, (S, KD, D, tq)
    f32, bf16, i32 = nl.float32, nl.bfloat16, slots.dtype
    _, n_prg, prg = get_verified_program_sharding_info("local_decode_attn", (0, 1), 2)
    out = nl.ndarray((B * tq, D), dtype=f32, buffer=nl.shared_hbm)
    q_sb = nl.ndarray((D, BT), dtype=f32, buffer=nl.sbuf)  # fp32 math on the bf16 K / V (as attn_body's torch)
    nisa.dma_copy(q_sb, qT)
    qp = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(qp, qpos)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    ones_sq = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.sbuf)  # column sums broadcast on all partitions
    nisa.memset(ones_sq, value=1.0)
    items = [(b, c) for b in range(B) for c in range(kvh)]
    rows_done = {}
    for it, (b, c) in enumerate(items):
        if it % n_prg != prg:
            continue
        if b not in rows_done:  # per row: slot ids, gathered K / V tiles, the mask
            idx = nl.ndarray((PAGE, T), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=slots.ap(pattern=[[1, PAGE], [PAGE, T]], offset=b * S))
            kp = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kp, src=kpos.ap(pattern=[[1, PAGE], [PAGE, T]], offset=b * S))
            kt, vt = [], []
            for t in range(T):
                kb = nl.ndarray((PAGE, KD), dtype=bf16, buffer=nl.sbuf)
                vb = nl.ndarray((PAGE, KD), dtype=bf16, buffer=nl.sbuf)
                for buf, src in ((kb, K), (vb, V)):
                    nisa.memset(buf, value=0.0)
                    nisa.dma_copy(dst=buf, src=src.ap(pattern=[[KD, PAGE], [1, KD]], offset=0,
                                                      vector_offset=idx[:, t:t + 1], indirect_dim=0),
                                  oob_mode=oob_mode.skip)
                kt.append(kb)
                vt.append(vb)
            # additive mask: NEG where kpos > qpos (future / padding 2^30) or kpos <= qpos - window
            qcol = qp[:, b:b + 1]
            qw = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qw, data=qcol, op0=nl.subtract, operand0=float(window))
            inv = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=inv, data=kp, op0=nl.greater, operand0=qcol)
            inv2 = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=inv2, data=kp, op0=nl.less_equal, operand0=qw)
            bias = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bias, data1=inv, data2=inv2, op=nl.add, engine=nisa.engine.vector)
            from .attn_decode_long import NEG
            nisa.tensor_scalar(dst=bias, data=bias, op0=nl.multiply, operand0=NEG)
            rows_done[b] = (kt, vt, bias)
        kt, vt, bias = rows_done[b]
        # K^T of head c: T transposes into one PSUM tile, one eviction
        tp = nl.ndarray((D, T * PAGE), dtype=bf16, buffer=nl.psum)
        for t in range(T):
            nisa.nc_transpose(dst=tp[:, t * PAGE:(t + 1) * PAGE], data=kt[t][:, c * D:(c + 1) * D],
                              engine=nisa.engine.tensor)
        kT = nl.ndarray((D, T * PAGE), dtype=f32, buffer=nl.sbuf)  # exact bf16 -> fp32
        nisa.tensor_copy(dst=kT, src=tp, engine=nisa.engine.vector)
        col = b * tq + c * g
        s_ps = nl.ndarray((PAGE, T * g), dtype=f32, buffer=nl.psum)
        for t in range(T):
            nisa.nc_matmul(dst=s_ps[:, t * g:(t + 1) * g], stationary=kT[:, t * PAGE:(t + 1) * PAGE],
                           moving=q_sb[:, col:col + g])
        st = _State(nl, nisa, g, D)
        Pb = st.softmax_step(s_ps, None, None, T, ones_row, bias=bias, pdt=f32)
        po = nl.ndarray((D, g), dtype=f32, buffer=nl.psum)
        for t in range(T):
            vf = nl.ndarray((PAGE, D), dtype=f32, buffer=nl.sbuf)  # exact bf16 -> fp32 (fp32 matmuls take fp32 only)
            nisa.tensor_copy(dst=vf, src=vt[t][:, c * D:(c + 1) * D], engine=nisa.engine.scalar)
            nisa.nc_matmul(dst=po, stationary=vf, moving=Pb[:, t, :], accumulate=t > 0)
        st.add_output(po)
        # o / l: st.l holds per-partition (per key slot) partial sums -> total via ones^T @ l, broadcast on all
        # partitions (rows without keys: l = 0 -> o = 0)
        lt = nl.ndarray((PAGE, g), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=lt, stationary=ones_sq, moving=st.l)
        lsafe = nl.ndarray((D, g), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lsafe, data=lt[0:D, :], op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=lsafe, data=lsafe)  # (the DVE has no tensor-tensor divide)
        on = nl.ndarray((D, g), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=on, data1=st.o, data2=lsafe, op=nl.multiply, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out.ap(pattern=[[1, D], [D, g]], offset=col * D), src=on)
    return out


_K = {}
CPU_CALLS = [0]  # simulator calls (CPU engine tests assert the kernel really ran)
PREFILL_CPU_CALLS = [0]  # local prefill simulator calls
CHECK = []  # (rel err, qpos, B) per row with ERGO_LOCAL_CHECK


# ----------------------------------------------------------------------------------------------- banded local prefill
# LNC2 banded sliding-window-512 prefill attention core on the engine's own pools and slots_r / qpos tensors.
# Derives positional page ids directly from slots_r + qpos (no local ring KV layout change). For any start s >= 0,
# letting l0_raw = s - (window - 1) and k0_raw = floor(l0_raw / 128), every query in Q-block qi attends only to keys
# inside the 6 relative pages [qi, qi + 6) (768 keys), so total compute and HBM traffic scale strictly O(Tq * window).

_FP32_MIN = -3.4028235e38


def local_prefill_attn_kernel(q, K_pages, V_pages, pages, lo_rel, hi_rel, tq: int, kvh: int, window: int = WINDOW):
    """Banded sliding-window local prefill attention (LNC2 SPMD).

    q [Tq, tq * D] bf16 (pre-scaled by 1/sqrt(D), Tq multiple of 128, D <= 128);
    K_pages / V_pages [n_pages, 128, kvh * D] bf16 (views of the engine pools [n_slots, kvh, D]);
    pages [1, N_PAGES] int32 (positional page ids starting at k0_raw, N_PAGES = Tq // 128 + window // 128 + 1);
    lo_rel / hi_rel [128, Tq // 128] fp32 (per-query inclusive relative key bounds packed by Q-block; hi_rel = -1 for
    padded queries). Returns out [Tq, tq * D] bf16 (0 for padded queries).
    """
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    Tq, tqD = q.shape
    D = tqD // tq
    KD = kvh * D
    g = tq // kvh
    nq = Tq // PAGE
    w_pages = window // PAGE
    band = w_pages + 2  # 6 pages (768 keys) for window=512: exact superset for any start offset s
    n_pages_win = nq + w_pages + 1
    assert Tq == nq * PAGE and window == w_pages * PAGE and tq == kvh * g and K_pages.shape[2] == KD, (
        Tq, window, tq, kvh, D, K_pages.shape
    )
    assert pages.shape[1] == n_pages_win, (pages.shape, n_pages_win)

    bf16, f32, i32 = nl.bfloat16, nl.float32, pages.dtype
    _, n_prg, prg = get_verified_program_sharding_info("local_prefill_attn", (0, 1), 2)
    out = nl.ndarray((Tq, tqD), dtype=bf16, buffer=nl.shared_hbm)

    # Shard Q-blocks across LNC2 programs in contiguous halves for K/V reuse; fall back to head sharding when nq == 1.
    if nq >= 2:
        half = (nq + 1) // 2
        q_start, q_end = (0, half) if prg == 0 else (half, nq)
        head_shard = False
    elif tq >= 2 and tq % n_prg == 0:
        q_start, q_end = 0, nq
        head_shard = True
    else:
        if prg > 0:
            return out
        q_start, q_end = 0, nq
        head_shard = False

    nq_loc = q_end - q_start
    if nq_loc <= 0:
        return out

    pages_sb = nl.ndarray((1, n_pages_win), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pages_sb, src=pages)

    lo_all = nl.ndarray((PAGE, nq_loc), dtype=f32, buffer=nl.sbuf)
    hi_all = nl.ndarray((PAGE, nq_loc), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lo_all, src=lo_rel[:, nl.ds(q_start, nq_loc)])
    nisa.dma_copy(dst=hi_all, src=hi_rel[:, nl.ds(q_start, nq_loc)])

    if head_shard:
        if kvh >= n_prg and kvh % n_prg == 0:
            c_list = list(range(prg * (kvh // n_prg), (prg + 1) * (kvh // n_prg)))
            g_list = list(range(g))
        else:
            c_list = list(range(kvh))
            g_per = g // n_prg
            g_list = list(range(prg * g_per, (prg + 1) * g_per))
    else:
        c_list = list(range(kvh))
        g_list = list(range(g))

    nh = len(g_list)
    n_loc_pages = nq_loc + band - 1

    def load_kv_page_into(m_global, m_loc, c, kT_all, v_all):
        k_tmp = nl.ndarray((PAGE, D), dtype=bf16, buffer=nl.sbuf)
        p_off = pages_sb.ap(pattern=[[n_pages_win, 1], [1, 1]], offset=m_global)
        nisa.dma_copy(
            dst=k_tmp,
            src=K_pages.ap(pattern=[[KD, PAGE], [1, D]], offset=c * D, scalar_offset=p_off, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
            oob_mode=oob_mode.skip,
        )
        nisa.dma_copy(
            dst=v_all[:, m_loc * D:(m_loc + 1) * D],
            src=V_pages.ap(pattern=[[KD, PAGE], [1, D]], offset=c * D, scalar_offset=p_off, indirect_dim=0),
            dge_mode=nisa.dge_mode.hwdge,
            oob_mode=oob_mode.skip,
        )
        k_ps = nl.ndarray((D, PAGE), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=k_ps, data=k_tmp, engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=kT_all[:, m_loc * PAGE:(m_loc + 1) * PAGE], src=k_ps, engine=nisa.engine.scalar)

    for c in c_list:
        h_base = c * g + g_list[0]
        # Contiguous SBUF buffers for this shard's local pages: no ring wrap, no WAR stalls, wide MM1 matmuls.
        kT_all = nl.ndarray((D, n_loc_pages * PAGE), dtype=bf16, buffer=nl.sbuf)
        v_all = nl.ndarray((PAGE, n_loc_pages * D), dtype=bf16, buffer=nl.sbuf)

        for m_loc in range(band - 1):
            load_kv_page_into(q_start + m_loc, m_loc, c, kT_all, v_all)

        for rel_qi in range(nq_loc):
            qi = q_start + rel_qi
            m_loc_new = rel_qi + band - 1
            load_kv_page_into(q_start + m_loc_new, m_loc_new, c, kT_all, v_all)

            lo_blk = lo_all[:, rel_qi:rel_qi + 1]
            hi_blk = hi_all[:, rel_qi:rel_qi + 1]

            q_blk = nl.ndarray((PAGE, nh * D), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_blk, src=q[nl.ds(qi * PAGE, PAGE), nl.ds(h_base * D, nh * D)])

            qT_all = nl.ndarray((D, nh * PAGE), dtype=bf16, buffer=nl.sbuf)
            h0 = 0
            while h0 < nh:
                h_cnt = min(4, nh - h0)
                qT_ps = nl.ndarray((D, h_cnt * PAGE), dtype=bf16, buffer=nl.psum)
                for h_sub in range(h_cnt):
                    hh = h0 + h_sub
                    nisa.nc_transpose(
                        dst=qT_ps[:, h_sub * PAGE:(h_sub + 1) * PAGE],
                        data=q_blk[:, hh * D:(hh + 1) * D],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=qT_all[:, h0 * PAGE:(h0 + h_cnt) * PAGE], src=qT_ps, engine=nisa.engine.scalar)
                h0 += h_cnt

            out_blk = nl.ndarray((PAGE, nh * D), dtype=bf16, buffer=nl.sbuf)
            k_base_pos = qi * PAGE

            for hi in range(nh):
                qT_h = qT_all[:, hi * PAGE:(hi + 1) * PAGE]

                # MM1 + fused range_select (causal & sliding-window mask + row_max) in chunks of up to 4 pages (512).
                scores_sb = nl.ndarray((PAGE, band * PAGE), dtype=f32, buffer=nl.sbuf)
                row_max = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                b0 = 0
                while b0 < band:
                    nb = min(4, band - b0)
                    s_ps = nl.ndarray((PAGE, nb * PAGE), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=s_ps,
                        stationary=qT_h,
                        moving=kT_all[:, (rel_qi + b0) * PAGE:(rel_qi + b0 + nb) * PAGE],
                    )
                    is_first = b0 == 0
                    is_last = (b0 + nb) == band
                    nisa.range_select(
                        dst=scores_sb[:, b0 * PAGE:(b0 + nb) * PAGE],
                        on_true_tile=s_ps,
                        comp_op0=nl.greater_equal,
                        comp_op1=nl.less_equal,
                        bound0=lo_blk,
                        bound1=hi_blk,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce if is_first else nisa.reduce_cmd.reduce,
                        reduce_res=row_max if is_last else None,
                        reduce_op=nl.maximum,
                        range_start=k_base_pos + b0 * PAGE,
                        on_false_value=_FP32_MIN,
                    )
                    b0 += nb

                # Clamp row_max >= -1e20 so all-masked padded rows get exp(_FP32_MIN + 1e20) = 0.0 (no NaN).
                neg_max = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=neg_max, data=row_max, op0=nl.maximum, operand0=-1e20, op1=nl.multiply, operand1=-1.0
                )

                p_bf16 = nl.ndarray((PAGE, band * PAGE), dtype=bf16, buffer=nl.sbuf)
                row_sum = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                nisa.activation(
                    dst=p_bf16,
                    op=nl.exp,
                    data=scores_sb,
                    bias=neg_max,
                    reduce_op=nl.add,
                    reduce_res=row_sum,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )

                pT_sb = nl.ndarray((PAGE, band * PAGE), dtype=bf16, buffer=nl.sbuf)
                b0 = 0
                while b0 < band:
                    nb = min(4, band - b0)
                    pT_ps = nl.ndarray((PAGE, nb * PAGE), dtype=bf16, buffer=nl.psum)
                    for k_sub in range(nb):
                        b = b0 + k_sub
                        nisa.nc_transpose(
                            dst=pT_ps[:, k_sub * PAGE:(k_sub + 1) * PAGE],
                            data=p_bf16[:, b * PAGE:(b + 1) * PAGE],
                            engine=nisa.engine.tensor,
                        )
                    nisa.tensor_copy(dst=pT_sb[:, b0 * PAGE:(b0 + nb) * PAGE], src=pT_ps, engine=nisa.engine.scalar)
                    b0 += nb

                o_ps = nl.ndarray((PAGE, D), dtype=f32, buffer=nl.psum)
                for b in range(band):
                    nisa.nc_matmul(
                        dst=o_ps,
                        stationary=pT_sb[:, b * PAGE:(b + 1) * PAGE],
                        moving=v_all[:, (rel_qi + b) * D:(rel_qi + b + 1) * D],
                    )

                inv_sum = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=inv_sum, data=row_sum, op0=nl.maximum, operand0=1e-30)
                nisa.reciprocal(dst=inv_sum, data=inv_sum)
                nisa.tensor_scalar(
                    dst=out_blk[:, hi * D:(hi + 1) * D], data=o_ps, op0=nl.multiply, operand0=inv_sum
                )

            nisa.dma_copy(dst=out[nl.ds(qi * PAGE, PAGE), nl.ds(h_base * D, nh * D)], src=out_blk)

    return out


def local_prefill_prep(slots_r, qpos, window: int = WINDOW):
    """Launch-level positional page table + relative bounds derived from slots_r [1, Sk] and qpos [1, Tq]
    (shared across all local layers of a prefill launch)."""
    import torch

    B, Tq = qpos.shape
    assert B == 1 and Tq % PAGE == 0 and window % PAGE == 0, (qpos.shape, window)
    nq = Tq // PAGE
    w_pages = window // PAGE
    n_pages_win = nq + w_pages + 1

    q0 = qpos[0, 0].long()
    q0_safe = q0.clamp(min=0)
    l0 = (q0_safe - (window - 1)).clamp(min=0)
    l0_raw = q0_safe - (window - 1)
    k0_raw = torch.div(l0_raw, PAGE, rounding_mode="floor")
    pk = k0_raw + torch.arange(n_pages_win, device=qpos.device, dtype=torch.long)
    j = (pk * PAGE - l0).clamp(min=0, max=slots_r.shape[1] - 1)
    pages = (slots_r[0].long().index_select(0, j) // PAGE).clamp(min=0).to(torch.int32).reshape(1, n_pages_win)

    base_pos = k0_raw * PAGE
    k_min = (-base_pos).clamp(min=0)
    qp = qpos[0].long()
    valid = qp >= 0
    q_rel = qp - base_pos
    lo_rel = torch.where(valid, (q_rel - (window - 1)).clamp(min=k_min), torch.zeros_like(q_rel))
    hi_rel = torch.where(valid, q_rel, torch.full_like(q_rel, -1))
    return dict(
        pages=pages,
        lo_rel=lo_rel.to(torch.float32).reshape(nq, PAGE).transpose(0, 1).contiguous(),
        hi_rel=hi_rel.to(torch.float32).reshape(nq, PAGE).transpose(0, 1).contiguous(),
    )


def local_prefill_args(q, Kp, Vp, slots_r, qpos, scale: float, window: int = WINDOW, prep=None):
    """Engine tensors -> local_prefill_attn_kernel kwargs."""
    import torch

    Tq = qpos.shape[1]
    kvh, D = Kp.shape[1], Kp.shape[2]
    tq = q.numel() // (Tq * D)
    if prep is None:
        prep = local_prefill_prep(slots_r, qpos, window)
    q_scaled = (q.reshape(Tq, tq * D).float() * scale).to(torch.bfloat16).contiguous()
    Kf = Kp if Kp.dtype == torch.bfloat16 else Kp.to(torch.bfloat16)
    Vf = Vp if Vp.dtype == torch.bfloat16 else Vp.to(torch.bfloat16)
    return dict(
        prep,
        q=q_scaled,
        K_pages=Kf.reshape(-1, PAGE, kvh * D),
        V_pages=Vf.reshape(-1, PAGE, kvh * D),
    )


def _torch_prefill_ref(q, Kp, Vp, sr, kp, qpos, scale: float, window: int = WINDOW):
    """neuron_ops.attn_body's local prefill attention (B = 1, Tq > 1) in torch fp32 -> [Tq, tq * D]."""
    import torch

    B, Tq = qpos.shape
    S = sr.shape[1]
    kvh, D = Kp.shape[1], Kp.shape[2]
    tq = q.numel() // (B * Tq * D)
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    qb = q.reshape(B, Tq, kvh, tq // kvh, D).float()
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale
    m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - window)
    s = s.masked_fill(~m[:, None, None], float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B * Tq, tq * D)


def local_prefill_attn(q, Kp, Vp, slots_r, kpos, qpos, scale: float, window: int = WINDOW, prep=None):
    """Engine call (inside a region on device; NKI simulator on CPU): attn_body's banded local prefill attention ->
    o [Tq, tq * D] bf16 (fp32 on CPU)."""
    import torch

    Tq = qpos.shape[1]
    kvh, D = Kp.shape[1], Kp.shape[2]
    tq = q.numel() // (Tq * D)
    args = local_prefill_args(q, Kp, Vp, slots_r, qpos, scale, window=window, prep=prep)
    if q.device.type == "cpu" and not torch.compiler.is_compiling():
        import os
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        PREFILL_CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(local_prefill_attn_kernel))[2](**to_numpy(args), tq=tq, kvh=kvh, window=window)
        o = torch.from_numpy(np.asarray(o).astype(np.float32)).reshape(Tq, tq * D)
        if os.environ.get("ERGO_LOCAL_CHECK"):
            ref = _torch_prefill_ref(q, Kp, Vp, slots_r, kpos, qpos, scale, window=window)
            valid = qpos[0] >= 0
            if bool(valid.any()):
                e = float((o[valid] - ref[valid]).norm() / ref[valid].norm().clamp(min=1e-30))
                CHECK.append((e, int(qpos[0, 0]), Tq))
        return o
    if "prefill" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["prefill"] = wrap_nki(nki.jit(local_prefill_attn_kernel))
    return _K["prefill"][2](**args, tq=tq, kvh=kvh, window=window)


def _torch_ref(q, Kp, Vp, sr, kp, qpos, scale, window=WINDOW):
    """neuron_ops.attn_body's local decode attention (Tq = 1) in torch fp32 -> [B, tq, D]."""
    import torch

    B, S = sr.shape
    kvh, D = Kp.shape[1], Kp.shape[2]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    tq = q.numel() // (B * D)
    qb = q.reshape(B, 1, kvh, tq // kvh, D).float()
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale
    m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - window)
    s = s.masked_fill(~m[:, None, None], float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq, D)


def local_decode_attn(q, Kp, Vp, slots_r, kpos, qpos, scale: float):
    """The engine call (inside a region on device; NKI simulator on CPU): attn_body's local decode attention ->
    o [B, tq, D] fp32 (q's dtype on CPU)."""
    import torch

    args = local_decode_args(q, Kp, Vp, slots_r, kpos, qpos, scale)
    B, D = slots_r.shape[0], q.shape[-1]
    if q.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU engine tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(local_decode_attn_kernel))[2](**to_numpy(args))
        o = torch.from_numpy(np.asarray(o).astype(np.float32)).view(B, -1, D)
        import os
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: vs attn_body's torch formula, per call
            ref = _torch_ref(q, Kp, Vp, slots_r, kpos, qpos, scale)
            for b in range(B):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((o[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), B))
        return o
    if "k" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["k"] = wrap_nki(nki.jit(local_decode_attn_kernel))
    return _K["k"][2](**args).view(B, -1, D)


def local_decode_args(q, Kp, Vp, slots_r, kpos, qpos, scale: float):
    """Engine tensors -> kernel kwargs (torch; works on device tensors inside a region). q [B*tq... ] as attn_body's
    q [B*Tq, tq, D] (Tq = 1); Kp / Vp [n_slots, kvh, D]; slots_r / kpos [B, S]; qpos [B, 1]."""
    import torch

    B = slots_r.shape[0]
    D = q.shape[-1]
    qT = (q.reshape(-1, D).float() * scale).t().contiguous()
    Kf, Vf = Kp.reshape(Kp.shape[0], -1), Vp.reshape(Vp.shape[0], -1)
    if Kf.dtype != torch.bfloat16:  # CPU tests (fp32 pools); device pools are bf16
        Kf, Vf = Kf.to(torch.bfloat16), Vf.to(torch.bfloat16)
    return dict(qT=qT, K=Kf, V=Vf,
                slots=slots_r.to(torch.int32).contiguous(), kpos=kpos.to(torch.float32).contiguous(),
                qpos=qpos.reshape(1, B).to(torch.float32).expand(PAGE, B).contiguous())


# ----------------------------------------------------------------------------------------------- fused local block
# Engine option local_attn=fused: local decode attention via nkilib attention_block_tkg (interleaved RoPE).

LOCAL_S_CTX = 1024  # 8 page entries: 512-token window + new token spans at most 5 pages


def fused_local_kernel(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                       slots, W_out, gamma=None, eps: float = 1e-12, scale: float = 1.0, update_cache: bool = True):
    """nkilib attention_block_tkg (interleaved RoPE). Returns (out [B, H] bf16, K_cache, V_cache)."""
    from ._nkl import nkl

    QuantizationType = nkl("core.utils.common_types").QuantizationType
    attention_block_tkg = nkl("experimental.transformer.attention_block_tkg").attention_block_tkg
    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None,
        rmsnorm_X_enabled=gamma is not None, rmsnorm_X_eps=eps if gamma is not None else None, rmsnorm_X_gamma=gamma,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None, input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=eps,
        rmsnorm_QK_pre_rope_W_Q=q_norm, rmsnorm_QK_pre_rope_W_K=k_norm,
        cos=cos, sin=sin, rope_contiguous_layout=False,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False, active_blocks_table=pages, K_cache=K_cache, V_cache=V_cache,
        attention_mask=active_mask, sink=None,
        update_cache=update_cache, kv_cache_update_idx=slots,
        W_out=W_out, bias_out=None, quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=False, transposed_in=False, out_in_sb=False, skip_attention=False,
        softmax_scale=scale, pos_ids=pos_ids, swa_start_pos_ids=swa_start, max_context_len=None,
    )


def fused_local_prep(cos, sin, qpos, sw, sr, tq: int, window: int = WINDOW):
    """Launch-level kernel inputs shared across all local layers of a decode launch."""
    import torch

    B, D = cos.shape
    PG = 128
    qq = qpos.reshape(B, 1).long()
    q = torch.where(qq >= 0, qq, qq[:1].clamp(min=0))  # padded rows: row 0's position (output dropped, no write)
    l0 = (q - (window - 1)).clamp(min=0)
    k0 = l0 // PG
    pk = k0 + torch.arange(LOCAL_S_CTX // PG, device=cos.device)[None, :]  # [B, 8] positional pages
    j = (pk * PG - l0).clamp(min=0, max=sr.shape[1] - 1)
    pg = torch.gather(sr.long(), 1, j) // PG
    pages = torch.where(pk * PG <= q, pg, torch.full_like(pg, -1)).to(torch.int32)
    if sw.reshape(-1).shape[0] == B:
        slots = torch.where(qq >= 0, sw.reshape(B, 1).long(), torch.full_like(qq, -1)).to(torch.int32)
    else:  # dspark verify (gathered write slots [dp*B], written by caller): no in-kernel K/V write
        slots = torch.full_like(qq, -1).to(torch.int32)
    return dict(cos=cos[:, ::2].t().reshape(D // 2, B, 1).float(), sin=sin[:, ::2].t().reshape(D // 2, B, 1).float(),
                pages=pages, active_mask=torch.ones(1, B, tq, 1, dtype=torch.uint8, device=cos.device),
                pos_ids=(q - PG * k0).float(), swa_start=(l0 - PG * k0).float(), slots=slots)


def fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, window: int = WINDOW,
                     prep=None, gamma=None):
    """Engine tensors (attn_body's, Tq = 1) -> fused_local_kernel kwargs."""
    import torch

    B, Hd = h.shape
    D = Kp.shape[-1]
    if prep is None:
        prep = fused_local_prep(cos, sin, qpos, sw, sr, tq, window)
    bf = torch.bfloat16
    b16 = lambda t: t if t.dtype == bf else t.to(bf)  # noqa: E731
    out = dict(prep, X=h.reshape(B, 1, Hd).to(bf), W_qkv=b16(wqkv_T), q_norm=q_norm.reshape(1, D).float(),
               k_norm=k_norm.reshape(1, D).float(), K_cache=b16(Kp).reshape(-1, 128, D),
               V_cache=b16(Vp).reshape(-1, 128, D), W_out=b16(wo_T))
    if gamma is not None:
        out["gamma"] = gamma.reshape(1, Hd).float()
    return out


def fused_local_decode(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, eps: float,
                       scale: float, prep=None, gamma=None):
    """The engine call (attn_body, local_attn=fused, Tq = 1): -> o-proj partial [B, H] fp32; the new token's K / V
    land in Kp / Vp (kernel write, aliased outputs: functionalized as in-place pool updates in the region; on CPU the
    NKI simulator's pools are copied back)."""
    import torch

    B0 = h.shape[0]
    args = fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, prep=prep, gamma=gamma)
    if h.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU engine tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        import os
        ref = None
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: attn_body's math on copies of the pools, per call
            hn = h if gamma is None else h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * gamma
            ref = _fused_ref(hn, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp.clone(), Vp.clone(), tq, eps,
                             scale)
        out, Kn, Vn = nki.simulate(nki.jit(fused_local_kernel))[2](**to_numpy(args), eps=eps, scale=scale)
        f = lambda a: torch.from_numpy(np.asarray(a).astype(np.float32))  # noqa: E731
        if ref is not None:
            for b in range(h.shape[0]):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((f(out)[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), h.shape[0]))
        Kp.copy_(f(Kn).reshape(Kp.shape).to(Kp.dtype))
        Vp.copy_(f(Vn).reshape(Vp.shape).to(Vp.dtype))
        return f(out)[:B0]
    if "fused" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["fused"] = wrap_nki(nki.jit(fused_local_kernel))
    out, _, _ = _K["fused"][2](**args, eps=eps, scale=scale)
    return out[:B0].float()


def _fused_ref(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, eps, scale, window=WINDOW):
    """attn_body's local decode math (Tq = 1) from the normed rows h -> o-proj partial [B, H] fp32 (debug)."""
    import torch

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope(x, c, s_):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return x * c.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * s_.unsqueeze(-2)

    B, D = h.shape[0], Kp.shape[-1]
    qkv = (h.to(wqkv_T.dtype) @ wqkv_T).float()
    q = rope(rms(qkv[:, :tq * D].view(-1, tq, D), q_norm), cos, sin)
    k = rope(rms(qkv[:, tq * D:(tq + 1) * D].view(-1, 1, D), k_norm), cos, sin)
    v = qkv[:, (tq + 1) * D:].view(-1, 1, D)
    Kp.index_copy_(0, sw, k.to(Kp.dtype))
    Vp.index_copy_(0, sw, v.to(Vp.dtype))
    S = sr.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    kp = torch.full((B, S), 1 << 30)
    q0 = qpos.reshape(B).long()
    for b in range(B):
        lo = max(0, int(q0[b]) - window + 1)
        n = max(0, int(q0[b]) + 1 - lo)
        kp[b, :n] = torch.arange(lo, lo + n)
    s = torch.einsum("btkgd,bskd->bkgts", q.view(B, 1, 1, tq, D), K) * scale
    m = (kp[:, None, :] <= qpos.reshape(B, 1)[:, :, None]) & (kp[:, None, :] > qpos.reshape(B, 1)[:, :, None] - window)
    p = torch.nan_to_num(torch.softmax(s.masked_fill(~m[:, None, None], float("-inf")), dim=-1))
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq * D)
    return (o.to(wo_T.dtype) @ wo_T).float()


def fused_local_verify(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, eps: float,
                       scale: float, ag, prep=None):
    """local_attn=fused_v: a dspark verify launch (docs/perf/dspark.md section 3: the S <= 4 verify tokens as row 0 of
    the DP groups; every group writes ALL S tokens' K / V into its ring before attention). h [B, H] normed rows;
    sw [dp*B] gathered write slots (scratch for rows without a token). Steps: the own rows' K / V in torch (the K / V
    columns of the transposed wqkv, k-norm, RoPE) -> all-gathered over attn_dp and written at sw (attn_body's gathered
    branch) -> the nkilib block WITHOUT its cache write: it attends the pool's positions < its own (the earlier
    verify tokens included) + its own token (active, in-kernel). -> o-proj partial [B, H] fp32."""
    import torch

    B, Hd = h.shape
    D = Kp.shape[-1]
    hb = h.to(wqkv_T.dtype)  # (bf16 on device, as attn_body's torch path; fp32 in the fp32 CPU engine tests)
    kv = (hb @ wqkv_T[:, tq * D:(tq + 2) * D]).float()
    k = kv[:, :D].view(B, 1, D)
    v = kv[:, D:].view(B, 1, D)
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + eps) * k_norm
    x1, x2 = k[..., ::2], k[..., 1::2]
    k = k * cos.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * sin.unsqueeze(-2)
    Kp.index_copy_(0, sw, ag(k.to(Kp.dtype).contiguous(), "attn_dp"))
    Vp.index_copy_(0, sw, ag(v.to(Vp.dtype).contiguous(), "attn_dp"))
    if prep is None:
        prep = fused_local_prep(cos, sin, qpos, sw, sr, tq)
    args = fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, prep=prep)
    if h.device.type == "cpu" and not torch.compiler.is_compiling():
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        out, _, _ = nki.simulate(nki.jit(fused_local_kernel))[2](**to_numpy(args), eps=eps, scale=scale,
                                                                 update_cache=False)
        o = torch.from_numpy(np.asarray(out).astype(np.float32))[:B]
        import os
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: attn_body's gathered-branch math on the pool as written
            ref = _verify_ref(h, wqkv_T, q_norm, cos, sin, qpos, sr, wo_T, Kp, Vp, tq, eps, scale)
            for b in range(B):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((o[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), B))
        return o
    if "fused_v" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["fused_v"] = wrap_nki(nki.jit(fused_local_kernel))
    out, _, _ = _K["fused_v"][2](**args, eps=eps, scale=scale, update_cache=False)
    return out[:B].float()


def _verify_ref(h, wqkv_T, q_norm, cos, sin, qpos, sr, wo_T, Kp, Vp, tq, eps, scale, window=WINDOW):
    """attn_body's local decode attention after the gathered write (the pool already holds this step's S tokens):
    q from h, keys / values read from the pool at sr (kpos max(0, q - window + 1) .. q) -> o-proj partial (debug)."""
    import torch

    B, D = h.shape[0], Kp.shape[-1]
    q = (h.to(wqkv_T.dtype) @ wqkv_T[:, :tq * D]).float().view(B, tq, D)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + eps) * q_norm
    x1, x2 = q[..., ::2], q[..., 1::2]
    q = q * cos.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * sin.unsqueeze(-2)
    S = sr.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    kp = torch.full((B, S), 1 << 30)
    q0 = qpos.reshape(B).long()
    for b in range(B):
        lo = max(0, int(q0[b]) - window + 1)
        n = max(0, int(q0[b]) + 1 - lo)
        kp[b, :n] = torch.arange(lo, lo + n)
    s = torch.einsum("btkgd,bskd->bkgts", q.view(B, 1, 1, tq, D), K) * scale
    qp = qpos.reshape(B, 1)
    m = (kp[:, None, :] <= qp[:, :, None]) & (kp[:, None, :] > qp[:, :, None] - window)
    p = torch.nan_to_num(torch.softmax(s.masked_fill(~m[:, None, None], float("-inf")), dim=-1))
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq * D)
    return (o.to(wo_T.dtype) @ wo_T).float()


# ----------------------------------------------------------------------------------------------- shared-window verify
# Engine option local_attn=nkiv: the local decode attention core of a batched DSPARK verify launch (C32: B rows of
# S-row verify blocks, plain decode rows and padding rows in one Tq = 1 launch), with each block's window gathered
# ONCE for all of its rows. The engine keeps norm / QKV / QK-norm / RoPE / the pool write / o-proj in torch.
#
# Rows of one request at consecutive positions p0 .. p0 + S - 1 (a group; a plain row is a group of 1) attend
#   pool keys  max(0, p - 511) .. p0 - 1   (the pages of positions max(0, p0 - 511) .. p0 - 1: <= 5 pages, shared)
#   new keys   rows r0 .. r of this launch (the group's own tokens up to the row's, from SBUF: exact causal order)
# Host (`verify_prep`, once per step in NeuronOps.begin, reused by every local layer): groups go to the LNC2 program
# with fewer pages so far; each program's page list (its groups' window pages, page-contiguous) in 4-page chunks; per
# query column the [lo, hi] key-column bounds (pool part in the owner's page list, new part in launch rows).
# Kernel (queries on partitions: B * tq <= 128; each program: all columns, its own groups' keys, the rest masked;
# outputs [2, B * tq, D] summed by the caller): the new-key block first (initialises the online softmax), then ONE
# runtime loop (nl.fori_loop; the longer program's count: the trip count is shared by the program pair) over PAIRS
# of 4-page chunks (the next chunk's page reads overlap this chunk's compute): 4 + 4 HWDGE page reads (page id as a
# scalar offset; K on the SP queue, V on ACT), 4 K transposes, the QK matmuls [B * tq, 512], range_select mask + row
# max, exp with row sums, 4 P transposes, 4 P.V matmuls, rescale. Work scales with the step's distinct window pages
# (B = 32, S = 7: ~40 pages), not with B x 512 keys (local_decode_attn_kernel: 128 pages' worth of gathers).

VPPC = 4  # pages per chunk (512 keys: one fp32 PSUM bank of scores)
_M_FLOOR = -1.0e20  # running-max floor: an all-masked column keeps exp(FP32_MIN - floor) == 0 (no NaN)


def local_verify_attn_kernel(q, kn, vn, K, V, tab, bnd, trips, scale: float = 1.0):
    """q [B*tq, D] fp32 (post-RoPE, unscaled; row b*tq + h), kn / vn [B, D] (this launch's new K / V in the pools'
    dtype), K / V [n_slots, D] pools (n_slots a multiple of 128; bf16 on device, fp32 in the fp32 CPU engine tests),
    tab [n_prg * NCH, VPPC] int32 (row p * NCH + i: the pool pages of chunk i of program p; entries past p's pages: any
    valid page, masked), bnd [B*tq, 4 * n_prg] fp32 (program p: columns 4p .. 4p + 3 = pool lo, pool hi (key columns of
    p's page list), new lo, new hi (launch rows), per query column of the launch; lo > hi: none), trips [1, 1] int32
    (iterations of chunk pairs). Returns o [n_prg, B*tq, D] fp32: program p's normalised outputs of its own groups'
    columns, 0 elsewhere (the caller sums over programs; 0 without keys).
    Precision (bf16 pools): q as two bf16 terms (hi + lo: two accumulating bf16 matmuls, ~fp32 scores; one term:
    2.7e-3 rel), P in bf16 (1.2e-3 rel vs attn_body's fp32 math, below the bf16 rounding of o before the o-proj;
    P as hi + lo too: 4e-6 at +14 % device time, not taken). fp32 pools (CPU engine tests): fp32 throughout."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    BT, D = q.shape
    B = kn.shape[0]
    W = VPPC * PAGE
    f32, bf16, i32 = nl.float32, nl.bfloat16, tab.dtype
    kdt = K.dtype
    two = kdt != f32  # hi / lo terms (bf16 pools); fp32 pools: single fp32 terms
    mdt = bf16 if two else f32  # matmul operand dtype
    nt = 2 if two else 1  # q terms
    _, n_prg, prg = get_verified_program_sharding_info("local_verify_attn", (0, 1), 2)
    Qp = BT  # every query column on partitions (each program: the columns of its own groups; others masked)
    NCH = tab.shape[0] // n_prg
    assert Qp <= PAGE and D <= PAGE and B <= PAGE and tab.shape[1] == VPPC, (B, BT, D, n_prg, tab.shape)
    out = nl.ndarray((n_prg, BT, D), dtype=f32, buffer=nl.shared_hbm)
    hw = nisa.dge_mode.none

    def split(dst, src):
        """dst [P, nt, F] (mdt) <- src [P, F] fp32 as hi (+ lo = src - hi)."""
        nisa.tensor_copy(dst=dst[:, 0, :], src=src, engine=nisa.engine.vector)
        if two:
            hf = nl.ndarray(src.shape, dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=hf, src=dst[:, 0, :], engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=dst[:, 1, :], data1=src, data2=hf, op=nl.subtract, engine=nisa.engine.vector)

    def transposed(src, P_, F_, eng=nisa.engine.vector):
        """[P_, nt, F_] -> SBUF [F_, nt * P_] (term t at columns t * P_)."""
        ps = nl.ndarray((F_, nt * P_), dtype=mdt, buffer=nl.psum)
        for t in range(nt):
            nisa.nc_transpose(dst=ps[:, t * P_:(t + 1) * P_], data=src[:, t, :], engine=nisa.engine.tensor)
        sb = nl.ndarray((F_, nt * P_), dtype=mdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sb, src=ps, engine=eng)
        return sb

    # queries: scaled fp32 -> terms -> qT [D, nt * Qp]
    q_sb = nl.ndarray((Qp, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q, dge_mode=hw)
    nisa.tensor_scalar(dst=q_sb, data=q_sb, op0=nl.multiply, operand0=float(scale))
    q_t = nl.ndarray((Qp, nt, D), dtype=mdt, buffer=nl.sbuf)
    split(q_t, q_sb)
    qT = transposed(q_t, Qp, D)
    b4 = nl.ndarray((Qp, 4), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b4, src=bnd[:, nl.ds(prg * 4, 4)], dge_mode=hw)

    def scores(s_ps, kT_, n_):
        for t in range(nt):
            nisa.nc_matmul(dst=s_ps, stationary=qT[:, t * Qp:(t + 1) * Qp], moving=kT_, accumulate=t > 0)


    # ---- the launch's new keys (all B rows; key column = launch row), from SBUF (written to the pool by the caller)
    kn_sb = nl.ndarray((B, 1, D), dtype=kdt, buffer=nl.sbuf)
    nisa.dma_copy(dst=kn_sb[:, 0, :], src=kn, dge_mode=hw)
    vn_sb = nl.ndarray((B, D), dtype=kdt, buffer=nl.sbuf)
    nisa.dma_copy(dst=vn_sb, src=vn, dge_mode=hw)
    knT_ps = nl.ndarray((D, B), dtype=kdt, buffer=nl.psum)
    nisa.nc_transpose(dst=knT_ps, data=kn_sb[:, 0, :], engine=nisa.engine.tensor)
    knT = nl.ndarray((D, B), dtype=kdt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=knT, src=knT_ps, engine=nisa.engine.vector)
    sn_ps = nl.ndarray((Qp, B), dtype=f32, buffer=nl.psum)
    scores(sn_ps, knT, B)
    sn = nl.ndarray((Qp, B), dtype=f32, buffer=nl.sbuf)
    m = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.range_select(dst=sn, on_true_tile=sn_ps, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                      bound0=b4[:, 2:3], bound1=b4[:, 3:4], reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=m,
                      reduce_op=nl.maximum, range_start=0, on_false_value=_FP32_MIN)
    nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=_M_FLOOR)
    negm = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
    l = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
    pf = nl.ndarray((Qp, B), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=pf, op=nl.exp, data=sn, bias=negm, reduce_op=nl.add, reduce_res=l,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    pn = nl.ndarray((Qp, B), dtype=mdt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pn, src=pf, engine=nisa.engine.vector)
    pnT_ps = nl.ndarray((B, Qp), dtype=mdt, buffer=nl.psum)
    nisa.nc_transpose(dst=pnT_ps, data=pn, engine=nisa.engine.tensor)
    pnT = nl.ndarray((B, Qp), dtype=mdt, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pnT, src=pnT_ps, engine=nisa.engine.vector)
    on_ps = nl.ndarray((Qp, D), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=on_ps, stationary=pnT, moving=vn_sb)
    o = nl.ndarray((Qp, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=on_ps, engine=nisa.engine.vector)

    # ---- pool chunks: runtime loop of chunk PAIRS (buffers A / B; chunk i + 1's page reads are issued before chunk
    # i's compute, so they overlap it; the loop's per-iteration DMA drain then finds them done)
    lohi = nl.ndarray((Qp, 2), dtype=f32, buffer=nl.sbuf)  # pool bounds relative to the current chunk
    nisa.tensor_copy(dst=lohi, src=b4[:, 0:2], engine=nisa.engine.vector)
    pid = nl.ndarray((1, NCH * VPPC), dtype=i32, buffer=nl.sbuf)  # this program's page ids; entries 0 .. VPPC - 1:
    nisa.dma_copy(dst=pid, src=tab.ap(pattern=[[NCH * VPPC, 1], [1, NCH * VPPC]], offset=prg * NCH * VPPC),
                  dge_mode=hw)  # the next chunk's (shifted by VPPC per chunk, on the idle Pool engine)
    pid2 = nl.ndarray((1, NCH * VPPC), dtype=i32, buffer=nl.sbuf)
    kv = [(nl.ndarray((PAGE, VPPC, D), dtype=kdt, buffer=nl.sbuf), nl.ndarray((PAGE, VPPC, D), dtype=kdt,
                                                                              buffer=nl.sbuf)) for _ in range(2)]
    tr = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tr, src=trips[0:1, 0:1], dge_mode=hw)
    reg = nisa.register_alloc()
    nisa.register_load(reg, tr)
    Kpg = K.reshape((K.shape[0] // PAGE, PAGE * D))
    Vpg = V.reshape((V.shape[0] // PAGE, PAGE * D))

    def load(kb, vb):
        for j in range(VPPC):  # whole 128-slot pages by HWDGE (page id as a scalar offset): K on SP, V on ACT
            for buf, src, eng in ((kb, Kpg, nisa.engine.sync), (vb, Vpg, nisa.engine.scalar)):
                nisa.dma_copy(dst=buf[:, j, :], src=src.ap(pattern=[[D, PAGE], [1, D]], offset=0,
                                                           scalar_offset=pid.ap(pattern=[[NCH * VPPC, 1], [1, 1]],
                                                                                offset=j),
                                                           indirect_dim=0),
                              dge_mode=nisa.dge_mode.hwdge, engine=eng)
        nisa.tensor_copy(dst=pid2[:, 0:(NCH - 1) * VPPC], src=pid[:, VPPC:NCH * VPPC], engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=pid[:, 0:(NCH - 1) * VPPC], src=pid2[:, 0:(NCH - 1) * VPPC], engine=nisa.engine.gpsimd)

    def chunk(kb, vb):
        kT_ps = nl.ndarray((D, W), dtype=kdt, buffer=nl.psum)
        for j in range(VPPC):
            nisa.nc_transpose(dst=kT_ps[:, j * PAGE:(j + 1) * PAGE], data=kb[:, j, :], engine=nisa.engine.tensor)
        kT = nl.ndarray((D, W), dtype=kdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kT, src=kT_ps, engine=nisa.engine.scalar)
        s_ps = nl.ndarray((Qp, W), dtype=f32, buffer=nl.psum)
        scores(s_ps, kT, W)
        s = nl.ndarray((Qp, W), dtype=f32, buffer=nl.sbuf)
        cm = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.range_select(dst=s, on_true_tile=s_ps, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                          bound0=lohi[:, 0:1], bound1=lohi[:, 1:2], reduce_cmd=nisa.reduce_cmd.reset_reduce,
                          reduce_res=cm, reduce_op=nl.maximum, range_start=0, on_false_value=_FP32_MIN)
        nisa.tensor_scalar(dst=lohi, data=lohi, op0=nl.subtract, operand0=float(W))
        # negm = -max(m, cm); alpha = exp(m - max); m = max
        nisa.tensor_scalar(dst=negm, data=cm, op0=nl.maximum, operand0=m, op1=nl.multiply, operand1=-1.0)
        alpha = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=alpha, op=nl.exp, data=m, bias=negm)
        nisa.tensor_scalar(dst=m, data=negm, op0=nl.multiply, operand0=-1.0)
        rs = nl.ndarray((Qp, 1), dtype=f32, buffer=nl.sbuf)
        p = nl.ndarray((Qp, W), dtype=mdt, buffer=nl.sbuf)
        nisa.activation(dst=p, op=nl.exp, data=s, bias=negm, reduce_op=nl.add, reduce_res=rs,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        nisa.scalar_tensor_tensor(dst=l, data=l, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=rs)
        pT_ps = nl.ndarray((PAGE, VPPC * Qp), dtype=mdt, buffer=nl.psum)
        for j in range(VPPC):
            nisa.nc_transpose(dst=pT_ps[:, j * Qp:(j + 1) * Qp], data=p[:, j * PAGE:(j + 1) * PAGE],
                              engine=nisa.engine.tensor)
        pT = nl.ndarray((PAGE, VPPC * Qp), dtype=mdt, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pT, src=pT_ps, engine=nisa.engine.vector)
        o_ps = nl.ndarray((Qp, D), dtype=f32, buffer=nl.psum)
        for j in range(VPPC):
            nisa.nc_matmul(dst=o_ps, stationary=pT[:, j * Qp:(j + 1) * Qp], moving=vb[:, j, :], accumulate=j > 0)
        nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=alpha, op1=nl.add, operand1=o_ps)

    def body(_):
        load(*kv[1])
        chunk(*kv[0])
        load(*kv[0])
        chunk(*kv[1])

    load(*kv[0])
    nl.fori_loop(0, reg, body)
    # o / l (rows without keys: l = 0 -> o = 0)
    nisa.tensor_scalar(dst=l, data=l, op0=nl.maximum, operand0=1e-30)
    nisa.reciprocal(dst=l, data=l)
    on = nl.ndarray((Qp, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=o, op0=nl.multiply, operand0=l)
    nisa.dma_copy(dst=out[prg], src=on, dge_mode=hw)
    return out


def verify_groups(rows):
    """rows: per launch row (padding rows excluded) (key, pos) -> group id per row (consecutive rows of one key at
    consecutive positions: a verify block; a plain decode row is its own group)."""
    gid, prev = [], None
    for key, pos in rows:
        if prev is not None and key == prev[0] and pos == prev[1] + 1:
            gid.append(gid[-1])
        else:
            gid.append(gid[-1] + 1 if gid else 0)
        prev = (key, pos)
    return gid


def verify_nch(B: int, n_prg: int = 2) -> int:
    """Static tab rows per program of a B-row launch: the balanced page split (<= B groups of <= 5 window pages; a
    program's share <= half + one group), in chunks of VPPC pages, read in pairs (+1: the last iteration's prefetch)."""
    pg = WINDOW // PAGE + 1
    n = -(-(-(-B * pg // n_prg) + pg) // VPPC)
    return 2 * (-(-n // 2)) + 1


def verify_prep(rows, B: int, tq: int, pad_page: int, n_prg: int = 2, window: int = WINDOW):
    """Host index tensors of local_verify_attn_kernel for one Tq = 1 launch (built once per step, shared by every local
    layer). rows: per real launch row b (rows past len(rows) are padding) (key, pos, page_of) with page_of(j) = the
    pool page of the row's positional page j (its lpages[j - lbase]); pad_page: any valid pool page (the scratch page),
    read by chunk entries past a program's pages (masked). Groups go to the program with fewer pages so far (balanced
    page reads). Returns dict(tab, bnd, trips) (torch)."""
    import torch

    assert len(rows) <= B and B * tq <= PAGE, (B, tq, len(rows))
    NCH = verify_nch(B, n_prg)
    gid = verify_groups([(k, p) for k, p, _ in rows])
    members = {}
    for b, g in enumerate(gid):
        members.setdefault(g, []).append(b)
    bnd = [[0.0, -1.0] * (2 * n_prg) for _ in range(B)]  # lo 0 > hi -1: no keys (padding rows; other program's)
    pages = [[] for _ in range(n_prg)]
    for bs in members.values():
        r0 = bs[0]
        p0 = rows[r0][1]
        k0 = max(0, p0 - (window - 1)) // PAGE
        p = min(range(n_prg), key=lambda i: len(pages[i]))
        cb = len(pages[p]) * PAGE - k0 * PAGE
        if p0 > 0:
            pages[p] += [rows[r0][2](j) for j in range(k0, (p0 - 1) // PAGE + 1)]
        for b in bs:
            bnd[b][4 * p:4 * p + 4] = [cb + max(0, rows[b][1] - (window - 1)), cb + p0 - 1, r0, b]
    nmax = max(-(-len(pg) // VPPC) for pg in pages)
    assert nmax < NCH, (nmax, NCH)
    tab = [int(x) for pg in pages for x in pg + [pad_page] * (NCH * VPPC - len(pg))]
    return dict(tab=torch.tensor(tab, dtype=torch.int32).view(n_prg * NCH, VPPC),
                bnd=torch.tensor(bnd, dtype=torch.float32).repeat_interleave(tq, 0),
                trips=torch.tensor([[-(-nmax // 2)]], dtype=torch.int32))  # chunk pairs


def _verify_core_ref(q, kn, vn, Kp, Vp, rows, B: int, scale: float, window: int = WINDOW):
    """The launch's local decode attention in torch fp32 (attn_body's math after its pool write: keys of earlier
    positions from the pool, the group's own tokens from kn / vn). q [B, tq, D], kn / vn [B, D] -> o [B, tq, D]."""
    import torch

    tq, D = q.shape[1], q.shape[2]
    o = torch.zeros(B, tq, D)
    gid = verify_groups([(k, p) for k, p, _ in rows])
    for b, (key, pos, page_of) in enumerate(rows):
        r0 = gid.index(gid[b])
        p0 = rows[r0][1]
        kp = list(range(max(0, pos - (window - 1)), p0))
        sl = torch.tensor([page_of(x // PAGE) * PAGE + x % PAGE for x in kp], dtype=torch.long)
        Kw = torch.cat([Kp.reshape(-1, D).index_select(0, sl).float(), kn[r0:b + 1].float()])
        Vw = torch.cat([Vp.reshape(-1, D).index_select(0, sl).float(), vn[r0:b + 1].float()])
        s = (q[b].float() @ Kw.t()) * scale
        o[b] = torch.softmax(s, -1) @ Vw
    return o


def verify_ok(B: int, tq: int, kvh: int, D: int) -> bool:
    """Launch shapes local_verify_attn_kernel serves (else the engine runs local_attn=nki's kernel)."""
    return kvh == 1 and D <= PAGE and B * tq <= PAGE


def local_verify_attn(q, k, v, Kp, Vp, prep, scale: float):
    """The engine call (attn_body, local_attn=nkiv, Tq = 1, after the launch's pool write): q [B, tq, D] (post-RoPE),
    k / v [B, 1, D] (the rows' new K / V), Kp / Vp [n_slots, 1, D] pools, prep = verify_prep(...) (host, per step) ->
    o [B, tq, D] fp32."""
    import torch

    B, tq, D = q.shape
    Kf, Vf = Kp.reshape(Kp.shape[0], D), Vp.reshape(Vp.shape[0], D)  # (bf16 on device; fp32 CPU tests: fp32 math)
    if Kf.dtype not in (torch.bfloat16, torch.float32):
        Kf, Vf = Kf.to(torch.bfloat16), Vf.to(torch.bfloat16)
    kn, vn = k.reshape(B, D).to(Kf.dtype), v.reshape(B, D).to(Vf.dtype)  # as the pool write rounds them
    args = dict(q=q.reshape(B * tq, D).float(), kn=kn, vn=vn, K=Kf, V=Vf, tab=prep["tab"], bnd=prep["bnd"],
                trips=prep["trips"])
    if q.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU engine tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(local_verify_attn_kernel))[2](**to_numpy(args), scale=scale)
        return torch.from_numpy(np.asarray(o).astype(np.float32)).sum(0).view(B, tq, D)
    if "verify" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["verify"] = wrap_nki(nki.jit(local_verify_attn_kernel))
    return _K["verify"][2](**args, scale=scale).sum(0).view(B, tq, D)
