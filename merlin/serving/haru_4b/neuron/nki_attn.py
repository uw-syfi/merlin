"""Fused LNC=2 NKI Flash-Decoding GQA kernel for Haru-4B full-attention layers.

Replaces the PyTorch full-attention KV read + softmax in ``HybridBlock4Step`` which suffered
3.82 ms/layer of fused-layer SBUF spills plus 2.89 ms/layer (739 MB spills, 39% MBU) in
standalone ``attn_kv`` at B=48, max_seq=4096 (total 6.71 ms/layer = 53.6 ms x8).

Design (v3 — 128x128 Quadrant-Packed Full-S Softmax + 2 MiB Contiguous DMAs):
- On LNC=2 (``grid=[2]``), each physical NeuronCore owns ``Hkv_nc = 2`` KV heads (= 8 Q heads).
- Full-S contiguous 16 KiB/partition HBM layouts (exact same total bytes as ``[B, 4, 4096, 256]``):
    * ``k_cache``: ``[B, 2 (pid), 2 (hkv_nc), 128 (d_tile), 2 (d_half) * S]`` BF16
      (one 2.0 MiB contiguous DMA loads all K for ``(b, kv)``; zero K transpose).
    * ``v_cache``: ``[B, 2 (pid), 2 (hkv_nc), 128 (s_tile), (S // 128) * 256 (hd)]`` BF16
      (one 2.0 MiB contiguous DMA loads all V for ``(b, kv)``; token ``t`` sits at
      transposed slot ``(t % 128) * (S // 128) + (t // 128)`` so ``attn_pre`` still updates
      it with a single ``scatter_`` call).
- Why quadrant-packing matters: running softmax on ``[4, 4096]`` used only 4/128 VectorE
  partitions (3.1%) and bottlenecked at 3.86 ms VectorE time at B=80. Computing ``K^T @ Q``
  directly into ``[128 (s_tile), 32 (tiles), 4 (rep)]``, permuting to ``[128, 4, 32]``, and
  running ONE ``[128, 128]`` ``nc_transpose`` places each of the 4 query heads onto its own
  32-partition quadrant ``[4*32, 128 (s_tile)]``, cutting VectorE/ScalarE softmax and
  probability transpose time by ~30x so execution runs near HBM/TensorE roofline.
- New ``(k, v)`` at ``pos[b]`` are written into the caches before launching this kernel,
  so causal masking is simply ``slot <= pos[b]``.
"""

from __future__ import annotations

import torch

_NKI_ATTN_CALLER = None
S_TILE = 128


def _build_nki_attn_kernel():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    @nki.jit
    def gqa_decode_lnc2_v3_kernel(
        q_in,  # [2 (pid), 128 (d_tile), B, 2 (hkv_nc), 2 (d_half), 4 (rep)] bf16 (pre-scaled by 1/sqrt(hd))
        k_cache,  # [B, 2 (pid), 2 (hkv_nc), 128 (d_tile), 2 * S] bf16
        v_cache,  # [B, 2 (pid), 2 (hkv_nc), 128 (s_tile), (S // 128) * 256] bf16
        pos_in,  # [128, B] fp32  (pos[b] broadcast across all 128 partitions)
        slots_q_in,  # [128 (4 quadrants x 32 tiles), 128 (s_tile)] fp32
    ):
        B, n_prog, Hkv_nc, D_tile, two_S = k_cache.shape
        S = two_S // 2
        rep = 4
        hd = 256
        n_tiles = S // S_TILE  # 32 (exact quadrant height!)
        v_free = n_tiles * hd  # 8192
        pid = nl.program_id(0)

        vec = nisa.vector_engine
        tens = nisa.tensor_engine
        act = nisa.scalar_engine

        o_out = nl.ndarray((B, n_prog, Hkv_nc, rep, hd), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        # Load small metadata + all Q for this core once
        pos_sb = nl.ndarray((128, B), dtype=nl.float32, buffer=nl.sbuf)
        slots_q_sb = nl.ndarray((128, S_TILE), dtype=nl.float32, buffer=nl.sbuf)
        q_all = nl.ndarray((D_tile, B, Hkv_nc, 2, rep), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=pos_sb, src=pos_in[0:128, 0:B])
        nisa.dma_copy(dst=slots_q_sb, src=slots_q_in[0:128, 0:S_TILE])
        nisa.dma_copy(dst=q_all, src=q_in[pid, 0:D_tile, 0:B, 0:Hkv_nc, 0:2, 0:rep])

        ones_1x32 = nl.ndarray((1, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_1x32, value=1.0)

        # Double-buffer full-S K [128, 2*S] (2 MiB) and V [128, 32*256] (2 MiB) = 8 MiB SBUF
        k_bufs = [nl.ndarray((D_tile, two_S), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
        v_bufs = [nl.ndarray((S_TILE, v_free), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]

        o_sb = nl.ndarray((rep, B, Hkv_nc, hd), dtype=nl.bfloat16, buffer=nl.sbuf)

        # Prefetch first (b=0, kv=0)
        nisa.dma_copy(dst=k_bufs[0], src=k_cache[0, pid, 0, 0:D_tile, 0:two_S])
        nisa.dma_copy(dst=v_bufs[0], src=v_cache[0, pid, 0, 0:S_TILE, 0:v_free])

        total_pairs = B * Hkv_nc

        for b in range(B):
            pos_b = pos_sb[0:128, b : b + 1]
            # Causal mask on all 128x128 elements in ONE 128-cycle VectorE instruction (shared by both KV heads!)
            is_masked = nl.ndarray((128, S_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=is_masked, data=slots_q_sb, op0=nl.greater, operand0=pos_b, engine=vec)

            for kv in range(Hkv_nc):
                idx = b * Hkv_nc + kv
                cur = idx % 2
                nxt = (idx + 1) % 2
                if idx + 1 < total_pairs:
                    nb = (idx + 1) // Hkv_nc
                    nkv = (idx + 1) % Hkv_nc
                    nisa.dma_copy(dst=k_bufs[nxt], src=k_cache[nb, pid, nkv, 0:D_tile, 0:two_S])
                    nisa.dma_copy(dst=v_bufs[nxt], src=v_cache[nb, pid, nkv, 0:S_TILE, 0:v_free])

                k_cur = k_bufs[cur]
                v_cur = v_bufs[cur]
                q0 = q_all[0:D_tile, b, kv, 0, 0:rep]
                q1 = q_all[0:D_tile, b, kv, 1, 0:rep]

                # 1. K^T @ Q -> scores_T [128 (s_tile), 32 (tiles), 4 (rep)] FP32
                scores_t = nl.ndarray((S_TILE, n_tiles, rep), dtype=nl.float32, buffer=nl.sbuf)
                for t in range(n_tiles):
                    s0 = t * S_TILE
                    sp = nl.ndarray((S_TILE, rep), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=sp, stationary=k_cur[0:D_tile, s0 : s0 + S_TILE], moving=q0)
                    nisa.nc_matmul(dst=sp, stationary=k_cur[0:D_tile, S + s0 : S + s0 + S_TILE], moving=q1)
                    nisa.tensor_copy(dst=scores_t[0:S_TILE, t, 0:rep], src=sp, engine=act)

                # Permute free dims (32, 4) -> (4, 32) in 4 copies, then ONE [128, 128] transpose
                # so each query head r owns quadrant [32*r : 32*(r+1), 128 (s_tile)]!
                scores_tr = nl.ndarray((S_TILE, rep, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                for r in range(rep):
                    nisa.tensor_copy(dst=scores_tr[0:S_TILE, r, 0:n_tiles], src=scores_t[0:S_TILE, 0:n_tiles, r], engine=vec)

                scores_q_p = nl.ndarray((128, S_TILE), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=scores_q_p, data=scores_tr.reshape((S_TILE, 128)), engine=tens)

                # 2. Full 128x128 vectorized causal mask + softmax (all 128 partitions active!)
                scores_masked = nl.ndarray((128, S_TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(
                    dst=scores_masked,
                    data=is_masked,
                    op0=nl.multiply,
                    operand0=-1.0e30,
                    op1=nl.add,
                    operand1=scores_q_p,
                )

                m_tile = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=m_tile, op=nl.maximum, data=scores_masked, axis=1, engine=vec)

                # Reduce all 4 quadrants [128, 1] -> [1, 4, 32] -> 4 scalar maxes -> broadcast back to [128, 1]
                # Every op starts at partition 0 (zero cross-quadrant AP conflicts).
                mt_p = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=mt_p, data=m_tile, engine=tens)
                mt_s = nl.ndarray((1, rep, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=mt_s.reshape((1, 128)), src=mt_p, engine=act)

                neg_m_row = nl.ndarray((1, rep, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                for r in range(rep):
                    m_r = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=m_r, op=nl.maximum, data=mt_s[0:1, r, 0:n_tiles], axis=1, engine=vec)
                    neg_mr = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_mr, data=m_r, op0=nl.multiply, operand0=-1.0, engine=vec)
                    mb_p = nl.ndarray((1, n_tiles), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=mb_p, stationary=neg_mr, moving=ones_1x32)
                    nisa.tensor_copy(dst=neg_m_row[0:1, r, 0:n_tiles], src=mb_p, engine=act)

                neg_m_p = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=neg_m_p, data=neg_m_row.reshape((1, 128)), engine=tens)
                neg_m_bcast = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=neg_m_bcast, src=neg_m_p, engine=act)

                p_f32 = nl.ndarray((128, S_TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=p_f32, op=nl.exp, data=scores_masked, bias=neg_m_bcast)

                l_tile = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=l_tile, op=nl.add, data=p_f32, axis=1, engine=vec)

                lt_p = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=lt_p, data=l_tile, engine=tens)
                lt_s = nl.ndarray((1, rep, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=lt_s.reshape((1, 128)), src=lt_p, engine=act)

                inv_l_row = nl.ndarray((1, rep, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                for r in range(rep):
                    l_r = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=l_r, op=nl.add, data=lt_s[0:1, r, 0:n_tiles], axis=1, engine=vec)
                    inv_lr = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=inv_lr, data=l_r)
                    lb_p = nl.ndarray((1, n_tiles), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=lb_p, stationary=inv_lr, moving=ones_1x32)
                    nisa.tensor_copy(dst=inv_l_row[0:1, r, 0:n_tiles], src=lb_p, engine=act)

                inv_l_p = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=inv_l_p, data=inv_l_row.reshape((1, 128)), engine=tens)
                inv_l_bcast = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=inv_l_bcast, src=inv_l_p, engine=act)

                p_bf16 = nl.ndarray((128, S_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=p_bf16, data=p_f32, op0=nl.multiply, operand0=inv_l_bcast, engine=vec)

                # 3. ONE single [128, 128] transpose of p_bf16 -> [128 (s_tile), 4 (rep), 32 (tiles)],
                #    permute to [128, 32, 4] in 4 copies, then 32 back-to-back stall-free P @ V matmuls!
                p_tr_p = nl.ndarray((S_TILE, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=p_tr_p, data=p_bf16, engine=tens)
                p_tr_s = nl.ndarray((S_TILE, rep, n_tiles), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=p_tr_s.reshape((S_TILE, 128)), src=p_tr_p, engine=act)

                p_t = nl.ndarray((S_TILE, n_tiles, rep), dtype=nl.bfloat16, buffer=nl.sbuf)
                for r in range(rep):
                    nisa.tensor_copy(dst=p_t[0:S_TILE, 0:n_tiles, r], src=p_tr_s[0:S_TILE, r, 0:n_tiles], engine=vec)

                pv_p = nl.ndarray((rep, hd), dtype=nl.float32, buffer=nl.psum)
                for t in range(n_tiles):
                    nisa.nc_matmul(dst=pv_p, stationary=p_t[0:S_TILE, t, 0:rep], moving=v_cur[0:S_TILE, t * hd : (t + 1) * hd])

                nisa.tensor_copy(dst=o_sb[0:rep, b, kv, 0:hd], src=pv_p, engine=vec)

        for b in range(B):
            for kv in range(Hkv_nc):
                nisa.dma_copy(dst=o_out[b, pid, kv, 0:rep, 0:hd], src=o_sb[0:rep, b, kv, 0:hd])

        return o_out

    return wrap_nki(gqa_decode_lnc2_v3_kernel)


def _make_caller():
    try:
        return _build_nki_attn_kernel()
    except ImportError:
        return None


_NKI_ATTN_CALLER = _make_caller()


def is_nki_attn_available() -> bool:
    return _NKI_ATTN_CALLER is not None


def run_nki_gqa_decode(
    q_in: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_in: torch.Tensor,
    slots_q_in: torch.Tensor,
) -> torch.Tensor:
    """Launch ``gqa_decode_lnc2_v3_kernel`` on LNC=2 grid ``[2]``."""
    return _NKI_ATTN_CALLER[2](q_in, k_cache, v_cache, pos_in, slots_q_in)


def make_slots_q(max_seq: int = 4096) -> torch.Tensor:
    """Build static ``[128 (4 quadrants x 32 tiles), 128 (s_tile)]`` FP32 slot-index table."""
    n_tiles = max_seq // S_TILE
    assert n_tiles == 32, f"Expected max_seq=4096 (32 tiles of 128), got max_seq={max_seq}"
    # Tile t (0..31), s_in (0..127) -> token index t * 128 + s_in, repeated for all 4 quadrants
    base = torch.arange(max_seq, dtype=torch.float32).reshape(n_tiles, S_TILE)
    return base.repeat(4, 1).contiguous()


def pack_v_for_nki(v_ref: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, 4, S, 256]`` V cache into ``[B, 2, 2, 128 (s_tile), (S//128)*256]``."""
    B, nkv, S, hd = v_ref.shape
    n_tiles = S // S_TILE
    return (
        v_ref.reshape(B, 2, nkv // 2, n_tiles, S_TILE, hd)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(B, 2, nkv // 2, S_TILE, n_tiles * hd)
        .contiguous()
    )


def selftest_nki_attn(
    batch_sizes: tuple[int, ...] = (1, 48), max_seq: int = 4096, dev: torch.device | None = None
) -> None:
    """On-device parity self-test of ``nki_gqa_decode`` against FP32 CPU reference."""
    from .runtime import compile_fn, device, wait

    d = dev or device(0)
    nkv, rep, hd = 4, 4, 256
    scale = hd**-0.5

    def _wrapped(q_in, k_cache, v_cache, pos_in, slots_q_in):
        return run_nki_gqa_decode(q_in, k_cache, v_cache, pos_in, slots_q_in)

    fn = compile_fn(_wrapped)
    slots_q_dev = make_slots_q(max_seq).to(d)

    for B in batch_sizes:
        g = torch.Generator().manual_seed(200 + B)
        q_ref = (0.3 * torch.randn(B, nkv, rep, hd, generator=g)).to(torch.bfloat16)
        k_ref = (0.3 * torch.randn(B, nkv, max_seq, hd, generator=g)).to(torch.bfloat16)
        v_ref = (0.3 * torch.randn(B, nkv, max_seq, hd, generator=g)).to(torch.bfloat16)
        pos_ref = torch.randint(0, max_seq, (B,), generator=g)
        pos_ref[0] = 0
        if B > 1:
            pos_ref[1] = 127
        if B > 2:
            pos_ref[2] = 128
        if B > 3:
            pos_ref[-1] = max_seq - 1

        # CPU FP32 reference
        slots_1d = torch.arange(max_seq)
        mask = slots_1d[None, :] <= pos_ref[:, None]
        scores = torch.matmul(q_ref.float(), k_ref.float().transpose(2, 3)) * scale
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_ref = torch.matmul(probs, v_ref.float()).to(torch.bfloat16)

        # Pack NKI layouts
        q_scaled = (q_ref.float() * scale).to(torch.bfloat16)
        q_nki = q_scaled.reshape(B, 2, 2, rep, 2, 128).permute(1, 5, 0, 2, 4, 3).contiguous().to(d)
        k_nki = (
            k_ref.reshape(B, 2, 2, max_seq, 2, 128)
            .permute(0, 1, 2, 5, 4, 3)
            .reshape(B, 2, 2, 128, 2 * max_seq)
            .contiguous()
            .to(d)
        )
        v_nki = pack_v_for_nki(v_ref).to(d)
        pos_nki = pos_ref.float()[None, :].expand(128, B).contiguous().to(d)

        o_dev = fn(q_nki, k_nki, v_nki, pos_nki, slots_q_dev)
        wait(o_dev)

        o_got = o_dev.cpu().reshape(B, nkv, rep, hd)
        max_err = (o_got.float() - o_ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            o_got.float().reshape(-1), o_ref.float().reshape(-1), dim=0
        ).item()
        if max_err > 5e-2 or cos < 0.999:
            raise RuntimeError(f"nki_attn selftest FAILED at B={B}: max_err={max_err:.3e}, cos={cos:.6f}")
        print(f"[selftest_nki_attn] PASS B={B:2d}: max_err={max_err:.2e}, cos={cos:.6f}", flush=True)
