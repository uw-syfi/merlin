"""Fused LNC=2 NKI kernels for VibeVoice Codec 3-block high-rate stages (C in {32, 64, 128, 256}).

Per-stage profiling of VibeVoice Codec at B=24 showed Stages 0..3 (C=32/T=3200, C=64/T=1600,
C=128/T=800, C=256/T=200; 3 CodecBlocks each in both Encoder and Decoder = 24 blocks total)
consumed 43.5 ms out of 59.0 ms (74% of total Codec latency).

Design (v2 — Full 128-Partition Batch-Packing + ScalarE rsqrt + Fused 3-Block SBUF):
- Splits batch rows across LNC=2 (``grid=[2]``) and packs ``G = 128 // C`` batch rows onto
  all 128 partitions simultaneously (``G=4`` for ``C=32``, ``G=2`` for ``C=64``, ``G=1`` for
  ``C=128``), giving 100% VectorE/ScalarE utilization even on narrow channels.
- Uses block-diagonal ``[128, 128]`` ``ones_blk`` for batched RMSNorm and zero-padded
  ``[128, 128]`` FFN weight slices so every tensor starts at partition 0 (zero cross-quadrant
  partition offset conflicts).
- Uses ScalarE ``nisa.activation(op=nl.rsqrt)`` (42+ dB BF16 SNR, avoiding slow GpSimd rsqrt).
- Fuses all 3 consecutive ``CodecBlock``s completely in SBUF per ``T_TILE=400`` tile
  (``C=256, T=200`` runs as a single tile split across two 128-ch halves), keeping the
  3x ``[C, 6]`` causal conv states on-chip across tiles.
"""

from __future__ import annotations

import torch

_NKI_CODEC_STAGE3_CALLER = None
_NKI_CODEC_STAGE3_C256_CALLER = None
T_TILE = 400
K_CONV = 7
CTX = K_CONV - 1  # 6


def _build_nki_codec_kernels():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    @nki.jit
    def codec_stage3_packed_v2_kernel(
        x_in,  # [B_grp, 2, 128 (G*C), T] bf16  (B = 2 * B_grp * G)
        state_in,  # [B_grp, 2, 3, 128 (G*C), 6] bf16
        ones_blk_in,  # [128, 128] bf16  (G diagonal blocks of ones(C, C))
        norm_w_in,  # [128, 3] fp32  (replicated G times along partition dim)
        conv_w_in,  # [128, 3, 7] fp32
        conv_b_in,  # [128, 3] fp32
        gamma_in,  # [128, 3] fp32
        ffn_norm_w_in,  # [128, 3] fp32
        w1_blk_in,  # [128, 3, G, n_h, 128] bf16  (row g has w1_t at partitions g*C:(g+1)*C, else 0)
        b1_in,  # [128, 3, n_h] fp32
        w2_blk_in,  # [128, 3, G, n_h, 128] bf16  (row g has w2_t at cols g*C:(g+1)*C, else 0)
        b2_in,  # [128, 3] fp32
        ffn_gamma_in,  # [128, 3] fp32
    ):
        B_grp, n_prog, P, T = x_in.shape
        G = w1_blk_in.shape[2]
        n_h = w1_blk_in.shape[3]
        C = 128 // G
        n_tiles = T // T_TILE
        inv_c = 1.0 / float(C)
        eps = 1.0e-5
        pid = nl.program_id(0)

        vec = nisa.vector_engine

        x_out = nl.ndarray((B_grp, n_prog, P, T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        state_out = nl.ndarray((B_grp, n_prog, 3, P, CTX), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        # Load small shared weights into SBUF once
        ones_blk = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        norm_w = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)
        conv_w = nl.ndarray((P, 3, K_CONV), dtype=nl.float32, buffer=nl.sbuf)
        conv_b = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)
        gamma = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)
        ffn_norm_w = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)
        w1_blk = nl.ndarray((P, 3, G, n_h, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        b1 = nl.ndarray((128, 3, n_h), dtype=nl.float32, buffer=nl.sbuf)
        w2_blk = nl.ndarray((128, 3, G, n_h, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        b2 = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)
        ffn_gamma = nl.ndarray((P, 3), dtype=nl.float32, buffer=nl.sbuf)

        nisa.dma_copy(dst=ones_blk, src=ones_blk_in[0:P, 0:P])
        nisa.dma_copy(dst=norm_w, src=norm_w_in[0:P, 0:3])
        nisa.dma_copy(dst=conv_w, src=conv_w_in[0:P, 0:3, 0:K_CONV])
        nisa.dma_copy(dst=conv_b, src=conv_b_in[0:P, 0:3])
        nisa.dma_copy(dst=gamma, src=gamma_in[0:P, 0:3])
        nisa.dma_copy(dst=ffn_norm_w, src=ffn_norm_w_in[0:P, 0:3])
        nisa.dma_copy(dst=w1_blk, src=w1_blk_in[0:P, 0:3, 0:G, 0:n_h, 0:128])
        nisa.dma_copy(dst=b1, src=b1_in[0:128, 0:3, 0:n_h])
        nisa.dma_copy(dst=w2_blk, src=w2_blk_in[0:128, 0:3, 0:G, 0:n_h, 0:P])
        nisa.dma_copy(dst=b2, src=b2_in[0:P, 0:3])
        nisa.dma_copy(dst=ffn_gamma, src=ffn_gamma_in[0:P, 0:3])

        def rms_norm_packed(x_bf16, w_col):
            # Batched RMSNorm for all G rows packed on 128 partitions simultaneously!
            x_f32 = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=x_f32, src=x_bf16, engine=vec)
            x_sq = nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=x_sq, op=nl.square, data=x_f32)
            ss_p = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ss_p, stationary=ones_blk, moving=x_sq)
            ms = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ms, data=ss_p, op0=nl.multiply, operand0=inv_c, op1=nl.add, operand1=eps, engine=vec)
            inv_rms = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=inv_rms, op=nl.rsqrt, data=ms)
            normed_bf = nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=normed_bf, data1=x_f32, data2=inv_rms, op=nl.multiply, engine=vec)
            out_bf = nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=out_bf, data=normed_bf, op0=nl.multiply, operand0=w_col, engine=vec)
            return out_bf

        for bg in range(B_grp):
            ctx = [nl.ndarray((P, CTX), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(3)]
            for k in range(3):
                nisa.dma_copy(dst=ctx[k], src=state_in[bg, pid, k, 0:P, 0:CTX])

            x_bufs = [nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
            nisa.dma_copy(dst=x_bufs[0], src=x_in[bg, pid, 0:P, 0:T_TILE])

            for ti in range(n_tiles):
                cur = ti % 2
                nxt = (ti + 1) % 2
                if ti + 1 < n_tiles:
                    t_next = (ti + 1) * T_TILE
                    nisa.dma_copy(dst=x_bufs[nxt], src=x_in[bg, pid, 0:P, t_next : t_next + T_TILE])

                x_cur = x_bufs[cur]

                for k in range(3):
                    xn = rms_norm_packed(x_cur, norm_w[0:P, k : k + 1])

                    x_ext = nl.ndarray((P, T_TILE + CTX), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=x_ext[0:P, 0:CTX], src=ctx[k], engine=vec)
                    nisa.tensor_copy(dst=x_ext[0:P, CTX : T_TILE + CTX], src=xn, engine=vec)
                    nisa.tensor_copy(dst=ctx[k], src=x_ext[0:P, T_TILE : T_TILE + CTX], engine=vec)

                    acc = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=acc,
                        data=x_ext[0:P, 0:T_TILE],
                        op0=nl.multiply,
                        operand0=conv_w[0:P, k, 0:1],
                        op1=nl.add,
                        operand1=conv_b[0:P, k : k + 1],
                        engine=vec,
                    )
                    for tap in range(1, K_CONV):
                        acc_next = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=acc_next,
                            data=x_ext[0:P, tap : tap + T_TILE],
                            op0=nl.multiply,
                            operand0=conv_w[0:P, k, tap : tap + 1],
                            op1=nl.add,
                            operand1=acc,
                        )
                        acc = acc_next

                    x1 = nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(
                        dst=x1,
                        data=acc,
                        op0=nl.multiply,
                        operand0=gamma[0:P, k : k + 1],
                        op1=nl.add,
                        operand1=x_cur,
                    )

                    xfn = rms_norm_packed(x1, ffn_norm_w[0:P, k : k + 1])

                    # FFN across all G packed batch rows into ONE [128, T_TILE] PSUM tile (zero quadrant copies!)
                    ffn_p = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.psum)
                    for g in range(G):
                        for hi in range(n_h):
                            h_p = nl.ndarray((128, T_TILE), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=h_p, stationary=w1_blk[0:P, k, g, hi, 0:128], moving=xfn)
                            h_b = nl.ndarray((128, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
                            nisa.tensor_scalar(
                                dst=h_b, data=h_p, op0=nl.add, operand0=b1[0:128, k, hi : hi + 1], engine=vec
                            )
                            h_act = nl.ndarray((128, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
                            nisa.activation(dst=h_act, op=nl.gelu, data=h_b)
                            nisa.nc_matmul(dst=ffn_p, stationary=w2_blk[0:128, k, g, hi, 0:P], moving=h_act)

                    ffn_b = nl.ndarray((P, T_TILE), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ffn_b, data=ffn_p, op0=nl.add, operand0=b2[0:P, k : k + 1], engine=vec)

                    x_next = nl.ndarray((P, T_TILE), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(
                        dst=x_next,
                        data=ffn_b,
                        op0=nl.multiply,
                        operand0=ffn_gamma[0:P, k : k + 1],
                        op1=nl.add,
                        operand1=x1,
                    )
                    x_cur = x_next

                t0 = ti * T_TILE
                nisa.dma_copy(dst=x_out[bg, pid, 0:P, t0 : t0 + T_TILE], src=x_cur)

            for k in range(3):
                nisa.dma_copy(dst=state_out[bg, pid, k, 0:P, 0:CTX], src=ctx[k])

        return x_out, state_out

    @nki.jit
    def codec_stage3_c256_v2_kernel(
        x_in,  # [B, 2, 128, T] bf16  (C=256 split as [2, 128], T=200 <= 512)
        state_in,  # [B, 3, 2, 128, 6] bf16
        norm_w_in,  # [128, 3, 2] fp32
        conv_w_in,  # [128, 3, 2, 7] fp32
        conv_b_in,  # [128, 3, 2] fp32
        gamma_in,  # [128, 3, 2] fp32
        ffn_norm_w_in,  # [128, 3, 2] fp32
        w1_t_in,  # [128, 3, 2, 8, 128] bf16
        b1_in,  # [128, 3, 8] fp32
        w2_t_in,  # [128, 3, 8, 2, 128] bf16
        b2_in,  # [128, 3, 2] fp32
        ffn_gamma_in,  # [128, 3, 2] fp32
    ):
        B, n_c, C_tile, T = x_in.shape
        n_h = 8
        inv_c = 1.0 / 256.0
        eps = 1.0e-5

        pid = nl.program_id(0)
        b_per_core = B // 2
        b_start = pid * b_per_core

        vec = nisa.vector_engine

        x_out = nl.ndarray((B, n_c, C_tile, T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        state_out = nl.ndarray((B, 3, n_c, C_tile, CTX), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        norm_w = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)
        conv_w = nl.ndarray((C_tile, 3, n_c, K_CONV), dtype=nl.float32, buffer=nl.sbuf)
        conv_b = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)
        gamma = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)
        ffn_norm_w = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)
        b1 = nl.ndarray((C_tile, 3, n_h), dtype=nl.float32, buffer=nl.sbuf)
        b2 = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)
        ffn_gamma = nl.ndarray((C_tile, 3, n_c), dtype=nl.float32, buffer=nl.sbuf)

        nisa.dma_copy(dst=norm_w, src=norm_w_in[0:C_tile, 0:3, 0:n_c])
        nisa.dma_copy(dst=conv_w, src=conv_w_in[0:C_tile, 0:3, 0:n_c, 0:K_CONV])
        nisa.dma_copy(dst=conv_b, src=conv_b_in[0:C_tile, 0:3, 0:n_c])
        nisa.dma_copy(dst=gamma, src=gamma_in[0:C_tile, 0:3, 0:n_c])
        nisa.dma_copy(dst=ffn_norm_w, src=ffn_norm_w_in[0:C_tile, 0:3, 0:n_c])
        nisa.dma_copy(dst=b1, src=b1_in[0:C_tile, 0:3, 0:n_h])
        nisa.dma_copy(dst=b2, src=b2_in[0:C_tile, 0:3, 0:n_c])
        nisa.dma_copy(dst=ffn_gamma, src=ffn_gamma_in[0:C_tile, 0:3, 0:n_c])

        w1_t = nl.ndarray((C_tile, 3, n_c, n_h, C_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        w2_t = nl.ndarray((C_tile, 3, n_h, n_c, C_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w1_t, src=w1_t_in[0:C_tile, 0:3, 0:n_c, 0:n_h, 0:C_tile])
        nisa.dma_copy(dst=w2_t, src=w2_t_in[0:C_tile, 0:3, 0:n_h, 0:n_c, 0:C_tile])

        ones_128 = nl.ndarray((C_tile, C_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=ones_128, value=1.0)

        def rms_norm_256(x0, x1, w0, w1):
            xf0 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
            xf1 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xf0, src=x0, engine=vec)
            nisa.tensor_copy(dst=xf1, src=x1, engine=vec)
            sq0 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            sq1 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sq0, op=nl.square, data=xf0)
            nisa.activation(dst=sq1, op=nl.square, data=xf1)
            ss_p = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ss_p, stationary=ones_128, moving=sq0)
            nisa.nc_matmul(dst=ss_p, stationary=ones_128, moving=sq1)
            ms = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ms, data=ss_p, op0=nl.multiply, operand0=inv_c, op1=nl.add, operand1=eps, engine=vec)
            inv_rms = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=inv_rms, op=nl.rsqrt, data=ms)
            n0 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            n1 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=n0, data1=xf0, data2=inv_rms, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=n1, data1=xf1, data2=inv_rms, op=nl.multiply, engine=vec)
            o0 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            o1 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o0, data=n0, op0=nl.multiply, operand0=w0, engine=vec)
            nisa.tensor_scalar(dst=o1, data=n1, op0=nl.multiply, operand0=w1, engine=vec)
            return o0, o1

        for lb in range(b_per_core):
            b = b_start + lb
            x0 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            x1 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=x0, src=x_in[b, 0, 0:C_tile, 0:T])
            nisa.dma_copy(dst=x1, src=x_in[b, 1, 0:C_tile, 0:T])

            for k in range(3):
                xn0, xn1 = rms_norm_256(x0, x1, norm_w[0:C_tile, k, 0:1], norm_w[0:C_tile, k, 1:2])

                xs = [xn0, xn1]
                x_prev = [x0, x1]
                x_mid = []
                for ci in range(2):
                    st_c = nl.ndarray((C_tile, CTX), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=st_c, src=state_in[b, k, ci, 0:C_tile, 0:CTX])
                    x_ext = nl.ndarray((C_tile, T + CTX), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=x_ext[0:C_tile, 0:CTX], src=st_c, engine=vec)
                    nisa.tensor_copy(dst=x_ext[0:C_tile, CTX : T + CTX], src=xs[ci], engine=vec)
                    nisa.dma_copy(dst=state_out[b, k, ci, 0:C_tile, 0:CTX], src=x_ext[0:C_tile, T : T + CTX])

                    acc = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=acc,
                        data=x_ext[0:C_tile, 0:T],
                        op0=nl.multiply,
                        operand0=conv_w[0:C_tile, k, ci, 0:1],
                        op1=nl.add,
                        operand1=conv_b[0:C_tile, k, ci : ci + 1],
                        engine=vec,
                    )
                    for tap in range(1, K_CONV):
                        acc_next = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=acc_next,
                            data=x_ext[0:C_tile, tap : tap + T],
                            op0=nl.multiply,
                            operand0=conv_w[0:C_tile, k, ci, tap : tap + 1],
                            op1=nl.add,
                            operand1=acc,
                        )
                        acc = acc_next

                    xm = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(
                        dst=xm,
                        data=acc,
                        op0=nl.multiply,
                        operand0=gamma[0:C_tile, k, ci : ci + 1],
                        op1=nl.add,
                        operand1=x_prev[ci],
                    )
                    x_mid.append(xm)

                xfn0, xfn1 = rms_norm_256(
                    x_mid[0], x_mid[1], ffn_norm_w[0:C_tile, k, 0:1], ffn_norm_w[0:C_tile, k, 1:2]
                )

                ffn_p0 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.psum)
                ffn_p1 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.psum)
                for hi in range(n_h):
                    h_p = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=h_p, stationary=w1_t[0:C_tile, k, 0, hi, 0:C_tile], moving=xfn0)
                    nisa.nc_matmul(dst=h_p, stationary=w1_t[0:C_tile, k, 1, hi, 0:C_tile], moving=xfn1)
                    h_b = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=h_b, data=h_p, op0=nl.add, operand0=b1[0:C_tile, k, hi : hi + 1], engine=vec)
                    h_act = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.activation(dst=h_act, op=nl.gelu, data=h_b)
                    nisa.nc_matmul(dst=ffn_p0, stationary=w2_t[0:C_tile, k, hi, 0, 0:C_tile], moving=h_act)
                    nisa.nc_matmul(dst=ffn_p1, stationary=w2_t[0:C_tile, k, hi, 1, 0:C_tile], moving=h_act)

                fb0 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
                fb1 = nl.ndarray((C_tile, T), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=fb0, data=ffn_p0, op0=nl.add, operand0=b2[0:C_tile, k, 0:1], engine=vec)
                nisa.tensor_scalar(dst=fb1, data=ffn_p1, op0=nl.add, operand0=b2[0:C_tile, k, 1:2], engine=vec)

                xn_out0 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
                xn_out1 = nl.ndarray((C_tile, T), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(
                    dst=xn_out0,
                    data=fb0,
                    op0=nl.multiply,
                    operand0=ffn_gamma[0:C_tile, k, 0:1],
                    op1=nl.add,
                    operand1=x_mid[0],
                )
                nisa.scalar_tensor_tensor(
                    dst=xn_out1,
                    data=fb1,
                    op0=nl.multiply,
                    operand0=ffn_gamma[0:C_tile, k, 1:2],
                    op1=nl.add,
                    operand1=x_mid[1],
                )
                x0, x1 = xn_out0, xn_out1

            nisa.dma_copy(dst=x_out[b, 0, 0:C_tile, 0:T], src=x0)
            nisa.dma_copy(dst=x_out[b, 1, 0:C_tile, 0:T], src=x1)

        return x_out, state_out

    return wrap_nki(codec_stage3_packed_v2_kernel), wrap_nki(codec_stage3_c256_v2_kernel)


def _make_callers():
    try:
        return _build_nki_codec_kernels()
    except ImportError:
        return None, None


_NKI_CODEC_STAGE3_CALLER, _NKI_CODEC_STAGE3_C256_CALLER = _make_callers()


def is_nki_codec_available() -> bool:
    return _NKI_CODEC_STAGE3_CALLER is not None and _NKI_CODEC_STAGE3_C256_CALLER is not None


def pack_stage3_weights(stage_blocks) -> tuple[torch.Tensor, ...]:
    """Pack a 3-block VibeVoice stage (``C in {32, 64, 128}``) into 128-partition packed NKI tensors."""
    assert len(stage_blocks) == 3
    C = stage_blocks[0].norm.weight.shape[0]
    assert C in (32, 64, 128)
    G = 128 // C
    n_h = (4 * C) // 128

    ones_blk = torch.zeros(128, 128, dtype=torch.bfloat16)
    for g in range(G):
        ones_blk[g * C : (g + 1) * C, g * C : (g + 1) * C] = 1.0

    norm_w = torch.stack([b.norm.weight.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()
    conv_w = torch.stack([b.conv.weight[:, 0, :].float() for b in stage_blocks], dim=1).repeat(G, 1, 1).contiguous()
    conv_b = torch.stack([b.conv.bias.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()
    gamma = torch.stack([b.gamma.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()
    ffn_norm_w = torch.stack([b.ffn_norm.weight.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()

    # w1_blk: [128, 3, G, n_h, 128], zero outside row g's [g*C : (g+1)*C] slice
    w1_raw = torch.stack([b.fc1.weight.to(torch.bfloat16).T.reshape(C, n_h, 128) for b in stage_blocks], dim=1)
    w1_blk = torch.zeros(128, 3, G, n_h, 128, dtype=torch.bfloat16)
    for g in range(G):
        w1_blk[g * C : (g + 1) * C, :, g, :, :] = w1_raw
    w1_blk = w1_blk.contiguous()

    b1 = torch.stack([b.fc1.bias.float().reshape(n_h, 128).T for b in stage_blocks], dim=1).contiguous()

    # w2_blk: [128, 3, G, n_h, 128], zero outside row g's output cols [g*C : (g+1)*C]
    w2_raw = torch.stack(
        [b.fc2.weight.to(torch.bfloat16).T.reshape(n_h, 128, C).permute(1, 0, 2) for b in stage_blocks], dim=1
    )
    w2_blk = torch.zeros(128, 3, G, n_h, 128, dtype=torch.bfloat16)
    for g in range(G):
        w2_blk[:, :, g, :, g * C : (g + 1) * C] = w2_raw
    w2_blk = w2_blk.contiguous()

    b2 = torch.stack([b.fc2.bias.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()
    ffn_gamma = torch.stack([b.ffn_gamma.float() for b in stage_blocks], dim=1).repeat(G, 1).contiguous()
    return (ones_blk, norm_w, conv_w, conv_b, gamma, ffn_norm_w, w1_blk, b1, w2_blk, b2, ffn_gamma)


def pack_stage3_c256_weights(stage_blocks) -> tuple[torch.Tensor, ...]:
    """Pack a 3-block ``C=256`` VibeVoice stage into NKI weight tensors (2 halves of 128)."""
    assert len(stage_blocks) == 3
    assert stage_blocks[0].norm.weight.shape[0] == 256
    norm_w = torch.stack([b.norm.weight.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    conv_w = torch.stack(
        [b.conv.weight[:, 0, :].float().reshape(2, 128, K_CONV).permute(1, 0, 2) for b in stage_blocks], dim=1
    ).contiguous()
    conv_b = torch.stack([b.conv.bias.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    gamma = torch.stack([b.gamma.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    ffn_norm_w = torch.stack([b.ffn_norm.weight.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    w1_t = torch.stack(
        [b.fc1.weight.to(torch.bfloat16).T.reshape(2, 128, 8, 128).permute(1, 0, 2, 3) for b in stage_blocks], dim=1
    ).contiguous()
    b1 = torch.stack([b.fc1.bias.float().reshape(8, 128).T for b in stage_blocks], dim=1).contiguous()
    w2_t = torch.stack(
        [b.fc2.weight.to(torch.bfloat16).T.reshape(8, 128, 2, 128).permute(1, 0, 2, 3) for b in stage_blocks], dim=1
    ).contiguous()
    b2 = torch.stack([b.fc2.bias.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    ffn_gamma = torch.stack([b.ffn_gamma.float().reshape(2, 128).T for b in stage_blocks], dim=1).contiguous()
    return (norm_w, conv_w, conv_b, gamma, ffn_norm_w, w1_t, b1, w2_t, b2, ffn_gamma)


def run_nki_codec_stage3(
    x_in: torch.Tensor,
    state_in: torch.Tensor,
    *weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``codec_stage3_packed_v2_kernel`` on LNC=2 grid ``[2]`` (pads B to multiple of ``2*G``)."""
    b, C, T = x_in.shape
    G = 128 // C
    unit = 2 * G
    pad = (unit - (b % unit)) % unit
    if pad:
        x_p = torch.cat([x_in, x_in[-1:].expand(pad, C, T)], dim=0)
        st_p = torch.cat([state_in, state_in[-1:].expand(pad, 3, C, CTX)], dim=0)
    else:
        x_p, st_p = x_in, state_in
    b_tot = b + pad
    b_grp = b_tot // unit
    # Pack [b_tot, C, T] -> [b_grp, 2, G, C, T] -> [b_grp, 2, 128, T]
    x_pack = x_p.reshape(b_grp, 2, 128, T).contiguous()
    # Pack [b_tot, 3, C, 6] -> [b_grp, 2, G, 3, C, 6] -> [b_grp, 2, 3, G*C, 6]
    st_pack = st_p.reshape(b_grp, 2, G, 3, C, CTX).permute(0, 1, 3, 2, 4, 5).reshape(b_grp, 2, 3, 128, CTX).contiguous()
    y_pack, s_pack = _NKI_CODEC_STAGE3_CALLER[2](x_pack, st_pack, *weights)
    y_out = y_pack.reshape(b_tot, C, T)
    s_out = s_pack.reshape(b_grp, 2, 3, G, C, CTX).permute(0, 1, 3, 2, 4, 5).reshape(b_tot, 3, C, CTX)
    if pad:
        return y_out[:b].contiguous(), s_out[:b].contiguous()
    return y_out.contiguous(), s_out.contiguous()


def run_nki_codec_stage3_c256(
    x_in: torch.Tensor,
    state_in: torch.Tensor,
    *weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``codec_stage3_c256_v2_kernel`` on LNC=2 grid ``[2]`` (pads odd B by 1)."""
    b = x_in.shape[0]
    if b % 2 == 1:
        x_pad = torch.cat([x_in, x_in[-1:]], dim=0).contiguous()
        st_pad = torch.cat([state_in, state_in[-1:]], dim=0).contiguous()
        y_pad, s_pad = _NKI_CODEC_STAGE3_C256_CALLER[2](x_pad, st_pad, *weights)
        return y_pad[:b].contiguous(), s_pad[:b].contiguous()
    return _NKI_CODEC_STAGE3_C256_CALLER[2](x_in, state_in, *weights)


def selftest_nki_codec(batch_sizes: tuple[int, ...] = (1, 24), dev: torch.device | None = None) -> None:
    """On-device parity self-test of both NKI codec stage kernels on Stages 0, 1, 2, 3."""
    from ..codec import CodecBlock
    from .runtime import compile_fn, device, wait

    d = dev or device(0)

    def _wrapped(x_in, state_in, *weights):
        return run_nki_codec_stage3(x_in, state_in, *weights)

    def _wrapped_256(x_in, state_in, *weights):
        return run_nki_codec_stage3_c256(x_in, state_in, *weights)

    fn = compile_fn(_wrapped)
    fn256 = compile_fn(_wrapped_256)

    for C, T in ((32, 3200), (64, 1600), (128, 800), (256, 200)):
        torch.manual_seed(300 + C)
        blocks = [CodecBlock(C, 1e-5).eval() for _ in range(3)]
        for blk in blocks:
            with torch.no_grad():
                blk.conv.weight.normal_(0, 0.2)
                blk.conv.bias.normal_(0, 0.05)
                blk.gamma.uniform_(0.5, 1.5)
                blk.ffn_gamma.uniform_(0.5, 1.5)
                blk.fc1.weight.normal_(0, 0.05)
                blk.fc1.bias.normal_(0, 0.02)
                blk.fc2.weight.normal_(0, 0.05)
                blk.fc2.bias.normal_(0, 0.02)
            blk.to(torch.bfloat16)

        w_dev = tuple(w.to(d) for w in (pack_stage3_c256_weights(blocks) if C == 256 else pack_stage3_weights(blocks)))

        for B in batch_sizes:
            g = torch.Generator().manual_seed(400 + C + B)
            x_ref = (0.5 * torch.randn(B, C, T, generator=g)).to(torch.bfloat16)
            st_ref = [(0.5 * torch.randn(B, C, CTX, generator=g)).to(torch.bfloat16) for _ in range(3)]

            with torch.no_grad():
                y_ref = x_ref
                new_st_ref = []
                for blk, st in zip(blocks, st_ref):
                    y_ref, ns = blk(y_ref, st)
                    new_st_ref.append(ns)
                st_out_ref = torch.stack(new_st_ref, dim=1)

            if C == 256:
                x_dev = x_ref.reshape(B, 2, 128, T).contiguous().to(d)
                st_dev = torch.stack(st_ref, dim=1).reshape(B, 3, 2, 128, CTX).contiguous().to(d)
                y_dev, st_got_dev = fn256(x_dev, st_dev, *w_dev)
                wait(y_dev)
                y_got = y_dev.cpu().reshape(B, C, T)
                st_got = st_got_dev.cpu().reshape(B, 3, C, CTX)
            else:
                x_dev = x_ref.contiguous().to(d)
                st_dev = torch.stack(st_ref, dim=1).contiguous().to(d)
                y_dev, st_got_dev = fn(x_dev, st_dev, *w_dev)
                wait(y_dev)
                y_got = y_dev.cpu()
                st_got = st_got_dev.cpu()

            snr = 10.0 * torch.log10(
                y_ref.float().pow(2).sum() / (y_got.float() - y_ref.float()).pow(2).sum().clamp_min(1e-12)
            ).item()
            st_snr = 10.0 * torch.log10(
                st_out_ref.float().pow(2).sum() / (st_got.float() - st_out_ref.float()).pow(2).sum().clamp_min(1e-12)
            ).item()
            st_err = (st_got.float() - st_out_ref.float()).abs().max().item()
            if snr < 35.0 or st_snr < 35.0:
                raise RuntimeError(
                    f"nki_codec FAILED C={C},T={T},B={B}: snr={snr:.1f} dB, st_snr={st_snr:.1f} dB, st_err={st_err:.3e}"
                )
            print(
                f"[selftest_nki_codec] PASS C={C:3d} T={T:4d} B={B:2d}: SNR={snr:.1f} dB, st_SNR={st_snr:.1f} dB (max={st_err:.2e})",
                flush=True,
            )
