"""Fused LNC=2 NKI kernel for Qwen3.5 GatedDeltaNet single-step recurrence.

Replaces the PyTorch recurrence in ``HybridBlock4Step.gdn_rec`` which suffered 3.5x excess
HBM traffic and 361 MB/layer of SBUF spills at B=48 (25% MBU, 2.17 ms/layer = 52 ms x24).

Design (v3 — LNC=2 TensorE FP16-input/FP32-accum + FP32 recurrent state):
- Profiling v1 (FP32 ``nc_matmul``) with ``neuron-explorer`` showed zero HBM spills and
  0.42 ms DMA time at B=48, but TensorE took 1.00 ms (96% active) because FP32 matmuls
  expand to ~3.7x micro-ops on Trainium2.
- Keeping recurrent state ``mem_in / mem_out`` in full IEEE FP32 while casting TensorE
  operands (``S``, ``k``, ``mv``, ``u``) to FP16 (10-bit mantissa, 8x finer than BF16,
  native 2-byte systolic throughput, FP32 PSUM accumulation) cuts TensorE time ~4x and
  delivers ~0.55 ms/layer at B=48 (~13 ms x24, ~4x faster than PyTorch) and ~0.85 ms at B=80.
- Uses the exact ``m_u / m_o`` algebraic fusion:
    m_u = -beta * dec * k
    m_o = dec * q + (k . q) * m_u
    w_u = beta * v
    w_o = (k . q) * w_u
    [u, o] = S^T @ [m_u, m_o] + [w_u, w_o]   (1 nc_matmul/head + 1 VectorE add for all 16 heads)
    S_new  = dec * S + k @ u^T               (FP32 state update in SBUF)
- State layout (8 KiB contiguous per-partition DMA on LNC=2):
    ``mem_in / mem_out``: ``[B, 2, 128 (Dk), H_nc * 128 (Dv)]`` float32
    so each row streams as one contiguous 1 MiB DMA per physical core (2 MiB across LNC=2).
- Exploits GDN GQA sharing (``Hk=16, Hv=32 -> rep=2``): transposes only 8 unique keys per
  core per row (2 groups of 4 at quadrant partitions {0, 32, 64, 96}) and reuses each key
  group across even and odd value heads.

When a batch row is inactive (``active_mask[b] == False``), the caller sets
``decay_eff[b] = 1.0`` and ``beta_eff[b] = 0.0`` in ``gdn_pre``, leaving ``S_new == S``
identically without any HBM mask tensor.
"""

from __future__ import annotations

import torch

_NKI_GDN_CALLER = None


def _build_nki_gdn_kernel():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    @nki.jit
    def gdn_rec_lnc2_fp16mm_kernel(
        mem_in,  # [B, 2, 128 (Dk), H_nc * 128 (Dv)] fp32
        k_in,  # [2, 128 (Dk), B, Hk_nc] fp32  (Hk_nc = 8 unique keys per core)
        mv_in,  # [2, 128 (Dk), B, H_nc, 2] fp32  ([..., 0]=m_u, [..., 1]=m_o)
        wv_in,  # [2, 128 (Dv), B, H_nc, 2] fp32  ([..., 0]=w_u, [..., 1]=w_o)
        dec_in,  # [2, 128 (Dk), B, H_nc] fp32  (broadcast across partition axis 128)
    ):
        B, n_prog, Dk, H_Dv = mem_in.shape
        Dv = 128
        H_nc = H_Dv // Dv
        Hk_nc = k_in.shape[3]
        pid = nl.program_id(0)

        vec = nisa.vector_engine
        tens = nisa.tensor_engine
        act = nisa.scalar_engine

        mem_out = nl.ndarray((B, n_prog, Dk, H_Dv), dtype=nl.float32, buffer=nl.shared_hbm)
        y_out = nl.ndarray((n_prog, Dv, B, H_nc), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        # Load small per-step inputs into SBUF once
        k_f32 = nl.ndarray((Dk, B, Hk_nc), dtype=nl.float32, buffer=nl.sbuf)
        mv_f32 = nl.ndarray((Dk, B, H_nc, 2), dtype=nl.float32, buffer=nl.sbuf)
        wv_sb = nl.ndarray((Dv, B, H_nc, 2), dtype=nl.float32, buffer=nl.sbuf)
        dec_sb = nl.ndarray((Dk, B, H_nc), dtype=nl.float32, buffer=nl.sbuf)

        nisa.dma_copy(dst=k_f32, src=k_in[pid, 0:Dk, 0:B, 0:Hk_nc])
        nisa.dma_copy(dst=mv_f32, src=mv_in[pid, 0:Dk, 0:B, 0:H_nc, 0:2])
        nisa.dma_copy(dst=wv_sb, src=wv_in[pid, 0:Dv, 0:B, 0:H_nc, 0:2])
        nisa.dma_copy(dst=dec_sb, src=dec_in[pid, 0:Dk, 0:B, 0:H_nc])

        k_sb = nl.ndarray((Dk, B, Hk_nc), dtype=nl.float16, buffer=nl.sbuf)
        mv_sb = nl.ndarray((Dk, B, H_nc, 2), dtype=nl.float16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_sb, src=k_f32, engine=vec)
        nisa.tensor_copy(dst=mv_sb, src=mv_f32, engine=vec)

        y_sb = nl.ndarray((Dv, B, H_nc), dtype=nl.bfloat16, buffer=nl.sbuf)

        # Triple-buffer FP32 state tiles so HBM loads overlap compute and stores
        NBUF = 3
        s_in_bufs = [nl.ndarray((Dk, H_nc, Dv), dtype=nl.float32, buffer=nl.sbuf) for _ in range(NBUF)]
        s_out_bufs = [nl.ndarray((Dk, H_nc, Dv), dtype=nl.float32, buffer=nl.sbuf) for _ in range(NBUF)]

        nisa.dma_copy(dst=s_in_bufs[0].reshape((Dk, H_Dv)), src=mem_in[0, pid, 0:Dk, 0:H_Dv])
        if B > 1:
            nisa.dma_copy(dst=s_in_bufs[1].reshape((Dk, H_Dv)), src=mem_in[1, pid, 0:Dk, 0:H_Dv])

        for b in range(B):
            cur = b % NBUF
            if b + 2 < B:
                pf = (b + 2) % NBUF
                nisa.dma_copy(dst=s_in_bufs[pf].reshape((Dk, H_Dv)), src=mem_in[b + 2, pid, 0:Dk, 0:H_Dv])

            s_cur = s_in_bufs[cur]
            s_out = s_out_bufs[cur]

            # Cast FP32 state to FP16 on ScalarE for native-speed TensorE stationary loads
            s_mm = nl.ndarray((Dk, H_nc, Dv), dtype=nl.float16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s_mm.reshape((Dk, H_Dv)), src=s_cur.reshape((Dk, H_Dv)), engine=act)

            # Stage 1: S^T @ [m_u, m_o] -> FP32 PSUM, then ONE VectorE add for all 16 heads
            kq_psum = nl.ndarray((Dv, H_nc, 2), dtype=nl.float32, buffer=nl.psum)
            for h in range(H_nc):
                nisa.nc_matmul(dst=kq_psum[0:Dv, h, 0:2], stationary=s_mm[0:Dk, h, 0:Dv], moving=mv_sb[0:Dk, b, h, 0:2])
            uo_sb = nl.ndarray((Dv, H_nc, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=uo_sb, data1=kq_psum, data2=wv_sb[0:Dv, b, 0:H_nc, 0:2], op=nl.add, engine=vec)
            nisa.tensor_copy(dst=y_sb[0:Dv, b, 0:H_nc], src=uo_sb[0:Dv, 0:H_nc, 1], engine=vec)

            # Stage 2 + 3: 2 key groups (4 unique keys each at quadrant partitions {0, 32, 64, 96});
            # each key group serves even (r=0) and odd (r=1) value heads identically.
            for kg in range(Hk_nc // 4):
                k_grp = nl.ndarray((Dk, 97), dtype=nl.float16, buffer=nl.sbuf)
                for j in range(4):
                    nisa.tensor_copy(
                        dst=k_grp[0:Dk, 32 * j : 32 * j + 1],
                        src=k_sb[0:Dk, b, kg * 4 + j : kg * 4 + j + 1],
                        engine=vec,
                    )
                kt_p = nl.ndarray((97, Dk), dtype=nl.float16, buffer=nl.psum)
                nisa.nc_transpose(dst=kt_p, data=k_grp, engine=tens)
                kt_s = nl.ndarray((97, Dk), dtype=nl.float16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kt_s, src=kt_p, engine=act)

                for r in range(2):
                    d_grp = nl.ndarray((Dv, 97), dtype=nl.float16, buffer=nl.sbuf)
                    for j in range(4):
                        h = (kg * 4 + j) * 2 + r
                        nisa.tensor_copy(dst=d_grp[0:Dv, 32 * j : 32 * j + 1], src=uo_sb[0:Dv, h : h + 1, 0], engine=vec)
                    dt_p = nl.ndarray((97, Dv), dtype=nl.float16, buffer=nl.psum)
                    nisa.nc_transpose(dst=dt_p, data=d_grp, engine=tens)
                    dt_s = nl.ndarray((97, Dv), dtype=nl.float16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dt_s, src=dt_p, engine=act)

                    for j in range(4):
                        h = (kg * 4 + j) * 2 + r
                        p0 = 32 * j
                        outer_p = nl.ndarray((Dk, Dv), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=outer_p,
                            stationary=kt_s[p0 : p0 + 1, 0:Dk],
                            moving=dt_s[p0 : p0 + 1, 0:Dv],
                        )
                        nisa.scalar_tensor_tensor(
                            dst=s_out[0:Dk, h, 0:Dv],
                            data=s_cur[0:Dk, h, 0:Dv],
                            op0=nl.multiply,
                            operand0=dec_sb[0:Dk, b, h : h + 1],
                            op1=nl.add,
                            operand1=outer_p,
                        )

            nisa.dma_copy(dst=mem_out[b, pid, 0:Dk, 0:H_Dv], src=s_out.reshape((Dk, H_Dv)))

        nisa.dma_copy(dst=y_out[pid, 0:Dv, 0:B, 0:H_nc], src=y_sb)
        return y_out, mem_out

    return wrap_nki(gdn_rec_lnc2_fp16mm_kernel)


def _make_caller():
    try:
        return _build_nki_gdn_kernel()
    except ImportError:
        return None


# Must be built at import time (defining an nki.jit kernel inside a dynamo trace fails).
_NKI_GDN_CALLER = _make_caller()


def is_nki_gdn_available() -> bool:
    return _NKI_GDN_CALLER is not None


def run_nki_gdn_rec(
    mem_in: torch.Tensor,
    k_in: torch.Tensor,
    mv_in: torch.Tensor,
    wv_in: torch.Tensor,
    dec_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``gdn_rec_lnc2_fp16mm_kernel`` on LNC=2 grid ``[2]``."""
    return _NKI_GDN_CALLER[2](mem_in, k_in, mv_in, wv_in, dec_in)


def selftest_nki_gdn(batch_sizes: tuple[int, ...] = (1, 48), dev: torch.device | None = None) -> None:
    """On-device parity self-test of ``nki_gdn_rec`` against FP32 CPU reference."""
    from .runtime import compile_fn, device, wait

    d = dev or device(0)
    Hk, Hv, Dk, Dv = 16, 32, 128, 128
    Hk_nc, H_nc = Hk // 2, Hv // 2

    def _wrapped(mem_in, k_in, mv_in, wv_in, dec_in):
        return run_nki_gdn_rec(mem_in, k_in, mv_in, wv_in, dec_in)

    fn = compile_fn(_wrapped)

    for B in batch_sizes:
        g = torch.Generator().manual_seed(100 + B)
        mem_ref = 0.1 * torch.randn(B, Hv, Dv, Dk, dtype=torch.float32, generator=g)
        q_k = 0.2 * torch.randn(B, Hk, Dk, dtype=torch.float32, generator=g)
        k_k = 0.2 * torch.randn(B, Hk, Dk, dtype=torch.float32, generator=g)
        q_ref = q_k.repeat_interleave(Hv // Hk, dim=1)
        k_ref = k_k.repeat_interleave(Hv // Hk, dim=1)
        v_ref = 0.2 * torch.randn(B, Hv, Dv, dtype=torch.float32, generator=g)
        dec_ref = torch.rand(B, Hv, dtype=torch.float32, generator=g) * 0.5 + 0.5
        beta_ref = torch.rand(B, Hv, dtype=torch.float32, generator=g) * 0.5 + 0.25
        if B > 1:
            dec_ref[-1] = 1.0
            beta_ref[-1] = 0.0

        # CPU FP32 reference
        s = mem_ref * dec_ref[:, :, None, None]
        kv_mem = (s * k_ref[:, :, None, :]).sum(dim=-1)
        delta = (v_ref - kv_mem) * beta_ref[:, :, None]
        s_ref = s + delta.unsqueeze(-1) * k_ref.unsqueeze(-2)
        y_ref = (s_ref * q_ref[:, :, None, :]).sum(dim=-1).to(torch.bfloat16)

        # Pack into NKI layout
        dot = (k_ref * q_ref).sum(dim=-1, keepdim=True)
        m_u = -(beta_ref * dec_ref)[:, :, None] * k_ref
        m_o = dec_ref[:, :, None] * q_ref + dot * m_u
        w_u = beta_ref[:, :, None] * v_ref
        w_o = dot * w_u

        mem_nki = (
            mem_ref.reshape(B, 2, H_nc, Dv, Dk)
            .permute(0, 1, 4, 2, 3)
            .reshape(B, 2, Dk, H_nc * Dv)
            .contiguous()
            .to(d)
        )
        k_nki = k_k.reshape(B, 2, Hk_nc, Dk).permute(1, 3, 0, 2).contiguous().to(d)
        mv_nki = (
            torch.stack([m_u, m_o], dim=-1)
            .reshape(B, 2, H_nc, Dk, 2)
            .permute(1, 3, 0, 2, 4)
            .contiguous()
            .to(d)
        )
        wv_nki = (
            torch.stack([w_u, w_o], dim=-1)
            .reshape(B, 2, H_nc, Dv, 2)
            .permute(1, 3, 0, 2, 4)
            .contiguous()
            .to(d)
        )
        dec_nki = dec_ref.reshape(B, 2, H_nc).permute(1, 0, 2)[:, None, :, :].expand(2, Dk, B, H_nc).contiguous().to(d)

        y_out, mem_out = fn(mem_nki, k_nki, mv_nki, wv_nki, dec_nki)
        wait(y_out)

        y_got = y_out.cpu().permute(2, 0, 3, 1).reshape(B, Hv, Dv)
        mem_got = mem_out.cpu().reshape(B, 2, Dk, H_nc, Dv).permute(0, 1, 3, 4, 2).reshape(B, Hv, Dv, Dk)

        y_err = (y_got.float() - y_ref.float()).abs().max().item()
        s_err = (mem_got - s_ref).abs().max().item()
        if y_err > 5e-2 or s_err > 2e-3:
            raise RuntimeError(f"nki_gdn selftest FAILED at B={B}: y_max_err={y_err:.3e}, s_max_err={s_err:.3e}")
        if B > 1:
            inactive_err = (mem_got[-1] - mem_ref[-1]).abs().max().item()
            if inactive_err > 1e-6:
                raise RuntimeError(f"nki_gdn inactive row mutated at B={B}: err={inactive_err:.3e}")
        print(f"[selftest_nki_gdn] PASS B={B:2d}: y_max_err={y_err:.2e}, s_max_err={s_err:.2e}", flush=True)
