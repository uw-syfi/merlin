"""The batched drafter's ring attention as one NKI kernel per draft layer (C32): attn_draft's C1 kernel with a static loop
over the DP-local ring slots.

Per draft layer and rank, slot b's N query tokens x gq heads per KV head (Q = N * gq: 24 at C32) attend slot b's ring
segment (positions b * RS .. (b + 1) * RS of the flattened rings; RS = window + 128, a multiple of 128) and the block's own N
keys (causal). A ring entry is valid iff its stored position RP < apos[b] and RP > qpos[b, n] - window. Proposal rows are in
slot order (row b = slot b), so a slot's segment sits at a static offset. The two programs split the slots.

It replaces the torch einsums, which took ~13.5 ms per step at 32 slots x 4,096 (two tiny batched matmuls per slot and
layer) and compiled to ~51 MiB per drafter program (code and DMA rings). The DMAs keep the default descriptor mode:
compile-time descriptors for 16 rings of 32,768 would cost more HBM in every drafter program than they save in time.
"""
from __future__ import annotations

from merlin.serving.ergo.neuron.ops.attn_draft import NEG, PAGE, _State

_K = {}
CPU_CALLS = [0]


def ring_attn_b_kernel(qT, qTf, KT, V, rp, apos, lo, knT, vn, bbias):
    """qT [D, B*kvh*Q] bf16 / qTf fp32 (scaled q; column (b*kvh + c)*Q + n*gq + g); KT [kvh, D, B*RS] bf16 (the kt=1 K
    ring); V [B*RS, kvh*D] bf16; rp [128, B*nT] fp32 (rp[p, b*nT + t] = RP[b*RS + t*128 + p]); apos [128, B] fp32;
    lo [128, B*Q] fp32 (qpos - window per slot and column); knT [B, kvh, D, 128] fp32 / vn [B, 128, kvh*D] fp32 (each
    slot's block keys / values, zero past N); bbias [128, Q] fp32 (the block tile's causal mask, every slot).
    Returns o [B*kvh*Q, D] fp32 (normalised)."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, CQ = qT.shape
    kvh, _, T = KT.shape
    B = apos.shape[1]
    Q = CQ // (B * kvh)
    RS = T // B
    nT = RS // PAGE
    CHT = max(1, 2048 // (4 * Q) - 1)  # ring tiles per chunk: chunk scores (+ the block tile) in one PSUM bank
    assert nT * PAGE == RS and B * RS == T and Q <= PAGE and 2 * Q * 4 <= 2048, (T, B, Q)
    f32, bf16 = nl.float32, nl.bfloat16
    _, n_prg, prg = get_verified_program_sharding_info("ring_attn_b", (0, 1), 2)
    out = nl.ndarray((CQ, D), dtype=f32, buffer=nl.shared_hbm)
    bb_sb = nl.ndarray((PAGE, Q), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(bb_sb, bbias)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    ones_sq = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_sq, value=1.0)
    chunks = [(t0, min(nT, t0 + CHT)) for t0 in range(0, nT, CHT)]
    for b in range(B):
        if b % n_prg != prg:  # (programs split the slots: kvh is 1 per rank at C32)
            continue
        ap = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(ap, apos[:, b:b + 1])
        lo_sb = nl.ndarray((PAGE, Q), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(lo_sb, lo[:, b * Q:(b + 1) * Q])
        for c in range(kvh):
            col0 = (b * kvh + c) * Q
            q_sb = nl.ndarray((D, Q), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(q_sb, qT[:, col0:col0 + Q])
            qf_sb = nl.ndarray((D, Q), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(qf_sb, qTf[:, col0:col0 + Q])
            kn_sb = nl.ndarray((D, PAGE), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(kn_sb, knT[b, c])
            vn_sb = nl.ndarray((PAGE, D), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(vn_sb, vn[b][:, c * D:(c + 1) * D])
            st = _State(nl, nisa, Q, D)
            for ci, (t0, t1) in enumerate(chunks):  # online softmax across the chunks (the block tile in the last)
                n = t1 - t0
                last = ci == len(chunks) - 1
                G = n + (1 if last else 0)
                g0 = b * RS + t0 * PAGE  # the slot's segment: a static offset
                kt_sb = nl.ndarray((D, n * PAGE), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(kt_sb, KT[c][:, g0:g0 + n * PAGE])
                v_sb = nl.ndarray((PAGE, n, D), dtype=bf16, buffer=nl.sbuf)  # v_sb[p, t] = V[g0 + t*128 + p]
                nisa.dma_copy(dst=v_sb, src=V.ap(pattern=[[kvh * D, PAGE], [PAGE * kvh * D, n], [1, D]],
                                                 offset=g0 * kvh * D + c * D))
                rp_sb = nl.ndarray((PAGE, n), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(rp_sb, rp[:, b * nT + t0:b * nT + t1])
                bias = nl.ndarray((PAGE, G, Q), dtype=f32, buffer=nl.sbuf)
                c1 = nl.ndarray((PAGE, n), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=c1, data=rp_sb, op0=nl.less, operand0=ap)
                c2 = nl.ndarray((PAGE, n, Q), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=c2, data1=rp_sb.expand_dim(2).broadcast(2, Q),
                                   data2=lo_sb.expand_dim(1).broadcast(1, n), op=nl.greater,
                                   engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=c2, data1=c2, data2=c1.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                                   engine=nisa.engine.vector)
                nisa.tensor_scalar(dst=bias[:, 0:n, :], data=c2, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                                   operand1=-NEG)  # (valid - 1) * -NEG = 0 / NEG
                if last:
                    nisa.tensor_copy(dst=bias[:, n, :], src=bb_sb, engine=nisa.engine.scalar)
                s_ps = nl.ndarray((PAGE, G * Q), dtype=f32, buffer=nl.psum)
                for t in range(n):
                    nisa.nc_matmul(dst=s_ps[:, t * Q:(t + 1) * Q], stationary=kt_sb[:, t * PAGE:(t + 1) * PAGE],
                                   moving=q_sb)
                if last:
                    nisa.nc_matmul(dst=s_ps[:, n * Q:G * Q], stationary=kn_sb, moving=qf_sb)
                P = st.softmax_step(s_ps, None, None, G, ones_row, bias=bias, pdt=f32)
                pb = nl.ndarray((PAGE, n, Q), dtype=bf16, buffer=nl.sbuf)  # ring P in bf16 (torch's pmat.to(mm))
                nisa.tensor_copy(dst=pb, src=P[:, 0:n, :], engine=nisa.engine.vector)
                po = nl.ndarray((D, Q), dtype=f32, buffer=nl.psum)
                for t in range(n):
                    nisa.nc_matmul(dst=po, stationary=v_sb[:, t, :], moving=pb[:, t, :], accumulate=t > 0)
                if last:
                    nisa.nc_matmul(dst=po, stationary=vn_sb, moving=P[:, n, :], accumulate=True)
                st.add_output(po)
            lt = nl.ndarray((PAGE, Q), dtype=f32, buffer=nl.psum)  # column sums of the per-partition l, broadcast
            nisa.nc_matmul(dst=lt, stationary=ones_sq, moving=st.l)
            lsafe = nl.ndarray((D, Q), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=lsafe, data=lt[0:D, :], op0=nl.maximum, operand0=1e-30)
            nisa.reciprocal(dst=lsafe, data=lsafe)
            on = nl.ndarray((D, Q), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=on, data1=st.o, data2=lsafe, op=nl.multiply, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out.ap(pattern=[[1, D], [D, Q]], offset=col0 * D), src=on)
    return out


def ring_attn_b_args(qg, RK, RV, RP, kk, v, apos, qpos, window: int, scale: float):
    """prop_layers_b's tensors -> ring_attn_b_kernel kwargs (torch; in-region on device). qg [B, N, kvh, gq, D] fp32
    (q-normed, RoPE'd, unscaled), rows in slot order; RK [kvh, D, B*RS] (kt=1) bf16; RV [B*RS, kvh, D] bf16; RP [B*RS]
    positions; kk / v [B, N, kvh, D] fp32; apos [B]; qpos [B, N]."""
    import torch

    B, N, kvh, gq, D = qg.shape
    Q = N * gq
    T = RP.shape[0]
    RS = T // B
    PG = 128
    q = (qg.float() * scale).permute(0, 2, 1, 3, 4).reshape(B * kvh * Q, D)  # rows (b*kvh + c)*Q + n*gq + g
    qT = q.t().contiguous()
    dev = qg.device
    rp = RP.reshape(B, RS // PG, PG).permute(2, 0, 1).reshape(PG, T // PG).float().contiguous()  # [128, B*nT]
    ap = apos.reshape(1, B).float().expand(PG, B).contiguous()
    lo = (qpos.reshape(B, N, 1).float() - window).expand(B, N, gq).reshape(1, B * Q).expand(PG, B * Q).contiguous()
    knT = torch.zeros(B, kvh, D, PG, device=dev)
    knT[..., :N] = kk.float().permute(0, 2, 3, 1)
    vn = torch.zeros(B, PG, kvh * D, device=dev)
    vn[:, :N] = v.float().reshape(B, N, kvh * D)
    tok = torch.arange(N, device=dev).repeat_interleave(gq)
    key = torch.arange(PG, device=dev)
    bb = torch.where((key[:, None] <= tok[None, :]) & (key[:, None] < N), 0.0, NEG)  # [128, Q]
    return dict(qT=qT.to(torch.bfloat16), qTf=qT, KT=RK.to(torch.bfloat16).contiguous(),
                V=RV.to(torch.bfloat16).reshape(T, kvh * D), rp=rp, apos=ap, lo=lo, knT=knT, vn=vn,
                bbias=bb.float().contiguous())


def ring_attn_b(qg, RK, RV, RP, kk, v, apos, qpos, window: int, scale: float):
    """-> oo [B, N, kvh, gq, D] fp32 = per slot b: softmax(q.K * scale + mask) . V over slot b's ring segment (positions
    in (qpos - window, apos)) and its block's own keys (causal), as prop_layers_b's torch einsums (rows in slot order)."""
    import torch

    B, N, kvh, gq, D = qg.shape
    args = ring_attn_b_args(qg, RK, RV, RP, kk, v, apos, qpos, window, scale)
    if qg.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU tests: the NKI simulator
        import nki
        import numpy as np

        from merlin.serving.ergo.neuron.ops.attn_decode import to_numpy
        CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(ring_attn_b_kernel))[2](**to_numpy(args))
        o = torch.from_numpy(np.asarray(o).astype(np.float32))
    else:
        if "ring_b" not in _K:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            _K["ring_b"] = wrap_nki(nki.jit(ring_attn_b_kernel))
        o = _K["ring_b"][2](**args)
    return o.view(B, kvh, N, gq, D).permute(0, 2, 1, 3, 4).contiguous()


def self_test(RK, RV, N: int, gq: int, window: int, tol: float = 2e-2) -> float:
    """The kernel on this rank's device at the served shapes against the torch reference on the host, before anything is
    served. Uses the drafter's own (empty) ring tensors of one layer and leaves them zeroed. Slots hold short, full and
    wrapped rings with free and stale entries. Raises on a mismatch."""
    import torch

    from merlin.serving.ergo.neuron.ops.attn_draft import ring_attn_ref

    kvh, D, T = RK.shape
    RS = window + PAGE
    B = T // RS
    g = torch.Generator().manual_seed(11)
    rnd = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    apos = torch.tensor([(40, RS // 2, 3 * RS + 77)[b % 3] + b for b in range(B)])
    RP = torch.full((T,), -(1 << 30), dtype=torch.long)
    for b in range(B):
        p = torch.arange(max(0, int(apos[b]) - (RS - 1)), int(apos[b]) + 2)  # (two stale entries at / past apos)
        RP[b * RS + p % (RS - 1)] = p
    K, V = (rnd(kvh, D, T) * 0.5).to(RK.dtype), rnd(T, kvh, D).to(RV.dtype)
    qg, kk, v = rnd(B, N, kvh, gq, D), rnd(B, N, kvh, D) * 0.5, rnd(B, N, kvh, D)
    qpos = apos[:, None] + torch.arange(N)[None, :]
    scale, dev = D ** -0.5, RK.device
    fn = ring_attn_b
    if dev.type != "cpu":
        from merlin.serving.ergo.neuron.runtime import compile as fn_compile
        fn = fn_compile(ring_attn_b)
    RK.copy_(K.to(dev))
    RV.copy_(V.to(dev))
    got = fn(qg.to(dev), RK, RV, RP.to(dev), kk.to(dev), v.to(dev), apos.to(dev), qpos.to(dev), window, scale).cpu()
    RK.copy_(torch.zeros_like(K).to(dev))
    RV.copy_(torch.zeros_like(V).to(dev))
    worst = 0.0
    for b in range(B):
        seg = slice(b * RS, (b + 1) * RS)
        want = ring_attn_ref(qg[b], K[:, :, seg], V[seg], RP[seg], kk[b], v[b], apos[b:b + 1], qpos[b], window, scale)
        err = float((got[b] - want).norm() / want.norm())
        if not err < tol:
            raise RuntimeError(f"drafter ring kernel self-test failed: slot {b} of {B}, window {window}, N {N}: relative "
                               f"error {err:.3e} (limit {tol}); got {got[b].flatten()[:4].tolist()}, "
                               f"want {want.flatten()[:4].tolist()}")
        worst = max(worst, err)
    return worst
