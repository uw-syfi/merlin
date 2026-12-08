"""DSPARK drafter ring attention as one NKI kernel per draft layer (docs/perf/dspark.md; dspark's `prop_layers`).

Per draft layer and rank: N query tokens x gq heads per KV head (12 query rows at C1: N 3, gq 4, kvh 1, D 128) attend
(a) the draft KV ring of RT slots (RT = window + 128, a multiple of 128), each slot valid for query row i iff its stored
position RP < apos and RP > qpos[i] - window (stale / free slots are masked by position), and (b) the block's own N new
keys, causal within the block. j349: the torch einsum lowering takes 3.4 ms for the 5 layers at window 4096 (~50x the
bandwidth floor).

The kernel (static: no runtime loops, no collectives; rank-uniform shapes):
- the K ring is read in its kt=1 layout [kvh, D, RT]: 128-slot tiles are TensorE stationaries as they are (no
  transposes); the V ring [RT, kvh, D] gives [128 slots, D] stationaries for P.V;
- scores per chunk of ring tiles sized to one PSUM bank (2 KiB per partition: ~40 tiles at Q 12), online softmax
  across the chunks (any window: 4096 -> 1 chunk, 16384 -> 4); the N block keys are an extra tile of the last chunk
  (zero-padded to 128 partitions, masked beyond N and causally); K / V / positions streamed per chunk;
- the mask bias is built in-kernel from RP (fp32 positions, [128, n_tiles]), apos and the per-query lower bounds;
- one online-softmax step over all tiles (attn_decode_long._State), P.V over the ring tiles (bf16 operands, as the
  torch path's `pmat.to(mm)`) and the block tile (fp32, as torch), the column sums by a ones matmul, o / l.
Precision follows the torch path: ring scores from bf16 q x bf16 K, block scores in fp32, fp32 accumulation.
"""
from __future__ import annotations

from .attn_decode_long import NEG, PAGE, _State

_K = {}
CPU_CALLS = [0]


def ring_attn_kernel(qT, qTf, KT, V, rp, apos, lo, knT, vn, bbias):
    """qT [D, kvh*Q] bf16 / qTf [D, kvh*Q] fp32 (scaled q; column c*Q + n*gq + g = query token n, head g of KV head c);
    KT [kvh, D, RT] bf16 (the kt=1 K ring); V [RT, kvh*D] bf16; rp [128, RT/128] fp32 (stored positions: rp[p, t] =
    RP[t*128 + p]); apos [128, 1] fp32 (replicated); lo [128, Q] fp32 (qpos[n] - window per column, replicated);
    knT [kvh, D, 128] fp32 (the block's keys, zero past N); vn [128, kvh*D] fp32 (block values, zero past N);
    bbias [128, Q] fp32 (the block tile's mask: 0 where block key p is visible to the column's token, else NEG).
    Returns o [kvh*Q, D] fp32 (normalised)."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, CQ = qT.shape
    kvh, _, RT = KT.shape
    Q = CQ // kvh
    nT = RT // PAGE
    CHT = max(1, 2048 // (4 * Q) - 1)  # ring tiles per chunk: chunk scores (+ the block tile) in one PSUM bank
    assert nT * PAGE == RT and Q <= PAGE and 2 * Q * 4 <= 2048, (RT, Q)
    f32, bf16 = nl.float32, nl.bfloat16
    _, n_prg, prg = get_verified_program_sharding_info("ring_attn", (0, 1), 2)
    # Every DMA in ring_attn_kernel is static (no runtime offset): use compile-time descriptors
    # (dge_mode.none; j961: 0.0926 -> 0.0830 ms/call, -10%, bitwise identical).
    dge = nisa.dge_mode.none
    out = nl.ndarray((CQ, D), dtype=f32, buffer=nl.shared_hbm)
    ap = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(ap, apos, dge_mode=dge)
    lo_sb = nl.ndarray((PAGE, Q), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(lo_sb, lo, dge_mode=dge)
    bb_sb = nl.ndarray((PAGE, Q), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(bb_sb, bbias, dge_mode=dge)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    ones_sq = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_sq, value=1.0)
    chunks = [(t0, min(nT, t0 + CHT)) for t0 in range(0, nT, CHT)]
    for c in range(kvh):
        if c % n_prg != prg:
            continue
        cols = slice(c * Q, (c + 1) * Q)
        q_sb = nl.ndarray((D, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(q_sb, qT[:, cols], dge_mode=dge)
        qf_sb = nl.ndarray((D, Q), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(qf_sb, qTf[:, cols], dge_mode=dge)
        kn_sb = nl.ndarray((D, PAGE), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(kn_sb, knT[c], dge_mode=dge)
        vn_sb = nl.ndarray((PAGE, D), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(vn_sb, vn[:, c * D:(c + 1) * D], dge_mode=dge)
        st = _State(nl, nisa, Q, D)
        for ci, (t0, t1) in enumerate(chunks):  # online softmax across the chunks (the block tile in the last)
            n = t1 - t0
            last = ci == len(chunks) - 1
            G = n + (1 if last else 0)
            kt_sb = nl.ndarray((D, n * PAGE), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(kt_sb, KT[c][:, t0 * PAGE:t1 * PAGE], dge_mode=dge)
            v_sb = nl.ndarray((PAGE, n, D), dtype=bf16, buffer=nl.sbuf)  # v_sb[p, t] = V[(t0 + t)*128 + p]
            nisa.dma_copy(dst=v_sb, src=V.ap(pattern=[[kvh * D, PAGE], [PAGE * kvh * D, n], [1, D]],
                                             offset=t0 * PAGE * kvh * D + c * D), dge_mode=dge)
            rp_sb = nl.ndarray((PAGE, n), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(rp_sb, rp[:, t0:t1], dge_mode=dge)
            # mask bias [128, G, Q]: (RP < apos) & (RP > lo[q]) on the ring tiles, the block tile from bbias
            bias = nl.ndarray((PAGE, G, Q), dtype=f32, buffer=nl.sbuf)
            c1 = nl.ndarray((PAGE, n), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=c1, data=rp_sb, op0=nl.less, operand0=ap)
            c2 = nl.ndarray((PAGE, n, Q), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=c2, data1=rp_sb.expand_dim(2).broadcast(2, Q),
                               data2=lo_sb.expand_dim(1).broadcast(1, n), op=nl.greater, engine=nisa.engine.vector)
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
            pb = nl.ndarray((PAGE, n, Q), dtype=bf16, buffer=nl.sbuf)  # ring P in bf16 (the torch path's pmat.to(mm))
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
        nisa.dma_copy(dst=out.ap(pattern=[[1, D], [D, Q]], offset=c * Q * D), src=on, dge_mode=dge)
    return out


def ring_attn_args(qg, RK, RV, RP, kk, v, apos, qpos, window: int, scale: float):
    """dspark's prop_layers tensors -> ring_attn_kernel kwargs (torch; in-region on device). qg [N, kvh, gq, D] fp32
    (q-normed, RoPE'd, unscaled); RK [kvh, D, RT] (kt=1) or [RT, kvh, D] (kt=0) bf16; RV [RT, kvh, D] bf16; RP [RT]
    positions (int); kk / v [N, kvh, D] fp32 (the block's keys / values); apos [1]; qpos [N]."""
    import torch

    N, kvh, gq, D = qg.shape
    Q = N * gq
    if RK.shape == RV.shape:  # kt = 0: [RT, kvh, D] -> [kvh, D, RT] (a per-call transpose; kt = 1 avoids it)
        RK = RK.permute(1, 2, 0)
    RT = RK.shape[-1]
    q = (qg.float() * scale).permute(1, 0, 2, 3).reshape(kvh * Q, D)  # rows c*Q + n*gq + g
    qT = q.t().contiguous()
    dev = qg.device
    PG = 128
    rp = RP.reshape(RT // PG, PG).t().float().contiguous()  # [128, nT]
    ap = apos.reshape(1, 1).float().expand(PG, 1).contiguous()
    lo = (qpos.reshape(N, 1).float() - window).expand(N, gq).reshape(1, Q).expand(PG, Q).contiguous()
    knT = torch.zeros(kvh, D, PG, device=dev)
    knT[:, :, :N] = kk.float().permute(1, 2, 0)
    vn = torch.zeros(PG, kvh * D, device=dev)
    vn[:N] = v.float().reshape(N, kvh * D)
    tok = torch.arange(N, device=dev).repeat_interleave(gq)  # the column's query token
    key = torch.arange(PG, device=dev)
    bb = torch.where((key[:, None] <= tok[None, :]) & (key[:, None] < N), 0.0, NEG)  # [128, Q]
    return dict(qT=qT.to(torch.bfloat16), qTf=qT, KT=RK.to(torch.bfloat16).contiguous(),
                V=RV.to(torch.bfloat16).reshape(RT, kvh * D), rp=rp, apos=ap, lo=lo, knT=knT, vn=vn,
                bbias=bb.float().contiguous())


def ring_attn(qg, RK, RV, RP, kk, v, apos, qpos, window: int, scale: float):
    """The drafter call: -> oo [N, kvh, gq, D] fp32 = softmax(q.K * scale + mask) . V over the ring (positions in
    (qpos - window, apos)) and the block's own keys (causal), as prop_layers' torch einsums."""
    import torch

    N, kvh, gq, D = qg.shape
    args = ring_attn_args(qg, RK, RV, RP, kk, v, apos, qpos, window, scale)
    if qg.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(ring_attn_kernel))[2](**to_numpy(args))
        o = torch.from_numpy(np.asarray(o).astype(np.float32))
    else:
        if "ring" not in _K:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            _K["ring"] = wrap_nki(nki.jit(ring_attn_kernel))
        o = _K["ring"][2](**args)
    return o.view(kvh, N, gq, D).permute(1, 0, 2, 3).contiguous()


def ring_attn_ref(qg, RK, RV, RP, kk, v, apos, qpos, window: int, scale: float, mm=None):
    """prop_layers' torch path (the einsum lines), for tests."""
    import torch

    N, kvh, gq, D = qg.shape
    mm = mm or RV.dtype
    T = RP.shape[0]
    mask = torch.cat([(RP[None, :] < apos) & (RP[None, :] > qpos[:, None] - window),
                      torch.ones(N, N, dtype=torch.bool, device=qg.device).tril()], dim=1)
    kt = RK.shape != RV.shape
    sc = torch.cat([torch.einsum("nkgd,kdt->kgnt" if kt else "nkgd,tkd->kgnt", qg.to(mm), RK).float(),
                    torch.einsum("nkgd,mkd->kgnm", qg, kk)], dim=-1) * scale
    pmat = torch.softmax(sc.masked_fill(~mask[None, None], float("-inf")), dim=-1)
    return torch.einsum("kgnt,tkd->nkgd", pmat[..., :T].to(mm), RV).float() + \
        torch.einsum("kgnm,mkd->nkgd", pmat[..., T:], v)
