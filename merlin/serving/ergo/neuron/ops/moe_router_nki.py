"""Ergo router as one NKI kernel (decode / prefill chunks of T <= 128 tokens). See moe.md.

`ergo_router(x, gate, bias_r)`:
    logits = x @ gate        (BF16 x BF16 products, exact in the fp32 PSUM; the reference's fp32 matmul of the
                              bf16-exact operands up to summation order)
    s      = sigmoid(logits) (fp32)
    ids    = top8(s + bias)  (selection only)
    w      = bf16(s[ids] / (sum s[ids] + 1e-20) * sqrt(8))   (the reference rounds the weights to bf16)
Inputs (HBM):
    x       [T, H] bf16
    gate    [128, (H/128)*E] bf16   the router weight [H, E] in the k-blocked layout (q, kb, e) = G[kb*128 + q, e]
                                    (`moe.router_gate_blocked`), so each partition reads one contiguous run
    bias_r  [128, E] fp32           the selection bias replicated on 128 rows (load time)
Outputs: (w [T, 8] fp32, ids [T, 8] int32, aff [T, E] fp32 dense: w at the chosen experts, 0 elsewhere).
Both LNC programs compute the same values (the gate stream is per physical core) and write identical outputs.
"""

import math

import nki.isa as nisa
import nki.language as nl

P = 128
K = 8
SCALE = math.sqrt(8.0)
BIG = 1.0e9  # match_replace8 marker (scores + bias are O(1))


def ergo_router(x, gate, bias_r, reps: int = 1, with_aff: bool = False, local_rep=None, RC: int = 0, rmask=None,
                private: bool = False, want_xT: bool = False):
    """reps > 1: benchmark only - the whole computation repeated (wall-clock slope timing).
    local_rep / RC given: also build the decode work tables (`moe_tables_nki.tables_body`) from the routing in SBUF
    and return ONLY them: (item_e, item_src, item_dst_tok, n_iter, row_tok, row_w, row_slot); rmask [T, 1] fp32:
    padding rows (0) route nowhere.
    private / want_xT (inside `moe_ep_decode_fused` only): per-program table sets (`tables_body(private=True)`) and
    x^T [128, KB, T] bf16 (SBUF) returned too, for the EP kernel to reuse: (tables, all_sets, xT)."""
    T, H = x.shape
    E = bias_r.shape[1]
    KB = H // P
    assert T <= P and H % P == 0 and tuple(gate.shape) == (P, KB * E) and E <= 512, (x.shape, gate.shape)
    f32, bf16 = nl.float32, nl.bfloat16
    tab = local_rep is not None  # fused tables: the routing itself is not returned (no unused outputs)
    w_out = None if tab else nl.ndarray((T, K), dtype=f32, buffer=nl.shared_hbm)
    ids_out = None if tab else nl.ndarray((T, K), dtype=nl.int32, buffer=nl.shared_hbm)
    # outputs the caller does not use must not exist (an unused NKI output can overlap live region tensors)
    aff_out = nl.ndarray((T, E), dtype=f32, buffer=nl.shared_hbm) if with_aff else None

    for _rep in range(reps):
        NCH = 8  # gate DMA chunks
        kc = KB // NCH
        g_sb = nl.ndarray((P, KB, E), dtype=bf16, buffer=nl.sbuf)
        queues = (nisa.engine.sync, nisa.engine.scalar)
        for c in range(NCH):
            nisa.dma_copy(dst=g_sb[:, c * kc:(c + 1) * kc, :], src=gate[:, c * kc * E:(c + 1) * kc * E],
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[c % 2])
        x_sb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x, dge_mode=nisa.dge_mode.none)
        b_sb = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb, src=bias_r[0:T, :], dge_mode=nisa.dge_mode.none)
        # x^T [128, kb, T]
        Ts = T + T % 2
        tpb = 1024 // Ts
        xT = nl.ndarray((P, KB, T), dtype=bf16, buffer=nl.sbuf)
        for k0 in range(0, KB, tpb):
            n = min(tpb, KB - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + T], data=x_sb[:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:T], engine=nisa.engine.vector)
        # logits [T, E]
        ps = nl.ndarray((T, E), dtype=f32, buffer=nl.psum)
        for kb in range(KB):
            nisa.nc_matmul(dst=ps, stationary=xT[:, kb, :], moving=g_sb[:, kb, :], accumulate=kb > 0)
        s = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=s, op=nl.sigmoid, data=ps)
        ch = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ch, data1=s, data2=b_sb, op=nl.add)
        v8 = nl.ndarray((T, K), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=v8, src=ch)
        idx = nl.ndarray((T, K), dtype=nl.uint32, buffer=nl.sbuf)
        rep = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.nc_match_replace8(dst=rep, data=ch, vals=v8, imm=BIG, dst_idx=idx)
        # dense chosen scores: s where chosen else 0
        msk = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=msk, data=rep, op0=nl.equal, operand0=BIG)
        sel = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel, data1=msk, data2=s, op=nl.multiply)
        tot = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot, op=nl.add, data=sel, axis=1)
        nisa.tensor_scalar(dst=tot, data=tot, op0=nl.add, operand0=1e-20)
        inv = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=tot)
        # aff = bf16(sel / tot * sqrt(8)) (division as multiply by the fp32 reciprocal: within an ulp of the reference)
        affb = nl.ndarray((T, E), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=affb, data=sel, op0=nl.multiply, operand0=inv, op1=nl.multiply, operand1=SCALE)
        aff = nl.ndarray((T, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=aff, src=affb)
        w8 = nl.ndarray((T, K), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=w8, data=aff, indices=idx)
        ids = nl.ndarray((T, K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids, src=idx)
        # only program 0 writes (both compute the same values; concurrent identical writes of one HBM tensor by
        # the two LNC programs are avoided - j104/j106: a region with this kernel failed with nrta status=5)
        if not tab and (nl.program_id(0) if nl.program_ndim() else 0) == 0:
            nisa.dma_copy(dst=w_out, src=w8, dge_mode=nisa.dge_mode.none)
            nisa.dma_copy(dst=ids_out, src=ids, dge_mode=nisa.dge_mode.none)
            if with_aff:
                nisa.dma_copy(dst=aff_out, src=aff, dge_mode=nisa.dge_mode.none)
    if local_rep is not None:
        from .moe_tables_nki import tables_body
        idf = nl.ndarray((T, K), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idf, src=idx)
        if private:
            tabs, all_sets = tables_body(idf, w8, local_rep, RC, rmask, private=True)
            return (tabs, all_sets, xT) if want_xT else (tabs, all_sets)
        return tables_body(idf, w8, local_rep, RC, rmask)
    return (w_out, ids_out, aff_out) if with_aff else (w_out, ids_out)


def ergo_router_rows(x, gate, bias_r):
    """`ergo_router` for any number of rows (prefill: T gathered rows, e.g. 4096 at SP): the gate [128, KB*E] bf16
    (4 MiB) is loaded into SBUF once, then 128-row tiles are routed, tiles split over the LNC programs (program p:
    tiles p, p + nprog, ...; static loops, each program writes only its own rows). Same math and outputs as
    `ergo_router`: (w [T, 8] fp32, ids [T, 8] int32)."""
    T, H = x.shape
    E = bias_r.shape[1]
    KB = H // P
    assert H % P == 0 and tuple(gate.shape) == (P, KB * E) and E <= 512, (x.shape, gate.shape)
    f32, bf16 = nl.float32, nl.bfloat16
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    w_out = nl.ndarray((T, K), dtype=f32, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, K), dtype=nl.int32, buffer=nl.shared_hbm)
    NCH = 8
    kc = KB // NCH
    g_sb = nl.ndarray((P, KB, E), dtype=bf16, buffer=nl.sbuf)
    queues = (nisa.engine.sync, nisa.engine.scalar)
    for c in range(NCH):
        nisa.dma_copy(dst=g_sb[:, c * kc:(c + 1) * kc, :], src=gate[:, c * kc * E:(c + 1) * kc * E],
                      dge_mode=nisa.dge_mode.hwdge, engine=queues[c % 2])
    b_sb = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=bias_r[0:P, :], dge_mode=nisa.dge_mode.none)
    ntile = (T + P - 1) // P
    for ti in range(p, ntile, nprog):
        t0 = ti * P
        Tt = min(P, T - t0)
        x_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb[0:Tt, :], src=x[t0:t0 + Tt, :], dge_mode=nisa.dge_mode.hwdge,
                      engine=queues[ti % 2])
        Ts = Tt + Tt % 2
        tpb = 1024 // Ts
        xT = nl.ndarray((P, KB, P), dtype=bf16, buffer=nl.sbuf)
        for k0 in range(0, KB, tpb):
            n = min(tpb, KB - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tt], data=x_sb[0:Tt, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + n, 0:Tt], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tt],
                             engine=nisa.engine.vector)
        ps = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
        for kb in range(KB):
            nisa.nc_matmul(dst=ps[0:Tt, :], stationary=xT[:, kb, 0:Tt], moving=g_sb[:, kb, :], accumulate=kb > 0)
        s = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=s[0:Tt], op=nl.sigmoid, data=ps[0:Tt])
        ch = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ch[0:Tt], data1=s[0:Tt], data2=b_sb[0:Tt], op=nl.add)
        v8 = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=v8[0:Tt], src=ch[0:Tt])
        idx = nl.ndarray((P, K), dtype=nl.uint32, buffer=nl.sbuf)
        rep = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.nc_match_replace8(dst=rep[0:Tt], data=ch[0:Tt], vals=v8[0:Tt], imm=BIG, dst_idx=idx[0:Tt])
        msk = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=msk[0:Tt], data=rep[0:Tt], op0=nl.equal, operand0=BIG)
        sel = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel[0:Tt], data1=msk[0:Tt], data2=s[0:Tt], op=nl.multiply)
        tot = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tot[0:Tt], op=nl.add, data=sel[0:Tt], axis=1)
        nisa.tensor_scalar(dst=tot[0:Tt], data=tot[0:Tt], op0=nl.add, operand0=1e-20)
        inv = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv[0:Tt], data=tot[0:Tt])
        affb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=affb[0:Tt], data=sel[0:Tt], op0=nl.multiply, operand0=inv[0:Tt], op1=nl.multiply,
                           operand1=SCALE)
        aff = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=aff[0:Tt], src=affb[0:Tt])
        w8 = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=w8[0:Tt], data=aff[0:Tt], indices=idx[0:Tt])
        ids = nl.ndarray((P, K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids[0:Tt], src=idx[0:Tt])
        nisa.dma_copy(dst=w_out[t0:t0 + Tt, :], src=w8[0:Tt], dge_mode=nisa.dge_mode.none)
        nisa.dma_copy(dst=ids_out[t0:t0 + Tt, :], src=ids[0:Tt], dge_mode=nisa.dge_mode.none)
    return w_out, ids_out
