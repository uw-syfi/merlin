"""One whole Gemma-3-4B W8A16 decode step, TP4, as a single NKI kernel per rank.

Layout conventions (per rank):
- The residual stream x is a [1, 2560] bf16 row on one partition ("row form").
- A GEMV y = W v over W[R, K] (int8 rows, or bf16 rows for the lm_head) runs on the
  Vector Engine with output rows on partitions: partition p owns rows p*T .. p*T+T-1
  (T = R / 128), so each partition streams whole contiguous weight rows from HBM. The
  input vector v is broadcast to all 128 partitions with one stride-0 DMA from an HBM
  scratch copy. The result is a [128, T] fp32 "column form" tile, y[p*T + t] = acc[p, t].
- Layout changes go through small HBM scratch buffers (DMA as the reshaper), except in the
  attention core, which transposes and broadcasts on TensorE through PSUM.
- Cross-rank sums (wo, wd partials) and the argmax use SBUF all-reduces.

Phases per layer: ln1 -> qkv GEMV -> q/k norm + RoPE -> attention -> wo GEMV + all-reduce
-> ln2 + residual -> ln3 -> gate/up GEMV -> gelu*up -> down GEMV + all-reduce -> ln4 +
residual. Then final norm, lm_head over this rank's vocab quarter, cross-rank argmax.

LNC=2 core split (plan 6): the kernel is traced once per physical core (nl.program_id).
Every weight GEMV (q/k/v, wo, gate/up, down, lm_head) is split by column halves of its
column-form tile: core c streams rows p*T + c*T/2 .. p*T + (c+1)*T/2 - 1 of each partition,
and one intra-LNC sendrecv per exchange point gives both cores the whole tile. The small
latency-bound ops (norms, RoPE, attention, collectives) run identically on both cores.
"""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

LAYERS = 34
HID = 2560
HD = 256
QH = 2          # local q heads
INTER = 2560    # local MLP rows
VOC = 65536     # local vocab rows
CTX = 128
P = 128
F32 = nl.float32
BF16 = nl.bfloat16
BIG = 1.0e9
EMB_SCALE = 50.5  # bf16(sqrt(2560)), as the reference multiplies by a bf16 scalar
RG = ReplicaGroup([[0, 1, 2, 3]])
GROUP = 4  # weight rows per partition per DMA
# _gemv engine recipe per DMA group, cycled (plan 5 bench j37/j40): int8 weights split
# ~1/3 Vector STT, ~2/3 DMA-cast + Vector TT + ScalarE reduce; bf16 weights (no cast) 1:3.
GEMV_PATTERN_INT8 = "vtt"
GEMV_PATTERN_BF16 = "vttt"
# How the two physical cores of an LNC=2 rank exchange tiles: "sendrecv_gpsimd",
# "sendrecv_dma" or "barrier" (shared-HBM write + core_barrier + read).
XCHG = "sendrecv_gpsimd"


def _sb(shape, dt):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def _hb(shape, dt):
    return nl.ndarray(shape, dtype=dt, buffer=nl.private_hbm)


def _to_hbm_row(tile, n, dt):
    """Write a [rows, cols] tile (row-major, n elements) to a fresh flat HBM scratch."""
    h = _hb((n,), dt)
    rows, cols = tile.shape[0], n // tile.shape[0]
    nisa.dma_copy(dst=h.ap(pattern=[[cols, rows], [1, cols]], offset=0), src=tile)
    return h


def _load_rows(h, rows, cols, dt, offset=0):
    t = _sb((rows, cols), dt)
    nisa.dma_copy(dst=t, src=h.ap(pattern=[[cols, rows], [1, cols]], offset=offset))
    return t


def _bcast(h, parts, n, dt, offset=0):
    """Load n contiguous elements of HBM tensor h into every one of `parts` partitions."""
    t = _sb((parts, n), dt)
    nisa.dma_copy(dst=t, src=h.ap(pattern=[[0, parts], [1, n]], offset=offset))
    return t


def _gemv(w, w_off, rows, cols, vb, wdt, t0=0, nt=None):
    """acc[p, i] = sum_k W[p*T + t0 + i, k] * v[k] for i < nt (default all T = rows / P
    columns), W rows starting at element w_off of w. Returns a [P, nt] fp32 tile."""
    T = rows // P
    if nt is None:
        nt = T - t0
    g = min(GROUP, nt)
    while nt % g:
        g -= 1
    acc = _sb((P, nt), F32)
    junk = _sb((P, cols), BF16)
    pattern = GEMV_PATTERN_BF16 if wdt == BF16 else GEMV_PATTERN_INT8
    for gi in range(nt // g):
        # Engine recipe per DMA group (plan 5): "v" = weights as stored, one Vector
        # scalar_tensor_tensor multiply + add-reduce per row tile; "t" = weights DMA-cast to
        # bf16, Vector tensor_tensor multiply (bf16 fast mode, ~2x the STT rate) and a
        # ScalarE copy with add-reduce. Mixing them balances Vector, ScalarE and the DMA cast.
        kind = pattern[gi % len(pattern)]
        wt = _sb((P, g, cols), wdt if kind == "v" else BF16)
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[T * cols, P], [cols, g], [1, cols]],
                                       offset=w_off + (t0 + gi * g) * cols))
        for j in range(g):
            t = gi * g + j
            if kind == "v":
                nisa.scalar_tensor_tensor(dst=junk, data=wt[:, j, :], op0=nl.multiply,
                                          operand0=1.0, op1=nl.multiply, operand1=vb,
                                          reduce_op=nl.add, reduce_res=acc[:, t:t + 1])
            else:
                prod = _sb((P, cols), BF16)
                nisa.tensor_tensor(dst=prod, data1=wt[:, j, :], data2=vb, op=nl.multiply,
                                   engine=nisa.engine.vector)
                junk2 = _sb((P, cols), BF16)
                nisa.activation(dst=junk2, op=nl.copy, data=prod, reduce_op=nl.add,
                                reduce_res=acc[:, t:t + 1],
                                reduce_cmd=nisa.reduce_cmd.reset_reduce)
    return acc


def _scale_col(acc, scale, s_off, rows, out_dt, t0=0, nt=None):
    """Column-form acc times the per-row fp32 scale (rows p*T + t0 + i, i < nt), cast to
    out_dt."""
    T = rows // P
    if nt is None:
        nt = T - t0
    sc = _sb((P, nt), F32)
    nisa.dma_copy(dst=sc, src=scale.ap(pattern=[[T, P], [1, nt]], offset=s_off + t0))
    y = _sb((P, nt), out_dt)
    nisa.tensor_tensor(dst=y, data1=acc, data2=sc, op=nl.multiply)
    return y


def _col_to_hbm(y, rows, dt):
    T = rows // P
    h = _hb((rows,), dt)
    nisa.dma_copy(dst=h.ap(pattern=[[T, P], [1, T]], offset=0), src=y)
    return h


def _norm_weight(wt_hbm, offset, parts, n):
    """(1 + w) in fp32, broadcast to `parts` partitions."""
    w = _bcast(wt_hbm, parts, n, BF16, offset=offset)
    w1 = _sb((parts, n), F32)
    nisa.tensor_scalar(dst=w1, data=w, op0=nl.add, operand0=1.0)
    return w1


def _rms(x, parts, n, w1, out_dt):
    """Gemma RMSNorm of each partition's row: x * rsqrt(mean(x^2) + 1e-6) * (1 + w)."""
    junk = _sb((parts, n), F32)
    ss = _sb((parts, 1), F32)
    nisa.scalar_tensor_tensor(dst=junk, data=x, op0=nl.multiply, operand0=1.0,
                              op1=nl.multiply, operand1=x, reduce_op=nl.add, reduce_res=ss)
    var = _sb((parts, 1), F32)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / n,
                       op1=nl.add, operand1=1e-6)
    sd = _sb((parts, 1), F32)
    nisa.activation(dst=sd, op=nl.sqrt, data=var)
    rs = _sb((parts, 1), F32)
    nisa.reciprocal(dst=rs, data=sd)
    out = _sb((parts, n), out_dt)
    nisa.scalar_tensor_tensor(dst=out, data=x, op0=nl.multiply, operand0=rs,
                              op1=nl.multiply, operand1=w1)
    return out


def _norm_weight_col(lnw_hbm, n_off):
    """(1 + w) in fp32 in column form [128, 20] (element p*20+t)."""
    T = HID // P
    wb = _sb((P, T), BF16)
    nisa.dma_copy(dst=wb, src=lnw_hbm.ap(pattern=[[T, P], [1, T]], offset=n_off))
    w1 = _sb((P, T), F32)
    nisa.tensor_scalar(dst=w1, data=wb, op0=nl.add, operand0=1.0)
    return w1


def _rms_col(v, w1, ones):
    """Gemma RMSNorm of the 2560-vector held in column form v [128, 20]: per-partition fp32
    sum of squares, then one fp32 ones[128,128] matmul sums them and broadcasts the total to
    every partition. Returns bf16(v * rsqrt(mean(v^2) + 1e-6) * w1) as [128, 20]."""
    T = HID // P
    junk = _sb((P, T), F32)
    ss = _sb((P, 1), F32)
    nisa.scalar_tensor_tensor(dst=junk, data=v, op0=nl.multiply, operand0=1.0,
                              op1=nl.multiply, operand1=v, reduce_op=nl.add, reduce_res=ss)
    tot = nl.ndarray((P, 1), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=ones, moving=ss, accumulate=False)
    var = _sb((P, 1), F32)
    nisa.tensor_scalar(dst=var, data=tot, op0=nl.multiply, operand0=1.0 / HID,
                       op1=nl.add, operand1=1e-6)
    sd = _sb((P, 1), F32)
    nisa.activation(dst=sd, op=nl.sqrt, data=var)
    rs = _sb((P, 1), F32)
    nisa.reciprocal(dst=rs, data=sd)
    out = _sb((P, T), BF16)
    nisa.scalar_tensor_tensor(dst=out, data=v, op0=nl.multiply, operand0=rs,
                              op1=nl.multiply, operand1=w1)
    return out


def _res_boundary(red, scale_hbm, s_off, lnw_hbm, n_off, x_col, ones):
    """Post-all-reduce residual boundary in column form [128, 20] (element p*20+t):
    returns x_col + bf16(gemma_rmsnorm(bf16(red * scale)) * (1 + w)) as bf16 [128, 20]."""
    T = HID // P
    sc = _sb((P, T), F32)
    nisa.dma_copy(dst=sc, src=scale_hbm.ap(pattern=[[T, P], [1, T]], offset=s_off))
    w1 = _norm_weight_col(lnw_hbm, n_off)
    y = _sb((P, T), BF16)
    nisa.tensor_tensor(dst=y, data1=red, data2=sc, op=nl.multiply)
    on = _rms_col(y, w1, ones)
    xc = _sb((P, T), BF16)
    nisa.tensor_tensor(dst=xc, data1=x_col, data2=on, op=nl.add)
    return xc


def _norm_bcast_col(x_col, lnw_hbm, n_off, ones):
    """Gemma RMSNorm of the column-form residual, broadcast to all 128 partitions as the
    [128, 2560] bf16 GEMV input (col -> HBM scratch -> stride-0 broadcast DMA)."""
    xn = _rms_col(x_col, _norm_weight_col(lnw_hbm, n_off), ones)
    return _bcast(_col_to_hbm(xn, HID, BF16), P, HID, BF16)


def _rope(x, parts, rope_tab, which):
    """x * cos + rotate_half(x) * sin over [parts, 256]; table rows: cos/sin local, cos/sin global."""
    c = _bcast(rope_tab, parts, HD, F32, offset=(2 * which) * HD)
    s = _bcast(rope_tab, parts, HD, F32, offset=(2 * which + 1) * HD)
    half = HD // 2
    r = _sb((parts, HD), F32)
    nisa.tensor_scalar(dst=r[:, 0:half], data=x[:, half:HD], op0=nl.multiply, operand0=-1.0)
    nisa.tensor_copy(dst=r[:, half:HD], src=x[:, 0:half])
    t1 = _sb((parts, HD), F32)
    nisa.tensor_tensor(dst=t1, data1=x, data2=c, op=nl.multiply)
    t2 = _sb((parts, HD), F32)
    nisa.tensor_tensor(dst=t2, data1=r, data2=s, op=nl.multiply)
    out = _sb((parts, HD), BF16)
    nisa.tensor_tensor(dst=out, data1=t1, data2=t2, op=nl.add)
    return out


def _argmax_rows(vals, idx, parts, n):
    """Per partition: (max value, smallest index among the maxima)."""
    m = _sb((parts, 1), F32)
    nisa.tensor_reduce(dst=m, op=nl.maximum, data=vals, axis=(1,))
    eq = _sb((parts, n), F32)
    nisa.tensor_scalar(dst=eq, data=vals, op0=nl.equal, operand0=m)
    pen = _sb((parts, n), F32)
    nisa.tensor_scalar(dst=pen, data=eq, op0=nl.multiply, operand0=-BIG, op1=nl.add, operand1=BIG)
    cand = _sb((parts, n), F32)
    nisa.tensor_tensor(dst=cand, data1=pen, data2=idx, op=nl.add)
    c = _sb((parts, 1), F32)
    nisa.tensor_reduce(dst=c, op=nl.minimum, data=cand, axis=(1,))
    return m, c


def _allreduce_scalar(v, op, fill):
    """All-reduce a [1, 1] value. The runtime rejects [1, 1] collective tensors, so the
    value rides in element [0, 0] of a [128, 20] tile (a shape verified on device)."""
    src = _sb((P, 20), F32)
    nisa.memset(dst=src, value=fill)
    nisa.tensor_copy(dst=src[0:1, 0:1], src=v)
    dst = _sb((P, 20), F32)
    ncc.all_reduce(srcs=[src], dsts=[dst], replica_group=RG, op=op)
    out = _sb((1, 1), F32)
    nisa.tensor_copy(dst=out, src=dst[0:1, 0:1])
    return out


def _peer(own, c, pipe=0):
    """Exchange a small SBUF tile with the other physical core of this LNC=2 rank: returns a
    fresh tile (same shape and dtype) holding the peer core's `own`."""
    shape, dt = own.shape, own.dtype
    dst = _sb(shape, dt)
    if XCHG == "barrier":
        parts, n = shape
        xch = nl.ndarray((2, parts, n), dtype=dt, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=xch.ap(pattern=[[n, parts], [1, n]], offset=c * parts * n), src=own)
        nisa.core_barrier(data=xch, cores=(0, 1))
        nisa.dma_copy(dst=dst, src=xch.ap(pattern=[[n, parts], [1, n]],
                                          offset=(1 - c) * parts * n))
    else:
        eng = nisa.dma_engine.gpsimd_dma if XCHG == "sendrecv_gpsimd" else nisa.dma_engine.dma
        nisa.sendrecv(src=own, dst=dst, send_to_rank=1 - c, recv_from_rank=1 - c,
                      pipe_id=pipe, dma_engine=eng)
    return dst


def _join_halves(own, peer, c, parts, h, dt):
    """[parts, 2h] tile with core 0's half in columns 0..h-1 and core 1's in h..2h-1."""
    full = _sb((parts, 2 * h), dt)
    nisa.tensor_copy(dst=full[:, c * h:(c + 1) * h], src=own)
    nisa.tensor_copy(dst=full[:, (1 - c) * h:(2 - c) * h], src=peer)
    return full


@nki.jit
def gemma_step(token, embed, embed_shard, ln1, ln2, ln3, ln4, qn, kn, fnorm,
               wq, wq_scale, wk, wk_scale, wv, wv_scale, wo, wo_scale,
               wg, wg_scale, wu, wu_scale, wd, wd_scale, kcache, vcache,
               rope_tab, iota_tab, rank_off):
    I8 = wq.dtype
    logits = nl.ndarray((VOC,), dtype=F32, buffer=nl.shared_hbm)
    # int64 output: torch-neuronx demotes it to int32 storage in the NEFF; write it through
    # an int32 view (verified on device to come back as the right int64 value).
    next_tok = nl.ndarray((1, 1), dtype=nl.int64, buffer=nl.shared_hbm)
    k_write = nl.ndarray((LAYERS, 1, HD), dtype=BF16, buffer=nl.shared_hbm)
    v_write = nl.ndarray((LAYERS, 1, HD), dtype=BF16, buffer=nl.shared_hbm)

    # ---- embedding ----
    tok = _sb((1, 1), nl.int32)
    nisa.dma_copy(dst=tok, src=token)
    erow = _sb((1, HID), BF16)
    nisa.dma_copy(dst=erow, src=embed.ap(pattern=[[HID, 1], [1, HID]], offset=0,
                                         scalar_offset=tok, indirect_dim=0))
    x = _sb((1, HID), BF16)
    nisa.tensor_scalar(dst=x, data=erow, op0=nl.multiply, operand0=EMB_SCALE)
    # the residual stream lives in column form [128, 20] (element p*20+t) through all layers
    x_col = _load_rows(_to_hbm_row(x, HID, BF16), P, HID // P, BF16)
    ones = _sb((P, P), F32)
    nisa.memset(dst=ones, value=1.0)

    core = nl.program_id(0)
    assert nl.num_programs() == 2, "plan 6 kernel is written for LNC=2 (two physical cores)"

    # Attention constants (plan 8): bf16 identity for TensorE transposes, and the row
    # selectors sel[k, h, m] = (k == h) that broadcast head h's output row to 128 partitions.
    io = _sb((P, P), F32)
    nisa.iota(dst=io, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    ident = _sb((P, P), BF16)
    nisa.tensor_scalar(dst=ident, data=io, op0=nl.equal, operand0=0.0)
    sio = _sb((QH, QH, P), F32)
    nisa.iota(dst=sio, pattern=[[-1, QH], [0, P]], offset=0, channel_multiplier=1)
    sel = _sb((QH, QH, P), BF16)
    nisa.tensor_scalar(dst=sel, data=sio, op0=nl.equal, operand0=0.0)
    half = HD // 2

    for layer in range(LAYERS):
        local = (layer + 1) % 6 != 0
        # KV cache tiles and the transposed keys kcT[d, c*128 + j] = kc[j, c*128 + d]; they
        # depend only on the cache, so they are issued first and overlap the qkv GEMV.
        kc = _sb((P, HD), BF16)
        nisa.dma_copy(dst=kc, src=kcache.ap(pattern=[[HD, P], [1, HD]], offset=layer * CTX * HD))
        vc = _sb((P, HD), BF16)
        nisa.dma_copy(dst=vc, src=vcache.ap(pattern=[[HD, P], [1, HD]], offset=layer * CTX * HD))
        pk = nl.ndarray((P, HD), dtype=F32, buffer=nl.psum)
        for c in range(2):
            nisa.nc_matmul(dst=pk[:, c * P:(c + 1) * P], stationary=kc[:, c * half:(c + 1) * half],
                           moving=ident, accumulate=False)
        # km[d, c, :] = [kcT_c | kT_c]: the moving tile of half c of the score contraction
        # (column CTX is filled with the new key after RoPE).
        km = _sb((P, 2, CTX + 1), BF16)
        for c in range(2):
            nisa.tensor_copy(dst=km[:, c, 0:CTX], src=pk[:, c * P:(c + 1) * P])
        # ---- attention block ----
        xb = _norm_bcast_col(x_col, ln1, layer * HID, ones)
        # q/k/v: core c computes columns [c*T/2, (c+1)*T/2) of each column-form tile
        # (q T=4, k and v T=2), packs them as [q0 q1 | k | v] and swaps with its peer.
        qh = _scale_col(_gemv(wq, layer * 2 * HD * HID, 2 * HD, HID, xb, I8, t0=2 * core, nt=2),
                        wq_scale, layer * 2 * HD, 2 * HD, BF16, t0=2 * core, nt=2)
        kh = _scale_col(_gemv(wk, layer * HD * HID, HD, HID, xb, I8, t0=core, nt=1),
                        wk_scale, layer * HD, HD, BF16, t0=core, nt=1)
        vh = _scale_col(_gemv(wv, layer * HD * HID, HD, HID, xb, I8, t0=core, nt=1),
                        wv_scale, layer * HD, HD, BF16, t0=core, nt=1)
        qkv = _sb((P, 4), BF16)
        nisa.tensor_copy(dst=qkv[:, 0:2], src=qh)
        nisa.tensor_copy(dst=qkv[:, 2:3], src=kh)
        nisa.tensor_copy(dst=qkv[:, 3:4], src=vh)
        qkv_p = _peer(qkv, core)
        q = _join_halves(qkv[:, 0:2], qkv_p[:, 0:2], core, P, 2, BF16)
        k = _join_halves(qkv[:, 2:3], qkv_p[:, 2:3], core, P, 1, BF16)
        v = _join_halves(qkv[:, 3:4], qkv_p[:, 3:4], core, P, 1, BF16)
        q_h = _col_to_hbm(q, 2 * HD, BF16)
        k_h = _col_to_hbm(k, HD, BF16)
        v_h = _col_to_hbm(v, HD, BF16)
        qr = _load_rows(q_h, QH, HD, BF16)
        kr = _load_rows(k_h, 1, HD, BF16)
        vr = _load_rows(v_h, 1, HD, BF16)
        qn1 = _norm_weight(qn, layer * HD, QH, HD)
        kn1 = _norm_weight(kn, layer * HD, 1, HD)
        qr = _rope(_rms(qr, QH, HD, qn1, BF16), QH, rope_tab, 0 if local else 1)
        kr = _rope(_rms(kr, 1, HD, kn1, BF16), 1, rope_tab, 0 if local else 1)
        nisa.dma_copy(dst=k_write.ap(pattern=[[HD, 1], [1, HD]], offset=layer * HD), src=kr)
        nisa.dma_copy(dst=v_write.ap(pattern=[[HD, 1], [1, HD]], offset=layer * HD), src=vr)

        # Attention core on TensorE (plan 8): q/k transposes, scores, prob transposes and
        # the ab broadcast go through PSUM instead of HBM round trips. Values moved by the
        # identity/selector matmuls are bf16 and come back bit-exact; the scores are
        # accumulated in fp32 on PE and rounded to bf16 at the same point as before.
        pq = nl.ndarray((P, 6), dtype=F32, buffer=nl.psum)
        for c in range(2):
            nisa.nc_matmul(dst=pq[:, 2 * c:2 * c + 2], stationary=qr[:, c * half:(c + 1) * half],
                           moving=ident[0:QH, 0:QH], accumulate=False)
            nisa.nc_matmul(dst=pq[:, 4 + c:5 + c], stationary=kr[:, c * half:(c + 1) * half],
                           moving=ident[0:1, 0:1], accumulate=False)
        qT = _sb((P, 4), BF16)  # [qT_0 (2) | qT_1 (2)], d on partitions
        nisa.tensor_copy(dst=qT, src=pq[:, 0:4])
        for c in range(2):
            nisa.tensor_copy(dst=km[:, c, CTX:CTX + 1], src=pq[:, 4 + c:5 + c])
        nk = CTX + 1
        # One accumulation group over the whole PSUM tile (accumulating into a column slice
        # of a PSUM tile lost the first term on device).
        pss = nl.ndarray((QH, nk), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=pss, stationary=qT[:, 0:2], moving=km[:, 0, :], accumulate=False)
        nisa.nc_matmul(dst=pss, stationary=qT[:, 2:4], moving=km[:, 1, :], accumulate=True)
        sbf = _sb((QH, nk), BF16)
        nisa.tensor_copy(dst=sbf, src=pss)
        ssc = _sb((QH, nk), F32)
        nisa.tensor_scalar(dst=ssc, data=sbf, op0=nl.multiply, operand0=1.0 / 16.0)
        mx = _sb((QH, 1), F32)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ssc, axis=(1,), negate=True)
        e = _sb((QH, nk), F32)
        esum = _sb((QH, 1), F32)
        nisa.activation(dst=e, op=nl.exp, data=ssc, bias=mx, scale=1.0,
                        reduce_op=nl.add, reduce_res=esum, reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rinv = _sb((QH, 1), F32)
        nisa.reciprocal(dst=rinv, data=esum)
        pr = _sb((QH, nk), BF16)
        nisa.tensor_scalar(dst=pr, data=e, op0=nl.multiply, operand0=rinv)
        ppt = nl.ndarray((P, QH), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ppt, stationary=pr[:, 0:CTX], moving=ident[0:QH, 0:QH], accumulate=False)
        pcol = _sb((P, QH), BF16)
        nisa.tensor_copy(dst=pcol, src=ppt)
        ppn = nl.ndarray((1, QH), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ppn, stationary=pr[:, CTX:nk], moving=ident[0:QH, 0:QH], accumulate=False)
        pnew = _sb((1, QH), BF16)
        nisa.tensor_copy(dst=pnew, src=ppn)
        ps = nl.ndarray((QH, HD), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=pcol, moving=vc, accumulate=False)
        nisa.nc_matmul(dst=ps, stationary=pnew, moving=vr, accumulate=True)
        ao = _sb((QH, HD), BF16)
        nisa.tensor_copy(dst=ao, src=ps)
        psb = nl.ndarray((P, QH * HD), dtype=F32, buffer=nl.psum)
        for h in range(QH):
            nisa.nc_matmul(dst=psb[:, h * HD:(h + 1) * HD], stationary=sel[:, h, :], moving=ao,
                           accumulate=False)
        ab = _sb((P, QH * HD), BF16)
        nisa.tensor_copy(dst=ab, src=psb)

        # o-projection (input-column shard) + all-reduce
        TH = HID // P // 2
        oh = _gemv(wo, layer * HID * QH * HD, HID, QH * HD, ab, I8, t0=core * TH, nt=TH)
        oacc = _join_halves(oh, _peer(oh, core), core, P, TH, F32)
        ored = _sb((P, HID // P), F32)
        ncc.all_reduce(srcs=[oacc], dsts=[ored], replica_group=RG, op=nl.add)
        x_col = _res_boundary(ored, wo_scale, layer * HID, ln2, layer * HID, x_col, ones)

        # ---- MLP block ----
        xb = _norm_bcast_col(x_col, ln3, layer * HID, ones)
        # gate/up/gelu on this core's half of the rows, then swap halves of h
        IH = INTER // P // 2
        gt = _scale_col(_gemv(wg, layer * INTER * HID, INTER, HID, xb, I8, t0=core * IH, nt=IH),
                        wg_scale, layer * INTER, INTER, BF16, t0=core * IH, nt=IH)
        up = _scale_col(_gemv(wu, layer * INTER * HID, INTER, HID, xb, I8, t0=core * IH, nt=IH),
                        wu_scale, layer * INTER, INTER, BF16, t0=core * IH, nt=IH)
        ga = _sb((P, IH), BF16)
        nisa.activation(dst=ga, op=nl.gelu_apprx_tanh, data=gt)
        hh = _sb((P, IH), BF16)
        nisa.tensor_tensor(dst=hh, data1=ga, data2=up, op=nl.multiply)
        hm = _join_halves(hh, _peer(hh, core), core, P, IH, BF16)
        hb = _bcast(_col_to_hbm(hm, INTER, BF16), P, INTER, BF16)
        dh = _gemv(wd, layer * HID * INTER, HID, INTER, hb, I8, t0=core * TH, nt=TH)
        dacc = _join_halves(dh, _peer(dh, core), core, P, TH, F32)
        dred = _sb((P, HID // P), F32)
        ncc.all_reduce(srcs=[dacc], dsts=[dred], replica_group=RG, op=nl.add)
        x_col = _res_boundary(dred, wd_scale, layer * HID, ln4, layer * HID, x_col, ones)

    # residual row for the final norm (the only row-form consumer of x)
    x = _load_rows(_col_to_hbm(x_col, HID, BF16), 1, HID, BF16)

    # ---- final norm + lm_head over this rank's vocab quarter ----
    wf = _norm_weight(fnorm, 0, 1, HID)
    xf = _rms(x, 1, HID, wf, BF16)
    fb = _bcast(_to_hbm_row(xf, HID, BF16), P, HID, BF16)
    # Each physical core `core` of the LNC=2 rank computes vocab columns [c*T/2, (c+1)*T/2) of
    # the [P, T] logits tile (row p*T + t), writes its half of the logits, and takes the
    # argmax of its half; one exchange of (max, index) per partition combines the halves.
    T = VOC // P
    ncores = nl.num_programs()
    th = T // ncores
    t0 = core * th
    lacc = _gemv(embed_shard, 0, VOC, HID, fb, BF16, t0=t0, nt=th)
    lbf = _sb((P, th), BF16)
    nisa.tensor_copy(dst=lbf, src=lacc)
    lf = _sb((P, th), F32)
    nisa.tensor_copy(dst=lf, src=lbf)
    nisa.dma_copy(dst=logits.ap(pattern=[[T, P], [1, th]], offset=t0), src=lf)

    # ---- argmax: per partition, across partitions, across ranks (first index wins) ----
    idx = _sb((P, th), F32)
    nisa.dma_copy(dst=idx, src=iota_tab.ap(pattern=[[T, P], [1, th]], offset=t0))
    pm, pc = _argmax_rows(lf, idx, P, th)
    if ncores == 2:
        mi = _sb((P, 2), F32)
        nisa.tensor_copy(dst=mi[:, 0:1], src=pm)
        nisa.tensor_copy(dst=mi[:, 1:2], src=pc)
        pe = _peer(mi, core)
        mm = _join_halves(pm, pe[:, 0:1], core, P, 1, F32)
        ii = _join_halves(pc, pe[:, 1:2], core, P, 1, F32)
        pm, pc = _argmax_rows(mm, ii, P, 2)
    pm_h = _col_to_hbm(pm, P, F32)
    pc_h = _col_to_hbm(pc, P, F32)
    m_row = _load_rows(pm_h, 1, P, F32)
    c_row = _load_rows(pc_h, 1, P, F32)
    lm, lc = _argmax_rows(m_row, c_row, 1, P)
    ro = _sb((1, 1), F32)
    nisa.dma_copy(dst=ro, src=rank_off)
    gidx = _sb((1, 1), F32)
    nisa.tensor_tensor(dst=gidx, data1=lc, data2=ro, op=nl.add)
    gm = _allreduce_scalar(lm, nl.maximum, -BIG)
    geq = _sb((1, 1), F32)
    nisa.tensor_tensor(dst=geq, data1=lm, data2=gm, op=nl.equal)
    gpen = _sb((1, 1), F32)
    nisa.tensor_scalar(dst=gpen, data=geq, op0=nl.multiply, operand0=-BIG, op1=nl.add, operand1=BIG)
    gc = _sb((1, 1), F32)
    nisa.tensor_tensor(dst=gc, data1=gpen, data2=gidx, op=nl.add)
    gbest = _allreduce_scalar(gc, nl.minimum, BIG)
    ti = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=ti, src=gbest)
    nisa.dma_copy(dst=next_tok.ap(pattern=[[1, 1], [1, 1]], offset=0, dtype=nl.int32), src=ti)
    return logits, next_tok, k_write, v_write
