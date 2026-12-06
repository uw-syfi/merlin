"""One sesame/csm-1b audio_frame step as a single NKI kernel.

Phase structure (each phase is its own function below):

  embed_phase           gather the 32 previous-frame audio rows, sum them -> x
  backbone layer x16:
    attn_qkv_phase      rmsnorm + q/k/v matvecs + RoPE, writes k_write/v_write
    attention_phase     GQA over the 128 cached rows + the new row
    oproj_phase         o-proj matvec + residual
    mlp_phase           rmsnorm + gate/up matvecs + silu*up, down matvec + residual
  head_phase            final norm + lm_head + argmax (codebook 0)
  depth position 0..31:
    depth_input_phase   projector of the backbone state / the embedded previous code
    depth layer x4      same layer phases as the backbone (frame-local KV in HBM)
    codebook_phase      depth norm + codebook head + argmax + next code

Vector layouts
  P-layout  : a length-N vector v lives in an SBUF tile [128, N/128] with
              v[p * (N/128) + r] at [p, r]. Each partition holds a contiguous run,
              so the tile moves to and from HBM with one contiguous DMA.
  head      : [heads, head_dim] (row-major view of the same vector).
  broadcast : the whole vector replicated on 128 partitions, [128, N]; it is
              loaded from an HBM scratch copy with a partition stride of 0.

Matvec y = W x with W [N, K] row-major (torch Linear layout): weight rows are
streamed from HBM with large contiguous DMAs (each partition reads whole rows,
~32 KiB per partition per DMA), and each row is reduced against the broadcast
x on VectorE (multiply + add-reduce in one instruction). Output is P-layout.

Two cores (every weight-streaming phase is split): the kernel is launched as kernel[2] on the LNC=2 logical core and traced once
per physical core (nl.program_id(0) is a trace-time int). A split phase gives each core a
contiguous block of output rows, stores its half into a shared-HBM exchange buffer
(XchgPool), and both cores pass nisa.core_barrier before reading the whole vector back.
program_id only picks offsets; control flow and barrier count are identical on both cores.

Numerics follow the eager BF16 reference: every matmul output, norm output,
RoPE product and residual add is rounded to BF16 where the reference rounds;
reductions (norm, softmax, matvec accumulation) are FP32.
"""

from __future__ import annotations

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
BF16 = nl.bfloat16
F32 = nl.float32
EPS = 1e-5
# Elements of weight per partition per DMA (bf16): 16384 -> 32 KiB / partition, 4 MiB / DMA.
W_ELEMS_PER_PART = 16384
# matvec_pl lane balance: rows r with r % FRAC[1] < FRAC[0] go to the TensorE lane (B), the
# rest to VectorE (A); only for matrices of >= MIN_BYTES (small ones stay on lane A).
MATVEC_PE_FRAC = (1, 2)
MATVEC_PE_GROUP = 4
MATVEC_PE_MIN_BYTES = 4 << 20
# Same for the transposed depth weights streamed into TensorE: 8192 -> 16 KiB, 2 MiB / DMA.
TE_ELEMS_PER_PART = 8192


# ----------------------------------------------------------------------------- helpers

def A(t, pattern, offset, dyn=None, dim=0):
    """Access pattern on t; dyn=(register,) adds register * stride(t, dim) to the offset."""
    if dyn is None:
        return t.ap(pattern=pattern, offset=offset)
    return t.ap(pattern=pattern, offset=offset, scalar_offset=dyn[0], indirect_dim=dim)


def hbm_vec(n, dtype=BF16):
    """A private HBM scratch vector of n elements, shaped [128, n/128] when possible."""
    return nl.ndarray((n,), dtype=dtype, buffer=nl.hbm)


def store_pl(dst_hbm, tile, n, offset=0):
    """Write a P-layout tile [128, n/128] to a flat HBM range (contiguous)."""
    c = n // P
    nisa.dma_copy(dst=dst_hbm.ap(pattern=[[c, P], [1, c]], offset=offset), src=tile[0:P, 0:c])


def load_pl(tile, src_hbm, n, offset=0):
    c = n // P
    nisa.dma_copy(dst=tile[0:P, 0:c], src=src_hbm.ap(pattern=[[c, P], [1, c]], offset=offset))


def load_bcast(src_hbm, n, offset=0, dtype=BF16, parts=P):
    """Load n contiguous elements replicated on `parts` partitions -> [parts, n]."""
    t = nl.ndarray((parts, n), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=src_hbm.ap(pattern=[[0, parts], [1, n]], offset=offset))
    return t


def cast(tile, shape, dtype):
    out = nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=tile)
    return out


def x_column(xb, k):
    """Broadcast x [128, k] bf16 -> column layout xs [128, k/128] bf16, xs[i, c] = x[c*128 + i]
    (TensorE K=1 matmuls of [1, 128] slices of partition 0 by 1.0; exact)."""
    kt = k // P
    one = nl.ndarray((1, 1), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    # fp32 PSUM (4-byte aligned columns): x[c*128 + i] * 1.0, exact; then exact bf16 copy
    pxs = nl.ndarray((P, kt), dtype=F32, buffer=nl.psum)
    for c in range(kt):
        nisa.nc_matmul(dst=pxs[0:P, c:c + 1], stationary=xb[0:1, c * P:(c + 1) * P],
                       moving=one)
    xs = nl.ndarray((P, kt), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xs, src=pxs, engine=nisa.engine.scalar)
    return xs


def matvec_pe_row(wrow, k, xs, dst_col):
    """dst_col [128, 1] fp32 = W x for the [128, k] bf16 weight rows wrow (one row per
    partition): TensorE transposes MATVEC_PE_GROUP [128,128] blocks into one PSUM bank, ScalarE
    copies the bank to SBUF, then nc_matmul(stationary=W^T block, moving=x column) accumulates
    the output column in fp32 PSUM."""
    kt = k // P
    G = min(MATVEC_PE_GROUP, kt)
    ps = nl.ndarray((P, 1), dtype=F32, buffer=nl.psum)
    for g0 in range(0, kt, G):
        gn = min(G, kt - g0)
        pt = nl.ndarray((P, G * P), dtype=BF16, buffer=nl.psum)
        for g in range(gn):
            c = g0 + g
            nisa.nc_transpose(dst=pt[0:P, g * P:(g + 1) * P], data=wrow[0:P, c * P:(c + 1) * P],
                              engine=nisa.engine.tensor)
        wT = nl.ndarray((P, G * P), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=wT[0:P, 0:gn * P], src=pt[0:P, 0:gn * P], engine=nisa.engine.scalar)
        for g in range(gn):
            c = g0 + g
            nisa.nc_matmul(dst=ps, stationary=wT[0:P, g * P:(g + 1) * P],
                           moving=xs[0:P, c:c + 1], accumulate=(c > 0))
    nisa.tensor_copy(dst=dst_col, src=ps, engine=nisa.engine.scalar)


def matvec_pl(w, w_off, n, k, xb, out):
    """out[p, r] = sum_j W[p*R + r, j] * x[j] for the n x k matrix at element offset w_off of w.

    xb: [128, k] bf16 broadcast x. out: [128, n/128] fp32 (P-layout). n % 128 == 0.

    Two lanes share each DMA'd weight tile: lane A (VectorE fused multiply + add-reduce) and,
    for matrices of at least MATVEC_PE_MIN_BYTES, lane B (matvec_pe_row on TensorE + ScalarE)
    for the rows r with r % MATVEC_PE_FRAC[1] < MATVEC_PE_FRAC[0]. Both accumulate in fp32.
    """
    rows = n // P
    rc = max(1, min(rows, W_ELEMS_PER_PART // k))
    fa, fb = MATVEC_PE_FRAC
    use_pe = fa > 0 and n * k * 2 >= MATVEC_PE_MIN_BYTES and k % P == 0
    xs = x_column(xb, k) if use_pe else None
    junk = nl.ndarray((P, k), dtype=BF16, buffer=nl.sbuf)
    for r0 in range(0, rows, rc):
        cnt = min(rc, rows - r0)
        wt = nl.ndarray((P, cnt, k), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[rows * k, P], [k, cnt], [1, k]],
                                       offset=w_off + r0 * k))
        for j in range(cnt):
            r = r0 + j
            if use_pe and r % fb < fa:
                matvec_pe_row(wt[0:P, j, 0:k], k, xs, out[0:P, r:r + 1])
            else:
                nisa.scalar_tensor_tensor(dst=junk, data=wt[0:P, j, 0:k], op0=nl.multiply,
                                          operand0=1.0, op1=nl.multiply, operand1=xb,
                                          reduce_op=nl.add, reduce_res=out[0:P, r:r + 1])


def matvec_tail(w, w_off, row0, nrows, k, xb, out):
    """out[i, 0] = W[row0 + i] . x for i < nrows (nrows <= 128); rows on partitions."""
    junk = nl.ndarray((nrows, k), dtype=BF16, buffer=nl.sbuf)
    wt = nl.ndarray((nrows, k), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wt, src=w.ap(pattern=[[k, nrows], [1, k]], offset=w_off + row0 * k))
    nisa.scalar_tensor_tensor(dst=junk, data=wt, op0=nl.multiply, operand0=1.0,
                              op1=nl.multiply, operand1=xb[0:nrows, 0:k],
                              reduce_op=nl.add, reduce_res=out[0:nrows, 0:1])


def total_sum(ones, part):
    """Sum a [128, 1] fp32 column over partitions; result replicated on all partitions [128,1]."""
    ps = nl.ndarray((P, 1), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=ones, moving=part)
    tot = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tot, src=ps)
    return tot


def rmsnorm_pl(x_bf, n, w_hbm, w_off, ones):
    """rms(x, w) on a P-layout bf16 tile [128, n/128]; returns bf16 P-layout tile."""
    c = n // P
    sq = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)
    part = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=x_bf, reduce_op=nl.add, reduce_res=part,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    tot = total_sum(ones, part)
    # rstd = 1 / sqrt(tot / n + eps)
    ms = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ms, data=tot, op0=nl.multiply, operand0=1.0 / n, op1=nl.add,
                       operand1=EPS)
    rt = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=rt, op=nl.sqrt, data=ms)
    rstd = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rstd, data=rt)
    xn = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xn, data=x_bf, op0=nl.multiply, operand0=rstd)
    w = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)
    load_pl(w, w_hbm, n, offset=w_off)
    out = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=xn, data2=w, op=nl.multiply)
    return out


def bcast_of_pl(tile_bf, n):
    """P-layout bf16 tile -> HBM scratch -> broadcast [128, n] bf16."""
    scr = hbm_vec(n)
    store_pl(scr, tile_bf, n)
    return load_bcast(scr, n)


def load_rope(h, d, cos_hbm, sin_hbm, row, dyn=None):
    """cos/sin row `row` (+ register) of [rows, d] fp32 tables, replicated on h partitions."""
    cs = nl.ndarray((h, d), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=A(cos_hbm, [[0, h], [1, d]], row * d, dyn))
    sn = nl.ndarray((h, d), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sn, src=A(sin_hbm, [[0, h], [1, d]], row * d, dyn))
    return cs, sn


def rope_heads(x_hd, h, d, cos_hbm, sin_hbm, row, dyn=None, tabs=None):
    """Rotate-half RoPE on a [h, d] bf16 head tile with bf16 rounding like the reference.

    cos/sin tables are [rows, d] fp32; the row is `row` (+ the runtime register in dyn).
    tabs: preloaded (cos, sin) tiles with >= h partitions (load_rope) instead."""
    half = d // 2
    if tabs is None:
        cs, sn = load_rope(h, d, cos_hbm, sin_hbm, row, dyn)
    else:
        cs, sn = tabs[0][0:h, 0:d], tabs[1][0:h, 0:d]
    a = nl.ndarray((h, d), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=a, data1=x_hd, data2=cs, op=nl.multiply)
    b = nl.ndarray((h, d), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=b[0:h, 0:half], data1=x_hd[0:h, half:d], data2=sn[0:h, 0:half],
                       op=nl.multiply)
    nisa.tensor_tensor(dst=b[0:h, half:d], data1=x_hd[0:h, 0:half], data2=sn[0:h, half:d],
                       op=nl.multiply)
    out = nl.ndarray((h, d), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out[0:h, 0:half], data1=a[0:h, 0:half], data2=b[0:h, 0:half],
                       op=nl.subtract)
    nisa.tensor_tensor(dst=out[0:h, half:d], data1=a[0:h, half:d], data2=b[0:h, half:d],
                       op=nl.add)
    return out


# ----------------------------------------------------------------------------- phases

def attn_qkv_phase(x_bf, cfg, lw, layer, ones, rope_row, k_dst, v_dst, kv_off, dyn=None):
    """rmsnorm + q/k/v + RoPE for this core's heads (kv heads [pid*kvh/nprog, ...) and their
    q heads). Writes the new k/v rows (bf16) of those heads to k_dst/v_dst at kv_off.

    Returns this core's q heads in head layout [qh/nprog, d] bf16 (RoPE applied)."""
    hid, qh, kvh, d = cfg["hidden"], cfg["qh"], cfg["kvh"], cfg["d"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    nq, nkv = qh * d, kvh * d
    lqh, lkvh = qh // nprog, kvh // nprog
    lnq, lnkv = lqh * d, lkvh * d
    xn = rmsnorm_pl(x_bf, hid, lw["ln1"], layer * hid, ones)
    xb = bcast_of_pl(xn, hid)
    q = nl.ndarray((P, lnq // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wq"], layer * nq * hid + pid * lnq * hid, lnq, hid, xb, q)
    k = nl.ndarray((P, lnkv // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wk"], layer * nkv * hid + pid * lnkv * hid, lnkv, hid, xb, k)
    v = nl.ndarray((P, lnkv // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wv"], layer * nkv * hid + pid * lnkv * hid, lnkv, hid, xb, v)
    # bf16 round, to HBM scratch (natural index order), back as heads
    qs, ks = hbm_vec(lnq), hbm_vec(lnkv)
    store_pl(qs, cast(q, (P, lnq // P), BF16), lnq)
    store_pl(ks, cast(k, (P, lnkv // P), BF16), lnkv)
    vs = hbm_vec(lnkv)
    store_pl(vs, cast(v, (P, lnkv // P), BF16), lnkv)
    v_hd = nl.ndarray((lkvh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=v_hd, src=vs.ap(pattern=[[d, lkvh], [1, d]], offset=0))
    nisa.dma_copy(dst=A(v_dst, [[d, lkvh], [1, d]], kv_off + pid * lnkv, dyn, dim=1), src=v_hd)
    q_hd = nl.ndarray((lqh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_hd, src=qs.ap(pattern=[[d, lqh], [1, d]], offset=0))
    k_hd = nl.ndarray((lkvh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_hd, src=ks.ap(pattern=[[d, lkvh], [1, d]], offset=0))
    q_r = rope_heads(q_hd, lqh, d, cfg["cos"], cfg["sin"], rope_row, dyn)
    k_r = rope_heads(k_hd, lkvh, d, cfg["cos"], cfg["sin"], rope_row, dyn)
    nisa.dma_copy(dst=A(k_dst, [[d, lkvh], [1, d]], kv_off + pid * lnkv, dyn, dim=1), src=k_r)
    return q_r


def local_heads(cfg):
    """cfg for this core's share of the heads (attention_phase works on these only)."""
    nprog = cfg["nprog"]
    return dict(cfg, qh=cfg["qh"] // nprog, kvh=cfg["kvh"] // nprog, mask_ld=cfg["kvh"])


def attention_phase(q_r, cfg, segments, mask_ap=None, mask_tile=None):
    """GQA for one query over row segments.

    segments: list of (k_ap_fn, v_ap_fn, t) where *_ap_fn() gives an HBM AP of
    shape [t, kvh*d] (bf16). Returns the attention output in head layout [qh, d] bf16.
    """
    qh, kvh, d = cfg["qh"], cfg["kvh"], cfg["d"]
    g = qh // kvh
    nkv = kvh * d
    ttot = sum(s[2] for s in segments)
    # q^T [d, qh], masked per kv group -> qm[d, kvh, qh]
    qT_ps = nl.ndarray((d, qh), dtype=BF16, buffer=nl.psum)
    nisa.nc_transpose(dst=qT_ps, data=q_r)
    qT = cast(qT_ps, (d, qh), BF16)
    qm = nl.ndarray((d, kvh, qh), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=qm, value=0.0)
    for gi in range(kvh):
        nisa.tensor_copy(dst=qm[0:d, gi, gi * g:(gi + 1) * g], src=qT[0:d, gi * g:(gi + 1) * g])
    # scores [qh, ttot] (bf16-rounded q.k)
    sc = nl.ndarray((qh, ttot), dtype=BF16, buffer=nl.sbuf)
    vtiles = []
    col = 0
    for (k_ap, v_ap, t) in segments:
        kt = nl.ndarray((t, nkv), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=kt, src=k_ap())
        vt = nl.ndarray((t, nkv), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt, src=v_ap())
        vtiles.append((vt, t, col))
        s_ps = nl.ndarray((qh, t), dtype=F32, buffer=nl.psum)
        for gi in range(kvh):
            kT_ps = nl.ndarray((d, t), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=kT_ps, data=kt[0:t, gi * d:(gi + 1) * d])
            kT = cast(kT_ps, (d, t), BF16)
            nisa.nc_matmul(dst=s_ps, stationary=qm[0:d, gi, 0:qh], moving=kT,
                           accumulate=(gi > 0))
        nisa.tensor_copy(dst=sc[0:qh, col:col + t], src=s_ps)
        col += t
    # scores * d^-0.5 rounded to bf16 (as the reference), then fp32 softmax
    scale = float(d) ** -0.5
    scs = nl.ndarray((qh, ttot), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=scs, data=sc, op0=nl.multiply, operand0=scale)
    if mask_ap is not None or mask_tile is not None:
        if mask_tile is None:
            mb = nl.ndarray((qh, ttot), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=mb, src=mask_ap)
        else:
            mb = mask_tile
        scm = nl.ndarray((qh, ttot), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=scm, data1=scs, data2=mb, op=nl.add)
        scs = scm
    mx = nl.ndarray((qh, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=scs, axis=1)
    nmx = nl.ndarray((qh, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((qh, ttot), dtype=F32, buffer=nl.sbuf)
    ssum = nl.ndarray((qh, 1), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=ex, op=nl.exp, data=scs, bias=nmx, scale=1.0, reduce_op=nl.add,
                    reduce_res=ssum, reduce_cmd=nisa.reduce_cmd.reset_reduce)
    rs = nl.ndarray((qh, 1), dtype=F32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=ssum)
    pr = nl.ndarray((qh, ttot), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pr, data=ex, op0=nl.multiply, operand0=rs)
    # out_full[h, (g, d)] = sum_t p[h, t] v[t, g, d]
    o_ps = nl.ndarray((qh, nkv), dtype=F32, buffer=nl.psum)
    for i, (vt, t, c0) in enumerate(vtiles):
        pT_ps = nl.ndarray((t, qh), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=pT_ps, data=pr[0:qh, c0:c0 + t])
        pT = cast(pT_ps, (t, qh), BF16)
        nisa.nc_matmul(dst=o_ps, stationary=pT, moving=vt, accumulate=(i > 0))
    o_full = cast(o_ps, (qh, nkv), F32)
    mask = nl.ndarray((qh, kvh), dtype=F32, buffer=nl.sbuf)
    # group mask [qh, kvh] of the full model; this core's heads are its top-left block
    nisa.dma_copy(dst=mask, src=cfg["mask"].ap(pattern=[[cfg.get("mask_ld", kvh), qh],
                                                        [1, kvh]], offset=0))
    acc = nl.ndarray((qh, d), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=acc, data=o_full[0:qh, 0:d], op0=nl.multiply, operand0=mask[0:qh, 0:1])
    for gi in range(1, kvh):
        nisa.scalar_tensor_tensor(dst=acc, data=o_full[0:qh, gi * d:(gi + 1) * d],
                                  op0=nl.multiply, operand0=mask[0:qh, gi:gi + 1],
                                  op1=nl.add, operand1=acc)
    return cast(acc, (qh, d), BF16)


def oproj_phase(x_bf, o_hd, cfg, lw, layer):
    """x + attn @ wo.T (bf16 residual). o_hd: this core's heads [qh/nprog, d] bf16; the
    heads are exchanged, then the rows of wo are split between the cores."""
    hid, qh, d = cfg["hidden"], cfg["qh"], cfg["d"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    nq = qh * d
    lqh, hh = qh // nprog, hid // nprog
    os_ = cfg["xchg"].get((cfg["name"], layer, "o"), nq)
    nisa.dma_copy(dst=os_.ap(pattern=[[d, lqh], [1, d]], offset=pid * lqh * d), src=o_hd)
    if nprog > 1:
        nisa.core_barrier(data=os_, cores=(0, 1))
    ob = load_bcast(os_, nq)
    y = nl.ndarray((P, hh // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wo"], layer * hid * nq + pid * hh * nq, hh, nq, ob, y)
    yh = cast(y, (P, hh // P), BF16)
    yb = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(yb, exchange_halves(yh, hid, cfg, (layer, "o_y")), hid)
    out = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=x_bf, data2=yb, op=nl.add)
    return out


class XchgPool:
    """Shared-HBM exchange buffers, one per (model, layer, site). Allocated in the kernel
    prologue (internal shared_hbm allocated inside a fori_loop body fails BIR
    verification), then reused by every traced instance of that site."""

    def __init__(self):
        self.bufs = {}

    def get(self, key, n, dtype=BF16):
        if key not in self.bufs:
            # 2-D: core_barrier needs a 2-D..5-D access pattern on its data
            self.bufs[key] = nl.ndarray((P, n // P), dtype=dtype, buffer=nl.shared_hbm)
        return self.bufs[key]


def exchange_halves(tile_bf, n, cfg, key):
    """Cross-core exchange of a vector split by rows between the cores of the LNC=2 kernel.

    tile_bf: this core's contiguous slice [pid*n/nprog, (pid+1)*n/nprog) of a length-n vector,
    P-layout bf16 [128, n/(128*nprog)]. Writes it into a shared-HBM scratch at its offset,
    waits on the cross-core barrier, and returns the scratch (now the full vector, natural
    order) for the caller to load in the layout it needs."""
    pid, nprog = cfg["pid"], cfg["nprog"]
    m = n // nprog
    scr = cfg["xchg"].get((cfg["name"],) + key, n)
    store_pl(scr, tile_bf, m, offset=pid * m)
    if nprog > 1:
        nisa.core_barrier(data=scr, cores=(0, 1))
    return scr


def mlp_phase(x_bf, cfg, lw, layer, ones):
    """x + down(silu(gate(xn)) * up(xn)), xn = rms(x). Rows of gate/up and of down are split
    between the cores (program_id); h and the down output are exchanged through shared HBM."""
    hid, inter = cfg["hidden"], cfg["inter"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    ih, hh = inter // nprog, hid // nprog
    xn = rmsnorm_pl(x_bf, hid, lw["ln2"], layer * hid, ones)
    xb = bcast_of_pl(xn, hid)
    gt = nl.ndarray((P, ih // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wg"], layer * inter * hid + pid * ih * hid, ih, hid, xb, gt)
    ut = nl.ndarray((P, ih // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wu"], layer * inter * hid + pid * ih * hid, ih, hid, xb, ut)
    gb = cast(gt, (P, ih // P), BF16)
    ub = cast(ut, (P, ih // P), BF16)
    sg = nl.ndarray((P, ih // P), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.silu, data=gb)
    hm = nl.ndarray((P, ih // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hm, data1=sg, data2=ub, op=nl.multiply)
    hb = load_bcast(exchange_halves(hm, inter, cfg, (layer, "mlp_h")), inter)
    y = nl.ndarray((P, hh // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lw["wd"], layer * hid * inter + pid * hh * inter, hh, inter, hb, y)
    yh = cast(y, (P, hh // P), BF16)
    yb = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(yb, exchange_halves(yh, hid, cfg, (layer, "mlp_y")), hid)
    out = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=x_bf, data2=yb, op=nl.add)
    return out


# ----------------------------------------------------------------------------- TensorE depth MLP
#
# The depth decoder re-reads its weights at all 32 positions. Once per step,
# depth_transpose_phase writes wg/wu/wd transposed ([in, out] row-major) to private HBM
# scratch; the positions then run their MLP matvecs on TensorE, streaming the transposed
# rows as the matmul operand (in-dim on partitions). Under an SPMD split, the output
# columns (n0 ranges) are what a program_id would divide.

def transpose_to(w, w_off, O, K, wT, wT_off, ld=None, ldo=None):
    """wT[K, O] (at wT_off) = w[O, K]^T (at w_off), on TensorE, exact (bf16 moves only).
    Without ldo, wT is stored column-blocked (see te_nc): element (k, o) at
    wT_off + (o // nc) * K * nc + k * nc + o % nc, nc = te_nc(O) (row-major for O <= TE_NC).

    Natural tile nt[p, j, :] = w[o0 + j*128 + p, k0:k0+kw]; block (j, c) transposes to
    wT rows k0 + c*128 + i, columns o0 + j*128 + p. ld: row stride of w (default K, set it to
    transpose a column block); ldo: row stride of wT (default O, to write a column block)."""
    ld = K if ld is None else ld
    col_blocked = ldo is None  # an explicit ldo writes plain row-major with that stride
    ldo = O if ldo is None else ldo
    kk = min(O // P, 16)
    kw = min(K, max(P, (W_ELEMS_PER_PART // kk) // P * P))
    n = 0
    for o0 in range(0, O, kk * P):
        for k0 in range(0, K, kw):
            nt = nl.ndarray((P, kk, kw), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=nt, src=w.ap(pattern=[[ld, P], [P * ld, kk], [1, kw]],
                                           offset=w_off + o0 * ld + k0))
            st = nl.ndarray((P, kw // P, kk * P), dtype=BF16, buffer=nl.sbuf)
            for c in range(kw // P):
                for j0 in range(0, kk, 4):
                    g = min(4, kk - j0)
                    pt = nl.ndarray((P, g * P), dtype=BF16, buffer=nl.psum)
                    for jj in range(g):
                        nisa.nc_transpose(dst=pt[0:P, jj * P:(jj + 1) * P],
                                          data=nt[0:P, j0 + jj, c * P:(c + 1) * P],
                                          engine=nisa.engine.tensor)
                    eng = nisa.engine.vector if n % 2 == 0 else nisa.engine.scalar
                    n += 1
                    nisa.tensor_copy(dst=st[0:P, c, j0 * P:(j0 + g) * P], src=pt, engine=eng)
            if col_blocked:
                # column-blocked output (te_nc): one DMA per block of nc columns
                nc = te_nc(O)
                for bb in range(kk * P // nc):
                    blk = (o0 + bb * nc) // nc
                    nisa.dma_copy(dst=wT.ap(pattern=[[nc, P], [P * nc, kw // P], [1, nc]],
                                            offset=wT_off + blk * K * nc + k0 * nc),
                                  src=st[0:P, 0:kw // P, bb * nc:(bb + 1) * nc])
            else:
                nisa.dma_copy(dst=wT.ap(pattern=[[ldo, P], [P * ldo, kw // P], [1, kk * P]],
                                        offset=wT_off + k0 * ldo + o0), src=st)


def depth_transpose_phase(dlw, nlayers, dh, di, pid, nprog):
    """Per step, from the current weights: this core's output columns of the transposed
    depth MLP weights, in private HBM scratch (each core reads only its own columns, so no
    cross-core sync): wg/wu rows [pid*di/nprog, ...) -> gT/uT [L, dh, di/nprog], wd rows
    [pid*dh/nprog, ...) -> dT [L, di, dh/nprog]."""
    ih, hh = di // nprog, dh // nprog
    gT = nl.ndarray((nlayers, dh, ih), dtype=BF16, buffer=nl.hbm)
    uT = nl.ndarray((nlayers, dh, ih), dtype=BF16, buffer=nl.hbm)
    dT = nl.ndarray((nlayers, di, hh), dtype=BF16, buffer=nl.hbm)
    for layer in range(nlayers):
        off = layer * di * dh
        loc = layer * ih * dh
        transpose_to(dlw["wg"], off + pid * ih * dh, ih, dh, gT, loc)
        transpose_to(dlw["wu"], off + pid * ih * dh, ih, dh, uT, loc)
        transpose_to(dlw["wd"], off + pid * hh * di, hh, di, dT, loc)
    return {"wgT": gT, "wuT": uT, "wdT": dT}


def matvec_te_load(wT, w_off, K, N, queue="default"):
    """Issue the weight-tile DMAs of matvec_te_row (same tiles, same order) and return
    them; queue "sync" = hwdge on the sync engine (the weight-only queue)."""
    R = K // P
    nc = min(N, 1024)
    rc = max(1, min(R, TE_ELEMS_PER_PART // nc))
    tiles = []
    for n0 in range(0, N, nc):
        for r0 in range(0, R, rc):
            cnt = min(rc, R - r0)
            t = nl.ndarray((P, cnt, nc), dtype=BF16, buffer=nl.sbuf)
            src = wT.ap(pattern=[[R * N, P], [N, cnt], [1, nc]], offset=w_off + r0 * N + n0)
            if queue == "sync":
                nisa.dma_copy(dst=t, src=src, dge_mode=nisa.dge_mode.hwdge,
                              engine=nisa.engine.sync)
            else:
                nisa.dma_copy(dst=t, src=src)
            tiles.append(t)
    return tiles


def matvec_te_row(wT, w_off, K, N, xpl, bw=None, tiles=None):
    """y[1, N] bf16 row = x @ wT for wT [K, N] row-major at w_off; x P-layout bf16
    [128, K/128]. Partition p streams rows p*R .. p*R+R-1 of wT (one contiguous run);
    x[:, r] is the stationary column, wT rows {p*R + r} the moving [128, <=512] tile."""
    R = K // P
    # 2 MiB DMAs (16 KiB per partition) measured fastest for this stream (j35).
    nc = min(N, 1024)
    bw = min(512, nc) if bw is None else bw
    nb = nc // bw
    rc = max(1, min(R, TE_ELEMS_PER_PART // nc))
    row = nl.ndarray((1, N), dtype=BF16, buffer=nl.sbuf)
    ti = 0
    for n0 in range(0, N, nc):
        ps = [nl.ndarray((1, bw), dtype=F32, buffer=nl.psum) for _ in range(nb)]
        for r0 in range(0, R, rc):
            cnt = min(rc, R - r0)
            if tiles is not None:  # preloaded by matvec_te_load (same tiles, same order)
                t = tiles[ti]
                ti += 1
            else:
                t = nl.ndarray((P, cnt, nc), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=wT.ap(pattern=[[R * N, P], [N, cnt], [1, nc]],
                                               offset=w_off + r0 * N + n0))
            for b in range(nb):
                for r in range(cnt):
                    nisa.nc_matmul(dst=ps[b], stationary=xpl[0:P, r0 + r:r0 + r + 1],
                                   moving=t[0:P, r, b * bw:(b + 1) * bw],
                                   accumulate=(r0 + r > 0))
        for b in range(nb):
            nisa.tensor_copy(dst=row[0:1, n0 + b * bw:n0 + (b + 1) * bw], src=ps[b])
    return row


# Column block width of the transposed depth weights. A [K, N] matrix is stored as N/nc
# consecutive [K, nc] row-major blocks, so the weight tile of one block (partition p reads
# rows p*R .. p*R+cnt-1, R = K/128) is 16 KiB contiguous per partition, and for the gate/up
# shapes one contiguous 2 MiB HBM range. For nc == N this is plain row-major.
TE_NC = 1024
# Queue of the depth-MLP weight DMAs: None = default dma_copy queue, "sync" = hwdge on the
# sync engine (weights only, so data-dependent DMAs never queue behind them), "alt" =
# alternate sync/scalar.
TE_WEIGHT_QUEUE = "sync"
# Queue of the depth qkvT weight tile (depth_attn_qkv_te_phase): "sync" = hwdge on the sync
# engine, issued at phase start; "default" = default dma_copy queue (60eca12 behaviour).
DEPTH_ATTN_WQ = "sync"


def te_nc(N):
    return min(N, TE_NC)


def te_tiles(K, N):
    """(block, r0, cnt) of each weight tile of a [K, N] column-blocked matrix."""
    R = K // P
    nc = te_nc(N)
    rc = max(1, min(R, TE_ELEMS_PER_PART // nc))
    return [(b, r0, min(rc, R - r0)) for b in range(N // nc) for r0 in range(0, R, rc)]


def te_load(wT, w_off, K, N, slots=None, queue=None):
    """Issue the DMAs of every weight tile of the column-blocked [K, N] matrix at w_off into
    SBUF slots [128, TE_ELEMS_PER_PART] (new ones, or `slots` to reuse a previous matrix's
    slots once its matmuls are done). Returns the slots, one per te_tiles entry."""
    queue = TE_WEIGHT_QUEUE if queue is None else queue
    R = K // P
    nc = te_nc(N)
    tiles = te_tiles(K, N)
    if slots is None:
        slots = [nl.ndarray((P, TE_ELEMS_PER_PART), dtype=BF16, buffer=nl.sbuf)
                 for _ in tiles]
    for i, (b, r0, cnt) in enumerate(tiles):
        dst = slots[i][0:P, 0:cnt * nc]
        src = wT.ap(pattern=[[R * nc, P], [1, cnt * nc]], offset=w_off + b * K * nc + r0 * nc)
        if queue == "default":
            nisa.dma_copy(dst=dst, src=src)
        else:
            eng = nisa.engine.sync if (queue == "sync" or i % 2 == 0) else nisa.engine.scalar
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=eng)
    return slots


def te_compute(slots, K, N, xpl):
    """y[1, N] bf16 row = x @ wT from the tiles te_load issued; x P-layout bf16
    [128, K/128]: x[:, r] is the stationary column, wT rows {p*R + r} the moving
    [128, <=512] operand. Accumulation per PSUM bank runs over r in order."""
    R = K // P
    nc = te_nc(N)
    bw = min(512, nc)
    nb = nc // bw
    row = nl.ndarray((1, N), dtype=BF16, buffer=nl.sbuf)
    ps = None
    for i, (b, r0, cnt) in enumerate(te_tiles(K, N)):
        if r0 == 0:
            ps = [nl.ndarray((1, bw), dtype=F32, buffer=nl.psum) for _ in range(nb)]
        for r in range(cnt):
            for s in range(nb):
                nisa.nc_matmul(dst=ps[s], stationary=xpl[0:P, r0 + r:r0 + r + 1],
                               moving=slots[i][0:P, r * nc + s * bw:r * nc + (s + 1) * bw],
                               accumulate=(r0 + r > 0))
        if r0 + cnt == R:
            for s in range(nb):
                n0 = b * nc + s * bw
                nisa.tensor_copy(dst=row[0:1, n0:n0 + bw], src=ps[s])
    return row


def row_to_pl(row_bf, n):
    """[1, n] bf16 row -> HBM scratch -> P-layout [128, n/128] bf16."""
    scr = hbm_vec(n)
    nisa.dma_copy(dst=scr.ap(pattern=[[n, 1], [1, n]], offset=0), src=row_bf)
    t = nl.ndarray((P, n // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(t, scr, n)
    return t


def depth_mlp_te_phase(x_bf, cfg, lw, tw, layer, ones, wl=None):
    """mlp_phase for the depth decoder, matvecs on TensorE from this core's columns of the
    transposed scratch; h and the down output are exchanged between the cores as in
    mlp_phase. All gate/up weight DMAs are issued first (before the rmsnorm), the down
    weights into the gate slots as soon as the gate matmuls are done, on the weight queue.
    wl: weight layer index (defaults to layer; benchmarks only)."""
    hid, inter = cfg["hidden"], cfg["inter"]
    nprog = cfg["nprog"]
    ih, hh = inter // nprog, hid // nprog
    wl = layer if wl is None else wl
    off = wl * ih * hid
    gs = te_load(tw["wgT"], off, hid, ih)
    us = te_load(tw["wuT"], off, hid, ih)
    xn = rmsnorm_pl(x_bf, hid, lw["ln2"], layer * hid, ones)
    grow = te_compute(gs, hid, ih, xn)
    ds = te_load(tw["wdT"], off, inter, hh, slots=gs)
    urow = te_compute(us, hid, ih, xn)
    gb = row_to_pl(grow, ih)
    ub = row_to_pl(urow, ih)
    sg = nl.ndarray((P, ih // P), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.silu, data=gb)
    hl = nl.ndarray((P, ih // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hl, data1=sg, data2=ub, op=nl.multiply)
    hm = nl.ndarray((P, inter // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(hm, exchange_halves(hl, inter, cfg, (layer, "mlp_h")), inter)
    yh = row_to_pl(te_compute(ds, inter, hh, hm), hh)
    yb = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(yb, exchange_halves(yh, hid, cfg, (layer, "mlp_y")), hid)
    out = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=x_bf, data2=yb, op=nl.add)
    return out


# ----------------------------------------------------------------------------- TensorE depth attention
#
# The depth attention side on TensorE from per-step transposed copies of this core's
# weights (depth_attn_transpose_phase):
#   qkvT [L, dh, lnq + 2*lnkv]: columns [0, lnq) = wq rows of this core's q heads, then its
#        wk rows, then its wv rows (x @ qkvT = [q | k | v] of this core's heads);
#   woT  [L, lnq, dh]: woT[k, n] = wo[n, pid*lnq + k] (wo split by its INPUT dim: each core
#        contracts its own heads' attention output, the cores exchange one fp32 partial row).

def depth_attn_transpose_phase(dlw, nlayers, dh, qh, kvh, d, pid, nprog, depth_proj=None,
                               in_dim=0):
    lnq, lnkv = qh * d // nprog, kvh * d // nprog
    nq, nkv = qh * d, kvh * d
    nqkv = lnq + 2 * lnkv
    qkvT = nl.ndarray((nlayers, dh, nqkv), dtype=BF16, buffer=nl.hbm)
    woT = nl.ndarray((nlayers, lnq, dh), dtype=BF16, buffer=nl.hbm)
    for layer in range(nlayers):
        loc = layer * dh * nqkv
        transpose_to(dlw["wq"], layer * nq * dh + pid * lnq * dh, lnq, dh, qkvT, loc,
                     ldo=nqkv)
        transpose_to(dlw["wk"], layer * nkv * dh + pid * lnkv * dh, lnkv, dh, qkvT,
                     loc + lnq, ldo=nqkv)
        transpose_to(dlw["wv"], layer * nkv * dh + pid * lnkv * dh, lnkv, dh, qkvT,
                     loc + lnq + lnkv, ldo=nqkv)
        transpose_to(dlw["wo"], layer * dh * nq + pid * lnq, dh, lnq, woT, layer * lnq * dh,
                     ld=nq)
    out = {"qkvT": qkvT, "woT": woT}
    if depth_proj is not None:  # projT[k, n] = depth_proj[n, pid*in_dim/nprog + k]
        kh = in_dim // nprog
        projT = nl.ndarray((kh, dh), dtype=BF16, buffer=nl.hbm)
        transpose_to(depth_proj, pid * kh, dh, kh, projT, 0, ld=in_dim)
        out["projT"] = projT
    return out


def depth_attn_qkv_te_phase(x_bf, cfg, lw, aw, layer, ones, rope_row, k_dst, v_dst, kv_off,
                            dyn=None, tabs=None):
    """attn_qkv_phase for the depth decoder: q/k/v of this core's heads in one TensorE
    matvec straight from the P-layout rmsnorm output (no broadcast round trip), one row
    store of [q | k | v] (bf16, natural order), head loads from it."""
    hid, qh, kvh, d = cfg["hidden"], cfg["qh"], cfg["kvh"], cfg["d"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    lqh, lkvh = qh // nprog, kvh // nprog
    lnq, lnkv = lqh * d, lkvh * d
    nqkv = lnq + 2 * lnkv
    # qkvT weight tile issued first, on DEPTH_ATTN_WQ (sync = the weight-only hwdge queue,
    # in consumption order with the MLP weight stream); matmuls unchanged.
    qt = matvec_te_load(aw["qkvT"], layer * hid * nqkv, hid, nqkv, queue=DEPTH_ATTN_WQ)
    xn = rmsnorm_pl(x_bf, hid, lw["ln1"], layer * hid, ones)
    bw = nqkv // 2 if nqkv % 512 else 512
    row = matvec_te_row(aw["qkvT"], layer * hid * nqkv, hid, nqkv, xn, bw=bw, tiles=qt)
    scr = hbm_vec(nqkv)
    nisa.dma_copy(dst=scr.ap(pattern=[[nqkv, 1], [1, nqkv]], offset=0), src=row)
    v_hd = nl.ndarray((lkvh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=v_hd, src=scr.ap(pattern=[[d, lkvh], [1, d]], offset=lnq + lnkv))
    nisa.dma_copy(dst=A(v_dst, [[d, lkvh], [1, d]], kv_off + pid * lnkv, dyn, dim=1), src=v_hd)
    q_hd = nl.ndarray((lqh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_hd, src=scr.ap(pattern=[[d, lqh], [1, d]], offset=0))
    k_hd = nl.ndarray((lkvh, d), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_hd, src=scr.ap(pattern=[[d, lkvh], [1, d]], offset=lnq))
    q_r = rope_heads(q_hd, lqh, d, cfg["cos"], cfg["sin"], rope_row, dyn, tabs)
    k_r = rope_heads(k_hd, lkvh, d, cfg["cos"], cfg["sin"], rope_row, dyn, tabs)
    nisa.dma_copy(dst=A(k_dst, [[d, lkvh], [1, d]], kv_off + pid * lnkv, dyn, dim=1), src=k_r)
    return q_r


def ksplit_matvec_xchg(xc, nch, wT, w_off, hid, cfg, key):
    """bf16(sum over cores of x_core @ wT_core): this core's slice of the input in column
    layout xc [128, nch] (xc[i, c] = x_core[c*128 + i]) against its transposed weight rows
    wT [nch*128, hid] at w_off, on TensorE -> fp32 partial row [1, hid]; the cores swap
    partial rows through one shared-HBM buffer and both add them in core order (fp32), then
    round to bf16 (as the reference rounds the Linear output). Returns P-layout bf16."""
    pid, nprog = cfg["pid"], cfg["nprog"]
    c = hid // P
    wt = nl.ndarray((P, nch, hid), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wt, src=wT.ap(pattern=[[hid, P], [P * hid, nch], [1, hid]],
                                    offset=w_off))
    part = nl.ndarray((1, hid), dtype=F32, buffer=nl.sbuf)
    for n0 in range(0, hid, 512):
        w = min(512, hid - n0)
        ps = nl.ndarray((1, w), dtype=F32, buffer=nl.psum)
        for h in range(nch):
            nisa.nc_matmul(dst=ps, stationary=xc[0:P, h:h + 1], moving=wt[0:P, h, n0:n0 + w],
                           accumulate=(h > 0))
        nisa.tensor_copy(dst=part[0:1, n0:n0 + w], src=ps)
    scr = cfg["xchg"].get((cfg["name"],) + key, nprog * hid, F32)
    nisa.dma_copy(dst=scr.ap(pattern=[[hid, 1], [1, hid]], offset=pid * hid), src=part)
    if nprog > 1:
        nisa.core_barrier(data=scr, cores=(0, 1))
    pp = nl.ndarray((P, nprog, c), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pp, src=scr.ap(pattern=[[c, P], [hid, nprog], [1, c]], offset=0))
    acc = pp[0:P, 0, 0:c]
    for i in range(1, nprog):
        s_ = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s_, data1=acc, data2=pp[0:P, i, 0:c], op=nl.add)
        acc = s_
    return cast(acc, (P, c), BF16)


def depth_oproj_te_phase(x_bf, o_hd, cfg, aw, layer):
    """x + attn @ wo.T with wo split by its input dim: this core contracts its own heads'
    output o_hd [lqh, d] (d == 128) with its woT rows (ksplit_matvec_xchg)."""
    hid, qh, d = cfg["hidden"], cfg["qh"], cfg["d"]
    lqh = qh // cfg["nprog"]
    oT_ps = nl.ndarray((d, lqh), dtype=BF16, buffer=nl.psum)
    nisa.nc_transpose(dst=oT_ps, data=o_hd)
    oc = cast(oT_ps, (d, lqh), BF16)  # oc[i, h] = o[h*d + i]
    yb = ksplit_matvec_xchg(oc, lqh, aw["woT"], layer * lqh * d * hid, hid, cfg,
                            (layer, "o_p"))
    out = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=x_bf, data2=yb, op=nl.add)
    return out


def depth_input_te_phase(table, code, base_tab, base_row, cfg, aw, in_dim, dyn=None):
    """depth_proj(embed row code + base_tab[base_row (+reg)]) with depth_proj split by its
    input dim: this core gathers only its half of the embedding row onto one partition,
    turns it into column layout on TensorE (exact transposes) and runs ksplit_matvec_xchg
    against its projT rows. Returns P-layout bf16 [128, dh/128]."""
    dh = cfg["hidden"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    kh = in_dim // nprog
    nch = kh // P
    base = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=base, src=A(base_tab, [[1, 1], [1, 1]], base_row, dyn))
    idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=idx, data1=code, data2=base, op=nl.add)
    xr = nl.ndarray((1, kh), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=table.ap(pattern=[[in_dim, 1], [1, kh]], offset=pid * kh,
                                       vector_offset=idx, indirect_dim=0))
    # row chunk -> column on TensorE: [1, 128]^T @ [1, 1] of 1.0 (exact), fp32 PSUM columns
    # (a bf16 PSUM column is not 4-byte aligned)
    one = nl.ndarray((1, 1), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    xT_ps = nl.ndarray((P, nch), dtype=F32, buffer=nl.psum)
    for c in range(nch):
        nisa.nc_matmul(dst=xT_ps[0:P, c:c + 1], stationary=xr[0:1, c * P:(c + 1) * P],
                       moving=one)
    xc = cast(xT_ps, (P, nch), BF16)  # xc[i, c] = x[pid*kh + c*128 + i]
    return ksplit_matvec_xchg(xc, nch, aw["projT"], 0, dh, cfg, ("in_p",))


def argmax_row(row_f32, n):
    """First index of the max of a [1, n] fp32 SBUF row -> [1, 1] int32 tile."""
    mx8 = nl.ndarray((1, 8), dtype=F32, buffer=nl.sbuf)
    nisa.max8(dst=mx8, src=row_f32)
    idx8 = nl.ndarray((1, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=idx8, data=row_f32, vals=mx8)
    code = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=code, src=idx8[0:1, 0:1])
    return code


def store_code(codes_scr, code, pos, dyn=None):
    """codes_scr: HBM int32 (books, 1); writes code at row pos (+ register)."""
    nisa.dma_copy(dst=A(codes_scr, [[1, 1], [1, 1]], pos, dyn), src=code)


def gather_row_bcast(table, row_len, code, base_tab, base_row, dyn=None):
    """Broadcast-load table row (code + base_tab[base_row (+reg)]) into [128, row_len] bf16."""
    base = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=base, src=A(base_tab, [[1, 1], [1, 1]], base_row, dyn))
    idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=idx, data1=code, data2=base, op=nl.add)
    scr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.hbm)
    nisa.dma_copy(dst=scr, src=idx)
    idxb = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idxb, src=scr.ap(pattern=[[0, P], [1, 1]], offset=0))
    xb = nl.ndarray((P, row_len), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=table.ap(pattern=[[row_len, P], [1, row_len]], offset=0,
                                       vector_offset=idxb, indirect_dim=0))
    return xb


def embed_phase(prev_codes, embed, books, vocab, hid):
    """x = sum_k embed[prev_codes[k] + k*vocab] -> P-layout bf16 [128, hid/128]."""
    pc = nl.ndarray((books, 1), dtype=nl.int32, buffer=nl.sbuf)
    # int64 kernel tensors are demoted to int32 elements inside NKI.
    nisa.dma_copy(dst=pc, src=prev_codes.ap(pattern=[[1, books], [1, 1]], offset=0))
    offs = nl.ndarray((books, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=offs, pattern=[[0, 1]], offset=0, channel_multiplier=vocab)
    idx = nl.ndarray((books, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=idx, data1=pc, data2=offs, op=nl.add)
    rows = nl.ndarray((books, hid), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=embed.ap(pattern=[[hid, books], [1, hid]], offset=0,
                                         vector_offset=idx, indirect_dim=0))
    onec = nl.ndarray((books, 1), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=onec, value=1.0)
    xs = nl.ndarray((1, hid), dtype=BF16, buffer=nl.sbuf)
    for c0 in range(0, hid, 512):
        w = min(512, hid - c0)
        ps = nl.ndarray((1, w), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=onec, moving=rows[0:books, c0:c0 + w])
        nisa.tensor_copy(dst=xs[0:1, c0:c0 + w], src=ps)
    scr = hbm_vec(hid)
    nisa.dma_copy(dst=scr.ap(pattern=[[hid, 1], [1, hid]], offset=0), src=xs)
    x = nl.ndarray((P, hid // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(x, scr, hid)
    return x


def head_phase(x_bf, cfg, fnorm, lm_head, ones, logits, codes_scr, vocab):
    """hidden = rms(x, fnorm); logits[0] = hidden @ lm_head.T; code 0 = argmax.
    lm_head rows are split between the cores; both read the whole row back for argmax."""
    hid = cfg["hidden"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    hidden = rmsnorm_pl(x_bf, hid, fnorm, 0, ones)
    hb = bcast_of_pl(hidden, hid)
    main = (vocab // (P * nprog)) * P * nprog
    lm = main // nprog
    lg = nl.ndarray((P, lm // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(lm_head, pid * lm * hid, lm, hid, hb, lg)
    lgb = cast(cast(lg, (P, lm // P), BF16), (P, lm // P), F32)
    store_pl(logits, lgb, lm, offset=pid * lm)
    tail = vocab - main
    if tail:  # < 128 * nprog rows: both cores compute and write them (identical values)
        lt = nl.ndarray((tail, 1), dtype=F32, buffer=nl.sbuf)
        matvec_tail(lm_head, 0, main, tail, hid, hb, lt)
        ltb = cast(cast(lt, (tail, 1), BF16), (tail, 1), F32)
        nisa.dma_copy(dst=logits.ap(pattern=[[1, tail], [1, 1]], offset=main), src=ltb)
    if nprog > 1:
        nisa.core_barrier(data=logits, cores=(0, 1))
    row = nl.ndarray((1, vocab), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=logits.ap(pattern=[[vocab, 1], [1, vocab]], offset=0))
    code = argmax_row(row, vocab)
    store_code(codes_scr, code, 0)
    return hb, code


def depth_input_phase(xb, cfg, depth_proj, in_dim):
    """y = embedded @ depth_proj.T from a broadcast input [128, in_dim]; P-layout bf16.
    Rows split between the cores, exchanged."""
    dh = cfg["hidden"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    hh = dh // nprog
    y = nl.ndarray((P, hh // P), dtype=F32, buffer=nl.sbuf)
    matvec_pl(depth_proj, pid * hh * in_dim, hh, in_dim, xb, y)
    yb = nl.ndarray((P, dh // P), dtype=BF16, buffer=nl.sbuf)
    load_pl(yb, exchange_halves(cast(y, (P, hh // P), BF16), dh, cfg, ("in",)), dh)
    return yb


def codebook_phase(y_bf, cfg, depth_fnorm, cb_head, ones, logits, codes_scr, pos, vocab,
                   dyn=None):
    """logits[pos] = rms(y) @ codebooks_head[pos-1]; code = argmax. pos (+reg in dyn).
    Vocab columns split between the cores (core 0 [0, W), core 1 [vocab-W, vocab),
    W = ceil(vocab/2); the overlap column gets identical values); both read the whole
    row back and take the same argmax."""
    dh = cfg["hidden"]
    pid, nprog = cfg["pid"], cfg["nprog"]
    W = -(-vocab // nprog)
    c0 = pid * (vocab - W) if nprog > 1 else 0
    # P-layout yc[p, r] = y[p*nch + r] feeds TensorE directly: partition p streams head
    # rows p*nch .. p*nch+nch-1 (no store / reload of y in column layout)
    yc = rmsnorm_pl(y_bf, dh, depth_fnorm, 0, ones)
    nch = dh // P
    wt = nl.ndarray((P, nch, W), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wt, src=A(cb_head, [[nch * vocab, P], [vocab, nch], [1, W]],
                                (pos - 1) * dh * vocab + c0, dyn))
    part = nl.ndarray((1, W), dtype=F32, buffer=nl.sbuf)
    for n0 in range(0, W, 512):
        w = min(512, W - n0)
        ps = nl.ndarray((1, w), dtype=F32, buffer=nl.psum)
        for c in range(nch):
            nisa.nc_matmul(dst=ps, stationary=yc[0:P, c:c + 1], moving=wt[0:P, c, n0:n0 + w],
                           accumulate=(c > 0))
        rb = cast(ps, (1, w), BF16)
        nisa.tensor_copy(dst=part[0:1, n0:n0 + w], src=rb)
    nisa.dma_copy(dst=A(logits, [[vocab, 1], [1, W]], pos * vocab + c0, dyn), src=part)
    if nprog > 1:
        nisa.core_barrier(data=logits, cores=(0, 1))
    row = nl.ndarray((1, vocab), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=A(logits, [[vocab, 1], [1, vocab]], pos * vocab, dyn))
    code = argmax_row(row, vocab)
    store_code(codes_scr, code, pos, dyn)
    return code


def depth_layers_phase(y, dcfg, dlw, ones, dk, dv, dmask, nlayers, books, pos, dyn=None,
                       tw=None, aw=None):
    """All depth layers at one position (pos static, + runtime register in dyn).

    The frame-local cache dk/dv [layers, books, kvh*d] (HBM, zero-initialised) is
    attended over all `books` rows with an additive mask row that hides rows > pos."""
    lcfg = local_heads(dcfg)
    lqh, d = lcfg["qh"], dcfg["d"]
    dnkv = dcfg["kvh"] * d
    lnkv = lcfg["kvh"] * d
    pid = dcfg["pid"]
    tabs = mtile = None
    if aw is not None:
        # position-only inputs, loaded once per position for all layers (dynamic-offset
        # DMAs): RoPE cos/sin row (q heads cover the k heads' rows) and the mask row
        tabs = load_rope(max(lqh, lcfg["kvh"]), d, dcfg["cos"], dcfg["sin"], pos, dyn)
        mtile = nl.ndarray((lqh, books), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mtile, src=A(dmask, [[0, lqh], [1, books]], pos * books, dyn))
    for layer in range(nlayers):
        base = layer * books * dnkv
        if aw is None:
            q_r = attn_qkv_phase(y, dcfg, dlw, layer, ones, pos, dk, dv, base + pos * dnkv,
                                 dyn)
        else:
            q_r = depth_attn_qkv_te_phase(y, dcfg, dlw, aw, layer, ones, pos, dk, dv,
                                          base + pos * dnkv, dyn, tabs)
        hb_ = base + pid * lnkv  # this core's kv heads
        segs = [(lambda o=hb_: dk.ap(pattern=[[dnkv, books], [1, lnkv]], offset=o),
                 lambda o=hb_: dv.ap(pattern=[[dnkv, books], [1, lnkv]], offset=o),
                 books)]
        mask_ap = A(dmask, [[0, lqh], [1, books]], pos * books, dyn)
        o = attention_phase(q_r, lcfg, segs, mask_ap=mask_ap, mask_tile=mtile)
        if aw is None:
            y = oproj_phase(y, o, dcfg, dlw, layer)
        else:
            y = depth_oproj_te_phase(y, o, dcfg, aw, layer)
        if tw is None:
            y = mlp_phase(y, dcfg, dlw, layer, ones)
        else:
            y = depth_mlp_te_phase(y, dcfg, dlw, tw, layer, ones)
    return y


# ----------------------------------------------------------------------------- kernel

# Run depth positions 1..books-1 as an on-device loop (fori_loop) instead of unrolling.
DEPTH_LOOP = True
# Depth MLP matvecs on TensorE from per-step transposed weights (depth_transpose_phase).
DEPTH_MLP_TE = True
# Depth q/k/v and o-proj on TensorE from per-step transposed weights; wo split by its
# input dim with an fp32 partial-row exchange (depth_attn_transpose_phase).
DEPTH_ATTN_TE = True
# Programs (physical cores) the kernel is launched on: kernel[NPROG] on one LNC=2 core.
NPROG = 2
# Set by CPU-simulator tests only.
SIMULATOR = False


def make_kernel(p):
    L, H, QH, KVH, D, I = (p["layers"], p["hidden"], p["q_heads"], p["kv_heads"],
                           p["head_dim"], p["intermediate"])
    CTX, BOOKS, VOCAB = p["context"], p["codebooks"], p["audio_vocab"]
    DL, DH, DQH, DKVH, DD, DI = (p["depth_layers"], p["depth_hidden"], p["depth_q_heads"],
                                 p["depth_kv_heads"], p["depth_head_dim"],
                                 p["depth_intermediate"])

    def csm_frame_kernel(prev_codes, embed_audio, fnorm, lm_head, depth_proj, depth_fnorm,
                         codebooks_head,
                         ln1, wq, wk, wv, wo, ln2, wg, wu, wd,
                         depth_ln1, depth_wq, depth_wk, depth_wv, depth_wo, depth_ln2,
                         depth_wg, depth_wu, depth_wd,
                         kcache, vcache, bb_cos, bb_sin, dp_cos, dp_sin, bb_mask, dp_mask,
                         dp_attn_mask, emb_base):
        codes = nl.ndarray((BOOKS,), dtype=nl.int64, buffer=nl.shared_hbm)
        logits = nl.ndarray((BOOKS, VOCAB), dtype=F32, buffer=nl.shared_hbm)
        k_write = nl.ndarray((L, KVH, D), dtype=BF16, buffer=nl.shared_hbm)
        v_write = nl.ndarray((L, KVH, D), dtype=BF16, buffer=nl.shared_hbm)

        # LNC=2: the kernel runs on both physical cores (traced once per core); program_id
        # only picks row offsets, never control flow, so both cores issue the same barriers.
        pid = nl.program_id(0) if NPROG > 1 else 0
        assert nl.num_programs() == NPROG, (nl.num_programs(), NPROG)
        xchg = XchgPool()
        ones = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        codes_scr = nl.ndarray((BOOKS, 1), dtype=nl.int32, buffer=nl.hbm)

        bcfg = {"hidden": H, "qh": QH, "kvh": KVH, "d": D, "inter": I,
                "cos": bb_cos, "sin": bb_sin, "mask": bb_mask, "pid": pid, "nprog": NPROG,
                "name": "bb", "xchg": xchg}
        blw = {"ln1": ln1, "wq": wq, "wk": wk, "wv": wv, "wo": wo, "ln2": ln2,
               "wg": wg, "wu": wu, "wd": wd}
        nkv = KVH * D
        blcfg = local_heads(bcfg)
        lnkv = blcfg["kvh"] * D

        # ---- backbone
        x = embed_phase(prev_codes, embed_audio, BOOKS, VOCAB, H)
        for layer in range(L):
            q_r = attn_qkv_phase(x, bcfg, blw, layer, ones, 0, k_write, v_write, layer * nkv)
            ho = pid * lnkv  # this core's kv heads
            segs = [
                (lambda layer=layer: kcache.ap(pattern=[[nkv, CTX], [1, lnkv]],
                                               offset=layer * CTX * nkv + ho),
                 lambda layer=layer: vcache.ap(pattern=[[nkv, CTX], [1, lnkv]],
                                               offset=layer * CTX * nkv + ho), CTX),
                (lambda layer=layer: k_write.ap(pattern=[[nkv, 1], [1, lnkv]],
                                                offset=layer * nkv + ho),
                 lambda layer=layer: v_write.ap(pattern=[[nkv, 1], [1, lnkv]],
                                                offset=layer * nkv + ho), 1),
            ]
            o = attention_phase(q_r, blcfg, segs)
            x = oproj_phase(x, o, bcfg, blw, layer)
            x = mlp_phase(x, bcfg, blw, layer, ones)
        hb, code0 = head_phase(x, bcfg, fnorm, lm_head, ones, logits, codes_scr, VOCAB)

        # ---- depth decoder
        dcfg = {"hidden": DH, "qh": DQH, "kvh": DKVH, "d": DD, "inter": DI,
                "cos": dp_cos, "sin": dp_sin, "mask": dp_mask, "pid": pid, "nprog": NPROG,
                "name": "dp", "xchg": xchg}
        for layer in range(DL):  # exchange buffers used inside the depth fori_loop
            xchg.get(("dp", layer, "mlp_h"), DI)
            xchg.get(("dp", layer, "mlp_y"), DH)
            if DEPTH_ATTN_TE:
                xchg.get(("dp", layer, "o_p"), NPROG * DH, F32)
            else:
                xchg.get(("dp", layer, "o"), DQH * DD)
                xchg.get(("dp", layer, "o_y"), DH)
        xchg.get(("dp", "in"), DH)
        if DEPTH_ATTN_TE:
            xchg.get(("dp", "in_p"), NPROG * DH, F32)
        dlw = {"ln1": depth_ln1, "wq": depth_wq, "wk": depth_wk, "wv": depth_wv,
               "wo": depth_wo, "ln2": depth_ln2, "wg": depth_wg, "wu": depth_wu,
               "wd": depth_wd}
        dnkv = DKVH * DD
        dk = nl.ndarray((DL, BOOKS, dnkv), dtype=BF16, buffer=nl.hbm)
        dv = nl.ndarray((DL, BOOKS, dnkv), dtype=BF16, buffer=nl.hbm)
        zero = nl.ndarray((BOOKS, dnkv), dtype=BF16, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        for layer in range(DL):
            nisa.dma_copy(dst=dk[layer], src=zero)
            nisa.dma_copy(dst=dv[layer], src=zero)
        tw = depth_transpose_phase(dlw, DL, DH, DI, pid, NPROG) if DEPTH_MLP_TE else None
        aw = (depth_attn_transpose_phase(dlw, DL, DH, DQH, DKVH, DD, pid, NPROG, depth_proj,
                                         H) if DEPTH_ATTN_TE else None)
        code_state = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=code_state, src=code0)

        # position 0: the backbone state only fills the cache
        y = depth_input_phase(hb, dcfg, depth_proj, H)
        depth_layers_phase(y, dcfg, dlw, ones, dk, dv, dp_attn_mask, DL, BOOKS, 0, tw=tw,
                           aw=aw)

        def depth_position(pos, dyn):
            # embed code pos-1 at offset (pos-1)*vocab; predict code pos
            if DEPTH_ATTN_TE:
                yy = depth_input_te_phase(embed_audio, code_state, emb_base, pos - 1, dcfg,
                                          aw, H, dyn)
            else:
                xin = gather_row_bcast(embed_audio, H, code_state, emb_base, pos - 1, dyn)
                yy = depth_input_phase(xin, dcfg, depth_proj, H)
            yy = depth_layers_phase(yy, dcfg, dlw, ones, dk, dv, dp_attn_mask, DL, BOOKS,
                                    pos, dyn, tw=tw, aw=aw)
            c = codebook_phase(yy, dcfg, depth_fnorm, codebooks_head, ones, logits, codes_scr,
                               pos, VOCAB, dyn)
            nisa.tensor_copy(dst=code_state, src=c)

        if DEPTH_LOOP:
            # register j runs 0..books-2; position = j + 1 (static +1 folded into offsets)
            nl.fori_loop(0, BOOKS - 1, lambda j: depth_position(1, (j,)))
        else:
            for pos in range(1, BOOKS):
                depth_position(pos, None)

        cs = nl.ndarray((1, BOOKS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cs, src=codes_scr.ap(pattern=[[BOOKS, 1], [1, BOOKS]], offset=0))
        # int64 outputs are int32 inside NKI; write through an int32 view (the framework
        # widens it to int64).
        if SIMULATOR:  # the CPU simulator keeps real int64 storage
            nisa.dma_copy(dst=codes.ap(pattern=[[BOOKS, 1], [1, BOOKS]], offset=0), src=cs)
        else:
            nisa.dma_copy(dst=codes.ap(pattern=[[BOOKS, 1], [1, BOOKS]], offset=0,
                                       dtype=nl.int32), src=cs)
        return codes, logits, k_write, v_write

    # torch-neuronx persists NKI compiles across processes keyed by the kernel's name and
    # argument shapes; tag the name with this file's content so an edit never hits a stale
    # NEFF.
    import hashlib
    import os
    with open(os.path.abspath(__file__), "rb") as f:
        tag = hashlib.sha256(f.read() + repr((DEPTH_LOOP, NPROG, DEPTH_MLP_TE, DEPTH_ATTN_TE,
                                              TE_NC, TE_WEIGHT_QUEUE, DEPTH_ATTN_WQ,
                                              sorted(p.items()))).encode()
                             ).hexdigest()[:12]
    csm_frame_kernel.__name__ = f"csm_frame_kernel_{tag}"
    csm_frame_kernel.__qualname__ = f"csm_frame_kernel_{tag}"
    return nki.jit(csm_frame_kernel)[NPROG]


# ----------------------------------------------------------------------------- host constants

ROPE_THETA = 500_000.0
BACKBONE_ROPE = {"factor": 32.0, "low_freq_factor": 0.125, "high_freq_factor": 0.5,
                 "original_max_position_embeddings": 1024}
DEPTH_ROPE = {"factor": 32.0, "low_freq_factor": 0.001953125,
              "high_freq_factor": 0.0078125, "original_max_position_embeddings": 16}


def llama3_inv_freq(width, scaling):
    import math

    import torch
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, width, 2, dtype=torch.int64).float() / width))
    factor, low, high = (scaling["factor"], scaling["low_freq_factor"],
                         scaling["high_freq_factor"])
    old = scaling["original_max_position_embeddings"]
    wavelength = 2 * math.pi / inv
    scaled = torch.where(wavelength > old / low, inv / factor, inv)
    smooth = (old / wavelength - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelength < old / high) * ~(wavelength > old / low)
    return torch.where(medium, smoothed, scaled)


def rope_table(width, scaling, positions):
    """cos/sin rows (bf16-rounded, stored as fp32) for each position: [len(positions), width]."""
    import torch
    inv = llama3_inv_freq(width, scaling)
    cos, sin = [], []
    for pos in positions:
        phase = inv * float(pos)
        phase = torch.cat((phase, phase))
        cos.append(phase.cos().to(torch.bfloat16).float())
        sin.append(phase.sin().to(torch.bfloat16).float())
    return torch.stack(cos), torch.stack(sin)


def group_mask(qh, kvh):
    import torch
    g = qh // kvh
    m = torch.zeros(qh, kvh, dtype=torch.float32)
    for h in range(qh):
        m[h, h // g] = 1.0
    return m


def host_constants(p):
    """Config-only constants: RoPE tables at the fixed positions, GQA group masks, the
    depth decoder's causal mask rows and the per-codebook embedding row offsets."""
    import torch
    books, vocab = p["codebooks"], p["audio_vocab"]
    bc, bs = rope_table(p["head_dim"], BACKBONE_ROPE, [p["context"]])
    dc, ds = rope_table(p["depth_head_dim"], DEPTH_ROPE, list(range(books)))
    causal = torch.full((books, books), -30000.0, dtype=torch.float32).triu(1)
    base = (torch.arange(books, dtype=torch.int32) * vocab).reshape(books, 1)
    return {"bb_cos": bc.contiguous(), "bb_sin": bs.contiguous(),
            "dp_cos": dc.contiguous(), "dp_sin": ds.contiguous(),
            "bb_mask": group_mask(p["q_heads"], p["kv_heads"]).contiguous(),
            "dp_mask": group_mask(p["depth_q_heads"], p["depth_kv_heads"]).contiguous(),
            "dp_attn_mask": causal.contiguous(), "emb_base": base.contiguous()}


INPUT_ORDER = ("prev_codes", "embed_audio", "fnorm", "lm_head", "depth_proj", "depth_fnorm",
               "codebooks_head",
               "ln1", "wq", "wk", "wv", "wo", "ln2", "wg", "wu", "wd",
               "depth_ln1", "depth_wq", "depth_wk", "depth_wv", "depth_wo", "depth_ln2",
               "depth_wg", "depth_wu", "depth_wd",
               "kcache", "vcache")
CONST_ORDER = ("bb_cos", "bb_sin", "dp_cos", "dp_sin", "bb_mask", "dp_mask", "dp_attn_mask",
               "emb_base")


# ----------------------------------------------------------------------------- self-test

SELF_TEST_SEED = 20261125
SELF_TEST_REL = 6e-2  # bf16 step vs the bf16 eager reference: ~2-3% observed


MATVEC_SELF_TEST_REL = 3e-3


def matvec_self_test(p, device):
    """Run matvec_pl (both lanes) on the device at the largest backbone MLP shapes, split over
    the cores as mlp_phase does (gate-shaped [inter, hidden] and down-shaped [hidden, inter]),
    and compare with an fp32 CPU matvec. Raises on a mismatch, printing both."""
    import hashlib
    import os

    import torch
    H, I = p["hidden"], p["intermediate"]

    def mv_kernel(wa, xa, wb, xb_in):
        pid = nl.program_id(0) if NPROG > 1 else 0
        outs = []
        for (w, n, k, xv) in ((wa, I, H, xa), (wb, H, I, xb_in)):
            nh = n // NPROG
            xbt = nl.ndarray((P, k), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xbt, src=xv.ap(pattern=[[0, P], [1, k]], offset=0))
            t = nl.ndarray((P, nh // P), dtype=F32, buffer=nl.sbuf)
            matvec_pl(w, pid * nh * k, nh, k, xbt, t)
            o = nl.ndarray((NPROG, P, nh // P), dtype=F32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=o[pid], src=t)
            outs.append(o)
        return outs[0], outs[1]

    with open(os.path.abspath(__file__), "rb") as f:
        tag = hashlib.sha256(f.read() + repr((NPROG, H, I)).encode()).hexdigest()[:12]
    mv_kernel.__name__ = mv_kernel.__qualname__ = f"csm_matvec_selftest_{tag}"
    kern = nki.jit(mv_kernel)[NPROG]
    g = torch.Generator().manual_seed(SELF_TEST_SEED)
    wa = (torch.randn(I, H, generator=g) * 0.02).to(torch.bfloat16)
    xa = torch.randn(H, generator=g).to(torch.bfloat16)
    wb = (torch.randn(H, I, generator=g) * 0.02).to(torch.bfloat16)
    xbv = torch.randn(I, generator=g).to(torch.bfloat16)
    outs = kern(wa.to(device), xa.to(device), wb.to(device), xbv.to(device))
    bad = []
    for name, o, w, xv in (("gate-shaped", outs[0], wa, xa), ("down-shaped", outs[1], wb, xbv)):
        o = o.cpu().float().reshape(-1)  # [core, p, r] -> row index core*nh + p*R + r
        r = w.float() @ xv.float()
        rel = ((o - r).norm() / r.norm()).item()
        if not rel < MATVEC_SELF_TEST_REL:
            bad.append(f"{name} rel {rel:.4g}: kernel {o[:6].tolist()} ref {r[:6].tolist()}")
    if bad:
        raise RuntimeError("matvec_pl self-test failed: " + "; ".join(bad))


def self_test(kernel, p, device, consts, stall_s=600.0):
    """Run the kernel once on fixed inputs at the full geometry and compare it with the
    PyTorch reference, teacher-forced on the kernel's own codes (so a near-tie cannot
    cascade). Codes must equal the argmax of the kernel's own logits rows (exact), and
    logits / k_write / v_write must match within SELF_TEST_REL. Raises on a mismatch, an
    error, or when the first call stalls past stall_s."""
    import os
    import sys
    import threading
    import time
    from types import SimpleNamespace

    import torch
    try:
        from megabench.tasks import csm
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from reference.megabench.tasks import csm

    case = SimpleNamespace(params=p)
    t = csm.make_inputs(case, SELF_TEST_SEED, "cpu")
    ti = {k: v.contiguous().to(device) for k, v in t.items()}
    done = threading.Event()

    def watchdog():
        if not done.wait(stall_s):
            print(f"csm self-test: kernel compile+first call stalled > {stall_s:.0f} s",
                  file=sys.stderr, flush=True)
            os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.time()
    matvec_self_test(p, device)
    print(f"csm matvec_pl self-test ok ({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
    out = kernel(*([ti[n] for n in INPUT_ORDER] + consts))
    torch.neuron.synchronize()
    done.set()
    out = [o.cpu() for o in out]
    codes, logits = out[0].to(torch.int64), out[1]
    ref = csm.reference(case, t, forced_codes=codes)
    bad = []
    if not torch.equal(codes, logits.argmax(dim=-1).to(torch.int64)):
        bad.append(f"codes {codes.tolist()} != argmax(logits) "
                   f"{logits.argmax(dim=-1).tolist()}")
    for name, o in zip(("logits", "k_write", "v_write"), out[1:]):
        r = ref[name].float()
        rel = ((o.float() - r).norm() / r.norm()).item()
        if not rel < SELF_TEST_REL:
            bad.append(f"{name} rel {rel:.4g} (max abs {(o.float() - r).abs().max().item():.4g})")
    for k in t:
        if not torch.equal(ti[k].cpu(), t[k]):
            bad.append(f"input {k} modified")
    del ti
    if bad:
        raise RuntimeError("csm kernel self-test failed: " + "; ".join(bad))
    print(f"csm self-test ok ({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
