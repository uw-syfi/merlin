"""One NKI kernel for one whole Gemma-3 W4A16 decode step on one tensor-parallel rank.

Layouts (per rank, batch 1, one new token at position ``context``):

* The residual stream is a ``[128, 20]`` fp32 tile in the matvec input ("x4") order, so the
  rmsnorms and residual adds run on 128 lanes; the pre-norms write the bf16 x4 matvec input
  directly. Other activation vectors live as rows on SBUF partition 0 (``[1, n]``), fp32 for
  the matvec outputs, bf16 where they feed the Tensor Engine.
* W4 matvec: the packed ``[out, in/2]`` uint8 weight is read as ``[out, in/4]`` uint16 and
  DMA-transposed into SBUF so that partition ``p`` of input tile ``t`` holds the four input
  columns ``t*512 + 4p .. 4p+3`` (nibble ``k`` of the uint16 is column ``4p+k``). Two masks
  split each word into fp8 byte planes ([n0, n2] and [n1, n3]) that the Tensor Engine reads
  directly (byte k as float8_e4m3 is k * 2^-9), against the matching activation column x512
  (stationary ``[128, 1]``, moving ``[128, <=512]`` at stride 2), accumulating fp32 in PSUM.
  The +8 offset (8 * sum(x), accumulated the same way) and the per-output-row scale are
  applied once to the result.
  The activation is first scattered into the "x4" layout ``x4[p, 4t + k] = x[t*512 + 4p + k]``.
* Cross-rank sums (attention-out and MLP-down partial outputs) and the vocab-sharded argmax
  use SBUF collectives inside the kernel.
* LNC=2: the kernel is traced once per physical core of the rank (``nl.program_id(0)``).
  Core c computes half of the output rows of the o-proj, gate, up and down matvecs and half of
  the rank's vocab shard (q/K/V and attention run on both cores); ``nisa.sendrecv`` exchanges
  the halves (gelu*up, the all-reduced o-proj/down rows, the argmax pair). Each core
  all-reduces only its half of a row across ranks.

Phases (each a function): embed -> per layer [rmsnorm -> qkv -> qk-norm/rope -> attention ->
o-proj -> all-reduce -> rmsnorm+residual -> rmsnorm -> gate/up -> gelu*up -> down ->
all-reduce -> rmsnorm+residual] -> final norm -> lm_head shard -> argmax across ranks.
"""

from __future__ import annotations

import math

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

P = 128          # partitions
NT = 512         # output columns per matmul (PSUM bank of fp32)
EPS = 1e-6
BIG = 1.0e9


# ----------------------------------------------------------------------------- small helpers

def _row(t_hbm, n, offset, dtype=None):
    """Load ``n`` contiguous elements of an HBM tensor at ``offset`` into a [1, n] SBUF row."""
    sb = nl.ndarray((1, n), dtype=dtype or t_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=sb, src=t_hbm.ap(pattern=[[n, 1], [1, n]], offset=offset))
    return sb


def _rms_row(x, n, w_hbm, w_off, out):
    """out[0, :n] = x * rsqrt(mean(x^2) + eps) * (1 + w)   (fp32 math, Gemma offset weight)."""
    sq = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=x, data2=x, op=nl.multiply)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1)
    var = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / n, op1=nl.add, operand1=EPS)
    std = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=std, op=nl.sqrt, data=var)
    rstd = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rstd, data=std)
    w = _row(w_hbm, n, w_off)
    w1 = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w1, data=w, op0=nl.add, operand0=1.0)
    xs = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xs, data=x, op0=nl.multiply, operand0=rstd)
    nisa.tensor_tensor(dst=out, data1=xs, data2=w1, op=nl.multiply)


def _row_to_x4(row_bf, n, one):
    """[1, n] bf16 row -> [128, 4*(n/512)] bf16 with x4[p, 4t+k] = row[t*512 + 4p + k]."""
    T = n // NT
    ps = nl.ndarray((P, 4 * T), dtype=nl.float32, buffer=nl.psum)
    for t in range(T):
        for k in range(4):
            c = 4 * t + k
            nisa.nc_matmul(dst=ps[0:P, c:c + 1],
                           stationary=row_bf.ap(pattern=[[n, 1], [4, P]], offset=t * NT + k),
                           moving=one)
    x4 = nl.ndarray((P, 4 * T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x4, src=ps)
    return x4


def _row_to_cols(row_bf, n, one):
    """[1, n] bf16 row -> [128, n/128] bf16 with cols[p, c] = row[c*128 + p]."""
    C = n // P
    ps = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.psum)
    for c in range(C):
        nisa.nc_matmul(dst=ps[0:P, c:c + 1], stationary=row_bf[0:1, c * P:(c + 1) * P], moving=one)
    cols = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cols, src=ps)
    return cols


# ----------------------------------------------------------------------------- residual tile
# The residual stream lives in the matvec input layout: x4[p, 4t + k] = x[t*512 + 4p + k],
# [128, 4*(n/512)] fp32, so every norm / residual pass runs on 128 lanes of ~20 elements.

def _x4_pattern(n):
    """HBM access pattern reading n contiguous elements in x4 order ([128, n/512, 4])."""
    return [[4, P], [NT, n // NT], [1, 4]]


def _norm_w_x4(w_hbm, off, n):
    """(1 + w[off:off+n]) in x4 order, [128, 4*(n/512)] fp32. Independent of x."""
    C = 4 * (n // NT)
    wb = nl.ndarray((P, n // NT, 4), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=wb, src=w_hbm.ap(pattern=_x4_pattern(n), offset=off))
    w1 = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w1, data=wb.reshape((P, C)), op0=nl.add, operand0=1.0)
    return w1


def _row_to_x4_ps(row_f32, n, one_f32):
    """[1, n] fp32 row -> [128, 4*(n/512)] fp32 PSUM in x4 order (bit-exact PE transposes)."""
    T = n // NT
    ps = nl.ndarray((P, 4 * T), dtype=nl.float32, buffer=nl.psum)
    for t in range(T):
        for k in range(4):
            c = 4 * t + k
            nisa.nc_matmul(dst=ps[0:P, c:c + 1],
                           stationary=row_f32.ap(pattern=[[n, 1], [4, P]], offset=t * NT + k),
                           moving=one_f32, is_transpose=True)
    return ps


def _rms_x4(x4, n, w1, cst, out):
    """out = x4 * rsqrt(mean(x^2) + eps) * w1 over a [128, C] x4 tile (SBUF or PSUM, fp32).

    The per-lane sums of squares are added over the 128 lanes and broadcast back to every lane
    by one fp32 matmul against an all-ones [128, 128] stationary.
    """
    C = x4.shape[1]
    sq = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=x4, reduce_op=nl.add, reduce_res=ss,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=cst["ones"], moving=ss, is_stationary_onezero=True)
    std = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=std, op=nl.sqrt, data=tot, bias=cst["eps"], scale=1.0 / n)
    rstd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rstd, data=std)
    nisa.scalar_tensor_tensor(dst=out, data=x4, op0=nl.multiply, operand0=rstd,
                              op1=nl.multiply, operand1=w1)


def _post_norm_add_x4(row, n, w1, cst, x4):
    """x4 += rmsnorm(row) * w1, with row a [1, n] fp32 matvec/all-reduce output."""
    r4 = _row_to_x4_ps(row, n, cst["one32"])
    rn = nl.ndarray((P, 4 * (n // NT)), dtype=nl.float32, buffer=nl.sbuf)
    _rms_x4(r4, n, w1, cst, rn)
    nisa.tensor_tensor(dst=x4, data1=x4, data2=rn, op=nl.add)


# ----------------------------------------------------------------------------- W4 matvec phase

def _w4_matvec(w_hbm, s_hbm, layer, n_out, n_in, x4, out, row0=0, n_rows=None):
    """out[0, r] (fp32) = scale[layer, r] * (dequant(W[layer]) @ x)[r] for the output rows
    r in [row0, row0 + n_rows) (default: all ``n_out``), x given in x4 layout.

    ``w_hbm`` is [L, n_out, n_in/2] uint8 (two int4 per byte, +8 offset, low nibble = even
    column); ``s_hbm`` is [L, n_out] fp32; ``out`` is the full [1, n_out] row.

    Dequant by fp8 bitcast: a byte ``0000kkkk`` read as float8_e4m3 (bias 7) is exactly
    ``k * 2^-9`` (k < 8 subnormal). For a transposed uint16 word holding nibbles n0..n3,
    ``w & 0x0F0F`` has bytes [n0, n2] and ``(w >> 4) & 0x0F0F`` has [n1, n3]; each is a
    matmul-ready fp8 moving plane (stride 2), so VectorE does 2 ops per 4 nibbles. The planes
    are allocated as fp8 tiles that the Tensor Engine reads directly; VectorE writes them
    through a uint16 view. x is pre-scaled by 512 (exact in bf16), so PSUM holds
    ``sum_i x_i k_i`` and ``out = scale * (acc - 8 * sum(x))``, with ``8 * sum(x)``
    accumulated on the Tensor Engine with the same operands and order as ``acc`` so that
    zero weights give an exact zero.
    """
    w16 = w_hbm.view(nl.uint16)            # [L, n_out, n_in/4]
    kq = n_in // 4
    T = n_in // NT
    C4 = 4 * T
    x512 = nl.ndarray((P, C4), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x512, data=x4, op0=nl.multiply, operand0=512.0)
    e8 = nl.ndarray((P, 1), dtype=nl.float8_e4m3, buffer=nl.sbuf)   # byte 8 = 2^-6
    nisa.memset(dst=e8, value=2.0 ** -6)
    sps = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    for c in range(C4):
        nisa.nc_matmul(dst=sps, stationary=x512[0:P, c:c + 1], moving=e8, accumulate=(c > 0))
    off = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off, src=sps)
    r_end = n_out if n_rows is None else row0 + n_rows
    for n0 in range(row0, r_end, NT):
        nn = min(NT, r_end - n0)
        acc = nl.ndarray((1, nn), dtype=nl.float32, buffer=nl.psum)
        for t in range(T):
            wt = nl.ndarray((P, nn), dtype=nl.uint16, buffer=nl.sbuf)
            nisa.dma_transpose(dst=wt, src=w16.ap(pattern=[[kq, nn], [1, P]],
                                                  offset=(layer * n_out + n0) * kq + t * P))
            lo8 = nl.ndarray((P, 2 * nn), dtype=nl.float8_e4m3, buffer=nl.sbuf)  # (n0, n2)
            hi8 = nl.ndarray((P, 2 * nn), dtype=nl.float8_e4m3, buffer=nl.sbuf)  # (n1, n3)
            nisa.tensor_scalar(dst=lo8.view(nl.uint16), data=wt, op0=nl.bitwise_and,
                               operand0=0x0F0F)
            nisa.tensor_scalar(dst=hi8.view(nl.uint16), data=wt, op0=nl.right_shift,
                               operand0=4, op1=nl.bitwise_and, operand1=0x0F0F)
            for k, (pl, b) in enumerate(((lo8, 0), (hi8, 0), (lo8, 1), (hi8, 1))):
                c = 4 * t + k
                nisa.nc_matmul(dst=acc, stationary=x512[0:P, c:c + 1],
                               moving=pl[0:P, b:2 * nn:2], accumulate=(t > 0 or k > 0))
        sc = _row(s_hbm, nn, layer * n_out + n0)
        cen = nl.ndarray((1, nn), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cen, data=acc, op0=nl.subtract, operand0=off)
        nisa.tensor_tensor(dst=out[0:1, n0:n0 + nn], data1=cen, data2=sc, op=nl.multiply)


# ----------------------------------------------------------------------------- collectives

DBG_SLOTS = 16
DBG_W = 2560


def _dbg(g, l, slot, row, n):
    """Diagnosis only (``dbg=True``): copy a [1, n] row of layer ``dbg_layer`` into dbg[core, slot, :n]."""
    if g["DBG"] is None or l != g["DBG_L"]:
        return
    f = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=f, src=row)
    nisa.dma_copy(dst=g["DBG"].ap(pattern=[[n, 1], [1, n]],
                                  offset=(g["C"] * DBG_SLOTS + slot) * DBG_W), src=f)


def _dbg2(g, l, slot, tile, cols, col0):
    """Diagnosis only: copy a [128, cols] SBUF tile of layer ``dbg_layer`` into dbg2[core, slot, :, col0:]."""
    if g["DBG"] is None or l != g["DBG_L"]:
        return
    f = nl.ndarray((P, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=f, src=tile)
    nisa.dma_copy(dst=g["DBG2"].ap(pattern=[[256, P], [1, cols]],
                                   offset=(g["C"] * 2 + slot) * P * 256 + col0), src=f)


def _gather_row(row, n, g):
    """Both physical cores of the rank hold their own 1/NC slice of the [1, n] SBUF ``row``
    (core c: columns [c*n/NC, (c+1)*n/NC)); exchange so both hold all of it."""
    NC, c = g["NC"], g["C"]
    if NC == 1:
        return
    h = n // NC
    o = 1 - c
    if g["XCHG"] == "hbm":
        # Through a shared-HBM scratch row: write own half, barrier, read the other half.
        buf = nl.ndarray((1, n), dtype=row.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=buf[0:1, c * h:(c + 1) * h], src=row[0:1, c * h:(c + 1) * h])
        nisa.core_barrier(data=buf, cores=(0, 1))
        nisa.dma_copy(dst=row[0:1, o * h:(o + 1) * h], src=buf[0:1, o * h:(o + 1) * h])
    else:
        nisa.sendrecv(src=row[0:1, c * h:(c + 1) * h], dst=row[0:1, o * h:(o + 1) * h],
                      send_to_rank=o, recv_from_rank=o, pipe_id=0)


def _all_reduce_split(x, n, g, rg):
    """Cross-rank sum of the [1, n] fp32 row of which this core computed only its own slice
    (see _gather_row): each core all-reduces its slice with the same core of the other ranks,
    then the two cores exchange slices. Returns the full summed row on both cores."""
    if g["WORLD"] == 1:
        _gather_row(x, n, g)
        return x
    h = n // g["NC"]
    c = g["C"]
    y = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    if g["AR_TMP"]:
        # Collective into its own whole tile, then copy into this core's slice of the row.
        t = nl.ndarray((1, h), dtype=nl.float32, buffer=nl.sbuf)
        ncc.all_reduce(srcs=[x[0:1, c * h:(c + 1) * h]], dsts=[t], replica_group=rg, op=nl.add)
        nisa.tensor_copy(dst=y[0:1, c * h:(c + 1) * h], src=t)
    else:
        ncc.all_reduce(srcs=[x[0:1, c * h:(c + 1) * h]], dsts=[y[0:1, c * h:(c + 1) * h]],
                       replica_group=rg, op=nl.add)
    _gather_row(y, n, g)
    return y


# ----------------------------------------------------------------------------- attention phase

def _rope_row(src, cs, kind, out):
    """out = src * cos + rotate_half(src) * sin over a [1, 256] row (fp32)."""
    half = 128
    cos = cs[0:1, kind * 512:kind * 512 + 256]
    sin = cs[0:1, kind * 512 + 256:kind * 512 + 512]
    a = src[0:1, 0:half]
    b = src[0:1, half:2 * half]
    t1 = nl.ndarray((1, half), dtype=nl.float32, buffer=nl.sbuf)
    t2 = nl.ndarray((1, half), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t1, data1=a, data2=cos[0:1, 0:half], op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=b, data2=sin[0:1, 0:half], op=nl.multiply)
    nisa.tensor_tensor(dst=out[0:1, 0:half], data1=t1, data2=t2, op=nl.subtract)
    t3 = nl.ndarray((1, half), dtype=nl.float32, buffer=nl.sbuf)
    t4 = nl.ndarray((1, half), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t3, data1=b, data2=cos[0:1, half:2 * half], op=nl.multiply)
    nisa.tensor_tensor(dst=t4, data1=a, data2=sin[0:1, half:2 * half], op=nl.multiply)
    nisa.tensor_tensor(dst=out[0:1, half:2 * half], data1=t3, data2=t4, op=nl.add)


def _attention_block(l, x, g, w, one, cs, rg, k_out, v_out, cst):
    # q, K, V and the attention of all of the rank's q heads run on both physical cores; only
    # the o-proj rows are split (a one-q-head-per-core version failed the device self-test).
    H, D, NQ, CTX, L = g["H"], g["D"], g["NQ"], g["CTX"], g["L"]
    QD = NQ * D
    w1_ln1 = _norm_w_x4(w["ln1"], l * H, H)
    w1_ln2 = _norm_w_x4(w["ln2"], l * H, H)
    x4 = nl.ndarray((P, 4 * (H // NT)), dtype=nl.bfloat16, buffer=nl.sbuf)
    _rms_x4(x, H, w1_ln1, cst, x4)
    q = nl.ndarray((1, QD), dtype=nl.float32, buffer=nl.sbuf)
    k = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
    v = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
    _w4_matvec(w["wq"], w["wq_scale"], l, QD, H, x4, q)
    _w4_matvec(w["wk"], w["wk_scale"], l, D, H, x4, k)
    _w4_matvec(w["wv"], w["wv_scale"], l, D, H, x4, v)

    kind = 0 if (l + 1) % 6 != 0 else 1   # 0: local (sliding) layer, 1: global layer
    qr = nl.ndarray((1, QD), dtype=nl.float32, buffer=nl.sbuf)
    for h in range(NQ):
        qh = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        _rms_row(q[0:1, h * D:(h + 1) * D], D, w["qn"], l * D, qh)
        _rope_row(qh, cs, kind, qr[0:1, h * D:(h + 1) * D])
    kh = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
    _rms_row(k, D, w["kn"], l * D, kh)
    kr = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
    _rope_row(kh, cs, kind, kr)

    # The new K/V rows (bf16) are both outputs and the attention's last key/value.
    k_bf = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.sbuf)
    v_bf = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=k_bf, src=kr)
    nisa.tensor_copy(dst=v_bf, src=v)
    if g["C"] == 0:   # both cores compute the same K/V rows; one writes them
        nisa.dma_copy(dst=k_out.ap(pattern=[[D, 1], [1, D]], offset=l * D), src=k_bf)
        nisa.dma_copy(dst=v_out.ap(pattern=[[D, 1], [1, D]], offset=l * D), src=v_bf)

    q_bf = nl.ndarray((1, QD), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q_bf, src=qr)
    qcols = _row_to_cols(q_bf, QD, one)          # [128, NQ*2]
    kcols = _row_to_cols(k_bf, D, one)           # [128, 2]
    DC = D // P

    # K cache transposed to [d, t] with the new key as column CTX, so each head's 129 scores
    # are one matmul accumulation group (j38: with the new key's score as a second group into
    # the same PSUM tile, head 0's scores came out wrong on the device depending on the
    # schedule, in the split and in the redundant kernel alike). V cache in natural [t, d].
    # (The DMA transposes land in their own [P, DC, CTX] tile: a transpose destination must be
    # 32-byte aligned, which a CTX + 1 row pitch breaks - j41 compile error.)
    kt = nl.ndarray((P, DC, CTX), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c in range(DC):
        nisa.dma_transpose(dst=kt[0:P, c, 0:CTX],
                           src=w["kcache"].ap(pattern=[[D, CTX], [1, P]], offset=l * CTX * D + c * P))
    ktk = nl.ndarray((P, DC, CTX + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ktk[0:P, 0:DC, 0:CTX], src=kt)
    for c in range(DC):
        nisa.tensor_copy(dst=ktk[0:P, c, CTX:CTX + 1], src=kcols[0:P, c:c + 1])
    vs = nl.ndarray((CTX, D), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=vs, src=w["vcache"].ap(pattern=[[D, CTX], [1, D]], offset=l * CTX * D))
    _dbg(g, l, 11, qr, QD)
    _dbg(g, l, 12, k_bf, D)
    _dbg(g, l, 13, v_bf, D)
    for c in range(DC):
        _dbg2(g, l, 0, kt[0:P, c, 0:CTX], CTX, c * CTX)
    _dbg2(g, l, 1, vs, D, 0)

    attn = nl.ndarray((1, QD), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h in range(NQ):
        s_ps = nl.ndarray((1, CTX + 1), dtype=nl.float32, buffer=nl.psum)
        for c in range(DC):
            nisa.nc_matmul(dst=s_ps, stationary=qcols[0:P, h * DC + c:h * DC + c + 1],
                           moving=ktk[0:P, c, 0:CTX + 1], accumulate=(c > 0))
        s = nl.ndarray((1, CTX + 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=s, data=s_ps, op0=nl.multiply, operand0=1.0 / math.sqrt(D))
        if h < 2:
            _dbg(g, l, 14 + h, s, CTX + 1)
        m = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1)
        negm = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=m, op0=nl.multiply, operand0=-1.0)
        e = nl.ndarray((1, CTX + 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=e, op=nl.exp, data=s, bias=negm, scale=1.0)
        den = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=den, op=nl.add, data=e, axis=1)
        rden = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rden, data=den)
        p_bf = nl.ndarray((1, CTX + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=p_bf, data=e, op0=nl.multiply, operand0=rden)
        pt_ps = nl.ndarray((CTX, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pt_ps, stationary=p_bf[0:1, 0:CTX], moving=one)
        pt = nl.ndarray((CTX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pt, src=pt_ps)
        o_ps = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=o_ps, stationary=pt, moving=vs, accumulate=False)
        nisa.nc_matmul(dst=o_ps, stationary=p_bf[0:1, CTX:CTX + 1], moving=v_bf, accumulate=True)
        nisa.tensor_copy(dst=attn[0:1, h * D:(h + 1) * D], src=o_ps)

    # Both cores hold all heads' attention output; each computes half of the o-proj rows.
    _dbg(g, l, 0, q, QD)
    _dbg(g, l, 1, attn, QD)
    a4 = _row_to_x4(attn, QD, one)
    o = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    HC = H // g["NC"]
    _w4_matvec(w["wo"], w["wo_scale"], l, H, QD, a4, o, row0=g["C"] * HC, n_rows=HC)
    _dbg(g, l, 2, o, H)
    o = _all_reduce_split(o, H, g, rg)
    _dbg(g, l, 3, o, H)
    _post_norm_add_x4(o, H, w1_ln2, cst, x)


# ----------------------------------------------------------------------------- MLP phase

def _mlp_block(l, x, g, w, one, rg, cst):
    H, I = g["H"], g["I"]
    NC, C = g["NC"], g["C"]
    IC, HC = I // NC, H // NC          # this core's gate/up rows and down rows
    w1_ln3 = _norm_w_x4(w["ln3"], l * H, H)
    w1_ln4 = _norm_w_x4(w["ln4"], l * H, H)
    x4 = nl.ndarray((P, 4 * (H // NT)), dtype=nl.bfloat16, buffer=nl.sbuf)
    _rms_x4(x, H, w1_ln3, cst, x4)
    gate = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
    up = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
    _w4_matvec(w["wg"], w["wg_scale"], l, I, H, x4, gate, row0=C * IC, n_rows=IC)
    _w4_matvec(w["wu"], w["wu_scale"], l, I, H, x4, up, row0=C * IC, n_rows=IC)
    act = nl.ndarray((1, IC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=act, op=nl.gelu_apprx_tanh, data=gate[0:1, C * IC:(C + 1) * IC])
    hmid = nl.ndarray((1, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hmid[0:1, C * IC:(C + 1) * IC], data1=act, data2=up[0:1, C * IC:(C + 1) * IC], op=nl.multiply)
    _dbg(g, l, 5, gate, I)
    _dbg(g, l, 6, up, I)
    _gather_row(hmid, I, g)
    _dbg(g, l, 7, hmid, I)
    h4 = _row_to_x4(hmid, I, one)
    d = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    _w4_matvec(w["wd"], w["wd_scale"], l, H, I, h4, d, row0=C * HC, n_rows=HC)
    _dbg(g, l, 8, d, H)
    d = _all_reduce_split(d, H, g, rg)
    _dbg(g, l, 9, d, H)
    _post_norm_add_x4(d, H, w1_ln4, cst, x)


# ----------------------------------------------------------------------------- head phase

def _best_of(vals, idxs, n, out_v, out_i):
    """Max value and the smallest index attaining it over [1, n] rows (fp32)."""
    nisa.tensor_reduce(dst=out_v, op=nl.maximum, data=vals, axis=1)
    eq = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=vals, op0=nl.equal, operand0=out_v)
    pen = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pen, data=eq, op0=nl.multiply, operand0=-BIG, op1=nl.add, operand1=BIG)
    cand = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cand, data1=idxs, data2=pen, op=nl.add)
    nisa.tensor_reduce(dst=out_i, op=nl.minimum, data=cand, axis=1)


def _lm_head(x, g, w, one, rg, logits_out, tok_out, cst):
    H, VL, NC, C = g["H"], g["VL"], g["NC"], g["C"]
    VC = VL // NC                       # this core's vocab rows: [C*VC, (C+1)*VC) of the shard
    LOFF = C * VC                       # ... as an offset into logits_out
    VOFF = g["VOFF"] + LOFF             # ... as a global token id
    xn4 = nl.ndarray((P, H // NT, 4), dtype=nl.bfloat16, buffer=nl.sbuf)
    _rms_x4(x, H, _norm_w_x4(w["fnorm"], 0, H), cst, xn4.reshape((P, 4 * (H // NT))))
    # x4 order -> row through a small HBM scratch (once per step), then row -> columns.
    xs = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=xs.ap(pattern=_x4_pattern(H), offset=0), src=xn4)
    xn = _row(xs, H, 0)
    xc = _row_to_cols(xn, H, one)                # [128, H/128]
    HC = H // P
    emb = w["embed"]
    NV = VC // NT
    for vc in range(NV):
        acc = nl.ndarray((1, NT), dtype=nl.float32, buffer=nl.psum)
        for c in range(HC):
            et = nl.ndarray((P, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_transpose(dst=et, src=emb.ap(pattern=[[H, NT], [1, P]],
                                                  offset=(VOFF + vc * NT) * H + c * P))
            nisa.nc_matmul(dst=acc, stationary=xc[0:P, c:c + 1], moving=et, accumulate=(c > 0))
        lg = nl.ndarray((1, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lg, src=acc)
        nisa.dma_copy(dst=logits_out.ap(pattern=[[VL, 1], [1, NT]], offset=LOFF + vc * NT), src=lg)

    # Argmax over this core's part of the shard: one 512-wide chunk per partition (it reads
    # back only what this core wrote).
    lt = nl.ndarray((NV, NT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lt, src=logits_out.ap(pattern=[[NT, NV], [1, NT]], offset=LOFF))
    mx = nl.ndarray((NV, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=mx, src=lt)
    ix = nl.ndarray((NV, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(dst=ix, data=lt, vals=mx)
    base = nl.ndarray((NV, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=base, pattern=[[0, 1]], offset=VOFF, channel_multiplier=NT)
    basef = nl.ndarray((NV, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=basef, src=base)
    ixf = nl.ndarray((NV, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ixf, src=ix[0:NV, 0:1])
    pair = nl.ndarray((NV, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pair[0:NV, 0:1], src=mx[0:NV, 0:1])
    nisa.tensor_tensor(dst=pair[0:NV, 1:2], data1=ixf, data2=basef, op=nl.add)
    scratch = nl.ndarray((NV, 2), dtype=nl.float32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=scratch, src=pair)
    prow = nl.ndarray((1, 2 * NV), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=prow, src=scratch.ap(pattern=[[2 * NV, 1], [1, 2 * NV]], offset=0))
    loc = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    _best_of(prow.ap(pattern=[[2 * NV, 1], [2, NV]], offset=0),
             prow.ap(pattern=[[2 * NV, 1], [2, NV]], offset=1), NV, loc[0:1, 0:1], loc[0:1, 1:2])
    if NC > 1:
        # Exchange the two cores' (max, index) pairs and keep the better (lowest index on ties).
        both = nl.ndarray((1, 2 * NC), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=both[0:1, 2 * C:2 * C + 2], src=loc)
        _gather_row(both, 2 * NC, g)
        loc = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        _best_of(both.ap(pattern=[[2 * NC, 1], [2, NC]], offset=0),
                 both.ap(pattern=[[2 * NC, 1], [2, NC]], offset=1), NC, loc[0:1, 0:1], loc[0:1, 1:2])

    W = g["WORLD"]
    if W > 1:
        gat = nl.ndarray((1, 2 * W), dtype=nl.float32, buffer=nl.sbuf)
        ncc.all_gather(srcs=[loc], dsts=[gat], replica_group=rg, collective_dim=1)
        fin = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        _best_of(gat.ap(pattern=[[2 * W, 1], [2, W]], offset=0),
                 gat.ap(pattern=[[2 * W, 1], [2, W]], offset=1), W, fin[0:1, 0:1], fin[0:1, 1:2])
    else:
        fin = loc
    tok = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=tok, value=0)
    nisa.tensor_copy(dst=tok[0:1, 0:1], src=fin[0:1, 1:2])
    if C == 0:
        nisa.dma_copy(dst=tok_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=tok)


# ----------------------------------------------------------------------------- the kernel

@nki.jit
def gemma_w4_step(token, embed, ln1, ln2, ln3, ln4, qn, kn, fnorm,
                  wq, wq_scale, wk, wk_scale, wv, wv_scale, wo, wo_scale,
                  wg, wg_scale, wu, wu_scale, wd, wd_scale, kcache, vcache, rope_cs,
                  tok_out, n_layers: int, world: int, rank: int, xchg: str = "sr",
                  ar_tmp: bool = True, split: bool = True, dbg: bool = False,
                  dbg_layer: int = 0):
    """One decode step on one rank (both physical cores of its LNC=2 logical core). ``tok_out`` is a 2-int32 (one int64) HBM buffer that
    receives the next token; returns (logits [1, V/world] fp32, k_write, v_write)."""
    L = n_layers
    H = embed.shape[1]
    D = qn.shape[1]
    NQ = wq.shape[1] // D
    I = wg.shape[1]
    CTX = kcache.shape[1]
    VL = embed.shape[0] // world
    # LNC=2: the kernel is traced once per physical core (program_id 0 / 1) of this rank's
    # logical core. Each core computes its own half of every matvec's output rows, of the q
    # heads and of the vocab shard; the halves are exchanged with nisa.sendrecv.
    NC, C = nl.num_programs(), nl.program_id(0)
    if not split:   # control: both cores do all the work redundantly (the parent's behaviour)
        NC, C = 1, 0
    assert NC in (1, 2) and NQ % NC == 0 and H % NC == 0 and I % NC == 0 and (VL // NC) % NT == 0
    g = dict(H=H, D=D, NQ=NQ, I=I, CTX=CTX, L=L, VL=VL, VOFF=rank * VL, WORLD=world, NC=NC, C=C,
             XCHG=xchg, AR_TMP=ar_tmp, DBG=None, DBG_L=dbg_layer)
    if dbg:
        g["DBG"] = nl.ndarray((2, DBG_SLOTS, DBG_W), dtype=nl.float32, buffer=nl.shared_hbm)
        g["DBG2"] = nl.ndarray((2, 2, P, 256), dtype=nl.float32, buffer=nl.shared_hbm)
    w = dict(embed=embed, ln1=ln1, ln2=ln2, ln3=ln3, ln4=ln4, qn=qn, kn=kn, fnorm=fnorm,
             wq=wq, wq_scale=wq_scale, wk=wk, wk_scale=wk_scale, wv=wv, wv_scale=wv_scale,
             wo=wo, wo_scale=wo_scale, wg=wg, wg_scale=wg_scale, wu=wu, wu_scale=wu_scale,
             wd=wd, wd_scale=wd_scale, kcache=kcache, vcache=vcache)
    rg = ncc.ReplicaGroup([list(range(world))]) if world > 1 else None

    logits_out = nl.ndarray((1, VL), dtype=nl.float32, buffer=nl.shared_hbm)
    k_out = nl.ndarray((L, 1, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    v_out = nl.ndarray((L, 1, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    one = nl.ndarray((1, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    cst = dict(ones=nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf),
               one32=nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf),
               eps=nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf))
    nisa.memset(dst=cst["ones"], value=1.0)
    nisa.memset(dst=cst["one32"], value=1.0)
    nisa.memset(dst=cst["eps"], value=EPS)
    cs = nl.ndarray((1, 1024), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=rope_cs.ap(pattern=[[1024, 1], [1, 1024]], offset=0))

    # Embedding row of the token, scaled by sqrt(hidden), as the fp32 residual stream.
    tok = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tok, src=token.ap(pattern=[[1, 1], [1, 1]], offset=0))
    erow = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=erow, src=embed.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=tok,
                                         indirect_dim=0))
    # Residual stream as an x4-order [128, H/128] fp32 tile (bf16 transposes are exact).
    x = nl.ndarray((P, 4 * (H // NT)), dtype=nl.float32, buffer=nl.sbuf)
    e4 = nl.ndarray((P, 4 * (H // NT)), dtype=nl.float32, buffer=nl.psum)
    for t in range(H // NT):
        for k in range(4):
            nisa.nc_matmul(dst=e4[0:P, 4 * t + k:4 * t + k + 1],
                           stationary=erow.ap(pattern=[[H, 1], [4, P]], offset=t * NT + k),
                           moving=one)
    nisa.tensor_scalar(dst=x, data=e4, op0=nl.multiply, operand0=math.sqrt(H))

    for l in range(L):
        _attention_block(l, x, g, w, one, cs, rg, k_out, v_out, cst)
        _mlp_block(l, x, g, w, one, rg, cst)

    _lm_head(x, g, w, one, rg, logits_out, tok_out, cst)
    if dbg:
        return logits_out, k_out, v_out, g["DBG"], g["DBG2"]
    return logits_out, k_out, v_out
