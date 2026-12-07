"""NKI decode full-attention core (one new token per slot, all slots, one KV head per rank).

Same math as the reference eager attention in ``model._attn_decode`` ("xla" mode):

    s     = bf16(q @ K^T) * hd**-0.5          (BF16 QK^T, FP32 PE accumulation, scale is 2^-4: exact)
    s     = -inf where kpos > pos              (FP32)
    p     = bf16(exp(s - max) * (1/sum))       (exact two-pass FP32 softmax over the bucket)
    out   = bf16(p @ V)                         (FP32 PE accumulation over positions, in order)

Why a kernel: the compiler lowers the XLA form by re-laying the bucketed K/V cache out through
HBM every step (~4.8k PE identity transposes plus ~300 MB of extra DMA per call at bucket 2048,
evidence/h8/timings.md).  Here each slot's K and V rows are streamed from HBM once:

  K^T  [hd, pos] tiles: K rows [pos, hd] loaded in their natural layout, PE transposes (exact; the
       DMA transpose forms were slower: software DGE ~3.1 ms/call, hardware DGE 0.65, this 0.31)
  QK   G slots share one PSUM tile [G*NQ, chunk]: slot j's q heads sit in columns j*NQ.. of an
       otherwise zero stationary (other slots' rows only add exact zeros), so the softmax runs on
       G*NQ (=96) partitions instead of NQ
  PV   p^T [pos, G*NQ] by PE transpose (exact); V [pos, hd] tiles in their natural layout are the
       moving operand; rows j*NQ.. of the [G*NQ, hd] product are slot j's output

The caches are [B+1, ctx, hd] (slot B is the trash slot for masked writes); the new token's K/V are
written before the kernel by the caller (index_put_), so the kernel only reads them.
"""

from __future__ import annotations

import torch
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from torch_neuronx import nki_op
except ImportError:  # CPU-only Tier-1 CI without Neuron/NKI SDK
    nki = nisa = nl = None

    def nki_op(*_args, **_kwargs):
        return lambda fn: fn


def _nki_jit(fn):
    return nki.jit(fn) if nki is not None else fn

P = 128
CH = 512  # positions per QK PSUM chunk (one 2 KiB PSUM bank of FP32)
GSLOT = 16  # slots per partition group (16 * 6 q heads = 96 partitions)
NEG = -3.0e38  # additive mask: exp(NEG - max) == 0 exactly, like -inf; valid scores get + (-0.0)


def _chunks(n, size):
    return [(c, min(size, n - c)) for c in range(0, n, size)]


@_nki_jit
def attn_decode_kernel(qT, kc, vc, posq, L, NQ):
    """qT [HD, B*NQ] bf16 (column b*NQ + h = slot b, head h); kc, vc [B+1, ctx, HD] bf16;
    posq [B*NQ, 1] f32 (the slot's position, repeated per head); L: the static context bucket.
    Returns [B*NQ, HD] bf16.  L and NQ are kernel arguments (not closure constants) so they are
    part of NKI's persistent trace-cache key, which hashes argument shapes and values: all buckets
    pass the same full-cache shapes."""
    HD = qT.shape[0]
    nT, nH = L // P, HD // P
    scale = HD**-0.5
    R = qT.shape[1]
    CTX = kc.shape[1]
    B = R // NQ
    n_prg = nl.num_programs(0)
    prg = nl.program_id(0)
    Bp = B // n_prg
    G = GSLOT if Bp % GSLOT == 0 else Bp
    GR = G * NQ
    out = nl.ndarray((R, HD), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    io_i = nl.ndarray((GR, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=io_i, pattern=[[1, L]], offset=0, channel_multiplier=0)
    io = nl.ndarray((GR, L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=io, src=io_i)

    for gi in range(Bp // G):
        s0 = prg * Bp + gi * G
        r0 = s0 * NQ
        # zero-padded stationaries: zq[:, h, j, j*NQ:(j+1)*NQ] = q^T of slot s0+j, hd half h
        qsb = nl.ndarray((P, nH, GR), dtype=nl.bfloat16, buffer=nl.sbuf)
        for h in range(nH):
            nisa.dma_copy(dst=qsb[0:P, h, 0:GR], src=qT.ap(pattern=[[R, P], [1, GR]], offset=h * P * R + r0))
        zq = nl.ndarray((P, nH, G, GR), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=zq, value=0.0, engine=nisa.gpsimd_engine)
        for h in range(nH):
            for j in range(G):
                nisa.tensor_copy(dst=zq[0:P, h, j, j * NQ : (j + 1) * NQ], src=qsb[0:P, h, j * NQ : (j + 1) * NQ],
                                 engine=nisa.gpsimd_engine)
        # additive causal mask from the per-row position
        pq = nl.ndarray((GR, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pq, src=posq.ap(pattern=[[1, GR], [1, 1]], offset=r0))
        pen = nl.ndarray((GR, L), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pen, data=io, op0=nl.greater, operand0=pq, op1=nl.multiply, operand1=NEG)

        # ---- scores: s = bf16(q.k) * scale + pen, [GR, L] f32
        sc = nl.ndarray((GR, L), dtype=nl.float32, buffer=nl.sbuf)
        for c0, cs in _chunks(L, CH):
            ps = nl.ndarray((GR, cs), dtype=nl.float32, buffer=nl.psum)
            for j in range(G):
                # K rows [pos, hd] in their natural layout (contiguous rows), PE transposes (exact)
                # to [hd, pos] tiles: the QK moving operand
                kn = nl.ndarray((P, cs // P, HD), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=kn, src=kc.ap(pattern=[[HD, P], [P * HD, cs // P], [1, HD]],
                                                offset=((s0 + j) * CTX + c0) * HD))
                for h in range(nH):
                    ktp = nl.ndarray((P, cs), dtype=nl.bfloat16, buffer=nl.psum)
                    for t in range(cs // P):
                        nisa.nc_transpose(dst=ktp[0:P, t * P : (t + 1) * P], data=kn[0:P, t, h * P : (h + 1) * P])
                    kt = nl.ndarray((P, cs), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kt, src=ktp)
                    nisa.nc_matmul(dst=ps, stationary=zq[0:P, h, j, 0:GR], moving=kt)
            s16 = nl.ndarray((GR, cs), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s16, src=ps)
            nisa.scalar_tensor_tensor(dst=sc[0:GR, c0 : c0 + cs], data=s16, op0=nl.multiply, operand0=scale,
                                      op1=nl.add, operand1=pen[0:GR, c0 : c0 + cs])

        # ---- exact FP32 softmax over the bucket
        mx = nl.ndarray((GR, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=sc, axis=1)
        nmx = nl.ndarray((GR, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-1.0)
        # exp on ACT; the sum as the compiler's softmax does it (evidence/h8/timings.md): a DVE sum per
        # 512-column chunk, then a sum of the chunk partials; then reciprocal and multiply
        ex = nl.ndarray((GR, L), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ex, op=nl.exp, data=sc, bias=nmx)
        chs = _chunks(L, CH)
        part = nl.ndarray((GR, len(chs)), dtype=nl.float32, buffer=nl.sbuf)
        for ci, (c0, cs) in enumerate(chs):
            nisa.tensor_reduce(dst=part[0:GR, ci : ci + 1], op=nl.add, data=ex[0:GR, c0 : c0 + cs], axis=1)
        ssum = nl.ndarray((GR, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssum, op=nl.add, data=part, axis=1)
        rs = nl.ndarray((GR, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        pb = nl.ndarray((GR, L), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pb, data=ex, op0=nl.multiply, operand0=rs)

        # ---- p^T [pos, GR] tiles (PE transpose, exact)
        pT = nl.ndarray((P, nT, GR), dtype=nl.bfloat16, buffer=nl.sbuf)
        for t in range(nT):
            tp = nl.ndarray((P, GR), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=pb[0:GR, t * P : (t + 1) * P])
            nisa.tensor_copy(dst=pT[0:P, t, 0:GR], src=tp)

        # ---- PV per slot: V [pos, hd] natural layout, accumulate over positions in order
        for j in range(G):
            vsb = nl.ndarray((P, nT, HD), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=vsb, src=vc.ap(pattern=[[HD, P], [P * HD, nT], [1, HD]], offset=(s0 + j) * CTX * HD))
            po = nl.ndarray((GR, HD), dtype=nl.float32, buffer=nl.psum)
            for t in range(nT):
                nisa.nc_matmul(dst=po, stationary=pT[0:P, t, 0:GR], moving=vsb[0:P, t, 0:HD])
            ob = nl.ndarray((GR, HD), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=po)
            nisa.dma_copy(dst=out.ap(pattern=[[HD, NQ], [1, HD]], offset=(r0 + j * NQ) * HD),
                          src=ob[j * NQ : (j + 1) * NQ, 0:HD])
    return out


def attn_decode_emulated(qT, kc, vc, posq, L, NQ):
    """Pure-torch emulation of the kernel's math (CPU check)."""
    hd, R = qT.shape
    B = R // NQ
    q = qT.T.reshape(B, NQ, hd)
    kk, vv = kc[:B, :L], vc[:B, :L]
    s = (q @ kk.transpose(1, 2)).float().to(torch.bfloat16).float() * (hd**-0.5)
    pos = posq[:, 0].reshape(B, NQ)[:, :1]
    kpos = torch.arange(L, dtype=torch.float32)
    s = s.masked_fill(kpos[None, None, :] > pos[:, :, None], float("-inf"))
    ex = torch.exp(s - s.amax(-1, keepdim=True))
    tot = torch.stack([ex[..., c : c + n].sum(-1) for c, n in _chunks(L, CH)], -1).sum(-1, keepdim=True)
    p = (ex * (1.0 / tot)).to(qT.dtype)
    return (p @ vv).reshape(R, hd)


_OPS = {}


def _op(L, NQ, HD):
    key = (L, NQ, HD)
    if key not in _OPS:
        assert L % P == 0 and HD % P == 0

        def fake(qT, kc, vc, posq):
            return qT.new_empty((qT.shape[1], qT.shape[0]))

        @nki_op(f"qwen_trn::attn_decode_L{L}_q{NQ}_d{HD}", mutates_args={}, fake_fn=fake)
        def op(qT: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, posq: torch.Tensor) -> torch.Tensor:
            if qT.device.type != "neuron":
                return attn_decode_emulated(qT, kc, vc, posq, L, NQ)
            return attn_decode_kernel(qT, kc, vc, posq, L=L, NQ=NQ)

        _OPS[key] = op
    return _OPS[key]


def prepare(buckets, nq, hd):
    """Register the per-bucket custom ops (must run outside torch.compile tracing)."""
    for b in buckets:
        _op(b, nq, hd)


def attn_decode_nki(q, k_cache, v_cache, pos, bucket):
    """q [B, NQ, hd] bf16 (normed, roped); k_cache, v_cache [B+1, ctx, hd] bf16 already holding
    the new token; pos [B] int.  Returns [B, NQ*hd] bf16 attention output (before the gate)."""
    b_, nq, hd = q.shape
    qT = q.reshape(b_ * nq, hd).T.contiguous()
    posq = pos.float()[:, None].expand(b_, nq).reshape(b_ * nq, 1)
    return _OPS[(bucket, nq, hd)](qT, k_cache, v_cache, posq).reshape(b_, nq * hd)
