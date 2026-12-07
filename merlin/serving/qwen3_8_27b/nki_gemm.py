"""NKI GEMM for the prefill weight projections: out[T, N] = x[T, K] @ W[K, N] (BF16 in/out, FP32 PSUM).

Why a kernel: the compiler tiles the prefill ``x[512, K] @ W[K, N]`` with a moving free size of 256 and
one stationary load per matmul, so PE time goes to weight loads rather than streaming (h12 claim).
Here the activation is the stationary operand and the weight the moving one:

  stationary  x^T tile [128 K, 128 T]   (the whole x^T [K, T] stays resident in SBUF)
  moving      W tile   [128 K, 512 N]   (weights loaded in their stored [K, N] layout, NB columns per DMA)
  PSUM        [128 T, 512 N] FP32, K accumulated over all K tiles in order, then cast to BF16

Each physical core of the logical core (LNC=2) takes half of the N columns.  Weight blocks are
allocated per iteration, so the tile allocator rotates buffers and the next block's DMA overlaps
the current block's matmuls.

``prefill_mm(x, W, n0, n)`` is the graph-side entry (a custom op traced into the compiled prefill
graphs).  It computes ``x @ W[:, n0:n0+n]`` straight from the full stored W (h30: the gusplit gate/up
halves and the arsplit down halves read their column block in place, no sliced weight copy).
"""

from __future__ import annotations

import os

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
FM = 512  # moving free size per matmul (one 2 KiB PSUM bank of FP32)
# weight columns per DMA block (multiple of FM); per-partition SBUF per block = KT * NB * 2 bytes
NB = int(os.environ.get("QWEN_MM_NB", "1024"))
# x^T source: "xla" (graph transposes x before the call) or "pe" (kernel loads x [T, K] in its
# natural layout and transposes 128x128 tiles on the PE, exact)
XT = os.environ.get("QWEN_MM_XT", "pe")
assert XT in ("xla", "pe"), XT


def _chunks(n, size):
    return [(c, min(size, n - c)) for c in range(0, n, size)]


def _gemm_body(xs, w, out, KT, T, N, n0, Np, No=None, o0=None):
    """xs: SBUF x^T [P, KT, T]; computes out[:, o0:o0+Np] = x @ w[:, n0:n0+Np] (out has No columns;
    by default No = N, o0 = n0)."""
    TT = T // P
    No = N if No is None else No
    o0 = n0 if o0 is None else o0
    for b0, bs in _chunks(Np, NB):
        wb = nl.ndarray((P, KT, NB), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wb[0:P, 0:KT, 0:bs], src=w.ap(pattern=[[N, P], [P * N, KT], [1, bs]], offset=n0 + b0))
        for t in range(TT):
            for c0, cs in _chunks(bs, FM):
                ps = nl.ndarray((P, FM), dtype=nl.float32, buffer=nl.psum)
                for k in range(KT):
                    nisa.nc_matmul(dst=ps[0:P, 0:cs], stationary=xs[0:P, k, t * P : (t + 1) * P],
                                   moving=wb[0:P, k, c0 : c0 + cs], accumulate=(k > 0))
                ob = nl.ndarray((P, FM), dtype=out.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob[0:P, 0:cs], src=ps[0:P, 0:cs])
                nisa.dma_copy(dst=out.ap(pattern=[[No, P], [1, cs]], offset=t * P * No + o0 + b0 + c0),
                              src=ob[0:P, 0:cs])


@_nki_jit
def gemm_xt_kernel(xT, w):
    """xT [K, T] bf16 (x transposed), w [K, N] bf16 -> [T, N] bf16."""
    K, T = xT.shape
    N = w.shape[1]
    KT = K // P
    n_prg = nl.num_programs(0)
    prg = nl.program_id(0)
    Np = N // n_prg
    out = nl.ndarray((T, N), dtype=w.dtype, buffer=nl.shared_hbm)
    xs = nl.ndarray((P, KT, T), dtype=xT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=xT.ap(pattern=[[T, P], [P * T, KT], [1, T]], offset=0))
    _gemm_body(xs, w, out, KT, T, N, prg * Np, Np)
    return out


@_nki_jit
def gemm_x_kernel(x, w, n0=0, nn=0):
    """x [T, K] bf16 (natural layout), w [K, N] bf16 -> x @ w[:, n0:n0+nn] [T, nn] bf16 (nn=0: all N);
    x^T built by PE transposes."""
    T, K = x.shape
    N = w.shape[1]
    nn = N if nn == 0 else nn
    KT, TT = K // P, T // P
    n_prg = nl.num_programs(0)
    prg = nl.program_id(0)
    Np = nn // n_prg
    out = nl.ndarray((T, nn), dtype=w.dtype, buffer=nl.shared_hbm)
    xs = nl.ndarray((P, KT, T), dtype=x.dtype, buffer=nl.sbuf)
    for t in range(TT):
        xn = nl.ndarray((P, K), dtype=x.dtype, buffer=nl.sbuf)  # rows t*P.. of x, natural layout
        nisa.dma_copy(dst=xn, src=x.ap(pattern=[[K, P], [1, K]], offset=t * P * K))
        for k0, kn in _chunks(KT, 4):
            tp = nl.ndarray((P, 4 * P), dtype=x.dtype, buffer=nl.psum)
            for j in range(kn):
                nisa.nc_transpose(dst=tp[0:P, j * P : (j + 1) * P], data=xn[0:P, (k0 + j) * P : (k0 + j + 1) * P])
            for j in range(kn):
                nisa.tensor_copy(dst=xs[0:P, k0 + j, t * P : (t + 1) * P], src=tp[0:P, j * P : (j + 1) * P])
    _gemm_body(xs, w, out, KT, T, N, n0 + prg * Np, Np, No=nn, o0=prg * Np)
    return out


def _fake(x, w):
    T = x.shape[1] if XT == "xla" else x.shape[0]
    return x.new_empty((T, w.shape[1]))


def _fake_cols(x, w, n0: int, nn: int):
    return x.new_empty((x.shape[0], nn))


@nki_op(f"qwen_trn::prefill_mm_{XT}_nb{NB}", mutates_args={}, fake_fn=_fake)
def _prefill_mm_op(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.device.type != "neuron":
        xx = x.T if XT == "xla" else x
        return (xx.float() @ w.float()).to(w.dtype)
    if XT == "xla":
        return gemm_xt_kernel(x, w)
    return gemm_x_kernel(x, w)


@nki_op(f"qwen_trn::prefill_mm_cols_nb{NB}", mutates_args={}, fake_fn=_fake_cols)
def _prefill_mm_cols_op(x: torch.Tensor, w: torch.Tensor, n0: int, nn: int) -> torch.Tensor:
    if x.device.type != "neuron":
        return (x.float() @ w[:, n0 : n0 + nn].float()).to(w.dtype)
    return gemm_x_kernel(x, w, n0=n0, nn=nn)


def prefill_mm(x: torch.Tensor, w: torch.Tensor, n0: int = 0, n: int | None = None) -> torch.Tensor:
    """x [T, K] bf16 (T % 128 == 0, K % 128 == 0), w [K, N] bf16 -> x @ w[:, n0:n0+n] [T, n] bf16
    (n even; default all N)."""
    T, K = x.shape
    N = w.shape[1]
    n = N - n0 if n is None else n
    assert T % P == 0 and K % P == 0 and w.shape[0] == K and n % 2 == 0 and 0 <= n0 and n0 + n <= N, (x.shape, w.shape, n0, n)
    if n0 == 0 and n == N:
        if XT == "xla":
            return _prefill_mm_op(x.T.contiguous(), w)
        return _prefill_mm_op(x.contiguous(), w)
    assert XT == "pe", XT
    return _prefill_mm_cols_op(x.contiguous(), w, n0, n)
