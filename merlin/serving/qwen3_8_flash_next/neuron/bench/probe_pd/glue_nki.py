"""Index-based row gather and gather-combine NKI kernels for the decode MoE glue (plan 41 round 2 probe, probe grade;
not on the served path).

After the all-gather dispatch, every EP rank holds all T tokens [T, H] and keeps the (token, local expert) pairs of
its experts: P pair rows, token-major, gathered by token id (`gather_rows_kernel`). After the experts, the top-k
weighted sum per token is a GATHER of each token's k pair rows (slot P = a zero row for slots on other ranks), not a
scatter-add: `gather_combine_kernel` accumulates sum_k w[t, k] y[slot[t, k]] in fp32 in k order and rounds once.

    gather_rows_kernel(x [N, H], idx [R, 1] int32)                      -> [R, H]   x[idx] (exact)
    gather_combine_kernel(y [P1, H], slot [T, K] int32, w [T, K] fp32)  -> [T, H]   bf16(sum_k w[:, k] y[slot[:, k]])

Every index must be in range (callers pad x / y with a zero row and point empty slots at it). Rows are gathered by
one indirect DMA per 128-row tile (`vector_offset` = the tile's int32 index column in SBUF, the x-row gather of
ops/moe_prefill_fp8_nki.py); the LNC2 programs take alternate tiles.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128


def _grid():
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    return nprog, (nl.program_id(0) if nl.program_ndim() else 0)


def _gather(dst, src, ix, nt):
    """dst [nt, H] (SBUF) <- src rows ix[0:nt] (src [N, H] in HBM)."""
    H = src.shape[1]
    nisa.dma_copy(dst=dst, src=src.ap(pattern=[[H, nt], [1, H]], offset=0, vector_offset=ix[0:nt, 0:1],
                                      indirect_dim=0))


def gather_rows_kernel(x, idx):
    N, H = x.shape
    R = idx.shape[0]
    kernel_assert(tuple(idx.shape) == (R, 1), f"idx must be [R, 1], got {tuple(idx.shape)}")
    nprog, p = _grid()
    out = nl.ndarray((R, H), dtype=x.dtype, buffer=nl.shared_hbm)
    for t in range(p, (R + PMAX - 1) // PMAX, nprog):
        r0 = t * PMAX
        nt = min(PMAX, R - r0)
        ix = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
        rows = nl.ndarray((PMAX, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ix[0:nt, 0:1], src=idx[r0:r0 + nt, 0:1])
        _gather(rows[0:nt, 0:H], x, ix, nt)
        nisa.dma_copy(dst=out[r0:r0 + nt, 0:H], src=rows[0:nt, 0:H])
    return out


def gather_combine_kernel(y, slot, w):
    P1, H = y.shape
    T, K = slot.shape
    kernel_assert(tuple(w.shape) == (T, K), f"w must be [T, K] = {(T, K)}, got {tuple(w.shape)}")
    nprog, p = _grid()
    out = nl.ndarray((T, H), dtype=y.dtype, buffer=nl.shared_hbm)
    for t in range(p, (T + PMAX - 1) // PMAX, nprog):
        t0 = t * PMAX
        nt = min(PMAX, T - t0)
        wt = nl.ndarray((PMAX, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt[0:nt, 0:K], src=w[t0:t0 + nt, 0:K])
        acc = nl.ndarray((PMAX, H), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(K):
            ix = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ix[0:nt, 0:1], src=slot[t0:t0 + nt, j:j + 1])
            rows = nl.ndarray((PMAX, H), dtype=y.dtype, buffer=nl.sbuf)
            _gather(rows[0:nt, 0:H], y, ix, nt)
            if j == 0:
                nisa.tensor_scalar(dst=acc[0:nt, 0:H], data=rows[0:nt, 0:H], op0=nl.multiply,
                                   operand0=wt[0:nt, 0:1])
            else:
                nisa.scalar_tensor_tensor(dst=acc[0:nt, 0:H], data=rows[0:nt, 0:H], op0=nl.multiply,
                                          operand0=wt[0:nt, j:j + 1], op1=nl.add, operand1=acc[0:nt, 0:H])
        ob = nl.ndarray((PMAX, H), dtype=y.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob[0:nt, 0:H], src=acc[0:nt, 0:H])
        nisa.dma_copy(dst=out[t0:t0 + nt, 0:H], src=ob[0:nt, 0:H])
    return out
