"""CPU stand-ins for the round-14 DSA decode front tests (`test_selftest_cpu.py`, `test_dsa_front_nki.py`).

- `qidx32()`: `dsa.project` with the indexer query q_idx kept fp32 (the bf16 F.linear product upcast at once, which
  neuronx-cc may compile without the bf16 rounding, NOTES.md round 10). On CPU the source rounds q_idx to bf16, so a
  front that re-rounds its q operand to bf16 is indistinguishable from the torch block there; under this stand-in both
  fronts see the fp32 operand (`dsa.score_operands`) and such a front differs.
- `bf16_q_front()`, `reversed_ties_front()`, `pk_before_write_front(pre)`, `wrong_slot_front()`, `nan_row_front()`:
  broken fronts for `dsa.use_front_kernel` (the injected faults of the dsa_front_vs_torch self-test case).
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.neuron.ops import dsa


@contextlib.contextmanager
def qidx32():
    real = dsa.project

    def project32(x2, w):
        q, latent, _, k_i, g_i, wts = real(x2, w)
        q_resid = dsa._rms(dsa.lin(x2, w["q_a"]), w["q_a_norm"])
        q_idx = F.linear(q_resid.float(), w["idx_wq"].float()).view(x2.shape[0], dsa.IDX_HEADS, dsa.IDX_DIM)
        return q, latent, q_idx, k_i, g_i, wts

    dsa.project = project32
    try:
        yield
    finally:
        dsa.project = real


def _real():
    return dsa._FRONT[dsa.DECODE_PROGS]


def bf16_q_front():
    """The front with its q operand rounded to bf16 (a kernel that does not take the fp32 operand of `scores`)."""
    real = _real()
    return lambda q, wts, pk_rows, slots, pos, **kw: real(q.to(torch.bfloat16).float(), wts, pk_rows, slots, pos, **kw)


def select_pools_reversed(sc, pos):
    """`select_pools` with the ties at the 512-th score going to the HIGHER pool index. sc [B, P], pos [B]."""
    B, P = sc.shape
    nvis = (pos + 1) // dsa.KPOOL
    visible = torch.arange(P)[None, :] < nvis[:, None]
    if P <= dsa.TOPK_POOLS:
        return visible
    vals = torch.where(visible, torch.where(sc == 0, torch.zeros_like(sc), sc), torch.full_like(sc, float("-inf")))
    kth = torch.topk(vals, dsa.TOPK_POOLS, dim=-1).values[:, -1:]
    gt, eq = vals > kth, vals == kth
    need = dsa.TOPK_POOLS - gt.sum(-1, keepdim=True)
    rank_from_end = eq.flip(-1).cumsum(-1).flip(-1)
    return visible & (gt | (eq & (rank_from_end <= need)) | (nvis <= dsa.TOPK_POOLS)[:, None])


def _args(slots, pos, sel, S: int, P4: int):
    B = slots.shape[0]
    lst = torch.full((B, dsa.TOPK_POOLS), -1, dtype=torch.int32)
    for b in range(B):
        nz = torch.nonzero(sel[b]).flatten()[:dsa.TOPK_POOLS]
        lst[b, :len(nz)] = nz.to(torch.int32)
    lat = torch.empty((S, P4 * dsa.KPOOL, dsa.KV_LORA), dtype=torch.bfloat16, device="meta")
    _, _, idxT, orow, bias = dsa.decode_kernel_args(torch.zeros(B, 1, dsa.KV_LORA, dtype=torch.bfloat16), lat, slots,
                                                    lst, pos)
    return idxT, orow, bias


def reversed_ties_front():
    """The kernel's scores with the reversed tie rule (ties to the higher pool index), compacted as the kernel does."""
    real = _real()

    def front(q, wts, pk_rows, slots, pos, n_pools, debug):
        res = real(q, wts, pk_rows, slots, pos, n_pools=n_pools, debug=1)
        sc = res[3]
        sel = select_pools_reversed(sc, pos)
        idxT, orow, bias = _args(slots, pos, sel, pk_rows.shape[0], pk_rows.shape[1] // dsa.IDX_DIM)
        return (idxT, orow, bias, sc, sel.to(torch.float32)) if debug else (idxT, orow, bias)

    return front


def pk_before_write_front(pre):
    """The front reading the pooled-key cache as it was before the step's own-pool write (pre(): that cache)."""
    real = _real()
    return lambda q, wts, pk_rows, slots, pos, **kw: real(q, wts, pre().view(pk_rows.shape), slots, pos, **kw)


def wrong_slot_front():
    """The front reading the next slot's pooled keys (and building the next slot's gather list)."""
    real = _real()
    return lambda q, wts, pk_rows, slots, pos, **kw: real(q, wts, pk_rows, (slots + 1) % pk_rows.shape[0], pos, **kw)


def nan_row_front():
    """The front with a NaN in row 0's attention mask (its output row turns NaN)."""
    real = _real()

    def front(*a, **kw):
        res = list(real(*a, **kw))
        bias = res[2].clone()
        bias.view(bias.shape[0], -1, dsa.DECODE_TILES + 1)[:, 0, :] = float("nan")
        res[2] = bias
        return tuple(res)

    return front
