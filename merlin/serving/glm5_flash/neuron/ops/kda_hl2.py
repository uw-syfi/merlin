"""The fused KDA decode kernels (`kda_decode_fused_nki`) at Hl 2 heads per rank, one head per LNC2 program: the KDA
decode of the latency layout (decode_layout "l64", TP32; wired by the l64 engine).

The production kernels themselves, at the Hl-2 shape: a program then has NT = 2 + 3 Hp = 5 in-projection tiles, fewer
than the ring's RING = 6 slots, so `_fused_decode` runs its Hl-2 arm (one ring slot per tile, x staged in the last;
the o_proj^T heads right behind that last tile; x^T's PSUM columns padded to even at an odd B). Every compute
instruction is the one the "dp" layout's Hl-8 calls run.

Callers (wrap_nki on the LNC2 grid, built once, outside any traced region):
  ip_kernel()     stage A in place (`kda_decode_fused_tkg_ip_a`), arguments `kda.decode_fused_args`: the l64 decode
                  (stage B and its pair / quad chains do not run at Hp 1: their selector matmuls contract over 128
                  partitions against 32 Hp).
  chain_kernel()  stage A in chain mode (`kda_decode_fused_tkg_ip_a_chain`), arguments `chain_args`: the C1 MTP
                  verify (the k + 1 rows of one request, per-row state snapshots).

Ported from glm5-trn2 00974375 (glmflash/neuron/ops/kda_hl2.py; the chain mode from afef5453).
"""

from __future__ import annotations

_IP = None
_CHAIN = None


def _wrap(name: str):
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from . import kda_decode_fused_nki

    return wrap_nki(nki.jit(getattr(kda_decode_fused_nki, name)))


def ip_kernel():
    """The stage-A in-place kernel as a wrap_nki caller (grid [2]), built once."""
    global _IP
    if _IP is None:
        _IP = _wrap("kda_decode_fused_tkg_ip_a")
    return _IP


def chain_kernel():
    """The stage-A kernel in chain mode (`kda_decode_fused_tkg_ip_a_chain`: the B rows are consecutive positions of one
    request, row b's post-row state snapshotted into slots_out[b]) as a wrap_nki caller, built once."""
    global _CHAIN
    if _CHAIN is None:
        _CHAIN = _wrap("kda_decode_fused_tkg_ip_a_chain")
    return _CHAIN


def chain_args(x, w, conv_pool, ssm_pool, slot_in, slots_out):
    """The chain kernel's inputs: `kda.decode_fused_args` with every row reading slot_in [1] int32, plus the per-row
    write slots slots_out [B] int32 (distinct, not slot_in), both clamped to [0, S - 1]."""
    from . import kda

    B = x.shape[0]
    a = kda.decode_fused_args(x, w, conv_pool, ssm_pool, slot_in.view(1).expand(B))
    return a[:6] + (kda.decode_slots(slots_out, conv_pool.shape[0], B),) + a[6:]
