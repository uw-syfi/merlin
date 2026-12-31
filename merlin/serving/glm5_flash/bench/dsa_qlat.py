"""Puts the prototype decode site of bench/dsa_qlat_nki.py (question and SIMULATED result there) in the place of `dsa`'s
level-4 site, for bench/block_gate.py's arm c32q: `install()` before the engine is built. Decode blocks only: weights
without the transposed q_b (`q_bt`) keep the served path. No profile and no served module refers to this file."""

import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.ops.common import lin

KERNEL = None
_PROJECT, _CP_DECODE, _SHARD = dsa.project, dsa.cp_decode, dsa.shard_dsa


def _project(x2, w, idx_rows=None):
    """`dsa.project` with q_resid [N, 1536] in q's place, as its first 6 of 8 "heads" (q itself is the kernel's)."""
    if idx_rows is not None or "q_bt" not in w:
        return _PROJECT(x2, w, idx_rows)
    N = x2.shape[0]
    q_resid = dsa._rms(lin(x2, w["q_a"]), w["q_a_norm"])
    r6 = q_resid.view(N, 6, dsa.QK_DIM)
    latent = dsa._rms(lin(x2, w["kv_a"]), w["kv_a_norm"])
    q_idx = F.linear(q_resid, w["idx_wq"]).view(N, dsa.IDX_HEADS, dsa.IDX_DIM)
    kg = F.linear(x2, w["idx_kg"])
    ik = dsa._layer_norm(kg[:, :dsa.IDX_DIM], w["idx_kn_w"], w["idx_kn_b"])
    wts = F.linear(x2.float(), w["idx_wp"].float()) * (dsa.IDX_HEADS ** -0.5)
    return torch.cat([r6, r6[:, :2]], 1), latent, q_idx, ik, kg[:, dsa.IDX_DIM:], wts


def _cp_decode(x2, q, q_idx, wts, w, lat, pk, base_r, start, C, n, ag, rs, cp, debug=False, **kw):
    if "q_bt" not in w:
        return _CP_DECODE(x2, q, q_idx, wts, w, lat, pk, base_r, start, C, n, ag, rs, cp, debug, **kw)
    B, Hl, _ = q.shape
    comb = dsa.cp_combine_fn(None, B=B, Hl=Hl, cp=cp, C=C)
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    o_part, stf, _, _ = KERNEL[dsa.DECODE_PROGS](
        q_idx.to(torch.bfloat16), wts, pk.view(-1, dsa.PK_SITE_ROW), base_r, start, q[:, :6].reshape(B, 1536),
        w["q_bt"], w["w_uk"], lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA), cp=cp, n=n, Pl=Pl,
        world=dsa.CP_SITE_WORLD)
    o, _ = comb(o_part, stf.view(2, B, cp * Hl), w, lat, ag, rs, B, Hl, cp)
    return o, None


def _shard(ck, layer, rank, tp):
    w = _SHARD(ck, layer, rank, tp)
    return dict(w, q_bt=w["q_b"].t().contiguous())


def install():
    """After the engine set the fusion level (the kernel registers behind the served ones)."""
    global KERNEL
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.bench import dsa_qlat_nki as Q

    dsa.install_site_collective_detection()
    KERNEL = wrap_nki(nki.jit(Q.cp_site_cc_r2q_tkg))
    dsa.project, dsa.cp_decode, dsa.shard_dsa = _project, _cp_decode, _shard
