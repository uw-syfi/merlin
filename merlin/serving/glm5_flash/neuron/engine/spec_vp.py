"""glm-agentx-uc-c64 plan 6 (C32 plan 49): the verify iteration's vocab-parallel LM head (EngineConfig.lm_head_vp).

Served today (TP8), a rank scores its 1/8 vocab shard (19,360 rows, 158.6 MB) on its DP group's B rows, once for the
verify and once per MTP draft pass. Here a rank scores a 1/world shard (4,840 rows, 39.6 MB) on the B rows of every group:
the normed hidden rows are all-gathered over the world instead of the group, and the (max value, id) pairs combined over
the world. The products are the same bf16 matmuls, the maximum the same (max value, ties to the lowest id), so every id
is the served one; the shard is stored K-major ([D, V / world]: bench/vp32_head.py arm C, timed on device in j9 at 16
and 24 rows per group, its logits bit for bit the TP8 shard's).

A module of its own, not options of `engine.r_head` / `spec.r_spec_mtp`: the compiler's input holds the source lines of
what it traces, so an edit inside those regions would move every other profile's compile-cache keys."""

from __future__ import annotations

import torch

from ..ops import common as C
from ..ops import dsa, mhc
from . import engine as E
from . import spec as SP

D = SP.D


# ------------------------------------------------------------------------------------------- the shard and its ops


def shard_head_vp(ck, rank: int, world: int, vocab: int) -> dict:
    """Rank `rank`'s 1/world LM-head shard, K-major: {"lm_head_k": [D, ceil(vocab / world)] bf16, "start", "valid"}
    (`mhc.vocab_range`'s split; a short last shard padded with zero columns, masked in `vp_logits`)."""
    a, b = mhc.vocab_range(vocab, rank, world)
    per = (vocab + world - 1) // world
    head = ck.rows("lm_head.weight", a, b).to(torch.bfloat16)
    if b - a < per:
        head = torch.cat([head, torch.zeros(per - (b - a), head.shape[1], dtype=torch.bfloat16)])
    return {"lm_head_k": head.t().contiguous(), "start": torch.tensor(a, dtype=torch.int32),
            "valid": torch.tensor(b - a, dtype=torch.int32)}


def load_head(eng, ck) -> dict | None:
    """The engine's shard on its device when its verify serves the vocab-parallel head, else None."""
    if not (int(getattr(eng.ecfg, "lm_head_vp", 0) or 0) and eng.ecfg.dp_spec):
        return None
    return C.to_device(shard_head_vp(ck, eng.rank, eng.world, eng.cfg.vocab_size), eng.dev)


def vp_logits(h, w_vp):
    """h [M, D] -> this shard's logits [M, V / world] fp32, padded columns at -inf (`mhc.lm_head_logits`, K-major)."""
    logits = torch.matmul(h, w_vp["lm_head_k"]).float()
    col = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(col < w_vp["valid"], logits, torch.full_like(logits, float("-inf")))


def vp_ids(h, w_vp):
    """h [M, D], the same rows on every rank of the world -> greedy ids [M]."""
    vals, ids = mhc.local_argmax(vp_logits(h, w_vp), w_vp)
    return mhc.combine_argmax(E._ag(vals.unsqueeze(0), "world"), E._ag(ids.unsqueeze(0), "world"))


# ------------------------------------------------------------------------------------------- regions


def r_head_vp(streams, w_head, w_vp, tp: int):
    """`engine.r_head` + `engine.r_combine` for a verify's rows (all B of them, in order): streams [B / tp, 4, D] ->
    [world * B]: every rank's copy of its group's greedy ids."""
    h = E._ag(mhc.final_hidden(streams, w_head), "world")  # [dp * B, D]: rank order = group-major row order
    ids = vp_ids(h, w_vp)
    B = streams.shape[0] * tp
    dp = ids.shape[0] // B
    return ids.view(dp, 1, B).expand(dp, tp, B).reshape(dp * tp * B)


def _vp_pass(toks, h, slots, stc, nv, w_head, w_vp, wm, lat, ik, ig, pk, B: int, Cb: int, eps: float, impl: str,
             keep_all, base, nrow: int):
    """`spec._mtp_pass` (every row, on the token arena) with the vocab-parallel head -> (hz [dp * B, D] of every group's
    rows, their greedy ids [dp * B]), group-major."""
    bf = torch.bfloat16
    e = E._rs(mhc.embed_partial(toks, w_head), "tp")  # this rank's rows (one nonzero shard per token: exact)
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    hg = E._ag(C.rms_norm(x, wm["in_norm"], eps), "tp")
    part = dsa.arena_forward(hg.view(B, 1, D), wm["attn"], lat, pk, ik, ig, slots, base, stc, nv, Cb, n=nrow,
                             coll=E._cp_coll())
    y = (x.float() + E._rs(part.reshape(B, D), "tp")).to(bf)
    f = E._ffn_core(C.rms_norm(y, wm["post_norm"], eps), wm, impl, keep_all=keep_all)
    z = (y.float() + f).to(bf)
    hz = E._ag(C.rms_norm(z, wm["head_norm"], eps), "world")
    return hz, vp_ids(hz, w_vp)


def r_spec_mtp_vp(vids, g_all, gidx, st, stc, nv, slots, a_in, use_in, streams, w_head, wm, lat, ik, ig, pk, lrows,
                  B: int, Cb: int, eps: float, impl: str, n: int, cmax: int, keep_all, keep_c, abase, w_vp, vrows):
    """`spec.r_spec_mtp` (its arguments less drows, its results) with the vocab-parallel head on every pass. vrows [B]
    int32: this group's rows among the world's (g B + j)."""
    i32 = torch.int32
    P = B // n
    k = n - 1
    g = g_all.index_select(0, gidx.long())
    a, toks = SP.accept_toks(vids, g, a_in, use_in, n)
    h = mhc.final_hidden(streams, w_head)  # the verify's final normed hidden of this rank's rows
    hz, ids = _vp_pass(toks, h, slots, stc, nv, w_head, w_vp, wm, lat, ik, ig, pk, B, Cb, eps, impl, keep_all, abase, n)
    first = torch.arange(P, dtype=torch.long, device=vids.device) * n
    sel = first + a.long()
    vr = vrows.long()
    own = vr.index_select(0, sel)
    d = [ids.index_select(0, own)]
    if k > 1:
        hprev = hz.index_select(0, own)  # [P, D]
        on = nv.index_select(0, first)  # live blocks
        base = st.index_select(0, first) + a  # c - 1 + a
        sl1 = slots.index_select(0, first)
        bs1 = abase.index_select(0, first)
        is_first = (torch.arange(B, dtype=i32, device=vids.device) % n) == 0  # row n i of every block
        zi = torch.zeros(B, dtype=i32, device=vids.device)
        vf = vr.index_select(0, first)

        def rows(v):  # [P] -> [B]: block i's value on row n i, 0 on the block's other rows (masked: slot 0, n_valid 0)
            return torch.where(is_first, v.to(i32).view(P, 1).expand(P, n).reshape(B), zi) if n != 3 else rows3(v, P)

        for j in range(2, k + 1):
            pos = base + (j - 1)
            ok = (on > 0) & (pos < cmax)
            tok_r = rows(d[-1])
            pos_r = rows(torch.clamp(pos, 0, cmax - 1))
            nv_r = rows(ok)
            sl_r = rows(torch.where(ok, sl1, torch.zeros_like(sl1)))
            bs_r = rows(torch.where(ok, bs1, torch.zeros_like(bs1)))
            h_r = hprev.view(P, 1, D).expand(P, n, D).reshape(B, D)  # (the masked rows' hidden: their block's)
            hz, ids = _vp_pass(tok_r, h_r.index_select(0, lrows.long()), sl_r, pos_r, nv_r, w_head, w_vp, wm, lat, ik,
                               ig, pk, B, Cb, eps, impl, keep_c, bs_r, n)
            d.append(ids.index_select(0, vf))
            hprev = hz.index_select(0, vf)
    return a, toks, torch.stack(d, 1)


# ------------------------------------------------------------------------------------------- host side


def serves(eng, solo: bool) -> bool:
    """Does this verify iteration run the vocab-parallel head? (A solo plan keeps the served head: its own regions.)"""
    return getattr(eng, "w_vp", None) is not None and bool(eng.ecfg.arena_tokens) and not solo


def launch_head(eng, streams, pend):
    """`Engine._launch_head` for a verify's B rows -> g_all [world * B]."""
    g_all = eng._compiled("head_vp", r_head_vp)(streams, eng.w_head, eng.w_vp, eng.tp)
    eng._throttle(pend, g_all)
    return g_all


def vrows(eng, B: int):
    return eng._staged(("spec_vrows", B), tuple(eng.group * B + j for j in range(B)))


def rows3(v, P: int):
    """`r_spec_mtp_vp`'s rows() at n = 3 (k 2): [P] -> [3 P] int32, block i's value on row 3 i and 0 on its other rows, by
    concatenation instead of a select. The same values; what differs is the compiled code. The chained pass's
    positions and arena bases are read by both cores of a rank (the scatter's row indices) and by the DSA site's NKI
    kernel, so the compiler keeps them in shared HBM: one core writes, a CoreBarrier, the other core reads. As selects
    at n = 3 (2.33's neuronx-cc) that CoreBarrier came BEFORE the write in 7 of the 8 buckets, so core 1 read what the
    previous program had left there and scattered the latent out of bounds (glm-agentx-uc-c64 j25: only odd cores) or
    onto another page. `bench/barrier_scan.py` finds it in the compiler's output; the compile gate runs it on every
    module, and neuron/tests/test_k2_draft_barriers.py on this region at every bucket."""
    v = v.to(torch.int32).view(P, 1)
    return torch.cat([v, torch.zeros(P, 2, dtype=torch.int32, device=v.device)], 1).reshape(3 * P)
