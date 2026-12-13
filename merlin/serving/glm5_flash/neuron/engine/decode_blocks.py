"""Plan 7: decode multi-layer regions (one compiled region per layer-pattern period).

At decode every layer used to be its own region (`engine.r_layer_kda_decode` / `engine.r_layer_dsa`): 45 layer
launches per step whose NEFF changes at every KDA <-> DSA boundary. A device profile of the head (plan 3, j6) put the
in-step idle at ~65 us per NEFF switch against ~8 us between two launches of the same NEFF: 25 switches per step.

A block region runs several consecutive layers' bodies, unchanged and in the same order, inside one traced function:
the step becomes embed, one block of the leading KDA(dense) layers, one block per DSA layer and the KDA layers after it
(D K K K for GLM-5.3-Flash: layers 3-6, 7-10, ..., 39-42), the trailing D K block (43-44), head, combine. Every block
of one pattern and shape is one NEFF, relaunched with the next block's weights and pools.

Only region boundaries move: each layer's body is the engine's own (`engine._attn_kda_decode`, `engine._attn_dsa`,
`engine._ffn`, looked up on the module at trace time), its weights / pools / slots are region inputs as before (the KDA
pools written in place by the fused decode kernel: nothing later in a block reads a layer's own pools; the DSA caches as
index_put input mutations). The decode greedy ids must stay bitwise those of the per-layer regions (the device probe
and the startup determinism self-test compare them).
"""

from __future__ import annotations


def segments(layers, is_dsa) -> list[tuple[str, tuple[int, ...]]]:
    """Split the engine's layer list into blocks: a new block starts at every DSA layer; the KDA layers before the
    first DSA layer form a leading block. -> [(pattern, layers)], pattern a string of 'D' / 'K' per layer."""
    out: list[list[int]] = []
    for L in layers:
        if not out or is_dsa(L):
            out.append([L])
        else:
            out[-1].append(L)
    return [("".join("D" if is_dsa(L) else "K" for L in seg), tuple(seg)) for seg in out]


def r_block_decode(pattern, streams, ws, pools, slots, start, n_valid, B, T, Cb, mix, eps, impl, keeps=None,
                   fold=None, kslots=None, base=None, nrow: int = 1, drows=None):
    """One decode block: for each layer of `pattern` (a static string of 'D' / 'K'), its one-region decode body
    (`engine.r_layer_dsa` / `engine.r_layer_kda_decode`: attention, the FFN block, the new streams) on the previous
    layer's streams. ws: the layers' weight dicts; pools: per layer (lat, ik, ig, pk) for 'D', (conv, ssm) for 'K'.
    keeps (i15 plan 2, engine.PAD_ROWS_MASKED): per layer the decode validity column keep_all [dp * B, 1] fp32 its FFN
    gets (`engine._keep`: None for a dense FFN layer), as the per-layer regions pass it; None: no layer gets one.
    fold (plan 5, engine.DECODE_FOLD_POST): (first, last) static flags; each FFN's hc_post is folded into the next
    layer's attention entry (`mhc.hc_post_pre_norm` with the next layer's attention weights); `streams` is the
    block's input streams when first, else the previous block's (y, s, cf2); the block returns its last FFN's
    (y, s, cf2), or (last) that FFN's hc_post: the new streams. None: plan 7's block (streams in, streams out).
    kslots (gpu-mtp plan 4, the MTP k = 1 verify): (kin [B], kout [B]) int32 KDA slots: the KDA layers run the pair
    kernel (`engine._attn_kda_decode`); None: the served one-row kernel on `slots`.
    base / nrow (AgentX stage 0): the rows' arena offsets and rows per request for the DSA layers (`engine._attn_dsa`;
    None: the per-slot caches).
    drows (uc-c1 plan 4, static; None: every row): the attention sites run on the first drows rows only (the solo
    verify's live block; `engine._attn_kda_decode`, and `engine._attn_dsa` on the arena only: glm-8k1k-c1 plan 2,
    `engine._ar`), every other part on all B rows."""
    from . import engine as E

    keeps = keeps if keeps is not None else [None] * len(pattern)
    kw = {} if kslots is None else {"kslots": kslots}  # gpu-mtp plan 4: the verify's pair kernel
    if drows is not None:  # uc-c1 plan 4: solo-block row elision
        kw["drows"] = drows
    if fold is None:
        for kind, w, p, k in zip(pattern, ws, pools, keeps):
            if kind == "D":
                y, cf = E._attn_dsa(streams, w, *p, slots, start, n_valid, B, T, Cb, mix, eps, **E._ar(base, nrow, drows))
            else:
                y, cf = E._attn_kda_decode(streams, w, *p, slots, mix, eps, **kw)
            streams = E._ffn(streams, y, cf, w, mix, eps, impl, keep_all=k)
        return streams
    first, last = fold
    carry = None if first else streams  # (y fp32, s, cf2) of the previous layer's FFN block
    for kind, w, p, k in zip(pattern, ws, pools, keeps):
        if carry is None:
            hc = None  # the block's first layer of the step: hc_pre_norm from the streams in its attention body
        else:  # the previous FFN's hc_post fused with this attention block's hc_pre + input norm
            streams, hn, cf = E.mhc.hc_post_pre_norm(*carry, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
            hc = (hn, cf)
        if kind == "D":
            y, cf = E._attn_dsa(streams, w, *p, slots, start, n_valid, B, T, Cb, mix, eps, hc=hc,
                                **E._ar(base, nrow, drows))
        else:
            y, cf = E._attn_kda_decode(streams, w, *p, slots, mix, eps, hc=hc, **kw)
        s2, hn2, cf2 = E._ffn_pre(streams, y, cf, w, mix, eps)  # = `engine._ffn` up to its hc_post
        carry = (E._ffn_core(hn2, w, impl, keep_all=k), s2, cf2)
    if last:
        return E.mhc.hc_post_cf(*carry)
    return carry
