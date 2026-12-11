"""gpu-mtp plan 4 stage 3: MTP k = 1 speculative decode on the C 128 engine (EngineConfig.mtp_k = 1).

c8-mtp plan 1 generalizes it to k drafts (EngineConfig.mtp_k = k, n = k + 1 verify rows per request; the C8 profile
serves k = 3 on the 2 x 32 layout): block i of a DP group = request slot i + 1, rows n i .. n i + k = (y, d1 .. dk) at
c - 1 .. c - 1 + k; the KDA layers chain the block's rows in one kernel (`kda.kda_decode_in_place_chain`; ring of
n KDA slots per verify-capable request slot, the last row's state in place); acceptance is the leading run of
d_{j+1} == g_j (`accept_toks`); the MTP layer runs over every row (pass 1) and then k - 1 chained one-row-per-block
passes (`r_spec_mtp`, glm-8k1k-c1-mtp's chain: token d'_{j-1}, hidden shared_head.norm(z) of the previous pass) for
d'_2 .. d'_k. The k = 1 description below holds with pairs -> blocks.

One ITERATION per launch: for every live request (one PAIR of verify rows; pair i of a DP group = request slot i + 1, a
fixed mapping: waves admit into slots 1..n and only a later wave reuses a slot), whose committed length is c (y = the
token at c - 1) and whose draft d1 is known on device:

  prep     (`r_spec_prep`)  the iteration's rows from the previous iteration's device outputs (or the host's, for the
           first iteration of a wave) gathered by src_idx, masked by the host's live flags (a dead pair: token 0,
           position 0, KDA slots 0, n_valid 0, i.e. scratch slot 0 everywhere), then the embed region
  verify   the 45 layers over B = 2 P rows per group: row 2 i = (y, c - 1), row 2 i + 1 = (d1, c), both in the request's
           DSA slot (all rows' cache writes precede the reads; the selection sees complete pools only, so row 2 i never
           reads position c), the KDA layers in pair mode (`kda.kda_decode_in_place_pair`: row 2 i + 1 continues from
           row 2 i's state, row b's post-row state into kout[b]); the head -> greedy ids g0, g1 (every rank, combined)
  accept   (`r_spec_mtp`, on device, the same launches in both modes) a = use_in ? a_in : [d1 == g0] per pair (real
           greedy acceptance); the step commits toks[:a + 1] with toks = (d1, g1) if a else (g0, g0)
  draft    the MTP layer (checkpoint layers.45, no mHC: x = eh_proj(cat(enorm(emb(tok)), hnorm(h))), y = x +
           DSA(input_layernorm(x)) on its own caches, z = y + MoE(post_attention_layernorm(y)), draft = argmax
           lm_head(shared_head.norm(z))) over the same rows: row 2 i + r at position c - 1 + r with token toks[r] and
           the verify's final normed hidden h (GLM_MTP_H=normed of glm-8k1k-c1-mtp); next draft = row 2 i + a's output
  next     (`r_spec_next`) the next iteration's rows: ids (g_a, d1'), positions + a + 1, KDA slots (kin = kout[2 i + a],
           kout = the request's two other KDA slots), and info = (a, toks) per pair, all-gathered over the world (the
           replicated scheduler reads every group's) one iteration late.

Accept modes (CANDIDATE_CONTRACT "MTP"): "real" (use_in 0) and "synthetic" (use_in 1, a_in = the host's error
diffusion target). Only a's source differs: the same regions, shapes, inputs and state handling run in both modes,
and the host pipelines both identically (the next iteration is launched before this one's info is read).

KDA slots: request slot s owns KDA_RING = 2 KDA slots s, s + (S - 1) (`EngineConfig.kslot`); its prefill writes slot
s (j 0). An iteration reading kall[j] stores row 0's post-row state (the rejected-draft snapshot) into kall[1 - j] and
row 1's (both tokens) back into kall[j] in place (stage 3d; the pair kernel reads its input once, before any store, as
the served in-place kernel does). A rejected draft needs no rollback: the post-row-0 snapshot is the next state. DSA caches (main and MTP):
a rejected position is rewritten by the next iteration (its row 2 i is that position). The MTP caches are zeroed at a
every prefill chunk (`r_mtp_fill`, stage 3c: the MTP prompt prefill) for its positions, and every position an MTP row
reads was written for the request itself (prefill fill, then the iterations' rows), so its drafts depend on the request
alone; drafts change only the acceptance, never a committed token (real mode: every committed token is the verify's
greedy id at its position).

Stage 3c, the prompt-tail pair: with MTP the scheduler prefills prompt[:L - 2] (L >= 3) and a request's first
iteration verifies the pair (prompt[L - 2] at L - 2, prompt[L - 1] at L - 1) with its acceptance fixed to 1 in both
modes (use 1, a_in 1: the "draft" is the prompt's own token); it commits only g1 (the first generated token) and its
MTP row 1 (h_{L - 1}, token g1) gives the first real draft.
"""

from __future__ import annotations

import functools
from collections import deque

import torch

from ..ops import common as C
from ..ops import mhc
from . import engine as E

MTP_LAYER = 45
D = 4096


def shard_mtp(ck, rank: int, tp_rank: int, tp: int, world: int, scales: str = "block") -> dict:
    """This rank's MTP layer (checkpoint layers.45, DeepSeek-V3 style, no mHC): the whole eh_proj [4096, 8192] bf16
    (each rank projects its own sequence-parallel rows), the five norms, the DSA attention on TP shard tp_rank (as the
    main DSA layers) and the MoE over the world (`moe.shard_ffn` with layer 44's placement tables, moe_placement
    MTP_TABLE_LAYER; scales: the routed experts' FP8 scales, as the main layers'). The head and the embedding are the
    main model's (`Engine.w_head`)."""
    from ..ops import dsa, moe

    p = f"layers.{MTP_LAYER}."
    eh = ck.raw(p + "eh_proj.weight").to(torch.bfloat16).contiguous()
    assert tuple(eh.shape) == (D, 2 * D), tuple(eh.shape)

    def norm(name):
        return ck.raw(p + name + ".weight").to(torch.bfloat16).contiguous()

    return {"eh": eh, "enorm": norm("enorm"), "hnorm": norm("hnorm"), "in_norm": norm("input_layernorm"),
            "post_norm": norm("post_attention_layernorm"), "head_norm": norm("shared_head.norm"),
            "attn": dsa.shard_dsa(ck, MTP_LAYER, tp_rank, tp),
            "ffn": moe.shard_ffn(ck, MTP_LAYER, rank, world, views=False, moe=True, scales=scales)}


# ------------------------------------------------------------------------------------------- pure helpers (CPU-tested)


def accept_toks(vids, g, a_in, use_in, n: int = 2):
    """Device acceptance of P blocks of n = k + 1 verify rows: vids / g [n P] int32 (the verify's ids (y, d1 .. dk) and
    greedy ids (g0 .. gk) per block), a_in [P] int32, use_in [P] (or [1]) int32 -> (a [P] int32, toks [n P] int32).
    Real acceptance (use 0): a = the leading run of d_{j+1} == g_j (prefix acceptance); toks[r] = d_{r+1} for r < a,
    g_a for r >= a (the step commits toks[:a + 1]; k = 1: (d1, g1) where a = 1, (g0, g0) where a = 0)."""
    i32 = torch.int32
    P = vids.shape[0] // n
    k = n - 1
    v = vids.view(P, n)
    gg = g.view(P, n)
    run = torch.ones(P, dtype=i32, device=vids.device)
    tot = torch.zeros(P, dtype=i32, device=vids.device)
    for j in range(k):  # the leading run of matches (k is static)
        run = run * (v[:, j + 1] == gg[:, j]).to(i32)
        tot = tot + run
    a = torch.where(use_in > 0, a_in, tot)
    src = torch.cat([v[:, 1:], gg], 1)  # [P, k + n]: d1 .. dk, g0 .. gk
    ar = torch.arange(n, dtype=i32, device=vids.device).view(1, n)
    av = a.view(P, 1)
    idx = torch.where(ar < av, ar, k + av)
    return a, src.gather(1, idx.long()).reshape(n * P)


def next_state(a, toks, g, d, st, kout, kall, n: int = 2):
    """The next iteration's device rows of P blocks of n = k + 1 rows after acceptance a [P]: ids (g_a, d1' .. dk')
    (g [n P]: the verify's greedy ids; d [P, k]: the MTP layer's chained drafts), positions st + a + 1, kin =
    kout[n i + a] (every row of the block), kout = the block's KDA slots kall [P, R] (R = n) at (j + 1 .. j + R) mod R
    after kin = kall[j] (the last row's target is kin itself: the accepted-all state in place; k = 1: (the other slot,
    kin)); info [(n + 1) P] = (a, toks[n i .. n i + k]) per block."""
    P = a.shape[0]
    R = kall.shape[1]
    i32 = torch.int32
    ar = torch.arange(P, dtype=i32, device=a.device)
    sel = (n * ar + a).long()
    ga = g.index_select(0, sel)
    vids_n = torch.cat([ga.view(P, 1), d.view(P, n - 1).to(ga.dtype)], 1).reshape(n * P)
    inc = (a + 1).to(st.dtype)
    st_n = st + inc.view(P, 1).expand(P, n).reshape(n * P)
    kin = kout.index_select(0, sel)  # [P]
    ar_r = torch.arange(R, dtype=i32, device=a.device).view(1, R)
    # kin's index in kall (dead blocks: every slot 0 -> the sum of all indices, clamped; their slots are 0 whatever j)
    j = torch.clamp(((kall == kin.view(P, 1)).to(i32) * ar_r).sum(1), 0, R - 1)
    jr = torch.remainder(j.view(P, 1) + 1 + torch.arange(n, dtype=i32, device=a.device).view(1, n), R)
    kout_n = kall.gather(1, jr.long()).reshape(n * P)
    kin_n = kin.view(P, 1).expand(P, n).reshape(n * P)
    info = torch.cat([a.view(P, 1), toks.view(P, n)], 1).reshape((n + 1) * P).to(i32)
    return vids_n, st_n, kin_n, kout_n, info


def host_kslots(kall: tuple, kj: int, a: int) -> tuple[int, tuple]:
    """Host mirror of `next_state`'s KDA rotation for one block: the current slot index kj (into kall, R = len(kall));
    the iteration's row r stores into kall[(kj + 1 + r) % R] (the last row: kj itself) -> (the next kj = (kj + 1 + a)
    % R, the next iteration's kout)."""
    R = len(kall)
    nj = (kj + 1 + a) % R
    return nj, tuple(kall[(nj + 1 + r) % R] for r in range(R))


# ------------------------------------------------------------------------------------------- regions


def r_spec_prep(vids, st, kin, kout, src_idx, live, w_head, hc: int, cmax: int):
    """The iteration's rows: the source rows (the previous iteration's device outputs, or the host's) gathered by
    src_idx [B], dead rows (live 0) zeroed, positions >= cmax masked (n_valid 0, clamped) -> (streams (the embed
    region's), vids, st (unclamped), stc (clamped), nv, kin, kout), every one [B] int32 but streams."""
    i = src_idx.long()
    on = live > 0
    z = torch.zeros_like(live)
    vids = torch.where(on, vids.index_select(0, i), z)
    st = torch.where(on, st.index_select(0, i), z)
    kin = torch.where(on, kin.index_select(0, i), z)
    kout = torch.where(on, kout.index_select(0, i), z)
    nv = (on & (st < cmax)).to(torch.int32)
    stc = torch.clamp(st, 0, cmax - 1)
    return E.r_embed(vids, w_head, hc), vids, st, stc, nv, kin, kout


def _mtp_pass(toks, h, slots, stc, nv, w_head, wm, lat, ik, ig, pk, B: int, Cb: int, eps: float, impl: str,
              keep_all=None, base=None, nrow: int = 1, drows=None, wq=None, grows=None):
    """One MTP-layer pass over the B rows of this rank's group (sequence parallel: this rank's rows of the token
    embedding and of the hidden h [B / tp, D]) -> (hz [B, D] = shared_head.norm(z) of every row of the group (bf16;
    the chained passes' hidden, glm-8k1k-c1-mtp MTP_CHAIN "norm"), local max values [B], local ids [B]).
    drows (uc-c1 plan 4, static, arena only; None: every row): the DSA site runs on the first drows rows (the solo
    verify's live block), the other rows' attention partial is 0 (`engine._pad_rows`); the rest runs on all B rows.
    wq (glm-8k1k-c1 plan 5, the solo form's world-sharded head; None: the TP head): the head runs on EVERY DP group's
    rows (world all-gather of shared_head.norm(z), group-major) over this rank's vocab quarter `wq`, and the pass
    returns (hz of this group's rows (`grows`: g B + j), the packed local pairs [dp B, 2] for `_world_argmax`, None):
    every value bit for bit the TP form's. (The plan's stage 2, eh_proj by output columns over the TP group, bitwise
    alone in device probe j25, changed one draft of the determinism_spec solo_vs_full A/B inside the MTP region in
    glm-8k1k-c1 j26, with both stages; it is not served.)"""
    from ..ops import dsa

    bf = torch.bfloat16
    e = E._rs(mhc.embed_partial(toks, w_head), "tp")  # this rank's rows (one nonzero shard per token: exact)
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    hg = E._ag(C.rms_norm(x, wm["in_norm"], eps), "tp")
    if drows is not None and drows < B:  # uc-c1 plan 4: the live block's rows only
        assert base is not None and drows % nrow == 0, (drows, nrow)
        part = dsa.arena_forward(hg[:drows].view(drows, 1, D), wm["attn"], lat, pk, ik, ig, slots[:drows],
                                 base[:drows], stc[:drows], nv[:drows], Cb, n=nrow, coll=E._cp_coll())
        part = E._pad_rows(part.reshape(drows, D), B)
    elif base is not None:  # AgentX stage 0: the MTP layer's token arena (ik / ig: the slots' rings)
        part = dsa.arena_forward(hg.view(B, 1, D), wm["attn"], lat, pk, ik, ig, slots, base, stc, nv, Cb, n=nrow,
                                 coll=E._cp_coll())  # AgentX stage 3a: striped (coll) or replicated (None)
    else:
        part = dsa.dsa_forward(hg.view(B, 1, D), wm["attn"], lat, ik, ig, slots, stc, nv, Cb, pk=pk)
    y = (x.float() + E._rs(part.reshape(B, D), "tp")).to(bf)
    f = E._ffn_core(C.rms_norm(y, wm["post_norm"], eps), wm, impl, keep_all=keep_all)
    z = (y.float() + f).to(bf)
    if wq is not None:  # glm-8k1k-c1 plan 5: every group's rows over this rank's quarter
        hw = E._ag(C.rms_norm(z, wm["head_norm"], eps), "world")  # [dp B, D]
        packed = mhc.pack_argmax(*mhc.local_argmax(mhc.lm_head_logits(hw, wq), wq))
        return hw.index_select(0, grows.long()), packed, None
    hz = E._ag(C.rms_norm(z, wm["head_norm"], eps), "tp")
    vals, ids = mhc.local_argmax(mhc.lm_head_logits(hz, w_head), w_head)
    return hz, vals, ids


def _group_argmax(vals, ids):
    """[B] local (max value, id) pairs of this rank's vocab shard -> the group's greedy ids [B] (every rank of it)."""
    return mhc.combine_argmax(E._ag(vals.unsqueeze(0), "tp"), E._ag(ids.unsqueeze(0), "tp"))


def _world_argmax(packed, grows):
    """glm-8k1k-c1 plan 5: [dp B, 2] packed local pairs of this rank's vocab quarter (every group's rows) -> this
    group's greedy ids [B] (`grows`), from one world all-gather and the combine over the world's shards."""
    return mhc.combine_packed(E._ag(packed.unsqueeze(0), "world")).index_select(0, grows.long())


def r_spec_mtp(vids, g_all, gidx, st, stc, nv, slots, a_in, use_in, streams, w_head, wm, lat, ik, ig, pk, lrows,
               B: int, Cb: int, eps: float, impl: str, n: int, cmax: int, keep_all=None, keep_c=None, abase=None,
               drows=None, wq=None, grows=None):
    """Acceptance + the MTP drafts over the verify's B rows of this rank's group (n = k + 1 rows per block) -> (a [P],
    toks [B], d [P, k]: the next k drafts of every block). Pass 1: the MTP layer over every row (row n i + r at
    position c - 1 + r with token toks[n i + r] and the verify's final normed hidden; its cache writes are the
    committed positions' (rows <= a) or positions the next iteration rewrites); d1' = row n i + a's greedy id. Passes
    2 .. k (c8-mtp plan 1, chained as glm-8k1k-c1-mtp's r_spec_draft): one row per block (row n i, the others masked
    to scratch slot 0) at position c - 1 + a + j - 1 with token d'_{j-1} and the previous pass's hz of the block's
    row -> d'_j. keep_all / keep_c: the MoE validity columns of pass 1 (every live block's rows) and of the chained
    passes (each live block's row n i). drows (uc-c1 plan 4, static, arena only; None: every row): the solo verify,
    only block 0 live: every pass's DSA site runs on block 0's n rows (`_mtp_pass`). wq / grows (glm-8k1k-c1 plan 5,
    the solo form with `EngineConfig.head_world_on`; None: the TP form): every pass's draft head world-sharded over the
    vocab quarter wq (this group's rows of every gathered output: grows), bit for bit the TP form's drafts."""
    i32 = torch.int32
    dk = {} if drows is None else {"drows": drows}
    if wq is not None:
        dk.update(wq=wq, grows=grows)

    def group_ids(vals, ids):  # the pass's greedy ids of this group's B rows
        return _group_argmax(vals, ids) if wq is None else _world_argmax(vals, grows)

    P = B // n
    k = n - 1
    g = g_all.index_select(0, gidx.long())
    a, toks = accept_toks(vids, g, a_in, use_in, n)
    h = mhc.final_hidden(streams, w_head)  # the verify's final normed hidden of this rank's rows
    hz, vals, ids = _mtp_pass(toks, h, slots, stc, nv, w_head, wm, lat, ik, ig, pk, B, Cb, eps, impl, keep_all, abase,
                              n, **dk)
    first = torch.arange(P, dtype=torch.long, device=vids.device) * n
    sel = first + a.long()
    d = [group_ids(vals, ids).index_select(0, sel)]
    if k > 1:
        hprev = hz.index_select(0, sel)  # [P, D]
        on = nv.index_select(0, first)  # live blocks
        base = st.index_select(0, first) + a  # c - 1 + a
        sl1 = slots.index_select(0, first)
        bs1 = None if abase is None else abase.index_select(0, first)  # AgentX stage 0: the blocks' arena offsets
        is_first = (torch.arange(B, dtype=i32, device=vids.device) % n) == 0  # row n i of every block
        zi = torch.zeros(B, dtype=i32, device=vids.device)

        def rows(v):  # [P] -> [B]: block i's value on row n i, 0 on the block's other rows (masked: slot 0, n_valid 0)
            return torch.where(is_first, v.to(i32).view(P, 1).expand(P, n).reshape(B), zi)

        for j in range(2, k + 1):
            pos = base + (j - 1)
            ok = (on > 0) & (pos < cmax)
            tok_r = rows(d[-1])
            pos_r = rows(torch.clamp(pos, 0, cmax - 1))
            nv_r = rows(ok)
            sl_r = rows(torch.where(ok, sl1, torch.zeros_like(sl1)))
            bs_r = None if abase is None else rows(torch.where(ok, bs1, torch.zeros_like(bs1)))
            h_r = hprev.view(P, 1, D).expand(P, n, D).reshape(B, D)  # (the masked rows' hidden: their block's)
            hz, vals, ids = _mtp_pass(tok_r, h_r.index_select(0, lrows.long()), sl_r, pos_r, nv_r, w_head, wm, lat,
                                      ik, ig, pk, B, Cb, eps, impl, keep_c, bs_r, n, **dk)
            d.append(group_ids(vals, ids).index_select(0, first))
            hprev = hz.index_select(0, first)
    return a, toks, torch.stack(d, 1)


def r_spec_next(a, toks, d, g_all, gidx, st, kout, kall, n: int):
    """The next iteration's rows and the blocks' info all-gathered over the world -> (vids, st, kin, kout [B],
    info_all [world * (n + 1) P])."""
    g = g_all.index_select(0, gidx.long())
    vids_n, st_n, kin_n, kout_n, info = next_state(a, toks, g, d, st, kout, kall, n)
    return vids_n, st_n, kin_n, kout_n, E._ag(info, "world")


def r_mtp_fill(streams, ids_next, w_head, wm, lat, ik, ig, pk, slots, start, n_valid, Cb: int, eps: float,
               base=None):
    """Stage 3c (the MTP prompt prefill): after a prefill chunk's 45 layers, the MTP layer's cached projections of
    every chunk row t (position start + t): x = eh_proj(cat(enorm(emb(ids_next[t])), hnorm(h_t))) with ids_next[t] the
    token at position start + t + 1 (the chunk's next ids; the last row: `PrefillItem.nxt`) and h_t the main model's
    final normed hidden (this rank's own rows), then input_layernorm(x) -> the DSA latent (kv_a + norm), indexer key
    (wk + k_norm) and compression gate written at the row's position, and the pooled keys over [:Cb] stored (as the
    main DSA layers' prefill). The MTP attention output / MoE / head over the prompt feed nothing the decode reads.
    The same ops as the decode MTP pass (`r_spec_mtp`) up to the cache writes. -> a tiny output to wait on."""
    from ..ops import dsa

    w = wm["attn"]
    T = ids_next.shape[0]
    h = mhc.final_hidden(streams, w_head)
    e = E._rs(mhc.embed_partial(ids_next, w_head), "tp")
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    hg = E._ag(C.rms_norm(x, wm["in_norm"], eps), "tp")  # [T, D]
    latent = dsa._rms(dsa.lin(hg, w["kv_a"]), w["kv_a_norm"])
    kg = torch.nn.functional.linear(hg, w["idx_kg"])
    k_i = dsa._layer_norm(kg[:, :dsa.IDX_DIM], w["idx_kn_w"], w["idx_kn_b"])
    g_i = kg[:, dsa.IDX_DIM:]
    if base is not None:  # AgentX stage 0: the MTP arena's latent, ring and the chunk's pooled keys (no [:Cb] pass)
        wr = dsa.arena_writes if dsa.ARENA_CP == 1 else functools.partial(dsa.arena_writes_cp, cp=dsa.ARENA_CP)
        wr(lat, pk, ik, ig, slots, base, start, n_valid, latent.view(1, T, -1), k_i.view(1, T, dsa.IDX_DIM),
           g_i.view(1, T, dsa.IDX_DIM), w["idx_ape"])  # AgentX stage 3a: on a striped arena, the owners' pages
        return latent[0:1, 0:1].float()
    dsa.cache_write(lat, slots, start, n_valid, latent.view(1, T, -1))
    dsa.cache_write(ik, slots, start, n_valid, k_i.view(1, T, dsa.IDX_DIM))
    dsa.cache_write(ig, slots, start, n_valid, g_i.view(1, T, dsa.IDX_DIM))
    ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))
    pkc = dsa.pool_keys(dsa.read_ctx(ik, slots, Cb), dsa.read_ctx(ig, slots, Cb), w["idx_ape"])
    jj = torch.arange(Cb // dsa.KPOOL, device=pkc.device, dtype=torch.int32)[None, :]
    dsa.pk_write(pk, ws, jj, pkc)
    return pkc[0:1, 0, 0:1].float()


def mtp_fill(eng, streams, mine, T: int, Cb: int, meta: dict, pend) -> None:
    """Launch `r_mtp_fill` for a prefill step (every rank; `mine` = this group's PrefillItem or None)."""
    if mine is None:
        nxt = [0] * T
    else:
        ids = list(mine.ids)
        nxt = ids[1:] + [int(getattr(mine, "nxt", 0) or 0)] + [0] * (T - len(ids))
    ar = meta.get("base")  # AgentX stage 0: the arena fill does not depend on the context bucket (one NEFF)
    out = eng._compiled("mtp_fill", r_mtp_fill)(streams, eng._i32(nxt), eng.w_head, eng.wm, *eng.mpools,
                                                meta["slots"], meta["start"], meta["n_valid"], 0 if ar is not None else Cb,
                                                eng.cfg.rms_norm_eps, ar)
    eng._throttle(pend, out)


# ------------------------------------------------------------------------------------------- engine side


class SpecHandle:
    """A launched iteration: its next-state device rows (vids, st, kin, kout), the world-gathered info, the inputs kept
    alive until it is read (NOTES "Slot-reset race"), its throttle deque (carried into the next iteration)."""

    __slots__ = ("kind", "state", "info", "B", "P", "n", "shape", "keep", "pend", "streams", "g_all", "read", "slots")

    def __init__(self, state, info, B, shape, keep, pend, streams, g_all, n: int = 2):
        self.kind, self.state, self.info, self.B, self.n, self.P = "spec", state, info, B, n, B // n
        self.shape, self.keep, self.pend, self.streams, self.g_all = shape, keep, pend, streams, g_all
        self.read = False
        self.slots = ()  # AL fix: this rank's group's request slot per block (0: dead)


def load(eng, ck) -> None:
    """Engine construction (mtp_k 1): the MTP layer's weights (its DSA caches: `alloc_pools`, with the main pools)."""
    from ..ops import moe

    eng.wm = C.to_device(shard_mtp(ck, eng.rank, eng.tp_rank, eng.tp, eng.world, eng.ecfg.expert_scales), eng.dev)
    moe.decode_views(eng.wm["ffn"])


def alloc_pools(eng) -> tuple:
    """The MTP layer's DSA caches (one slot per request slot): (latent, indexer key, gate, pooled keys)."""
    from ..ops import dsa

    c, e = eng.cfg, eng.ecfg
    if e.arena_tokens:  # AgentX stage 0: (latent, ik ring, ig ring, pooled keys) of the MTP layer's token arena
        ar = dsa.new_arena(e.arena_tokens, e.slots, eng.dev)
        return (ar["lat"], ar["rik"], ar["rig"], ar["pk"])
    z = lambda d: torch.zeros(e.slots, e.cmax, d, dtype=torch.bfloat16, device=eng.dev)  # noqa: E731
    return (z(c.kv_lora_rank), z(c.idx_head_dim), z(c.idx_head_dim), dsa.new_pk(e.slots, e.cmax, eng.dev))


def spec_launch(eng, plan, prev: SpecHandle | None = None) -> SpecHandle:
    """Enqueue one iteration of a scheduler spec plan (`ReplicaScheduler._plan_spec`; plan.spec: B, Cb, per group the
    blocks' live flags, DSA slots, KDA slot rings and synthetic targets; fresh: the host rows per group). prev: the
    in-flight iteration whose device outputs feed this one (None: plan.spec["fresh"] rows). Block i of a group = request
    slot i + 1, rows n i .. n i + k (n = k + 1 = EngineConfig.spec_n)."""
    e = eng.ecfg
    sp = plan.spec
    B, Cb = plan.shape[1], plan.shape[2]
    n = e.spec_n
    P = B // n
    g = eng.group
    live = sp["live"][g]  # [P] 0/1
    slots = sp["slots"][g]  # [P] request slots (0 = dead)
    kall = sp["kall"][g]  # [P] (kda_ring KDA slots)
    if E.KDA_SLOTS_CHECKED:  # issue 18: kin / kout are gathers of kall (or 0)
        E.check_kda_slots([v for t in kall for v in t], e.kda_slots)
    live_rows = tuple(v for x in live for v in (x,) * n)
    # uc-c1 plan 4: a solo plan (shape ("spec", B, Cb, "solo"): in every DP group only block 0 can be live) runs the
    # attention sites (the verify's DSA / KDA layers, every MTP pass's DSA site) on block 0's n rows only.
    # glm-8k1k-c1 plan 2: on the per-slot caches only the verify's KDA sites (the DSA sites keep every row,
    # `engine._ar`), so the MTP passes, whose one attention site is DSA, keep the full form's region (mdrows None)
    solo = len(plan.shape) > 3 and plan.shape[3] == "solo"
    if solo:
        assert P > 1 and all(not any(grp[1:]) for grp in sp["live"]), ("solo plan with a live block > 0", sp["live"])
    drows = n if solo else None
    mdrows = drows if e.arena_tokens else None
    # glm-8k1k-c1 plan 5: the solo form's vocab heads world-sharded (bitwise the full form's, which keeps the TP heads:
    # the determinism_spec solo_vs_full A/B)
    hw = bool(solo and e.head_world_on)
    keep: list = []
    if prev is None:
        rows = sp["fresh"][g]  # [P] (c - 1, y, d1 .. dk, kj) per block (dead: zeros)
        cont = (sp.get("cont") or [()] * eng.dp)[g]
        saved = getattr(eng, "spec_drafts", {})
        if any(cont):  # AL fix: a continuing request's real drafts from its last read iteration (`spec_read`)
            rows = [r[:2] + saved[slots[i]] + r[2 + n - 1:] if i < len(cont) and cont[i] and slots[i] in saved
                    else r for i, r in enumerate(rows)]
        vids = eng._i32([v for r in rows for v in r[1:1 + n]])
        st = eng._i32([r[0] + j for r in rows for j in range(n)])
        kin = eng._i32([kall[i][rows[i][-1]] for i in range(P) for _ in range(n)])
        kout = eng._i32([kall[i][(rows[i][-1] + 1 + r) % len(kall[i])] for i in range(P) for r in range(n)])
        src = (vids, st, kin, kout)
        src_idx = eng._staged(("spec_src", B), tuple(range(B)))
        pend: deque = deque()
    else:
        assert not prev.read and prev.B >= B and prev.n == n, (prev.read, prev.B, B, prev.n, n)
        src = prev.state
        src_idx = eng._staged(("spec_src", B), tuple(range(B)))
        pend = prev.pend
    live_t = eng._staged(("spec_live", B), live_rows)
    streams, vids, st, stc, nv, kin, kout = eng._compiled("spec_prep", r_spec_prep)(
        *src, src_idx, live_t, eng.w_head, eng.cfg.hc_mult, e.cmax)
    eng._throttle(pend, streams)
    meta = {"slots": eng._staged(("spec_slots", B), tuple(s for s in slots for _ in range(n))), "start": stc,
            "n_valid": nv, "B": B, "T": 1, "C": Cb, "kslots": (kin, kout) if n == 2 else (kin, kout, n)}
    if drows is not None:
        meta["drows"] = drows
    if e.arena_tokens:  # AgentX stage 0: each block's request arena offset (dead blocks 0), n rows per request
        bases = sp.get("base", [(0,) * P] * eng.dp)[g]
        meta["base"] = eng._staged(("spec_base", B), tuple(eng.abase(b) for b in bases for _ in range(n)))
        meta["nrow"] = n
    keep_c = None
    if E.PAD_ROWS_MASKED:
        meta["keep_all"] = eng._valid_rows(("spec_keep", B), tuple(sp["live"]), lambda: torch.tensor(
            [x for grp in sp["live"] for x in grp for _ in range(n)], dtype=torch.float32))
        if n > 2:  # the chained draft passes: each live block's row n i
            keep_c = eng._valid_rows(("spec_keep_c", B), tuple(sp["live"]), lambda: torch.tensor(
                [x if r == 0 else 0 for grp in sp["live"] for x in grp for r in range(n)], dtype=torch.float32))
    streams = eng._layers(streams, "decode", meta, pend)
    head_rows = eng._staged("rows", tuple(range(B)))
    g_all = eng._launch_head_world(streams, pend) if hw else eng._launch_head(streams, head_rows, pend)
    gidx = eng._staged(("spec_gidx", B), tuple(g * eng.tp * B + j for j in range(B)))
    lrows = eng._staged(("spec_lrows", B), tuple(range(eng.tp_rank * (B // eng.tp), (eng.tp_rank + 1) * (B // eng.tp))))
    a_in = eng._i32(list(sp["a_in"][g]))  # uploaded every iteration in both modes (zeros in the real mode)
    use_in = eng._staged(("spec_use", B), tuple(sp["use"][g]))  # [P] per block: 1 = a from a_in
    mtp_name = (("spec_mtp" if n == 2 else f"spec_mtp{n}") + ("" if mdrows is None else f"_d{mdrows}")
                + ("_hw" if hw else ""))
    tail = () if mdrows is None else (mdrows,)
    grows = None
    if hw:  # plan 5: this group's rows of the world-gathered heads (staged: one NEFF for every rank)
        grows = eng._staged(("spec_grows", B), tuple(g * B + j for j in range(B)))
        tail = (mdrows, eng.w_head_q, grows)
    a, toks, d = eng._compiled(mtp_name, r_spec_mtp)(
        vids, g_all, gidx, st, stc, nv, meta["slots"], a_in, use_in, streams, eng.w_head, eng.wm, *eng.mpools, lrows,
        B, Cb, eng.cfg.rms_norm_eps, e.ffn_impl, n, e.cmax, meta.get("keep_all"), keep_c, meta.get("base"), *tail)
    eng._throttle(pend, d)
    kall_t = eng._staged(("spec_kall", B), tuple(tuple(t) for t in kall))  # [P, kda_ring]
    nxt = eng._compiled("spec_next" if n == 2 else f"spec_next{n}", r_spec_next)(a, toks, d, g_all, gidx, st, kout,
                                                                               kall_t, n)
    eng._throttle(pend, nxt[0])
    keep += [src, src_idx, live_t, meta, head_rows, gidx, lrows, a_in, use_in, kall_t, vids, st, stc, nv, kin, kout, a,
             toks, d, keep_c, grows]
    h = SpecHandle(nxt[:4], nxt[4], B, ("spec", B, Cb) + (("solo",) if solo else ()), keep, pend, streams, g_all, n)
    h.slots = tuple(slots)
    return h


def spec_read(eng, h: SpecHandle) -> list[list[tuple]]:
    """Read a launched iteration's info: per DP group, per block, (a, tok0 .. tokk)."""
    m = h.n + 1
    info = h.info.cpu().view(eng.world, m * h.P)[:: eng.tp].tolist()
    # AL fix: keep this group's next drafts (the next-state ids: (g_a, d1' .. dk') per block, computed by the same
    # launch as info) per request slot, for a fresh launch after a prefill step (`spec_launch`, sp["cont"])
    vids = h.state[0].cpu().tolist()
    drafts = eng.__dict__.setdefault("spec_drafts", {})
    for i, s_ in enumerate(h.slots):
        if s_:
            drafts[s_] = tuple(vids[h.n * i + 1:h.n * i + h.n])
    h.read = True
    h.keep = None
    return [[tuple(int(v) for v in grp[m * i:m * i + m]) for i in range(h.P)] for grp in info]
