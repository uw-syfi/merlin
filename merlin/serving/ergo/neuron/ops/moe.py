"""Ergo MoE op family (torch side): router, work-item dispatch for the FP8 expert kernel, per-route combine (expert
RMSNorm + routing weight + per-token sum), and an fp32/bf16 CPU reference of the whole MoE block that follows
`modeling_ergo` (docs/INTERFACES.md "MoE kernel API"; notes in moe.md).

Shapes: T tokens, H = 8192, E = 256 experts, K = 8, I = 4096 (routed), 8192 (shared), 32768 (dense layer 0).
"""
from __future__ import annotations

import math

import torch

H, E, K, I_EXPERT, I_SHARED, I_DENSE = 8192, 256, 8, 4096, 8192, 32768
SCALE = math.sqrt(8.0)  # moe_routed_scaling_factor
EPS = 1e-12


# ------------------------------------------------------------------------------------------------------- router


def router(x: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, k: int = K):
    """x [T, H] bf16, gate [H, E] bf16, bias [E] fp32 -> (w [T, K] fp32 (bf16-exact), ids [T, K] int64).

    logits in fp32 (bf16 operands: exact products), sigmoid, top-8 of (scores + bias), weights = scores at the ids
    renormalized x sqrt(8), rounded to bf16 as the reference does (`.to(hidden dtype).float()`)."""
    logits = x.float() @ gate.float()
    s = torch.sigmoid(logits)
    ids = torch.topk(s + bias.float(), k, dim=-1, sorted=False).indices
    w = s.gather(1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE
    return w.to(torch.bfloat16).float(), ids


# ------------------------------------------------------------------------------------------- kernel work items


def work_items(ids: torch.Tensor, local_experts: list[int], Tb: int, W: int | None = None):
    """Expert-contiguous work items of one core (host / CPU; the engine's static-shape version lives with the
    engine). Returns dict(rows [W*Tb] long (token index, T = pad -> zero row), route_k [W*Tb] long (top-k slot, -1
    pad), item_e [W+1, 1] int32 (local slot), n_items [1, 1] int32). W defaults to the exact item count."""
    T = ids.shape[0]
    rows, ks, item_e = [], [], []
    for slot, e in enumerate(local_experts):
        t, k = torch.nonzero(ids == e, as_tuple=True)
        for j0 in range(0, len(t), Tb):
            tt, kk = t[j0:j0 + Tb].tolist(), k[j0:j0 + Tb].tolist()
            pad = Tb - len(tt)
            rows += tt + [T] * pad
            ks += kk + [-1] * pad
            item_e.append(slot)
    n = len(item_e)
    W = n if W is None else W
    assert n <= W, (n, W)
    rows += [T] * (W - n) * Tb
    ks += [-1] * (W - n) * Tb
    item_e += [0] * (W - n + 1)
    return dict(rows=torch.tensor(rows, dtype=torch.long), route_k=torch.tensor(ks, dtype=torch.long),
                item_e=torch.tensor(item_e, dtype=torch.int32).view(W + 1, 1),
                n_items=torch.tensor([[n]], dtype=torch.int32))


def gather_rows(x: torch.Tensor, rows: torch.Tensor, W: int) -> torch.Tensor:
    """x [T, H] -> the kernel's x [W, Tb*H] (row index T = a zero pad row)."""
    xp = torch.cat([x, x.new_zeros(1, x.shape[1])])
    return xp[rows].view(W, -1)


def route_combine(y: torch.Tensor, rows: torch.Tensor, route_k: torch.Tensor, item_e: torch.Tensor,
                  n_items: int, w: torch.Tensor, norm_w: torch.Tensor, T: int) -> torch.Tensor:
    """Per-route fp32 outputs -> per-token fp32 partial [T, H].

    y [R, H] fp32 (R = W*Tb; the programs' / TP group's partials already summed), norm_w [E_L, H] fp32 (local
    experts' output-norm weights). Each route: o = bf16(rmsnorm(y) * norm_w[e]); partial[t] += w[t, k] * o (fp32)."""
    R, Hd = y.shape
    Tb = R // (item_e.shape[0] - 1)
    slot = item_e[:-1, 0].long().repeat_interleave(Tb)
    valid = (route_k >= 0) & (torch.arange(R) < n_items * Tb)
    yv, rv, kv, sv = y[valid], rows[valid], route_k[valid], slot[valid]
    o = (yv * torch.rsqrt(yv.pow(2).mean(-1, keepdim=True) + EPS) * norm_w[sv]).to(torch.bfloat16).float()
    out = torch.zeros(T, Hd, dtype=torch.float32)
    out.index_add_(0, rv, o * w[rv, kv].unsqueeze(1))
    return out


# --------------------------------------------------------------------------------------------- CPU reference


def relu2_ffn_ref(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """BF16 like the reference: (bf16(relu(bf16(x @ up))**2)) @ down -> bf16. up [in, I], down [I, out]."""
    h = torch.relu((x.float() @ up.float()).to(torch.bfloat16)) ** 2
    return (h.to(torch.bfloat16).float() @ down.float()).to(torch.bfloat16)


def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)


def moe_block_ref(x, gate, bias, up, up_scale, down, down_scale, expert_norm, sh_up, sh_down, sh_norm, k: int = K):
    """The MoE block of one layer on CPU (modeling_ergo `ErgoMoE`), routed experts dequantized from the FP8
    per-channel format: x [T, H] bf16 -> [T, H] bf16 (before post_feedforward_layernorm)."""
    w, ids = router(x, gate, bias, k)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for e in ids.unique().tolist():
        t, k = torch.nonzero(ids == e, as_tuple=True)
        wu = (up[e].float() * up_scale[e].float()).to(torch.bfloat16)
        wd = (down[e].float() * down_scale[e].float().view(1, -1)).to(torch.bfloat16)
        o = rmsnorm(relu2_ffn_ref(x[t], wu, wd), expert_norm[e])
        out.index_add_(0, t, o.float() * w[t, k].unsqueeze(1))
    routed = out.to(torch.bfloat16)
    shared = rmsnorm(relu2_ffn_ref(x, sh_up, sh_down), sh_norm)
    return routed + shared


# ------------------------------------------------------------------------------------------------ NKI router


def router_kernel_args(gate: torch.Tensor, bias: torch.Tensor) -> dict:
    """Load-time router tensors for nkilib's DeepSeek-V3 router: weight pre-transposed to [128, H/128, E] fp32 (gate is
    bf16-exact, so fp32 changes nothing), bias [1, E] fp32."""
    Hd, En = gate.shape
    w = gate.float().t().contiguous()  # [E, H]
    return dict(router_weight=w.reshape(En, Hd // 128, 128).permute(2, 1, 0).contiguous(),
                e_score_correction_bias=bias.float().view(1, En).contiguous())


ROUTER_KERNEL_KW = dict(n_group=8, topk_group=8, top_k=K, routed_scaling_factor=SCALE)
"""nkilib `deepseek_v3_router` settings that reproduce Ergo's router: one routing group is not supported by the
kernel (max8 over the group scores), 8 groups all kept is the same selection. Outputs TOPK (weights [T, 8] fp32 NOT
yet rounded to bf16 - the caller rounds - and ids [T, 8] int32); T <= 128."""


def router_gate_blocked(gate: torch.Tensor) -> torch.Tensor:
    """[H, E] bf16 -> [128, (H/128)*E]: element (q, kb, e) = gate[kb*128 + q, e] (`moe_router_nki.ergo_router`)."""
    Hd, En = gate.shape
    return gate.reshape(Hd // 128, 128, En).permute(1, 0, 2).contiguous().view(128, (Hd // 128) * En)


def router_bias_rep(bias: torch.Tensor) -> torch.Tensor:
    """[E] fp32 -> [128, E] (rows replicated)."""
    return bias.float().view(1, -1).expand(128, -1).contiguous()


# ------------------------------------------------------------------------------------------ EP decode tables


def ep_tables(ids: torch.Tensor, w: torch.Tensor, local_experts: torch.Tensor, RC: int = 128, G: int = 1) -> dict:
    """Work tables of `moe_ep_nki.moe_ep_decode` for one EP core, static-shape torch ops (device friendly).

    ids / w [T, K] (global expert ids, bf16-exact weights), local_experts [E_L] (global ids of this core's slots).
    One item per local slot with Tb = T route slots (a token picks an expert at most once); active slots first.
    Returns item_e [W+1, 1] (last row: the prefetch entry), item_src / item_dst [W, T] int32 (pads: T / RC), n_iter [1, 1], row_tok [RC, 1] int32
    (T for empty), row_w [RC, 1] fp32, row_slot [RC, 1] int32. Requires the local route count <= RC."""
    dev = ids.device
    T, Kk = ids.shape
    E_L = local_experts.shape[0]
    W = -(-E_L // G) * G
    hit = ids.unsqueeze(-1) == local_experts.view(1, 1, E_L)              # [T, K, E_L]
    m = hit.any(1)                                                           # [T, E_L]
    wl = (w.unsqueeze(-1) * hit).sum(1)                                      # [T, E_L]
    cnt = m.sum(0)                                                           # [E_L]
    order = torch.argsort((cnt == 0).to(torch.int32), stable=True)           # active slots first
    cnt_o = cnt[order]
    off = torch.cumsum(cnt_o, 0) - cnt_o                                     # compact row offset per item
    mo = m[:, order]                                                         # [T, E_L] in item order
    posn = torch.cumsum(mo.to(torch.int32), 0) - 1                           # slot of token t in item j
    tok = torch.arange(T, device=dev).view(T, 1).expand(T, E_L)
    flat = torch.where(mo, torch.arange(E_L, device=dev).view(1, E_L) * T + posn, E_L * T)  # dump index for misses
    src = torch.full((E_L * T + 1,), T, dtype=torch.int64, device=dev).scatter(0, flat.reshape(-1), tok.reshape(-1))[:-1]
    src = src.view(E_L, T)
    r = torch.where(mo, off.view(1, E_L) + posn, RC)                         # compact row per (t, item)
    dst = torch.full((E_L * T + 1,), RC, dtype=torch.int64, device=dev).scatter(0, flat.reshape(-1), r.reshape(-1))[:-1]
    dst = dst.view(E_L, T)
    rflat = torch.where(mo, r, RC).reshape(-1)
    row_tok = torch.full((RC + 1,), T, dtype=torch.int64, device=dev).scatter(0, rflat, tok.reshape(-1))[:RC]
    row_w = torch.zeros(RC + 1, device=dev).scatter(0, rflat, wl[:, order].reshape(-1).float())[:RC]
    slot = order.view(1, E_L).expand(T, E_L).reshape(-1)
    row_slot = torch.zeros(RC + 1, dtype=torch.int64, device=dev).scatter(0, rflat, slot)[:RC]
    n_items = (cnt > 0).sum()
    pad = W - E_L
    item_e = torch.cat([order, order.new_zeros(pad + 1)]).to(torch.int32).view(W + 1, 1)  # +1: prefetch entry
    src = torch.cat([src, src.new_full((pad, T), T)]).to(torch.int32)
    dst = torch.cat([dst, dst.new_full((pad, T), RC)]).to(torch.int32)
    dst_tok = torch.cat([r.t(), r.new_full((pad, T), RC)]).to(torch.int32)  # [W, T] by token (allrows mode)
    return dict(item_e=item_e, item_src=src, item_dst=dst, item_dst_tok=dst_tok,
                n_iter=((n_items + G - 1) // G).to(torch.int32).view(1, 1),
                row_tok=row_tok.to(torch.int32).view(RC, 1), row_w=row_w.view(RC, 1),
                row_slot=row_slot.to(torch.int32).view(RC, 1))


# ------------------------------------------------------------------------------------------ EP prefill tables


# real token rows per 128-slot prefill work item (the rest are pads). 127 keeps one pad slot in every item (j185 /
# j188: the prefill kernel hung on device with a FULL 128-token item; never seen with partial items).
PREFILL_ITEM_ROWS = 128


def ep_prefill_tables(ids: torch.Tensor, w: torch.Tensor, local_experts: torch.Tensor, W: int, nprog: int = 2):
    """Work tables of `moe_prefill_nki.moe_ep_prefill` (static-shape torch ops): the local routes sorted by expert in
    128-slot items (an expert's last item padded). Returns item_e [W, 1], item_src [W, 128] int32 (T for pads),
    slot_tok [W*128] int64 (T for pads), slot_w [W*128] fp32 (0 for pads), n_items [nprog, 1] int32 (program p runs
    items p, p + nprog, ...). W = item capacity (>= sum_e ceil(count_e / 128))."""
    dev = ids.device
    T, Kk = ids.shape
    E_L = local_experts.shape[0]
    Tb = 128
    hit = ids.unsqueeze(-1) == local_experts.view(1, 1, E_L)              # [T, K, E_L]
    m = hit.any(1)                                                           # [T, E_L]
    wl = (w.unsqueeze(-1) * hit).sum(1)
    cnt = m.sum(0)
    U = PREFILL_ITEM_ROWS
    nit = (cnt + U - 1) // U                                                 # items per expert
    first = torch.cumsum(nit, 0) - nit                                       # first item of each expert
    posn = torch.cumsum(m.to(torch.int64), 0) - 1                            # rank of token t within expert e
    if int(nit.sum()) > W:  # an out-of-range slot index would fail inside scatter (j165)
        raise ValueError(f"ep_prefill_tables: {int(nit.sum())} work items > capacity W={W}")
    slot = torch.where(m, (first.view(1, E_L) + posn // U) * Tb + posn % U, W * Tb)   # global slot of (t, e)
    tok = torch.arange(T, device=dev).view(T, 1).expand(T, E_L)
    slot_tok = torch.full((W * Tb + 1,), T, dtype=torch.int64, device=dev).scatter(0, slot.reshape(-1), tok.reshape(-1))[:-1]
    slot_w = torch.zeros(W * Tb + 1, device=dev).scatter(0, slot.reshape(-1), wl.reshape(-1).float())[:-1]
    item_ids = torch.arange(W, device=dev)
    e_of = torch.searchsorted(torch.cumsum(nit, 0), item_ids, right=True).clamp_max(E_L - 1)
    n = nit.sum()
    # EVERY program runs the same trip count (j188: the LNC programs hang on device when their item counts differ,
    # [1, 0] / [3, 2]): ceil(n / nprog) each; the extra items past n are pad items (all slots T: zero rows, dump /
    # skipped outputs), so W must hold n rounded up to nprog (the W bounds add nprog - 1)
    if int(n) > 0 and -(-int(n) // nprog) * nprog > W:
        raise ValueError(f"ep_prefill_tables: {int(n)} items need W >= {-(-int(n) // nprog) * nprog} (W={W})")
    n_items = torch.stack([(n + nprog - 1) // nprog for _ in range(nprog)]).to(torch.int32)
    return dict(item_e=e_of.to(torch.int32).view(W, 1), item_src=slot_tok.view(W, Tb).to(torch.int32),
                slot_tok=slot_tok, slot_w=slot_w, n_items=n_items.view(nprog, 1))


def ep_prefill_combine_ref(o: torch.Tensor, slot_tok: torch.Tensor, slot_w: torch.Tensor, T: int) -> torch.Tensor:
    """Per-token fp32 partial from the prefill kernel's o rows [W*128, H] bf16: sum_k w_k * o_k (pads have w = 0)."""
    dev = o.device
    v = slot_tok < T  # rows of unused slots / items are never written by the kernel: never read them
    of = o.float().view(-1, o.shape[-1])[v]
    out = torch.zeros(T, o.shape[-1], device=dev)
    out.index_add_(0, slot_tok[v], of * slot_w[v].unsqueeze(1))
    return out


# ------------------------------------------------- prefill combine, option A: all-to-all of route rows to owners


def prefill_a2a_tables(ids: torch.Tensor, w: torch.Tensor, owner: torch.Tensor, rank: int, E_L: int, world: int,
                       C: int, item_e: torch.Tensor, slot_tok: torch.Tensor, local_experts: torch.Tensor,
                       own_tokens: torch.Tensor) -> dict:
    """Send / receive tables of the option-A combine (deterministic: every rank computes them from the all-gathered
    routing, no metadata exchange). Static-shape torch ops.

    ids / w [T, 8]: global routing of the chunk; owner [T]: rank that sums token t's routes; EP placement: expert e
    lives on rank e // E_L. The send buffer of a rank is [world*C + 1, H] (block d = rows for rank d, row world*C =
    dump); routes of one (src, dst) pair take block positions in (t, k) order. item_e / slot_tok / local_experts: this
    rank's `ep_prefill_tables` output. own_tokens [T_own]: the tokens this rank owns (in output order).
    Returns slot_dst [W, 128] int32 (send row of each slot; dump for pads / overflow), gidx [T_own, 8] int32 (row of
    the received buffer [world*C, H]; -1 with weight 0 if a route overflowed: the owner sum skips it), w_own [T_own, 8] fp32,
    overflow (bool tensor: some (src, dst) pair has more than C routes; the engine must then rerun with a larger C)."""
    dev = ids.device
    T, K = ids.shape
    f_src = (ids // E_L).reshape(-1)
    f_dst = owner.view(T, 1).expand(T, K).reshape(-1)
    pair = f_src * world + f_dst
    order = torch.argsort(pair, stable=True)                     # (t, k) order inside a pair (stable)
    sp = pair[order]
    first = torch.searchsorted(sp, sp, right=False)
    pos_sorted = torch.arange(T * K, device=dev) - first
    pos = torch.empty_like(pos_sorted).scatter_(0, order, pos_sorted)
    overflow = (pos >= C).any()
    # send side: slot (j, s) -> route (t, k) of this rank's expert item_e[j]
    W = item_e.shape[0]
    tok = slot_tok.view(W, 128)
    e_glob = local_experts[item_e.view(W).long()].view(W, 1)
    valid = tok < T
    tcl = tok.clamp_max(T - 1)
    kk = (ids[tcl] == e_glob.unsqueeze(-1)).to(torch.int64).argmax(-1)  # [W, 128]
    f = tcl * K + kk
    row = f_dst[f] * C + pos[f]
    ok = valid & (pos[f] < C)
    slot_dst = torch.where(ok, row, world * C).to(torch.int32)
    # receive side: owned token t, route k -> block src, position pos
    fo = own_tokens.view(-1, 1) * K + torch.arange(K, device=dev).view(1, K)
    okr = pos[fo] < C
    gidx = torch.where(okr, f_src[fo] * C + pos[fo], -1).to(torch.int32)  # -1: no route (skipped, adds 0)
    w_own = torch.where(okr, w[own_tokens], 0.0).float()
    return dict(slot_dst=slot_dst, gidx=gidx, w_own=w_own, overflow=overflow)


def _hit_tokens(incl: torch.Tensor, T: int, B: int = 128) -> torch.Tensor:
    """incl [T, E_L] inclusive hit counts -> tok_of [E_L, T]: tok_of[e, j] = #{t : incl[t, e] <= j} (the token of
    expert e's j-th hit, for j < count_e). Two levels (blocks of B tokens, then inside the block) so the compares are
    [E_L, T, T / B] + [E_L, T, B] elements instead of [E_L, T, T] (SP: T 4096 -> 2.6 M instead of 67 M)."""
    dev = incl.device
    f32 = torch.float32
    E_L = incl.shape[1]
    nb = -(-T // B)
    Tp = nb * B
    big = float(4 * Tp)
    ip = torch.cat([incl.t(), torch.full((E_L, Tp - T), big, device=dev)], 1) if Tp > T else incl.t()   # [E_L, Tp]
    blocks = ip.reshape(E_L, nb, B)
    ends = blocks[:, :, B - 1]                                                     # [E_L, nb] count at block end
    jj = torch.arange(T, device=dev, dtype=f32)
    bidx = (ends.unsqueeze(1) <= jj.view(1, T, 1)).to(f32).sum(2).clamp_max(nb - 1)  # [E_L, T] block of hit j
    rows = (torch.arange(E_L, device=dev, dtype=f32).view(E_L, 1) * nb + bidx).to(torch.int64).reshape(-1)
    sel = blocks.reshape(E_L * nb, B).index_select(0, rows).view(E_L, T, B)
    inner = (sel <= jj.view(1, T, 1)).to(f32).sum(2)
    return bidx * B + inner


def prefill_tables_det_balanced(ids, w, local_experts, W: int) -> dict:
    """Deterministic dense-combine work tables balanced over the two LNC programs (ERGO_MOE_PREFILL_BALANCE).

    Each token on the rank's hottest local slot receives a swap bit q(t) = parity of the sum of its own K expert ids.
    When swapping shortens the longer program's item list, a token with q = 1 runs ALL its routes on this rank on the
    other program: (slot e, token t) -> program (e % 2) xor q(t). A token's two per-program partial sums are identical
    to `prefill_tables_dev(det=True)` and merely trade planes, so `plane0 + plane1` is bitwise identical.
    """
    dev = ids.device
    T, _K = ids.shape
    E_L = local_experts.shape[0]
    Tb, U = 128, PREFILL_ITEM_ROWS
    f32, i64 = torch.float32, torch.int64
    ids = ids.to(i64)
    loc = local_experts.to(dev).to(i64)
    hitk = (ids.unsqueeze(-1) == loc.view(1, 1, E_L))                             # [T, K, E_L]
    m = hitk.any(1).to(f32)                                                       # [T, E_L]
    ev = torch.arange(E_L, device=dev, dtype=f32)
    par = torch.remainder(ev, 2.0)                                                # slot -> default program
    cnt = m.sum(0)
    hot = (cnt >= cnt.max()).to(f32) * (cnt > 0).to(f32)                          # [E_L]
    q = torch.remainder(ids.clamp_min(0).sum(1).to(f32), 2.0) * ((m * hot.view(1, E_L)).sum(1) > 0).to(f32)
    nit_a = torch.floor((cnt + (U - 1)) / U)
    items_a = torch.stack([(nit_a * (par == p_).to(f32)).sum() for p_ in (0.0, 1.0)])
    cq = torch.stack([(m * (1.0 - q).view(T, 1)).sum(0), (m * q.view(T, 1)).sum(0)])  # [2 (q), E_L]
    nq = torch.floor((cq + (U - 1)) / U)
    sp = torch.stack([torch.remainder(par + p_, 2.0) for p_ in (0.0, 1.0)])       # [2 (p), E_L] subset of (p, e)
    items_b = torch.stack([(nq[0] * (sp[p_] == 0).to(f32) + nq[1] * (sp[p_] == 1).to(f32)).sum() for p_ in (0, 1)])
    use = (items_b.max() < items_a.max()).to(f32)                                 # swap only if it helps
    qe = q * use
    mq = torch.stack([m * (1.0 - qe).view(T, 1), m * qe.view(T, 1)])              # [2 (s), T, E_L]
    cq = mq.sum(1)                                                                # [2, E_L]
    nq = torch.floor((cq + (U - 1)) / U)
    cp_ = torch.stack([torch.where(sp[p_] == 0, cq[0], cq[1]) for p_ in (0, 1)])  # [2 (p), E_L]
    np_ = torch.stack([torch.where(sp[p_] == 0, nq[0], nq[1]) for p_ in (0, 1)])
    cum = torch.cumsum(np_, 1)
    first = cum - np_
    wi = torch.arange(W, device=dev, dtype=f32)
    sl = torch.arange(Tb, device=dev, dtype=f32).view(1, Tb)
    prow = torch.remainder(wi, 2.0)                                               # table row -> program
    krow = torch.floor(wi / 2)                                                    # index within the program
    pr = prow.to(i64)
    cum_r = cum.index_select(0, pr)                                               # [W, E_L]
    busy = krow < cum_r[:, -1]
    cand = torch.where(cum_r > krow.view(W, 1), ev.view(1, E_L).expand(W, E_L),
                       torch.full((W, E_L), float(E_L), device=dev))
    item_e = torch.where(busy, cand.amin(1), prow).clamp_max(E_L - 1)             # pad items: own slot, no rows
    oh_e = (item_e.view(W, 1) == ev.view(1, E_L)).to(f32)
    first_r = (first.index_select(0, pr) * oh_e).sum(1)
    cnt_r = (cp_.index_select(0, pr) * oh_e).sum(1)
    s_r = (sp.index_select(0, pr) * oh_e).sum(1)                                  # the row's subset
    j = (krow - first_r).view(W, 1) * U + sl
    valid = (j < cnt_r.view(W, 1)) & busy.view(W, 1) & (sl < U)
    tok_of = _hit_tokens(torch.cumsum(torch.cat([mq[0], mq[1]], 1), 0), T).view(2, E_L, T)
    flat = ((s_r.view(W, 1) * E_L + item_e.view(W, 1)) * T + j.clamp(0, T - 1)).to(i64).reshape(-1)
    tok = tok_of.reshape(-1).index_select(0, flat).view(W, Tb)
    item_src = torch.where(valid, tok, torch.full_like(tok, T))
    n_max = cum[:, -1].max()
    n_items = torch.stack([n_max for _ in range(2)]).view(2, 1)                   # equal trip counts
    wl = (w.float().unsqueeze(-1) * hitk.to(f32)).sum(1)                          # [T, E_L] route weights
    wl = torch.cat([wl, torch.zeros(1, E_L, device=dev)])                         # row T: pads
    slot_w = wl.reshape(-1).index_select(0, (item_src * E_L + item_e.view(W, 1)).to(i64).reshape(-1)).view(W, Tb)
    i32 = torch.int32
    return dict(item_e=item_e.to(i32).view(W, 1), item_src=item_src.to(i32), n_items=n_items.to(i32),
                slot_w=slot_w)


def prefill_group_tables(item_e, item_src, slot_w, n_items, G: int, T: int, nprog: int = 2) -> dict:
    """Weight-stationary group schedule (#45 vehicle, host-side): reorder every LNC program's item list (program p runs
    table rows p, p + nprog, ...) into tiers of groups of `moe_prefill_nki.group_tiers(G)` = (G, G/2, ..., 1)
    consecutive same-expert items. A tier takes the same group count on every program (min over programs; j188:
    the programs must run equal trip counts), the leftovers fall to the next tier; the last tier (singles) is padded
    to the max over programs with empty items (all slots T = token count, weight 0). Each program's slot count is unchanged, so W
    still fits. Returns item_e / item_src / slot_w in the input layout and n_items [nprog, tiers] int32."""
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import group_tiers
    tiers = group_tiers(G)
    W, Tb = item_src.shape
    ie, isrc, sw = item_e.reshape(W).tolist(), item_src.reshape(W, Tb), slot_w.reshape(W, Tb)
    n = [int(v) for v in n_items.reshape(-1)[:nprog]]
    rem = []
    for p in range(nprog):
        rows = [p + nprog * k for k in range(n[p])]
        rem.append([r for r in rows if bool((isrc[r] < T).any())])  # real items, in expert order
    order = [[] for _ in range(nprog)]
    counts = []
    for t, s in enumerate(tiers):
        if t == len(tiers) - 1:
            cnt = max(len(rp) for rp in rem)
            for p in range(nprog):
                order[p] += rem[p] + [None] * (cnt - len(rem[p]))
            counts.append(cnt)
            break
        groups = []
        for rp in rem:  # runs of the same expert -> floor(len / s) groups each
            gp, k = [], 0
            while k < len(rp):
                j = k
                while j < len(rp) and ie[rp[j]] == ie[rp[k]]:
                    j += 1
                gp += [rp[k + i * s:k + (i + 1) * s] for i in range((j - k) // s)]
                k = j
            groups.append(gp)
        cnt = min(len(gp) for gp in groups)
        for p in range(nprog):
            take = groups[p][:cnt]
            order[p] += [r for gr in take for r in gr]
            used = {r for gr in take for r in gr}
            rem[p] = [r for r in rem[p] if r not in used]
        counts.append(cnt)
    L = len(order[0])
    assert all(len(op) == L for op in order) and L * nprog <= W, (L, W)
    o_e = torch.zeros(W, dtype=torch.int32)
    o_src = torch.full((W, Tb), T, dtype=torch.int32)
    o_w = torch.zeros(W, Tb, dtype=slot_w.dtype)
    for p in range(nprog):
        for k, r in enumerate(order[p]):
            d = p + nprog * k
            if r is None:
                o_e[d] = ie[p]
                continue
            o_e[d], o_src[d], o_w[d] = ie[r], isrc[r], sw[r]
    nt = torch.tensor([counts] * nprog, dtype=torch.int32)
    return dict(item_e=o_e.view(W, 1), item_src=o_src, slot_w=o_w, n_items=nt)


def prefill_tables_dev(ids, w, owner, own, own_valid, local_experts, rank: int, world: int, W: int, C: int,
                       det: bool = True) -> dict:
    """Device-friendly option-A prefill tables (`ep_prefill_tables` + `prefill_a2a_tables` in one, no sort / scatter:
    compares, cumsums, one-hot sums and index_select only), so the whole prefill MoE layer can be ONE region (and
    live in multi-layer prefill blocks). Same outputs as the host version for the fields the kernels read:
    item_e [W, 1], item_src [W, 128], n_items [2, 1], slot_dst [W, 128], gidx [n_own, K], w_own [n_own, K], plus
    overflow (bool tensor). owner [T] (rank summing token t), own [n_own] (this rank's tokens, padded), own_valid
    [n_own] (0 for pad rows: gather nothing). EP placement: expert e on rank e // E_L. Sizes: [E_L, T, T] compares
    for the slot -> token map (T <= 4096 here). owner None: the dense-combine work tables only (item_e, item_src,
    n_items, slot_w [W, 128] fp32 = each slot's route weight, 0 for pads).
    det (dense combine only): batch-independent accumulation order - expert e's items go to LNC program e % 2 (the
    kernel's program p runs table rows p, p + 2, ...), in expert order, both programs padded to the larger count with
    empty items (equal trip counts). A token's local routes then land in a fixed program plane in a fixed order,
    whatever else is in the step (with bf16 planes the default interleave made results batch-dependent, j326).
    nozero (det only, ERGO_MOE_PREFILL_NOZERO): also slot_first [W, 128] / touched [T, 2] for the no-zeroing kernel;
    otherwise the j383-era outputs and code path exactly."""
    dev = ids.device
    T, K = ids.shape
    E_L = local_experts.shape[0]
    Tb = 128
    f32, i64 = torch.float32, torch.int64
    ids = ids.to(i64)
    loc = local_experts.to(dev).to(i64)
    hitk = (ids.unsqueeze(-1) == loc.view(1, 1, E_L))                             # [T, K, E_L]
    m = hitk.any(1).to(f32)                                                        # [T, E_L]
    cnt = m.sum(0)                                                                 # [E_L]
    U = PREFILL_ITEM_ROWS
    nit = torch.floor((cnt + (U - 1)) / U)                                         # items per expert
    cum_nit = torch.cumsum(nit, 0)
    first = cum_nit - nit
    incl = torch.cumsum(m, 0)                                                      # [T, E_L]
    tok_of = _hit_tokens(incl, T)                                                  # [E_L, T]: token of the j-th hit
    wi = torch.arange(W, device=dev, dtype=f32)
    ev = torch.arange(E_L, device=dev, dtype=f32)
    sl = torch.arange(Tb, device=dev, dtype=f32).view(1, Tb)
    if det and owner is None:
        par = torch.remainder(ev, 2.0)                                             # expert -> program
        prow = torch.remainder(wi, 2.0)                                            # table row -> program
        krow = torch.floor(wi / 2)                                                 # its index within the program
        selp = (par.view(1, E_L) == prow.view(W, 1)).to(f32)                       # [W, E_L] the row's experts
        nit_p = selp * nit.view(1, E_L)
        cum_p = torch.cumsum(nit_p, 1)
        busy = krow < cum_p[:, -1]
        cand = torch.where((selp > 0) & (cum_p > krow.view(W, 1)), ev.view(1, E_L).expand(W, E_L),
                           torch.full((W, E_L), float(E_L), device=dev))
        item_e = torch.where(busy, cand.amin(1), prow).clamp_max(E_L - 1)        # pad items: an own expert, no rows
        oh_e = (item_e.view(W, 1) == ev.view(1, E_L)).to(f32)
        first_p = ((cum_p - nit_p) * oh_e).sum(1)
        j = (krow - first_p).view(W, 1) * U + sl
        valid = (j < (oh_e * cnt.view(1, E_L)).sum(1).view(W, 1)) & busy.view(W, 1) & (sl < U)
        n_max = torch.maximum((nit * (par == 0).to(f32)).sum(), (nit * (par == 1).to(f32)).sum())
    else:
        item_e = (cum_nit.view(1, E_L) <= wi.view(W, 1)).to(f32).sum(1).clamp_max(E_L - 1)   # [W]
        oh_e = (item_e.view(W, 1) == ev.view(1, E_L)).to(f32)
        j = (wi - (oh_e * first.view(1, E_L)).sum(1)).view(W, 1) * U + sl
        valid = (j < (oh_e * cnt.view(1, E_L)).sum(1).view(W, 1)) & (wi.view(W, 1) < cum_nit[-1]) & (sl < U)
    flat = (item_e.view(W, 1) * T + j.clamp(0, T - 1)).to(i64).reshape(-1)
    tok = tok_of.reshape(-1).index_select(0, flat).view(W, Tb)
    item_src = torch.where(valid, tok, torch.full_like(tok, T))
    n = cum_nit[-1]
    if det and owner is None:
        n_items = torch.stack([n_max for _ in range(2)]).view(2, 1)               # equal trip counts (j188)
    else:
        n_items = torch.stack([torch.floor((n + 1) / 2) for _ in range(2)]).view(2, 1)  # equal trip counts (j188)
    wl = (w.float().unsqueeze(-1) * hitk.to(f32)).sum(1)                          # [T, E_L] route weights
    wl = torch.cat([wl, torch.zeros(1, E_L, device=dev)])                          # row T: pads
    slot_w = wl.reshape(-1).index_select(0, (item_src * E_L + item_e.view(W, 1)).to(i64).reshape(-1)).view(W, Tb)
    if owner is None:  # dense combine (`moe_ep_prefill(slot_w=)`): work tables only
        i32 = torch.int32
        return dict(item_e=item_e.to(i32).view(W, 1), item_src=item_src.to(i32), n_items=n_items.to(i32),
                    slot_w=slot_w)
    # send side: position of each local route (t, k) inside its (this rank, owner[t]) pair, in (t, k) order
    Lf = hitk.any(-1).reshape(T * K).to(f32)                                       # route k of t is local
    dst_f = owner.to(dev).to(i64).view(T, 1).expand(T, K).reshape(T * K)
    wr = torch.arange(world, device=dev, dtype=i64)
    D = Lf.view(-1, 1) * (dst_f.view(-1, 1) == wr.view(1, world)).to(f32)          # [T*K, world]
    pos = ((torch.cumsum(D, 0) - D) * D).sum(1)
    ok_f = (Lf > 0) & (pos < C)
    row_f = torch.where(ok_f, dst_f.to(f32) * C + pos, torch.full_like(pos, world * C))
    hk = hitk.to(f32)                                                              # [T, K, E_L]
    send_te = (hk * row_f.view(T, K, 1)).sum(1) + (1 - m) * (world * C)          # [T, E_L] (dump if no route)
    send_te = torch.cat([send_te, torch.full((1, E_L), float(world * C), device=dev)])   # row T: pads
    slot_dst = send_te.reshape(-1).index_select(0, (item_src * E_L + item_e.view(W, 1)).to(i64).reshape(-1))
    # receive side: routes of this rank's tokens, position inside their (src, this rank) pair
    src_f = (ids // E_L).reshape(T * K)
    mine = (dst_f == rank).to(f32)
    S = mine.view(-1, 1) * (src_f.view(-1, 1) == wr.view(1, world)).to(f32)
    posr = ((torch.cumsum(S, 0) - S) * S).sum(1)
    okr = posr < C
    rown = torch.where(okr, src_f.to(f32) * C + posr, torch.full_like(posr, -1.0)).view(T, K)
    own = own.to(dev).to(i64)
    ov = own_valid.to(dev).to(f32).view(-1, 1)
    gidx = rown.index_select(0, own)
    gidx = torch.where(ov > 0, gidx, torch.full_like(gidx, -1.0))
    okr_o = okr.view(T, K).to(f32).index_select(0, own)
    w_own = w.float().index_select(0, own) * okr_o * ov
    overflow = (~ok_f & (Lf > 0)).any() | (~okr & (mine > 0)).any()
    i32 = torch.int32
    return dict(item_e=item_e.to(i32).view(W, 1), item_src=item_src.to(i32), n_items=n_items.to(i32),
                slot_dst=slot_dst.view(W, Tb).to(i32), gidx=gidx.to(i32), w_own=w_own, overflow=overflow,
                slot_w=slot_w)


# ep_tables_dev's n_iter is [1, NI_W] (the kernel reads entry (0, 0)): a [1, 1] int32 computed inside a compiled region
# and consumed only by the NKI kernel is read wrong on device (garbage trip count -> hang / DGE out-of-bound, j114;
# j134 / j138: [1, 128], [34, 1] or a region-input n_iter all work, [1, 1] hangs)
NI_W = 128


def ep_tables_dev(ids: torch.Tensor, w: torch.Tensor, local_experts: torch.Tensor, RC: int) -> dict:
    """Device-friendly `ep_tables` for the allrows EP / expert-TP decode kernel (j90: the sort / scatter / int64
    version does not compile in a Neuron region). Only compares, cumsums, products and sums in fp32 (all values are
    small integers, exact in fp32), int32 outputs; the inverse maps are one-hot reductions ([RC, T, E_L] elements,
    fine for decode sizes). Same outputs as `ep_tables` for the fields the allrows kernel reads: item_e [E_L, 1],
    item_dst_tok [E_L, T], n_iter [1, NI_W] (value repeated; see NI_W), row_tok / row_slot [RC, 1] int32, row_w [RC, 1] fp32; item_src is a dummy
    (the allrows kernel ignores it)."""
    dev = ids.device
    T, Kk = ids.shape
    E_L = local_experts.shape[0]
    f32 = torch.float32
    hit = (ids.unsqueeze(-1) == local_experts.view(1, 1, E_L).to(ids.dtype)).to(f32)   # [T, K, E_L]
    m = hit.sum(1)                                                                          # [T, E_L] 0/1
    wl = (w.float().unsqueeze(-1) * hit).sum(1)                                             # [T, E_L]
    cnt = m.sum(0)                                                                          # [E_L]
    act = (cnt > 0).to(f32)
    # item order: active slots first (stable): rank_e = #active before e (active) | n_act + #inactive before e
    n_act = act.sum()
    act_before = torch.cumsum(act, 0) - act
    ina_before = torch.cumsum(1 - act, 0) - (1 - act)
    rank = act * act_before + (1 - act) * (n_act + ina_before)                              # [E_L] position
    perm = (rank.view(1, E_L) == torch.arange(E_L, dtype=f32, device=dev).view(E_L, 1)).to(f32)         # perm[j, e]
    eidx = torch.arange(E_L, dtype=f32, device=dev)
    item_e = (perm * eidx.view(1, E_L)).sum(1)                                              # slot of item j
    cnt_o = perm @ cnt                                                                       # counts in item order
    off_o = torch.cumsum(cnt_o, 0) - cnt_o
    off_e = perm.t() @ off_o                                                                 # offset of slot e
    posn = torch.cumsum(m, 0) - m                                                            # [T, E_L]
    r = m * (off_e.view(1, E_L) + posn) + (1 - m) * RC                                       # compact row of (t, e)
    dst_tok = perm @ r.t()                                                                   # [E_L, T] item order
    rr = torch.arange(RC, dtype=f32, device=dev).view(RC, 1, 1)
    oh = (r.unsqueeze(0) == rr).to(f32) * m.unsqueeze(0)                                    # [RC, T, E_L]
    occ = oh.sum((1, 2))
    tokv = torch.arange(T, dtype=f32, device=dev).view(1, T, 1)
    row_tok = (oh * tokv).sum((1, 2)) + (1 - occ) * T
    row_w = (oh * wl.unsqueeze(0)).sum((1, 2))
    row_slot = (oh * eidx.view(1, 1, E_L)).sum((1, 2))
    i32 = torch.int32
    item_e1 = torch.cat([item_e, item_e.new_zeros(1)])  # W+1 rows: the kernel's prefetch reads entry n
    return dict(item_e=item_e1.to(i32).view(E_L + 1, 1), item_src=torch.zeros(E_L, T, dtype=i32, device=ids.device),
                item_dst_tok=dst_tok.to(i32), n_iter=n_act.to(i32).view(1, 1).repeat(1, NI_W), row_tok=row_tok.to(i32).view(RC, 1),
                row_w=row_w.view(RC, 1), row_slot=row_slot.to(i32).view(RC, 1))
