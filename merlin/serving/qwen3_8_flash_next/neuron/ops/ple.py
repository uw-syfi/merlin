"""Flash-Next PLE n-gram embedding block on Trainium (layer index 1; see ops/ple.md).

Mirrors `flashnext/reference/ops/ple.py` plus the `ple_block` wiring of `flashnext/reference/model.py`:

    ids     = ple_ngram_ids(tokens, context)            [B, T, 16] int32 table rows (8 bigram, 8 trigram heads)
    emb     = ple_gather(ids, local table rows)          [B, T, 16*160] partial  -> caller: all-reduce (sum)
    key, v  = ple_project(emb)                           [B, T, HC*H], [B, T, H]
    gated, conv_in = ple_gate(key, v, streams)           per-stream sigmoid gate, GemmaNorm(gated)
    conv, state    = ple_short_conv(conv_in, state)      dilated (3) depthwise causal conv k=4 + SiLU
    streams'       = ple_residual(streams, gated, conv)  streams + bf16(gated + conv)

Shapes are batched: tokens [B, T] (prefill B=1, decode T=1), streams [B, T, HC*H].

N-gram hash without int64. On this runtime int64 is lowered to int32 by neuronx-cc
(StableHLOLegalizeInt64ToInt32): an int64 tensor product silently wraps to 32 bits and a 64-bit constant fails
with NCC_ESFH001 (logs/ple/probe_int.log). The reference hash is `XOR_i tok[t-i]*m[i]` in int64 (no overflow:
tok < 2^18, m < 2^45) then `% size_h + offset_h`. `ple_ngram_ids` computes it exactly in int32:
  * each product tok*m is built as 15-bit limbs (tok = 2 limbs, m = 3 limbs precomputed on the host,
    column sums < 2^31) with carry propagation -> 5 limbs (75 bits);
  * XOR is limb-wise;
  * the 75-bit value mod p (p < 2^25) is a Horner loop over 5-bit digits: r = (r*32 + d) % p (< 2^30).
int32 multiply / xor / and / shift / remainder are exact on device (probe_int.log).
EOS rule without cummax: predecessor s of token t is replaced by EOS iff an EOS occurs in tok[t-s .. t-1]
(equivalent to the reference's "at or before the last EOS before t").

PLE table residency. The table is 320,001,536 x 160 BF16 (102.4 GB, 128 checkpoint shards of 2,500,012 rows); one
logical core can allocate 22 GiB (logs/ple/probe_alloc.log), a chip 96 GB. It is vocab-(row-)parallel: rank r of
`size` holds checkpoint shards [r*128/size, (r+1)*128/size) = a contiguous row range [row_start, row_start+R).
`ple_gather` returns the masked local rows (zeros for ids owned by other ranks); the caller sums over ranks with an
all-reduce of [B, T, 2560] BF16 (exact: exactly one rank contributes each row). tp=16: 6.4 GB per rank;
tp=8: 12.8 GB; tp<=4 does not fit a logical core. key/value projections and the rest are replicated.
A host-resident table cannot be read from a compiled region (see ops/ple.md: device mismatch at trace,
pin_memory unsupported for the neuron device).

Implementations: every op has a "torch" impl only (integer hashing, gather and small elementwise math; no nkilib
kernel covers them).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

HC = 4
HIDDEN = 2560
PLE_DIM = 160
EPS = 1e-6
LIMB = 15
LIMB_MASK = (1 << LIMB) - 1
N_MULT_LIMBS = 3  # multipliers < 2^45
N_PROD_LIMBS = 5
DIGIT = 5


# --------------------------------------------------------------------------------------------- sharding
def mult_limbs(multipliers: torch.Tensor) -> torch.Tensor:
    """int64 multipliers [n] -> int32 [n, 3] 15-bit limbs (little endian)."""
    m = [int(v) for v in multipliers.reshape(-1).tolist()]
    for v in m:
        assert 0 <= v < 1 << (LIMB * N_MULT_LIMBS), v
    return torch.tensor([[(v >> (LIMB * j)) & LIMB_MASK for j in range(N_MULT_LIMBS)] for v in m], dtype=torch.int32)


def table_rows(table, rank: int, size: int) -> tuple[int, int]:
    """(row_start, rows) of rank's slice of a ShardedRowTable (whole checkpoint shards per rank)."""
    n = len(table.shards)
    assert n % size == 0, f"{n} shards not divisible by {size}"
    per = n // size
    start = rank * per * table.shard_size
    rows = sum(s.shape[0] for s in table.shards[rank * per : (rank + 1) * per])
    return start, rows


def load_table_slice(table, rank: int, size: int) -> torch.Tensor:
    """BF16 CPU tensor [rows, 160] with this rank's checkpoint shards (reads rows*320 bytes from disk)."""
    n = len(table.shards)
    per = n // size
    parts = table.shards[rank * per : (rank + 1) * per]
    rows = sum(p.shape[0] for p in parts)
    out = np.empty((rows, table.dim), dtype=np.uint16)
    o = 0
    for p in parts:
        out[o : o + p.shape[0]] = p
        o += p.shape[0]
    return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16)


def shard_ple_weights(weights: dict, rank: int = 0, size: int = 16, load_table: bool = True,
                      dtype=torch.bfloat16) -> dict:
    """Per-rank PLE weights from the reference layer weights (`load_layer_weights(...)["ple"]`).

    Split: the n-gram table by rows (whole checkpoint shards; size must divide 128 and, to fit a logical core,
    be >= 8). Everything else is replicated: key [HC*H, 2560], value [H, 2560], norms [HC*H], conv [HC*H, 4],
    hash constants (int32: mult_limbs [3, 3], sizes [16], offsets [16]).
    Collective for the caller: all-reduce (sum) of the `ple_gather` output over the `size` ranks.
    """
    t = weights["table"]
    row_start, rows = table_rows(t, rank, size)
    w = {k: weights[k].to(dtype).contiguous() for k in ("key", "value", "norm_key", "norm_query", "norm_conv", "conv")}
    w["mult_limbs"] = mult_limbs(weights["multipliers"])
    w["sizes"] = weights["sizes"].to(torch.int32)
    w["offsets"] = weights["offsets"].to(torch.int32)
    w["row_start"] = torch.tensor([row_start], dtype=torch.int32)
    w["rows"] = rows
    w["table"] = load_table_slice(t, rank, size) if load_table else None
    return w


def ple_tp_shard_factor(tp: int, hc: int = HC, enabled: bool = True) -> int:
    """Stream-sharding factor for PLE dense ops across a TP group: returns `tp` when enabled and `tp > 1` divides
    `hc` (e.g. TP4 -> 1 stream/rank, TP2 -> 2 streams/rank); else 1 (clean replicated fallback for tp=1 or tp=8)."""
    return int(tp) if enabled and tp > 1 and hc % tp == 0 else 1


def shard_ple_dense(weights: dict, tp_rank: int, tp: int, hc: int = HC, enabled: bool = True) -> dict:
    """Stream-shard PLE dense weights across TP ranks (`tp_rank` owns streams `[tp_rank * hc_l, (tp_rank + 1) * hc_l)`).

    Every per-stream weight (`key`, `norm_key`, `norm_query`, `norm_conv`, `conv`) is sliced along dim 0 by `1 / tp`;
    `value` (`[H, 2560]`) stays replicated so `ple_post` needs only ONE small intra-chip TP `all_gather` at the end.
    Table / hash entries (if present) are passed through unchanged. Returns a shallow copy untouched when disabled or
    when `tp` does not divide `hc` (e.g. tp=1 or tp=8).
    """
    f = ple_tp_shard_factor(tp, hc, enabled)
    if f == 1:
        return dict(weights)
    assert 0 <= tp_rank < f, (tp_rank, f)
    hc_l = hc // f
    H = weights["value"].shape[0]
    assert weights["key"].shape[0] == hc * H, (weights["key"].shape, hc, H)
    sl = slice(tp_rank * hc_l * H, (tp_rank + 1) * hc_l * H)
    out = dict(weights)
    for k in ("key", "norm_key", "norm_query", "norm_conv", "conv"):
        if k in out and isinstance(out[k], torch.Tensor):
            out[k] = out[k][sl].contiguous()
    return out


def ple_slice_streams(streams: torch.Tensor, tp_rank, tp: int) -> torch.Tensor:
    """Select this TP rank's contiguous stream slice from replicated `streams` [..., HC * H] -> [..., HC * H // tp].
    Accepts either a Python int or a [1] int64 device tensor `tp_rank` (so all TP ranks compile one identical NEFF)."""
    C = streams.shape[-1]
    assert C % tp == 0, (C, tp)
    c_loc = C // tp
    v = streams.reshape(*streams.shape[:-1], tp, c_loc)
    if isinstance(tp_rank, int):
        return v.select(-2, tp_rank).contiguous()
    return v.index_select(-2, tp_rank.reshape(-1)).squeeze(-2)


def ple_gather_streams(local: torch.Tensor, ag_tp: Callable, tp: int) -> torch.Tensor:
    """All-gather per-rank stream slices `local` [..., C_loc] over TP (dim 0) -> [..., tp * C_loc] in stream order.
    Materializes a fresh transposed buffer so the raw collective output is dead immediately (B05-safe)."""
    lead = local.shape[:-1]
    c_loc = local.shape[-1]
    flat = local.reshape(-1, c_loc).contiguous()
    N = flat.shape[0]
    ag = ag_tp(flat)  # [tp * N, c_loc] rank-major: (tp, N, c_loc)
    return ag.view(tp, N, c_loc).transpose(0, 1).contiguous().view(*lead, tp * c_loc)


def to_device(w: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


# --------------------------------------------------------------------------------------------- n-gram ids
def _product_limbs(tok, ml):
    """tok int32 [...] (< 2^18), ml int32 [3] -> 5 int32 limbs of tok*m (15 bits each)."""
    t0 = torch.bitwise_and(tok, LIMB_MASK)
    t1 = torch.bitwise_right_shift(tok, LIMB)
    m0, m1, m2 = ml[0], ml[1], ml[2]
    cols = [t0 * m0, t0 * m1 + t1 * m0, t0 * m2 + t1 * m1, t1 * m2]
    limbs = []
    carry = None
    for c in cols:
        if carry is not None:
            c = c + carry
        limbs.append(torch.bitwise_and(c, LIMB_MASK))
        carry = torch.bitwise_right_shift(c, LIMB)
    limbs.append(carry)
    return limbs


def ple_ngram_ids_torch(input_ids, ngram_context, mult_limbs, sizes, offsets, eos_token_id: int,
                        ngram_size: int = 3, heads_per_ngram: int = 8):
    """input_ids [B, T] int32, ngram_context [B, ngram_size-1] int32 (the previous tokens, EOS-padded at the
    sequence start), mult_limbs [ngram_size, 3] int32, sizes/offsets [(ngram_size-1)*heads] int32
    -> ids [B, T, (ngram_size-1)*heads] int32 (bigram heads first). Exact vs the int64 reference."""
    ctx = ngram_size - 1
    tokens = torch.cat([ngram_context.to(torch.int32), input_ids.to(torch.int32)], dim=-1)  # [B, ctx+T]
    T = input_ids.shape[-1]
    eos = torch.full_like(input_ids, eos_token_id, dtype=torch.int32)
    shifted = [tokens[..., ctx:]]
    clean = None  # True where no EOS in tok[t-s .. t-1]
    for s in range(1, ngram_size):
        prev = tokens[..., ctx - s : ctx - s + T]
        not_eos = prev != eos_token_id
        clean = not_eos if clean is None else (clean & not_eos)
        shifted.append(torch.where(clean, prev, eos))
    prods = [_product_limbs(shifted[i], mult_limbs[i]) for i in range(ngram_size)]
    blocks = []
    for n in range(2, ngram_size + 1):
        mixed = list(prods[0])
        for i in range(1, n):
            mixed = [torch.bitwise_xor(a, b) for a, b in zip(mixed, prods[i])]
        sl = slice((n - 2) * heads_per_ngram, (n - 1) * heads_per_ngram)
        p = sizes[sl]
        r = torch.zeros(*input_ids.shape, heads_per_ngram, dtype=torch.int32, device=input_ids.device)
        for k in reversed(range(N_PROD_LIMBS)):
            limb = mixed[k].unsqueeze(-1)
            for d in reversed(range(LIMB // DIGIT)):
                dig = torch.bitwise_and(torch.bitwise_right_shift(limb, DIGIT * d), (1 << DIGIT) - 1)
                r = torch.remainder(r * (1 << DIGIT) + dig, p)
        blocks.append(r + offsets[sl])
    return torch.cat(blocks, dim=-1)


# --------------------------------------------------------------------------------------------- gather
def ple_gather_torch(ids, table, row_start):
    """ids [..., heads] int32 global rows, table [R, D] BF16 = rows [row_start, row_start+R) (row_start int32 [1])
    -> [..., heads*D] with zeros for rows owned by other ranks. Caller: all-reduce (sum) over table ranks."""
    R = table.shape[0]
    loc = ids.to(torch.int32) - row_start
    ok = (loc >= 0) & (loc < R)
    idx = torch.where(ok, loc, torch.zeros_like(loc))
    rows = torch.index_select(table, 0, idx.reshape(-1)).view(*ids.shape, table.shape[-1])
    rows = torch.where(ok.unsqueeze(-1), rows, torch.zeros_like(rows))
    return rows.flatten(-2)


# --------------------------------------------------------------------------------------------- dense part
def _gnorm(x, w, eps, groups):
    xf = x.float()
    g = xf.unflatten(-1, (groups, xf.shape[-1] // groups))
    y = (g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)).flatten(-2)
    return (y * (1.0 + w.float())).to(x.dtype)


def ple_project_torch(emb, key_w, value_w):
    """emb [..., 2560] -> key [..., HC*H], value [..., H] (replicated weights)."""
    return F.linear(emb, key_w), F.linear(emb, value_w)


def ple_gate_torch(key, value, streams, norm_key_w, norm_query_w, norm_conv_w, eps: float = EPS, hc: int = HC):
    """Per-stream gate: d_s = <GN(key_s), GN(stream_s)>/sqrt(H); g = sigmoid(sign(d)sqrt(max(|d|,1e-6))).
    Returns gated [..., HC*H] (= g_s * value) and conv_in = GN_conv(gated)."""
    H = value.shape[-1]
    kn = _gnorm(key, norm_key_w, eps, hc).float().unflatten(-1, (hc, H))
    qn = _gnorm(streams, norm_query_w, eps, hc).float().unflatten(-1, (hc, H))
    d = (kn * qn).sum(-1, keepdim=True) / math.sqrt(H)
    g = torch.sigmoid(torch.sign(d) * d.abs().clamp_min(1e-6).sqrt())
    gated = (g * value.float().unsqueeze(-2)).flatten(-2).to(streams.dtype)
    return gated, _gnorm(gated, norm_conv_w, eps, hc)


def ple_short_conv_torch(x, weight, state, dilation: int = 3):
    """x [B, T, C]; weight [C, K]; state [B, (K-1)*dilation, C] token-major (oldest first; zeros at sequence start;
    the reference keeps it transposed, [C, L]). y[t] = silu(sum_k w[:, k] * x[t - (K-1-k)*dilation]).
    Returns (y [B, T, C], new state [B, L, C])."""
    C, K = weight.shape
    L = (K - 1) * dilation
    T = x.shape[-2]
    full = torch.cat([state.to(x.dtype), x], dim=-2)  # [B, L+T, C]
    wf = weight.float()
    y = wf[:, 0] * full[..., 0:T, :].float()
    for k in range(1, K):
        y = y + wf[:, k] * full[..., k * dilation : k * dilation + T, :].float()
    return F.silu(y).to(x.dtype), full[..., T:, :]


def ple_conv_windows_batched(conv_in_w, weight, pool, slot, n_valid, dilation: int = 3,
                             barrier: Callable[[torch.Tensor], torch.Tensor] | None = None):
    """Batched varlen-window dilated short conv + single pool gather/scatter (updates ``pool`` in place).

    ``conv_in_w`` [W, Tw, C], ``weight`` [C, K], ``pool`` [S, Ls, C] (slot 0 = scratch), ``slot`` / ``n_valid`` [W].
    Requires ``Tw >= Ls`` and the ``nki_wy`` window invariant (``Engine.prefill_windows``: any window continuing a
    live non-zero slot immediately follows a full ``Tw``-token window of it). Matches ``wy_post_window_inputs``'s
    ``cont`` / ``wr`` rule verbatim and avoids duplicate ``cat([state, conv_in])`` and ``W`` serial pool updates.
    Returns ``conv`` [W, Tw, C] in ``conv_in_w.dtype``.
    """
    W, Tw, C = conv_in_w.shape
    S, Ls, _ = pool.shape
    K = weight.shape[1]
    assert Ls == (K - 1) * dilation and Tw >= Ls, (Ls, K, dilation, Tw)
    dev = conv_in_w.device
    nvw = n_valid.reshape(-1).to(torch.int64).clamp(0, Tw)
    slw = slot.reshape(-1).to(torch.int64).clamp(0, S - 1)
    live = nvw > 0
    if W > 1:
        no = torch.zeros(1, dtype=torch.bool, device=dev)
        cont = live & torch.cat([no, live[:-1]]) & torch.cat([no, slw[1:] == slw[:-1]]) & (slw != 0)
        contn = torch.cat([cont[1:], no])
    else:
        cont = torch.zeros(W, dtype=torch.bool, device=dev)
        contn = cont
    wr = live & ~contn
    wslot = torch.where(wr, slw, torch.zeros_like(slw))

    cs_w = pool[slw].to(conv_in_w.dtype)  # [W, Ls, C]
    if W > 1:
        prev_tail = torch.cat([cs_w[:1], conv_in_w[:-1, Tw - Ls:].to(pool.dtype).to(conv_in_w.dtype)], dim=0)
        init_state = torch.where(cont[:, None, None], prev_tail, cs_w)
    else:
        init_state = cs_w

    full = torch.cat([init_state, conv_in_w], dim=1)  # [W, Ls + Tw, C]
    wf = weight.float()
    y = wf[:, 0] * full[:, 0:Tw, :].float()
    for k in range(1, K):
        y = y + wf[:, k] * full[:, k * dilation : k * dilation + Tw, :].float()
    conv = F.silu(y).to(conv_in_w.dtype)

    fl = Ls + Tw
    idx = (torch.arange(W, device=dev, dtype=torch.int64)[:, None] * fl
           + nvw[:, None]
           + torch.arange(Ls, device=dev, dtype=torch.int64)[None, :]).reshape(-1)
    new_state = full.reshape(W * fl, C).index_select(0, idx).view(W, Ls, C).to(pool.dtype)
    if barrier is not None:
        new_state = barrier(new_state)
    pool[wslot] = new_state
    return conv


def ple_residual_torch(streams, gated, conv):
    """streams + bf16(gated + conv) (fork nvidia/ops/ple.py:425-434 rounding)."""
    inner = (gated.float() + conv.float()).to(streams.dtype)
    return (streams.float() + inner.float()).to(streams.dtype)


# --------------------------------------------------------------------------------------------- fused groups
def ple_ids_gather_torch(input_ids, ngram_context, mult_limbs, sizes, offsets, table, row_start,
                         eos_token_id: int, ngram_size: int = 3, heads_per_ngram: int = 8):
    """Pre-collective region: ids + local gather -> (partial emb [B, T, 2560], ids)."""
    ids = ple_ngram_ids_torch(input_ids, ngram_context, mult_limbs, sizes, offsets, eos_token_id, ngram_size,
                              heads_per_ngram)
    return ple_gather_torch(ids, table, row_start), ids


def ple_post_torch(emb, streams, state, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w, conv_w,
                   eps: float = EPS, hc: int = HC, dilation: int = 3):
    """Post-collective region: projections, gate, conv, residual -> (streams', new conv state)."""
    key, value = ple_project_torch(emb.to(streams.dtype), key_w, value_w)
    gated, conv_in = ple_gate_torch(key, value, streams, norm_key_w, norm_query_w, norm_conv_w, eps, hc)
    conv, new_state = ple_short_conv_torch(conv_in, conv_w, state, dilation)
    return ple_residual_torch(streams, gated, conv), new_state


def ple_post_sharded_torch(emb, streams, state, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w, conv_w,
                           tp_rank, tp: int, ag_tp: Callable, eps: float = EPS, hc: int = HC, dilation: int = 3):
    """TP stream-sharded `ple_post_torch`: slices `streams` to this rank's `hc // tp` streams, runs the sharded
    projections / gate / short conv / residual, and reassembles `[..., hc * H]` via one TP `all_gather`."""
    assert hc % tp == 0 and tp > 1, (hc, tp)
    s_loc = ple_slice_streams(streams, tp_rank, tp)
    out_loc, new_state = ple_post_torch(emb, s_loc, state, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w,
                                        conv_w, eps=eps, hc=hc // tp, dilation=dilation)
    return ple_gather_streams(out_loc, ag_tp, tp), new_state


def ple_block_torch(input_ids, ngram_context, streams, state, w: dict, eos_token_id: int, eps: float = EPS,
                    hc: int = HC, dilation: int = 3, ngram_size: int = 3, heads_per_ngram: int = 8):
    """Whole block in one region with this rank's table slice and NO collective (exact when size == 1, or as the
    per-rank cost model of the two regions above with the all-reduce removed)."""
    emb, _ = ple_ids_gather_torch(input_ids, ngram_context, w["mult_limbs"], w["sizes"], w["offsets"], w["table"],
                                  w["row_start"], eos_token_id, ngram_size, heads_per_ngram)
    return ple_post_torch(emb, streams, state, w["key"], w["value"], w["norm_key"], w["norm_query"],
                          w["norm_conv"], w["conv"], eps, hc, dilation)


def next_ngram_context(ngram_context, input_ids):
    """New context = last ngram_size-1 tokens of cat(context, ids) (host or device, [B, ctx])."""
    ctx = ngram_context.shape[-1]
    return torch.cat([ngram_context, input_ids.to(ngram_context.dtype)], dim=-1)[..., -ctx:]


IMPLS: dict[str, dict[str, Callable]] = {
    "ple_ngram_ids": {"torch": ple_ngram_ids_torch},
    "ple_gather": {"torch": ple_gather_torch},
    "ple_project": {"torch": ple_project_torch},
    "ple_gate": {"torch": ple_gate_torch},
    "ple_short_conv": {"torch": ple_short_conv_torch},
    "ple_residual": {"torch": ple_residual_torch},
    "ple_ids_gather": {"torch": ple_ids_gather_torch},
    "ple_post": {"torch": ple_post_torch},
    "ple_block": {"torch": ple_block_torch},
}
