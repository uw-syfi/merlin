"""Tensor-parallel Qwen3.8-27B engine: sharded weights, resident state, compiled graphs.

One process per logical NeuronCore.  Each layer group (3 Gated-DeltaNet layers + 1
full-attention layer, each followed by an MLP) is one compiled graph, called 16 times
per step with that group's weight and state tensors as arguments, so the whole model
compiles to a handful of NEFFs:

  embed_{B,C}            token ids -> hidden (vocab-sharded table + all_reduce)
  group_decode[bucket]   B-slot single-token step, attention over a context bucket
  group_prefill          one sequence, C-token chunk, carries GDN/conv state, writes KV
  head_decode            final norm + vocab-sharded LM head + distributed greedy argmax
  head_prefill           same over C rows, plus log-softmax scoring of given targets

KV caches, GDN recurrent state (FP32) and conv state are preallocated per slot.  KV and
conv state are updated in place inside the graphs; the GDN SSM state is (by default,
QWEN_GDN_STATE=functional) returned as a graph output and rebound by the Engine.  All rank-specific values (vocab offset) are
tensor inputs so every rank lowers identical HLO and shares the NEFF cache.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import partial

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
import torch.nn.functional as F
from safetensors import safe_open

from . import layers as L

# GDN decode recurrence: "nkired" (single-pass kernel bit-identical to "red", in-place state;
# default), "nki" (single-pass kernel with a different rounding; opt-in A/B arm) or a
# layers.gdn_recurrent_step form ("red", "mm", "ref"); see GDN_STATE for where its new state goes.
GDN_STEP = L.GDN_STEP_MODE
GDN_STEP_INPLACE = ("nki", "nkired")  # kernel steps: update ssm_state in place, return no new state
if GDN_STEP in GDN_STEP_INPLACE:
    from .nki_gdn import gdn_decode_nkired, gdn_recurrent_step_nki

# Where the new GDN SSM state goes (decode "red"/"mm"/"ref" steps and the prefill slot write):
#   functional : the graph returns the new state as an output and the Engine rebinds its state
#                reference to it (double buffer; no ssm_state.copy_ input mutation, which the
#                neuron backend lowers as an extra output + write-back pass over the FP32 state)
#   copy       : ssm_state.copy_(new_state) inside the graph (previous default; A/B arm)
# The nki/nkired decode steps always update the state in place (their kernels mutate the input).
GDN_STATE = os.environ.get("QWEN_GDN_STATE", "functional")
assert GDN_STATE in ("functional", "copy"), GDN_STATE
GDN_STATE_FUNCTIONAL_DECODE = GDN_STATE == "functional" and GDN_STEP not in GDN_STEP_INPLACE

# Decode full-attention core: "nki" (default; qwen_trn/nki_attn.py kernel streaming each slot's K/V
# rows once, KV caches laid out [B+1, ctx, hd] with slot B the trash slot) or "xla" (previous form:
# flat [B*ctx+1, hd] caches, compiler-lowered QK/softmax/PV that re-lays the cache out every step;
# A/B arm).  Both are bit-identical (evidence/h8/timings.md); the layout follows the mode, and
# prefill writes and reads whichever layout is allocated.
ATTN_DECODE = os.environ.get("QWEN_ATTN_DECODE", "nki")
assert ATTN_DECODE in ("nki", "xla"), ATTN_DECODE
KV_3D = ATTN_DECODE == "nki"
if KV_3D:
    from .nki_attn import attn_decode_nki
    from . import nki_attn

BF16 = torch.bfloat16
F32 = torch.float32
# h21: decode layer groups per compiled decode graph (1 = one group_decode call per group, the base;
# K>1 runs K consecutive groups' unchanged group_decode bodies, in order, inside one graph per bucket).
DECODE_GPG = int(os.environ.get("QWEN_DECODE_GPG", "1"))
# Debug only: dump per-group prefill residuals to this directory (off by default; when unset
# Engine.prefill does no extra work and no host syncs).
DUMP_DIR = os.environ.get("QWEN_DUMP_GROUPS", "")


@dataclass
class Cfg:
    hidden: int = 5120
    inter: int = 17408
    vocab: int = 248320
    n_layers: int = 64
    gdn_nk: int = 16
    gdn_nv: int = 48
    att_nq: int = 24
    att_nkv: int = 4
    rope_theta: float = 1e7
    # serving geometry
    slots: int = 64  # decode batch width B
    chunk: int = 512  # prefill chunk C
    ctx: int = 4608  # max context per slot (KV rows)
    # decode attention extents (smallest bucket > max position is used); finer steps
    # where 1k-in/1k-out decode lives, coarse above
    buckets: tuple = (512, 1024, 1280, 1536, 1792, 2048, 3072, 4608)
    # prefill attention extents, chosen as the smallest >= p0 + chunk
    prefill_buckets: tuple = (512, 1024, 2048, 4608)

    @classmethod
    def from_model(cls, path: str, **kw) -> "Cfg":
        tc = json.load(open(os.path.join(path, "config.json")))["text_config"]
        c = cls(
            hidden=tc["hidden_size"],
            inter=tc["intermediate_size"],
            vocab=tc["vocab_size"],
            n_layers=tc["num_hidden_layers"],
            gdn_nk=tc["linear_num_key_heads"],
            gdn_nv=tc["linear_num_value_heads"],
            att_nq=tc["num_attention_heads"],
            att_nkv=tc["num_key_value_heads"],
            rope_theta=tc["rope_parameters"]["rope_theta"],
            **kw,
        )
        assert tc["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * (c.n_layers // 4)
        if os.environ.get("QWEN_DEBUG_LAYERS"):  # debug only: truncated (wrong-output) model
            c.n_layers = int(os.environ["QWEN_DEBUG_LAYERS"])
        assert tc["head_dim"] == L.ATT_HD and tc["linear_key_head_dim"] == L.GDN_DK
        return c


# ============================================================================ graphs
# Pure functions of tensors; per-rank sizes come from tensor shapes.


def _all_reduce(x, group):
    """Sum row-parallel partials in FP32 and round once (TP adds no extra BF16 roundings)."""
    return fc.all_reduce(x.float(), "sum", group).to(x.dtype)


# h24: decode row-parallel output form.  Each row-parallel dot (GDN out_proj, attention o_proj, MLP
# down) is followed by an FP32 all-reduce; the split arms cut that dot into DECODE_PARTS output-column
# blocks, each all-reduced on its own (block i's AR can overlap block i+1's matmul), then concatenated.
# Each block's AR sums the same partials as before (no contraction-dim split), but the compiler may
# tile the PSUM chains differently, so only "base" is bit-identical to the previous decode graphs:
#   base    : one dot + one AR per row-parallel projection (the previous form; same graphs/NEFFs)
#   arsplit : all three (out_proj, o_proj, MLP down) split
#   mlp     : only the MLP down split
#   proj    : only GDN out_proj and attention o_proj split
DECODE_OPT = os.environ.get("QWEN_DECODE_OPT", "base")
assert DECODE_OPT in ("base", "arsplit", "mlp", "proj"), DECODE_OPT
DECODE_PARTS = int(os.environ.get("QWEN_DECODE_PARTS", "2"))
assert DECODE_PARTS in (2, 4), DECODE_PARTS
_DEC_SPLIT_MLP = DECODE_OPT in ("arsplit", "mlp")
_DEC_SPLIT_PROJ = DECODE_OPT in ("arsplit", "proj")


def _rowpar_ar_decode(h, w, group, parts):
    """all_reduce(h @ w) with w split into ``parts`` output-column blocks, each all-reduced alone."""
    n = w.shape[-1]
    assert n % parts == 0, (n, parts)
    nb = n // parts
    return torch.cat([_all_reduce(h @ w[:, i * nb : (i + 1) * nb], group) for i in range(parts)], dim=-1)


def _proj_ar_decode(h, w, group):
    if _DEC_SPLIT_PROJ:
        return _rowpar_ar_decode(h, w, group, DECODE_PARTS)
    return _all_reduce(h @ w, group)


def _mlp_ar_decode(x, w_gu, w_down, group):
    if not _DEC_SPLIT_MLP:
        return _all_reduce(L.mlp(x, w_gu, w_down), group)
    gu = x @ w_gu
    inter = gu.shape[-1] // 2
    hh = F.silu(gu[..., :inter]) * gu[..., inter:]
    return _rowpar_ar_decode(hh, w_down, group, DECODE_PARTS)


def _gdn_decode(x, w, conv_state, ssm_state, active, group):
    """Returns (x, new ssm state or None); None when the state was updated in place."""
    ln1, w_in, conv_w, a_neg, dt_bias, norm_w, w_out, ln2, w_gu, w_down = w
    nv = a_neg.shape[0]
    nk = (conv_w.shape[1] - nv * L.GDN_DV) // (2 * L.GDN_DK)
    b_ = x.shape[0]
    h = L.rmsnorm(x, ln1)
    proj = h @ w_in
    qkv, z, b, a = L.gdn_split(proj, nk, nv)
    win = torch.cat([conv_state, qkv[:, None, :]], dim=1)  # [B, 4, conv_dim]
    acc = win[:, 0].float() * conv_w[0].float()
    for j in range(1, conv_w.shape[0]):
        acc = acc + win[:, j].float() * conv_w[j].float()
    conv_out = F.silu(acc.to(x.dtype))
    # The conv shift keeps its select: a bare conv_state.copy_(win[:, 1:]) is lowered by the
    # neuron backend as an in-place shift that the conv above then reads (wrong output;
    # tests/test_gdn_state_device.py).  It is 3 rows per slot, so the select costs ~nothing.
    conv_state.copy_(torch.where(active[:, None, None], win[:, 1:], conv_state))
    # The 4.5 GiB FP32 ssm state is written unmasked: inactive slots evolve (bounded) garbage
    # that is never read, because a slot's first prefill chunk (keep=0) discards its state.
    new_state = None
    if GDN_STEP == "nkired":  # l2norm + recurrence kernel, bit-identical to red; ssm_state read/written once, in place
        o, rstd = gdn_decode_nkired(conv_out, b, a, a_neg, dt_bias, nk, nv, ssm_state)
        o = L.gated_rmsnorm_rstd(o.to(x.dtype), rstd, z.reshape(b_, nv, L.GDN_DV), norm_w)
    elif GDN_STEP == "nki":  # single-pass kernel (different rounding): reads and writes ssm_state once, in place
        q, k, v, g, beta = L.gdn_qkvgb(conv_out, b, a, a_neg, dt_bias, nk, nv)
        o, _ = gdn_recurrent_step_nki(q, k, v, g, beta, ssm_state)
    else:
        q, k, v, g, beta = L.gdn_qkvgb(conv_out, b, a, a_neg, dt_bias, nk, nv)
        o, new_state = L.gdn_recurrent_step(q, k, v, g, beta, ssm_state)
        if not GDN_STATE_FUNCTIONAL_DECODE:
            ssm_state.copy_(new_state)
            new_state = None
    if GDN_STEP != "nkired":
        o = L.gated_rmsnorm(o.to(x.dtype), z.reshape(b_, nv, L.GDN_DV), norm_w)
    x = x + _proj_ar_decode(o.reshape(b_, nv * L.GDN_DV), w_out, group)
    x = x + _mlp_ar_decode(L.rmsnorm(x, ln2), w_gu, w_down, group)
    return x, new_state


def _attn_decode(x, w, k_cache, v_cache, pos, widx, cos, sin, ctx, bucket, group):
    ln1, w_qkv, qn, kn, w_o, ln2, w_gu, w_down = w
    hd = L.ATT_HD
    b_ = x.shape[0]
    nq = (w_qkv.shape[1] - 2 * hd) // (2 * hd)
    h = L.rmsnorm(x, ln1)
    proj = h @ w_qkv
    q = proj[:, : nq * hd].reshape(b_, nq, hd)
    gate = proj[:, nq * hd : 2 * nq * hd]
    k = proj[:, 2 * nq * hd : 2 * nq * hd + hd].reshape(b_, 1, hd)
    v = proj[:, 2 * nq * hd + hd :]
    q = L.apply_rope(L.rmsnorm(q, qn), cos[:, None, :], sin[:, None, :])
    k = L.apply_rope(L.rmsnorm(k, kn), cos[:, None, :], sin[:, None, :])
    if KV_3D:
        # [B+1, ctx, hd] caches: (slot, pos) index_put_ (a cheap row scatter; widx = slot*ctx + pos,
        # or the trash row B*ctx = slot B, pos 0), then the kernel reads each slot's rows once
        sl, ps = widx // ctx, widx % ctx
        k_cache[sl, ps] = k.reshape(b_, hd)
        v_cache[sl, ps] = v
        o = attn_decode_nki(q, k_cache, v_cache, pos, bucket)
    else:
        k_cache.index_copy_(0, widx, k.reshape(b_, hd))
        v_cache.index_copy_(0, widx, v)
        kk = k_cache[: b_ * ctx].view(b_, ctx, hd)[:, :bucket]
        vv = v_cache[: b_ * ctx].view(b_, ctx, hd)[:, :bucket]
        # reference eager attention: BF16 QK^T and scale, FP32 mask/softmax, BF16 PV
        scores = (q @ kk.transpose(1, 2)) * (hd**-0.5)  # [B, nq, bucket] bf16
        kpos = torch.arange(bucket, device=x.device, dtype=pos.dtype)
        valid = kpos[None, None, :] <= pos[:, None, None]
        scores = scores.float().masked_fill(~valid, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(x.dtype)
        o = (probs @ vv).reshape(b_, nq * hd)
    o = o * torch.sigmoid(gate)
    x = x + _proj_ar_decode(o, w_o, group)
    x = x + _mlp_ar_decode(L.rmsnorm(x, ln2), w_gu, w_down, group)
    return x


def group_decode(x, pos, active, widx, rope, gw, gs, *, ctx, bucket, group):
    """One 4-layer group for the B-slot decode step.  gw: 4 weight tuples; gs: state tensors.

    Returns (x, new_ssm): new_ssm holds the 3 new GDN SSM states (functional state mode; the
    caller rebinds gs[1], gs[3], gs[5] to them) or is empty (states updated in place)."""
    cs = rope.index_select(0, pos)
    cos, sin = cs[:, 0], cs[:, 1]
    new_ssm = []
    for i in range(3):
        x, ns = _gdn_decode(x, gw[i], gs[2 * i], gs[2 * i + 1], active, group)
        if ns is not None:
            new_ssm.append(ns)
    x = _attn_decode(x, gw[3], gs[6], gs[7], pos, widx, cos, sin, ctx, bucket, group)
    return x, tuple(new_ssm)


def group_decode_multi(x, pos, active, widx, rope, gws, gss, *, ctx, bucket, group):
    """h21: K consecutive groups in one graph: the same group_decode body per group, in order
    (same all-reduces and kernels; no new fusion or dtype change).  Returns (x, per-group new_ssm)."""
    news = []
    for gw, gs in zip(gws, gss):
        x, ns = group_decode(x, pos, active, widx, rope, gw, gs, ctx=ctx, bucket=bucket, group=group)
        news.append(ns)
    return x, tuple(news)


# Per-slot state access in the prefill graph.  ``index_copy_`` into the [B, ...] state lowers
# to a GpSimd indirect-DMA scatter (~13 ms per layer for the 4.5 MB FP32 slot); "where"
# rewrites all slots through a dense one-hot select instead (other slots bit-identical).
GDN_SLOT_WRITE = os.environ.get("QWEN_GDN_SLOT_WRITE", "where")  # where | flat | index
GDN_SLOT_READ = os.environ.get("QWEN_GDN_SLOT_READ", "index")  # index | where


# Prefill per-slot state I/O (h16; both arms are bit-identical, evidence/h16/timings.md):
#   QWEN_PREFILL_SLOT  eager : the graph reads the slot (index_select) and returns the slot's new conv
#                              rows and SSM state; Engine.prefill writes that one slot in place with an
#                              eager view copy (state[slot].copy_, a ~0.06 ms DMA, no per-slot graphs)
#                      graph : the base path, _slot_write over all slots inside the graph (A/B arm)
#   QWEN_PREFILL_CONV (layers.PREFILL_CONV) cast1 | base
# A head-major GDN layout ([nv, t, d] from the split on) was tried and dropped: the compiled chunk
# rule then tiles its matmuls differently and its output is no longer bit-identical.
PREFILL_SLOT = os.environ.get("QWEN_PREFILL_SLOT", "eager")
assert PREFILL_SLOT in ("eager", "graph"), PREFILL_SLOT


# Prefill MLP / row-parallel output form (h18 arms, h22 combined arm; A/B in tests/bench_prefill_h18.py).
# Every arm keeps each element's mathematical K sum and the single FP32 all-reduce rounding, but the
# compiler then reschedules the projection's PSUM chains, so only "base" is bit-identical to the
# previous code; the others change the MLP output at BF16 rounding level (evidence/h18, evidence/h22):
#   base           : one [t, 2*inter] gate|up dot, silu*up, one down dot (the previous form)
#   gusplit        : the gate and up halves as two dots over column slices of w_gu
#   arsplit        : base gate|up; the down dot and its FP32 all-reduce split into two output-column
#                    halves (block 0's AR can overlap block 1's matmul)
#   gusplit+arsplit: both in the same MLP
# Decode graphs use DECODE_OPT instead.
PREFILL_OPT = os.environ.get("QWEN_PREFILL_OPT", "gusplit+arsplit")
assert PREFILL_OPT in ("base", "gusplit", "arsplit", "gusplit+arsplit"), PREFILL_OPT


# Prefill weight projections (h19, h30): "xla" (compiler-lowered ``x @ W``) or "nki" (default;
# qwen_trn/nki_gemm.py prefill_mm: x resident in SBUF, weights streamed once in stored [K, N] blocks,
# K accumulated in FP32 PSUM, one BF16 rounding).  QWEN_PREFILL_MM_OPS names the routed projections:
# in (GDN in_proj; the default), down (MLP down; each arsplit half reads its column block of w_down in
# place), gu (MLP gate/up; each gusplit half likewise), out, qkv, o.  Shapes the kernel cannot take
# (T % 128, K % 128, odd N) fall back to XLA.  With "xla" every expression below is the previous
# one, so the prefill graphs are unchanged; decode graphs never call this.  h30 (evidence/h30):
# nki:in is ~0.24-0.33 ms/group faster than xla and passes the full accuracy gate; in,down and
# gu,in,down gain < 0.12 ms/group and down alone is slower.
PREFILL_MM = os.environ.get("QWEN_PREFILL_MM", "nki")
assert PREFILL_MM in ("xla", "nki"), PREFILL_MM
PREFILL_MM_OPS = (frozenset(o for o in os.environ.get("QWEN_PREFILL_MM_OPS", "in").split(",") if o)
                  if PREFILL_MM == "nki" else frozenset())
assert PREFILL_MM_OPS <= {"gu", "down", "in", "out", "qkv", "o"}, PREFILL_MM_OPS
if PREFILL_MM_OPS:
    from .nki_gemm import prefill_mm as _nki_prefill_mm


def _pmm(x, w, op, n0=0, n=None):
    """Prefill projection ``x @ w[:, n0:n0+n]`` (x [t, K], w [K, N]) routed per PREFILL_MM_OPS."""
    full = n0 == 0 and n is None
    nn = w.shape[1] - n0 if n is None else n
    if op in PREFILL_MM_OPS and x.shape[0] % 128 == 0 and w.shape[0] % 128 == 0 and nn % 2 == 0:
        return _nki_prefill_mm(x, w) if full else _nki_prefill_mm(x, w, n0, nn)
    return x @ w if full else x @ w[:, n0 : n0 + nn]


def _mlp_ar_prefill(x, w_gu, w_down, group):
    """All-reduced MLP output (BF16) for a prefill chunk (see PREFILL_OPT, PREFILL_MM)."""
    if PREFILL_OPT == "base" and not PREFILL_MM_OPS:
        return _all_reduce(L.mlp(x, w_gu, w_down), group)
    inter = w_gu.shape[-1] // 2
    if "gusplit" in PREFILL_OPT:
        if "gu" in PREFILL_MM_OPS:
            hh = F.silu(_pmm(x, w_gu, "gu", 0, inter)) * _pmm(x, w_gu, "gu", inter, inter)
        else:
            hh = F.silu(x @ w_gu[:, :inter]) * (x @ w_gu[:, inter:])
    else:
        gu = _pmm(x, w_gu, "gu")
        hh = F.silu(gu[..., :inter]) * gu[..., inter:]
    if "arsplit" not in PREFILL_OPT:
        return _all_reduce(_pmm(hh, w_down, "down"), group)
    n2 = w_down.shape[-1] // 2
    if "down" in PREFILL_MM_OPS:
        return torch.cat([_all_reduce(_pmm(hh, w_down, "down", 0, n2), group),
                          _all_reduce(_pmm(hh, w_down, "down", n2, n2), group)], dim=-1)
    return torch.cat([_all_reduce(hh @ w_down[:, :n2], group), _all_reduce(hh @ w_down[:, n2:], group)], dim=-1)


def _slot_read(state, slot, onehot):
    if GDN_SLOT_READ == "where":
        oh = onehot.reshape(-1, *([1] * (state.dim() - 1)))
        return torch.where(oh, state, torch.zeros_like(state)).sum(0)
    return state.index_select(0, slot)[0]


def _slot_write(state, slot, onehot, val, functional=False):
    """Write ``val`` into ``state[slot]``; with functional=True ("where" only) return the whole
    new state tensor instead of mutating ``state`` (other slots bit-identical either way)."""
    if functional and GDN_SLOT_WRITE == "where":
        oh = onehot.reshape(-1, *([1] * (state.dim() - 1)))
        return torch.where(oh, val[None], state)
    if GDN_SLOT_WRITE == "where":
        oh = onehot.reshape(-1, *([1] * (state.dim() - 1)))
        state.copy_(torch.where(oh, val[None], state))
    elif GDN_SLOT_WRITE == "flat":
        state.view(state.shape[0], -1).index_copy_(0, slot, val.reshape(1, -1))
    else:
        state.index_copy_(0, slot, val[None])
    return None


def _gdn_prefill(x, w, conv_state, ssm_state, slot, keep, valid, last3, group):
    """Returns (x, new ssm state or None); None when the state was written in place."""
    ln1, w_in, conv_w, a_neg, dt_bias, norm_w, w_out, ln2, w_gu, w_down = w
    nv = a_neg.shape[0]
    nk = (conv_w.shape[1] - nv * L.GDN_DV) // (2 * L.GDN_DK)
    t = x.shape[0]
    h = L.rmsnorm(x, ln1)
    proj = _pmm(h, w_in, "in")
    qkv, z, b, a = L.gdn_split(proj, nk, nv)
    # keep=0 on a slot's first chunk: select (not multiply) so stale idle-slot state,
    # which decode evolves unmasked, can never leak in even if it were non-finite
    fresh = keep <= 0
    onehot = torch.arange(conv_state.shape[0], device=x.device, dtype=slot.dtype) == slot
    cs = _slot_read(conv_state, slot, onehot)
    cs = torch.where(fresh, torch.zeros_like(cs), cs)  # [3, conv_dim]
    win = torch.cat([cs, qkv], dim=0)  # [t + 3, conv_dim]
    conv_out = L.conv_apply(win, conv_w, t)
    conv_rows = win.index_select(0, last3)
    if PREFILL_SLOT == "graph":
        _slot_write(conv_state, slot, onehot, conv_rows)
    s0 = _slot_read(ssm_state, slot, onehot)
    s0 = torch.where(fresh, torch.zeros_like(s0), s0)
    q, k, v, g, beta = L.gdn_qkvgb(conv_out, b, a, a_neg, dt_bias, nk, nv)
    vf = valid.to(F32)[:, None]
    g = g * vf
    beta = beta * vf
    o, st = L.gdn_chunk_rule(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), g.T, beta.T, s0
    )
    o = o.transpose(0, 1).to(x.dtype)  # [t, nv, dv]
    o = L.gated_rmsnorm(o, z.reshape(t, nv, L.GDN_DV), norm_w)
    if PREFILL_SLOT == "eager":
        new_state = (conv_rows, st)  # the caller writes this slot only
    else:
        new_state = _slot_write(ssm_state, slot, onehot, st, functional=GDN_STATE == "functional")
    x = x + _all_reduce(_pmm(o.reshape(t, nv * L.GDN_DV), w_out, "out"), group)
    x = x + _mlp_ar_prefill(L.rmsnorm(x, ln2), w_gu, w_down, group)
    return x, new_state


def _attn_prefill(x, w, k_cache, v_cache, pos, widx, slot, cos, sin, ctx, kv_len, nslots, group):
    ln1, w_qkv, qn, kn, w_o, ln2, w_gu, w_down = w
    hd = L.ATT_HD
    t = x.shape[0]
    nq = (w_qkv.shape[1] - 2 * hd) // (2 * hd)
    h = L.rmsnorm(x, ln1)
    proj = _pmm(h, w_qkv, "qkv")
    q = proj[:, : nq * hd].reshape(t, nq, hd)
    gate = proj[:, nq * hd : 2 * nq * hd]
    k = proj[:, 2 * nq * hd : 2 * nq * hd + hd].reshape(t, 1, hd)
    v = proj[:, 2 * nq * hd + hd :]
    q = L.apply_rope(L.rmsnorm(q, qn), cos[:, None, :], sin[:, None, :])
    k = L.apply_rope(L.rmsnorm(k, kn), cos[:, None, :], sin[:, None, :])
    # attend over the first kv_len rows of this slot (static bucket >= p0 + t)
    if KV_3D:
        sl, ps = widx // ctx, widx % ctx
        k_cache[sl, ps] = k.reshape(t, hd)
        v_cache[sl, ps] = v
        kk = k_cache.index_select(0, slot)[0, :kv_len]
        vv = v_cache.index_select(0, slot)[0, :kv_len]
    else:
        k_cache.index_copy_(0, widx, k.reshape(t, hd))
        v_cache.index_copy_(0, widx, v)
        kk = k_cache[: nslots * ctx].view(nslots, ctx, hd)[:, :kv_len].index_select(0, slot)[0]
        vv = v_cache[: nslots * ctx].view(nslots, ctx, hd)[:, :kv_len].index_select(0, slot)[0]
    qh = q.transpose(0, 1)  # [nq, t, hd]
    scores = (qh @ kk.T) * (hd**-0.5)  # [nq, t, kv_len] bf16
    kpos = torch.arange(kv_len, device=x.device, dtype=pos.dtype)
    valid = kpos[None, None, :] <= pos[None, :, None]
    scores = scores.float().masked_fill(~valid, float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(x.dtype)
    o = (probs @ vv).transpose(0, 1).reshape(t, nq * hd)
    o = o * torch.sigmoid(gate)
    x = x + _all_reduce(_pmm(o, w_o, "o"), group)
    x = x + _mlp_ar_prefill(L.rmsnorm(x, ln2), w_gu, w_down, group)
    return x


def group_prefill(x, pos, valid, widx, slot, keep, last3, rope, gw, gs, *, ctx, kv_len, nslots, group):
    """Returns (x, new_ssm): like group_decode, or with PREFILL_SLOT=eager the slot's 3 x (new conv
    rows [3, conv_dim], new SSM state [nv, dk, dv]) flattened, for the caller's per-slot write."""
    cs = rope.index_select(0, pos)
    cos, sin = cs[:, 0], cs[:, 1]
    new_ssm = []
    for i in range(3):
        x, ns = _gdn_prefill(x, gw[i], gs[2 * i], gs[2 * i + 1], slot, keep, valid, last3, group)
        if isinstance(ns, tuple):
            new_ssm.extend(ns)
        elif ns is not None:
            new_ssm.append(ns)
    x = _attn_prefill(x, gw[3], gs[6], gs[7], pos, widx, slot, cos, sin, ctx, kv_len, nslots, group)
    return x, tuple(new_ssm)


def embed(ids, table, voff, *, group):
    vs = table.shape[0]
    local = ids - voff
    ok = (local >= 0) & (local < vs)
    e = table.index_select(0, local.clamp(0, vs - 1)) * ok[:, None].to(table.dtype)
    return _all_reduce(e, group)


def embed_select(override, override_ids, prev_gid, table, voff, *, group):
    """Pipelined decode embed: each slot's input id is the host-given id where ``override`` is set
    (a slot's first decode step, or any step launched with nothing in flight), else the previous
    decode step's device argmax ``prev_gid`` (exact integer select; no host readback needed)."""
    ids = torch.where(override, override_ids, prev_gid.to(torch.int64))
    return embed(ids, table, voff, group=group)


def embed_select_adv(override, override_ids, prev_gid, pos, active, widx, table, voff, *, group):
    """h21 (QWEN_DECODE_RESIDENT=1): embed_select plus the next step's device-resident inputs for
    an unchanged slot set: pos + 1 and widx + 1 (= slot * ctx + pos + 1, the host formula) on
    active slots, unchanged (0 / trash row) on inactive ones.  Integer ops only; x is embed_select's."""
    x = embed_select(override, override_ids, prev_gid, table, voff, group=group)
    return x, pos + active.to(pos.dtype), widx + active.to(widx.dtype)


def _dist_logits_stats(x, norm_w, lm_w, voff, group):
    """Local logits stats gathered from all ranks: (max, argmax global id, log-sum-exp)."""
    h = L.rmsnorm(x, norm_w)
    logits = (h @ lm_w).float()  # bf16 logits (as the reference), compared in fp32
    vs = logits.shape[1]
    m = logits.max(dim=-1).values
    ar = torch.arange(vs, device=x.device, dtype=torch.int32)
    big = torch.full_like(ar, 1 << 30)
    # first index attaining the max (reference argmax tie-break)
    idx = torch.where(logits == m[:, None], ar[None, :], big[None, :]).min(dim=-1).values
    s = torch.exp(logits - m[:, None]).sum(-1)
    return logits, m, idx + voff.to(torch.int32), s


def _combine(stats, n, tp):
    """stats [tp*k, n] gathered rows -> global max, argmax, lse."""
    st = stats.reshape(tp, -1, n)
    ms, ids, ss = st[:, 0], st[:, 1], st[:, 2]
    gm = ms.max(dim=0).values
    cand = torch.where(ms == gm[None], ids, torch.full_like(ids, float(1 << 30)))
    gid = cand.min(dim=0).values
    lse = gm + torch.log((ss * torch.exp(ms - gm[None])).sum(0))
    return st, gm, gid, lse


def head_decode(x, norm_w, lm_w, voff, *, tp, group):
    logits, m, idx, s = _dist_logits_stats(x, norm_w, lm_w, voff, group)
    stats = torch.stack([m, idx.to(F32), s], dim=0)
    g = fc.all_gather_tensor(stats, 0, group)
    _, gm, gid, lse = _combine(g, x.shape[0], tp)
    return gid.to(torch.int32), gm - lse


def head_prefill(x, targets, norm_w, lm_w, voff, *, tp, group):
    """Greedy id + its logprob per row, and logprob of ``targets`` per row."""
    logits, m, idx, s = _dist_logits_stats(x, norm_w, lm_w, voff, group)
    vs = logits.shape[1]
    lt = targets - voff
    ok = (lt >= 0) & (lt < vs)
    tl = logits.gather(1, lt.clamp(0, vs - 1)[:, None])[:, 0] * ok.to(F32)
    stats = torch.stack([m, idx.to(F32), s, tl], dim=0)
    g = fc.all_gather_tensor(stats, 0, group)
    st, gm, gid, lse = _combine(g, x.shape[0], tp)
    tlog = st[:, 3].sum(0)
    return gid.to(torch.int32), gm - lse, tlog - lse


# ============================================================================ weights


class WeightLoader:
    def __init__(self, path: str):
        self.path = path
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.map = idx
        self.files: dict[str, object] = {}

    def _f(self, name):
        fn = self.map[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.path, fn), "pt")
        return self.files[fn]

    def rows(self, name, a, b):
        return self._f(name).get_slice(name)[a:b]

    def cols(self, name, a, b):
        return self._f(name).get_slice(name)[:, a:b]

    def full(self, name):
        return self._f(name).get_tensor(name)


class Engine:
    """Per-rank sharded weights, resident caches and compiled step graphs."""

    def __init__(self, model_path: str, cfg: Cfg, rank: int, tp: int, dev, log=print):
        self.cfg, self.rank, self.tp, self.dev, self.log = cfg, rank, tp, dev, log
        self.group = dist.group.WORLD
        t0 = time.time()
        self._load(model_path)
        self.log(f"[rank{rank}] weights loaded in {time.time() - t0:.1f}s")
        self._alloc()
        self._build_graphs()

    # ---------------------------------------------------------------- loading
    def _load(self, path):
        c, r, tp, dev = self.cfg, self.rank, self.tp, self.dev
        W = WeightLoader(path)
        pre = "model.language_model."
        H = c.hidden

        def to_dev(t, dtype=BF16):
            return t.to(dtype).contiguous().to(dev)

        def norm1p(name):
            return to_dev(1.0 + W.full(name).float(), F32)

        it = c.inter // tp
        nk, nv = c.gdn_nk // tp, c.gdn_nv // tp
        kd, vd = nk * L.GDN_DK, nv * L.GDN_DV
        KD, VD = c.gdn_nk * L.GDN_DK, c.gdn_nv * L.GDN_DV
        nq = c.att_nq // tp
        assert c.att_nkv == tp, "one KV head per rank"
        hd = L.ATT_HD
        vs = c.vocab // tp
        self.layers = []
        for li in range(c.n_layers):
            p = f"{pre}layers.{li}."
            mlp_gu = torch.cat(
                [W.rows(p + "mlp.gate_proj.weight", r * it, (r + 1) * it),
                 W.rows(p + "mlp.up_proj.weight", r * it, (r + 1) * it)], 0
            ).T
            mlp_down = W.cols(p + "mlp.down_proj.weight", r * it, (r + 1) * it).T
            ln1 = norm1p(p + "input_layernorm.weight")
            ln2 = norm1p(p + "post_attention_layernorm.weight")
            if (li + 1) % 4 != 0:
                a = p + "linear_attn."
                qkv_rows = [(r * kd, (r + 1) * kd), (KD + r * kd, KD + (r + 1) * kd),
                            (2 * KD + r * vd, 2 * KD + (r + 1) * vd)]
                w_qkv = torch.cat([W.rows(a + "in_proj_qkv.weight", s, e) for s, e in qkv_rows], 0)
                w_in = torch.cat([
                    w_qkv,
                    W.rows(a + "in_proj_z.weight", r * vd, (r + 1) * vd),
                    W.rows(a + "in_proj_b.weight", r * nv, (r + 1) * nv),
                    W.rows(a + "in_proj_a.weight", r * nv, (r + 1) * nv),
                ], 0).T
                conv = torch.cat([W.rows(a + "conv1d.weight", s, e) for s, e in qkv_rows], 0)[:, 0, :].T
                a_neg = -W.rows(a + "A_log", r * nv, (r + 1) * nv).float().exp()
                dt_bias = W.rows(a + "dt_bias", r * nv, (r + 1) * nv).float()
                norm_w = W.full(a + "norm.weight")
                w_out = W.cols(a + "out_proj.weight", r * vd, (r + 1) * vd).T
                self.layers.append((
                    ln1, to_dev(w_in), to_dev(conv), to_dev(a_neg, F32), to_dev(dt_bias, F32),
                    to_dev(norm_w), to_dev(w_out), ln2, to_dev(mlp_gu), to_dev(mlp_down),
                ))
                assert VD == c.gdn_nv * L.GDN_DV
            else:
                a = p + "self_attn."
                qg = W.rows(a + "q_proj.weight", r * nq * 2 * hd, (r + 1) * nq * 2 * hd)
                qg = qg.reshape(nq, 2, hd, H)
                q, g = qg[:, 0].reshape(nq * hd, H), qg[:, 1].reshape(nq * hd, H)
                k = W.rows(a + "k_proj.weight", r * hd, (r + 1) * hd)
                v = W.rows(a + "v_proj.weight", r * hd, (r + 1) * hd)
                w_qkv = torch.cat([q, g, k, v], 0).T
                w_o = W.cols(a + "o_proj.weight", r * nq * hd, (r + 1) * nq * hd).T
                self.layers.append((
                    ln1, to_dev(w_qkv), norm1p(a + "q_norm.weight"), norm1p(a + "k_norm.weight"),
                    to_dev(w_o), ln2, to_dev(mlp_gu), to_dev(mlp_down),
                ))
        self.embed_w = to_dev(W.rows(pre + "embed_tokens.weight", r * vs, (r + 1) * vs))
        self.lm_w = to_dev(W.rows("lm_head.weight", r * vs, (r + 1) * vs).T)
        self.norm_w = norm1p(pre + "norm.weight")
        self.voff = torch.tensor([r * vs], dtype=torch.int64).to(dev)
        rd = L.ROT_DIM
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.int64).float() / rd))
        # cos/sin per position computed in FP32 on the host exactly as the reference, then
        # rounded to BF16 (the reference casts them to the activation dtype) -> [ctx, 2, 64]
        cos, sin = L.rope_cos_sin(torch.arange(c.ctx), inv, BF16)
        self.rope = torch.stack([cos, sin], dim=1).contiguous().to(dev)
        self.groups_w = [tuple(self.layers[4 * g : 4 * g + 4]) for g in range(c.n_layers // 4)]

    # ---------------------------------------------------------------- state
    def _alloc(self):
        c, tp, dev = self.cfg, self.tp, self.dev
        B = c.slots
        nk, nv = c.gdn_nk // tp, c.gdn_nv // tp
        conv_dim = 2 * nk * L.GDN_DK + nv * L.GDN_DV
        self.states = []
        for g in range(c.n_layers // 4):
            st = []
            for _ in range(3):
                st.append(torch.zeros(B, 3, conv_dim, dtype=BF16).to(dev))
                st.append(torch.zeros(B, nv, L.GDN_DK, L.GDN_DV, dtype=F32).to(dev))
            # KV rows indexed slot * ctx + pos, plus a trash row (index B * ctx) for masked writes:
            # [B+1, ctx, hd] (trash = slot B, pos 0) for the nki decode kernel, else flat [B*ctx+1, hd]
            kv_shape = (B + 1, c.ctx, L.ATT_HD) if KV_3D else (B * c.ctx + 1, L.ATT_HD)
            st.append(torch.zeros(kv_shape, dtype=BF16).to(dev))
            st.append(torch.zeros(kv_shape, dtype=BF16).to(dev))
            self.states.append(st)
        self.trash_row = B * c.ctx
        gib = 1024**3
        w_bytes = sum(t.numel() * t.element_size() for lw in self.layers for t in lw)
        w_bytes += sum(t.numel() * t.element_size() for t in (self.embed_w, self.lm_w))
        kv = sum(s[6].numel() * 2 * 2 for s in self.states)
        gdn = sum(s[2 * i + 1].numel() * 4 for s in self.states for i in range(3))
        conv = sum(s[2 * i].numel() * 2 for s in self.states for i in range(3))
        self.budget = (
            f"per-core budget: weights {w_bytes / gib:.2f} GiB + KV {kv / gib:.2f} GiB "
            f"({B} slots x {c.ctx} ctx) + GDN state {gdn / gib:.2f} GiB (fp32) + conv {conv / gib:.3f} GiB "
            f"= {(w_bytes + kv + gdn + conv) / gib:.2f} GiB"
        )
        self.log(f"[rank{self.rank}] {self.budget}")

    # ---------------------------------------------------------------- graphs
    def _build_graphs(self):
        c, grp, tp = self.cfg, self.group, self.tp
        # one dynamo cache entry per static bucket of a shared code object (group_decode /
        # group_prefill); raise the default limit of 8 so every bucket gets its own graph
        n_graphs = len(c.buckets) + len(c.prefill_buckets) + 8
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, n_graphs)
        torch._dynamo.config.accumulated_recompile_limit = max(
            torch._dynamo.config.accumulated_recompile_limit, 4 * n_graphs
        )
        comp = partial(torch.compile, backend="neuron", fullgraph=True, dynamic=False)
        if KV_3D:  # register the per-bucket kernel ops outside tracing
            nki_attn.prepare(c.buckets, c.att_nq // tp, L.ATT_HD)
        self.g_decode = {
            b: comp(partial(group_decode, ctx=c.ctx, bucket=b, group=grp)) for b in c.buckets
        }
        self.g_prefill = {
            kv: comp(partial(group_prefill, ctx=c.ctx, kv_len=kv, nslots=c.slots, group=grp))
            for kv in c.prefill_buckets
        }
        self.g_embed_b = comp(partial(embed, group=grp))
        self.g_embed_c = comp(partial(embed, group=grp))
        self.g_embed_sel = comp(partial(embed_select, group=grp))
        self.g_embed_adv = comp(partial(embed_select_adv, group=grp))
        self.gpg = DECODE_GPG
        ng = len(self.groups_w)
        assert ng % self.gpg == 0, (ng, self.gpg)
        if self.gpg > 1:
            self.g_decode_k = {
                b: comp(partial(group_decode_multi, ctx=c.ctx, bucket=b, group=grp)) for b in c.buckets
            }
        self.n_exec = 0  # decode-step graph executions issued (Python counter, no device sync)
        self.g_head_d = comp(partial(head_decode, tp=tp, group=grp))
        self.g_head_p = comp(partial(head_prefill, tp=tp, group=grp))

    # ---------------------------------------------------------------- debug
    def _dump_groups(self, xs, pos, valid, slot_i=None):
        """Debug only (QWEN_DUMP_GROUPS=dir): residual stream entering group 0 and leaving each
        group, rank 0, for prefill chunks with > 3 valid rows (skips warmup), plus the slot's conv /
        SSM states after the chunk (every group).  Syncs."""
        if self.rank != 0:
            return
        v = valid.cpu()
        if int(v.sum()) <= 3:
            return
        self._n_dump = getattr(self, "_n_dump", 0) + 1
        d = {"pos": pos.cpu(), "valid": v, "xs": torch.stack([x.cpu() for x in xs]), "slot": slot_i}
        if slot_i is not None:
            for j in range(6):
                d[f"state{j}"] = torch.stack([st[j][slot_i].cpu() for st in self.states])
        torch.save(d, os.path.join(DUMP_DIR, f"prefill_{self._n_dump:04d}.pt"))

    # ---------------------------------------------------------------- steps
    def _rebind(self, gi, new_ssm):
        """Functional state mode: the group's graph returned its 3 new SSM states; swap the
        references (no copy).  self.states is the single owner every caller indexes per call,
        so no stale reference survives (the old buffers are freed when dropped here)."""
        if new_ssm:
            st = self.states[gi]
            st[1], st[3], st[5] = new_ssm

    def decode(self, ids, pos, active, widx, bucket):
        """ids/pos int32 [B], active bool [B], widx int64 [B] (device tensors)."""
        x = self.g_embed_b(ids, self.embed_w, self.voff)
        x = self._groups_decode(x, pos, active, widx, bucket)
        return self.g_head_d(x, self.norm_w, self.lm_w, self.voff)

    def _groups_decode(self, x, pos, active, widx, bucket):
        ng = len(self.groups_w)
        if self.gpg == 1:
            g = self.g_decode[bucket]
            for gi in range(ng):
                x, new_ssm = g(x, pos, active, widx, self.rope, self.groups_w[gi], self.states[gi])
                self._rebind(gi, new_ssm)
            self.n_exec += ng
            return x
        g, k = self.g_decode_k[bucket], self.gpg
        for g0 in range(0, ng, k):
            x, news = g(x, pos, active, widx, self.rope, tuple(self.groups_w[g0 : g0 + k]),
                        tuple(self.states[g0 : g0 + k]))
            for j, new_ssm in enumerate(news):
                self._rebind(g0 + j, new_ssm)
        self.n_exec += ng // k
        return x

    def decode_pipe(self, override, override_ids, prev_gid, pos, active, widx, bucket, advance_out=False):
        """Pipelined decode: like ``decode`` but the input ids are selected on the device from
        ``prev_gid`` (the previous decode step's head output) unless ``override`` is set.  Same
        group/head graphs; only the embed input selection differs.  advance_out (h21 resident
        inputs): the embed graph also returns the next step's (pos, widx) for an unchanged slot set;
        returns (gid, glp, (pos_next, active, widx_next))."""
        if advance_out:
            x, pos_n, widx_n = self.g_embed_adv(override, override_ids, prev_gid, pos, active, widx,
                                               self.embed_w, self.voff)
        else:
            x = self.g_embed_sel(override, override_ids, prev_gid, self.embed_w, self.voff)
        x = self._groups_decode(x, pos, active, widx, bucket)
        gid, glp = self.g_head_d(x, self.norm_w, self.lm_w, self.voff)
        self.n_exec += 2
        if advance_out:
            return gid, glp, (pos_n, active, widx_n)
        return gid, glp

    def write_slot(self, gi, slot_i, new_slot):
        """PREFILL_SLOT=eager: write one slot's new conv rows / SSM states (the graph's outputs) in
        place with eager view copies; every other slot is untouched."""
        st = self.states[gi]
        for j, val in enumerate(new_slot):
            st[j][slot_i].copy_(val)

    def prefill(self, ids, pos, valid, widx, slot, keep, last3, targets, kv_len, run_head=True, slot_i=None):
        x = self.g_embed_c(ids, self.embed_w, self.voff)
        g = self.g_prefill[kv_len]
        dump = [x] if DUMP_DIR else None
        for gi in range(len(self.groups_w)):
            x, new_ssm = g(
                x, pos, valid, widx, slot, keep, last3, self.rope, self.groups_w[gi], self.states[gi]
            )
            if PREFILL_SLOT == "eager":
                self.write_slot(gi, slot_i, new_ssm)
            else:
                self._rebind(gi, new_ssm)
            if dump is not None:
                dump.append(x)
        if dump is not None:
            self._dump_groups(dump, pos, valid, slot_i)
        if not run_head:
            return None
        return self.g_head_p(x, targets, self.norm_w, self.lm_w, self.voff)
