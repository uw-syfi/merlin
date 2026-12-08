"""The DSpark drafter on the engine's ranks (NeuronOps), docs/perf/dspark.md sections 3, 7 and 9.

Sharding: TP over `attn_tp` with the target attention's head map (rank a of a DP group holds q heads a*tq .. and the
KV head(s) of `NeuronOps`), replicated over the DP groups (every group runs the same drafter on the same inputs):
q_proj rows, k / v_proj rows of the KV head, o_proj columns (as o_T rows), MLP gate / up rows and down columns (as
down_T rows) of I / attn_tp, fc output rows of H / attn_tp; norms replicated; `markov_w1` / `markov_w2` rows of the
rank's vocab shard (the target LM head's: lm_tp = world); the target embedding / LM head are the ops' own shards
(`ops.emb`, `ops.out`, `ops.vlo`). Per rank ~0.4 GB of weights + 0.08 GB of ring (the trained window 32768; 0.01 GB
at 4096).

Draft KV ring (one request: C1), per draft layer: K [kvh, D, RING + 1] (kt 1; [RING + 1, kvh, D] with kt 0), V
[RING + 1, kvh, D] (slot RING = scratch) and the stored position of every slot [RING + 1] (EMPTY when free), RING + 1
= window + 128. The window defaults to the trained 32768 (DEFAULT_WINDOW, ERGO_DSPARK_WINDOW). Rows are written at
slot pos % RING; reads mask stored positions to (qpos - window, anchor), so stale rows of rejected drafts are never
read and get rewritten next step.

Per step with `batch.spec` (ErgoEngine._forward), v2 (j331: v1's synchronous after_step cost 19-20 ms):
  launch()     right after the target's last block, on its DEVICE head pair, before the host reads it back: ONE
               region (`spec_body`) per chunk of CH rows per DP group (CH_DEC for decode / verify steps, CH_PRE for
               prefill chunks: fixed shapes, bounded memory): the context write of the tracked request's rows
               (target layers' outputs -> fc shard -> all-gather attn_tp -> hidden_norm -> per draft layer K / V ->
               all-gather attn_dp -> ring), and in the last chunk of a sampled step the accept ON DEVICE (tokens g
               from the pair, first shard among equal maxima; k = leading drafts equal to g) and the proposal from
               anchor g[k] (k-selected positions / RoPE tables built on the host in ONE packed int64 + ONE fp32
               input). Host inputs: 2 transfers per call; no host wait between the target and the drafter.
  after_step() after the target's tokens: one read-back of [drafts | k | g] -> SpecOut.
Pipelined verify (ERGO_DSPARK_AHEAD=1 + ERGO_PIPELINE=1, the C1 default): step t + 1 is launched before step t is read
back; the device output [drafts | k | g] of step t is the speculative state it consumes (anchor g[k], drafts, the
positions' shift k). Its position-dependent inputs are V = n + 1 host-built variants selected by k on device, or with
ERGO_DSPARK_BOARD=1 (opt-in, issue #81) the k = 0 base once + an exact RoPE span table, the variant derived in-graph
(`_unpack_board`; host plan and H2D bytes O(1) in V instead of O(V)).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .accept import SpecOut, accept_len


def _bucket(n):
    from merlin.serving.ergo.neuron.engine.neuron_ops import bucket
    return bucket(n)

EMPTY = -(1 << 30)  # stored position of a free ring slot (never inside a window). int32-safe: the device may hold
#                     int64 tensors as int32 (neuron_ops: "< 2^31"); j335's -2^40 became 0 there, so every empty slot
#                     looked like position 0 (inside the window) and the drafter attended ~32k zero keys
DEFAULT_DIR = os.environ.get("ERGO_DSPARK_DIR", "/scratch/models/ergo/dspark")  # inside the ergo-model mount


def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _neox(x, cos, sin):  # x [..., n, h, D]; cos / sin [n, D]
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos.unsqueeze(-2) + rot * sin.unsqueeze(-2)


def neox_tables(pos, D: int, theta: float):
    from .draft_ref import neox_cos_sin
    return neox_cos_sin(torch.as_tensor(pos, dtype=torch.long).view(-1), D, theta)


# ------------------------------------------------------------------------------------------------ weight sources
class CheckpointSource:
    """The released drafter (config.json + model.safetensors), read by slices."""

    def __init__(self, d: str | None = None):
        from safetensors import safe_open
        self.dir = Path(d or DEFAULT_DIR)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.f = safe_open(str(self.dir / "model.safetensors"), framework="pt")

    def get(self, name: str, r0: int | None = None, r1: int | None = None, c0: int | None = None,
            c1: int | None = None) -> torch.Tensor:
        sl = self.f.get_slice(name)
        shape = sl.get_shape()
        if len(shape) == 1:
            return sl[:] if r0 is None else sl[r0:r1]
        r0, r1 = (0, shape[0]) if r0 is None else (r0, r1)
        c0, c1 = (0, shape[1]) if c0 is None else (c0, c1)
        return sl[r0:r1, c0:c1]


class DictSource:
    """(config dict, {name: full tensor}): synthetic drafters for tests (identical on every rank)."""

    def __init__(self, cfg: dict, W: dict):
        self.cfg, self.W = cfg, W

    def get(self, name, r0=None, r1=None, c0=None, c1=None):
        t = self.W[name]
        if t.dim() == 1:
            return t if r0 is None else t[r0:r1]
        t = t if r0 is None else t[r0:r1]
        return t if c0 is None else t[:, c0:c1]


def synth_draft(tcfg, layers: int = 2, inter: int = 256, rank: int = 16, window: int = 64, target_layer_ids=(0, 1, 2),
                seed: int = 7, scale: float = 0.08) -> DictSource:
    """A tiny random DSpark drafter matching a tiny target config (hidden / heads / vocab / eps / theta)."""
    H, Hq, Hkv, D, V = tcfg.hidden_size, tcfg.num_attention_heads, tcfg.num_key_value_heads, tcfg.head_dim, \
        tcfg.vocab_size
    cfg = dict(hidden_size=H, num_attention_heads=Hq, num_key_value_heads=Hkv, head_dim=D, intermediate_size=inter,
               num_hidden_layers=layers, rms_norm_eps=tcfg.rms_norm_eps, rope_theta=float(tcfg.rope_theta),
               sliding_window=window, block_size=8, vocab_size=V, markov_rank=rank,
               dflash_config=dict(target_layer_ids=list(target_layer_ids), mask_token_id=4))
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=scale):
        return (torch.randn(*shape, generator=g) * s).float()

    def n(k):
        return (1.0 + 0.1 * torch.randn(k, generator=g)).float()
    W = {"fc.weight": r(H, len(target_layer_ids) * H, s=scale / math.sqrt(len(target_layer_ids))),
         "hidden_norm.weight": n(H), "norm.weight": n(H),
         "markov_head.markov_w1.weight": r(V, rank, s=0.5), "markov_head.markov_w2.weight": r(V, rank, s=0.5),
         "confidence_head.proj.weight": r(1, H + rank), "confidence_head.proj.bias": r(1)}
    for j in range(layers):
        p = f"layers.{j}."
        W.update({p + "input_layernorm.weight": n(H), p + "post_attention_layernorm.weight": n(H),
                  p + "self_attn.q_proj.weight": r(Hq * D, H), p + "self_attn.k_proj.weight": r(Hkv * D, H),
                  p + "self_attn.v_proj.weight": r(Hkv * D, H), p + "self_attn.o_proj.weight": r(H, Hq * D),
                  p + "self_attn.q_norm.weight": n(D), p + "self_attn.k_norm.weight": n(D),
                  p + "mlp.gate_proj.weight": r(inter, H), p + "mlp.up_proj.weight": r(inter, H),
                  p + "mlp.down_proj.weight": r(H, inter)})
    return DictSource(cfg, W)


# ------------------------------------------------------------------------------------------------ region bodies
CH_DEC, CH_PRE = 8, int(os.environ.get("ERGO_DSPARK_CH_PRE", "256"))
BIG = 1.0e9
AG_ALIGN = 128  # pad world all-gather payload to 128 fp32 (512 B) alignment
# j955 / j980 / j988 (70aa06c / 7b7d35a / 3aa62a3): PAD_ZERO v2 overwrites only the single shared scratch entry
# (slot 0's last ring index) with zeros right after the context scatter — O(1) per call instead of v1's full-tensor
# masked where (+~56 ms/SP step on C1) — so a non-finite padding capture cannot poison slot 0 via 0 * NaN in P.V.
# The non-served FP8 ring path (`RING8`) retains `_pad_zero`.
PAD_ZERO = True


def _pad_zero(kv, newpos):
    """kv [dp * CH, L, 2, kvh, D]: zero rows whose newpos is EMPTY when PAD_ZERO is enabled (FP8 ring path only)."""
    if not PAD_ZERO:
        return kv
    keep = (newpos != EMPTY).view(-1, *([1] * (kv.dim() - 1)))
    return torch.where(keep, kv, torch.zeros_like(kv))


def _zero_scratch(RK, RV, scratch: int, *, out_of_place: bool = False):
    """PAD_ZERO v2: set ring scratch index `scratch` of every layer's K / V to 0 after a context write.
    RK[j] [kvh, D, T] (kt 1) or [T, kvh, D]; RV[j] [T, kvh, D]. out_of_place: -> new (RK, RV) lists."""
    if not PAD_ZERO or scratch < 0:
        return RK, RV
    dev = RV[0].device
    sidx = torch.full((1,), int(scratch), dtype=torch.long, device=dev)
    K2, V2 = [], []
    for k_, v_ in zip(RK, RV):
        kt = k_.shape != v_.shape
        kshape = (tuple(k_.shape[:2]) + (1,)) if kt else ((1,) + tuple(k_.shape[1:]))
        kz = torch.zeros(kshape, dtype=k_.dtype, device=dev)
        vz = torch.zeros((1,) + tuple(v_.shape[1:]), dtype=v_.dtype, device=dev)
        if out_of_place:
            K2.append(k_.index_copy(2 if kt else 0, sidx, kz))
            V2.append(v_.index_copy(0, sidx, vz))
        else:
            k_.index_copy_(2 if kt else 0, sidx, kz)
            v_.index_copy_(0, sidx, vz)
    return (K2, V2) if out_of_place else (RK, RV)


def _ctx_write(caps, rows, slots, newpos, ccos, csin, fc_s, hn_w, kp, vp, kn, RK, RV, RP, *, eps, kvh, D, mm, ag,
               scratch: int = -1):
    """This group's `rows` [CH] of the target layers' outputs (caps: one [R, H] per layer) -> K / V of every draft
    layer -> all-gathered over attn_dp -> the ring at `slots` [dp * CH] (scratch for rows not written; PAD_ZERO: the
    scratch entry zeroed after the write)."""
    kv = _ctx_kv(caps, rows, ccos, csin, fc_s, hn_w, kp, vp, kn, eps=eps, kvh=kvh, D=D, mm=mm, ag=ag, dt=RV[0].dtype)
    for j in range(len(kp)):
        if RK[j].shape == RV[j].shape:                                           # K ring [RT, kvh, D] (kt 0)
            RK[j].index_copy_(0, slots, kv[:, j, 0])
        else:                                                                    # K ring stored [kvh, D, RT] (kt 1)
            RK[j].index_copy_(2, slots, kv[:, j, 0].permute(1, 2, 0))
        RV[j].index_copy_(0, slots, kv[:, j, 1])                                 # V ring [RT, kvh, D]
    RP.index_copy_(0, slots, newpos)
    _zero_scratch(RK, RV, scratch)


def _ctx_kv(caps, rows, ccos, csin, fc_s, hn_w, kp, vp, kn, *, eps, kvh, D, mm, ag, dt):
    """_ctx_write's K / V of every draft layer for this group's rows, all-gathered over attn_dp as `dt`
    -> [dp * CH, L, 2, kvh, D]."""
    CH = rows.shape[0]
    x = torch.cat([c.index_select(0, rows) for c in caps], dim=1).to(mm)        # [CH, C * H]
    f = (x @ fc_s.T).float()                                                     # [CH, H / tp]
    f = ag(f.contiguous(), "attn_tp")                                            # [tp * CH, H / tp]
    tp = f.shape[0] // CH
    H = f.shape[1] * tp
    f = f.view(tp, CH, -1).permute(1, 0, 2).reshape(CH, H)
    h = _rms(f, hn_w, eps).to(mm)
    kv = []
    for j in range(len(kp)):
        k = _neox(_rms((h @ kp[j].T).float().view(CH, kvh, D), kn[j], eps), ccos, csin)
        v = (h @ vp[j].T).float().view(CH, kvh, D)
        kv.append(torch.stack([k, v], dim=1))
    return ag(torch.stack(kv, dim=1).to(dt).contiguous(), "attn_dp")             # [dp * CH, L, 2, kvh, D]


def board_width(N: int, V: int) -> int:
    """Rows of the state board's RoPE span table (ERGO_DSPARK_BOARD): positions lo .. lo + N + 2 (V - 1) (context
    rows: offsets <= 2 (V - 1); query rows: <= N + 2 (V - 1)) + one row for position 0 (padding rows)."""
    return N + 2 * (V - 1) + 2


def _unpack_board(ip, fp, *, CH: int, dp: int, S: int, N: int, D: int, V: int, prev, ring: int):
    """The state-board form of an ahead verify step's inputs (ERGO_DSPARK_BOARD=1): the host ships the k' = 0 base of
    every position-dependent input once (not V stacked variants) and an exact host-built RoPE span table; the
    positions, ring slots and RoPE rows of variant k' (prev[N], the previous step's accept count, on device) are
    derived here. Bitwise equal to `_unpack`'s V-stacked selection (tests/test_dspark_board.py).
    ip = [rows CH | slot base dp*CH (scratch = ring for padding) | newpos base dp*CH (EMPTY) | prow S | drafts
    S-1 (>= 1, unused: prev's) | qpos base N | context RoPE offsets CH (-1: padding) | query RoPE offsets N];
    fp = [cos table W*D | sin table W*D] (W = board_width: rows lo + j, last row = position 0)."""
    o = 0
    rows = ip[o:o + CH]; o += CH
    sb = ip[o:o + dp * CH]; o += dp * CH
    nb = ip[o:o + dp * CH]; o += dp * CH
    prow = ip[o:o + S]; o += S
    o += max(S - 1, 1)
    qb = ip[o:o + N]; o += N
    coff = ip[o:o + CH]; o += CH
    qoff = ip[o:o + N]
    W = board_width(N, V)
    tc, ts = fp[0:W * D].view(W, D), fp[W * D:2 * W * D].view(W, D)
    kv = prev[N:N + 1]
    valid = nb != EMPTY
    s_ = sb + kv
    slots = torch.where(valid, torch.where(s_ >= ring, s_ - ring, s_), sb)
    newpos = torch.where(valid, nb + kv, nb)
    sk = torch.arange(S, device=ip.device, dtype=ip.dtype).view(S, 1)
    qall = qb.view(1, N) + kv + sk
    cidx = torch.where(coff >= 0, coff + kv, torch.full_like(coff, W - 1))
    qidx = (qoff.view(1, N) + kv + sk).reshape(-1)
    nd = max(S - 1, 1)
    return (rows, slots, newpos, prow, prev[0:nd], qall, tc.index_select(0, cidx), ts.index_select(0, cidx),
            tc.index_select(0, qidx).view(S, N, D), ts.index_select(0, qidx).view(S, N, D))


def _unpack(ip, fp, *, CH: int, dp: int, S: int, N: int, D: int, V: int = 1, prev=None, board: bool = False,
            ring: int = 0):
    """The packed inputs; V > 1 (an ahead verify step, pipelined): the position-dependent parts are stacked over the
    previous step's accept count k' = 0 .. V - 1 (its device output `prev` = [drafts N | k' | g]) and variant k' is
    selected here, and the drafts to accept against are prev's (the previous step's proposal). board: the state-board
    form (`_unpack_board`)."""
    if board:
        return _unpack_board(ip, fp, CH=CH, dp=dp, S=S, N=N, D=D, V=V, prev=prev, ring=ring)
    o = 0
    rows = ip[o:o + CH]; o += CH
    slots = ip[o:o + V * dp * CH]; o += V * dp * CH
    newpos = ip[o:o + V * dp * CH]; o += V * dp * CH
    prow = ip[o:o + S]; o += S
    nd = max(S - 1, 1)
    dr_in = ip[o:o + nd]; o += nd
    qall = ip[o:o + V * S * N]
    f0 = 0
    ccos = fp[f0:f0 + V * CH * D]; f0 += V * CH * D
    csin = fp[f0:f0 + V * CH * D]; f0 += V * CH * D
    qcos_all = fp[f0:f0 + V * S * N * D]; f0 += V * S * N * D
    qsin_all = fp[f0:f0 + V * S * N * D]
    if V > 1:
        kv = prev[N:N + 1]
        sel = lambda t: t.view(V, -1).index_select(0, kv).view(-1)  # noqa: E731
        slots, newpos, qall, ccos, csin, qcos_all, qsin_all = (sel(t) for t in (slots, newpos, qall, ccos, csin,
                                                                                qcos_all, qsin_all))
        dr_in = prev[0:nd]
    return (rows, slots, newpos, prow, dr_in, qall.view(S, N), ccos.view(CH, D), csin.view(CH, D),
            qcos_all.view(S, N, D), qsin_all.view(S, N, D))


def ctx_part(caps, ip, fp, fc_s, hn_w, kp, vp, kn, RK, RV, RP, prev=None, *, CH: int, dp: int, S: int, N: int,
             eps: float, kvh: int, D: int, mm, ag, V: int = 1, board: bool = False):
    """Part 1 of spec_body: the context write of one chunk."""
    rows, slots, newpos, _, _, _, ccos, csin, _, _ = _unpack(ip, fp, CH=CH, dp=dp, S=S, N=N, D=D, V=V, prev=prev,
                                                             board=board, ring=RP.shape[0] - 1)
    sc = RP.shape[0] - 1  # C1's one-slot ring: the scratch is its last entry
    _ctx_write(caps, rows, slots, newpos, ccos, csin, fc_s, hn_w, kp, vp, kn, RK, RV, RP, eps=eps, kvh=kvh, D=D, mm=mm,
               ag=ag, scratch=sc)
    return RP


def prop_layers(ip, fp, pair, Lw, emb, vlo, w1, RK, RV, RP, prev=None, *, CH: int, dp: int, S: int, N: int,
                mode: int, world: int, mask_id: int, eps: float, window: int, tq: int, kvh: int, D: int, mm, ar,
                V: int = 1, rimpl: str = "torch", board: bool = False):
    """Part 2: the accept on device (tokens g from the head pair, first shard among equal maxima; k = leading drafts
    equal to g) and the block [g[k], <mask> x N-1] through the draft layers -> (x [N, H] fp32, kg [1 + S] int64,
    e [1, r] fp32: the anchor's markov_w1 row for the head, in the embedding's all-reduce when w1 is vocab-sharded)."""
    _, _, _, prow, dr_in, qall, _, _, qcos_all, qsin_all = _unpack(ip, fp, CH=CH, dp=dp, S=S, N=N, D=D, V=V,
                                                                   prev=prev, board=board, ring=RP.shape[0] - 1)
    pr = pair.view(world, -1, 2).index_select(1, prow)                          # [world, S, 2]
    vals, ids = pr[..., 0], pr[..., 1]
    m = vals.max(dim=0).values
    sh = torch.arange(world, device=ip.device, dtype=torch.float32).view(world, 1).expand(world, S)
    best = torch.where(vals == m.view(1, S), sh, torch.full_like(sh, BIG)).min(dim=0).values.long()
    g = ids.gather(0, best.view(1, S)).view(S).long()
    k = torch.zeros(1, dtype=torch.long, device=ip.device)
    if mode == 2:
        alive = torch.ones(1, dtype=torch.long, device=ip.device)
        for i in range(S - 1):
            alive = alive * (dr_in[i:i + 1] == g[i:i + 1]).long()
            k = k + alive
    anchor = g.index_select(0, k)                                                # [1]
    qpos = qall.index_select(0, k).view(N)
    qcos, qsin = qcos_all.index_select(0, k).view(N, D), qsin_all.index_select(0, k).view(N, D)
    apos = qpos[0:1]
    ids_q = torch.cat([anchor, torch.full((N - 1,), mask_id, dtype=torch.long, device=ip.device)])
    loc = ids_q - vlo
    ok = (loc >= 0) & (loc < emb.shape[0])
    x = emb.index_select(0, torch.where(ok, loc, torch.zeros_like(loc))).float() * ok[:, None].float()
    H = x.shape[1]
    if w1.shape[0] == emb.shape[0]:  # vocab-sharded markov_w1: the anchor's row rides the embedding's all-reduce
        la, oka = loc[0:1], ok[0:1]
        e = w1.index_select(0, torch.where(oka, la, torch.zeros_like(la))).float() * oka[:, None].float()
        xe = ar(torch.cat([x.reshape(-1), e.reshape(-1)]), "world")
        x, e = xe[:N * H].view(N, H), xe[N * H:].view(1, -1)
    else:  # replicated [V, r]: by index
        x = ar(x, "world")
        e = w1.index_select(0, anchor).float()
    T = RP.shape[0]
    mask = torch.cat([(RP[None, :] < apos) & (RP[None, :] > qpos[:, None] - window),
                      torch.ones(N, N, dtype=torch.bool, device=ip.device).tril()], dim=1)
    gq = tq // kvh
    scale = 1.0 / math.sqrt(D)
    for j, W in enumerate(Lw):
        h = _rms(x, W["in"], eps).to(mm)
        q = _neox(_rms((h @ W["q"].T).float().view(N, tq, D), W["qn"], eps), qcos, qsin)
        kk = _neox(_rms((h @ W["k"].T).float().view(N, kvh, D), W["kn"], eps), qcos, qsin)
        v = (h @ W["v"].T).float().view(N, kvh, D)
        qg = q.view(N, kvh, gq, D)
        if rimpl == "nki":  # attn's ring attention kernel (ergo/neuron/ops/attn_draft.py; ring + block keys, causal)
            from merlin.serving.ergo.neuron.ops.attn_draft import ring_attn
            oo = ring_attn(qg, RK[j], RV[j], RP, kk, v, apos, qpos, window, scale)
        else:
            # ring scores against the K ring (kt 1: transposed [kvh, D, T], no per-step transpose; kt 0: [T, kvh,
            # D]); operands in mm, fp32 accumulation
            kt = RK[j].shape != RV[j].shape
            sc = torch.cat([torch.einsum("nkgd,kdt->kgnt" if kt else "nkgd,tkd->kgnt", qg.to(mm), RK[j]).float(),
                            torch.einsum("nkgd,mkd->kgnm", qg, kk)], dim=-1) * scale
            pmat = torch.softmax(sc.masked_fill(~mask[None, None], float("-inf")), dim=-1)
            oo = torch.einsum("kgnt,tkd->nkgd", pmat[..., :T].to(mm), RV[j]).float() + \
                torch.einsum("kgnm,mkd->nkgd", pmat[..., T:], v)
        x = x + ar((oo.reshape(N, tq * D).to(mm) @ W["oT"]).float(), "attn_tp")
        h2 = _rms(x, W["post"], eps).to(mm)
        a = F.silu((h2 @ W["gate"].T).float()) * (h2 @ W["up"].T).float()
        x = x + ar((a.to(mm) @ W["dT"]).float(), "attn_tp")
    return x, torch.cat([k, g]), e


def prop_head(x, kg, e, norm_w, out_w, w1, w2s, vlo, *, N: int, world: int, eps: float, mm, ag,
              w1rep: bool = False, align: int | None = None, carry: bool = True, dbg: bool = False):
    """Part 3: final norm, the target LM-head shard and N sequential Markov steps -> [drafts | k | g] int64.
    e: the anchor's markov_w1 row (prop_layers). markov_w1 is vocab-sharded like the LM head: each step's winner's row
    rides the (max, argmax) all-gather from the shard that proposed it (w1rep: replicated [V, r], rows by index).
    carry: the ids so far ride every step's all-gather payload and the output is read from the LAST gather only.
    j338's device drafts were [0, 0, d3] (d3 right, d1 / d2 zero) with per-step ids read from the earlier gathers'
    outputs at the end of the region, which looks like a reused collective buffer. align: the payload padded to a
    multiple of `align` fp32 (default AG_ALIGN). dbg: -> fp32 [N, 4] = per step (gathered max, winner shard, its max,
    its id), read at the end (bench --check)."""
    align = AG_ALIGN if align is None else align
    hn = _rms(x, norm_w, eps).to(mm)
    base = (hn @ out_w.T).float()
    outs, dbgs = [], []
    shw = torch.arange(world, device=x.device, dtype=torch.float32)
    r = 0 if w1rep else w1.shape[1]
    width = 2 + r + (N if carry else 0)
    prev = torch.zeros(1, N, dtype=torch.float32, device=x.device)
    hot = torch.eye(N, dtype=torch.float32, device=x.device)
    for i in range(N):
        lg = base[i:i + 1] + (e.to(mm) @ w2s.T).float()
        mx, am = lg.max(dim=-1)
        parts = [mx.view(1, 1), (am + vlo).float().view(1, 1)]
        if not w1rep:
            parts.append(w1.index_select(0, am).float())                       # [1, r] the local winner's row
        if carry:
            parts.append(prev)                                                  # [1, N] the ids so far
        if align and width % align:
            parts.append(torch.zeros(1, align - width % align, dtype=torch.float32, device=x.device))
        allp = ag(torch.cat(parts, dim=1), "world")                             # [world, 2 (+ r) (+ N) (+ pad)]
        top = allp[:, 0].max()
        bf = torch.where(allp[:, 0] == top, shw, torch.full_like(shw, BIG)).min()
        win = allp.index_select(0, bf.long().view(1))
        if carry:
            prev = win[:, 2 + r:2 + r + N] + hot[i:i + 1] * win[:, 1:2]
        else:
            outs.append(win[:, 1].long())
        if dbg:
            dbgs.append(torch.stack([top, bf, win[0, 0], win[0, 1]]).view(1, 4))
        e = w1.index_select(0, win[:, 1].long()).float() if w1rep else win[:, 2:2 + r]
    if dbg:
        return torch.cat(dbgs)
    return torch.cat([prev.view(N).long(), kg]) if carry else torch.cat(outs + [kg])


def spec_body(caps, ip, fp, pair, fc_s, hn_w, kp, vp, kn, Lw, norm_w, emb, vlo, out_w, w1, w2s, RK, RV, RP, prev=None,
              *, CH: int, dp: int, S: int, N: int, mode: int, world: int, mask_id: int, eps: float, window: int,
              tq: int, kvh: int, D: int, mm, ar, ag, V: int = 1, rimpl: str = "torch", board: bool = False):
    """ONE drafter region per step (dspark v2; launched right after the target's last block, on its device head
    pair, so the host never waits in between): ctx_part, then for mode >= 1 prop_layers + prop_head.
    ip (int64) = [rows CH | slots dp*CH | newpos dp*CH | prow S | drafts S-1 (>= 1) | qpos S*N];
    fp (fp32) = [ccos CH*D | csin CH*D | qcos S*N*D | qsin S*N*D].
    mode 0: context only; 1: + proposal from the sampled row (S = 1); 2: + verify accept over S pieces.
    V > 1: an ahead verify step (pipelined): `prev` = the previous step's output selects the variant (_unpack);
    board: its state-board form (_unpack_board, ERGO_DSPARK_BOARD=1).
    -> int64 [N + 1 + S] = [drafts | k | g] (mode 0: zeros)."""
    ctx_part(caps, ip, fp, fc_s, hn_w, kp, vp, kn, RK, RV, RP, prev, CH=CH, dp=dp, S=S, N=N, eps=eps, kvh=kvh, D=D,
             mm=mm, ag=ag, V=V, board=board)
    if mode == 0:
        return torch.zeros(N + 1 + S, dtype=torch.long, device=ip.device)
    x, kg, e = prop_layers(ip, fp, pair, Lw, emb, vlo, w1, RK, RV, RP, prev, CH=CH, dp=dp, S=S, N=N, mode=mode,
                           world=world, mask_id=mask_id, eps=eps, window=window, tq=tq, kvh=kvh, D=D, mm=mm, ar=ar,
                           V=V, rimpl=rimpl, board=board)
    return prop_head(x, kg, e, norm_w, out_w, w1, w2s, vlo, N=N, world=world, eps=eps, mm=mm, ag=ag,
                     w1rep=w1.shape[0] != emb.shape[0])


# ------------------------------------------------------------------------------------------------ the rank's drafter
class Drafter:
    def __init__(self, ops, src, n: int = 3, ring: int | None = None, window: int | None = None, w1_rep: bool = False,
                 kt: int | None = None):
        from merlin.serving.ergo.neuron.engine import neuron_ops as NO
        self.ops, self.src, self.n = ops, src, int(n)
        c = src.cfg
        lay, rank = ops.layout, ops.rank
        self.H, self.Hq, self.Hkv, self.D = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], \
            c["head_dim"]
        assert self.H == ops.cfg.hidden_size and c.get("vocab_size", ops.cfg.vocab_size) == ops.cfg.vocab_size
        self.eps = float(c["rms_norm_eps"])
        self.theta = float(c.get("rope_theta") or c["rope_parameters"]["rope_theta"])
        self.window = int(window or default_window(c["sliding_window"]))
        dc = c["dflash_config"]
        self.cap_layers = tuple(int(i) for i in dc["target_layer_ids"])
        L_t = int(getattr(ops.cfg, "num_hidden_layers", 1 << 30))
        if max(self.cap_layers) >= L_t and ops.rank == 0:  # a truncated engine (4-layer preflight / smoke)
            print(f"dspark: the target has {L_t} layers, the drafter reads layers {list(self.cap_layers)}: missing "
                  "captures are zeros (garbage drafts, exact tokens)", flush=True)
        self.mask_id = int(dc["mask_token_id"])
        tp = lay.attn_tp
        a = lay.attn_coords(rank)[2]
        self.tq, self.kvh = self.Hq // tp, max(self.Hkv // tp, 1)
        k0 = (a * self.Hkv // tp) if tp > self.Hkv else a * self.kvh
        D, H = self.D, self.H
        I = c["intermediate_size"]
        Is, Hs = I // tp, H // tp
        mm = NO.MM
        self.mm = mm
        dev = ops.dev
        to = lambda t: t.to(device=dev, dtype=mm)  # noqa: E731
        tof = lambda t: t.float().to(dev)  # noqa: E731
        g = src.get
        self.Lw = []
        kp, vp, kn = [], [], []
        for j in range(c["num_hidden_layers"]):
            p = f"layers.{j}."
            W = {"in": tof(g(p + "input_layernorm.weight")), "post": tof(g(p + "post_attention_layernorm.weight")),
                 "q": to(g(p + "self_attn.q_proj.weight", a * self.tq * D, (a + 1) * self.tq * D)),
                 "k": to(g(p + "self_attn.k_proj.weight", k0 * D, (k0 + self.kvh) * D)),
                 "v": to(g(p + "self_attn.v_proj.weight", k0 * D, (k0 + self.kvh) * D)),
                 "oT": to(g(p + "self_attn.o_proj.weight", None, None, a * self.tq * D, (a + 1) * self.tq * D).T
                          .contiguous()),
                 "qn": tof(g(p + "self_attn.q_norm.weight")), "kn": tof(g(p + "self_attn.k_norm.weight")),
                 "gate": to(g(p + "mlp.gate_proj.weight", a * Is, (a + 1) * Is)),
                 "up": to(g(p + "mlp.up_proj.weight", a * Is, (a + 1) * Is)),
                 "dT": to(g(p + "mlp.down_proj.weight", None, None, a * Is, (a + 1) * Is).T.contiguous())}
            self.Lw.append(W)
            kp.append(W["k"])
            vp.append(W["v"])
            kn.append(W["kn"])
        self.kp, self.vp, self.kn = kp, vp, kn
        self.fc_s = to(g("fc.weight", a * Hs, (a + 1) * Hs))
        self.hn_w = tof(g("hidden_norm.weight"))
        self.norm_w = tof(g("norm.weight"))
        V = ops.cfg.vocab_size
        vs = V // lay.lm_tp
        li = rank % lay.lm_tp
        self.w1_rep = bool(w1_rep)
        self.w1 = to(g("markov_head.markov_w1.weight") if w1_rep else  # replicated [V, r] or this rank's vocab rows
                     g("markov_head.markov_w1.weight", li * vs, (li + 1) * vs))
        self.w2s = to(g("markov_head.markov_w2.weight", li * vs, (li + 1) * vs))
        self.kt = int(kt if kt is not None else 1)  # transposed K ring [kvh, D, RT]
        self.ring_impl = "torch" if str(dev) == "cpu" else "nki"
        self._alloc_ring(ring)
        self.ring_rid = None
        self.override = None  # tests: f(rid, anchor, apos, drafts) -> drafts (forced acceptance patterns)
        self.timing: list = []  # per sampled step: host plan / launch / read-back ms (decode_bench)
        self.split = False  # bench: run ctx / layers / head as three regions (per-part synced profile)
        self.ctx_only = False  # bench: the context write only
        self.log = None
        self._t: dict = {}
        self.stats = dict(steps=0, verify=0, accepted=0, proposed=0)
        # ERGO_DSPARK_BOARD=1 (opt-in): ahead verify steps (ERGO_DSPARK_AHEAD=1) ship the drafter's position-dependent
        # inputs in state-board form (_unpack_board: base + the previous k on device) instead of V stacked variants
        self.board = os.environ.get("ERGO_DSPARK_BOARD", "0") == "1"
        self._compile()

    def _alloc_ring(self, ring=None):
        """K / V ring of RT slots incl. the scratch (the last): a multiple of 128 at the real window; RING >= window +
        8 (a verify step's slack)."""
        RT = int(ring or (self.window + 128))
        self.ring = RT - 1
        L, dev, mm = len(self.Lw), self.ops.dev, self.mm
        kshape = (self.kvh, self.D, RT) if self.kt else (RT, self.kvh, self.D)
        self.RK = [torch.zeros(*kshape, dtype=mm, device=dev) for _ in range(L)]
        self.RV = [torch.zeros(RT, self.kvh, self.D, dtype=mm, device=dev) for _ in range(L)]
        self.RP = torch.full((RT,), EMPTY, dtype=torch.long, device=dev)
        self.ring_rid = None
        self.ring_guard()

    def ring_guard(self) -> None:
        """The NKI ring kernel only for <= 128 query rows (N * gq; see __init__); beyond it, the einsums."""
        if getattr(self, "ring_impl", "torch") == "nki" and self.n * (self.tq // self.kvh) > 128:
            self.ring_impl = "torch"

    def resize(self, window: int, kt: int | None = None) -> None:
        """A different attention window / K ring layout (bench sweeps / the ring trade-off): new ring, weights kept."""
        self.RK = self.RV = self.RP = None
        self.window = int(window)
        if kt is not None:
            self.kt = int(kt)
        self._alloc_ring()

    # ------------------------------------------------------------------ regions
    def _compile(self):
        if str(self.ops.dev) == "cpu":
            self.r_spec = spec_body
            self.r_parts = (ctx_part, prop_layers, prop_head)
            return
        from libtorch_neuronx_lite.compile.native_backend import register
        be = register()
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
        self.r_spec = comp(spec_body)
        self.r_parts = tuple(comp(f) for f in (ctx_part, prop_layers, prop_head))

    def _check_warm(self, batch, rid) -> None:
        """Log LOUDLY (once per part, as NeuronOps._check_warm) a dspark step whose graphs (the target's capture /
        verify blocks + the drafter regions) the warm-up did not compile: they compile on demand now. The step's
        plain case's region parts, tagged as warm_cases tags them."""
        wk = getattr(self.ops, "warm_keys", None)
        if wk is None or not hasattr(self.ops, "shape_parts"):
            return
        from merlin.serving.ergo.neuron.engine.warmup import case
        info, seqs = batch.spec[rid], batch.seqs
        dec = [s_ for s_ in seqs if s_.n == 1]
        tag = "ahead" if info.get("ahead") else ("verify" if info.get("drafts") is not None else "track")
        if len(dec) < len(seqs):
            pre = [s_ for s_ in seqs if s_.n > 1]
            c = case("sp_prefill" if len(pre) > 1 and len({s_.rid for s_ in pre}) == 1 else "prefill", 1,
                     max(s_.n for s_ in pre), max(s_.end for s_ in pre))
        else:
            per = {}
            for s_ in dec:
                per[s_.group] = per.get(s_.group, 0) + 1
            c = case("decode", max(per.values()), 1, max(s_.end for s_ in dec), 1 if len(per) == 1 else 0)
        new = dspark_parts(self.ops, tag, self.n, c) - wk
        if new:
            wk |= new
            import logging
            logging.getLogger("ergo.service").warning("ON-DEMAND GRAPH (not warmed; compiles now): dspark %s %s %s",
                                                      tag, c["label"], sorted(new))

    def _caps(self):
        """The step's captured target-layer rows; a layer the engine does not have (a truncated engine: preflights /
        smokes run 4 layers under the C1 profile) gets zero rows: the drafts are garbage, verify rejects them, the
        tokens stay exact (no crash, no hang, no scheduler change)."""
        caps = [self.ops.caps.get(i) for i in self.cap_layers]
        if all(c is not None for c in caps):
            return caps
        ref = next((c for c in caps if c is not None), None)
        if ref is None:
            ref = torch.zeros(self.ops.a_out.shape[0] - 1, self.H, dtype=torch.float32, device=self.ops.dev)
        z = self.__dict__.get("_zcap")
        if z is None or z.shape != ref.shape or z.dtype != ref.dtype:
            z = self._zcap = torch.zeros_like(ref)
        return [c if c is not None else z for c in caps]

    def _dev(self, t):
        return t.to(self.ops.dev)

    def reset(self):
        self.RP.copy_(torch.full(self.RP.shape, EMPTY, dtype=torch.long).to(self.RP.device))
        self.ring_rid = None
        self.__dict__.pop("_prev_drafts", None)  # (pipelined verify: the last read-back step's drafts / k)
        self.__dict__.pop("_prev_k", None)
        self.__dict__.pop("_prev_kdev", None)

    # ------------------------------------------------------------------ per step (ErgoEngine._forward)
    def _plan(self, batch, rid):
        """Host plan of a step's drafter calls: per chunk (CH rows per DP group of the tracked request's rows inside
        the ring window) the packed int64 / fp32 inputs and the static (CH, S, mode); the last chunk carries the
        accept + proposal when the request's row(s) were sampled. Identical on every rank."""
        import time as _t
        t0 = _t.perf_counter()
        ops, dp, D, N = self.ops, self.ops.layout.attn_dp, self.D, self.n
        info = batch.spec[rid]
        per = {g: [] for g in range(dp)}
        for s_ in batch.seqs:
            per[s_.group].append(s_)
        rows_g, mx = {}, -1
        for g in range(dp):
            r, lst = 0, []
            for s_ in per[g]:
                if s_.rid == rid:
                    lst += [(r + i, s_.start + i) for i in range(s_.n)]
                    mx = max(mx, s_.end - 1)
                r += s_.n
            rows_g[g] = lst
        lo = mx - self.ring + 1
        rows_g = {g: [x for x in v if x[1] >= lo] for g, v in rows_g.items()}
        CH = CH_DEC if all(s_.n == 1 for s_ in batch.seqs) else CH_PRE
        nch = max((-(-len(v) // CH) for v in rows_g.values()), default=0)
        mine = rows_g.get(ops.g, [])
        samp = [s_ for s_ in batch.seqs if s_.rid == rid and s_.sample]
        ahead = bool(info.get("ahead"))  # pipelined: positions = base + the previous step's k' (on device)
        verify = info.get("drafts") is not None or ahead
        V = len(samp) if ahead else 1    # k' = 0 .. n variants of every position-dependent input
        if samp:
            nch = max(nch, 1)
        calls = []
        for c in range(nch):
            last = c == nch - 1
            mode = (2 if verify else 1) if (last and samp) else 0
            sl = mine[c * CH:(c + 1) * CH]
            bd = self.board and V > 1 and mode == 2  # state board (_board_call): no V-stacked variants built here
            Vs = 1 if bd else V
            rows = torch.zeros(CH, dtype=torch.long)
            cpos = torch.zeros(Vs, CH, dtype=torch.long)
            for q, (r, p_) in enumerate(sl):
                rows[q] = r
                cpos[:, q] = p_ + torch.arange(Vs)
            slots = torch.full((Vs, dp * CH), self.ring, dtype=torch.long)
            newpos = torch.full((Vs, dp * CH), EMPTY, dtype=torch.long)
            for v in range(Vs):
                for g in range(dp):
                    for q, (_, p_) in enumerate(rows_g[g][c * CH:(c + 1) * CH]):
                        slots[v, g * CH + q], newpos[v, g * CH + q] = (p_ + v) % self.ring, p_ + v
            S = 1
            prow = torch.zeros(1, dtype=torch.long)
            drafts = torch.zeros(1, dtype=torch.long)
            qpos = torch.zeros(1, N, dtype=torch.long)
            if mode:
                Ts = _bucket(max(len(v) for v in ops.samp.values()) or 1)
                gi = {g: (g if dp > 1 else 0) for g in range(dp)}
                where = {(sq.rid, g): gi[g] * Ts + j for g, v in ops.samp.items() for j, sq in enumerate(v)}
                pieces = sorted(samp, key=lambda s_: s_.start)
                if mode == 2:
                    S = len(pieces)
                    prow = torch.tensor([where[(rid, s_.group)] for s_ in pieces], dtype=torch.long)
                    drafts = torch.tensor((list(info["drafts"])[:S - 1] if not ahead else [0] * (S - 1)) or [0],
                                          dtype=torch.long)  # (ahead: the previous step's, on device)
                    p0 = pieces[0].start
                    qpos = None if bd else torch.stack([torch.stack([torch.arange(p0 + v + k + 1, p0 + v + k + 1 + N)
                                                                     for k in range(S)]) for v in range(V)])  # [V,S,N]
                else:
                    last_s = max(samp, key=lambda s_: s_.end)
                    prow = torch.tensor([where[(rid, last_s.group)]], dtype=torch.long)
                    qpos = torch.arange(last_s.end, last_s.end + N).view(1, N)
            if bd:  # the state-board form of the ahead step (_unpack_board)
                calls.append(self._board_call(rows, rows_g, sl, c, pieces, prow, drafts, CH=CH, S=S, V=V))
                continue
            ccos, csin = neox_tables(cpos.reshape(-1), D, self.theta)
            qcos, qsin = neox_tables(qpos.reshape(-1), D, self.theta)
            ip = torch.cat([rows, slots.reshape(-1), newpos.reshape(-1), prow, drafts, qpos.reshape(-1)])
            fp = torch.cat([ccos.reshape(-1), csin.reshape(-1), qcos.reshape(-1), qsin.reshape(-1)])
            calls.append((ip, fp, dict(CH=CH, S=S, mode=mode, **(dict(V=V) if V > 1 else {}))))
        self._t["plan_ms"] = (_t.perf_counter() - t0) * 1e3
        return calls

    def _board_call(self, rows, rows_g, sl, c, pieces, prow, drafts, *, CH: int, S: int, V: int):
        """An ahead verify chunk's inputs in state-board form (ERGO_DSPARK_BOARD=1, `_unpack_board`): the k' = 0 base
        positions / ring slots once and a RoPE span table of board_width(N, V) rows, instead of V stacked variants of
        every position-dependent input (host build and H2D bytes O(1) in V instead of O(V))."""
        dp, D, N, ring = self.ops.layout.attn_dp, self.D, self.n, self.ring
        lo = pieces[0].start
        W = board_width(N, V)
        sb = torch.full((dp * CH,), ring, dtype=torch.long)
        nb = torch.full((dp * CH,), EMPTY, dtype=torch.long)
        for g in range(dp):
            for q, (_, p_) in enumerate(rows_g[g][c * CH:(c + 1) * CH]):
                sb[g * CH + q], nb[g * CH + q] = p_ % ring, p_
        coff = torch.full((CH,), -1, dtype=torch.long)
        for q, (_, p_) in enumerate(sl):
            assert 0 <= p_ - lo <= V - 1, ("board: a context row outside the verify block", p_, lo, V)
            coff[q] = p_ - lo
        qb = torch.arange(lo + 1, lo + 1 + N, dtype=torch.long)
        qoff = torch.arange(1, 1 + N, dtype=torch.long)
        tc, ts = neox_tables(torch.cat([torch.arange(lo, lo + W - 1), torch.zeros(1, dtype=torch.long)]), D,
                             self.theta)
        ip = torch.cat([rows, sb, nb, prow, drafts, qb, coff, qoff])
        fp = torch.cat([tc.reshape(-1), ts.reshape(-1)])
        return ip, fp, dict(CH=CH, S=S, mode=2, V=V, board=True)

    def launch(self, eng, batch, step, pair, prev=None):
        """Launch the step's drafter region(s) on the device head pair (no host wait): -> handle for after_step.
        prev: an ahead verify step's (pipelined) previous-step output [drafts | k' | g] on device (SpecPending.dev_out):
        it selects the k'-variant inputs and holds the drafts this step verifies."""
        import time as _t
        self._t = {}
        rid = next(iter(batch.spec))
        if not any(s_.rid == rid for s_ in batch.seqs):
            return None
        if rid != self.ring_rid:
            self.reset()
            self.ring_rid = rid
        calls = self._plan(batch, rid)
        self._check_warm(batch, rid)
        t0 = _t.perf_counter()
        ops = self.ops
        caps = self._caps()
        out = meta = None
        for ip, fp, meta in calls:
            if self.ctx_only:  # bench: the context write alone (no accept / proposal)
                meta = dict(meta, mode=0)
            V = meta.get("V", 1)
            assert V == 1 or prev is not None, "an ahead verify step needs the previous step's drafter output"
            pv = prev if V > 1 else None
            ipd, fpd = self._dev(ip), self._dev(fp)
            kw = dict(dp=ops.layout.attn_dp, N=self.n, eps=self.eps, kvh=self.kvh, D=self.D, mm=self.mm)
            rk = dict(rimpl=self.ring_impl) if self.ring_impl != "torch" else {}
            if self.split:  # bench / attribution: the three parts as their own regions (synced profile per part)
                c_, l_, h_ = self.r_parts
                vkw = dict(V=V, **({"board": True} if meta.get("board") else {})) if V > 1 else {}
                ops._timed("dspark_ctx", c_, caps, ipd, fpd, self.fc_s, self.hn_w, self.kp, self.vp, self.kn,
                           self.RK, self.RV, self.RP, pv, CH=meta["CH"], S=meta["S"], ag=ops.coll.ag, **vkw, **kw)
                if not meta["mode"]:
                    out = torch.zeros(self.n + 1 + meta["S"], dtype=torch.long)
                    continue
                x_, kg_, e_ = ops._timed("dspark_layers", l_, ipd, fpd, pair, self.Lw, ops.emb, ops.vlo, self.w1,
                                         self.RK, self.RV, self.RP, pv, CH=meta["CH"], S=meta["S"],
                                         mode=meta["mode"], world=ops.layout.world, mask_id=self.mask_id,
                                         window=self.window, tq=self.tq, ar=ops.coll.ar, **vkw, **rk, **kw)
                out = ops._timed("dspark_head", h_, x_, kg_, e_, self.norm_w, ops.out, self.w1, self.w2s, ops.vlo,
                                 N=self.n, world=ops.layout.world, eps=self.eps, mm=self.mm, ag=ops.coll.ag,
                                 w1rep=self.w1_rep)
                continue
            out = ops._timed("dspark_spec", self.r_spec, caps, ipd, fpd, pair, self.fc_s,
                             self.hn_w, self.kp, self.vp, self.kn, self.Lw, self.norm_w, ops.emb, ops.vlo, ops.out,
                             self.w1, self.w2s, self.RK, self.RV, self.RP, pv, world=ops.layout.world,
                             mask_id=self.mask_id, window=self.window, tq=self.tq, ar=ops.coll.ar, ag=ops.coll.ag,
                             **rk, **dict(kw, **meta))
        self._t["launch_ms"] = (_t.perf_counter() - t0) * 1e3
        self._t["calls"] = len(calls)
        if not calls:
            return None
        ex = {}
        if meta["mode"]:  # the sampled pieces' rows in the head pair (SpecPending reads its own pair back later)
            Ts = _bucket(max(len(v) for v in ops.samp.values()) or 1)
            dp = ops.layout.attn_dp
            where = {(sq.rid, g): (g if dp > 1 else 0) * Ts + j for g, v in ops.samp.items() for j, sq in enumerate(v)}
            rows = sorted((s_ for s_ in batch.seqs if s_.rid == rid and s_.sample), key=lambda s_: s_.start)
            ex["prow"] = [where[(rid, s_.group)] for s_ in rows]
            ex["kprev"] = int(prev[self.n]) if (prev is not None and str(ops.dev) == "cpu") else None
            if str(ops.dev) == "cpu" and (self.log is not None or self.override is not None):
                self._host_hooks(batch, rid, meta, rows, out, ex["kprev"] or 0)
        return (rid, out, meta, ex)

    def _host_hooks(self, batch, rid, meta, rows, out, kprev: int) -> None:
        """CPU tests: log the drafter's own proposal (parity with draft_ref) and apply `override` (oracle drafts) IN
        the step's output, so the next step consumes them on device too (pipelined verify) and the host reads them."""
        N = self.n
        res = out.tolist()
        k, g = res[N], res[N + 1:N + 1 + meta["S"]]
        anchor = g[k] if meta["mode"] == 2 else g[0]
        apos = rows[0].start + kprev + k + 1 if meta["mode"] == 2 else rows[-1].end
        drafts = [int(x) for x in res[:N]]
        if self.log is not None:
            self.log.append((rid, int(anchor), apos, list(drafts)))
        if self.override is not None:
            out[:N] = torch.tensor(list(self.override(rid, int(anchor), apos, drafts))[:N], dtype=out.dtype)

    def after_step(self, eng, batch, step, toks: dict, h=None, pair=None) -> dict:
        """After the target's tokens (host): read the drafter's output back -> {rid: SpecOut(tokens, drafts)} for the
        tracked request when sampled; other rids as `toks`. pair: the step's head pair (SpecPending: the pieces'
        tokens from it; else from ops.pieces, set by the synchronous head read-back)."""
        import time as _t
        out = dict(toks)
        if h is None:
            return out
        rid, dev_out, meta, ex = h
        if not meta["mode"]:
            return out
        t0 = _t.perf_counter()
        res = dev_out.cpu().tolist()
        self._t["readback_ms"] = (_t.perf_counter() - t0) * 1e3
        N, S = self.n, meta["S"]
        drafts, k_dev, g_dev = res[:N], res[N], res[N + 1:N + 1 + S]
        info = batch.spec[rid]
        ahead = bool(info.get("ahead"))
        rows = sorted((s_ for s_ in batch.seqs if s_.rid == rid and s_.sample), key=lambda s_: s_.start)
        if meta["mode"] == 2:
            if pair is None:
                tokens = [int(self.ops.pieces[(rid, s_.group)]) for s_ in rows]
            else:
                pr = pair.cpu().view(self.ops.layout.world, -1, 2)
                tokens = [int(pr[int(pr[:, r, 0].argmax()), r, 1]) for r in ex["prow"]]  # (host tie rule)
            vd = info["drafts"] if not ahead else self.__dict__.get("_prev_drafts", [])
            k = accept_len(list(vd)[:S - 1], tokens)
            self.stats["verify"] += 1
            self.stats["accepted"] += k
            kh = self.stats.setdefault("k_hist", {})
            kh[k] = kh.get(k, 0) + 1
        else:
            tokens, k = [int(toks[rid])], 0
        if tokens != [int(x) for x in g_dev] or k != k_dev:  # device accept != host (a tie-break): drafts are then
            self.stats["accept_mismatch"] = self.stats.get("accept_mismatch", 0) + 1  # from another anchor
        self.stats["steps"] += 1
        if ahead:
            self.stats["ahead"] = self.stats.get("ahead", 0) + 1
        kprev = self.__dict__.get("_prev_k", 0) if ahead else 0
        anchor, apos = tokens[k], (rows[0].start + kprev + k + 1 if meta["mode"] == 2 else rows[-1].end)
        drafts = [int(x) for x in drafts]
        self._prev_drafts, self._prev_k = drafts, k
        self._prev_kdev = int(k_dev)  # (the device's k: rank-uniform without any host history; _resolve_ahead)
        self.stats["proposed"] += len(drafts)
        self.timing.append(dict(self._t))
        out[rid] = SpecOut(tokens, drafts)
        return out


class SpecPending:
    """A spec step launched without reading it back (step pipelining, INTERFACES "Pipelined DSPARK verify"):
    .result() -> {rid: SpecOut(tokens, drafts)} (reads the head pair and the drafter output back; Drafter.after_step);
    .dev_out = the drafter output on device ([drafts | k | g]), which an ahead verify step consumes (its token ids,
    its k-variant indices and the drafts it verifies); .pair / .index as HeadPending (plain [FEED] rows)."""

    def __init__(self, drafter, eng, batch, step, hp, h):
        self.drafter, self.eng, self.batch, self.step, self.hp, self.h = drafter, eng, batch, step, hp, h
        self.pair, self.index = hp.pair, hp.index
        self.dev_out = h[1] if (h is not None and isinstance(h[2], dict) and h[2].get("mode") == 2) else None
        self._res = None

    def result(self) -> dict:
        if self._res is None:
            toks = self.hp.result()
            self._res = self.drafter.after_step(self.eng, self.batch, self.step, toks, self.h, pair=self.pair)
            self.hp = self.h = self.eng = None
        return self._res


DEFAULT_WINDOW = 0  # the drafter's attention window (ring) unless ERGO_DSPARK_WINDOW says otherwise; 0 = the
# checkpoint's trained 32768. Long contexts (CPU, ~13.8k-token tool outputs, n = 3): tau 3.237 at the full window,
# 3.131 / 3.056 / 2.938 at 8192 / 4096 / 2048. Device: with attn's NKI ring kernel the window is nearly free (j353 /
# j355, drafter per step: 2.81 ms at 4096, 3.23 ms at 32768; the einsum ring cost ~9 ms more at 32k, j338), so the
# trained window gives the most tokens per ms (docs/perf/dspark.md section 10).


def default_window(trained: int) -> int:
    w = int(os.environ.get("ERGO_DSPARK_WINDOW", DEFAULT_WINDOW))
    return min(w, trained) if w > 0 else trained


def attach(ops, n: int = 3, src=None, ring: int | None = None, window: int | None = None,
           w1_rep: bool = False) -> Drafter:
    """Load the drafter shard onto this rank's ops (`ops.dspark`); src: CheckpointSource / DictSource; window: the
    attention window (default `default_window`: 4096, env ERGO_DSPARK_WINDOW)."""
    d = Drafter(ops, src or CheckpointSource(), n=n, ring=ring, window=window, w1_rep=w1_rep)
    ops.dspark = d
    return d


# ------------------------------------------------------------------------------------------------ warm-up (warmup.py)
def dspark_parts(ops, tag: str, n: int, plain: dict) -> set:
    """The warm-up parts a tracked step of `plain`'s shape adds (tag: "verify" / "ahead" / "track"): block regions
    (decode, block prefill) carry the drafter's captures as outputs -> the plain case's region parts, tagged; per-layer
    prefill regions are the plain graphs (a capture is a region output kept by the host) -> only the drafter's
    context-write regions at the step's row bucket R are new."""
    att, R, _, blk = ops.shape_key(plain)
    if att[0] == "pre" and blk[1] <= 1:
        return {repr(("dspark", tag, n, "drafter", R))}
    return {repr(("dspark", tag, n, x)) for x in ops.shape_parts(plain)}


def warm_cases(prof, ops, groups: int, ctx: list, plan: list | None = None) -> list:
    """Warm-up cases for the dspark graphs (when a drafter is attached): a verify block (N + 1 pieces, one per group,
    with a ring sync), the tracked request's plain decode row alone (Br 1) and next to other groups' rows (Br = Bt),
    and its prefill steps: a mirror of the B = 1 prefill / SP prefill cases of the plain `plan` that add a part
    (dspark_parts: block regions with the captures, or the drafter's context-write regions at a new row bucket; j354:
    SP tails must not compile on demand) or, without a plan, the SP prefill at the full chunk. Drafter._check_warm
    logs any step whose parts are not warmed."""
    d = getattr(ops, "dspark", None)
    if d is not None and getattr(d, "max_track", 0):  # batched DSPARK (C32): its own cases
        from .batch_drafter import warm_cases_b
        return warm_cases_b(prof, ops, groups, ctx, plan=plan)
    if d is None or groups < 2:
        return []
    cx = max(ctx[0] if ctx else 1024, 1024)
    dec = dict(kind="decode", B=1, n=1, ctx=cx)
    out = [dict(kind="spec_verify", B=1, n=1, ctx=cx, label=f"spec_verify-N{d.n}-ctx{cx}", tag="verify", plain=dec),
           dict(kind="spec_decode", B=1, n=1, ctx=cx, label=f"spec_decode-ctx{cx}", tag="track",
                plain=dict(dec, ng=1)),
           dict(kind="spec_decode_all", B=1, n=1, ctx=cx, label=f"spec_decode_all-ctx{cx}", tag="track", plain=dec)]
    if plan:
        for c in plan:
            if c.get("kind") in ("prefill", "sp_prefill") and c.get("B") == 1:
                pc = {k: v for k, v in c.items() if k in ("kind", "B", "n", "ctx", "ng", "label")}
                out.append(dict(kind="spec_mirror", B=1, n=c["n"], ctx=c["ctx"], label="spec_" + c["label"],
                                tag="track", plain=pc))
    else:
        out.append(dict(kind="spec_prefill", B=1, n=prof.prefill_chunk, ctx=groups * prof.prefill_chunk,
                        label=f"spec_prefill-n{prof.prefill_chunk}", tag="track",
                        plain=dict(kind="sp_prefill", B=1, n=prof.prefill_chunk, ctx=groups * prof.prefill_chunk)))
    if os.environ.get("ERGO_DSPARK_AHEAD", "0") == "1":  # pipelined verify: the ahead step's graphs (k-variant
        out.append(dict(kind="spec_ahead", B=1, n=1, ctx=cx, label=f"spec_ahead-N{d.n}-ctx{cx}", tag="ahead",
                        plain=dec))  # blocks, spec-fed first block, V-variant drafter region)
    covered, res = set(), []
    for c in out:  # outputs / drafter regions (tagged: separate warm-up cases); greedy by new parts, as the plain plan
        parts = dspark_parts(ops, c["tag"], d.n, c["plain"])
        if parts - covered or c["kind"] in ("spec_verify", "spec_ahead"):
            covered |= parts
            c["key"] = repr(("dspark", c["tag"], d.n) + tuple(ops.shape_key(c["plain"])))
            c["dups"], c["parts"] = [], sorted(parts)
            res.append(c)
    return res


def warm_ahead(engine, c: dict, step: int, groups: int, global_pages: int, local_pages: int, cp: int = 1):
    """Warm-up of a "spec_ahead" case: a verify step launched without read-back, then the ahead verify step fed from
    it (its k-variant block graphs, spec-fed first block and V-variant drafter region), both read back."""
    n = engine.ops.dspark.n
    S = min(groups, n + 1)
    b0 = bench_verify_batch(c["ctx"], S, n, step, groups, global_pages, local_pages, cp)
    h0 = engine.forward(b0, sync=False)
    b1 = bench_verify_batch(c["ctx"], S, n, step + 1, groups, global_pages, local_pages, cp, feed=step)
    h1 = engine.forward(b1, feed=h0, sync=False)
    h0.result()
    return h1.result()


def warm_batch(c: dict, step: int, groups: int, global_pages: int, local_pages: int, cp: int = 1, smap=None):
    """The StepBatch of a warm_cases case (garbage contents; the pools and the ring are reset after warm-up)."""
    if c["kind"].startswith("specb_"):  # batched DSPARK (batch_drafter.warm_cases_b)
        from .batch_drafter import warm_batch_b
        return warm_batch_b(c, step, groups, global_pages, local_pages, cp, smap=smap)
    from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, SeqRows, StepBatch, window_first_page
    if c["kind"] == "spec_mirror":  # the plain case's batch, its rid 0 tracked
        from merlin.serving.ergo.neuron.engine.warmup import make_batch
        b = make_batch(c["plain"], step, groups, global_pages, local_pages, cp)
        b.spec = {0: {"n": 3, "drafts": None}}
        return b
    gp, lp = max(1, global_pages - 1), max(1, local_pages - 1)
    ctx = c["ctx"]
    npg = -(-ctx // PAGE)
    gpages = [((j // cp) % gp) * cp + j % cp for j in range(npg)]
    ops = [[] for _ in range(groups)]
    if c["kind"] == "spec_prefill":
        n = c["n"]
        lbase = window_first_page(0)
        seqs = [SeqRows(0, g, g * n, [3] * n, gpages[:((g + 1) * n - 1) // PAGE + 1], lbase,
                        [(lbase + i) % lp for i in range((ctx - 1) // PAGE - lbase + 1)], g == groups - 1)
                for g in range(groups)]
        b = StepBatch(step, "prefill", seqs, ops)
        b.spec = {0: {"n": 3, "drafts": None}}
        return b
    if c["kind"] in ("spec_decode", "spec_decode_all"):  # the tracked rid 0 in group 0 (+ rids 1.. in the others)
        p = ctx - 1
        lbase = window_first_page(p)
        ng = groups if c["kind"] == "spec_decode_all" else 1
        b = StepBatch(step, "decode", [SeqRows(g, g, p, [3], gpages, lbase,
                                               [(lbase + i + 7 * g) % lp for i in range(p // PAGE - lbase + 1)], True)
                                       for g in range(ng)], ops)
        b.spec = {0: {"n": 3, "drafts": None}}
        return b
    N = min(groups - 1, 3)
    p = ctx - N - 1
    lbase, last = window_first_page(p), (p + N) // PAGE
    seqs = [SeqRows(0, t, p + t, [3], gpages, lbase, [(lbase + i + 7 * t) % lp for i in range(last - lbase + 1)], True)
            for t in range(N + 1)]
    idx = list(range(window_first_page(p), (p - 1) // PAGE + 1))
    moves = {t: [(j % lp, (j + 7 * t) % lp) for j in idx] for t in range(1, N + 1)}
    for lst in ops:
        lst.append(("lsync", 0, moves))
    b = StepBatch(step, "decode", seqs, ops)
    b.spec = {0: {"n": 3, "drafts": [3] * N}}
    return b


def bench_verify_batch(ctx: int, S: int, n: int, step: int, groups: int, global_pages: int, local_pages: int,
                       cp: int = 1, feed: int = 0):
    """decode_bench (bench key "dspark"): a verify block of S tokens of one request (rid 0) whose anchor sits at
    position ctx - 1, piece t in DP group t, drafts [3] * (S - 1) (garbage KV: timing only). feed = a step id: the
    pipelined ahead verify step fed by that step (tokens [FEED], positions + its k on device; pages cover the largest
    variant)."""
    from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, SeqRows, StepBatch, window_first_page
    from merlin.serving.ergo.neuron.engine.neuron_ops import FEED
    gp, lp = max(1, global_pages - 1), max(1, local_pages - 1)
    assert 1 <= S <= groups
    p = ctx - 1
    top = p + S + (S - 1 if feed else 0)
    npg = -(-top // PAGE)
    gpages = [((j // cp) % gp) * cp + j % cp for j in range(npg)]
    lbase, last = window_first_page(p), (top - 1) // PAGE
    seqs = [SeqRows(0, t, p + t, [FEED] if feed else [3], gpages, lbase,
                    [(lbase + i + 7 * t) % lp for i in range(last - lbase + 1)], True) for t in range(S)]
    return StepBatch(step, "decode", seqs, [[] for _ in range(groups)], feed=feed,
                     spec={0: {"n": n, "ahead": True}} if feed else {0: {"n": n, "drafts": [3] * (S - 1)}})
