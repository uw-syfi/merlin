"""Batched DSPARK drafter for concurrent requests (C32: profile dspark_batch, default 0 = off; docs/perf/dspark.md
section 12). The scheduler half is scaffold's BatchSpecScheduler (ergo/service/spec_batch.py).

One draft-KV ring SLOT per tracked rid: `max_track` slots of RS = window + 128 positions each (position p at slot
offset p % (RS - 1); the slot's last position is its scratch), flattened into Drafter's ring tensors (K [kvh, D,
max_track * RS] with kt 1, V [max_track * RS, kvh, D], stored positions RP [max_track * RS]). One region per step and
chunk (`spec_body_b`):
- the context write of every tracked rid's rows in the step (target layers' outputs -> K / V at its slot), CH rows per
  DP group per call (a bucket of the step's tracked rows per group), as Drafter's `_ctx_write`;
- when any tracked rid has sampled rows (the last chunk): the batched accept + proposal for B rids (bucketed; padding
  rids repeat row 0 and never reach the host). Per rid S = n + 1 rows of the head pair: a verify block's pieces, or
  its one sampled row repeated with drafts -1 (k = 0). k = the leading drafts equal to the target's tokens; the block
  [g[k], <mask> x N - 1] at the rid's positions runs the draft layers against the rid's own slot (`prop_layers_b`);
  the LM head and the N sequential Markov steps run for all B at once, the ids riding every world gather
  (`prop_head_b`) -> int64 [B, N + 1 + S] = [drafts | k | g] per rid.
Verify pieces sit in their rid's OWN DP group as consecutive one-token decode rows: the target's block=1 decode path
writes every row's K / V before any row reads, so no gathered write / lsync is needed (unlike C1's SP verify).
Pipelining is off for batched steps (the scheduler declines schedule_ahead)."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from .accept import FORCE, SpecOut, accept_len, device_drafts
from .drafter import AG_ALIGN, BIG, CH_PRE, EMPTY, Drafter, _bucket, _ctx_kv, _ctx_write, _neox, _pad_zero, _rms, \
    neox_tables

# ERGO_DSPARK_RING8=1 (default off; lead: an HBM lever if C32 is tight): FP8 (E4M3) draft rings with one fp32 scale per
# token and KV head (kvquant, from the bf16 K / V the bf16 ring stores: no batch-composition noise), dequantized on read.
# Rings 346 -> ~180 MB per rank at 32 slots x window 4096.
RING8 = os.environ.get("ERGO_DSPARK_RING8", "0") == "1"


def _put8(P, dim, slot, x8):
    """FP8 rows into an FP8 ring (device: float8 index_copy, as cp_attn's KV8_STORE "f8"; CPU: uint8 views)."""
    if P.dtype == x8.dtype and P.device.type != "cpu":
        P.index_copy_(dim, slot, x8)
    else:
        P.view(torch.uint8).index_copy_(dim, slot, x8.view(torch.uint8))


def _f8(P):
    return (P if P.dtype == torch.float8_e4m3fn else P.view(torch.float8_e4m3fn)).float()


def _ring_write8(kv, RK, RV, slots):
    """kv [dp * CH, L, 2, kvh, D] (bf16) -> FP8 rings: RK[j] = (K8 [kvh, D, T] | [T, kvh, D], Ks [kvh, T] | [T, kvh]),
    RV[j] = (V8 [T, kvh, D], Vs [T, kvh])."""
    from merlin.serving.ergo.neuron.engine.kvquant import quantize
    for j in range(len(RK)):
        (K8, Ks), (V8, Vs) = RK[j], RV[j]
        k8, ks = quantize(kv[:, j, 0])                                           # [n, kvh, D], [n, kvh]
        v8, vs = quantize(kv[:, j, 1])
        if K8.dim() == 3 and K8.shape == V8.shape:                               # kt 0: [T, kvh, D]
            _put8(K8, 0, slots, k8)
            Ks.index_copy_(0, slots, ks)
        else:                                                                    # kt 1: [kvh, D, T]
            _put8(K8, 2, slots, k8.permute(1, 2, 0).contiguous())
            Ks.index_copy_(1, slots, ks.t().contiguous())
        _put8(V8, 0, slots, v8)
        Vs.index_copy_(0, slots, vs)

B_BUCKETS = (1, 2, 4, 8, 16, 32, 64)


def _bb(n: int) -> int:
    return next(b for b in B_BUCKETS if b >= max(1, n))


# ------------------------------------------------------------------------------------------------ region bodies
def ctx_part_b(caps, ip, fp, fc_s, hn_w, kp, vp, kn, RK, RV, RP, *, CH: int, dp: int, eps: float, kvh: int, D: int,
               mm, ag, scratch: int = -1):
    """The context write of one chunk: ip = [rows CH | slots dp*CH | newpos dp*CH] (global ring indices),
    fp = [ccos CH*D | csin CH*D] of this group's rows."""
    rows, slots, newpos = ip[0:CH], ip[CH:CH + dp * CH], ip[CH + dp * CH:CH + 2 * dp * CH]
    ccos, csin = fp[0:CH * D].view(CH, D), fp[CH * D:2 * CH * D].view(CH, D)
    if isinstance(RK[0], (tuple, list)):  # FP8 rings (RING8)
        kv = _pad_zero(_ctx_kv(caps, rows, ccos, csin, fc_s, hn_w, kp, vp, kn, eps=eps, kvh=kvh, D=D, mm=mm, ag=ag,
                               dt=mm), newpos)
        _ring_write8(kv, RK, RV, slots)
        RP.index_copy_(0, slots, newpos)
        return RP
    _ctx_write(caps, rows, slots, newpos, ccos, csin, fc_s, hn_w, kp, vp, kn, RK, RV, RP, eps=eps, kvh=kvh, D=D, mm=mm,
               ag=ag, scratch=scratch)
    return RP


def accept_b(pair, prow, dr, *, world: int, B: int, S: int):
    """Batched device accept: pair [world * T * 2] at the S head rows of each of B rids (prow [B * S]) ->
    g [B, S] (target argmax, lowest rank on ties), k [B] (leading drafts dr [B, S - 1] matching g), and
    anchors g[b, k]. A short block (n_i < S - 1) arrives padded with its last row and drafts past n_i = -1,
    so k <= n_i. FORCE in dr counts as a match (accept.py, forced acceptance)."""
    dev = prow.device
    pr = pair.view(world, -1, 2).index_select(1, prow)                          # [world, B*S, 2]
    vals, ids = pr[..., 0], pr[..., 1]
    m = vals.max(dim=0).values
    sh = torch.arange(world, device=dev, dtype=torch.float32).view(world, 1).expand(world, B * S)
    best = torch.where(vals == m.view(1, -1), sh, torch.full_like(sh, BIG)).min(dim=0).values.long()
    g = ids.gather(0, best.view(1, -1)).view(B, S).long()
    alive = torch.ones(B, dtype=torch.long, device=dev)
    k = torch.zeros(B, dtype=torch.long, device=dev)
    for i in range(S - 1):
        alive = alive * ((dr[:, i] == g[:, i]).long() + (dr[:, i] == FORCE).long())
        k = k + alive
    anchor = g.gather(1, k.view(B, 1)).view(B)
    return g, k, anchor


def _draft_mlp(x, W, eps, mm, ar, ag, axis: str, dpn: int, gsel):
    """x [rows, H] + the draft layer's MLP. axis "world": a rank holds 1 / world of the MLP, so with DP-local slots
    (gsel: this rank's group) every group's rows are all-gathered over attn_dp, the fp32 partials reduced over the world
    and the group's own rows kept. axis "attn_tp": 1 / attn_tp of it, this group's rows only."""
    h = _rms(x, W["post"], eps).to(mm)
    local = gsel is not None and axis == "world"
    if local:
        h = ag(h.contiguous(), "attn_dp").reshape(dpn * x.shape[0], -1)
    a = F.silu((h @ W["gate"].T).float()) * (h @ W["up"].T).float()
    y = ar((a.to(mm) @ W["dT"]).float(), axis)
    if local:
        y = y.reshape(dpn, x.shape[0], -1).index_select(0, gsel).reshape(x.shape[0], -1)
    return x + y


def prop_layers_b(ipb, fpb, pair, Lw, emb, vlo, w1, RK, RV, RP, *, B: int, S: int, N: int, RS: int, world: int,
                  mask_id: int, eps: float, window: int, tq: int, kvh: int, D: int, mm, ar, bl: int = 0, dpn: int = 1,
                  ag=None, rimpl: str = "torch", mlp_axis: str = "world"):
    """Batched accept + draft layers. ipb = [prow B*S | drafts B*(S-1) | qpos B*S*N | slot B (| group 1)] (int64),
    fpb = [qcos B*S*N*D | qsin B*S*N*D] -> (x [B*N, H] fp32, kg [B, 1 + S] int64, e [B, r] fp32).
    bl > 0: DP-local slots (B = dpn * bl rows, group-major): accept + embedding run globally, the draft layers run
    this group's bl rows (ipb's last entry: the group) against its own bl-slot ring in place, then x is all-gathered
    over attn_dp for the vocab-sharded head. rimpl "nki" (DP-local bf16 kt=1 rings): the ring attention as ring_b's
    kernel, else torch einsums."""
    o = 0
    prow = ipb[o:o + B * S]; o += B * S
    dr = ipb[o:o + B * (S - 1)].view(B, S - 1); o += B * (S - 1)
    qall = ipb[o:o + B * S * N].view(B, S, N); o += B * S * N
    slot = ipb[o:o + B]; o += B
    qcos_all = fpb[0:B * S * N * D].view(B, S, N, D)
    qsin_all = fpb[B * S * N * D:2 * B * S * N * D].view(B, S, N, D)
    dev = ipb.device
    g, k, anchor = accept_b(pair, prow, dr, world=world, B=B, S=S)
    qpos = qall.gather(1, k.view(B, 1, 1).expand(B, 1, N)).view(B, N)
    qcos = qcos_all.gather(1, k.view(B, 1, 1, 1).expand(B, 1, N, D)).view(B, N, D)
    qsin = qsin_all.gather(1, k.view(B, 1, 1, 1).expand(B, 1, N, D)).view(B, N, D)
    apos = qpos[:, 0]
    ids_q = torch.cat([anchor.view(B, 1), torch.full((B, N - 1), mask_id, dtype=torch.long, device=dev)], 1).view(-1)
    loc = ids_q - vlo
    ok = (loc >= 0) & (loc < emb.shape[0])
    x = emb.index_select(0, torch.where(ok, loc, torch.zeros_like(loc))).float() * ok[:, None].float()
    H = x.shape[1]
    if w1.shape[0] == emb.shape[0]:  # vocab-sharded markov_w1: the anchors' rows ride the embedding's all-reduce
        la, oka = loc.view(B, N)[:, 0], ok.view(B, N)[:, 0]
        e = w1.index_select(0, torch.where(oka, la, torch.zeros_like(la))).float() * oka[:, None].float()
        xe = ar(torch.cat([x.reshape(-1), e.reshape(-1)]), "world")
        x, e = xe[:B * N * H].view(B * N, H), xe[B * N * H:].view(B, -1)
    else:
        x = ar(x, "world")
        e = w1.index_select(0, anchor).float()
    kg = torch.cat([k.view(B, 1), g], dim=1)
    Bg, gsel = B, None
    if bl:  # DP-local slots: slice this group's bl rows (row g * bl + j = local slot j) on its own bl-slot ring
        gsel = ipb[o:o + 1]
        sel = lambda t: t.reshape(dpn, bl, *t.shape[1:]).index_select(0, gsel).reshape(bl, *t.shape[1:])  # noqa: E731
        x = sel(x.view(B, N, H)).reshape(bl * N, H)
        qpos, qcos, qsin, apos = sel(qpos), sel(qcos), sel(qsin), sel(apos)
        B = bl
        RPs = RP.view(bl, RS)
    else:
        RPs = RP.view(-1, RS).index_select(0, slot)                               # [B, RS] the rids' slots
    mring = (RPs[:, None, :] < apos[:, None, None]) & (RPs[:, None, :] > qpos[:, :, None] - window)  # [B, N, RS]
    mblk = torch.ones(N, N, dtype=torch.bool, device=dev).tril()
    mask = torch.cat([mring, mblk.view(1, N, N).expand(B, N, N)], dim=2)          # [B, N, RS + N]
    gq = tq // kvh
    scale = 1.0 / math.sqrt(D)
    for j, W in enumerate(Lw):
        h = _rms(x, W["in"], eps).to(mm)
        q = _neox(_rms((h @ W["q"].T).float().view(B, N, tq, D), W["qn"], eps), qcos, qsin)
        kk = _neox(_rms((h @ W["k"].T).float().view(B, N, kvh, D), W["kn"], eps), qcos, qsin)
        v = (h @ W["v"].T).float().view(B, N, kvh, D)
        qg = q.view(B, N, kvh, gq, D)
        if rimpl == "nki":
            from .ring_b import ring_attn_b
            oo = ring_attn_b(qg, RK[j], RV[j], RP, kk, v, apos, qpos, window, scale)
            x = _draft_mlp(x + ar((oo.reshape(B * N, tq * D).to(mm) @ W["oT"]).float(), "attn_tp"), W, eps, mm, ar, ag,
                           mlp_axis, dpn, gsel)
            continue
        if bl:  # DP-local BF16 rings: row j reads local slot j directly (no index_select copy)
            if RK[j].shape != RV[j].shape:
                Kb = RK[j].view(kvh, D, bl, RS).permute(2, 0, 1, 3)
                ring_sc = torch.einsum("bnkgd,bkdt->bkgnt", qg.to(mm), Kb).float()
            else:
                Kb = RK[j].view(bl, RS, kvh, D)
                ring_sc = torch.einsum("bnkgd,btkd->bkgnt", qg.to(mm), Kb).float()
            Vb = RV[j].view(bl, RS, kvh, D)
        elif isinstance(RK[j], (tuple, list)):  # FP8 rings: the rids' slots dequantized (per-token scales)
            (K8, Ks), (V8, Vs) = RK[j], RV[j]
            if K8.shape == V8.shape:  # kt 0
                Kb = (_f8(K8.view(-1, RS, kvh, D).index_select(0, slot)) *
                      Ks.view(-1, RS, kvh).index_select(0, slot)[..., None]).to(mm)            # [B, RS, kvh, D]
                ring_sc = torch.einsum("bnkgd,btkd->bkgnt", qg.to(mm), Kb).float()
            else:
                Kb = (_f8(K8.view(kvh, D, -1, RS).index_select(2, slot).permute(2, 0, 1, 3)) *
                      Ks.view(kvh, -1, RS).index_select(1, slot).permute(1, 0, 2)[:, :, None, :]).to(mm)
                ring_sc = torch.einsum("bnkgd,bkdt->bkgnt", qg.to(mm), Kb).float()
            Vb = (_f8(V8.view(-1, RS, kvh, D).index_select(0, slot)) *
                  Vs.view(-1, RS, kvh).index_select(0, slot)[..., None]).to(mm)                # [B, RS, kvh, D]
        elif RK[j].shape != RV[j].shape:  # K ring [kvh, D, T] (kt 1) -> the rids' slots [B, kvh, D, RS]
            Kb = RK[j].view(kvh, D, -1, RS).index_select(2, slot).permute(2, 0, 1, 3)
            ring_sc = torch.einsum("bnkgd,bkdt->bkgnt", qg.to(mm), Kb).float()
        else:                           # [T, kvh, D] (kt 0)
            Kb = RK[j].view(-1, RS, kvh, D).index_select(0, slot)
            ring_sc = torch.einsum("bnkgd,btkd->bkgnt", qg.to(mm), Kb).float()
        if not bl and not isinstance(RV[j], (tuple, list)):
            Vb = RV[j].view(-1, RS, kvh, D).index_select(0, slot)                # [B, RS, kvh, D]
        sc = torch.cat([ring_sc, torch.einsum("bnkgd,bmkd->bkgnm", qg, kk)], dim=-1) * scale
        pmat = torch.softmax(sc.masked_fill(~mask[:, None, None], float("-inf")), dim=-1)
        oo = torch.einsum("bkgnt,btkd->bnkgd", pmat[..., :RS].to(mm), Vb).float() + \
            torch.einsum("bkgnm,bmkd->bnkgd", pmat[..., RS:], v)
        x = _draft_mlp(x + ar((oo.reshape(B * N, tq * D).to(mm) @ W["oT"]).float(), "attn_tp"), W, eps, mm, ar, ag,
                       mlp_axis, dpn, gsel)
    if bl:  # gather every group's rows back (group-major = global slot order) for the vocab-sharded head
        x = ag(x.contiguous(), "attn_dp").reshape(Bg * N, H)
    return x, kg, e


def prop_head_b(x, kg, e, norm_w, out_w, w1, w2s, vlo, *, B: int, N: int, world: int, eps: float, mm, ag,
                w1rep: bool = False):
    """Batched LM head + N sequential Markov steps: per step each rid's (max, argmax, its winner's markov_w1 row,
    the ids so far) ride ONE world all-gather; ids are read from the last gather only (the carry pattern, j346)
    -> int64 [B, N + 1 + S]."""
    dev = x.device
    hn = _rms(x, norm_w, eps).to(mm)
    base = (hn @ out_w.T).float().view(B, N, -1)                                 # [B, N, vs]
    shw = torch.arange(world, device=dev, dtype=torch.float32).view(world, 1)
    r = 0 if w1rep else w1.shape[1]
    width = 2 + r + N
    pad = (AG_ALIGN - width % AG_ALIGN) % AG_ALIGN if AG_ALIGN else 0
    prev = torch.zeros(B, N, dtype=torch.float32, device=dev)
    hot = torch.eye(N, dtype=torch.float32, device=dev)
    for i in range(N):
        lg = base[:, i] + (e.to(mm) @ w2s.T).float()                             # [B, vs]
        mx, am = lg.max(dim=-1)
        parts = [mx.view(B, 1), (am + vlo).float().view(B, 1)]
        if not w1rep:
            parts.append(w1.index_select(0, am).float())                        # [B, r]
        parts.append(prev)
        if pad:
            parts.append(torch.zeros(B, pad, dtype=torch.float32, device=dev))
        allp = ag(torch.cat(parts, dim=1), "world").view(world, B, -1)           # [world, B, W]
        top = allp[:, :, 0].max(dim=0).values                                    # [B]
        bf = torch.where(allp[:, :, 0] == top.view(1, B), shw.expand(world, B),
                         torch.full((world, B), BIG, device=dev)).min(dim=0).values.long()   # [B]
        win = allp.gather(0, bf.view(1, B, 1).expand(1, B, allp.shape[2])).view(B, -1)
        prev = win[:, 2 + r:2 + r + N] + hot[i:i + 1] * win[:, 1:2]
        e = w1.index_select(0, win[:, 1].long()).float() if w1rep else win[:, 2:2 + r]
    return torch.cat([prev.long(), kg], dim=1)


def spec_body_b(caps, ip, fp, ipb, fpb, pair, fc_s, hn_w, kp, vp, kn, Lw, norm_w, emb, vlo, out_w, w1, w2s, RK, RV, RP,
                *, CH: int, dp: int, B: int, S: int, N: int, RS: int, mode: int, world: int, mask_id: int, eps: float,
                window: int, tq: int, kvh: int, D: int, mm, ar, ag, bl: int = 0,
                rimpl: str = "torch", mlp_axis: str = "world"):
    """ONE batched drafter region per chunk: the context write, then (mode 1) the batched accept + proposal.
    bl > 0: DP-local slots (bl per group; other groups' rows map to scratch, draft layers run this group's rows)."""
    ctx_part_b(caps, ip, fp, fc_s, hn_w, kp, vp, kn, RK, RV, RP, CH=CH, dp=dp, eps=eps, kvh=kvh, D=D, mm=mm, ag=ag,
               scratch=RS - 1)  # slot 0's last ring index is the shared scratch entry
    if mode == 0:
        return torch.zeros(B, N + 1 + S, dtype=torch.long, device=ip.device)
    x, kg, e = prop_layers_b(ipb, fpb, pair, Lw, emb, vlo, w1, RK, RV, RP, B=B, S=S, N=N, RS=RS, world=world,
                             mask_id=mask_id, eps=eps, window=window, tq=tq, kvh=kvh, D=D, mm=mm, ar=ar,
                             bl=bl, dpn=dp, ag=ag, rimpl=rimpl, mlp_axis=mlp_axis)
    return prop_head_b(x, kg, e, norm_w, out_w, w1, w2s, vlo, B=B, N=N, world=world, eps=eps, mm=mm, ag=ag,
                       w1rep=w1.shape[0] != emb.shape[0])


# ------------------------------------------------------------------------------------------------ the drafter
class BatchDrafter(Drafter):
    """Drafter for several tracked rids at once (C32). Same weights / sharding as Drafter; rings are `max_track`
    slots (or `per_group` DP-local slots per DP group when `per_group > 0`); launch / after_step take every
    tracked rid of the step (batch.spec)."""

    def __init__(self, ops, src, n: int = 3, max_track: int = 32, window: int | None = None, kt: int | None = None,
                 ring8: bool | None = None, per_group: int | None = None):
        from merlin.serving.ergo.neuron.engine.neuron_ops import FUSED_BATCHED_MSG
        lim = str(getattr(ops, "options", {}).get("local_attn", "torch"))
        if lim in ("fused", "fusedn"):
            raise ValueError(FUSED_BATCHED_MSG.format(lim))
        # DP-local slots (80fdcd0, verified j732-j1048): pg slots per DP group, each group's ring holds only the
        # rids it owns (spec[rid]["g"]); slot ids stay global (group g's slot j = g * pg + j = proposal row).
        self.pg = int(per_group if per_group is not None else os.environ.get("ERGO_DSPARK_TRACK_PER_GROUP", "0") or 0)
        self.dpn = int(ops.layout.attn_dp)
        self.max_track = self.dpn * self.pg if self.pg else int(max_track)
        self.ring8 = RING8 if ring8 is None else bool(ring8)
        assert not (self.pg and self.ring8), "DP-local slots with FP8 rings: not built"
        # The draft MLP is cut over the whole world, not over attn_tp: 63 MB per rank instead of 252 at C32 (hbm.py).
        super().__init__(ops, src, n=n, window=window, kt=kt, mlp_shard=(int(ops.rank), int(ops.layout.world)))
        self.ring_impl = "torch"  # (the C1 kernel's switch; the batched one is rimpl_b)
        nki = self.pg and self.kt and self.mm == torch.bfloat16 and self.RS % 128 == 0 and \
            self.n * (self.tq // self.kvh) <= 128
        self.rimpl_b = "nki" if nki and str(ops.dev) != "cpu" else "torch"
        if self.rimpl_b == "nki":
            from .ring_b import self_test
            self_test(self.RK[0], self.RV[0], self.n, self.tq // self.kvh, self.window)
        self.slot_of: dict[int, int] = {}
        self.free = list(range(self.max_track))[::-1]
        self.free_g = self._free_g()
        self.prev: dict[int, list] = {}  # rid -> the drafts the engine last proposed (host accept for stats)
        self.used: dict[int, int] = {}  # rid -> the last step it had rows (LRU eviction of finished rids' slots)
        self._now = 0

    def _alloc_ring(self, ring=None):
        RS = int(self.window + 128)
        self.RS, self.ring = RS, RS - 1
        T = (self.pg or self.max_track) * RS  # DP-local: this group's pg slots only
        L, dev, mm = len(self.Lw), self.ops.dev, self.mm
        kshape = (self.kvh, self.D, T) if self.kt else (T, self.kvh, self.D)
        if self.ring8:  # FP8 rings + per-token scales (allocated as uint8, viewed as float8 off CPU: cp_attn's "f8")
            f8 = (lambda t: t) if str(dev) == "cpu" else (lambda t: t.view(torch.float8_e4m3fn))  # noqa: E731
            sshape = (self.kvh, T) if self.kt else (T, self.kvh)
            self.RK = [(f8(torch.zeros(*kshape, dtype=torch.uint8, device=dev)),
                        torch.ones(*sshape, dtype=torch.float32, device=dev)) for _ in range(L)]
            self.RV = [(f8(torch.zeros(T, self.kvh, self.D, dtype=torch.uint8, device=dev)),
                        torch.ones(T, self.kvh, dtype=torch.float32, device=dev)) for _ in range(L)]
        else:
            self.RK = [torch.zeros(*kshape, dtype=mm, device=dev) for _ in range(L)]
            self.RV = [torch.zeros(T, self.kvh, self.D, dtype=mm, device=dev) for _ in range(L)]
        self.RP = torch.full((T,), EMPTY, dtype=torch.long, device=dev)
        self.ring_rid = None

    def ring_guard(self) -> None:
        self.ring_impl = "torch"

    def _compile(self):
        super()._compile()
        if str(self.ops.dev) == "cpu":
            self.r_spec_b = spec_body_b
            return
        from libtorch_neuronx_lite.compile.native_backend import register
        self.r_spec_b = torch.compile(spec_body_b, backend=register(), fullgraph=True, dynamic=False)

    def _free_g(self) -> dict:
        """DP-local: each group's free global slot ids (group g: g * pg .. g * pg + pg - 1)."""
        return {g: list(range(g * self.pg, (g + 1) * self.pg))[::-1] for g in range(self.dpn)} if self.pg else {}

    def _lslot(self, s: int) -> int | None:
        """A global slot id -> this rank's local ring slot (DP-local: None for another group's slot)."""
        if not self.pg:
            return s
        return s % self.pg if s // self.pg == self.ops.g else None

    def reset(self):
        super().reset()
        self.slot_of, self.free, self.prev, self.used = {}, list(range(self.max_track))[::-1], {}, {}
        self.free_g = self._free_g()

    def release(self, rid) -> None:
        """A rid stops being tracked (finished / cancelled): its slot is free (positions cleared on device)."""
        s = self.slot_of.pop(rid, None)
        self.prev.pop(rid, None)
        self.used.pop(rid, None)
        if s is None:
            return
        RS, dev = self.RS, self.RP.device
        ls = self._lslot(s)
        if ls is None:  # DP-local: another group's slot — not held in this rank's ring
            pass
        elif dev.type == "cpu":
            self.RP[ls * RS:(ls + 1) * RS] = EMPTY
        else:  # (device: no eager index_copy_ / slice write on the region-shared ring tensor - j498 "Can't call
            #     ReserveSpace on shared storage"; a whole-tensor copy_ works, as reset's): read back, clear, copy in
            rp = self.RP.cpu()
            rp[ls * RS:(ls + 1) * RS] = EMPTY
            self.RP.copy_(rp.to(dev))
        (self.free_g[s // self.pg] if self.pg else self.free).append(s)

    def _slot(self, rid, present=(), group: int | None = None):
        """rid's slot; a new rid takes a free one, else the least recently used rid's not in this step (the engine
        does not see requests end: a finished rid's slot lingers until reused; the scheduler tracks <= max_track).
        DP-local: allocates within the rid's owner group (`group`)."""
        s = self.slot_of.get(rid)
        if s is None:
            free = self.free_g.get(group, []) if self.pg else self.free
            if not free:
                old = [r for r in self.slot_of
                       if r not in present and (not self.pg or self.slot_of[r] // self.pg == group)]
                if old:
                    self.release(min(old, key=lambda r: self.used.get(r, -1)))
            if free:
                s = self.slot_of[rid] = free.pop()
        if s is not None:
            self.used[rid] = self._now
        return s

    def _seat(self, spec: dict, present) -> None:
        """Slots the scheduler assigned (spec[rid]["slot"]): the rid moves there; the slot's earlier rid is released, which
        clears the stored positions, so none of its entries can pass the ring mask. Entries without "slot": _slot chooses."""
        for rid, info in spec.items():
            s = info.get("slot") if rid in present and isinstance(info, dict) else None
            if s is None or self.slot_of.get(rid) == s:
                continue
            for old in [r for r, q in self.slot_of.items() if q == s or r == rid]:
                self.release(old)
            free = self.free_g[s // self.pg] if self.pg else self.free
            if s in free:
                free.remove(s)
            self.slot_of[rid] = s

    def _check_warm_b(self, batch, R: int) -> None:
        """Log LOUDLY (once per part) a batched step whose drafter region (row bucket R) the warm-up did not compile;
        the target's graphs are the plain decode / prefill graphs (NeuronOps._check_warm reports those)."""
        wk = getattr(self.ops, "warm_keys", None)
        if wk is None:
            return
        key = repr(("dspark", "batch", self.n, "drafter", R))
        if key not in wk:
            wk.add(key)
            import logging
            logging.getLogger("ergo.service").warning("ON-DEMAND GRAPH (not warmed; compiles now): dspark batch %s",
                                                      key)

    # ------------------------------------------------------------------ per step
    def _plan_b(self, batch):
        """-> (calls [(ip, fp, meta)], proposal (ipb, fpb, B, rids, pieces) or None): the context write of every
        tracked rid's rows (CH per group per call) and the proposal inputs of the rids with sampled rows."""
        import time as _t
        t0 = _t.perf_counter()
        ops, dp, D, N = self.ops, self.ops.layout.attn_dp, self.D, self.n
        S = N + 1
        self._now += 1
        present = {s_.rid for s_ in batch.seqs}
        own = {}  # DP-local: each tracked rid's owner group (spec["g"]; else its sampled / first row's group)
        if self.pg:
            for s_ in batch.seqs:
                if s_.rid in batch.spec and (s_.sample or s_.rid not in own):
                    own[s_.rid] = s_.group
            for rid, info in batch.spec.items():
                if isinstance(info, dict) and info.get("g") is not None:
                    own[rid] = int(info["g"])
        self._seat(batch.spec, present)
        tracked = {rid for rid in batch.spec if rid in present and self._slot(rid, present, own.get(rid)) is not None}
        rows_g = {g: [] for g in range(dp)}
        mx = {}
        r_in_g = {g: 0 for g in range(dp)}
        for s_ in batch.seqs:  # (batch order within a group = the engine's row order)
            g = s_.group
            if s_.rid in tracked:
                for i in range(s_.n):
                    rows_g[g].append((r_in_g[g] + i, s_.rid, s_.start + i))
                mx[s_.rid] = max(mx.get(s_.rid, -1), s_.end - 1)
            r_in_g[g] += s_.n
        rows_g = {g: [x for x in v if x[2] > mx[x[1]] - self.ring] for g, v in rows_g.items()}
        most = max((len(v) for v in rows_g.values()), default=0)
        dec = all(s_.n == 1 for s_ in batch.seqs)
        # decode steps: CH = the step's row bucket R (one call; the region's shapes follow R only: one drafter graph
        # per decode row bucket, warmed by warm_cases_b); prefill steps: CH_PRE rows per call
        R = int(self.ops.a_out.shape[0] - 1) if hasattr(self.ops, "a_out") else most
        CH = max(R, most, 1) if dec else CH_PRE
        self._check_warm_b(batch, R)
        nch = max(-(-most // CH), 0)
        RS = self.RS
        scratch = RS - 1  # (slot 0's scratch: padding rows)
        # proposal: rids with sampled rows
        samp = {}
        for s_ in batch.seqs:
            if s_.rid in tracked and s_.sample:
                samp.setdefault(s_.rid, []).append(s_)
        prop = None
        if samp:
            nch = max(nch, 1)
            Ts = _bucket(max(len(v) for v in ops.samp.values()) or 1)
            where = {(sq.rid, sq.start): (g if dp > 1 else 0) * Ts + j for g, v in ops.samp.items()
                     for j, sq in enumerate(v)}
            if self.pg:  # DP-local: rows in global slot order (B = dp * pg, row b = slot b)
                B = self.max_track
                rows = sorted((self.slot_of[rid], rid) for rid in samp)
            else:
                B = _bb(self.max_track)  # (fixed: padding rids repeat row 0; one graph whatever the number verifying)
                rows = list(enumerate(sorted(samp)))
            assert len(rows) <= B, (len(rows), B)
            by_row = dict(rows)
            first = rows[0][1]
            prow = torch.zeros(B, S, dtype=torch.long)
            drs = torch.full((B, S - 1), -1, dtype=torch.long)
            qpos = torch.zeros(B, S, N, dtype=torch.long)
            slot = torch.zeros(B, dtype=torch.long)
            pieces = {}
            for b in range(B):
                rid = by_row.get(b, first)
                ps = sorted(samp[rid], key=lambda s_: s_.start)
                info = batch.spec[rid]
                if info.get("drafts") is not None and 2 <= len(ps) <= S:  # verify block of n_i = len(ps) - 1 <= N drafts
                    # (dspark_adaptive / 858b2f3: short blocks pad with last row and leave drafts past n_i at -1 so
                    # device accept stops at k <= n_i; one graph at S = N + 1 handles all block lengths)
                    rr = [where[(rid, s_.start)] for s_ in ps]
                    rr = rr + [rr[-1]] * (S - len(rr))
                    ni = len(ps) - 1
                    drs[b, :ni] = torch.tensor(device_drafts(info, ni, info["drafts"]), dtype=torch.long)
                    p0 = ps[0].start
                else:  # one sampled row (plain decode / prefill end): k = 0, the anchor follows it
                    last = ps[-1]
                    rr = [where[(rid, last.start)]] * S  # (its head row: the seq's last row)
                    p0 = last.end - 1
                prow[b] = torch.tensor(rr, dtype=torch.long)
                qpos[b] = torch.stack([torch.arange(p0 + kk + 1, p0 + kk + 1 + N) for kk in range(S)])
                slot[b] = b if self.pg else self.slot_of[rid]
                if b in by_row:
                    pieces[rid] = ps
            qcos, qsin = neox_tables(qpos.reshape(-1), D, self.theta)
            ipb = torch.cat([prow.reshape(-1), drs.reshape(-1), qpos.reshape(-1), slot]
                            + ([torch.tensor([ops.g], dtype=torch.long)] if self.pg else []))
            fpb = torch.cat([qcos.reshape(-1), qsin.reshape(-1)])
            prop = (ipb, fpb, B, rows, pieces, prow)
        calls = []
        for c in range(nch):
            mine = rows_g.get(ops.g, [])[c * CH:(c + 1) * CH]
            rows = torch.zeros(CH, dtype=torch.long)
            cpos = torch.zeros(CH, dtype=torch.long)
            for q, (r, _, p_) in enumerate(mine):
                rows[q], cpos[q] = r, p_
            slots = torch.full((dp * CH,), scratch, dtype=torch.long)
            newpos = torch.full((dp * CH,), EMPTY, dtype=torch.long)
            for g in range(dp):
                for q, (_, rid, p_) in enumerate(rows_g[g][c * CH:(c + 1) * CH]):
                    ls = self._lslot(self.slot_of[rid])
                    if ls is None:  # DP-local: another group's rid — its owner group writes it
                        continue
                    slots[g * CH + q] = ls * RS + p_ % self.ring
                    newpos[g * CH + q] = p_
            ccos, csin = neox_tables(cpos, D, self.theta)
            ip = torch.cat([rows, slots, newpos])
            fp = torch.cat([ccos.reshape(-1), csin.reshape(-1)])
            calls.append((ip, fp, dict(CH=CH, mode=1 if (prop is not None and c == nch - 1) else 0)))
        self._t["plan_ms"] = (_t.perf_counter() - t0) * 1e3
        return calls, prop

    def launch(self, eng, batch, step, pair, prev=None):
        import time as _t
        self._t = {}
        assert prev is None, "batched DSPARK steps are not pipelined"
        calls, prop = self._plan_b(batch)
        if not calls:
            return None
        t0 = _t.perf_counter()
        ops = self.ops
        caps = self._caps()
        N, S = self.n, self.n + 1
        B = self.max_track if self.pg else _bb(self.max_track)
        ipb = self._dev(prop[0]) if prop is not None else \
            self._dev(torch.zeros(B * (S + S - 1 + S * N + 1) + (1 if self.pg else 0), dtype=torch.long))
        fpb = self._dev(prop[1]) if prop is not None else self._dev(torch.zeros(2 * B * S * N * self.D))
        out = None
        for ip, fp, meta in calls:
            out = ops._timed("dspark_spec_b", self.r_spec_b, caps, self._dev(ip), self._dev(fp), ipb, fpb, pair,
                             self.fc_s, self.hn_w, self.kp, self.vp, self.kn, self.Lw, self.norm_w, ops.emb, ops.vlo,
                             ops.out, self.w1, self.w2s, self.RK, self.RV, self.RP, CH=meta["CH"],
                             dp=ops.layout.attn_dp, B=B, S=S, N=N, RS=self.RS, mode=meta["mode"],
                             world=ops.layout.world, mask_id=self.mask_id, eps=self.eps, window=self.window, tq=self.tq,
                             kvh=self.kvh, D=self.D, mm=self.mm, ar=ops.coll.ar, ag=ops.coll.ag,
                             rimpl=self.rimpl_b, **({"bl": self.pg} if self.pg else {}))
        self._t["launch_ms"] = (_t.perf_counter() - t0) * 1e3
        if prop is None:
            return None
        if str(ops.dev) == "cpu" and (self.log is not None or self.override is not None):
            self._host_hooks_b(batch, prop, out)
        return ("batch", out, prop)

    def _host_hooks_b(self, batch, prop, out) -> None:
        """CPU tests: log each rid's own proposal and apply `override` (oracle drafts) in the step's output."""
        N = self.n
        _, _, B, rows, pieces, _ = prop
        res = out.tolist()
        for b, rid in rows:
            k, g = res[b][N], res[b][N + 1:]
            ps = pieces[rid]
            verify = batch.spec[rid].get("drafts") is not None and 2 <= len(ps) <= N + 1
            anchor = g[k] if verify else g[0]
            apos = (ps[0].start + k + 1) if verify else ps[-1].end
            drafts = [int(x) for x in res[b][:N]]
            if self.log is not None:
                self.log.append((rid, int(anchor), apos, list(drafts)))
            if self.override is not None:
                out[b, :N] = torch.tensor(list(self.override(rid, int(anchor), apos, drafts))[:N], dtype=out.dtype)

    def after_step(self, eng, batch, step, toks: dict, h=None, pair=None) -> dict:
        """-> {rid: SpecOut(tokens, drafts)} for every tracked rid with sampled rows (tokens = the target's argmax at
        each of its sampled rows; drafts = the proposal from its accepted anchor); other rids as `toks`."""
        out = dict(toks)
        if h is None:
            return out
        _, dev_out, prop = h
        _, _, B, rows, pieces, prow = prop
        res = dev_out.cpu().tolist()
        pt = getattr(self.ops, "pieces_at", {})
        pr = pair.cpu().view(self.ops.layout.world, -1, 2) if pair is not None else None  # (SpecPending: its own pair)
        N = self.n
        for b, rid in rows:
            ps = pieces[rid]
            info = batch.spec[rid]
            verify = info.get("drafts") is not None and 2 <= len(ps) <= N + 1  # block of n_i = len(ps) - 1 drafts
            ni = len(ps) - 1
            if verify and pr is not None:
                tokens = [int(pr[int(pr[:, r_, 0].argmax()), r_, 1]) for r_ in prow[b, :len(ps)].tolist()]
            elif verify:
                tokens = [int(pt[(rid, s_.start)]) for s_ in ps]
            if verify:
                k = accept_len(list(info["drafts"])[:ni], tokens, info.get("accept"))
                self.stats["verify"] += 1
                self.stats["accepted"] += k
                self.stats["verify_n%d" % ni] = self.stats.get("verify_n%d" % ni, 0) + 1
                self.stats["accepted_n%d" % ni] = self.stats.get("accepted_n%d" % ni, 0) + k
            else:
                tokens = [int(toks[rid])]
                k = 0
            if tokens != [int(x) for x in res[b][N + 1:N + 1 + len(tokens)]] or k != res[b][N]:
                self.stats["accept_mismatch"] = self.stats.get("accept_mismatch", 0) + 1
            drafts = [int(x) for x in res[b][:N]]
            self.stats["steps"] += 1
            self.stats["proposed"] += len(drafts)
            out[rid] = SpecOut(tokens, drafts)
        return out


def attach_batch(ops, n: int = 3, max_track: int = 32, src=None, window: int | None = None,
                 per_group: int | None = None) -> BatchDrafter:
    """The batched drafter (profile dspark_batch > 0; window: ERGO_DSPARK_WINDOW, else the drafter's own sliding
    window)."""
    from .drafter import CheckpointSource
    w = window or int(os.environ.get("ERGO_DSPARK_WINDOW", "32768"))
    d = BatchDrafter(ops, src or CheckpointSource(), n=n, max_track=max_track, window=w, per_group=per_group)
    ops.dspark = d
    return d


# ------------------------------------------------------------------------------------------------ warm-up
def shared_layouts(r: int, S: int, SS: int) -> list:
    """[(nv, np), ...]: verify blocks and plain rows per group for the two warmed CP shared-index buckets at row bucket
    r when the verify block (S rows) is no multiple of attn's run size SS (ERGO_CP_SHARED_S): each block is
    ceil(S / SS) runs, a plain row one; decode_index's group count G is Bt / SS while the runs fit (case a), else
    Bt / SS + ng * (SS - 1) (case b). Each layout exceeds the next smaller bucket's rows (it launches at r) and has at
    least one verify block. Returns [] when no such layout exists."""
    k = -(-S // SS)
    lo = r // 2 if r > 8 else 0
    out = []
    for want in ("a", "b"):
        best = None
        for nv in range(r // S, 0, -1):
            for np_ in range(0, r - nv * S + 1):
                runs, rows = nv * k + np_, nv * S + np_
                if rows <= lo:
                    continue
                ok = runs <= r // SS if want == "a" else r // SS < runs <= r // SS + SS - 1
                if ok:
                    best = (nv, np_)
                    break
            if best:
                break
        if best is None:
            return out
        out.append(best)
    return out


def _adaptive_on(prof) -> bool:
    """spec_batch's dspark_adaptive switch (profile field or ERGO_DSPARK_ADAPTIVE=1)."""
    return bool(getattr(prof, "dspark_adaptive", False)) or os.environ.get("ERGO_DSPARK_ADAPTIVE", "0") == "1"


def warm_cases_b(prof, ops, groups: int, ctx: list, plan: list | None = None) -> list:
    """Warm-up cases for batched DSPARK (C32): a verify step at rows per group r for each decode row bucket a verify
    step can hit (r <= the batch row cap; 16 / 32 only when ERGO_DECODE_ATTN_ROWS lists them, else the plain
    buckets): floor(r / S) verify blocks per group + plain rows (with attn's ERGO_CP_SHARED_S also r / S - 1 blocks
    + S plain rows: the shared index's other group bucket). Each compiles the drafter's region at row bucket R
    and the target's decode graphs at r rows per group; prefill steps of tracked requests run the plain prefill graphs
    (block_prefill 1) + the drafter's context write at their row bucket (warm_cases' mirrors of the plain plan)."""
    from merlin.serving.ergo.neuron.engine import cp_attn as CA
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.warmup import case
    from .drafter import dspark_parts
    d = getattr(ops, "dspark", None)
    if d is None or groups < 1:
        return []
    S = d.n + 1
    cap = int(getattr(prof, "dspark_batch_rows", 0) or 0) or int(getattr(prof, "max_decode_rows", 8) or 8)
    rows = {b for b in NO.DECODE_ROWS if b <= max(cap, S)}  # (tracked plain rows below S, verify blocks above)
    if NO.DECODE_ATTN_ROWS is not None:  # 16 / 32 attention buckets only when the env lists them (engine2)
        rows |= {b for b in NO.DECODE_ATTN_ROWS if S <= b <= max(cap, S)}
    rows = sorted(rows)
    cx = max(ctx[0] if ctx else 1024, 1024)
    out = []
    from merlin.serving.ergo.neuron.engine.warmup import past_gate_ctx
    fixed = int((getattr(ops, "options", None) or {}).get("cp_fixed_pages", 0) or 0)
    cxg = past_gate_ctx(prof, ops) if fixed else 0
    for r in rows:
        for x in ([cx] + ([cxg] if cxg and r >= S else [])):
            plain = case("decode", r, 1, x)
            R = NO.bucket(r, NO.DECODE_ROWS)
            parts = {repr(y) for y in ops.shape_parts(plain)} | {repr(("dspark", "batch", d.n, "drafter", R))}
            lay_ = shared_layouts(r, S, CA.SHARED_S) if CA.SHARED_S > 1 and CA.SHARED_S != S and r >= S else []
            xa = dict(nv=lay_[0][0], np=lay_[0][1]) if lay_ else {}
            out.append(dict(kind="specb_verify", B=r, n=1, ctx=x, label=f"specb_verify-r{r}-ctx{x}",
                            key=repr(("dspark", "batch", d.n) + tuple(ops.shape_key(plain))), dups=[],
                            parts=sorted(parts), dn=d.n, **xa))
            if CA.SHARED_S > 1 and r >= S and (not xa or len(lay_) > 1):
                xb = dict(nv=lay_[1][0], np=lay_[1][1]) if lay_ else {}
                out.append(dict(kind="specb_verify", B=r, n=1, ctx=x, mix=True, label=f"specb_verify-r{r}-mix-ctx{x}",
                                key=repr(("dspark", "batch", d.n, "mix") + tuple(ops.shape_key(plain))), dups=[],
                                parts=sorted(parts), dn=d.n, **xb))
    if CA.SHARED_S > 1 and getattr(ops, "smap", None) is not None and int(getattr(ops, "cp", 1) or 1) > 1:
        # 9df1a96: batched-verify warm-up guard — record each case's CP index signature (warmup.cp_verify_sig) in its
        # parts and add an explicit-layout case for any reachable verify-step class (incl. dspark_adaptive n3/n6 mix)
        # not yet covered below / past the gate.
        from merlin.serving.ergo.neuron.engine.warmup import cp_verify_sig, make_batch, verify_guard_cases
        have = set()
        gpg = int(getattr(prof, "global_pages", 0) or 0) or int(getattr(ops.smap, "P", 0) or 0) + 1
        lpg = int(getattr(prof, "local_pages", 0) or 0) or 128
        for c in out:
            b = warm_batch_b(c, 0, groups, gpg, lpg, cp=int(getattr(ops, "ns", 1) or 1), smap=ops.smap)
            sig = cp_verify_sig(prof, ops, [[s_ for s_ in b.seqs if s_.group == g] for g in range(groups)])
            if sig is not None:
                c["parts"] = sorted(set(c["parts"]) | {sig})
                have.add(sig)
        for c in (plan or []):
            if c.get("kind") == "decode" and not c.get("ng"):
                b = make_batch(c, 0, groups, gpg, lpg, cp=int(getattr(ops, "ns", 1) or 1), smap=ops.smap)
                sig = cp_verify_sig(prof, ops, [[s_ for s_ in b.seqs if s_.group == g] for g in range(groups)])
                if sig is not None:
                    have.add(sig)
        from merlin.serving.ergo.service.spec_batch import ADAPT_SHORT
        sizes = (S,) + ((ADAPT_SHORT + 1,) if _adaptive_on(prof) and d.n > ADAPT_SHORT else ())
        out += verify_guard_cases(prof, ops, groups, [cx] + ([cxg] if cxg else []), have, sizes, d.n,
                                  lambda R: repr(("dspark", "batch", d.n, "drafter", R)))
    if plan:  # tracked prefill steps: the drafter's context write at each prefill row bucket of the plan
        seen = set()
        for c in plan:
            if c.get("kind") in ("prefill", "sp_prefill") and c.get("B") == 1:
                key = dspark_parts(ops, "batch", d.n, c)
                R = ops.shape_key(c)[1]
                if R in seen:
                    continue
                seen.add(R)
                pc = {k: v for k, v in c.items() if k in ("kind", "B", "n", "ctx", "ng", "label")}
                out.append(dict(kind="specb_mirror", B=1, n=c["n"], ctx=c["ctx"], label="specb_" + c["label"],
                                plain=pc, key=repr(("dspark", "batch", d.n, "prefill", R)), dups=[],
                                parts=sorted(key | {repr(("dspark", "batch", d.n, "drafter", R))}), dn=d.n))
    return out


def warm_batch_b(c: dict, step: int, groups: int, global_pages: int, local_pages: int, cp: int = 1, n: int = 3,
                 smap=None):
    """The StepBatch of a warm_cases_b case: per group floor(r / S) verify blocks (n + 1 one-token pieces of one rid at
    consecutive positions) + plain decode rows up to r (garbage contents; ops.reset() after warm-up)."""
    from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, SeqRows, StepBatch, window_first_page
    from merlin.serving.ergo.neuron.engine.warmup import _gated, gated_pages
    n = int(c.get("dn", n))  # honor drafter's n carried by warm_cases_b (fixes dspark_n=5/6 missing case-b graphs)
    if c["kind"] == "specb_mirror":
        from merlin.serving.ergo.neuron.engine.warmup import make_batch
        b = make_batch(c["plain"], step, groups, global_pages, local_pages, cp, smap=smap)
        b.spec = {0: {"n": n, "drafts": None, "g": 0}}
        return b
    gp, lp = max(1, global_pages - 1), max(1, local_pages - 1)
    if "lay" in c:  # warmup.verify_guard_cases explicit layouts: per-group block sizes (S=n+1, 1=plain), ending at ctx
        ctx = c["ctx"]
        npg = -(-ctx // PAGE)
        seqs, spec, rid = [], {}, 0
        for g, sizes in enumerate(c["lay"][:groups]):
            for S_ in sizes:
                gpages = (gated_pages(smap, npg, rid) if _gated(smap) else
                          [((j // cp + rid) % gp) * cp + j % cp for j in range(npg)])
                p_ = ctx - S_
                lb = window_first_page(p_)
                lpages = [(lb + i + 7 * rid) % lp for i in range((ctx - 1) // PAGE - lb + 1)]
                for t in range(S_):
                    seqs.append(SeqRows(rid, g, p_ + t, [3], gpages, lb, lpages, True))
                spec[rid] = ({"n": S_ - 1, "drafts": [3] * (S_ - 1), "g": g} if S_ > 1
                             else {"n": n, "drafts": None, "g": g})
                rid += 1
        return StepBatch(step, "decode", seqs, [[] for _ in range(groups)], spec=spec)
    S, r, ctx = n + 1, c["B"], c["ctx"]
    p = ctx - S
    top = ctx
    npg = -(-top // PAGE)
    lbase, last = window_first_page(p), (top - 1) // PAGE
    seqs, spec, rid = [], {}, 0
    for g in range(groups):
        nv = max(0, r // S - (1 if c.get("mix") else 0))  # mix: one block fewer, S plain rows (cp_attn's G = Bt / S
        if "nv" in c:  # + ng (S - 1) bucket of ERGO_CP_SHARED_S); explicit layouts when S is no run (shared_layouts)
            nv = int(c["nv"])
        for v in range(nv):
            gpages = (gated_pages(smap, npg, rid) if _gated(smap) else
                      [((j // cp + rid) % gp) * cp + j % cp for j in range(npg)])
            lpages = [(lbase + i + 7 * rid) % lp for i in range(last - lbase + 1)]
            for t in range(S):
                seqs.append(SeqRows(rid, g, p + t, [3], gpages, lbase, lpages, True))
            spec[rid] = {"n": n, "drafts": [3] * n, "g": g}
            rid += 1
        for _ in range(int(c["np"]) if "np" in c else r - nv * S):  # tracked plain decode rows (context write + prop)
            gpages = (gated_pages(smap, npg, rid) if _gated(smap) else
                      [((j // cp + rid) % gp) * cp + j % cp for j in range(npg)])
            seqs.append(SeqRows(rid, g, ctx - 1, [3], gpages, window_first_page(ctx - 1),
                                [(window_first_page(ctx - 1) + i + 7 * rid) % lp
                                 for i in range((ctx - 1) // PAGE - window_first_page(ctx - 1) + 1)], True))
            spec[rid] = {"n": n, "drafts": None, "g": g}
            rid += 1
    return StepBatch(step, "decode", seqs, [[] for _ in range(groups)], spec=spec)
