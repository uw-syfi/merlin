"""Per-rank Neuron ops for `ErgoEngine` (one process per logical NeuronCore, TorchNeuron lite backend).

v0 (bring-up): plain torch ops in compiled regions (`torch.compile`, native lite backend, one NEFF per region) with
in-graph collectives (`torch.distributed._functional_collectives`) over the named groups of `LayoutConfig`; the NKI
kernels of ergo/neuron/ops (attention, FP8 expert FFN) replace region bodies as they are integrated.

Regions per layer (the engine calls `layer`):
  attention  one launch per prefill sequence (B=1, Tq = row bucket) and one for all decode rows (B = bucket, Tq = 1):
             attention_norm, QKV (rank's heads), q/k norm, RoPE (local layers), KV write into the paged pool, gather
             of the visible keys by slot, masked softmax (fp32), o-proj partial, all-reduce over attn_tp, written into
             the step's attention-output buffer at the sequence's rows.
  ffn        post-attention norm + residual gate, ffn_norm, dense (TP over the intermediate) or MoE (router
             replicated, the rank's local experts computed densely with routing-weight masks, expert RMSNorm per
             route, shared expert TP), one all-reduce of [routed | shared] partials, post-ffn norm + residual gate.
  embed/head vocab-sharded lookup + all-reduce; final norm + vocab-sharded logits, per-shard max / argmax,
             all-gather, greedy pick (lowest index among equal maxima, as torch.argmax).
Residual stream fp32; matmul operands bf16 (FP8 experts dequantized in-graph: fp8 -> bf16 x power-of-two scale is
exact); KV cache bf16; norms / softmax / router fp32.

Static shapes: rows padded to buckets (ROW_BUCKETS), keys to multiples of KEY_BLOCK; padded rows read row 0 and write
the scratch row R (buffers have R + 1 rows), padded KV writes go to the pool's last (scratch) page, padded keys are
masked by position. Restrictions: moe_tp == 1, attn_cp == 1, no KV split (attn_dp >= 1, KV heads replicated if attn_tp > 8).
"""

from __future__ import annotations

import heapq
import os
import time
from dataclasses import replace

import torch

from . import host_tier
from .batch import PAGE_TOKENS as PAGE, WINDOW, StepBatch

ROW_BUCKETS = (8, 64, 256, 1024, 2048, 4096)
DECODE_ROWS = tuple(int(x) for x in os.environ.get("ERGO_DECODE_ROWS", "1,8,64,256,1024").split(","))
_ar = os.environ.get("ERGO_DECODE_ATTN_ROWS", "")
DECODE_ATTN_ROWS = tuple(int(x) for x in _ar.split(",")) if _ar else None


def attn_rows():
    return DECODE_ATTN_ROWS or DECODE_ROWS


# decode-only steps' row buckets per DP group (plan_rows); 2-8 rows pad to 8 =
#   C32's max_decode_rows, so the runtime buckets are the warm-up's (lead: nothing compiles on demand mid-benchmark)
SP_TQ = 1024  # SP prefill launches pad each piece to at least this many rows (tails: one graph per C bucket, warmed)
# Option pre_rowcoll (j1018/j1020/j1030): SP prefill o_proj runs as RS16 over attn_tp (each rank keeps R / tp rows in
# a_loc); MoE layers run moe_kl.kl_prefill_rows (world BF16 AG64 + RS64 + boundary AG16), dense/fallback layers use
# rc_ag_body (RS then AG = AR, keeping one local-attention graph per key).
ROWCOLL_MIN_TQ = int(os.environ.get("ERGO_PRE_ROWCOLL_MIN_TQ", str(SP_TQ)) or SP_TQ)


def rc_ag_body(a_loc, rm_loc, *, ag):
    """pre_rowcoll adapter region: zero padding rows in this rank's a_loc [R / tp, H] via where() (not multiply, so
    an empty-group attention NaN cannot reach the residual) and all-gather over attn_tp -> [R, H]."""
    return ag(torch.where(rm_loc > 0, a_loc, torch.zeros_like(a_loc)), "attn_tp")


class RsAr:
    """pre_rowcoll: replaces attn_tp all-reduce with reduce-scatter in attention bodies; stable per NeuronOps."""

    def __init__(self, coll):
        self.coll = coll

    def __call__(self, t, name):
        return self.coll.rs(t, name) if name == "attn_tp" else self.coll.ar(t, name)
# j773 / de21ab9: pad multi-sequence CP prefill launches to at least tq_floor(R) so they run warmed single-seq graphs
MULTI_PAD = True
PRE_TQ = (128, 256, 512, 1024, 2048, 4096)  # prefill launch Tq buckets
CP_ROWS = (16, 64, 256, 1024, 2048, 4096)  # prefill step row buckets with DP groups (plan_rows)


def tq_floor(R: int) -> int:
    """MULTI_PAD: smallest prefill launch Tq of a single-sequence step whose row bucket is R (R 1024 -> 512);
    0 when past SP_TQ or when MULTI_PAD is disabled."""
    if not MULTI_PAD:
        return 0
    t = bucket(max((b for b in CP_ROWS if b < R), default=0) + 1, PRE_TQ)
    return t if t <= SP_TQ else 0


MM = torch.bfloat16  # matmul operand / KV dtype (float32 only in CPU exactness tests)
KEY_BLOCK = 512

SPCB_TAG = "b"  # shape_key tag on the CP chunk bucket for cp_prefill_flat=2 all-groups chunk regions


def _spcb_free(C):
    """A chunk bucket with cp_prefill_flat=2's tag (C, SPCB_TAG) -> (SPCB_TAG,): the per-chunk all-groups region's
    graph is one per region kind, whatever the bucket (shape_key tags only C == FLAT_PAGES)."""
    return (SPCB_TAG,) if isinstance(C, tuple) and len(C) == 2 and C[1] == SPCB_TAG and isinstance(C[0], int) else C


def spcb_tagged(key) -> bool:
    """True when a prefill shape_key carries SPCB_TAG on its CP chunk bucket."""
    att = key[0] if key and isinstance(key[0], tuple) else key

    def has(x):
        return isinstance(x, tuple) and (
            (len(x) == 2 and x[1] == SPCB_TAG and isinstance(x[0], int)) or any(has(y) for y in x)
        )
    return bool(att) and att[0] == "pre" and has(att[3])


FUSED_BATCHED_MSG = (
    "local_attn={!r} is incorrect at batched DSPARK verify (C32: a rid's verify block runs in consecutive rows of one "
    "decode launch, and the fused block's in-kernel K/V write is not visible to later rows in the same launch; j803: "
    "~100/550 fr flips). Use local_attn='torch', 'nki' or 'nkiv' (shared-window verify kernel) with BatchDrafter."
)


def fused_batched_guard(local_attn, dspark) -> None:
    """Refuse local_attn=fused/fusedn together with BatchDrafter (j803); torch / nki / nkiv are verify-safe (the launch
    writes its K / V before attending: nkiv attends the rows' own new K / V from SBUF, causal within each block)."""
    if str(local_attn) in ("fused", "fusedn") and type(dspark).__name__ == "BatchDrafter":
        raise ValueError(FUSED_BATCHED_MSG.format(str(local_attn)))


def pre_dec_subcases(c: dict) -> tuple:
    """A warm-up case of kind 'pre_dec' (c600780 / j1033: mixed prefill step with full pieces + 1-row pieces):
    (prefill case untagged as 'mixed' since pre_rowcoll skips steps with decode rows, decode case at row bucket R)."""
    from .warmup import case
    pc = case(c["sub"], 1, c["n"], c["ctx"])
    pc["mixed"] = True
    dc = case("decode", int(c.get("db", 1)), 1, c["dctx"], int(c.get("dg", 1)))
    dc["rows"] = c["R"]
    return pc, dc


def kbucket(n: int) -> int:
    """Key-length bucket of an attention launch: powers of two from KEY_BLOCK to 16k, then multiples of 16k (few
    compiled shapes: engine2's warm-up guidance)."""
    b = KEY_BLOCK
    while b < n and b < 16384:
        b *= 2
    return b if n <= b else -(-n // 16384) * 16384


def bucket(n: int, buckets=ROW_BUCKETS) -> int:
    for b in buckets:
        if n <= b:
            return b
    return -(-n // buckets[-1]) * buckets[-1]


def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


# residual gates: the two coefficients precomputed once at load (gate_coefs, [2, H]) instead of sigmoid / softplus /
# exp / sqrt of the constant weight in every region (C1 op trace: ~25 of 35 HLO per MoE layer); env ERGO_GATE_PRE=1
GATE_PRE = os.environ.get("ERGO_GATE_PRE", "0") == "1"
GATE_KEYS = ("post_attention_residual", "post_ffn_residual")


def gate_coefs(w):
    """Residual-gate weight [H] -> [2, H] (a, b) of `_gate`, with the same expressions (host, at load)."""
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    return torch.stack([a, b])


def _gate(branch, resid, w):
    if w.dim() == 2:  # precomputed (a, b) (gate_coefs, ERGO_GATE_PRE=1)
        return w[0] * branch + w[1] * resid
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    return a * branch + b * resid


def _rope(x, cos, sin):  # x [..., T, h, D] interleaved pairs; cos/sin [..., T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * cos.unsqueeze(-2) + rot * sin.unsqueeze(-2)


# ------------------------------------------------------------------------------------------------ region bodies
def attn_body(x, rows, out_rows, cos, sin, qpos, slots_w, slots_r, kpos, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp,
              a_out, *, B: int, Tq: int, tq: int, kvh: int, D: int, eps: float, local: bool, scale: float, ar,
              ag=None, local_impl: str = "torch", fprep=None):
    """x [R, H] f32; rows / out_rows / slots_w [B*Tq]; cos/sin [B*Tq, D]; qpos [B, Tq]; slots_r / kpos [B, S];
    Kp/Vp [slots, kvh, D] bf16 (mutated); a_out [R+1, H] f32 (mutated).
    Sequence-parallel prefill (one request's chunk split over the DP groups): slots_w is [dp*B*Tq], the write slots in
    this group's pool of every group's rows: K / V are all-gathered over attn_dp first, so every group's ring holds
    the whole chunk."""
    fused = local and str(local_impl).startswith("fused")
    if fused and Tq == 1 and local_impl in ("fused", "fusedn"):
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_decode
        xr = x.index_select(0, rows)
        kn = local_impl == "fusedn"
        part = fused_local_decode(xr if kn else _rms(xr, w_norm, eps), wqkv, q_norm, k_norm, cos, sin, qpos, slots_w,
                                  slots_r, wo_T, Kp, Vp, tq, eps, scale, prep=fprep, gamma=w_norm if kn else None)
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    if fused and Tq == 1 and local_impl == "fused_v":
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_verify
        part = fused_local_verify(_rms(x.index_select(0, rows), w_norm, eps), wqkv, q_norm, k_norm, cos, sin, qpos,
                                  slots_w, slots_r, wo_T, Kp, Vp, tq, eps, scale, ag, prep=fprep)
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    h = _rms(x.index_select(0, rows), w_norm, eps).to(MM)
    qkv = (h @ (wqkv if fused else wqkv.T)).float()
    q = qkv[:, :tq * D].view(-1, tq, D)
    k = qkv[:, tq * D:(tq + kvh) * D].view(-1, kvh, D)
    v = qkv[:, (tq + kvh) * D:].view(-1, kvh, D)
    q = _rms(q, q_norm, eps)
    k = _rms(k, k_norm, eps)
    if local:
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    if slots_w.shape[0] != k.shape[0]:  # SP prefill: single [k | v] all-gather over attn_dp (bitwise, j793)
        kv = ag(torch.cat([k.to(Kp.dtype), v.to(Vp.dtype)], -1).contiguous(), "attn_dp")
        Kp.index_copy_(0, slots_w, kv[..., :D].contiguous())
        Vp.index_copy_(0, slots_w, kv[..., D:].contiguous())
    else:
        Kp.index_copy_(0, slots_w, k.to(Kp.dtype))
        Vp.index_copy_(0, slots_w, v.to(Vp.dtype))
    if local and Tq == 1 and local_impl == "nkiv" and fprep is not None and "tab" in fprep:
        # shared-window verify core (ops/attn_local.py): each verify block's window pages read once for its rows,
        # the rows' own K / V from SBUF; index tensors from NeuronOps.begin (`lsw`, host, once per step)
        from merlin.serving.ergo.neuron.ops.attn_local import local_verify_attn
        o = local_verify_attn(q, k, v, Kp, Vp, fprep, scale).reshape(B * Tq, tq * D)
        part = (o.to(MM) @ wo_T).float()
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    if local and Tq == 1 and local_impl == "nki":  # nkiv without `lsw` falls back to torch core below (95841b9)
        from merlin.serving.ergo.neuron.ops.attn_local import local_decode_attn
        o = local_decode_attn(q, Kp, Vp, slots_r, kpos, qpos, scale).reshape(B * Tq, tq * D)
        part = (o.to(MM) @ wo_T).float()
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    if local and B == 1 and Tq >= PAGE and Tq % PAGE == 0 and D == PAGE and local_impl != "torch":
        from merlin.serving.ergo.neuron.ops.attn_local import local_prefill_attn
        o = local_prefill_attn(q, Kp, Vp, slots_r, kpos, qpos, scale, window=WINDOW, prep=fprep)
        part = (o.to(MM) @ wo_T).float()
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    S = slots_r.shape[1]
    K = Kp.index_select(0, slots_r.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, slots_r.reshape(-1)).view(B, S, kvh, D).float()
    g = tq // kvh
    qb = q.view(B, Tq, kvh, g, D)
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale  # [B, kvh, g, Tq, S]
    m = kpos[:, None, :] <= qpos[:, :, None]  # [B, Tq, S]
    if local:
        m = m & (kpos[:, None, :] > qpos[:, :, None] - WINDOW)
    s = s.masked_fill(~m[:, None, None], float("-inf"))
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B * Tq, tq * D)
    part = (o.to(MM) @ wo_T).float()
    a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
    return a_out


def ffn_dense_body(x, a, n, up, down_T, *, eps, gath, red):
    """Dense layer 0, TP over the intermediate on every rank of the world: rows gathered over the DP groups (`gath`,
    identity at attn_dp 1), partial sums reduced back to the own group's rows (`red`)."""
    x = _gate(_rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    h = gath(_rms(x, n["ffn_norm"], eps).to(MM))
    y = (torch.relu((h @ up.T).float()).square().to(MM) @ down_T).float()
    f = red(y)
    return _gate(_rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def ffn_moe_body(x, a, n, gate, ups, ups_s, downs, downs_s, enorm, sh_up_T, sh_down, e0, rmask, *, eps, top_k,
                 scaling, gath, red):
    """MoE layer, EP over the world (all-gather dispatch): every rank routes the rows of all DP groups (`gath`),
    computes its local experts densely with routing-weight masks and its shared-expert TP slice, and one reduction
    (`red`) of [routed | shared] partials returns the own group's rows."""
    assert gate.dim() == 2 and gate.shape[0] > 1, "torch MoE needs the [H, E] router (moe_kl.gate_full for ONE_COPY)"
    x = _gate(_rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    hf = gath(_rms(x, n["ffn_norm"], eps))
    rmask = gath(rmask)
    h = hf.to(MM)
    logits = h.float() @ gate.float()
    sc = torch.sigmoid(logits)
    ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices
    w = sc.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float() * rmask  # padded rows route nowhere
    routed = torch.zeros_like(hf)
    for j in range(ups.shape[0]):  # the rank's local experts, dense over all rows (routing weight 0 if unrouted)
        wj = (w * (ids == e0 + j).float()).sum(-1, keepdim=True)
        up = ups[j].to(MM) * ups_s[j].to(MM)
        down = downs[j].to(MM) * downs_s[j].to(MM)
        y = (torch.relu((h @ up).float()).square().to(MM) @ down).float()
        routed = routed + _rms(y, enorm[j], eps) * wj
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    both = red(torch.cat([routed, sh], dim=-1))
    Hd = routed.shape[1]
    f = both[:, :Hd] + _rms(both[:, Hd:], n["shared_norm"], eps)
    return _gate(_rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


LSYNC_PAGES = 6  # local ring pages one ring sync moves (window 512 + a partial page; padded: one lsync graph)


def lsync_body(src_rows, dst_rows, pools, *, ag):
    """Ring sync (KV op "lsync"; generic since 2026-12-05, from dspark's drafter): rows `src_rows` [n] of this rank's
    local pools (meaningful on the source group's ranks), all-gathered over attn_dp; the source group's block
    (`dst_rows[1]` picks it) is written at `dst_rows[0]` (a helper group's pages; scratch elsewhere). pools: [(K, V)]
    of every local layer. The gathered block is consumed at once (no read after another collective)."""
    buf = torch.stack([torch.stack([K.index_select(0, src_rows), V.index_select(0, src_rows)]) for K, V in pools])
    allb = ag(buf.permute(2, 0, 1, 3, 4).contiguous(), "attn_dp")     # [dp * n, L, 2, kvh, D]
    mine = allb.index_select(0, dst_rows[1])                          # the source group's block
    for li, (K, V) in enumerate(pools):
        K.index_copy_(0, dst_rows[0], mine[:, li, 0])
        V.index_copy_(0, dst_rows[0], mine[:, li, 1])
    return dst_rows


def ring_sync(ops, op, body=None):
    """KV op ("lsync", src_group, {dst_group: [(src_page, dst_page), ..]}), in every group's op list (a collective
    over attn_dp): the helper groups' local pages `dst_page` (every local layer) become copies of the source group's
    `src_page`. Page lists of all destinations have the same length and the same source pages. Used by SP prefill of
    prefix-hit follow-ups (scaffold) and dspark verify streaks."""
    _, src_g, moves = op
    lists = list(moves.values()) or [[]]
    n0 = len(lists[0])
    assert all(len(x) == n0 for x in lists) and n0 <= LSYNC_PAGES
    n = LSYNC_PAGES  # fixed shape (one graph): padded with scratch -> scratch moves
    sp_ = ops.lp - 1  # the local pool's scratch page
    src_pages = [s for s, _ in lists[0]] + [sp_] * (n - n0)
    tok = torch.arange(PAGE)
    src_rows = (torch.tensor(src_pages)[:, None] * PAGE + tok).reshape(-1)
    mine = moves.get(ops.g)
    dpages = [d for _, d in mine] + [sp_] * (n - n0) if mine is not None else [sp_] * n  # not a destination:
    dst = (torch.tensor(dpages)[:, None] * PAGE + tok).reshape(-1)                         # the scratch page
    pick = torch.arange(src_g * n * PAGE, (src_g + 1) * n * PAGE)
    local = [i for i in sorted(ops.pools) if ops.L[i]["kind"] == "local"]
    pools = [ops.pools[i][:2] for i in local]
    (body or lsync_body)(src_rows.to(ops.dev), torch.stack([dst, pick]).to(ops.dev), pools, ag=ops.coll.ag)


def block_body(x, a_out, ws, pools, idx, rmask, e0, emb_args=None, head_args=None, *, specs, lns, tq, kvh, D, eps,
               scale, top_k, scaling, ar, gath, red, ag=None, cp=1, cp_impl="torch", a2a=None, moe_fn=None,
               moe_kw=(), local_impl="torch", rmask_all=None, feed_world=0, caps=None, spec_local=False,
               kprev=None, kstk=(), kahead=0, spec_feed=0):
    """Several layers in ONE region: for each layer, every attention launch of the step (`lns` of (B, Tq)) then its
    FFN / MoE. Identical blocks reuse one compiled graph. Supports DSPARK target-layer captures (`caps`), gathered
    verify-block local KV writes (`spec_local`), and pipelined ahead-verify (`kprev`, `kstk`, `kahead`, `spec_feed`)."""
    if spec_local:
        local_impl = "fused_v" if str(local_impl).startswith("fused") else local_impl
    if kprev is not None and kstk:  # dspark ahead verify: variant k of the k-stacked launches
        kdev = kprev[kahead:kahead + 1]
        idx = [_ksel(ix, kdev) if j in kstk else ix for j, ix in enumerate(idx)]
    if emb_args is not None and len(emb_args) > 3 and spec_feed:
        x = embed_body(spec_feed_ids(emb_args[3], emb_args[0], N=spec_feed), emb_args[1], emb_args[2], gath=gath,
                       red=red)
    elif emb_args is not None and len(emb_args) > 3:
        x = embed_body(feed_ids(emb_args[3], emb_args[0], world=feed_world), emb_args[1], emb_args[2], gath=gath,
                       red=red)
    elif emb_args is not None:
        x = embed_body(*emb_args, gath=gath, red=red)
    R = x.shape[0]
    capl = []
    fprep = {}
    if local_impl in ("fused", "fusedn", "fused_v"):
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_prep
        for k_, ((_, Tq_), ix_) in enumerate(zip(lns, idx)):
            if Tq_ == 1 and "local" in ix_:
                c_ = ix_["local"]
                fprep[k_] = fused_local_prep(c_[2], c_[3], c_[4], c_[5], c_[6], tq)
    if local_impl == "nkiv":  # shared-window verify index tensors (host-built in NeuronOps.begin)
        for k_, ((_, Tq_), ix_) in enumerate(zip(lns, idx)):
            if Tq_ == 1 and "lsw" in ix_:
                fprep[k_] = ix_["lsw"]
    if local_impl != "torch" and D == PAGE:
        from merlin.serving.ergo.neuron.ops.attn_local import local_prefill_prep
        for k_, ((B_, Tq_), ix_) in enumerate(zip(lns, idx)):
            if B_ == 1 and Tq_ >= PAGE and Tq_ % PAGE == 0 and "local" in ix_:
                c_ = ix_["local"]
                fprep[k_] = local_prefill_prep(c_[6], c_[4], window=WINDOW)
    for li, ((kind, moe), Ld, pl) in enumerate(zip(specs, ws, pools)):
        Kp, Vp = pl[0], pl[1]
        sc = tuple(pl[2:4]) if len(pl) > 2 else None  # FP8 global KV scales (Ks, Vs)
        for k_, ((B, Tq), ix) in enumerate(zip(lns, idx)):
            if kind == "global" and cp > 1:
                a_out = _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, cp_impl, ar, ag, a2a, sc)
                continue
            rows, orows, cos, sin, qpos, sw, sr, kp = ix[kind]
            a_out = attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, Ld["n"]["attention_norm"], Ld["wqkv"],
                              Ld["n"]["q_norm"], Ld["n"]["k_norm"], Ld["wo_T"], Kp, Vp, a_out, B=B, Tq=Tq, tq=tq,
                              kvh=kvh, D=D, eps=eps, local=kind == "local", scale=scale, ar=ar, ag=ag,
                              local_impl=local_impl, fprep=fprep.get(k_) if kind == "local" else None)
        a = a_out[:R]
        if moe and moe_fn is not None:
            x = moe_fn(x, a, Ld, rmask, e0, eps=eps, top_k=top_k, scaling=scaling, ar=ar, gath=gath, red=red,
                       rm_all=rmask_all, **dict(moe_kw))
        elif moe:
            x = ffn_moe_body(x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"], Ld["downs_s"],
                             Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], e0, rmask, eps=eps, top_k=top_k,
                             scaling=scaling, gath=gath, red=red)
        else:
            x = ffn_dense_body(x, a, Ld["n"], Ld["up"], Ld["down_T"], eps=eps, gath=gath, red=red)
        if caps is not None and li in caps:
            capl.append(x)
    pair = head_body(x, *head_args, eps=eps, gath=gath, ag=ag) if head_args is not None else None
    if caps is not None:
        return ((x, pair) if head_args is not None else (x,)) + (torch.stack(capl),)
    if head_args is not None:
        return x, pair
    return x


def _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc=None):
    from . import cp_attn as CPA
    rows, orows = ix["local"][0], ix["local"][1]
    args = (x, rows, orows, Ld["n"]["attention_norm"], Ld["wqkv"], Ld["n"]["q_norm"], Ld["n"]["k_norm"], Ld["wo_T"],
            Kp, Vp, a_out, ix["cp"])
    sp = 2 if "hsel" in ix["cp"] else 1  # KV split across the TP pair (cp_attn._pair_heads)
    kw = dict(tq=tq, D=D, cp=cp, eps=eps, scale=scale, impl=impl, mm=MM, ar=ar, ag=ag, a2a=a2a, sp=sp, sc=sc)
    if Tq == 1:
        return CPA.cp_decode_body(*args, B=B, **kw)
    return CPA.cp_prefill(*args, Tq=Tq, **kw)


def cp_attn_body(x, a_out, Ld, Kp, Vp, ix, sc=None, *, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a):
    """One global layer's CP attention launch as its own region (per-layer path); sc = FP8 KV scales or None."""
    return _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc)


def _spread_pads(ids, rmask, n_experts: int):
    """Padded rows (weight 0) still occupy route slots in the kernels' tables: send them to distinct experts in turn
    instead of all to the padding row's top-8."""
    T, K = ids.shape
    spread = (torch.arange(T, device=ids.device).view(T, 1) * K + torch.arange(K, device=ids.device).view(1, K)) \
        % n_experts
    return torch.where(rmask > 0, ids, spread.to(ids.dtype))


def moe_pre_body(x, a, n, gate_b, bias_r, gate, rmask, *, kernel_router: bool, top_k: int, scaling: float,
                 gath=lambda t: t):
    """MoE pre-step: residual update after attention, ffn_norm, and router."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from .moe_kl import gate_full
    En = bias_r.shape[1] if bias_r is not None else gate.shape[1]
    x = _gate(_rms(a, n["post_attention_norm"], eps_g()), x, n["post_attention_residual"])
    h = gath(_rms(x, n["ffn_norm"], eps_g()).to(MM))
    rmask = gath(rmask)
    if kernel_router:
        w8, ids = MD.route(h, {"gate_b": gate_b, "bias_r": bias_r})
    else:
        gate = gate_full(gate, {"gate_b": gate_b, "bias_r": bias_r})
        sc = torch.sigmoid(h.float() @ gate.float())
        ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices.to(torch.int32)
        w8 = sc.gather(1, ids.long())
        w8 = (w8 / (w8.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float()
    return x, h, w8 * rmask, _spread_pads(ids, rmask, En)


EPS = 1e-12


def eps_g():
    return EPS


FEED = -1  # step pipelining: SeqRows.tokens == [FEED] = "this row's id is the previous step's sampled token" (on device)


def feed_ids(prev_pair, tmh, *, world: int):
    """Step pipelining: the fed ids of a decode step from the PREVIOUS step's head output, on device. prev_pair =
    head_body's [world * dp * Ts, 2] (per vocab shard (max, argmax)); tmh [3, R] long = (host ids, index of the row's
    request in the previous step's sampled rows, 1 = take the device token). Token = the shard with the largest max,
    the lowest shard among equal maxima (head_all's host rule)."""
    v = prev_pair.view(world, -1, 2)
    best = v[:, :, 0].argmax(dim=0)
    tok = v[:, :, 1].gather(0, best[None]).reshape(-1).long()
    return torch.where(tmh[2] > 0, tok.index_select(0, tmh[1]), tmh[0])


def embed_body(ids, emb, lo, *, gath, red):
    """Vocab-sharded lookup over the world: ids of all DP groups gathered, each rank's vocab slice, reduced back."""
    ids = gath(ids)
    loc = ids - lo
    ok = (loc >= 0) & (loc < emb.shape[0])
    e = emb.index_select(0, torch.where(ok, loc, torch.zeros_like(loc))).float() * ok[:, None].float()
    return red(e)


def head_body(x, rows, norm_w, out_shard, lo, *, eps, gath, ag):
    """Final norm of the sampled rows, gathered over the DP groups, vocab-sharded logits, per-shard (max, argmax)
    all-gathered over the world: [world * dp * rows, 2]."""
    h = gath(_rms(x.index_select(0, rows), norm_w, eps).to(MM))
    logits = (h @ out_shard.T).float()
    mx, am = logits.max(dim=-1)
    pair = torch.stack([mx, (am + lo).float()], dim=-1)  # ids < 2^24: exact in fp32
    return ag(pair, "world")


# ------------------------------------------------------------------------------------------------ the ops object
def _ahead_spec(batch):
    """dspark pipelined verify: (rid, K variants = its pieces) when `batch` is an ahead verify step, else None."""
    if not batch.spec:
        return None
    rid, info = next(iter(batch.spec.items()))
    if not info.get("ahead"):
        return None
    return rid, sum(1 for s in batch.seqs if s.rid == rid)


def _kstack(trees: list):
    """Stack the k-variants of a launch's index tree (lists / dicts of tensors) on a new leading axis."""
    t0 = trees[0]
    if isinstance(t0, torch.Tensor):
        return torch.stack(trees)
    if isinstance(t0, dict):
        return {k: _kstack([t[k] for t in trees]) for k in t0}
    if isinstance(t0, (list, tuple)):
        return type(t0)(_kstack([t[i] for t in trees]) for i in range(len(t0)))
    assert all(t == t0 for t in trees), "a non-tensor index part differs between k-variants"
    return t0


def _ksel(tree, k):
    """Variant k (a [1] long tensor) of a `_kstack`ed index tree (in the region: one select for every consumer)."""
    if isinstance(tree, torch.Tensor):
        return tree.index_select(0, k).reshape(tree.shape[1:])
    if isinstance(tree, dict):
        return {key: _ksel(v, k) for key, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_ksel(v, k) for v in tree)
    return tree


def spec_feed_ids(prev, tmh, *, N: int):
    """Pipelined dspark verify: an ahead verify step's token ids from the previous step's drafter output on device,
    prev = [drafts N | k | g]: piece 0 <- g[k], piece t <- drafts[t - 1]. tmh [3, R] long = (host ids, piece index t,
    1 = take the device token)."""
    k = prev[N:N + 1]
    g0 = prev.index_select(0, N + 1 + k)
    t = tmh[1]
    d = prev.index_select(0, torch.clamp(t - 1, 0, N - 1))
    tok = torch.where(t == 0, g0.expand_as(t), d)
    return torch.where(tmh[2] > 0, tok, tmh[0])


# ERGO_KV_SLAB=1 (e52cf51 / 62cc43b, verified j1046): host-tier spills/fills as one synchronous contiguous slab per
# batch per pool kind across take()'s hfree interleave — kv_pack_body + one D2H per part into a reused host staging
# slab + host index_copy_ into a chunked HostArena; fills are the reverse (arena -> staging -> H2D -> kv_unpack_body).
KV_BATCH_PAGES = (4, 16, 64, 256)
KV_BATCH_BYTES = int(float(os.environ.get("ERGO_KV_BATCH_MB", "32")) * 2**20)
KV_SLAB = os.environ.get("ERGO_KV_SLAB", "0") == "1"
KV_SLAB_CHUNK_BYTES = 64 * 2**20


class HostArena:
    """ERGO_KV_SLAB: one pool kind's host tier on one rank. Per part a list of chunks [L, CH * PAGE, ...] (contiguous
    pageable host tensors), a slot per host id, and per page bucket a reused contiguous staging slab [L, nb * PAGE, ...].
    FP8 parts move through uint8 views on the host (byte copies; torch has no CPU fp8 index ops).
    put / get copy each run of consecutive slots (in one chunk, in batch order) with one slice copy_ per part (issues
    80 / 104); the free slots are a min-heap (smallest first), so a batch's slots come out ascending and mostly
    consecutive and the runs stay long after spill / fill churn."""

    def __init__(self, per_page: list, buckets):
        self.per_page = per_page
        page_bytes = self.page_bytes = sum(int(torch.Size(sh).numel()) * torch.empty(0, dtype=dt).element_size() for sh, dt in per_page)
        self.CH = max(1, KV_SLAB_CHUNK_BYTES // max(1, page_bytes))
        self.chunks: list = []
        self.slot: dict = {}
        self.free: list = []  # (a heap)
        self.next = 0
        self.hold: list | None = None  # slots released inside an open window (begin_window), freed at end_window
        self.reserved = 0  # slots allocated at start-up (`reserve`); a chunk past them is counted in `grown`
        self.grown, self.grown_s = 0, 0.0
        self.stage: dict = {}
        for nb in buckets:
            self.staging(nb)

    @staticmethod
    def _u8(t):
        return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t

    def staging(self, nb: int):
        if nb not in self.stage:
            self.stage[nb] = self._parts(host_tier.region(self.page_bytes * nb), nb)
        return self.stage[nb]

    def _parts(self, buf, n: int) -> list:
        """The parts [L, n * PAGE, ...] of n pages, one after the other in the uint8 buffer `buf`."""
        out, o = [], 0
        for sh, dt in self.per_page:
            shape = (sh[0], n * sh[1]) + tuple(sh[2:])
            nb = int(torch.Size(shape).numel()) * torch.empty(0, dtype=dt).element_size()
            out.append(buf[o:o + nb].view(dt).reshape(shape))
            o += nb
        return out

    def reserve(self, slots: int, cpus=()) -> int:
        """Allocate and touch chunks for `slots` slots now (at start-up; the warm-up's own chunks go). -> bytes"""
        assert not self.slot, "the host tier is reserved while it is empty"
        self.chunks, self.free, self.next = [], [], 0
        n, cb = -(-slots // self.CH), self.CH * self.page_bytes
        buf = host_tier.region(n * cb, cpus)
        self.chunks = [self._parts(buf[i * cb:(i + 1) * cb], self.CH) for i in range(n)]
        self.reserved = n * self.CH
        return n * cb

    def _grow(self) -> None:
        chunk, dt = host_tier.timed(host_tier.region, self.CH * self.page_bytes)
        self.chunks.append(self._parts(chunk, self.CH))
        if self.reserved:
            self.grown += 1
            self.grown_s += dt
            import logging
            logging.getLogger("ergo.service").warning(
                "HOST TIER GREW while serving: chunk %d past the %d slots reserved at start-up, %.3f s", self.grown,
                self.reserved, dt)

    def full(self) -> bool:
        """The next slot would grow a reserved arena, but slots released in the open window are waiting for its end."""
        return bool(self.reserved and self.hold and not self.free and self.next >= len(self.chunks) * self.CH)

    def begin_window(self) -> None:
        self.hold = []

    def end_window(self) -> None:
        for s_ in self.hold or ():
            heapq.heappush(self.free, s_)
        self.hold = None

    def _drop(self, s_: int) -> None:
        if self.hold is not None:
            self.hold.append(s_)
        else:
            heapq.heappush(self.free, s_)

    def alloc(self, hid) -> int:
        old = self.slot.pop(hid, None)
        if old is not None:
            self._drop(old)
        s_ = heapq.heappop(self.free) if self.free else self.next
        if s_ == self.next:
            self.next += 1
        while s_ // self.CH >= len(self.chunks):
            self._grow()
        self.slot[hid] = s_
        return s_

    def release(self, hid) -> bool:
        s_ = self.slot.pop(hid, None)
        if s_ is None:
            return False
        self._drop(s_)
        return True

    def clear(self) -> None:
        self.slot.clear()
        self.free = list(range(self.next))  # (ascending: a heap)

    def _runs(self, slots):
        """[(chunk, page offset in it, batch page index, pages)]: maximal runs of consecutive slots in one chunk."""
        out: list = []
        for j, s_ in enumerate(slots):
            c, o = divmod(s_, self.CH)
            if out and out[-1][0] == c and out[-1][1] + out[-1][3] == o and out[-1][2] + out[-1][3] == j:
                out[-1][3] += 1
            else:
                out.append([c, o, j, 1])
        return out

    def put(self, slots, stg) -> None:
        for c, o, j, k in self._runs(slots):
            for jp, st in enumerate(stg):
                self._u8(self.chunks[c][jp])[:, o * PAGE:(o + k) * PAGE].copy_(self._u8(st)[:, j * PAGE:(j + k) * PAGE])

    def get(self, slots, stg) -> None:
        for c, o, j, k in self._runs(slots):
            for jp, st in enumerate(stg):
                self._u8(st)[:, j * PAGE:(j + k) * PAGE].copy_(self._u8(self.chunks[c][jp])[:, o * PAGE:(o + k) * PAGE])

    def read(self, hid):
        """(tests / debug) Host copy of one host id as per-layer, per-part [PAGE, ...]."""
        c, o = divmod(self.slot[hid], self.CH)
        rows = slice(o * PAGE, (o + 1) * PAGE)
        L = self.per_page[0][0][0]
        return [tuple(self.chunks[c][jp][li, rows] for jp in range(len(self.per_page))) for li in range(L)]


def kv_pack_body(parts, rows):
    """Batched spill: rows [n] of every layer's pool parts -> per part index, [L, n, ...] (one host copy each)."""
    return tuple(torch.stack([t.index_select(0, rows) for t in ts]) for ts in parts)


def kv_unpack_body(parts, rows, staged):
    """Batched fill: staged[j] [L, n, ...] written at rows [n] of every layer's part j (in place)."""
    for ts, st in zip(parts, staged):
        for li, t in enumerate(ts):
            if t.dtype == torch.float8_e4m3fn and t.device.type == "cpu":
                t.view(torch.uint8).index_copy_(0, rows, st[li].view(torch.uint8))
            else:
                t.index_copy_(0, rows, st[li])
    return rows


class NeuronOps:
    """Weights, KV pools and compiled regions of one rank. `coll` maps group names to process groups (functional
    collectives); `device` is the rank's neuron device."""

    def __init__(self, cfg, layout, rank: int, synth, global_pages: int, local_pages: int, coll, device,
                 profile: bool = False, log=print, mm_dtype=torch.bfloat16):
        assert layout.attn_cp == 1 and (not layout.kv_split or layout.global_cp_over_dp), \
            f"v0/v1-lite ops: no attn_cp, KV split only with CP over the DP groups ({layout.summary()})"
        self.cfg, self.layout, self.rank, self.coll, self.dev, self.log = cfg, layout, rank, coll, device, log
        # global layers context-parallel over the DP groups (cp_attn.py): pages striped by group (kvcache.GlobalPool)
        self.cp = layout.attn_dp if layout.global_cp_over_dp else 1
        # + KV split across the TP pair (kv_split): the 2 ranks sharing a KV head hold alternate stripes of its pages:
        # ns = 2 x cp stripes, this rank's stripe = g + cp * (pair position) (cp_attn module docstring)
        self.sp = 2 if (self.cp > 1 and layout.kv_split) else 1
        self.ns = self.cp * self.sp
        _g, _, _t = layout.attn_coords(rank)
        self.stripe = _g + self.cp * (_t % self.sp)
        self.pair_u = _t % self.sp
        from .stripes import StripeMap
        # page placement (stripes.py): kv_split_from > 0 gates the split (a sequence's first pages stay replicated in
        # the pair: short contexts keep the H4 attention; j178), kv_split_rep_pages = replicated pages per rank
        self.smap = StripeMap(self.cp, global_pages - 1, self.sp,
                              (layout.kv_split_from // PAGE) if self.sp > 1 else None,
                              (layout.kv_split_rep_pages or None) if self.sp > 1 else None) if self.cp > 1 else None
        self.cp_impl = "torch" if str(device) == "cpu" else "nki"
        self.kv_fp8 = getattr(layout, "global_kv_dtype", "bf16") == "fp8"
        assert not self.kv_fp8 or self.cp > 1, "FP8 global KV needs the CP attention path (global_cp_over_dp)"
        self.profile = profile
        self.options = {"block": 1, "block_prefill": 1}
        if self.kv_fp8 and self.cp_impl != "torch":  # FP8 global KV on device: prefill chunks dequantize in kernel
            self.options["cp_flat_dq"] = 1
            from . import cp_attn as _CPA
            _CPA.FLAT_DQ = True
        self.times: dict[str, list] = {}
        c = cfg
        H, D, Hq, Hkv, E = c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.num_experts
        _, _, a = layout.attn_coords(rank)
        self.tq, self.kvh = Hq // layout.attn_tp, max(Hkv // layout.attn_tp, 1)
        tq, kvh = self.tq, self.kvh
        assert layout.dense_tp == layout.moe_ep * layout.moe_tp == layout.lm_tp == layout.world, \
            "dense / shared / experts / vocab over the whole world (one reduction of [routed | shared] partials)"
        self.dp, self.g = layout.attn_dp, layout.attn_coords(rank)[0]
        # Coll.red's small-row path selects this group's rows by an index tensor (a graph input, not a constant):
        # the region graphs stay identical on every rank, so one rank's precompile serves all (warm-up phase A)
        coll.gsel = {n: torch.arange(self.g * n, (self.g + 1) * n, dtype=torch.long).to(device) for n in (1, 2, 4, 8, 16, 32)}
        di = rank % layout.dense_tp
        li = rank % layout.lm_tp
        ep, _ = layout.moe_coords(rank)
        self.e_per = E // layout.moe_ep
        self.e0 = ep * self.e_per
        self.e0_t = torch.tensor(self.e0, dtype=torch.long, device=device)
        global MM, EPS
        MM = mm_dtype
        EPS = cfg.rms_norm_eps
        to = lambda t: t.to(device=device, dtype=mm_dtype) if t.dtype == torch.bfloat16 else t.to(device)  # noqa: E731
        t0 = time.time()
        V = c.vocab_size
        vs = V // layout.lm_tp
        self.vlo = torch.tensor(li * vs, dtype=torch.long, device=device)  # a tensor: one graph for every rank
        self.emb = to(synth.rows("tok_embeddings", li * vs, (li + 1) * vs))
        self.out = to(synth.rows("output", li * vs, (li + 1) * vs))
        self.final_norm = to(synth.final_norm())
        self.L = []
        for i in range(c.num_hidden_layers):
            p = f"layers.{i}."
            nh = dict(synth.norms(i))
            # the rank's expert-norm rows only, sliced on the HOST: [256, H] is 8 MiB per MoE layer (engine2, 0.49 GiB
            # per core); a device-side slice + clone hit 'nrt_tensor_copy ... Cannot copy 18446744073708503040 bytes'
            # at load on every rank (j189)
            en = nh.pop("expert_norm", None)
            n = {k: to(gate_coefs(v) if GATE_PRE and k in GATE_KEYS else v) for k, v in nh.items()}
            q = synth.rows(p + "wqkv", a * tq * D, (a + 1) * tq * D)
            k0 = (a * Hkv // layout.attn_tp) if layout.attn_tp > Hkv else a * kvh  # KV head (replicated if tp > 8)
            kk = synth.rows(p + "wqkv", Hq * D + k0 * D, Hq * D + (k0 + kvh) * D)
            vv = synth.rows(p + "wqkv", (Hq + Hkv) * D + k0 * D, (Hq + Hkv) * D + (k0 + kvh) * D)
            Ld = dict(n=n, wqkv=to(torch.cat([q, kk, vv])), wo_T=to(synth.rows(p + "wo_T", a * tq * D, (a + 1) * tq * D)),
                      kind="global" if c.is_global(i) else "local")
            if c.is_moe(i):
                Fs, dsh = c.shared_intermediate_size // layout.dense_tp, di
                one_copy = os.environ.get("ERGO_MOE_ONE_COPY", "0") == "1" and layout.moe_tp == 1
                # ERGO_MOE_ONE_COPY: no device copy of the torch router [H, E] (252 MiB/rank); served routers read
                # blocked gate_b, and torch-router paths rebuild [H, E] via moe_kl.gate_full
                Ld["gate"] = to(torch.zeros(1, dtype=torch.bfloat16)) if one_copy else to(synth.full(p + "gate"))
                Ld["sh_up_T"] = to(synth.rows(p + "shared_up_T", dsh * Fs, (dsh + 1) * Fs))
                Ld["sh_down"] = to(synth.rows(p + "shared_down", dsh * Fs, (dsh + 1) * Fs))
                pk = synth.expert_e4m1(i) if layout.moe_tp == 1 and hasattr(synth, "expert_e4m1") else None
                ex = [synth.expert(i, e) for e in range(self.e0, self.e0 + self.e_per)] if pk is None else None
                if pk is not None and not one_copy:
                    raise ValueError(
                        f"layer {i}: pre-packed E4M1 shards require ERGO_MOE_ONE_COPY=1 "
                        "(the packed kernel copy is the only expert copy; torch MoE cannot read it)"
                    )
                if one_copy and pk is not None:  # pre-packed E4M1 shards (tools/pack_e4m1.py)
                    from merlin.serving.ergo.neuron.ops import moe_device as MD
                    sc = [synth.expert_scales(i, e) for e in range(self.e0, self.e0 + self.e_per)]
                    Lk = MD.ep_layer_weights(None, torch.stack([x[0] for x in sc]), None, torch.stack([x[1] for x in sc]),
                                             en[self.e0:self.e0 + self.e_per].float(),
                                             synth.full(p + "gate").to(torch.bfloat16), nh["router_bias"].float(),
                                             list(range(self.e_per)), e4m1_packed=pk)
                elif one_copy:  # kernel layout built on the host at load: the torch copy never reaches the device
                    from merlin.serving.ergo.neuron.ops import moe_device as MD
                    Lk = MD.ep_layer_weights(torch.stack([x[0] for x in ex]), torch.stack([x[1] for x in ex]),
                                             torch.stack([x[2] for x in ex]), torch.stack([x[3] for x in ex]),
                                             en[self.e0:self.e0 + self.e_per].float(),
                                             synth.full(p + "gate").to(torch.bfloat16), nh["router_bias"].float(),
                                             list(range(self.e_per)))
                if one_copy:
                    if Lk.get("e4m1"):
                        self._e4m1_rounded = getattr(self, "_e4m1_rounded", 0) + Lk["e4m1_rounded"]
                    Lk["local"] = torch.arange(self.e0, self.e0 + self.e_per, dtype=torch.int64)
                    Lk["local_rep"] = Lk["local"].float().view(1, -1).repeat(128, 1).contiguous()
                    self.__dict__.setdefault("_nki_L_load", {})[i] = {
                        k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in Lk.items()}
                else:
                    Ld["ups"] = to(torch.stack([x[0] for x in ex]))
                    Ld["ups_s"] = to(torch.stack([x[1] for x in ex]))
                    Ld["downs"] = to(torch.stack([x[2] for x in ex]))
                    Ld["downs_s"] = to(torch.stack([x[3] for x in ex]))
                # ONE_COPY: share the kernel copy's nw (fp32, 7.9 MiB/rank) instead of a second device tensor
                Ld["enorm"] = (self._nki_L_load[i]["nw"] if one_copy
                               else to(en[self.e0:self.e0 + self.e_per].contiguous()))
            else:
                F = c.first_dense_intermediate_size // layout.dense_tp
                Ld["up"] = to(synth.rows(p + "up", di * F, (di + 1) * F))
                Ld["down_T"] = to(synth.rows(p + "down_T", di * F, (di + 1) * F))
            self.L.append(Ld)
        log(f"weights built + on device in {time.time() - t0:.1f} s")
        if getattr(self, "_nki_L_load", None):  # ERGO_MOE_ONE_COPY: torch MoE reads the kernel copy (moe_kl.py)
            self._free_torch_experts = True
            self._nki_moe_init()
            Lk = next(iter(self._nki_L_load.values()))
            if str(device) != "cpu" and Lk.get("lr") and self.e_per <= 16:
                from .moe_kl import prefill_self_test
                log(f"prefill MoE kernel self-test ok (rel {prefill_self_test(Lk, device, layout.attn_dp * 1024):.1e})")
        # KV pools: [pages * 128, kvh, D] per layer; the last page is scratch (never allocated by the scheduler)
        self.gp, self.lp = global_pages, local_pages
        self.pools = {}
        for i in range(c.num_hidden_layers):
            n_pages = global_pages if c.is_global(i) else local_pages
            if c.is_global(i) and self.kv_fp8:  # FP8 global KV (kvquant.py): E4M3 pages + per-token fp32 scales
                self.pools[i] = (torch.zeros(n_pages * PAGE, kvh, D, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
                                 torch.zeros(n_pages * PAGE, kvh, D, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
                                 torch.ones(n_pages * PAGE, dtype=torch.float32, device=device),
                                 torch.ones(n_pages * PAGE, dtype=torch.float32, device=device))
                continue
            self.pools[i] = (torch.zeros(n_pages * PAGE, kvh, D, dtype=mm_dtype, device=device),
                             torch.zeros(n_pages * PAGE, kvh, D, dtype=mm_dtype, device=device))
        self.host: dict = {}
        self._spec_on = self._spec_verify = False  # dspark: target-layer captures / a verify block (begin)
        self._compile()

    # ---------------------------------------------------------------------------------------------- regions
    def _compile(self):
        if str(self.dev) == "cpu":  # CPU tests of the region bodies: eager
            self.r_attn, self.r_dense, self.r_moe = attn_body, ffn_dense_body, ffn_moe_body
            self.r_embed, self.r_head = embed_body, head_body
            from .moe_kl import ffn_moe_kl_body, moe_decode_kl_body, moe_prefill_dense_body
            self.r_moe_kl, self.r_moe_pre2 = ffn_moe_kl_body, moe_prefill_dense_body
            self.r_moe_dec_kl = moe_decode_kl_body
            self.r_block = block_body
            self.r_cp = cp_attn_body
            self.r_lsync = lsync_body
            self.r_rc_ag = rc_ag_body
            self.cp_bodies = None
            return
        from libtorch_neuronx_lite.compile.native_backend import register

        import torch._dynamo
        torch._dynamo.config.cache_size_limit = 4096
        torch._dynamo.config.recompile_limit = 4096
        torch._dynamo.config.accumulated_recompile_limit = 1 << 20
        be = register()
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
        self.r_attn = comp(attn_body)
        self.r_lsync = comp(lsync_body)
        self.r_rc_ag = comp(rc_ag_body)
        self.r_dense = comp(ffn_dense_body)
        self.r_moe = comp(ffn_moe_body)
        self.r_embed = comp(embed_body)
        self.r_head = comp(head_body)
        self.r_block = comp(block_body)
        from .moe_kl import ffn_moe_kl_body, moe_decode_kl_body, moe_prefill_dense_body
        self.r_moe_kl, self.r_moe_pre2 = comp(ffn_moe_kl_body), comp(moe_prefill_dense_body)
        self.r_moe_dec_kl = comp(moe_decode_kl_body)
        self.r_cp = comp(cp_attn_body)
        if self.cp > 1:
            from . import cp_attn as CPA
            CPA.kernels()
            self.cp_bodies = dict(qkv=comp(CPA.cp_pre_qkv_body), chunk=comp(CPA.cp_pre_chunk_body),
                                  out=comp(CPA.cp_pre_out_body), chunkb=comp(CPA.cp_pre_chunkb_body),
                                  chunkb0=comp(CPA.cp_pre_chunkb0_body))

    def reset(self) -> None:
        """Request-independent state only: zero the KV pools, drop the host store and per-step buffers."""
        for pl in self.pools.values():  # zero_() on a device pool raises ("ReserveSpace on shared storage", j120)
            for t in pl:  # K, V (+ the FP8 scales)
                t.copy_(torch.zeros(t.shape, dtype=t.dtype, device=t.device))
        self.host.clear()
        for A in self.__dict__.get("_arenas", {}).values():  # ERGO_KV_SLAB host arenas
            A.clear()
        self.times.clear()
        if getattr(self, "dspark", None) is not None:  # the draft ring too (warm-up / service reset)
            self.dspark.reset()

    OPTIONS = {
        "profile": bool,
        "pre_rowcoll": int,
        "block": int,
        "block_prefill": int,
        "block_rows": dict,
        "cp_fixed_pages": int,
        "cp_prefill_flat": int,
        "cp_flat_dq": int,
        "cp_dyn_flat": int,
        "cp_dyn_flat_shared": int,
        "local_attn": str,
        "moe_decode": str,
        "moe_prefill": str,
    }

    def set_option(self, key, value) -> dict:
        if key not in self.OPTIONS:
            raise KeyError(f"unknown engine option {key!r}; known: {sorted(self.OPTIONS)}")
        if key == "profile":
            self.profile = bool(value)
        elif key == "pre_rowcoll":
            self.options[key] = int(value)
        elif key in ("block", "block_prefill"):
            if key == "block_prefill" and int(value) > 1 and int(self.options.get("cp_prefill_flat", 0) or 0) == 2:
                raise ValueError("block_prefill > 1 with cp_prefill_flat=2 is not supported (persistent running state)")
            self.options[key] = max(1, int(value))
            if key == "block_prefill":
                from . import cp_attn as CPA
                CPA.BLOCK_SP_C = 1024 if self.options[key] > 1 else 0
        elif key == "block_rows":
            # Per-bucket multi-layer decode block regions (e.g. {32: 2} or "32:2,16:4"); j938/j964/j1030.
            if isinstance(value, str):
                value = dict(kv.split(":", 1) for kv in value.split(",") if kv.strip())
            m = {int(k): max(1, int(v)) for k, v in dict(value or {}).items()}
            bad = [k for k in m if k < 1]
            if bad:
                raise ValueError(f"block_rows: row buckets {bad} must be >= 1")
            self.options[key] = m
        elif key == "cp_fixed_pages":
            self.options[key] = max(0, int(value))
        elif key == "cp_prefill_flat":
            v = int(value)
            if v not in (0, 2):
                raise ValueError(f"cp_prefill_flat={value!r} (choices 0, 2)")
            if v == 2 and int(self.options.get("block_prefill", 1)) > 1:
                raise ValueError("cp_prefill_flat=2 with block_prefill > 1 is not supported (persistent running state)")
            self.options[key] = v
        elif key == "cp_flat_dq":
            from . import cp_attn as CPA
            self.options[key] = int(value)
            CPA.FLAT_DQ = bool(self.options[key])
        elif key == "cp_dyn_flat":
            from . import cp_attn as CPA
            if int(value) not in (0, 1, 2):
                raise ValueError(f"cp_dyn_flat={value!r} (choices 0, 1, 2)")
            CPA.DYN_FLAT = int(value)
            self.options[key] = int(value)
        elif key == "cp_dyn_flat_shared":  # with cp_dyn_flat, SHARED_S verify groups' parts too (default 1)
            from . import cp_attn as CPA
            CPA.DYN_FLAT_SHARED = int(bool(int(value)))
            self.options[key] = CPA.DYN_FLAT_SHARED
        elif key == "local_attn":
            if value not in ("torch", "nki", "nkiv", "fused", "fusedn"):
                raise ValueError(f"local_attn={value!r} not available (choices ('torch', 'nki', 'nkiv', 'fused', "
                                 "'fusedn'))")
            if value.startswith("fused") and (self.kvh != 1 or self.cfg.head_dim != 128):
                raise ValueError(f"local_attn=fused needs 1 KV head per rank and head_dim 128 ({self.kvh}, "
                                 f"{self.cfg.head_dim})")
            fused_batched_guard(value, getattr(self, "dspark", None))
            was = self.options.get(key, "torch").startswith("fused")
            if was != value.startswith("fused"):  # local layers' wqkv [(tq+2)*D, H] <-> [H, (tq+2)*D]
                for Ld in self.L:
                    if Ld.get("kind") == "local":
                        w = Ld["wqkv"]
                        Ld["wqkv"] = w.cpu().t().contiguous().to(w.device)
            self.options[key] = value
        elif key == "moe_decode":
            if value not in ("torch", "nki"):
                raise ValueError(f"moe_decode={value!r} not available (choices ('torch', 'nki'))")
            if value == "nki":
                self._free_torch_experts = True
                self._nki_moe_init()
            self.options["moe_decode"] = value
        elif key == "moe_prefill":
            if value not in ("torch", "nki2"):
                raise ValueError(f"moe_prefill={value!r} not available (choices ('torch', 'nki2'))")
            if value == "nki2":
                self._free_torch_experts = True
                self._nki_moe_init()
            self.options["moe_prefill"] = value
        return dict(self.options, profile=self.profile)

    def _nki_moe_init(self):
        """Kernel-layout weights of the rank's experts (moe_device.ep_layer_weights) for every MoE layer, built once."""
        if getattr(self, "_nki_L", None) is not None:
            return
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        MD.build_kernels()
        if getattr(self, "_nki_L_load", None):  # ERGO_MOE_ONE_COPY: built at load
            self._nki_L = self._nki_L_load
            return
        self._nki_L = {}
        loc = list(range(self.e0, self.e0 + self.e_per))
        import gc
        for i, Ld in enumerate(self.L):
            if "ups" not in Ld:
                continue
            up, us, dn, ds = (Ld[k].cpu() for k in ("ups", "ups_s", "downs", "downs_s"))
            if self._free_torch_experts:
                for k in ("ups", "ups_s", "downs", "downs_s"):
                    Ld.pop(k, None)
                gc.collect()
            enorm = Ld["enorm"].cpu()
            assert Ld["gate"].dim() == 2, "kernel layout needs the [H, E] router (no ONE_COPY placeholder here)"
            Lk = MD.ep_layer_weights(up, us, dn, ds, enorm, Ld["gate"].cpu().to(torch.bfloat16),
                                     Ld["n"]["router_bias"].cpu(), list(range(self.e_per)))
            Lk["local"] = torch.tensor(loc, dtype=torch.int64)
            Lk["local_rep"] = Lk["local"].float().view(1, -1).repeat(128, 1).contiguous()
            self._nki_L[i] = {k: (v.to(self.dev) if isinstance(v, torch.Tensor) else v) for k, v in Lk.items()}

    LAG = 24  # NRT queues at most 63 executions per core: wait on a fresh output at least LAG launches back
    # Queued launch output bytes (including rewritten buffers) above which the throttle waits too (j605: with only
    # the LAG count, 24 queued nki2 prefill launches held ~0.75-1.4 GiB of region buffers alive and OOMed C32 warm-up
    # at 3600 pages). Decode (~1 MB) keeps full LAG; prefill steps keep the old throttle via `_pre_step`.
    TIMED_MAX_MB = 128.0

    def _fresh(self, o) -> bool:
        """True if `o` is a fresh tensor, not the persistent `self.a_out` buffer rewritten in place by attention
        regions. Reading back a rewritten buffer waits for its LATEST writer, draining the entire NRT queue."""
        a_ = getattr(self, "a_out", None)
        if a_ is None:
            return True
        if o is a_:
            return False
        if not isinstance(o, torch.Tensor) or not isinstance(a_, torch.Tensor):
            return True
        try:
            return o.untyped_storage().data_ptr() != a_.untyped_storage().data_ptr()
        except Exception:  # noqa: BLE001
            return True

    def _timed(self, name, fn, *a, **k):
        if not self.profile:
            out = fn(*a, **k)
            o = out[0] if isinstance(out, (tuple, list)) else out
            if self.__dict__.get("_pre_step"):
                # Prefill steps keep the old throttle (~1 execution in flight): queued nki2 prefill executions hold
                # their region buffers beyond their outputs, OOMing C32 warm-up at 3600 pages (j605 / j610 / j614).
                q0 = self.__dict__.setdefault("_inflight_old", [])
                q0.append(o)
                if len(q0) > self.LAG:
                    q0.pop(0).reshape(-1)[:1].cpu()
                return out
            self.__dict__.pop("_inflight_old", None)  # decode step: release prefill queue references
            q = self.__dict__.setdefault("_inflight", [])
            n = self.__dict__["_nlaunch"] = self.__dict__.get("_nlaunch", 0) + 1
            nb = sum(t.numel() * t.element_size() for t in (out if isinstance(out, (tuple, list)) else (out,))
                     if hasattr(t, "numel") and hasattr(t, "element_size"))
            q.append((n, o if self._fresh(o) else None, nb))  # every launch; wait target only if fresh
            qb = self.__dict__.get("_qbytes", 0) + nb
            cap = self.TIMED_MAX_MB * 2 ** 20
            w, tail_alias = None, False
            while q and (n - q[0][0] >= self.LAG or (cap > 0 and qb > cap)):
                e = q.pop(0)
                qb -= e[2]
                w, tail_alias = (e, False) if e[1] is not None else (w, True)
            if tail_alias:  # newest popped launch has no fresh output: next fresh one covers it (in order), else drain
                while q and q[0][1] is None:
                    qb -= q.pop(0)[2]
                if q:
                    w = q.pop(0)
                    qb -= w[2]
                else:
                    w, qb = (n, o, 0), 0
            if w is not None:
                w[1].reshape(-1)[:1].cpu()
                self.__dict__["_nwaited"] = w[0]
            self.__dict__["_qbytes"] = qb
            return out
        t0 = time.perf_counter()
        out = fn(*a, **k)
        o = out[0] if isinstance(out, (tuple, list)) else out
        o.reshape(-1)[:1].cpu()
        self.times.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        return out

    # ---------------------------------------------------------------------------------------------- engine API
    def run_ops(self, ops) -> None:
        if KV_SLAB:
            return self._run_ops_slab(ops)
        for op in ops:
            if op[0] in ("spill", "fill") and op[1] == "g" and self.cp > 1:  # striped: local page G // ns
                G = op[2] if op[0] == "spill" else op[3]
                loc = self.smap.local_on(G, self.g, self.pair_u)
                if loc is None:  # the pair partner's split stripe (same DP group's op list)
                    continue
                op = (op[0], "g", loc, op[3]) if op[0] == "spill" else (op[0], "g", op[2], loc)
            if op[0] == "spill":
                _, pool, page, hid = op
                ls = [i for i in self.pools if (self.L[i]["kind"] == "global") == (pool == "g")]
                self.host[hid] = [tuple(t[page * PAGE:(page + 1) * PAGE].to("cpu", copy=True) for t in self.pools[i])
                                  for i in ls]
            elif op[0] == "fill":
                _, pool, hid, page = op
                ls = [i for i in self.pools if (self.L[i]["kind"] == "global") == (pool == "g")]
                for i, parts in zip(ls, self.host[hid]):
                    for t, h in zip(self.pools[i], parts):
                        t[page * PAGE:(page + 1) * PAGE] = h.to(self.dev)
            elif op[0] == "hfree":
                self.host.pop(op[1], None)
            elif op[0] == "lsync":
                ring_sync(self, op, self.r_lsync)

    def _kv_parts(self, pool: str):
        """Per part index (K, V[, Ks, Vs]): tuple of every layer's tensor for pool kind ('g' / 'l')."""
        ls = [i for i in sorted(self.pools) if (self.L[i]["kind"] == "global") == (pool == "g")]
        return ls, tuple(tuple(self.pools[i][j] for i in ls) for j in range(len(self.pools[ls[0]])))

    def _kv_buckets(self, pool: str):
        """Batch page buckets: KV_BATCH_PAGES clamped to pool pages and KV_BATCH_BYTES transient staging."""
        key = (pool, KV_BATCH_PAGES, KV_BATCH_BYTES)
        memo = self.__dict__.setdefault("_kvb_memo", {})
        if key not in memo:
            ls, parts = self._kv_parts(pool)
            per = sum(t[:PAGE].numel() * t.element_size() for ts in parts for t in ts) if ls else 1
            cap = max(1, KV_BATCH_BYTES // max(1, per))
            memo[key] = sorted({min(b, cap, self.gp if pool == "g" else self.lp) for b in KV_BATCH_PAGES})
        return memo[key]

    def _kv_rows(self, pages, pool: str):
        n = len(pages)
        nb = next((b for b in self._kv_buckets(pool) if b >= n), n)
        scratch = (self.gp if pool == "g" else self.lp) - 1
        pg = torch.tensor(list(pages) + [scratch] * (nb - n), dtype=torch.long)
        return (pg[:, None] * PAGE + torch.arange(PAGE)).reshape(-1), nb

    def _arena(self, pool: str) -> HostArena:
        """ERGO_KV_SLAB: pool kind's host arena (allocated and touched on first use / warm_kvops)."""
        ar = self.__dict__.setdefault("_arenas", {})
        if pool not in ar:
            ls, parts = self._kv_parts(pool)
            per_page = [((len(ls), PAGE) + tuple(ts[0].shape[1:]), ts[0].dtype) for ts in parts]
            ar[pool] = HostArena(per_page, self._kv_buckets(pool))
        return ar[pool]

    def _slab_flush(self, kind: str, pool: str, run) -> None:
        """One ERGO_KV_SLAB batch on this rank's local pages: spill [(page, slot)] or fill [(slot, page)] (arena slots,
        chosen when the op was planned: see _run_ops_slab)."""
        _, parts = self._kv_parts(pool)
        A = self._arena(pool)
        pk = self.__dict__.setdefault("_r_kvpack", kv_pack_body if self.cp_impl == "torch" else self._comp_small(kv_pack_body))
        uk = self.__dict__.setdefault("_r_kvunpack", kv_unpack_body if self.cp_impl == "torch" else self._comp_small(kv_unpack_body))
        if kind == "spill":
            rows, nb = self._kv_rows([pg for pg, _ in run], pool)
            stg = A.staging(nb)
            for h, t in zip(stg, pk(parts, rows.to(self.dev))):
                h.copy_(t)
            A.put([sl for _, sl in run], stg)
        else:
            rows, nb = self._kv_rows([pg for _, pg in run], pool)
            stg = A.staging(nb)
            A.get([sl for sl, _ in run], stg)
            uk(parts, rows.to(self.dev), tuple(h.to(self.dev) for h in stg))

    def _run_ops_slab(self, ops) -> None:
        """ERGO_KV_SLAB v3: a window of tier ops runs all its spills (per pool kind, one batch each) before all its
        fills. Bitwise equal to running the ops one by one: a spill takes its arena slot and a fill reads the slot its
        hid has WHEN IT IS PLANNED, and slots released in the window (hfree, a hid spilled again) go back to the free
        list only at the window's end, so a hid reused right after its hfree (the real take() stream: spill / fill /
        hfree alternate on single pages with ids reused at once) no longer forces a flush per page. The window ends
        first only when a spill would read a device page an earlier fill of the window wrote, when two fills write one
        page, or at an lsync."""
        S: dict = {}
        F: dict = {}
        targets: dict = {}
        used: dict = {}  # pool -> arena with an open window

        def arena(pool):
            if pool not in used:
                used[pool] = self._arena(pool)
                used[pool].begin_window()
            return used[pool]

        def close():
            for A in used.values():
                A.end_window()
            used.clear()
            S.clear()
            F.clear()
            targets.clear()

        def flush():
            try:
                for pool, run in S.items():
                    cap = self._kv_buckets(pool)[-1]
                    for c in range(0, len(run), cap):
                        self._slab_flush("spill", pool, run[c:c + cap])
                for pool, run in F.items():
                    cap = self._kv_buckets(pool)[-1]
                    for c in range(0, len(run), cap):
                        self._slab_flush("fill", pool, run[c:c + cap])
            finally:  # an error must not leave a window open (A.hold would keep deferring every later release)
                close()

        try:
            for op in ops:
                if op[0] in ("spill", "fill") and op[1] == "g" and self.cp > 1:
                    G = op[2] if op[0] == "spill" else op[3]
                    loc = self.smap.local_on(G, self.g, self.pair_u)
                    if loc is None:
                        continue
                    op = (op[0], "g", loc, op[3]) if op[0] == "spill" else (op[0], "g", op[2], loc)
                if op[0] == "spill":
                    _, pool, page, hid = op
                    if page in targets.get(pool, ()):
                        flush()
                    if arena(pool).full():  # (the window's end frees the slots it released)
                        flush()
                    S.setdefault(pool, []).append((page, arena(pool).alloc(hid)))
                elif op[0] == "fill":
                    _, pool, hid, page = op
                    if page in targets.get(pool, ()):
                        flush()
                    F.setdefault(pool, []).append((arena(pool).slot[hid], page))
                    targets.setdefault(pool, set()).add(page)
                elif op[0] == "hfree":
                    for A in list(used.values()) or ():
                        if A.release(op[1]):
                            break
                    else:
                        self._slab_release(op[1])
                elif op[0] == "lsync":
                    flush()
                    ring_sync(self, op, self.r_lsync)
            flush()
            self._tier_report()
        finally:
            close()  # an error while planning (e.g. a fill of a hid that is not stored) also closes the windows

    def host_tier_slots(self, prof) -> dict:
        """{pool: slots a rank reserves} for a profile's host tier, {} without the slab tier. A DP group's tier holds at
        most host_pages entries, host_local_pages of them local. Local entries stay on their group's ranks. Global ones
        go to the ranks that own the page: 1/dp of every group's (half of that past the KV split), so about host_pages
        slots at most; more only if one stripe holds more than its share (then the arena grows and /state says so)."""
        if not KV_SLAB or not prof.host_pages:
            return {}
        return dict(g=prof.host_pages, l=prof.host_local_pages or prof.host_pages)

    def host_tier_bytes(self, prof) -> int:
        return sum(-(-n // self._arena(k).CH) * self._arena(k).CH * self._arena(k).page_bytes
                   for k, n in self.host_tier_slots(prof).items())

    def reserve_host_tier(self, prof, cpus=(), counts=None) -> None:
        """Start-up: allocate and touch this rank's whole host tier. counts: a view of this rank's
        host_tier.SLOTS values."""
        out, s = host_tier.timed(lambda: [self._arena(k).reserve(n, cpus) for k, n in self.host_tier_slots(prof).items()])
        self._tier_counts = counts
        if counts is not None:
            counts[0], counts[1] = sum(out), s

    def _tier_report(self) -> None:
        c, ar = self.__dict__.get("_tier_counts"), self.__dict__.get("_arenas", {})
        if c is not None:
            c[2], c[3] = sum(A.grown for A in ar.values()), sum(A.grown_s for A in ar.values())
            for i, k in ((4, "g"), (5, "l")):
                if k in ar:
                    c[i] = ar[k].next

    def _slab_release(self, hid) -> None:
        for A in self.__dict__.get("_arenas", {}).values():
            if A.release(hid):
                break

    @torch.no_grad()  # as in ErgoEngine.forward: a region warmed in the other grad mode is traced again when served
    def warm_kvops(self) -> None:
        """ERGO_KV_SLAB: compile + load kv_pack/kv_unpack regions and touch staging slabs for every bucket, then
        run kv_slab_selfcheck to verify device byte-exact round trips."""
        if not KV_SLAB:
            return
        for pool in ("g", "l"):
            ls, parts = self._kv_parts(pool)
            if not ls:
                continue
            self._arena(pool)
            for nb in self._kv_buckets(pool):
                rows, _ = self._kv_rows([(self.gp if pool == "g" else self.lp) - 1] * nb, pool)
                pk = self.__dict__.setdefault("_r_kvpack", kv_pack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_pack_body))
                st = pk(parts, rows.to(self.dev))
                uk = self.__dict__.setdefault("_r_kvunpack", kv_unpack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_unpack_body))
                uk(parts, rows.to(self.dev), tuple(st))
        self.kv_slab_selfcheck()

    def kv_slab_selfcheck(self) -> None:
        """ERGO_KV_SLAB startup self-check: spill real pages in two bucket sizes, overwrite device pages and scrub
        staging slabs, fill back reversed in one batch, and verify byte-exact equality (RuntimeError on mismatch)."""
        bad = []
        for pool in ("g", "l"):
            ls, parts = self._kv_parts(pool)
            n_pages = self.gp if pool == "g" else self.lp
            bk = self._kv_buckets(pool)
            if not ls or n_pages < 3:
                continue
            k1 = min(bk[0], n_pages - 2)
            k2 = min(bk[0] + 1, n_pages - 1 - k1) if len(bk) > 1 else 0
            k2 = max(0, min(k2, bk[-1] - k1))
            pages = list(range(k1 + k2))
            ref = {p_: [tuple(t[p_ * PAGE:(p_ + 1) * PAGE].to("cpu", copy=True) for t in ts) for ts in zip(*parts)]
                   for p_ in pages}
            hids = [("kvslab-selfcheck", pool, p_) for p_ in pages]
            A = self._arena(pool)
            slots = [A.alloc(h_) for h_ in hids]
            self._slab_flush("spill", pool, list(zip(pages[:k1], slots[:k1])))
            self._slab_flush("spill", pool, list(zip(pages[k1:], slots[k1:])))
            for ts in parts:
                for t in ts:
                    for p_ in pages:
                        t[p_ * PAGE:(p_ + 1) * PAGE] = (
                            torch.zeros((PAGE,) + tuple(t.shape[1:]), dtype=torch.uint8).view(t.dtype).to(self.dev)
                            if t.dtype == torch.float8_e4m3fn else
                            torch.full((PAGE,) + tuple(t.shape[1:]), 7, dtype=t.dtype).to(self.dev)
                        )
            for stg in A.stage.values():
                for st in stg:
                    A._u8(st).zero_()
            self._slab_flush("fill", pool, list(zip(slots[::-1], pages[::-1])))
            for h in hids:
                self._arena(pool).release(h)
            for p_ in pages:
                for li, ts in enumerate(zip(*parts)):
                    for jp, t in enumerate(ts):
                        a = t[p_ * PAGE:(p_ + 1) * PAGE].to("cpu", copy=True)
                        b = ref[p_][li][jp]
                        av = a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a.contiguous().view(torch.uint8)
                        bv = b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b.contiguous().view(torch.uint8)
                        if not torch.equal(av, bv):
                            bad.append((pool, p_, li, jp))
            line = (f"KV_SLAB SELFCHECK {pool}: {len(pages)} pages in batches of {k1} + {k2} "
                    f"({'PASS' if not [b_ for b_ in bad if b_[0] == pool] else 'FAIL'})")
            self.log(line)
            import logging
            logging.getLogger("ergo.service").warning(line)
        if bad:
            raise RuntimeError(f"KV_SLAB SELFCHECK FAIL: {len(bad)} (pool, page, layer, part) differ after slab "
                               f"round trip, e.g. {bad[:4]}")

    def _comp_small(self, fn):
        from libtorch_neuronx_lite.compile.native_backend import register
        return torch.compile(fn, backend=register(), fullgraph=True, dynamic=False)

    @torch.no_grad()  # (as warm_kvops)
    def warm_lsync(self) -> None:
        """Compile + load the ring-sync region (one graph, LSYNC_PAGES padded): a no-op sync of scratch pages. Every
        rank calls it at the same point (a collective over attn_dp)."""
        if self.dp > 1:
            ring_sync(self, ("lsync", 0, {}), self.r_lsync)

    # ---------------------------------------------------------------------------------------------- warm-up hooks
    def warmup_ctx(self, max_context: int) -> list[int]:
        """The distinct global key-length buckets up to max_context (engine2's warmup.plan)."""
        out, c = [], KEY_BLOCK
        while c <= max_context:
            out.append(kbucket(c))
            c = kbucket(c) + 1
        return sorted(set(out))

    def warmup_ctx_cp(self, max_context: int) -> list[int]:
        """CP: one context per prefill chunk bucket C (4 .. FLAT_PAGES pages per rank) and, without cp_fixed_pages,
        per decode page bucket (128, 256, .. pages per rank) up to max_context: then no context length a request
        reaches compiles a new graph."""
        if self.cp <= 1:
            return []
        from . import cp_attn as CPA
        ns = getattr(self, "ns", self.cp)
        out, C = [], 4
        while C <= CPA.FLAT_PAGES and C * PAGE * ns <= max_context:
            out.append(C * PAGE * ns)
            C *= 2
        if not int(self.options.get("cp_fixed_pages", 0) or 0):
            n = 128
            while n * PAGE * ns <= max_context:
                out.append(n * PAGE * ns)
                n *= 2
            if out and out[-1] < max_context:
                out.append(max_context)
        return out

    def shape_key(self, c: dict) -> tuple:
        """The graphs a warm-up case (B sequences of n rows at context ctx, every DP group alike) runs here:
        attention launch shapes, the row bucket of the FFN / embed / head, and the block structure for decode."""
        if c.get("kind") == "pre_dec":  # mixed prefill step: its prefill and decode launches' keys
            pc, dc = pre_dec_subcases(c)
            return ("pre_dec", NeuronOps.shape_key(self, pc), NeuronOps.shape_key(self, dc))
        B, n, ctx = c["B"], c["n"], c["ctx"]
        start = ctx - n
        loc = c.get("loc") or kbucket(ctx - max(0, start - (WINDOW - 1)))  # ("loc": _step_cases launch window keys)
        if self.cp > 1:  # CP: the global layers' shapes depend on the context only via page buckets (cp_attn), not
            #             on kbucket(ctx): prefill chunk C (prefill_index) / decode page table n (or the fixed table)
            from . import cp_attn as CPA
            ns = getattr(self, "ns", self.cp)
            lp_ = -(-(-(-ctx // PAGE)) // ns)  # this rank's pages of the sequence (about)
            rep_pages = lp_
            fixed = int(self.options.get("cp_fixed_pages", 0) or 0)
            cpre = min(CPA.pow2_at_least(max(1, lp_), 4), CPA.FLAT_PAGES)
            sm = getattr(self, "smap", None)
            if sm is not None and sm.sp > 1 and 0 < sm.j0 < (1 << 59):  # gated split (engine2, j458): prefill_index
                #   picks C per part from the longest per-rank list: rep (pages before the gate) and spl (after it)
                last = (ctx - 1) // PAGE
                rep_p = -(-min(last + 1, sm.j0) // sm.cp)
                rep_pages = rep_p
                spl_p = -(-max(0, last + 1 - sm.j0) // sm.ns)
                cpre = min(CPA.pow2_at_least(max(1, rep_p), 4), CPA.FLAT_PAGES)
                if spl_p:
                    cpre = (cpre, "spl", min(CPA.pow2_at_least(spl_p, 4), CPA.FLAT_PAGES))
            if (int(self.options.get("cp_prefill_flat", 0) or 0) == 2 and c.get("kind") == "sp_prefill"
                    and not c.get("psp") and rep_pages >= CPA.SPCB_MIN_PAGES):
                if isinstance(cpre, tuple) and len(cpre) == 3 and cpre[0] == CPA.FLAT_PAGES:
                    cpre = ((cpre[0], SPCB_TAG),) + cpre[1:]
                elif cpre == CPA.FLAT_PAGES:
                    cpre = (cpre, SPCB_TAG)
            if int(self.options.get("cp_flat_dq", 0) or 0):
                cpre = (cpre, "dq")
            cdec = fixed or CPA.pow2_at_least(max(1, lp_), 128)
        rows = max(B * n, int(c.get("rows", 0) or 0))  # ("rows": _step_cases launch in a step of more rows)
        sm = getattr(self, "smap", None)
        pg = (n > 1 and sm is not None and sm.sp > 1 and 0 < sm.j0 < (1 << 59)
              and (ctx - 1) // PAGE >= sm.j0)  # past-gate prefill padded to a full chunk
        if pg:
            rows = max(rows, SP_TQ)
        if c.get("kind") == "sp_prefill":
            rows = max(rows, SP_TQ)  # (plan_rows pads SP steps)
        R = bucket(rows, CP_ROWS) if self.dp > 1 else bucket(rows)
        from . import cp_attn as CPA
        md = (self.options.get("moe_decode", "torch"), self.options.get("moe_prefill", "torch"),
              (CPA.DYN_FLAT, CPA.DYN_FLAT_SHARED))
        if n == 1:
            md = md + (self.options.get("local_attn", "torch"),)
            R = bucket(rows, DECODE_ROWS)  # as plan_rows
            att = ("dec", bucket(B, attn_rows()), cdec if self.cp > 1 else kbucket(ctx), loc)
            nb = NeuronOps.decode_block(self, R)
            if self.cp > 1:
                Bt = self.cp * bucket(B, attn_rows())
                att = att + (1 if (c.get("ng") or self.cp) * B == 1 else Bt,)
                if sm is not None and sm.sp > 1 and 0 < sm.j0 < (1 << 59) and (ctx - 1) // PAGE >= sm.j0:
                    att = att + ("spl",)
            return att, R, bucket(B), ("block", nb) + md
        mp = self.options.get("moe_prefill", "torch")
        nbp = int(self.options.get("block_prefill", 1))
        if c.get("kind") != "sp_prefill":
            nbp = 1
        elif nbp > 1 and self.cp > 1:
            cpre = ("n", -(-max(1, lp_) // CPA.BLOCK_SP_C)) if CPA.BLOCK_SP_C else cpre
            if CPA.BLOCK_SP_C and int(self.options.get("cp_flat_dq", 0) or 0):
                cpre = (cpre, "dq")
        tq = bucket(n, PRE_TQ)
        if pg:
            tq = max(tq, SP_TQ)
            loc = max(loc, kbucket(SP_TQ + WINDOW - 1))
        if c.get("kind") == "sp_prefill":
            tq = max(tq, SP_TQ)
        elif self.cp > 1:
            tq = max(tq, tq_floor(R))  # (MULTI_PAD, as _prefill_tq)
        att = ("pre", B, tq, cpre if self.cp > 1 else kbucket(ctx), loc)
        if c.get("kind") == "sp_prefill":
            att = att + ("sp",)
        if NeuronOps._rc_case(self, c, B, tq, R, nbp):
            att = att + ("rc",)
        return att, R, bucket(B), ("block", nbp, mp)

    def _rc_case(self, c: dict, B: int, tq: int, R: int, nbp: int) -> bool:
        """Warm-up / step case adopted by `_rowcoll_step`: at most one prefill piece per DP group (B=1),
        Tq == R >= ROWCOLL_MIN_TQ, R % attn_tp == 0, per-layer regions."""
        if not int((getattr(self, "options", None) or {}).get("pre_rowcoll", 0) or 0) or self.dp <= 1 or nbp > 1:
            return False
        if c.get("kind") not in ("prefill", "sp_prefill") or B != 1 or c.get("mixed"):
            return False  # mixed: step with decode rows - _rowcoll_step does not adopt it
        tp_ = getattr(getattr(self, "layout", None), "attn_tp", 16)
        return tq == R and R >= ROWCOLL_MIN_TQ and R % tp_ == 0

    def shape_parts(self, c: dict) -> set:
        """The compiled graphs (regions) a case runs, one element each: a warm-up covers a step when it covers every
        part (prefill per-layer regions are shared across cases: rows R -> MoE / dense / embed / head; (Tq, window
        keys) -> local attention; Tq -> CP qkv / out; (Tq, C) -> the CP chunk region). Decode and block regions: the
        whole key (one graph runs everything)."""
        if c.get("kind") == "pre_dec":
            pc, dc = pre_dec_subcases(c)
            return NeuronOps.shape_parts(self, pc) | NeuronOps.shape_parts(self, dc)
        k = self.shape_key(c)
        att, R, Bb, blk = k
        if att[0] == "dec" or blk[1] > 1 or self.cp <= 1:
            return {("all",) + k}
        _, B, tq, C, loc = att[:5]
        sp = att[5:]
        rt, dense = (), set()
        if "rc" in sp:  # pre_rowcoll: tagged rows/cpq for RS16 attention + MoE rows/adapter; untagged rows for dense/embed/head
            rt = ("rc",)
            dense = {("rows", R, Bb, blk)}
        sfx = ()  # shape_key wraps the chunk bucket as (C, "dq") / (C, "pe") (dequant / PE-transpose chunk graphs);
        # peel first (kept as the chunk parts' suffix) so the gated-split test below sees the bucket itself.
        while isinstance(C, tuple) and len(C) == 2 and C[1] in ("dq", "pe"):
            sfx, C = (C[1],) + sfx, C[0]
        # (the local attention and CP qkv / out regions read / write the step's R rows too)
        if isinstance(C, tuple) and len(C) == 3 and C[1] == "spl":  # gated split past the gate (engine2): the split
            #   part's chunk region (2 tq heads) per its own C; qkv / out run the pair collectives (other graphs).
            #   cp_prefill_flat=2's rep part (SPCB-tagged) does not depend on the split part's bucket (j884).
            c0 = (("cpc", B, tq, _spcb_free(C[0]), "spl") if _spcb_free(C[0]) != C[0] else ("cpc", B, tq, C[0])) + sfx
            ob = (("b",) if _spcb_free(C[0]) != C[0] else ()) + (("bs",) if _spcb_free(C[2]) != C[2] else ())
            return {("rows", R, Bb, blk) + rt, ("local", B, tq, loc, R) + sp, ("cpq", B, tq, R, "spl") + rt + ob, c0,
                    ("cpcs", B, tq, C[2]) + sfx} | dense
        ob = ("b",) if _spcb_free(C) != C else ()  # 83618ca (j1048): long-context SP cp_pre_out takes one all-groups
        #   partial block (cp_prefill_flat=2) instead of cp per-group blocks — distinct graph at the same Tq
        return {("rows", R, Bb, blk) + rt, ("local", B, tq, loc, R) + sp, ("cpq", B, tq, R) + rt + ob,
                ("cpc", B, tq, _spcb_free(C)) + sfx} | dense

    def _check_warm(self, allq, R: int = 0) -> None:
        """Log LOUDLY (once per key) a step whose graphs the warm-up did not compile: it compiles on demand now
        (minutes on every rank, plus NEFF HBM)."""
        for c in NeuronOps._step_cases(self, allq, R):
            new = {repr(x) for x in self.shape_parts(c)} - self.warm_keys
            if new:
                self.warm_keys |= new
                import logging
                logging.getLogger("ergo.service").warning("ON-DEMAND GRAPH (not warmed; compiles now): %s %s",
                                                          c["label"], sorted(new))

    def _step_cases(self, allq, R: int = 0) -> list:
        """Warm-up cases whose graphs a step's seqs run (shape_parts of each): decode rows as one case; prefill as
        one case (single seq per group or SP pieces) or one case per k-th launch when multiple prefill seqs share a
        DP group (j773 / de21ab9)."""
        cases = []
        dec = [sq for sq in allq if sq.n == 1]
        pre = [sq for sq in allq if sq.n > 1]
        if dec:
            per = {}
            for sq in dec:
                per[sq.group] = per.get(sq.group, 0) + 1
            from .warmup import case
            cases.append(case("decode", max(per.values()), 1, max(sq.end for sq in dec),
                              len(per) if len(per) < self.dp else 0))
            if pre:  # mixed step (j1033 / c600780): decode launch runs at the step's row bucket, not a decode bucket
                rows_ = max(sum(sq.n for sq in allq if sq.group == g) for g in {sq.group for sq in allq})
                cases[-1]["rows"] = int(R) if R else bucket(rows_, CP_ROWS)
        if pre:
            from .warmup import case
            rids = {sq.rid for sq in pre}
            kind = "sp_prefill" if len(pre) > 1 and len(rids) == 1 else "prefill"
            gpre = {}
            for sq in pre:
                gpre.setdefault(sq.group, []).append(sq)
            if kind == "prefill" and max(len(v) for v in gpre.values()) > 1:
                rows = max(sum(sq.n for sq in allq if sq.group == g) for g in gpre)
                for k in range(max(len(v) for v in gpre.values())):
                    kth = [v[k] for v in gpre.values() if k < len(v)]
                    c = case(kind, 1, max(sq.n for sq in kth), max(sq.end for sq in kth))
                    c["rows"] = rows
                    c["loc"] = max(kbucket(sq.end - max(0, sq.start - (WINDOW - 1))) for sq in kth)
                    if dec:
                        c["mixed"] = True
                    cases.append(c)
                return cases
            n = max(sq.n for sq in pre)
            cases.append(case(kind, 1, n, max(sq.end for sq in pre)))
            if dec:
                cases[-1]["mixed"] = True  # decode rows in the step: no pre_rowcoll adoption
        return cases

    def _prefill_tq(self, kth, R: int) -> int:
        """Tq of a prefill launch (k-th piece per group, row bucket R): largest piece's bucket, padded to SP_TQ on
        SP / past-gate launches, and to at least tq_floor(R) on CP multi-sequence launches (MULTI_PAD, de21ab9)."""
        Tq = max(bucket(sq.n, PRE_TQ) for sq in kth)
        is_sp = len(kth) > 1 and len({sq.rid for sq in kth}) == 1
        if self._past_gate(kth) or is_sp:
            return max(Tq, SP_TQ)
        if self.cp > 1 and tq_floor(R) > Tq:
            if (Tq, R) not in self.__dict__.setdefault("_multi_pads", set()):
                self._multi_pads.add((Tq, R))
                import logging
                logging.getLogger("ergo.service").info("MULTI_PAD: prefill launch Tq %d -> %d at row bucket %d "
                                                       "(rows %s)", Tq, tq_floor(R), R,
                                                       [(sq.group, sq.start, sq.n) for sq in kth][:8])
            Tq = tq_floor(R)
        return Tq

    def _past_gate(self, seqs) -> bool:
        """Whether any prefill sequence reaches past the gated split's gate (rank-uniform)."""
        sm = getattr(self, "smap", None)
        if sm is None or sm.sp <= 1 or not 0 < sm.j0 < (1 << 59):
            return False
        return any(sq.n > 1 and (sq.end - 1) // PAGE >= sm.j0 for sq in seqs)

    def plan_rows(self, step) -> int:
        """The row bucket of the step: the same on every rank (collective shapes), from the largest DP group."""
        per = {}
        for sq in step.batch.seqs:
            per[sq.group] = per.get(sq.group, 0) + sq.n
        n = max(per.values()) if per else 1
        pre = [sq for sq in step.batch.seqs if sq.n > 1]
        if len(pre) > 1 and len({sq.rid for sq in pre}) == 1 and len({sq.group for sq in pre}) == len(pre):
            n = max(n, SP_TQ)  # SP prefill: rows padded as the pieces (one warmed graph set per C bucket)
        if pre and self._past_gate(pre):
            n = max(n, SP_TQ)  # past-gate prefill rows padded as a full chunk (warmed graphs)
        if all(sq.n == 1 for sq in step.batch.seqs):  # decode: small buckets (moe: the NKI decode kernel holds <= 128
            return bucket(n, DECODE_ROWS)             # local routes per call; C1 B1 -> 1 row per group, not 16)
        return bucket(n, CP_ROWS) if self.dp > 1 else bucket(n)

    def decode_block(self, R: int) -> int:
        """Layers per decode region for row bucket R: `block_rows[R]` if present and guarded, else `block`.
        Hard guard (j964): a `block_rows` entry applies only where block MoE takes the NKI decode body
        (`moe_decode == 'nki'` and `R <= moe_kl.DECODE_MAX_ROWS`); buckets resolving to torch MoE stay at block=1."""
        m = self.options.get("block_rows") or {}
        if isinstance(m, str):  # engine_options string not passed through set_option (stand-in ops in tests)
            m = {int(k): max(1, int(v)) for k, v in (kv.split(":", 1) for kv in m.split(",") if kv.strip())}
        if int(R) in m:
            from . import moe_kl as _mk
            o = self.options
            if not (o.get("moe_decode") == "nki" and int(R) <= int(getattr(_mk, "DECODE_MAX_ROWS", 0))):
                seen = self.__dict__.setdefault("_block_rows_guard", set())
                if int(R) not in seen:
                    seen.add(int(R))
                    import logging
                    logging.getLogger("ergo.service").warning(
                        "block_rows: bucket %d runs block 1 (its MoE is not the NKI decode body: moe_decode=%r, "
                        "DECODE_MAX_ROWS=%d)",
                        int(R), o.get("moe_decode"), int(getattr(_mk, "DECODE_MAX_ROWS", 0)),
                    )
                return 1
            return int(m[int(R)] or 1)
        return int(self.options.get("block", 1) or 1)

    def begin(self, step, R: int) -> None:
        """Per-step host-side index tensors (built once, shared by the layers); R = the row bucket. Attention launches
        follow one plan for all DP groups (k-th prefill sequence of each group, then all decode rows), with shapes
        maximized over the groups, so every rank runs the same graph sequence; a group without a k-th sequence runs
        that launch on padding only."""
        seqs, spans = step.seqs, step.spans
        dev = self.dev
        scratch_g, scratch_l = (self.gp - 1) * PAGE, (self.lp - 1) * PAGE
        from merlin.serving.ergo.reference.ops import rope_cos_sin

        if not self.__dict__.get("_step_threads_set"):
            # engine2: the rank's torch intra-op threads for the per-step host work, set at the first step (after the
            # weight load / conversions). 64 ranks x 4-8 threads oversubscribe the host's 192 vCPUs: small-op host
            # work then stalls up to ~80 ms on the slowest rank, and every step waits for it at its first collective
            # (CPU repro: 64 x 8 threads max 79 ms vs 64 x 1 thread 3.2 ms per begin-like loop; j239 begin 28-82 ms)
            n = int(os.environ.get("ERGO_STEP_THREADS", "1") or 0)
            if n > 0 and str(self.dev) != "cpu":
                torch.set_num_threads(n)
            self._step_threads_set = True
        allq = step.batch.seqs
        bp = self.__dict__.get("_bprof")  # host-time probe (decode_bench): section -> ms, accumulated
        t_b = time.perf_counter()

        def mark(name):
            nonlocal t_b
            if bp is not None:
                t = time.perf_counter()
                bp[name] = bp.get(name, 0.0) + (t - t_b) * 1e3
                t_b = t
        fused_batched_guard(self.options.get("local_attn", "torch"), getattr(self, "dspark", None))
        if getattr(self, "warm_keys", None) is not None:
            self._check_warm(allq, R)
        mark("check_warm")
        groups = sorted({sq.group for sq in allq} | {self.g})
        gpre = {g: [sq for sq in allq if sq.group == g and sq.n > 1] for g in groups}
        gdec = {g: [sq for sq in allq if sq.group == g and sq.n == 1] for g in groups}

        def sk(sqs, kind):
            if not sqs:
                return KEY_BLOCK
            lo = [0 if kind == "global" else max(0, sq.start - (WINDOW - 1)) for sq in sqs]
            return kbucket(max(sq.end - l for sq, l in zip(sqs, lo)))

        from . import cp_attn as _CPA

        def build(group, B, Tq, Sks):
            idx = {}
            for kind in (("local",) if self.cp > 1 else ("global", "local")):  # cp: global via cp_attn indices
                Sk = Sks[kind]
                lo = [0 if kind == "global" else max(0, s.start - (WINDOW - 1)) for s, _ in group]
                scr = scratch_g if kind == "global" else scratch_l
                rows = torch.zeros(B * Tq, dtype=torch.long)
                orows = torch.full((B * Tq,), R, dtype=torch.long)
                qpos = torch.full((B, Tq), -1, dtype=torch.long)
                sw = torch.full((B * Tq,), scr, dtype=torch.long)
                sr = torch.full((B, Sk), scr, dtype=torch.long)
                kp = torch.full((B, Sk), 1 << 30, dtype=torch.long)  # < 2^31: the device may hold indices as int32
                pos_all = torch.zeros(B * Tq, dtype=torch.long)
                loop = group
                if _CPA.BEGIN_FAST and Tq == 1 and group and all(s.n == 1 for s, _ in group):
                    # j964 / 8ecfea7: build decode rows in one vectorized pass, converting each distinct page table once
                    nb = len(group)
                    tabs, tix = {}, []
                    for s, _ in group:
                        pg = s.gpages if kind == "global" else s.lpages
                        tix.append(tabs.setdefault(id(pg), (len(tabs), pg))[0])
                    P_ = max(1, max(len(pg) for _, pg in tabs.values()))
                    ptab = torch.zeros(len(tabs), P_, dtype=torch.long)
                    for t_, pg in tabs.values():
                        if pg:
                            ptab[t_, :len(pg)] = torch.tensor(pg, dtype=torch.long)
                    ptab = ptab.index_select(0, torch.tensor(tix, dtype=torch.long))
                    st_ = torch.tensor([s.start for s, _ in group], dtype=torch.long)
                    en_ = torch.tensor([s.end for s, _ in group], dtype=torch.long)
                    fi_ = torch.tensor([0 if kind == "global" else s.lbase for s, _ in group], dtype=torch.long)
                    r0_ = torch.tensor([sp_[0] for _, sp_ in group], dtype=torch.long)
                    l0_ = torch.tensor(lo, dtype=torch.long)
                    rows[:nb], orows[:nb], qpos[:nb, 0], pos_all[:nb] = r0_, r0_, st_, st_
                    sw[:nb] = ptab.gather(1, (st_ // PAGE - fi_).view(nb, 1)).view(nb) * PAGE + st_ % PAGE
                    kpos = l0_.view(nb, 1) + torch.arange(Sk, dtype=torch.long).view(1, Sk)
                    ok = kpos < en_.view(nb, 1)
                    pj = (kpos // PAGE - fi_.view(nb, 1)).clamp(0, P_ - 1)
                    sr[:nb] = torch.where(ok, ptab.gather(1, pj) * PAGE + kpos % PAGE, sr[:nb])
                    kp[:nb] = torch.where(ok, kpos, kp[:nb])
                    loop = []
                for b, ((s, (r0, r1)), l0) in enumerate(zip(loop, lo)):
                    pages = s.gpages if kind == "global" else s.lpages
                    first = 0 if kind == "global" else s.lbase
                    pos = torch.arange(s.start, s.end)
                    sl = torch.tensor(pages)[pos // PAGE - first] * PAGE + pos % PAGE
                    o = b * Tq
                    rows[o:o + s.n] = torch.arange(r0, r1)
                    orows[o:o + s.n] = torch.arange(r0, r1)
                    qpos[b, :s.n] = pos
                    sw[o:o + s.n] = sl
                    pos_all[o:o + s.n] = pos
                    kpos = torch.arange(l0, s.end)
                    sr[b, :len(kpos)] = torch.tensor(pages)[kpos // PAGE - first] * PAGE + kpos % PAGE
                    kp[b, :len(kpos)] = kpos
                cos, sin = rope_cos_sin(pos_all, self.cfg.head_dim, self.cfg.rope_theta)
                idx[kind] = [rows, orows, cos, sin, qpos, sw, sr, kp]
            return dict(B=B, Tq=Tq, idx=idx)

        span = {(sq.rid, sq.start): sp for sq, sp in zip(seqs, spans)}  # (batched dspark: a rid's verify pieces
        #                                                                    are several rows of one group)
        launches = []
        for k in range(max(len(v) for v in gpre.values())):
            kth = [gpre[g][k] for g in groups if k < len(gpre[g])]
            Tq = self._prefill_tq(kth, R)
            past_gate = self._past_gate(kth)
            is_sp = len(kth) > 1 and len({sq.rid for sq in kth}) == 1  # SP prefill: pieces of one request
            Sks = {kind: max(sk([sq], kind) for sq in kth) for kind in ("global", "local")}
            if past_gate:  # pad local window keys to the full chunk's warmed local graph
                Sks["local"] = max(Sks["local"], kbucket(SP_TQ + WINDOW - 1))
            mine = [(gpre[self.g][k], span[(gpre[self.g][k].rid, gpre[self.g][k].start)])] \
                if k < len(gpre[self.g]) else []
            launches.append(build(mine, 1, Tq, Sks))
            if is_sp:  # SP prefill (scheduler)
                self._sp_slots(launches[-1], kth, Tq, scratch_l)
            if self.cp > 1:
                launches[-1]["idx"]["cp"] = self._cp_index("pre", [gpre[g][k] if k < len(gpre.get(g, [])) else None
                                                                   for g in range(self.dp)], Tq)
        ndec = max(len(v) for v in gdec.values())
        ahead = _ahead_spec(step.batch)  # dspark pipelined verify: (rid, K) for an ahead verify step, else None
        self._kstk = ()
        if ndec and ahead is None:
            Sks = {kind: max(sk(gdec[g], kind) for g in groups) for kind in ("global", "local")}
            mine = [(sq, span[(sq.rid, sq.start)]) for sq in gdec[self.g]]
            mark("plan")
            # decode launches use the decode row buckets (1, 8, ..): C1's single row per group runs QKV / local
            # attention / the CP gathers / o-proj on 1 row, not 8 (as the MoE / rows bucket R; lead, 2026-12-04)
            launches.append(build(mine, bucket(ndec, attn_rows()), 1, Sks))
            if self.options.get("local_attn") == "nkiv":
                self._verify_index(launches[-1], mine)
            mark("build")
            if self.cp > 1:
                launches[-1]["idx"]["cp"] = self._cp_index("dec", [gdec.get(g, []) for g in range(self.dp)],
                                                           bucket(ndec, attn_rows()), spec=bool(step.batch.spec))
        elif ndec:  # an ahead verify step (INTERFACES "Pipelined DSPARK verify"): its pieces sit at base + k, k = the
            #         previous step's accept count, known on device only -> every position-dependent index for
            #         k = 0 .. K - 1, stacked on a leading axis; block_body selects variant k (`_ksel`)
            rid_a, K = ahead
            gk = [{g: [replace(sq, start=sq.start + k) if sq.rid == rid_a else sq for sq in v] for g, v in gdec.items()}
                  for k in range(K)]
            Sks = {kind: max(sk(gk[K - 1][g], kind) for g in groups) for kind in ("global", "local")}  # (the largest)
            Bd = bucket(ndec, attn_rows())
            shape_from = [s_ for g in range(self.dp) for s_ in gk[K - 1].get(g, [])]
            force_spl = self.cp > 1 and self.smap.sp > 1 and any((s_.end - 1) // PAGE >= self.smap.j0
                                                                  for s_ in shape_from)
            mark("plan")
            var = []
            for k in range(K):
                ln = build([(sq, span[(sq.rid, sq.start - (k if sq.rid == rid_a else 0))]) for sq in gk[k][self.g]],
                           Bd, 1, Sks)
                if self.cp > 1:
                    ln["idx"]["cp"] = self._cp_index("dec", [gk[k].get(g, []) for g in range(self.dp)], Bd, spec=True,
                                                     shape_seqs=shape_from, force_spl=force_spl)
                self._spec_begin(step, [ln], gk[k], scratch_l)
                var.append(ln["idx"])
            launches.append(dict(B=Bd, Tq=1, idx=_kstack(var)))
            self._kstk = (len(launches) - 1,)
            mark("build")
        mark("cp_index")
        if ahead is None:
            self._spec_on = self._spec_verify = False
        if step.batch.spec and ahead is None:  # dspark (docs/perf/dspark.md): verify-block local slots, captures
            self._spec_begin(step, launches, gdec, scratch_l)
        if self.options.get("local_attn") == "nkiv":
            self._nkiv_log(launches)
        self.launches = launches  # host index tensors (engine2: shipped once per step, see _dev_launches / block)
        self.__dict__["_pre_step"] = any(ln["Tq"] > 1 for ln in launches)  # (_timed: prefill steps keep old throttle)
        rm = torch.zeros(R, 1)
        rm[:sum(s.n for s in seqs)] = 1.0
        self._rm_host, self._step_now = rm, step
        rma = torch.zeros(self.dp * R, 1)  # the step's row mask of EVERY DP group (group-major, R rows each): built
        for gg in range(self.dp):            # on the host, the same on all ranks (no per-layer rmask all-gather)
            ng_ = sum(sq.n for sq in allq if sq.group == gg)
            rma[gg * R:gg * R + min(ng_, R)] = 1.0
        self._rm_all_host = rma
        self._rc = self._rowcoll_step(allq, launches, R)
        if self._rc:
            tp_ = self.layout.attn_tp
            if getattr(self, "_aloc_R", None) != R:
                self.a_loc = torch.zeros(R // tp_, self.cfg.hidden_size, dtype=torch.float32, device=dev)
                self._rc_orows = torch.arange(R // tp_, device=dev)
                self._aloc_R = R
            if "_rs_ar" not in self.__dict__:
                self._rs_ar = RsAr(self.coll)
            t_ = self.layout.attn_coords(self.rank)[2]
            self._rc_rm = rm[t_ * (R // tp_):(t_ + 1) * (R // tp_)].to(dev)
            self.__dict__["rc_steps"] = self.__dict__.get("rc_steps", 0) + 1
            if self.__dict__["rc_steps"] == 1 and self.rank == 0:
                import logging
                msg = (f"pre_rowcoll: first adopting step {getattr(step.batch, 'step', '?')} (R {R}, a_loc "
                       f"{R // tp_} rows per rank)")
                self.log(msg)
                logging.getLogger("ergo.service").warning(msg)
        for k in ("_dl", "_rmask_dev", "_rmask_all_dev"):
            self.__dict__.pop(k, None)
        self.a_out = torch.zeros(R + 1, self.cfg.hidden_size, dtype=torch.float32, device=dev)
        self._aout_R = R
        mark("tail")
        # sampled rows of every DP group, in batch order (the head's gathered row blocks)
        self.samp = {g: [sq for sq in allq if sq.group == g and sq.sample] for g in groups}
        self.ngroups = groups

    def _verify_index(self, ln, mine) -> None:
        """local_attn=nkiv: the decode launch's shared-window index tensors (ops/attn_local.verify_prep: verify blocks
        = consecutive rows of one rid at consecutive positions; per program page lists + per column key bounds), built
        once per step here and reused by every local layer. Unsupported shapes (rows x tq > 128, kvh != 1, D > 128)
        skip `lsw` so attn_body runs the torch local core (95841b9; _nkiv_log reports ACTIVE/FALLBACK once/bucket)."""
        from merlin.serving.ergo.neuron.ops.attn_local import verify_ok, verify_prep
        B = ln["B"]
        if not verify_ok(B, self.tq, self.kvh, self.cfg.head_dim):
            return
        rows = [(sq.rid, sq.start, lambda j, pg=sq.lpages, lb=sq.lbase: pg[j - lb]) for sq, _ in mine]
        ln["idx"]["lsw"] = verify_prep(rows, B, self.tq, self.lp - 1)

    def _nkiv_log(self, launches) -> None:
        """local_attn=nkiv (1d88cf8): log once per (row bucket, path) per process whether local decode layers run
        'NKIV ACTIVE rows R tq T' or 'NKIV FALLBACK: ...' (torch local core; never unvalidated local_attn=nki)."""
        import logging
        seen = self.__dict__.setdefault("_nkiv_seen", set())
        lg = logging.getLogger("ergo.service")
        for ln in launches:
            if ln.get("Tq") != 1:
                continue
            B = ln["B"]
            if int(self.options.get("attn_dbg", 0) or 0) or int(self.options.get("attn_cur_kv", 0) or 0):
                why = "attn_dbg / attn_cur_kv set"
            elif ln["idx"].get("lsw") is None:
                why = ("past the verify kernel's limits" if (B * self.tq > PAGE or self.kvh != 1 or
                                                             self.cfg.head_dim > PAGE) else "no shared-window index built")
            else:
                why = None
            if (B, why) in seen:
                continue
            seen.add((B, why))
            if why is None:
                lg.warning("NKIV ACTIVE rows %d tq %d", B, self.tq)
            else:
                lg.warning("NKIV FALLBACK: decode launch rows %d x tq %d (kvh %d, D %d): %s - the torch local core for "
                           "this bucket", B, self.tq, self.kvh, self.cfg.head_dim, why)

    def _rowcoll_step(self, allq, launches, R: int) -> bool:
        """Option `pre_rowcoll`: this step runs attention o_proj as RS16 over attn_tp (ROWCOLL_MIN_TQ).
        Rank-uniform: at most one prefill piece per DP group, no decode rows, single launch with B=1 and Tq=R,
        R >= ROWCOLL_MIN_TQ, R % attn_tp == 0, per-layer regions (block_prefill=1)."""
        if not int(self.options.get("pre_rowcoll", 0) or 0) or self.dp <= 1:
            return False
        if int(self.options.get("block_prefill", 1) or 1) > 1 or len(launches) != 1:
            return False
        ln, tp_ = launches[0], self.layout.attn_tp
        if ln["B"] != 1 or ln["Tq"] != R or R < ROWCOLL_MIN_TQ or R % tp_:
            return False
        per = {}
        for sq in allq:
            if sq.n == 1:
                return False
            per[sq.group] = per.get(sq.group, 0) + 1
        return bool(per) and all(v == 1 for v in per.values())

    def _rc_path_log(self, path: str) -> None:
        """Log once per FFN path on rank 0 when `pre_rowcoll` is active."""
        seen = self.__dict__.setdefault("_rc_paths", set())
        if path in seen or self.rank != 0:
            return
        seen.add(path)
        import logging
        msg = f"pre_rowcoll: FFN path {path}"
        self.log(msg)
        logging.getLogger("ergo.service").warning(msg)

    def rowcoll_layer(self, i: int) -> bool:
        """True when `pre_rowcoll` is active on this step (every layer; dense/fallback uses the AG16 adapter)."""
        return bool(self.__dict__.get("_rc"))

    def _spec_begin(self, step, launches, gdec, scratch: int) -> None:
        """dspark: a verify block (one 1-token piece of the tracked request per DP group) gets local write slots for
        every group's piece in this group's ring (gathered row g*B + b; the SP prefill rule at Tq = 1, `attn_body`'s
        gathered-K/V branch); the step captures the drafter's target-layer rows (`caps`)."""
        dsp = getattr(self, "dspark", None)
        if dsp is None:
            return
        self._spec_on, self._spec_verify, self.caps = True, False, {}
        rid = next(iter(step.batch.spec))
        info = step.batch.spec[rid]
        if len(step.batch.spec) > 1 or any(len([s for s in gdec.get(g, []) if s.rid == rid]) > 1 for g in gdec):
            return  # batched dspark (C32): a rid's verify pieces are consecutive rows of its own group, which the
            #         decode path writes before it reads (no gathered write); captures only
        if not any(len([s for s in gdec.get(g, []) if s.rid == rid]) for g in gdec) or \
                (info.get("drafts") is None and not info.get("ahead")):
            return  # no verify block (prefill / plain decode rows of the tracked request: owner-only writes)
        ln = next(x for x in launches if x["Tq"] == 1)
        B = ln["B"]
        mine = [s for s in gdec.get(self.g, []) if s.rid == rid]
        sw = torch.full((self.dp * B,), scratch, dtype=torch.long)
        if mine:  # groups without a piece write nothing (their ring is not used by this verify streak)
            pages, base = torch.tensor(mine[0].lpages), mine[0].lbase
            for g in range(self.dp):
                for b, sq in enumerate(gdec.get(g, [])):
                    if sq.rid == rid:
                        sw[g * B + b] = pages[sq.start // PAGE - base] * PAGE + sq.start % PAGE
        ln["idx"]["local"][5] = sw
        self._spec_verify = True

    def _sp_slots(self, ln, kth, Tq: int, scratch: int) -> None:
        """Local layers of an SP launch: write slots [dp*Tq] (gathered row g*Tq + i = piece of group g, row i) in this
        group's pool (its piece's lpages cover the whole step's window). A group without a piece (the warm-up's mixed
        'pre_dec' cases; the scheduler gives every group one) has no ring of this request: every row goes to scratch."""
        mine = next((sq for sq in kth if sq.group == self.g), None)
        sw = torch.full((self.dp * Tq,), scratch, dtype=torch.long)
        if mine is not None:
            pages = torch.tensor(mine.lpages)
            for sq in kth:
                pos = torch.arange(sq.start, sq.end)
                sw[sq.group * Tq:sq.group * Tq + sq.n] = pages[pos // PAGE - mine.lbase] * PAGE + pos % PAGE
        ix = ln["idx"]["local"]
        ix[5] = sw
        ln["sp"] = True

    def _cp_index(self, kind, per_group, n, spec: bool = False, **kv):
        from . import cp_attn as CPA
        dev = self.cp_impl != "torch"
        extra = {}
        if self.sp > 1:  # this rank's heads among the pair's 2 tq gathered heads
            u = self.pair_u
            extra["hsel"] = torch.arange(u * self.tq, (u + 1) * self.tq)
        todev = lambda d: {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}  # noqa: E731  (host)
        if kind == "dec":
            ix = CPA.decode_index(per_group, n, self.smap, self.g, self.pair_u, self.gp, dev,
                                  fixed_pages=int(self.options.get("cp_fixed_pages", 0) or 0), spec=spec, **kv)
            out = dict(wslot=ix["wslot"], **extra)
            for part in ("rep", "spl"):
                if part in ix:
                    out[part] = todev(ix[part])
            if "spl" not in out:
                out.pop("hsel", None)  # no split keys this step: no pair collectives (the gate)
            return out
        ix = CPA.prefill_index(per_group, n, self.smap, self.g, self.pair_u, self.gp, dev,
                               batch_sp=int(self.options.get("cp_prefill_flat", 0) or 0))
        gi = {g: torch.tensor([g], dtype=torch.long) for g in range(len(per_group))}
        return dict(wslot=ix["wslot"], spl=ix["spl"], rep=ix["rep"],
                    hs_own=torch.arange(self.tq), hs_all=torch.arange(2 * self.tq),
                    chunks=[(name, g, pg, bm, gi[g]) for name, g, pg, bm in ix["chunks"]],
                    **({"spcb": ix["spcb"]} if ix.get("spcb") else {}), **extra)

    # ------------------------------------------------------------------- per-step index tensors to the device
    def _ship(self, t):
        return t if str(self.dev) == "cpu" else t.to(self.dev)

    def _map_tensors(self, tree):
        if isinstance(tree, torch.Tensor):
            return self._ship(tree)
        if isinstance(tree, dict):
            return {k: self._map_tensors(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [self._map_tensors(v) for v in tree]
        if isinstance(tree, tuple):
            return tuple(self._map_tensors(v) for v in tree)
        return tree

    def _dev_launches(self):
        dl = self.__dict__.get("_dl")
        if dl is None:
            dl = self._map_tensors(self.launches)
            self.__dict__["_dl"] = dl
        return dl

    @property
    def rmask_all(self):
        """[dp * R, 1] fp32: the step's row mask of every DP group, group-major (== gath(rmask)), host-built."""
        d = self.__dict__.get("_rmask_all_dev")
        if d is None:
            d = self._ship(self._rm_all_host)
            self.__dict__["_rmask_all_dev"] = d
        return d

    @property
    def rmask(self):
        d = self.__dict__.get("_rmask_dev")
        if d is None:
            d = self._ship(self._rm_host)
            self.__dict__["_rmask_dev"] = d
        return d

    def embed(self, ids, R: int):
        idp = torch.zeros(R, dtype=torch.long)
        idp[:len(ids)] = ids
        return self._timed("embed", self.r_embed, idp.to(self.dev), self.emb, self.vlo, gath=self.coll.gath,
                           red=self.coll.red)

    def layer(self, i: int, x):
        out = self._layer(i, x)
        if self._spec_on and i in self.dspark.cap_layers:  # dspark: the drafter's target-layer rows
            self.caps[i] = out
        if getattr(self, "trace", None) is not None and self.trace_rows:  # debug probe: per-layer rows (rank-local)
            r = torch.tensor(self.trace_rows, device=x.device)
            self.trace.append(dict(layer=i, x=out.index_select(0, r).float().cpu(),
                                   a=self.a_out.index_select(0, r).float().cpu()))
        return out

    def _layer(self, i: int, x):
        self._attn(i, x)
        return self._ffn(i, x)

    def _attn(self, i: int, x):
        """Layer i's attention launches (their own regions); leaves rows in self.a_out (or self.a_loc under
        `pre_rowcoll`, where o_proj reduce-scatters R / tp rows per rank over attn_tp)."""
        c, Ld = self.cfg, self.L[i]
        local = Ld["kind"] == "local"
        rc = self.rowcoll_layer(i)
        ar_, a_out_ = (self._rs_ar, self.a_loc) if rc else (self.coll.ar, self.a_out)
        Kp, Vp = self.pools[i][0], self.pools[i][1]
        sc = tuple(self.pools[i][2:4]) if len(self.pools[i]) > 2 else None  # FP8 global KV scales
        for ln in self._dev_launches():
            if not local and self.cp > 1 and ln["Tq"] > 1:  # prefill: qkv / per-chunk / out regions
                from . import cp_attn as CPA
                cix = dict(ln["idx"]["cp"], bodies=self.cp_bodies)
                CPA.cp_prefill(x, ln["idx"]["local"][0], self._rc_orows if rc else ln["idx"]["local"][1],
                               Ld["n"]["attention_norm"], Ld["wqkv"], Ld["n"]["q_norm"], Ld["n"]["k_norm"],
                               Ld["wo_T"], Kp, Vp, a_out_, cix,
                               Tq=ln["Tq"], tq=self.tq, D=c.head_dim, cp=self.cp, eps=c.rms_norm_eps,
                               scale=c.attn_scale, impl=self.cp_impl, mm=MM, ar=ar_, ag=self.coll.ag,
                               a2a=self.coll.a2a, run=self._timed, sp=self.sp, sc=sc)
                continue
            if not local and self.cp > 1:
                self._timed(f"attn_cp_{'dec' if ln['Tq'] == 1 else 'pre'}", self.r_cp, x, self.a_out,
                            {k: v for k, v in Ld.items() if k != "kind"}, Kp, Vp, ln["idx"], sc,
                            B=ln["B"], Tq=ln["Tq"], tq=self.tq, D=c.head_dim, cp=self.cp, eps=c.rms_norm_eps,
                            scale=c.attn_scale, impl=self.cp_impl, ar=self.coll.ar, ag=self.coll.ag,
                            a2a=self.coll.a2a)
                continue
            rows, orows, cos, sin, qpos, sw, sr, kp = ln["idx"][Ld["kind"]]
            lsw = ln["idx"].get("lsw") if local else None
            self._timed(f"attn_{Ld['kind']}_{'dec' if ln['Tq'] == 1 else 'pre'}",
                        self.r_attn, x, rows, self._rc_orows if rc else orows, cos,
                        sin, qpos, sw, sr, kp, Ld["n"]["attention_norm"], Ld["wqkv"], Ld["n"]["q_norm"],
                        Ld["n"]["k_norm"], Ld["wo_T"], Kp, Vp, a_out_, B=ln["B"], Tq=ln["Tq"], tq=self.tq,
                        kvh=self.kvh, D=c.head_dim, eps=c.rms_norm_eps, local=local, scale=c.attn_scale,
                        ar=ar_, ag=self.coll.ag, local_impl=self._local_impl(ln),
                        **({"fprep": lsw} if lsw is not None else {}))

    def _local_impl(self, ln) -> str:
        """The local attention impl of a launch: a dspark verify block's decode launch uses fused_v."""
        li = self.options.get("local_attn", "torch")
        if self._spec_verify and ln["Tq"] == 1 and str(li).startswith("fused"):
            return "fused_v"
        return li

    def _ffn(self, i: int, x):
        c, Ld = self.cfg, self.L[i]
        a = self.a_out[:x.shape[0]]
        if self.rowcoll_layer(i):  # pre_rowcoll: rank's local block a_loc [R / tp, H]
            from . import moe_kl as _mk
            rows_ffn = getattr(_mk, "kl_prefill_rows", None)
            if rows_ffn is not None and c.is_moe(i) and self.layout.moe_tp == 1:
                out = rows_ffn(self, i, x, self.a_loc)
                if out is not None:
                    self._rc_path_log("rows")
                    return out
            self._rc_path_log("adapter" if c.is_moe(i) else "adapter-dense")
            a = self._timed("rc_ag", self.r_rc_ag, self.a_loc, self._rc_rm, ag=self.coll.ag)
        if c.is_moe(i) and self.layout.moe_tp == 1:  # one kernel-layout expert copy (moe_kl.py)
            from .moe_kl import kl_active, kl_layer
            if kl_active(self):
                return kl_layer(self, i, x, a)
        if c.is_moe(i):
            return self._timed("ffn_moe", self.r_moe, x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"],
                               Ld["downs_s"], Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], self.e0_t, self.rmask, eps=c.rms_norm_eps,
                               top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
                               gath=self.coll.gath, red=self.coll.red)
        return self._timed("ffn_dense", self.r_dense, x, a, Ld["n"], Ld["up"], Ld["down_T"], eps=c.rms_norm_eps,
                           gath=self.coll.gath, red=self.coll.red)

    def can_feed(self) -> bool:
        """Step pipelining: device-side token feed needs multi-layer decode blocks with embedded first block."""
        return int(self.options.get("block", 1)) > 1

    def block(self, i0: int, n: int, x, embed_ids=None, head_step=None, feed=None, kprev=None):
        """Layers i0 .. i0 + n - 1 in one compiled region; the first block can embed (`embed_ids`) and the last
        can run the LM head (`head_step`: returns (x, pair))."""
        c = self.cfg
        layers = list(range(i0, min(i0 + n, c.num_hidden_layers)))
        specs = tuple((self.L[i]["kind"], bool(c.is_moe(i))) for i in layers)
        ws = [{k: v for k, v in self.L[i].items() if k != "kind"} for i in layers]
        mkw = {}
        from .moe_kl import kl_active, kl_block_args
        if kl_active(self):
            mkw = kl_block_args(self, layers, ws)
        pools = [self.pools[i] for i in layers]
        lns = tuple((ln["B"], ln["Tq"]) for ln in self.launches)
        emb_args = head_args = None
        idx = [ln["idx"] for ln in self._dev_launches()]
        rmask, rmask_all = self.rmask, self.rmask_all
        if embed_ids is not None and feed is not None:  # step pipelining / dspark ahead verify
            spec_f = len(feed) == 4 and feed[0] == "spec"
            if spec_f:
                feed = feed[1:]
            R = self.a_out.shape[0] - 1
            tmh = torch.zeros(3, R, dtype=torch.long)
            tmh[0, :len(embed_ids)] = embed_ids
            tmh[1, :len(feed[1])] = torch.as_tensor(feed[1], dtype=torch.long)
            tmh[2, :len(feed[2])] = torch.as_tensor(feed[2], dtype=torch.long)
            emb_args = (tmh.to(self.dev), self.emb, self.vlo, feed[0])
            if spec_f:
                mkw["spec_feed"] = self.dspark.n
            else:
                mkw["feed_world"] = self.layout.world
            x = None
        elif embed_ids is not None:
            R = self.a_out.shape[0] - 1
            idp = torch.zeros(R, dtype=torch.long)
            idp[:len(embed_ids)] = embed_ids
            emb_args = (idp.to(self.dev), self.emb, self.vlo)
            x = None
        if head_step is not None:
            head_args = (self._head_rows(head_step).to(self.dev), self.final_norm, self.out, self.vlo)
        ckw = {}
        if self._kstk:
            assert kprev is not None, "an ahead verify step's blocks need the previous step's drafter output"
            ckw.update(kprev=kprev, kstk=self._kstk, kahead=self.dspark.n)
        if self._spec_on:
            cl = tuple(i - i0 for i in layers if i in self.dspark.cap_layers)
            ckw.update(**(dict(spec_local=True) if self._spec_verify else {}), **(dict(caps=cl) if cl else {}))
        out_ = self._timed(f"block{len(layers)}" + ("e" if emb_args else "") + ("h" if head_args else ""),
                           self.r_block, x, self.a_out, ws, pools, idx, rmask, self.e0_t, emb_args, head_args,
                           specs=specs, lns=lns, tq=self.tq, kvh=self.kvh, D=c.head_dim, eps=c.rms_norm_eps,
                           scale=c.attn_scale, top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
                           ar=self.coll.ar, gath=self.coll.gath, red=self.coll.red, ag=self.coll.ag,
                           cp=self.cp, cp_impl=self.cp_impl, a2a=self.coll.a2a,
                           local_impl=self.options.get("local_attn", "torch"), rmask_all=rmask_all,
                           **ckw, **mkw)
        if ckw.get("caps"):
            for k_, i in enumerate(i for i in layers if i in self.dspark.cap_layers):
                self.caps[i] = out_[-1][k_]
            out_ = out_[:-1] if head_args is not None else out_[0]
        return out_

    def _head_rows(self, step):
        Ts = bucket(max(len(v) for v in self.samp.values()) or 1)
        span = {(sq.rid, sq.start): sp for sq, sp in zip(step.seqs, step.spans)}
        r = torch.zeros(Ts, dtype=torch.long)
        mine = [span[(sq.rid, sq.start)][1] - 1 for sq in self.samp[self.g]]
        r[:len(mine)] = torch.tensor(mine, dtype=torch.long)
        return r

    def head_all(self, x, step, pair=None, sync: bool = True):
        """Greedy tokens of the sampled sequences of EVERY DP group (identical on all ranks); `pair` = the head output
        when the last block already ran it. sync=False: a HeadPending (step pipelining) - the pair stays on device,
        .result() reads it back later; the next step can feed from it (ErgoEngine.forward(feed=))."""
        Ts = bucket(max(len(v) for v in self.samp.values()) or 1)
        if pair is None:
            pair = self.head_pair(x, step)
        if not sync:
            groups = list(range(self.dp)) if self.dp > 1 else [self.g]
            index = {sq.rid: gi * Ts + j for gi, g in enumerate(groups) for j, sq in enumerate(self.samp.get(g, []))}
            keep = (x, self.a_out, self.launches) + tuple(self.__dict__.get(k) for k in ("_dl", "_rmask_dev",
                                                                                       "_rmask_all_dev"))
            return HeadPending(pair, index, self.layout.world, keep)
        return self._head_tokens(pair, Ts)

    def head_pair(self, x, step):
        """The head region's [world * dp * Ts, 2] (per vocab shard max, argmax) of the sampled rows, on device."""
        r = self._head_rows(step)
        return self._timed("head", self.r_head, x, r.to(self.dev), self.final_norm, self.out, self.vlo,
                           eps=self.cfg.rms_norm_eps, gath=self.coll.gath, ag=self.coll.ag)

    def _head_tokens(self, pair, Ts):
        pair = pair.cpu()
        pair = pair.view(self.layout.world, -1, 2)  # [shards, dp * Ts, 2]
        out = {}
        self.pieces = {}  # (rid, group) -> token: every sampled piece (a dspark verify block has one rid per group)
        self.pieces_at = {}  # (rid, start) -> token (batched dspark: a rid's verify pieces share its group)
        for gi, g in enumerate(range(self.dp) if self.dp > 1 else [self.g]):
            for j, sq in enumerate(self.samp.get(g, [])):
                row = gi * Ts + j
                best = int(pair[:, row, 0].argmax())  # first shard (lowest ids) among equal maxima
                out[sq.rid] = self.pieces[(sq.rid, g)] = self.pieces_at[(sq.rid, sq.start)] = int(pair[best, row, 1])
        return out


class HeadPending:
    """A decode step's head output still on device (step pipelining). .result() -> {rid: token} (reads it back);
    .index[rid] = the request's row in the pair's sampled rows (the next step's feed map). Keeps the step's device
    buffers referenced until the read-back."""

    def __init__(self, pair, index: dict, world: int, keep=()):
        self.pair, self.index, self.world, self._keep, self._res = pair, index, world, keep, None

    def result(self) -> dict:
        if self._res is None:
            p = self.pair.cpu().view(self.world, -1, 2)
            out = {}
            for rid, row in self.index.items():
                best = int(p[:, row, 0].argmax())  # first shard (lowest ids) among equal maxima
                out[rid] = int(p[best, row, 1])
            self._res, self._keep = out, ()
        return self._res


class Coll:
    """Group name -> process group, functional collectives usable inside compiled regions. `dp` > 1: `gath` /
    `red` move rows between a DP group and the whole world (all-gather over attn_dp; reduce-scatter over the world
    then all-gather over attn_tp, which returns each group its own rows when ranks are numbered dp-major)."""

    def __init__(self, groups: dict, dp: int = 1, cpu: bool = False, g: int = 0, world: int = 1):
        self.groups, self.dp, self.cpu, self.g, self.world = groups, dp, cpu, g, world
        self.sync = cpu and os.environ.get("ERGO_CPU_SYNC_COLL", "1") == "1"

    def _sync_ar(self, t, g):
        import torch.distributed as dist
        o = t.clone()
        dist.all_reduce(o, group=g)
        return o

    def _sync_ag(self, t, g):
        import torch.distributed as dist
        t = t.contiguous()
        parts = [torch.empty_like(t) for _ in range(dist.get_world_size(g))]
        dist.all_gather(parts, t, group=g)
        return torch.cat(parts, 0)

    def _sync_a2a(self, t, g):
        import torch.distributed as dist
        t = t.contiguous()
        o = torch.empty_like(t)
        dist.all_to_all_single(o, t, group=g)
        return o

    @staticmethod
    def _fp32(t):
        """Sums run in fp32: a collective accumulates in its input's dtype (bf16 values are widened by the caller)."""
        if t.is_floating_point() and t.dtype != torch.float32:
            raise TypeError(f"reduction input must be fp32, got {t.dtype}")

    def rs(self, t, name):
        import torch.distributed._functional_collectives as fc
        self._fp32(t)
        g = self.groups[name]
        if g is None:
            return t
        if self.cpu:  # gloo has no reduce-scatter: all-reduce, keep this rank's block
            import torch.distributed as dist
            full = self._sync_ar(t, g) if self.sync else self._w(fc.all_reduce(t, "sum", g))
            n = dist.get_world_size(g)
            k = dist.get_rank(g)
            m = t.shape[0] // n
            return full[k * m:(k + 1) * m]
        return fc.reduce_scatter_tensor(t.contiguous(), "sum", 0, g)

    def gath(self, t):
        return t if self.dp == 1 else self.ag(t, "attn_dp")

    def own(self, t):
        """This rank's DP group's rows of a group-major [dp * n, ...] tensor."""
        if self.dp == 1:
            return t
        n = t.shape[0] // self.dp
        sel = (getattr(self, "gsel", None) or {}).get(n)
        return t.index_select(0, sel) if sel is not None else t.narrow(0, self.g * n, n)

    def red(self, t, then=lambda rows: rows):
        """`then`: a row-wise function of the reduced rows, applied before the all-gather."""
        if self.dp == 1:
            return then(self.ar(t, "world"))
        if t.shape[0] % self.world:  # small decode row buckets (dp * R < world): all-reduce, keep this group's rows
            n = t.shape[0] // self.dp
            sel = (getattr(self, "gsel", None) or {}).get(n)
            if sel is not None:
                return then(self.ar(t, "world").index_select(0, sel))
            return then(self.ar(t, "world").narrow(0, self.g * n, n))
        return self.ag(then(self.rs(t, "world")), "attn_tp")

    def ar(self, t, name):
        import torch.distributed._functional_collectives as fc
        self._fp32(t)
        g = self.groups[name]
        if g is not None and self.sync:
            return self._sync_ar(t, g)
        return t if g is None else self._w(fc.all_reduce(t, "sum", g))

    def a2a(self, t, name):
        """Equal-split all-to-all over the group."""
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is not None and self.sync:
            return self._sync_a2a(t, g)
        return t if g is None else self._w(fc.all_to_all_single(t.contiguous(), None, None, g))

    def ag(self, t, name):
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is not None and self.sync:
            return self._sync_ag(t, g)
        return t if g is None else self._w(fc.all_gather_tensor(t.contiguous(), 0, g))

    def _w(self, t):
        """CPU emulation (eager gloo): wait for the collective at once. Leaving async functional collectives in
        flight (gloo threads reading inputs whose temporaries may already be freed) corrupted the heap now and then
        ('malloc(): unaligned tcache chunk detected' in test_neuron_ops_dp_cpu, also on eec07d8). On device the
        collectives are traced into the regions, so this is a no-op there."""
        if not self.cpu:
            return t
        import torch.distributed._functional_collectives as fc
        return fc.wait_tensor(t)


def make_coll(layout, rank: int, cpu: bool = False) -> Coll:
    """Process groups for every name of LayoutConfig.groups() (registered with the lite runtime's mesh registry)."""
    import torch.distributed as dist

    out = {}
    for name in ("attn_tp", "attn_dp", "global_cp", "kv_split", "dense_tp", "lm_tp", "moe_ep", "moe_tp", "world"):
        mesh = layout.groups(name)
        if len(mesh) == 1 and len(mesh[0]) == layout.world:
            out[name] = dist.group.WORLD
            continue
        if all(len(c) == 1 for c in mesh):
            out[name] = None
            continue
        if cpu:
            def register_mesh(*a):  # CPU emulation (gloo): no lite runtime mesh registry needed
                return None
        else:
            from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

        same = next((k for k, v in out.items() if layout.groups(k if k != "world" else "world") == mesh), None)
        if same is not None:  # e.g. global_cp == attn_dp under layout v0: one process group per partition
            out[name] = out[same]
            continue
        for cell in mesh:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, mesh)
                out[name] = pg
    return Coll(out, dp=layout.attn_dp, cpu=cpu, g=layout.attn_coords(rank)[0], world=layout.world)


def env_threads() -> int:
    return int(os.environ.get("ERGO_RANK_THREADS", "4"))
