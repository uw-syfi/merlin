"""The Ergo engine's layer loop over paged KV, with pluggable ops and collectives.

    engine = ErgoEngine(cfg, layout, ops, pools, coll)
    tokens = engine.forward(batch)          # StepBatch (ergo.neuron.engine.batch) -> {rid: greedy next token}

Per step: apply the batch's KV ops (host-tier spill / fill), embed the fed tokens, then for every layer i

    h = ops.attn_norm(i, x)
    a = ops.attention(i, kind_i, h, step)    kind_i = "global" (full attention, NoPE, paged) | "local" (window 512, RoPE,
    a = coll.all_reduce(a, "attn_tp")                                                               ring of local pages)
    x = ops.attn_residual(i, a, x)           post-attention norm + residual gate
    h = ops.ffn_norm(i, x)
    f = ops.moe(i, h, step) if MoE layer else ops.dense(i, h)   (MoE: router, experts EP/TP, shared expert; the op owns
    x = ops.ffn_residual(i, f, x)                                its dispatch / combine collectives through `coll`)

and finally `ops.head(x[sampled rows])` -> greedy token ids (the op owns the vocab-sharded argmax). Rows of all
sequences of the rank's DP groups are concatenated in batch order; `Step` carries, per sequence, its row span and its
`SeqRows` (positions, page tables), and the KV pools.

Backends (`ops`): `RefOps` here (CPU, single rank, the reference agent's math in fp32 through `ErgoReference`'s weights,
with attention reading / writing the paged pools exactly as the kernels must); the Neuron ops (kernels from
ergo/neuron/ops, one rank per NeuronCore, real collectives) plug in with the same interface. `Collectives` is the
world-1 identity; the Neuron one maps the group names of `LayoutConfig.groups()` to replica groups.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .batch import PAGE_TOKENS as PAGE, WINDOW, SeqRows, StepBatch
from .layout import LayoutConfig


class Collectives:
    """World-size-1 collectives (identity). Group names: see LayoutConfig.groups()."""

    def all_reduce(self, t: torch.Tensor, group: str) -> torch.Tensor:
        return t

    def all_gather(self, t: torch.Tensor, group: str, dim: int = 0) -> torch.Tensor:
        return t

    def reduce_scatter(self, t: torch.Tensor, group: str, dim: int = 0) -> torch.Tensor:
        return t

    def all_to_all(self, t: torch.Tensor, group: str, splits=None) -> torch.Tensor:
        return t


class KVPools:
    """One DP group's KV on one rank: per global layer K/V [global_pages, 128, kv_heads, head_dim] and per local layer
    K/V [local_pages, 128, kv_heads, head_dim] (zero-initialised: masked slots still enter P.V on device), plus the
    host-tier store {host_id: tensor} of spilled pages (all layers of the page's kind)."""

    def __init__(self, cfg, global_pages: int, local_pages: int, kv_heads: int, dtype=torch.bfloat16, device="cpu",
                 fp8_global: bool = False):
        D = cfg.head_dim
        self.fp8_global = fp8_global  # reference FP8-KV semantics for global layers (kvquant.roundtrip per token / head)
        self.glayers = [i for i in range(cfg.num_hidden_layers) if cfg.is_global(i)]
        self.llayers = [i for i in range(cfg.num_hidden_layers) if not cfg.is_global(i)]
        self.gidx = {l: j for j, l in enumerate(self.glayers)}
        self.lidx = {l: j for j, l in enumerate(self.llayers)}
        # [layers, 2 (K, V), pages, 128, kv_heads, D]
        self.g = torch.zeros(len(self.glayers), 2, global_pages, PAGE, kv_heads, D, dtype=dtype, device=device)
        self.l = torch.zeros(len(self.llayers), 2, local_pages, PAGE, kv_heads, D, dtype=dtype, device=device)
        self.host: dict[int, torch.Tensor] = {}

    def run_ops(self, ops) -> None:
        for op in ops:
            if op[0] == "spill":
                _, pool, page, hid = op
                self.host[hid] = (self.g if pool == "g" else self.l)[:, :, page].to("cpu", copy=True)
            elif op[0] == "fill":
                _, pool, hid, page = op
                (self.g if pool == "g" else self.l)[:, :, page] = self.host[hid].to(self.g.device)
            elif op[0] == "hfree":
                self.host.pop(op[1], None)
            else:
                raise ValueError(op)

    # -------------------------------------------------------------------------------- addressing (kernel contract)
    def write(self, layer: int, s: SeqRows, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v [n, kv_heads, D] for positions [s.start, s.end)."""
        pos = torch.arange(s.start, s.end)
        if layer in self.gidx:
            pages = torch.tensor(s.gpages)[pos // PAGE]
            P = self.g[self.gidx[layer]]
            if self.fp8_global:
                from .kvquant import roundtrip
                k, v = roundtrip(k), roundtrip(v)
        else:
            pages = torch.tensor(s.lpages)[pos // PAGE - s.lbase]
            P = self.l[self.lidx[layer]]
        P[0, pages, pos % PAGE] = k.to(P.dtype)
        P[1, pages, pos % PAGE] = v.to(P.dtype)

    def read(self, layer: int, s: SeqRows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Every key the step's rows may see: global -> positions [0, end); local -> [window start of s.start, end).
        Returns K, V [S, kv_heads, D] and their positions [S]."""
        if layer in self.gidx:
            lo, P, pages = 0, self.g[self.gidx[layer]], s.gpages
            first = 0
        else:
            lo, P = max(0, s.start - (WINDOW - 1)), self.l[self.lidx[layer]]
            pages, first = s.lpages, s.lbase
        pos = torch.arange(lo, s.end)
        pg = torch.tensor(pages)[pos // PAGE - first]
        return P[0, pg, pos % PAGE], P[1, pg, pos % PAGE], pos


@dataclass
class Step:
    batch: StepBatch
    seqs: list  # SeqRows of this rank's DP groups, in row order
    spans: list  # (r0, r1) per seq
    pools: dict  # group -> KVPools


def _resolve_ahead(batch: StepBatch, res: dict, drafter) -> StepBatch:
    """dspark ahead verify step on the host (the engine cannot feed on device): the previous step's result fixes k ->
    the pieces move to base + k with tokens [g[k], d'..] and the step runs as a serial verify of drafts d'. k = the
    device's accept count read back by res's result() (Drafter.after_step: `_prev_kdev`), the k the device path
    would select: the same on every rank, every rank calls feed.result() first (peers too)."""
    from dataclasses import replace as _rep
    rid, info = next(iter(batch.spec.items()))
    so = res[rid]
    k = int(drafter.__dict__.get("_prev_kdev", 0))
    g, d = list(so.tokens), list(so.drafts)
    pieces = sorted((s for s in batch.seqs if s.rid == rid), key=lambda s: s.start)
    t_of = {id(s): t for t, s in enumerate(pieces)}
    n = len(pieces) - 1
    seqs = [_rep(s, start=s.start + k, tokens=[g[k]] if t_of[id(s)] == 0 else [d[t_of[id(s)] - 1]])
            if id(s) in t_of else s for s in batch.seqs]
    return _rep(batch, seqs=seqs, feed=0, spec={rid: {**info, "ahead": False, "drafts": d[:n]}})


class _Done:
    """A step result that is already on the host (non-region backends / unpipelined paths) as a pending result."""

    def __init__(self, out: dict):
        self._out, self.index = out, {}

    def result(self) -> dict:
        return self._out


class ErgoEngine:
    def __init__(self, cfg, layout: LayoutConfig, ops, pools: dict, coll: Collectives | None = None,
                 groups: list[int] | None = None):
        self.cfg, self.layout, self.ops, self.pools = cfg, layout, ops, pools
        self.coll = coll or Collectives()
        self.groups = set(groups if groups is not None else pools)  # DP groups this rank serves
        self.keep_hidden = False  # debug: keep the final hidden states of the sampled rows (last_hidden)
        self.last_hidden = None
        self.last_row = None

    @torch.no_grad()
    def forward(self, batch: StepBatch, feed=None, sync: bool = True):
        """One engine step -> {rid: token}. Step pipelining (engine2; INTERFACES "Step pipelining"): sync=False
        returns a pending result (.result() -> {rid: token}) without reading the head back; feed = the previous step's
        pending result: rows whose tokens are [FEED] take that step's token of the same request on device (block decode
        path), else on the host after .result()."""
        from .neuron_ops import FEED, _ahead_spec
        fed = [s for s in batch.seqs if s.tokens and s.tokens[0] == FEED]
        dev_feed = None
        if fed and _ahead_spec(batch) is not None:  # dspark pipelined verify (INTERFACES "Pipelined DSPARK verify")
            assert feed is not None, "FEED tokens without a feed"
            can = (hasattr(self.ops, "can_feed") and self.ops.can_feed() and getattr(feed, "dev_out", None) is not None
                   and all(s.n == 1 for s in batch.seqs))
            st = self.__dict__.setdefault("feed_stats", {"device": 0, "host": 0})
            st["spec_device" if can else "spec_host"] = st.get("spec_device" if can else "spec_host", 0) + 1
            if can:
                out = self._forward(batch, feed, sync, spec_feed=True)
                return _Done(out) if not sync and isinstance(out, dict) else out
            batch = _resolve_ahead(batch, feed.result(), self.ops.dspark)  # host fallback: a serial verify step
            fed = []
        if fed:
            assert feed is not None, "FEED tokens without a feed"
            can = (hasattr(self.ops, "can_feed") and self.ops.can_feed() and hasattr(feed, "pair")
                   and all(s.n == 1 for s in batch.seqs) and all(s.rid in feed.index for s in fed))
            st = self.__dict__.setdefault("feed_stats", {"device": 0, "host": 0})
            st["device" if can else "host"] += 1
            if can:
                dev_feed = feed
            else:  # resolve on the host (today's behaviour): wait for the previous step's tokens
                res = feed.result()
                for s in fed:
                    s.tokens = [res[s.rid]]
        out = self._forward(batch, dev_feed, sync)
        if not sync and isinstance(out, dict):
            return _Done(out)
        return out

    def _forward(self, batch: StepBatch, feed, sync: bool, spec_feed: bool = False):
        for g, ops in enumerate(batch.ops):
            if g in self.groups and ops:
                self.pools[g].run_ops(ops)
        seqs = [s for s in batch.seqs if s.group in self.groups]
        if not seqs and not hasattr(self.ops, "layer"):  # region backends run every step (collectives)
            return {}
        spans, r = [], 0
        for s in seqs:
            spans.append((r, r + s.n))
            r += s.n
        step = Step(batch, seqs, spans, self.pools)
        from .neuron_ops import FEED
        ids = torch.tensor([max(t, 0) for s in seqs for t in s.tokens], dtype=torch.long)
        fmap = kprev = None
        if feed is not None and spec_feed:  # dspark ahead verify: per fed row its piece index t (ids on device)
            rid_a = next(iter(batch.spec))
            order = {id(s): t for t, s in enumerate(sorted((s for s in batch.seqs if s.rid == rid_a),
                                                          key=lambda s: s.start))}
            kprev = feed.dev_out
            fmap = ("spec", kprev, [order.get(id(s), 0) if s.tokens[0] == FEED else 0 for s in seqs],
                    [1 if s.tokens[0] == FEED else 0 for s in seqs])
        elif feed is not None:  # per fed row: the request's row in the previous step's sampled rows + use flag
            fmap = (feed.pair, [feed.index.get(s.rid, 0) if s.tokens[0] == FEED else 0 for s in seqs],
                    [1 if s.tokens[0] == FEED else 0 for s in seqs])
        rows = [r1 - 1 for s, (_, r1) in zip(seqs, spans) if s.sample]
        sampled = [s for s in seqs if s.sample]
        if hasattr(self.ops, "layer"):  # region-fused backends (NeuronOps): padded rows, one call per layer
            R = self.ops.plan_rows(step)
            self.ops.begin(step, R)
            opts = getattr(self.ops, "options", {})
            decode_only = all(s.n == 1 for s in batch.seqs)
            nb = (self.ops.decode_block(R) if hasattr(self.ops, "decode_block") else int(opts.get("block", 1))) \
                if decode_only else int(opts.get("block_prefill", 1) or 1)
            if not decode_only and nb > 1:  # multi-layer prefill regions only for SP steps
                pre = [s for s in batch.seqs if s.n > 1]
                if not (len(pre) > 1 and len({s.rid for s in pre}) == 1):
                    nb = 1
            pair = None
            if nb > 1:  # multi-layer regions, embedding folded into the first and LM head into the last
                L = self.cfg.num_hidden_layers
                x = None
                for i0 in range(0, L, nb):
                    first, last = i0 == 0, i0 + nb >= L
                    o = self.ops.block(i0, nb, x, embed_ids=ids if first else None,
                                       head_step=step if last else None,
                                       **(dict(feed=fmap) if first and fmap is not None else {}),  # (every rank)
                                       **(dict(kprev=kprev) if kprev is not None else {}))
                    x, pair = o if isinstance(o, tuple) else (o, pair)
            else:
                x = self.ops.embed(ids, R)
                for i in range(self.cfg.num_hidden_layers):
                    x = self.ops.layer(i, x)
            if self.keep_hidden and rows:
                self.last_hidden = x[torch.tensor(rows, device=x.device)].float().cpu()
            if self.keep_hidden and seqs:  # (position, hidden) of this rank's last row (benches: sampled or not)
                self.last_row = (seqs[-1].end - 1, x[spans[-1][1] - 1].float().cpu())
            if batch.spec and getattr(self.ops, "dspark", None) is not None:  # dspark (ergo/dspark): the drafter
                #   region(s) launched on the device head pair before the host reads it back (accept on device),
                #   then the tokens (synchronous) and the drafts
                if pair is None:
                    pair = self.ops.head_pair(x, step)
                h = self.ops.dspark.launch(self, batch, step, pair, prev=kprev)
                if not sync:  # step pipelining: read back later (SpecPending.result -> after_step)
                    from merlin.serving.ergo.dspark.drafter import SpecPending
                    return SpecPending(self.ops.dspark, self, batch, step, self.ops.head_all(x, step, pair, sync=False),
                                       h)
                toks = self.ops.head_all(x, step, pair)
                return self.ops.dspark.after_step(self, batch, step, toks, h)
            return self.ops.head_all(x, step, pair, **({} if sync else dict(sync=False)))
        x = self.ops.embed(ids)
        for i in range(self.cfg.num_hidden_layers):
            kind = "global" if self.cfg.is_global(i) else "local"
            h = self.ops.attn_norm(i, x)
            a = self.coll.all_reduce(self.ops.attention(i, kind, h, step), "attn_tp")
            x = self.ops.attn_residual(i, a, x)
            h = self.ops.ffn_norm(i, x)
            f = self.ops.moe(i, h, step) if self.cfg.is_moe(i) else self.ops.dense(i, h)
            x = self.ops.ffn_residual(i, f, x)
        if self.keep_hidden and rows:
            self.last_hidden = x[torch.tensor(rows, dtype=torch.long)].float().clone()
        toks = self.ops.head(x[torch.tensor(rows, dtype=torch.long)]) if rows else []
        return {s.rid: int(t) for s, t in zip(sampled, toks)}


class RefOps:
    """CPU fp32 ops from the reference model's weights and math (`ergo.reference.model.ErgoReference`), attention over
    the paged pools. Single rank (layout world 1 semantics); for engine-loop / KV-contract tests and as the numerics
    baseline of kernel ops."""

    def __init__(self, ref):
        from merlin.serving.ergo.reference import ops as R

        self.ref, self.R, self.cfg = ref, R, ref.cfg

    def embed(self, ids):
        return self.ref.embed(ids)

    def attn_norm(self, i, x):
        return self.ref._r(self.R.rms_norm(x, self.ref.w(f"layers.{i}.attention_norm.weight"), self.cfg.rms_norm_eps))

    def attention(self, i, kind, h, step: Step):
        c, R, ref, p = self.cfg, self.R, self.ref, f"layers.{i}.attention."
        D, Hq, Hkv = c.head_dim, c.num_attention_heads, c.num_key_value_heads
        qkv = ref._r(h @ ref.w(p + "wqkv.weight").T)
        q, k, v = qkv.split([Hq * D, Hkv * D, Hkv * D], dim=-1)
        q = R.rms_norm(q.view(-1, Hq, D), ref.w(p + "q_norm.weight"), c.rms_norm_eps)
        k = R.rms_norm(k.reshape(-1, Hkv, D), ref.w(p + "k_norm.weight"), c.rms_norm_eps)
        v = v.reshape(-1, Hkv, D)
        out = torch.empty(h.shape[0], Hq, D)
        for s, (r0, r1) in zip(step.seqs, step.spans):
            pos = torch.arange(s.start, s.end)
            qs, ks = q[r0:r1], k[r0:r1]
            if kind == "local":
                cos, sin = R.rope_cos_sin(pos, D, c.rope_theta)
                qs, ks = R.apply_rope(qs, cos, sin), R.apply_rope(ks, cos, sin)
            sc = c.qk_scale(i)
            if sc != 1.0:
                qs, ks = qs * sc, ks * sc
            pools = step.pools[s.group]
            pools.write(i, s, ref._r(ks), ref._r(v[r0:r1]))
            K, V, kpos = pools.read(i, s)
            out[r0:r1] = R.attention(ref._r(qs), K.float(), V.float(), pos, kpos,
                                     None if kind == "global" else c.local_attention_window, c.attn_scale)
        o = ref._r(out.view(h.shape[0], Hq * D))
        return ref._r(o @ ref.w(p + "wo.weight").T)

    def attn_residual(self, i, a, x):
        p, eps = f"layers.{i}.", self.cfg.rms_norm_eps
        a = self.R.rms_norm(a, self.ref.w(p + "post_attention_norm.weight"), eps)
        return self.R.residual_gate(a, x, self.ref.w(p + "post_attention_residual.scale"))

    def ffn_norm(self, i, x):
        return self.ref._r(self.R.rms_norm(x, self.ref.w(f"layers.{i}.ffn_norm.weight"), self.cfg.rms_norm_eps))

    def dense(self, i, h):
        return self.ref.dense_ffn(i, h)

    def moe(self, i, h, step):
        return self.ref.moe(i, h)

    def ffn_residual(self, i, f, x):
        p, eps = f"layers.{i}.", self.cfg.rms_norm_eps
        f = self.R.rms_norm(f, self.ref.w(p + "post_ffn_norm.weight"), eps)
        return self.R.residual_gate(f, x, self.ref.w(p + "post_ffn_residual.scale"))

    def head(self, x):
        return self.ref.head(x).argmax(dim=-1).tolist()
