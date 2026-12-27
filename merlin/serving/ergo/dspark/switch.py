"""The drafter of C1's lone / batched speculative decoding (service/spec_switch.py describes the two modes).

One 32k-window ring per rank serves both. With one live request every DP group's ring holds that request's draft
context, and `Drafter`'s regions run. With two or more, each group's ring holds the context of its own group's tracked
request, and `BatchDrafter`'s regions run with one DP-local slot per group.

  lone -> batched   the owner group keeps its ring (nothing is copied); the other groups clear their stored positions.
  batched -> lone   the owner group's ring goes to every group: one all-gather over attn_dp per draft layer.

The draft MLP is cut over all ranks in both modes."""

from __future__ import annotations

import torch

from merlin.serving.ergo.service.spec_switch import is_batched

from .batch_drafter import BatchDrafter
from .drafter import EMPTY, CheckpointSource, Drafter


def ring_bcast_body(RK, RV, RP, src, *, dp: int, ag):
    """One draft layer's ring K [kvh, D, T], V [T, kvh, D] and the stored positions RP [T] become DP group src's
    (src [1] int64). RP goes with every layer: one graph."""
    def take(t):
        return ag(t.contiguous(), "attn_dp").reshape(dp, -1).index_select(0, src).view(t.shape)
    dev = RP.device
    for t in (RK, RV, RP):
        t.index_copy_(0, torch.arange(t.shape[0], device=dev), take(t))
    return RP


def ring_errors(o, want_p, want) -> list:
    """Drafter `o`'s ring against positions want_p and want(layer) -> (K, V): one dict per tensor that differs."""
    out = []

    def one(name, got, exp, empty):
        bad = (got != exp).nonzero()
        if len(bad):
            i = tuple(bad[0].tolist())
            out.append(dict(tensor=name, wrong=len(bad), of=got.numel(), first=i, last=tuple(bad[-1].tolist()),
                            expected=exp[i].item(), found=got[i].item(), cleared=int((got[got != exp] == empty).sum())))
    one("RP", o.RP.cpu(), want_p, EMPTY)
    for j, KV in enumerate(zip(o.RK, o.RV)):
        for name, t, x in zip("KV", KV, want(j)):
            one(f"{name}[{j}]", t.cpu(), x, 0)
    return out


class SwitchDrafter(BatchDrafter):
    switches = True  # NeuronOps: wide steps (_is_wide)

    def __init__(self, ops, src, n: int = 3, window: int | None = None):
        super().__init__(ops, src, n=n, window=window, kt=1, ring8=False, per_group=1)
        self.ring_impl = "torch" if str(ops.dev) == "cpu" else "nki"  # (the lone steps' ring kernel)
        Drafter.ring_guard(self)
        self.lone_slot = None  # the slot of ring_rid (the request that every group's ring holds)
        self.r_bcast = ring_bcast_body
        if str(ops.dev) != "cpu":
            from libtorch_neuronx_lite.compile.native_backend import register
            self.r_bcast = torch.compile(ring_bcast_body, backend=register(), fullgraph=True, dynamic=False)

    def reset(self):
        super().reset()
        self.lone_slot = None

    # ------------------------------------------------------------------ the ring changes hands
    def _bcast(self, group: int) -> None:
        """Every group's ring becomes DP group `group`'s."""
        src = self._dev(torch.tensor([group]))
        for K, V in zip(self.RK, self.RV):
            self._launch("dspark_ring_bcast", self.r_bcast, K, V, self.RP, src, dp=self.dpn, ag=self.ops.coll.ag)
        self.stats["ring_bcasts"] = self.stats.get("ring_bcasts", 0) + 1

    def _to_lone(self, rid) -> None:
        self._bcast(self.slot_of[rid])  # (one slot per group: slot id = group)
        self.slot_of, self.prev, self.used, self.free_g = {}, {}, {}, self._free_g()
        self.ring_rid = rid

    def _to_batched(self) -> None:
        s, rid = self.lone_slot, self.ring_rid
        if s != self.ops.g:
            self._write(self.RP, torch.full(self.RP.shape, EMPTY, dtype=torch.long))
        if s is not None:
            self.slot_of[rid] = s
            self.free_g[s].remove(s)
        self.ring_rid = self.lone_slot = None

    def warm_rings(self) -> None:
        """Compile, load and check the broadcast on the device (warm-up; the ring is reset after it): only the last
        group holds a pattern, then every group must."""
        from merlin.serving.ergo.neuron.engine.warmup import pin_compiler_env
        pin_compiler_env()  # (a rank without a phase A case has not entered the compile scope that does it)
        src = self.dpn - 1

        def pat(j):
            return [(torch.arange(t.numel()) % 199 + j + 1).to(t.dtype).view(t.shape) for t in (self.RK[j], self.RV[j])]
        pos = torch.arange(self.RP.numel()) + 5
        mine = self.ops.g == src
        self._write(self.RP, pos if mine else torch.full_like(pos, EMPTY))
        for j, KV in enumerate(zip(self.RK, self.RV)):
            for t, x in zip(KV, pat(j)):
                self._write(t, x if mine else torch.zeros_like(x))
        bad = [f"written pattern: {e}" for e in ring_errors(self, pos, pat)] if mine else []
        self._bcast(src)
        bad += [f"broadcast: {e}" for e in ring_errors(self, pos, pat)]
        self._bcast(0)  # (order, on a full queue: a broadcast on a broadcast, then the clear at once)
        self._bcast(src)
        self.reset()
        if bool((self.RP.cpu() != EMPTY).any()):
            bad.append("reset right after a broadcast: positions left")
        for t in (*self.RK, *self.RV):
            self._write(t, torch.zeros(t.shape, dtype=t.dtype))
        self.reset()
        if bad:
            raise RuntimeError(f"DSPARK RING BROADCAST SELF-TEST FAIL ({len(bad)} tensors): " + " | ".join(bad[:4]))

    # ------------------------------------------------------------------ per step
    def launch(self, eng, batch, step, pair, prev=None):
        if is_batched(batch.spec):
            if self.ring_rid is not None:
                self._to_batched()
            return super().launch(eng, batch, step, pair)
        rid, info = next(iter(batch.spec.items()))
        if rid != self.ring_rid and rid in self.slot_of and any(s.rid == rid for s in batch.seqs):
            self._to_lone(rid)
        h = Drafter.launch(self, eng, batch, step, pair, prev=prev)  # (another request's first step resets the ring)
        if self.ring_rid == rid:
            self.lone_slot = info.get("slot", self.lone_slot)
        return h

    def after_step(self, eng, batch, step, toks: dict, h=None, pair=None) -> dict:
        cls = BatchDrafter if h is not None and h[0] == "batch" else Drafter
        return cls.after_step(self, eng, batch, step, toks, h, pair=pair)

    # ------------------------------------------------------------------ warm-up
    def warm_cases_wide(self, groups: int, ctx: list, plan: list | None) -> list:
        """The batched steps' graphs on top of the lone path's: the wide verify step (one graph set whatever the
        rows), one plain row per group with the batched drafter, and its context write at each prefill row bucket."""
        from merlin.serving.ergo.neuron.engine import neuron_ops as NO
        from merlin.serving.ergo.neuron.engine.warmup import case
        ops, n = self.ops, self.n
        cx = max(ctx[0] if ctx else 1024, 1024)

        def draft(R):
            return repr(("dspark", "batch", n, "drafter", R))

        def lay(S, label):
            plain = case("decode", S, 1, cx)
            R = NO.bucket(S, NO.DECODE_ROWS)
            tgt = {repr(x) for x in ops.shape_parts(plain)} if S > 1 else set()  # (1 row: the lone path's graphs)
            return dict(kind="specb_verify", B=S, n=1, ctx=cx, lay=[[S]] * groups, dn=n, label=f"{label}-ctx{cx}",
                        key=repr(("dspark", "switch", label)), dups=[], parts=sorted(tgt | {draft(R)}))
        out, seen = [lay(n + 1, "specb_wide"), lay(1, "specb_row")], set()
        for c in plan or []:
            if c.get("kind") in ("prefill", "sp_prefill") and c.get("B") == 1:
                R = ops.shape_key(c)[1]
                if R not in seen:
                    seen.add(R)
                    pc = {k: v for k, v in c.items() if k in ("kind", "B", "n", "ctx", "ng", "label")}
                    out.append(dict(kind="specb_mirror", B=1, n=c["n"], ctx=c["ctx"], label="specb_" + c["label"],
                                    plain=pc, key=repr(("dspark", "switch", "prefill", R)), dups=[],
                                    parts=[draft(R)], dn=n))
        return out


def attach_switch(ops, n: int = 3, src=None, window: int | None = None) -> SwitchDrafter:
    from .drafter import default_window
    src = src or CheckpointSource()
    d = SwitchDrafter(ops, src, n=n, window=window or default_window(src.cfg["sliding_window"]))
    ops.dspark = d
    return d
