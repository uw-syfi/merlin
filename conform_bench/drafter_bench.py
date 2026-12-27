"""NOT FOR MERGE. The batched drafter's region at the served C32 shapes: ring window 4,096 against the drafter's own 32,768.

    python conform_bench/drafter_bench.py                  # 64 ranks, inside a device job
    python conform_bench/drafter_bench.py --compile-only   # neuronx-cc on every region, no device
    python conform_bench/drafter_bench.py --cpu --ranks 4 --rounds 2 --n-sync 1 --n-pipe 2   # the whole run on small
                                        # shapes (see reduction_bench.py; the windows keep their names)

16 slots per group, 6 drafts, 8 / 16 / 32 verify rows per group (`batch_drafter.spec_body_b`: context write, accept,
five draft layers, heads). Arms (`_tp`: the draft MLP cut over attn_tp, the rest over the world):
  torch4096_tp   ring attention as torch einsums over a 4,096-token ring (the form before)
  nki4096_tp     the ring kernel over the same ring
  nki32768_tp    the ring kernel over the drafter's own window
  nki32768       as served: the MLP cut over all 64 ranks too
Checks: `ring_b.self_test` on every rank at both windows (kernel against the torch reference on the host, on short, full
and wrapped rings), and the drafted tokens of nki4096_tp against torch4096_tp and of nki32768 against nki32768_tp on the
same random inputs (at least 95% equal: near-ties may part). Exit code 4 on a failed check.
"""

from __future__ import annotations

import statistics
import sys

import reduction_bench as RB

SLOTS, N, S, LAYERS = 16, 6, 7, 5
ROWS = (8, 16, 32)
FORMS = (("torch", 4096, "attn_tp"), ("nki", 4096, "attn_tp"), ("nki", 32768, "attn_tp"), ("nki", 32768, "world"))
SAME_AS = ((FORMS[1], FORMS[0]), (FORMS[3], FORMS[2]))
ARMS = [(*f, r) for r in ROWS for f in FORMS]
SAME = 0.95
THETA = 500_000.0


def name(a) -> str:
    return f"{a[0]}{a[1]}{'_tp' if a[2] == 'attn_tp' else ''}_r{a[3]}"


class Drafter:
    def __init__(self, rank, args, coll, lay, dev):
        import torch
        from merlin.serving.ergo.neuron import runtime
        self.torch, self.coll, self.dev, self.compile = torch, coll, dev, RB.CPU.compile if args.cpu else runtime.compile
        self.small = args.ranks < 64
        self.W, self.tp, self.dp = lay.world, lay.attn_tp, lay.attn_dp
        self.H, self.D, self.V, self.I = (256, 128, 1024, 512) if self.small else (8192, 128, 262144, 16384)
        self.rank, (self.gr, _, t) = rank, lay.attn_coords(rank)
        H, D, I, V, tp, W = self.H, self.D, self.I, self.V, self.tp, self.W
        b = torch.bfloat16
        ones = lambda n: torch.ones(n).to(dev)  # noqa: E731
        self.g = torch.Generator().manual_seed(100 + t)  # (ranks at one attn_tp index hold the same shard)
        base = [{"in": ones(H), "post": ones(H), "q": self.rnd(4 * D, H), "k": self.rnd(D, H), "v": self.rnd(D, H),
                 "oT": self.rnd(4 * D, H), "qn": ones(D), "kn": ones(D)} for _ in range(LAYERS)]
        self.Lw = {}
        for axis, idx, n in (("attn_tp", t, tp), ("world", rank, W)):  # two cuts of the same matrices
            per = W // n
            self.Lw[axis] = []
            for j, x in enumerate(base):
                m = {}
                for k, key in enumerate(("gate", "up", "dT")):
                    parts = []
                    for q in range(idx * per, (idx + 1) * per):
                        self.g.manual_seed(10_000 + 1000 * j + 100 * k + q)
                        parts.append(torch.randn(I // W, H, generator=self.g) * H ** -0.5)
                    m[key] = torch.cat(parts).to(b).to(dev)
                self.Lw[axis].append({**x, **m})
        self.g.manual_seed(500 + rank)
        self.fc, self.hn, self.norm = self.rnd(H // tp, LAYERS * H), ones(H), ones(H)
        self.emb, self.out, self.w1, self.w2 = (self.rnd(V // W, n, s=1.0, d=b) for n in (H, H, 256, 256))
        self.vlo = torch.tensor(rank * (V // W), dtype=torch.long).to(dev)  # (an int would make 64 different graphs)
        self.rings: dict = {}

    def rnd(self, *shape, s: float | None = None, d=None):
        t = self.torch.randn(*shape, generator=self.g) * (shape[-1] ** -0.5 if s is None else s)
        return t.to(d or self.torch.bfloat16).to(self.dev)

    def window(self, w: int) -> int:
        return {4096: 256, 32768: 512}[w] if self.small else w

    def ring(self, window: int):
        """One ring set at a time: 16 slots of 32,768 tokens are 1.35 GB."""
        window = self.window(window)
        if window not in self.rings:
            torch, D, T = self.torch, self.D, SLOTS * (window + 128)
            self.rings.clear()
            g = torch.Generator().manual_seed(7 + self.rank)
            RK, RV = [], []
            for _ in range(LAYERS):
                RK.append((torch.randn(1, D, T, generator=g) * 0.5).to(torch.bfloat16).to(self.dev))
                RV.append(torch.randn(T, 1, D, generator=g).to(torch.bfloat16).to(self.dev))
            # every ring holds the last window + 127 positions before the anchor
            p, RS = torch.full((T,), -(1 << 30), dtype=torch.long), window + 128
            for k in range(SLOTS):
                q = torch.arange(self.anchor(k) - (RS - 1), self.anchor(k))
                p[k * RS + q % (RS - 1)] = q
            self.rings[window] = (RK, RV, p.to(self.dev))
        return self.rings[window]

    @staticmethod
    def anchor(k: int) -> int:
        return 50_000 + 611 * k

    def arm(self, form: str, window: int, axis: str, R: int):
        """-> thunk running the region once, returning [B, drafts + accept] (int64)."""
        from merlin.serving.ergo.dspark import batch_drafter as BD
        from merlin.serving.ergo.dspark.drafter import neox_tables
        nominal, window = window, self.window(window)
        torch, D, dp, W = self.torch, self.D, self.dp, self.W
        B, RS, dev = dp * SLOTS, window + 128, self.dev
        g = torch.Generator().manual_seed(17)  # (the same inputs for every form and on every rank)
        caps = [(torch.randn(R, self.H, generator=g)).to(dev) for _ in range(LAYERS)]
        slot = torch.arange(dp * R) % R
        # the context write re-writes ring positions just before the anchor: slot j % 16, one or two tokens each
        k = slot % SLOTS
        pos = torch.tensor([self.anchor(int(a)) for a in k]) - 1 - slot // SLOTS
        ip = torch.cat([torch.arange(R), k * RS + pos % (RS - 1), pos])
        c, s = neox_tables(pos[:R], D, THETA)
        fp = torch.cat([c.float().reshape(-1), s.float().reshape(-1)])
        q = torch.stack([self.anchor(b % SLOTS) + i + torch.arange(N) for b in range(B) for i in range(S)])  # [B * S, N]
        qc, qs = neox_tables(q.reshape(-1), D, THETA)
        ipb = torch.cat([torch.arange(B * S) % (dp * R), torch.full((B * (S - 1),), -1), q.reshape(-1),
                         torch.arange(B) % SLOTS, torch.tensor([self.gr])])
        pair = torch.stack([torch.randn(W, dp * R, generator=g),
                            torch.arange(W).view(W, 1).expand(W, dp * R) * (self.V // W) + 5.0], -1).reshape(-1)
        fixed = [caps, *(t.to(dev) for t in (ip, fp, ipb, torch.cat([qc.float().reshape(-1), qs.float().reshape(-1)]), pair))]
        kw = dict(CH=R, dp=dp, B=B, S=S, N=N, RS=RS, mode=1, world=W, mask_id=4, eps=1e-6, window=window, tq=4, kvh=1, D=D,
                  mm=torch.bfloat16, ar=self.coll.ar, ag=self.coll.ag, bl=SLOTS, rimpl=form, mlp_axis=axis)
        fn = self.compile(BD.spec_body_b)

        def call():
            RK, RV, RP = self.ring(nominal)
            L = self.Lw[axis]
            return fn(*fixed, self.fc, self.hn, [x["k"] for x in L], [x["v"] for x in L], [x["kn"] for x in L], L, self.norm,
                      self.emb, self.vlo, self.out, self.w1, self.w2, RK, RV, RP, **kw)
        return call


def regions(args, coll, lay, dev) -> list:
    d = Drafter(args.rank, args, coll, lay, dev)
    return [(name(a), lambda a=a: d.arm(*a)) for a in ARMS]


def run(rank, args, coll, lay, dev, log, beat) -> dict:
    import torch
    import torch.distributed as dist

    from merlin.serving.ergo.dspark.ring_b import self_test
    failed, d, selfs = [], Drafter(rank, args, coll, lay, dev), {}
    for w in (4096, 32768):
        beat(f"self-test {w}")
        win = d.window(w)
        T = SLOTS * (win + 128)
        t = torch.zeros(1, dtype=torch.float64)
        try:
            t[0] = self_test(torch.zeros(1, 128, T, dtype=torch.bfloat16).to(dev),
                             torch.zeros(T, 1, 128, dtype=torch.bfloat16).to(dev), N, 4, win)
        except RuntimeError as e:
            print(f"rank {rank}: {e}", flush=True)
            t[0] = 1e30
        every = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(every, t)
        t = max(every)
        selfs[w] = float(t)
        log(f"SELF-TEST window {w}: worst relative error over 64 ranks {selfs[w]:.2e}")
        if t > 1e29:
            failed.append(f"ring kernel self-test at window {w}")
    def one(a):
        d.ring(a[1])
        d.arm(*a)()
    RB.precompile(rank, [lambda a=a: one(a) for a in ARMS], beat, args.cpu)
    log("regions compiled")
    fns, toks = {}, {}
    for a in ARMS:
        beat(f"first call {name(a)}")
        d.ring(a[1])
        fns[a] = d.arm(*a)
        toks[a] = fns[a]().cpu()
    same = {}
    for R in ROWS:
        for p, q in SAME_AS:
            x, y = toks[(*p, R)][:, :N], toks[(*q, R)][:, :N]
            k = f"{name((*p, R))} == {name((*q, R))}"
            same[k] = float((x == y).float().mean())
            log(f"TOKENS {k}: {same[k]:.4f}; {len(set(x.flatten().tolist()))} distinct tokens")
            if same[k] < SAME:
                failed.append(f"drafted tokens {k}: {same[k]:.3f}")
    ms = {a: [] for a in ARMS}
    for k in range(args.rounds):
        for w in ((4096, 32768) if k % 2 == 0 else (32768, 4096)):
            beat(f"round {k} window {w}")
            d.ring(w)
            arms = [a for a in ARMS if a[1] == w]
            for a in arms if k % 2 == 0 else arms[::-1]:
                beat(f"round {k} {name(a)}")
                fns[a]().cpu()  # (after a ring change)
                dist.all_reduce(torch.zeros(1))
                ms[a].append(RB.times(fns[a], args.n_sync, args.n_pipe))
    med = lambda a, i: statistics.median(v[i] for v in ms[a])  # noqa: E731
    rows = [dict(arm=name(a), sync_ms=med(a, 0), pipe_ms=med(a, 1), pipe_min=min(v[1] for v in ms[a]),
                 pipe_max=max(v[1] for v in ms[a])) for a in ARMS]
    return dict(self_test=selfs, tokens_equal=same, rows=rows, failed=failed)


if __name__ == "__main__":
    sys.exit(RB.main(entry="drafter_bench", description="drafter ring window 4,096 / 32,768"))
