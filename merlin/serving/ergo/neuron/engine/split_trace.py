"""Where do two prefills of one prompt that cut it into other pieces part? Per-layer distances on the device, for
`psp_check --trace-splits` (C32's engine, no warm-up, no timing). Every arm prefills the same TARGET-token prompt:

  sp         all four groups on this prompt alone: C32 without partial SP (the reference)
  untraced   `sp` again without reading the layers back: reading them must not change the result
  sp896      `sp` with pieces of 896 rows
  lone       one group, 1,024 rows a step, no sequence parallelism
  psp        partial SP among NEIGHBOURS: plain steps, a join of two helpers, of a third, their detach, a plain end
  psp_alone  the steps of `psp` with the neighbours' rows left out, i.e. the same cuts in one-request launches

`sp896` and `lone` run no code of partial SP: their distance from `sp` is what other cuts alone do. `psp` against
`psp_alone` shows what sharing a launch does. Distances are relative L2 per row, taken on a fixed random projection to
PROJ dimensions (about 9% off, for sizes; equality is judged on checksums of the full rows).

Lines, fixed before any device run. Layer 0 (local attention) has no MoE, so nothing there can switch experts; layer 3
is the first global one:
  PSP_WRONG   the largest row distance after layer 0, or the 99th percentile after layer 3, of `psp` or `psp_alone`
              from `sp` is over twice the larger one of `sp896` and `lone`, and over 1e-3: row and layer say where
  BASE_WRONG  the first of these of `sp896` or `lone` is over 0.02: the paths without partial SP
              disagree by more than rounding
  CUTS        neither, and the median row distance after the last layer of `psp` and `psp_alone` is within 1.5 x the
              larger one of `sp896` and `lone`: cutting the prompt anywhere else moves the output as much
  UNCLEAR     anything else, or `untraced` differs from `sp`
"""

from __future__ import annotations

import copy
import zlib

TARGET = 9448
NEIGHBOURS = [(0, 2000), (0, 2900), (0, 1500), (4, 2000), (4, 2600)]  # (arrival step, prompt tokens)
PROJ = 256
BASE, PSP = ("sp896", "lone"), ("psp", "psp_alone")
ARMS = {"sp": dict(psp=False), "sp896": dict(psp=False, prefill_chunk=896),
        "lone": dict(psp=False, sp_prefill=False, sp_oldest=False), "psp": dict(psp=True)}


def arm_batches(ls, name: str, prompt: list, others: list, forward) -> list:
    """Runs arm `name`'s scheduler; forward(batch) -> what `complete` takes. -> the batches, as they were scheduled."""
    sched, out, t = ls.scheduler(**ARMS[name]), [], 0
    left = {0: (0, prompt)}
    if name == "psp":
        left.update({i + 1: x for i, x in enumerate(others)})
    while left or not sched.idle():
        for rid in [r for r, (at, _) in left.items() if at <= t]:
            sched.add(rid, left.pop(rid)[1], 1, ignore_eos=True)
        t, ls.t = t + 1, ls.t + 0.5
        b = sched.schedule()
        if b is None:
            assert left or sched.idle(), "nothing to run, but requests wait"
            continue
        out.append(copy.deepcopy(b))
        sched.complete(b, forward(b))
        ls.alive()
    return out


def alone(batch, rid: int = 0):
    """`batch` with the rows of `rid` only (the KV ops stay), or None."""
    b = copy.deepcopy(batch)
    b.seqs = [s for s in b.seqs if s.rid == rid]
    b.spec = {r: i for r, i in b.spec.items() if r == rid}
    return b if b.seqs else None


class Tracer:
    """Reads rid 0's rows back after every layer. All ranks of a group hold the same rows: rank u takes every n-th."""

    def __init__(self, ops, g: int, u: int, n: int, hidden: int):
        import torch
        self.ops, self.g, self.u, self.n, self.layer = ops, g, u, n, ops.layer
        self.P = torch.randn(hidden, PROJ, generator=torch.Generator().manual_seed(7)) / PROJ ** 0.5
        self.rows, self.pos, self.out = [], [], []

    def start(self):
        self.out, self.ops.layer = [], self._layer

    def stop(self) -> list:
        self.rows, self.ops.layer = [], self.layer
        return self.out

    def batch(self, b):
        self.rows, self.pos, r = [], [], 0
        for s in b.seqs:
            if s.group != self.g:
                continue
            if s.rid == 0:
                mine = [i for i in range(s.n) if (s.start + i) % self.n == self.u]
                self.rows += [r + i for i in mine]
                self.pos += [s.start + i for i in mine]
            r += s.n

    def _layer(self, i, x):
        x = self.layer(i, x)
        if self.rows:
            h = x.cpu().float()[self.rows].contiguous()
            crc = [zlib.crc32(memoryview(v).cast("B")) for v in h.numpy()]
            self.out.append((i, list(self.pos), crc, (h @ self.P).numpy(), h.norm(dim=1).numpy()))
        return x


def merge(parts: list, layers: int, n: int):
    """The ranks' records -> (checksums [layers, n], projected rows [layers, n, PROJ], norms [layers, n])."""
    import numpy as np
    crc, h, nrm = np.zeros((layers, n), np.int64), np.zeros((layers, n, PROJ), np.float32), np.zeros((layers, n))
    seen = np.zeros((layers, n), np.int32)
    for i, pos, c, v, m in (e for p in parts for e in p):
        crc[i, pos], h[i, pos], nrm[i, pos] = c, v, m
        seen[i, pos] += 1
    assert (seen == 1).all(), "a row was read back twice or never"
    return crc, h, nrm


def distance(a, ref) -> dict:
    """Per layer over the prompt's rows: distances of arm `a` from `ref`, and the first place where they part."""
    import numpy as np
    d = np.linalg.norm(a[1] - ref[1], axis=2) / np.maximum(ref[2], 1e-30)
    d = np.where(np.isfinite(d), d, np.inf)
    other = a[0] != ref[0]
    q = lambda p: [float(f"{x:.3g}") for x in np.quantile(d, p, axis=1)]  # noqa: E731
    first = np.argwhere(other)
    return dict(median=q(0.5), p99=q(0.99), max=q(1.0), row_of_max=d.argmax(1).tolist(),
                last_row=[float(f"{x:.3g}") for x in d[:, -1]], rows_not_bitwise=other.sum(1).tolist(),
                first_other=first[0].tolist() if len(first) else None,
                layer0_worst_rows=[(int(r), float(f"{d[0, r]:.3g}")) for r in np.argsort(-d[0])[:20]])


def verdict(dist: dict, untraced_same: bool) -> str:
    """dist: arm -> distance(arm, sp)."""
    top0 = {k: v["max"][0] for k, v in dist.items()}
    p3 = {k: v["p99"][3] for k, v in dist.items()}
    end = {k: v["median"][-1] for k, v in dist.items()}
    base = max(top0[k] for k in BASE)
    if not untraced_same:
        return "UNCLEAR"
    if any(max(m[k] for k in PSP) > max(2 * max(m[k] for k in BASE), 1e-3) for m in (top0, p3)):
        return "PSP_WRONG"
    if base > 0.02:
        return "BASE_WRONG"
    return "CUTS" if max(end[k] for k in PSP) <= 1.5 * max(end[k] for k in BASE) else "UNCLEAR"


def run(ls, prompt: list, others: list, coords: tuple, gather, to_first, log=print) -> dict | None:
    """coords = (group, this rank's index in it, ranks per group); to_first(x) -> every rank's x on rank 0, None on
    the others (0.6 GB an arm: not for every rank). -> the result on rank 0, None on the others."""
    from .warmup import reset_kv
    eng, (g, u, n) = ls.eng, coords
    ops, L = eng.ops, eng.cfg.num_hidden_layers
    tr = Tracer(ops, g, u, n, eng.cfg.hidden_size)
    ref, cuts, dist, last, batches = None, {}, {}, {}, []

    def forward(b):
        tr.batch(b)
        eng.last_row = None
        out = eng.forward(b)
        for s in b.seqs:
            if s.rid == 0 and s.sample and s.group == g:
                last["row"] = eng.last_hidden[[q.rid for q in b.seqs if q.group == g and q.sample].index(0)].clone()
        return out

    def traced(name, go):
        nonlocal ref
        reset_kv(ops)
        for rid in list(getattr(getattr(ops, "dspark", None), "slot_of", {})):
            ops.dspark.release(rid)
        last.clear()
        if name != "untraced":
            tr.start()
        try:
            bs = [b for b in go() if b is not None]
        finally:
            rec = tr.stop()
        cuts[name] = [[(s.group, s.start, s.n) for s in b.seqs if s.rid == 0] for b in bs]
        cuts[name] = [c for c in cuts[name] if c]
        end = next(x for x in gather(last["row"].numpy().tobytes() if last else None) if x is not None)
        res = None
        if name != "untraced":
            parts = to_first(rec)
            res = merge(parts, L, len(prompt)) if parts is not None else None
            tr.out = []
        log("ARM", name, cuts[name])
        return bs, res, end

    eng.keep_hidden = True
    try:
        _, ref, end = traced("sp", lambda: arm_batches(ls, "sp", prompt, others, forward))
        same = traced("untraced", lambda: arm_batches(ls, "sp", prompt, others, forward))[2] == end
        for name in BASE + ("psp",):
            batches, res, _ = traced(name, lambda: arm_batches(ls, name, prompt, others, forward))
            dist[name] = distance(res, ref) if res else None
        psp = res

        def replay():
            for b in filter(None, map(alone, batches)):
                forward(b)
                ls.alive()
                yield b
        _, res, _ = traced("psp_alone", replay)
        dist["psp_alone"] = distance(res, ref) if res else None
    finally:
        eng.keep_hidden = False
    if ref is None:
        return None
    return dict(verdict=verdict(dist, same), untraced_same=same, tokens=len(prompt), cuts=cuts, from_sp=dist,
                psp_from_psp_alone=distance(psp, res))
