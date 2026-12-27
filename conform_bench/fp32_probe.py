"""NOT FOR MERGE. In which precision do the chips add when a served sum is given fp32 input?

    python conform_bench/fp32_probe.py                  # 64 ranks, inside a device job
    python conform_bench/fp32_probe.py --cpu            # the same with gloo on 64 CPU processes (smaller shapes)
    python conform_bench/fp32_probe.py --compile-only   # neuronx-cc on every region, no device

Every sum goes through the served `Coll.ar` / `Coll.rs`, over the served groups (attn_tp: 16 ranks, world: 64), at the
largest and a small served shape (CASES). No weights. Inputs are integers times a power of two, so the exact sum is known:

  narrow   8-bit significands (every input is a BF16 value), exponents over 7 binary orders. The exact sum is an fp32
           value and so is every partial sum: fp32 returns it in any order, bit for bit. A sum kept in BF16 cannot.
  wide     17-bit significands: also exact in fp32 in any order, but the inputs themselves are not BF16 values.
  order    24-bit significands: the exact sum is not an fp32 value. fp32 returns something within (n - 1) * 2^-24 *
           sum|x| of it, in any order; only elements are used whose nearest BF16 value is further away than that, so exact
           sum, every fp32 sum and every BF16 sum differ.

Forms, one region each: `fp32` (fp32 in and out); `widened` (BF16 tensor, `.float()` in the region, then the sum, as the
model does: a compiler may move that cast behind the sum); `cast_out` (fp32 sum, cast to BF16 in the region: the
other way round); `control` (a BF16 sum over the same input: must be recognised as BF16).
Verdict per case: FP32 only if every element on every rank fits. The judge is first shown sums made on the host (BF16
and fp32, in several orders, and BF16 inside a chip with fp32 between chips) and must name each one.
Exit code 0: all fp32. 4: a served sum is not fp32, or the judge or the control failed (RESULT says which).
"""

from __future__ import annotations

import json
import sys

import reduction_bench as RB

P = 65521  # the inputs repeat with this period (a prime, so no two blocks of a reduce-scatter are alike)
UNIT = 2.0 ** -20
FAMILIES = ("narrow", "wide", "order")
# (op, group, full shape of the operand, where it is served)
CASES = (("rs", "world", (4096, 16384), "MoE prefill, 1,024 rows per group"),
         ("rs", "world", (128, 16384), "MoE, 32 rows per group"),
         ("ar", "world", (32, 16384), "MoE decode, 8 rows per group"),
         ("ar", "world", (384, 8192), "drafter MLP, 4 x 16 slots x 6 drafts"),
         ("rs", "attn_tp", (1024, 8192), "attention output, prefill"),
         ("ar", "attn_tp", (1024, 8192), "attention output"),
         ("ar", "attn_tp", (8, 8192), "attention output, decode"))
FORMS = ("fp32", "widened", "cast_out", "control")


def pattern(family: str, rank: int):
    """[P] int64: rank's inputs in units of UNIT."""
    import torch
    g = torch.Generator().manual_seed(1000 * FAMILIES.index(family) + rank)
    bits = {"narrow": 8, "wide": 17, "order": 24}[family]
    k = torch.randint(2 ** (bits - 2), 2 ** (bits - 1), (P,), generator=g) * 2 + 1  # odd, `bits` bits
    if family != "wide":
        k = k << torch.randint(0, 7, (P,), generator=g)
    return k * (torch.randint(0, 2, (P,), generator=g) * 2 - 1)


def truth(family: str, ranks):
    """-> (exact sums [P] int64, any-order fp32 error bound [P] float64), units of UNIT."""
    import torch
    x = torch.stack([pattern(family, r) for r in ranks])
    exact, size = x.sum(0), x.abs().sum(0).double()
    if family != "order":
        assert float(size.max()) < 2 ** 24, "a partial sum could leave fp32"
        return exact, torch.zeros(P, dtype=torch.float64)
    return exact, (len(x) - 1) * 2.0 ** -24 * 1.0001 * size


def usable(exact, bound):
    """`order`: the elements where exact sum, any fp32 sum and any BF16 value are three different things."""
    import torch
    near16 = exact.float().to(torch.bfloat16).double()
    return (exact.float().double() != exact.double()) & ((near16 - exact.double()).abs() > 2 * bound)


def judge(family: str, y, exact, bound, cast_out: bool = False):
    """y (fp32 values in units of UNIT) -> [elements judged, elements that no fp32 sum gives, elements that are not BF16
    values, elements unlike the correctly rounded exact sum]."""
    import torch
    y, e = y.double(), exact.double()
    ok = torch.ones_like(y, dtype=torch.bool)
    if cast_out:  # BF16 output of an fp32 sum: the nearest BF16 value to an exact fp32 sum
        off = y != exact.float().to(torch.bfloat16).double()
    elif family == "order":
        ok, off = usable(exact, bound), (y - e).abs() > bound
    else:
        off = y != e
    b16 = y.float().to(torch.bfloat16).double() == y
    return [int(ok.sum()), int((off & ok).sum()), int((~b16 & ok).sum()), int(((y != e.float().double()) & ok).sum())]


def verdict(counts) -> str:
    n, off, not16, _ = counts
    if n and not off:
        return "FP32"
    return "BF16" if not not16 else "NOT FP32 (partly narrower)"


def host_sums(x):
    """Sums of x [n, P] (fp32) as other machines would do them: name -> (what the judge must say, values)."""
    import torch
    bf = torch.bfloat16

    def seq(v, dt):
        s = v[0].to(dt)
        for t in v[1:]:
            s = s + t.to(dt)
        return s.float()

    def tree(v, dt):
        v = v.to(dt)
        while len(v) > 1:
            v = v[0::2] + v[1::2]
        return v[0].float()
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(3))
    chips = torch.stack([seq(c, bf) for c in x.split(8)])
    return {"fp32 in rank order": ("FP32", seq(x, torch.float32)), "fp32 shuffled": ("FP32", seq(x[perm], torch.float32)),
            "fp32 tree": ("FP32", tree(x, torch.float32)), "BF16 in rank order": ("BF16", seq(x, bf)),
            "BF16 shuffled": ("BF16", seq(x[perm], bf)), "BF16 tree": ("BF16", tree(x, bf)),
            "fp32, rounded to BF16": ("BF16", seq(x, torch.float32).to(bf).float()),
            "BF16 in a chip, fp32 between": ("NOT FP32 (partly narrower)", seq(chips, torch.float32))}


def check_judge(log) -> list:
    import torch
    failed = []
    for n in (16, 64):
        for f in FAMILIES:
            x = torch.stack([pattern(f, r) for r in range(n)]).float()
            exact, bound = truth(f, range(n))
            for what, (want, y) in host_sums(x).items():
                got = verdict(judge(f, y, exact, bound))
                if got != want:
                    failed.append(f"the judge calls '{what}' ({f}, {n} ranks) {got}, it is {want}")
        exact, bound = truth("narrow", range(n))
        x = torch.stack([pattern("narrow", r) for r in range(n)]).float()
        for what, (want, y) in host_sums(x).items():
            fine = verdict(judge("narrow", y.to(torch.bfloat16).float(), exact, bound, cast_out=True)) == "FP32"
            if fine != (want == "FP32" or what == "fp32, rounded to BF16"):
                failed.append(f"the judge misreads '{what}' with a BF16 output ({n} ranks)")
    log(f"JUDGE {'ok' if not failed else failed}")
    return failed


class Probe:
    def __init__(self, rank, args, coll, lay, dev):
        from merlin.serving.ergo.neuron.engine.neuron_ops import Coll
        from merlin.serving.ergo.neuron.runtime import compile as fn_compile
        self.rank, self.lay, self.dev, self.cpu, self.coll = rank, lay, dev, args.cpu, coll
        self.g, _, self.t = lay.attn_coords(rank)

        class Bf16Coll(Coll):  # the served class refuses BF16 sums: the control needs one
            _fp32 = staticmethod(lambda t: None)
        self.old = Bf16Coll.__new__(Bf16Coll)
        self.old.__dict__.update(coll.__dict__)
        self.compile = (lambda f: f) if args.cpu else fn_compile

    def shape(self, case):
        rows, cols = case[2]
        return (max(64, rows // 16) if self.cpu and rows > 64 else rows), cols

    def ranks(self, group):
        if group == "world":
            return list(range(64)), self.rank
        return [self.g * 16 + i for i in range(16)], self.t

    def region(self, case, form):
        import torch
        op, group = case[:2]
        fn, old = getattr(self.coll, op), getattr(self.old, op)
        body = {"fp32": lambda t: fn(t, group), "widened": lambda t: fn(t.float(), group),
                "cast_out": lambda t: fn(t, group).to(torch.bfloat16), "control": lambda t: old(t, group)}[form]
        return self.compile(body)

    def operand(self, case, form, family):
        import torch
        rows, cols = self.shape(case)
        n = rows * cols
        x = (pattern(family, self.rank).float() * UNIT).repeat(-(-n // P))[:n].view(rows, cols).contiguous()
        return (x.to(torch.bfloat16) if form in ("widened", "control") else x).to(self.dev)

    def expect(self, case, family):
        """The exact sums and bounds of the block this rank receives."""
        import torch
        rows, cols = self.shape(case)
        ranks, me = self.ranks(case[1])
        exact, bound = truth(family, ranks)
        n = rows * cols // (len(ranks) if case[0] == "rs" else 1)
        i = (torch.arange(n) + (me * n if case[0] == "rs" else 0)) % P
        return exact[i], bound[i]


def families(form):
    return ("narrow",) if form != "fp32" else FAMILIES


def regions(args, coll, lay, dev) -> list:
    p = Probe(0, args, coll, lay, dev)
    return [(f"{c[0]}_{c[1]}_{c[2][0]}_{f}", lambda c=c, f=f: (lambda: p.region(c, f)(p.operand(c, f, "narrow"))))
            for c in CASES for f in FORMS]


def run(rank, args, coll, lay, dev, log, beat) -> dict:
    import torch
    import torch.distributed as dist
    failed = check_judge(log) if rank == 0 else []
    p = Probe(rank, args, coll, lay, dev)
    todo = [(c, f) for c in CASES for f in FORMS]
    if not args.cpu:
        RB.precompile(rank, [lambda c=c, f=f: p.region(c, f)(p.operand(c, f, "narrow")) for c, f in todo], beat)
        log("regions compiled")
    rows = []
    for c, form in todo:
        op, group, _, where = c
        fn = p.region(c, form)
        for family in families(form):
            beat(f"{op} {group} {c[2]} {form} {family}")
            y = fn(p.operand(c, form, family)).cpu().float().reshape(-1) / UNIT  # (no eager cast on the device)
            t = torch.tensor(judge(family, y, *p.expect(c, family), cast_out=form == "cast_out"))
            every = [torch.empty_like(t) for _ in range(64)]
            dist.all_gather(every, t)
            n = torch.stack(every).sum(0).tolist()
            if form == "cast_out":  # (always BF16 values: only the first question can be asked)
                got = "FP32" if not n[1] else "NOT FP32"
            else:
                got = verdict(n)
            r = dict(op=op, group=group, ranks=len(p.ranks(group)[0]), shape=list(p.shape(c)), served_in=where, form=form,
                     input=family, verdict=got, elements=n[0], not_an_fp32_sum=n[1], not_bf16_values=n[2],
                     not_correctly_rounded=n[3])
            rows.append(r)
            log(f"{got:5s} {json.dumps(r)}")
            if form == "control" and got == "FP32":
                failed.append(f"CONTROL not recognised: {op} over {group} {r['shape']} in BF16 looks like fp32")
            elif form != "control" and got != "FP32":
                failed.append(f"{op} over {group} {r['shape']}, {form}, {family} input: {got}")
    return dict(rows=rows, failed=failed)


if __name__ == "__main__":
    sys.exit(RB.main(entry="fp32_probe", description="precision of the served sums between chips"))
